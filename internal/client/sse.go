package client

import (
	"bufio"
	"encoding/json"
	"errors"
	"io"
	"strings"
	"time"
)

// ServerTimings captures optional server-side timing telemetry (e.g. llama.cpp server).
type ServerTimings struct {
	PromptN            int     `json:"prompt_n"`
	PromptMS           float64 `json:"prompt_ms"`
	PromptPerSecond    float64 `json:"prompt_per_second"`
	PredictedN         int     `json:"predicted_n"`
	PredictedMS        float64 `json:"predicted_ms"`
	PredictedPerSecond float64 `json:"predicted_per_second"`
}

// StreamMetrics holds client-observed and server-reported metrics for a single streaming request.
type StreamMetrics struct {
	TTFT                      time.Duration
	TimeToFirstContent        time.Duration
	E2E                       time.Duration
	DecodeDuration            time.Duration
	ITLs                      []time.Duration
	ChunkCount                int
	ReasoningChunkCount       int
	ContentChunkCount         int
	PromptTokens              int
	CompletionTokens          int
	CompletionTokensFromUsage bool
	FinishReason              string
	HTTPStatus                int
	ServerTimings             *ServerTimings
	Error                     string
	IsContextLimitError       bool
}

type sseChunk struct {
	Choices []struct {
		Delta struct {
			Role             string `json:"role"`
			Content          string `json:"content"`
			ReasoningContent string `json:"reasoning_content"`
			Reasoning        string `json:"reasoning"`
		} `json:"delta"`
		FinishReason string `json:"finish_reason"`
	} `json:"choices"`
	Usage *struct {
		PromptTokens     int `json:"prompt_tokens"`
		CompletionTokens int `json:"completion_tokens"`
		TotalTokens      int `json:"total_tokens"`
	} `json:"usage"`
	Timings *ServerTimings `json:"timings"`
	Error   *struct {
		Message string `json:"message"`
		Type    string `json:"type"`
		Code    any    `json:"code"`
	} `json:"error"`
}

// ParseSSEStream reads an OpenAI-compatible SSE stream using bufio.Reader (no 64KB line limit)
// and computes TTFT, inter-token latencies, decode duration, usage, and optional server timings.
func ParseSSEStream(body io.Reader, tStart time.Time, now func() time.Time) StreamMetrics {
	if now == nil {
		now = time.Now
	}

	var (
		res             StreamMetrics
		reader          = bufio.NewReaderSize(body, 64*1024)
		gotFirstToken   bool
		gotFirstContent bool
		tFirstToken     time.Time
		tLastToken      time.Time
		dataBuf         strings.Builder
	)

	processEvent := func(payload string) (done bool) {
		payload = strings.TrimSpace(payload)
		if payload == "" {
			return false
		}
		if payload == "[DONE]" {
			return true
		}

		var chunk sseChunk
		if err := json.Unmarshal([]byte(payload), &chunk); err != nil {
			// Ignore malformed non-JSON lines (some servers emit plain keepalive text).
			return false
		}

		if chunk.Error != nil && chunk.Error.Message != "" {
			res.Error = chunk.Error.Message
			res.IsContextLimitError = DetectContextLimitError(res.HTTPStatus, chunk.Error.Message)
			return true
		}

		if chunk.Usage != nil {
			if chunk.Usage.PromptTokens > 0 {
				res.PromptTokens = chunk.Usage.PromptTokens
			}
			if chunk.Usage.CompletionTokens > 0 {
				res.CompletionTokens = chunk.Usage.CompletionTokens
				res.CompletionTokensFromUsage = true
			}
		}

		if chunk.Timings != nil {
			tCopy := *chunk.Timings
			res.ServerTimings = &tCopy
			if res.PromptTokens == 0 && tCopy.PromptN > 0 {
				res.PromptTokens = tCopy.PromptN
			}
			if !res.CompletionTokensFromUsage && tCopy.PredictedN > 0 {
				res.CompletionTokens = tCopy.PredictedN
				res.CompletionTokensFromUsage = true
			}
		}

		if len(chunk.Choices) > 0 {
			c := chunk.Choices[0]
			if c.FinishReason != "" {
				res.FinishReason = c.FinishReason
			}

			hasContent := c.Delta.Content != ""
			hasReasoning := c.Delta.ReasoningContent != "" || c.Delta.Reasoning != ""
			if hasContent || hasReasoning {
				ts := now()
				if !gotFirstToken {
					gotFirstToken = true
					tFirstToken = ts
					res.TTFT = ts.Sub(tStart)
				} else {
					delta := ts.Sub(tLastToken)
					if delta < 0 {
						delta = 0
					}
					res.ITLs = append(res.ITLs, delta)
				}
				tLastToken = ts
				res.ChunkCount++
				if hasReasoning {
					res.ReasoningChunkCount++
				}
				if hasContent {
					res.ContentChunkCount++
					if !gotFirstContent {
						gotFirstContent = true
						res.TimeToFirstContent = ts.Sub(tStart)
					}
				}
			}
		}
		return false
	}

	for {
		line, err := reader.ReadString('\n')
		if len(line) > 0 {
			trimmed := strings.TrimRight(line, "\r\n")
			switch {
			case trimmed == "":
				if dataBuf.Len() > 0 {
					if processEvent(dataBuf.String()) {
						dataBuf.Reset()
						goto finish
					}
					dataBuf.Reset()
				}
			case strings.HasPrefix(trimmed, ":"):
				// SSE comment / keepalive
			case strings.HasPrefix(trimmed, "data:"):
				val := strings.TrimPrefix(trimmed, "data:")
				if strings.HasPrefix(val, " ") {
					val = val[1:]
				}
				if dataBuf.Len() > 0 {
					dataBuf.WriteByte('\n')
				}
				dataBuf.WriteString(val)
			}
		}
		if err != nil {
			if dataBuf.Len() > 0 {
				processEvent(dataBuf.String())
				dataBuf.Reset()
			}
			if !errors.Is(err, io.EOF) && res.Error == "" {
				res.Error = err.Error()
			}
			break
		}
	}

finish:
	tEnd := now()
	res.E2E = tEnd.Sub(tStart)
	if !gotFirstContent && gotFirstToken {
		res.TimeToFirstContent = res.TTFT
	}
	if !res.CompletionTokensFromUsage {
		res.CompletionTokens = res.ChunkCount
	}
	if gotFirstToken {
		// Measure decode time between first token and last token arrival (or stream end if later).
		decodeEnd := tLastToken
		if res.ChunkCount <= 1 && res.CompletionTokens > 1 {
			decodeEnd = tEnd
		}
		if decodeEnd.After(tFirstToken) {
			res.DecodeDuration = decodeEnd.Sub(tFirstToken)
		}
	}
	if res.Error == "" && res.ChunkCount == 0 && res.CompletionTokens == 0 {
		res.Error = "stream completed with zero output tokens"
	}
	return res
}

// DetectContextLimitError identifies HTTP errors caused by prompt length exceeding server n_ctx or KV capacity.
func DetectContextLimitError(statusCode int, body string) bool {
	if statusCode == 413 {
		return true
	}
	lower := strings.ToLower(body)
	patterns := []string{
		"context_length_exceeded",
		"exceed_context_size",
		"exceeds the available context",
		"exceeds the context",
		"maximum context length",
		"max context length",
		"context length",
		"context window",
		"n_ctx",
		"prompt is too long",
		"too many tokens",
		"input length",
		"kv cache",
		"out of memory",
		"cuda out of memory",
		"request too large",
	}
	if statusCode == 0 || statusCode == 400 || statusCode == 422 || statusCode == 500 || statusCode == 503 {
		for _, p := range patterns {
			if strings.Contains(lower, p) {
				return true
			}
		}
	}
	return false
}
