package client

import (
	"strings"
	"testing"
	"time"
)

func TestParseSSEStreamTimingAndReasoning(t *testing.T) {
	// Simulated stream: role-only chunk (ignored for TTFT), reasoning chunk, two content chunks, usage + llama.cpp timings, [DONE].
	sse := strings.Join([]string{
		": keepalive",
		`data: {"choices":[{"delta":{"role":"assistant","content":""},"finish_reason":null}]}`,
		"",
		`data: {"choices":[{"delta":{"reasoning_content":"Thinking"},"finish_reason":null}]}`,
		"",
		`data: {"choices":[{"delta":{"content":"Hello"},"finish_reason":null}]}`,
		"",
		`data: {"choices":[{"delta":{"content":" world"},"finish_reason":"length"}]}`,
		"",
		`data: {"choices":[],"usage":{"prompt_tokens":4096,"completion_tokens":4,"total_tokens":4100},"timings":{"prompt_n":4096,"prompt_ms":200.0,"prompt_per_second":20480.0,"predicted_n":4,"predicted_ms":60.0,"predicted_per_second":66.67}}`,
		"",
		"data: [DONE]",
		"",
	}, "\n")

	t0 := time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)
	// Clock ticks for: chunk1 (reasoning), chunk2 (content), chunk3 (content), finish.
	offsets := []time.Duration{
		200 * time.Millisecond,
		220 * time.Millisecond,
		250 * time.Millisecond,
		260 * time.Millisecond,
	}
	idx := 0
	fakeNow := func() time.Time {
		if idx >= len(offsets) {
			return t0.Add(offsets[len(offsets)-1])
		}
		d := offsets[idx]
		idx++
		return t0.Add(d)
	}

	m := ParseSSEStream(strings.NewReader(sse), t0, fakeNow)
	if m.Error != "" {
		t.Fatalf("unexpected error: %s", m.Error)
	}
	if m.TTFT != 200*time.Millisecond {
		t.Errorf("TTFT = %v, want 200ms", m.TTFT)
	}
	if m.TimeToFirstContent != 220*time.Millisecond {
		t.Errorf("TimeToFirstContent = %v, want 220ms", m.TimeToFirstContent)
	}
	if m.DecodeDuration != 50*time.Millisecond {
		t.Errorf("DecodeDuration = %v, want 50ms", m.DecodeDuration)
	}
	if len(m.ITLs) != 2 || m.ITLs[0] != 20*time.Millisecond || m.ITLs[1] != 30*time.Millisecond {
		t.Errorf("ITLs = %v, want [20ms 30ms]", m.ITLs)
	}
	if m.PromptTokens != 4096 || m.CompletionTokens != 4 || !m.CompletionTokensFromUsage {
		t.Errorf("usage mismatch: prompt=%d completion=%d exact=%v", m.PromptTokens, m.CompletionTokens, m.CompletionTokensFromUsage)
	}
	if m.ReasoningChunkCount != 1 || m.ContentChunkCount != 2 {
		t.Errorf("chunk counts reasoning=%d content=%d, want 1/2", m.ReasoningChunkCount, m.ContentChunkCount)
	}
	if m.FinishReason != "length" {
		t.Errorf("finish_reason = %q, want length", m.FinishReason)
	}
	if m.ServerTimings == nil || m.ServerTimings.PredictedPerSecond != 66.67 {
		t.Errorf("missing or wrong server timings: %+v", m.ServerTimings)
	}
}

func TestDetectContextLimitError(t *testing.T) {
	if !DetectContextLimitError(400, "request (65536 tokens) exceeds the available context size (32768 tokens)") {
		t.Errorf("expected llama.cpp n_ctx error to be detected")
	}
	if !DetectContextLimitError(413, "Payload Too Large") {
		t.Errorf("expected HTTP 413 to be detected")
	}
	if DetectContextLimitError(401, "Invalid API key") {
		t.Errorf("did not expect HTTP 401 auth error to be classified as context limit")
	}
}
