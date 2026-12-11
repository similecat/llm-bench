package runner

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"

	"llm-bench/internal/client"
	"llm-bench/internal/config"
	"llm-bench/internal/metrics"
	"llm-bench/internal/prompt"
)

func TestRunnerEndToEndAndContextLimitAutoSkip(t *testing.T) {
	// Mock OpenAI-compatible + llama.cpp server with a simulated 2048-token max context limit.
	const maxMockCtx = 2048

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Server", "llama.cpp-mock/1.0")
		switch r.URL.Path {
		case "/v1/models":
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"data":[{"id":"mock-qwen-32b","max_model_len":2048}]}`))
		case "/props":
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"total_slots":4,"default_generation_settings":{"n_ctx":2048}}`))
		case "/tokenize":
			var body struct {
				Content string `json:"content"`
			}
			_ = json.NewDecoder(r.Body).Decode(&body)
			tokCount := len(body.Content) / 4
			tokens := make([]int, tokCount)
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(map[string]any{"tokens": tokens})
		case "/v1/chat/completions":
			var req struct {
				Messages []struct {
					Content string `json:"content"`
				} `json:"messages"`
				MaxTokens int `json:"max_tokens"`
			}
			if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
				http.Error(w, "bad json", http.StatusBadRequest)
				return
			}
			totalChars := 0
			for _, m := range req.Messages {
				totalChars += len(m.Content)
			}
			promptToks := totalChars / 4
			if promptToks > maxMockCtx {
				w.Header().Set("Content-Type", "application/json")
				w.WriteHeader(http.StatusBadRequest)
				_, _ = fmt.Fprintf(w, `{"error":{"message":"request (%d tokens) exceeds the available context size (%d tokens)","type":"exceed_context_size_error"}}`, promptToks, maxMockCtx)
				return
			}

			w.Header().Set("Content-Type", "text/event-stream")
			flusher, _ := w.(http.Flusher)

			// Simulate prefill delay.
			time.Sleep(15 * time.Millisecond)

			outToks := req.MaxTokens
			if outToks > 8 {
				outToks = 8
			}
			for i := 0; i < outToks; i++ {
				if i > 0 {
					time.Sleep(4 * time.Millisecond)
				}
				finish := "null"
				if i == outToks-1 {
					finish = `"length"`
				}
				_, _ = fmt.Fprintf(w, "data: {\"choices\":[{\"delta\":{\"content\":\"tok%d \"},\"finish_reason\":%s}]}\n\n", i, finish)
				if flusher != nil {
					flusher.Flush()
				}
			}
			_, _ = fmt.Fprintf(w, "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d},\"timings\":{\"prompt_n\":%d,\"prompt_per_second\":12345.0,\"predicted_n\":%d,\"predicted_per_second\":250.0}}\n\n",
				promptToks, outToks, promptToks+outToks, promptToks, outToks)
			_, _ = fmt.Fprint(w, "data: [DONE]\n\n")
			if flusher != nil {
				flusher.Flush()
			}
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()

	cfg := &config.Config{
		Endpoint: srv.URL,
		Contexts: []config.ContextTier{
			{Label: "512", Category: "Short", TargetTokens: 512},
			{Label: "4K", Category: "Short", TargetTokens: 4096},
			{Label: "16K", Category: "Medium", TargetTokens: 16384},
		},
		Concurrency:    []int{1, 2},
		MaxTokens:      8,
		Iterations:     2,
		Warmup:         1,
		Timeout:        10 * time.Second,
		Temperature:    0.0,
		AllowCache:     false,
		StopOnCtxLimit: true,
	}

	cli := client.New(cfg.Endpoint, "", 4)
	gen := prompt.NewGenerator(cfg.AllowCache, prompt.DefaultCharsPerToken)
	r := New(cfg, cli, gen, nil)

	rep, err := r.Run(context.Background())
	if err != nil {
		t.Fatalf("Runner.Run failed: %v", err)
	}

	if rep.Model != "mock-qwen-32b" {
		t.Errorf("Model = %q, want mock-qwen-32b", rep.Model)
	}
	if !rep.TokenizerCalibrated {
		t.Errorf("expected tokenizer calibration to succeed")
	}
	if rep.ServerMaxContext != 2048 || rep.ServerTotalSlots != 4 {
		t.Errorf("server props mismatch: maxCtx=%d slots=%d", rep.ServerMaxContext, rep.ServerTotalSlots)
	}
	if len(rep.Scenarios) != 6 {
		t.Fatalf("expected 6 scenarios (3 contexts x 2 concurrency), got %d", len(rep.Scenarios))
	}

	// C=1: 512=ok, 4K=context_limit, 16K=skipped_ctx_limit
	if rep.Scenarios[0].Status != metrics.StatusOK || rep.Scenarios[0].DecodeTPS.Mean <= 0 || rep.Scenarios[0].TTFT.Mean <= 0 {
		t.Errorf("scenario 0 (512 @ C=1) unexpected: %+v", rep.Scenarios[0])
	}
	if rep.Scenarios[1].Status != metrics.StatusContextLimit {
		t.Errorf("scenario 1 (4K @ C=1) status = %s, want context_limit", rep.Scenarios[1].Status)
	}
	if rep.Scenarios[2].Status != metrics.StatusSkippedCtxLimit {
		t.Errorf("scenario 2 (16K @ C=1) status = %s, want skipped_ctx_limit", rep.Scenarios[2].Status)
	}
	// C=2: 512=ok (4 requests), 4K & 16K auto-skipped because base concurrency hit limit at 4K
	if rep.Scenarios[3].Status != metrics.StatusOK || rep.Scenarios[3].SuccessfulRequests != 4 {
		t.Errorf("scenario 3 (512 @ C=2) unexpected: status=%s ok=%d", rep.Scenarios[3].Status, rep.Scenarios[3].SuccessfulRequests)
	}
	if rep.Scenarios[4].Status != metrics.StatusSkippedCtxLimit || rep.Scenarios[5].Status != metrics.StatusSkippedCtxLimit {
		t.Errorf("expected C=2 4K/16K to be auto-skipped, got %s and %s", rep.Scenarios[4].Status, rep.Scenarios[5].Status)
	}
	if rep.KPIs.MaxVerifiedContextLabel != "512" {
		t.Errorf("MaxVerifiedContextLabel = %q, want 512", rep.KPIs.MaxVerifiedContextLabel)
	}
}
