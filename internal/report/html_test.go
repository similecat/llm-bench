package report

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"llm-bench/internal/metrics"
)

func TestRenderHTMLAndFileWrite(t *testing.T) {
	rep := &metrics.BenchmarkReport{
		GeneratedAt:      time.Date(2026, 12, 11, 10, 0, 0, 0, time.UTC),
		DurationSeconds:  42.5,
		Endpoint:         "http://127.0.0.1:8080",
		Model:            "qwen3-32b</script><test>",
		ServerHeader:     "llama.cpp",
		ServerMaxContext: 131072,
		CharsPerToken:    4.1,
		ClientOS:         "windows",
		ClientArch:       "amd64",
		ClientCPUs:       16,
		GoVersion:        "go1.27.4",
		ConfigSummary: metrics.ConfigSummary{
			Contexts:       []string{"4K", "16K", "64K", "256K", "1M"},
			Concurrency:    []int{1, 2},
			MaxTokens:      256,
			Iterations:     3,
			Warmup:         1,
			Timeout:        "30m0s",
			StopOnCtxLimit: true,
		},
		Scenarios: []metrics.ScenarioSummary{
			{
				ContextLabel:        "4K",
				ContextCategory:     "Short",
				TargetContextTokens: 4096,
				Concurrency:         1,
				Status:              metrics.StatusOK,
				TotalRequests:       3,
				SuccessfulRequests:  3,
				SuccessRate:         100,
				AvgPromptTokens:     4096,
				AvgCompletionTokens: 256,
				TTFT:                metrics.Distribution{Mean: 180, P50: 175, P95: 195, P99: 199},
				E2E:                 metrics.Distribution{Mean: 3400, P50: 3380, P95: 3450},
				ITL:                 metrics.Distribution{Mean: 12.6, P50: 12.4, P95: 15.1, P99: 18.0},
				MaxStallMS:          24.0,
				PrefillTPS:          metrics.Distribution{Mean: 22755},
				DecodeTPS:           metrics.Distribution{Mean: 79.4, P50: 79.2, Min: 78.0, Max: 81.0},
				AggregateOutputTPS:  75.2,
				RequestsPerSecond:   0.29,
				ServerPrefillTPS:    24000,
				ServerDecodeTPS:     80.1,
				Requests: []metrics.RequestResult{
					{Index: 1, WorkerID: 1, Success: true, HTTPStatus: 200, PromptTokens: 4096, CompletionTokens: 256, CompletionTokensExact: true, TTFTMS: 180, DecodeTPS: 79.4, FinishReason: "length"},
				},
			},
			{
				ContextLabel:        "256K",
				ContextCategory:     "Long",
				TargetContextTokens: 262144,
				Concurrency:         1,
				Status:              metrics.StatusContextLimit,
				StatusDetail:        "exceeds the available context size (131072)",
				TotalRequests:       1,
				FailedRequests:      1,
			},
		},
	}
	metrics.ComputeScalingAndKPIs(rep)

	var buf bytes.Buffer
	if err := RenderHTML(&buf, rep); err != nil {
		t.Fatalf("RenderHTML failed: %v", err)
	}
	html := buf.String()

	if !strings.Contains(html, "<!DOCTYPE html>") {
		t.Errorf("missing HTML doctype")
	}
	if strings.Contains(html, "</script><test>") {
		t.Errorf("unsafe unescaped </script> tag found in output")
	}
	if !strings.Contains(html, "chart-concurrency") {
		t.Errorf("expected multi-concurrency chart section")
	}
	if !strings.Contains(html, "exceeds the available context size") {
		t.Errorf("expected context limit status detail in HTML table")
	}

	// Verify WriteHTMLFile and PrintSummaryTable.
	outPath := filepath.Join(t.TempDir(), "sub", "report.html")
	if err := WriteHTMLFile(outPath, rep); err != nil {
		t.Fatalf("WriteHTMLFile failed: %v", err)
	}
	info, err := os.Stat(outPath)
	if err != nil || info.Size() < 10000 {
		t.Fatalf("unexpected written HTML file: err=%v size=%d", err, info.Size())
	}

	var termBuf bytes.Buffer
	PrintSummaryTable(&termBuf, rep, outPath)
	if !strings.Contains(termBuf.String(), "Benchmark Summary") || !strings.Contains(termBuf.String(), "79.4") {
		t.Errorf("unexpected terminal summary output:\n%s", termBuf.String())
	}
}
