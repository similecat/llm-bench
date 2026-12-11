package report

import (
	"fmt"
	"io"
	"math"
	"strings"
	"text/tabwriter"

	"llm-bench/internal/client"
	"llm-bench/internal/config"
	"llm-bench/internal/metrics"
	"llm-bench/internal/runner"
)

// NewTerminalCallbacks returns ProgressCallbacks that stream clean live progress to w.
func NewTerminalCallbacks(w io.Writer) *runner.ProgressCallbacks {
	return &runner.ProgressCallbacks{
		OnProbeComplete: func(info *client.ServerInfo) {
			fmt.Fprintf(w, "Endpoint : %s\n", info.Endpoint)
			fmt.Fprintf(w, "Model    : %s\n", info.Model)
			if info.ServerHeader != "" {
				fmt.Fprintf(w, "Server   : %s\n", info.ServerHeader)
			}
			if info.MaxContextTokens > 0 {
				fmt.Fprintf(w, "n_ctx    : %s tokens", formatIntWithCommas(info.MaxContextTokens))
				if info.TotalSlots > 0 {
					fmt.Fprintf(w, " (%d slots)", info.TotalSlots)
				}
				fmt.Fprintln(w)
			}
			if info.TokenizerCalibrated {
				fmt.Fprintf(w, "Tokenizer: calibrated via /tokenize (%.2f chars/token)\n", info.CharsPerToken)
			} else {
				fmt.Fprintf(w, "Tokenizer: estimated (%.2f chars/token)\n", info.CharsPerToken)
			}
			fmt.Fprintln(w)
		},
		OnWarmupStart: func(count int) {
			fmt.Fprintf(w, "Running %d warmup request(s)... ", count)
		},
		OnWarmupDone: func(succeeded, total int) {
			fmt.Fprintf(w, "done (%d/%d ok)\n\n", succeeded, total)
		},
		OnScenarioStart: func(index, total int, tier config.ContextTier, concurrency int) {
			fmt.Fprintf(w, "[%d/%d] %-4s (%-6s) @ concurrency=%d ... ",
				index, total, tier.Label, tier.Category, concurrency)
		},
		OnScenarioDone: func(index, total int, s metrics.ScenarioSummary) {
			switch s.Status {
			case metrics.StatusOK, metrics.StatusPartial:
				fmt.Fprintf(w, "TTFT=%s | Prefill=%s tok/s | Decode=%.1f tok/s | Agg=%.1f tok/s | ITL p95=%s (%d/%d ok)\n",
					formatMS(s.TTFT.Mean),
					formatIntWithCommas(int(math.Round(s.PrefillTPS.Mean))),
					s.DecodeTPS.Mean,
					s.AggregateOutputTPS,
					formatMS(s.ITL.P95),
					s.SuccessfulRequests,
					s.TotalRequests,
				)
			case metrics.StatusContextLimit:
				fmt.Fprintf(w, "CTX LIMIT (%s)\n", compactOneLine(s.StatusDetail, 90))
			case metrics.StatusSkippedCtxLimit:
				fmt.Fprintf(w, "SKIPPED (%s)\n", compactOneLine(s.StatusDetail, 90))
			case metrics.StatusCancelled:
				fmt.Fprintln(w, "CANCELLED")
			default:
				fmt.Fprintf(w, "ERROR (%s)\n", compactOneLine(s.StatusDetail, 90))
			}
		},
	}
}

// PrintSummaryTable renders a concise aligned summary table to stdout after benchmarking completes.
func PrintSummaryTable(w io.Writer, rep *metrics.BenchmarkReport, htmlOutputPath string) {
	fmt.Fprintln(w)
	fmt.Fprintln(w, "=== Benchmark Summary ===")
	tw := tabwriter.NewWriter(w, 0, 0, 2, ' ', 0)
	fmt.Fprintln(tw, "CONTEXT\tTIER\tCONC\tSTATUS\tPROMPT\tTTFT MEAN\tTTFT P95\tPREFILL (t/s)\tDECODE (t/s)\tAGG OUT (t/s)\tITL P95\tMAX STALL\tE2E MEAN")
	for _, s := range rep.Scenarios {
		if s.SuccessfulRequests > 0 {
			fmt.Fprintf(tw, "%s\t%s\t%d\t%s\t%s\t%s\t%s\t%s\t%.1f\t%.1f\t%s\t%s\t%s\n",
				s.ContextLabel,
				s.ContextCategory,
				s.Concurrency,
				statusLabel(s.Status),
				formatIntWithCommas(int(math.Round(s.AvgPromptTokens))),
				formatMS(s.TTFT.Mean),
				formatMS(s.TTFT.P95),
				formatIntWithCommas(int(math.Round(s.PrefillTPS.Mean))),
				s.DecodeTPS.Mean,
				s.AggregateOutputTPS,
				formatMS(s.ITL.P95),
				formatMS(s.MaxStallMS),
				formatMS(s.E2E.Mean),
			)
		} else {
			fmt.Fprintf(tw, "%s\t%s\t%d\t%s\t-\t-\t-\t-\t-\t-\t-\t-\t-\n",
				s.ContextLabel,
				s.ContextCategory,
				s.Concurrency,
				statusLabel(s.Status),
			)
		}
	}
	_ = tw.Flush()

	fmt.Fprintln(w)
	if rep.KPIs.PeakDecodeTPS > 0 {
		fmt.Fprintf(w, "Peak Decode Speed   : %.1f tok/s (%s)\n", rep.KPIs.PeakDecodeTPS, rep.KPIs.PeakDecodeScenario)
		fmt.Fprintf(w, "Peak Prefill Speed  : %s tok/s (%s)\n", formatIntWithCommas(int(math.Round(rep.KPIs.PeakPrefillTPS))), rep.KPIs.PeakPrefillScenario)
		fmt.Fprintf(w, "Peak Aggregate Out  : %.1f tok/s (%s)\n", rep.KPIs.PeakAggregateTPS, rep.KPIs.PeakAggregateScenario)
		fmt.Fprintf(w, "Max Verified Context: %s (%s target tokens)\n", rep.KPIs.MaxVerifiedContextLabel, formatIntWithCommas(rep.KPIs.MaxVerifiedContextTokens))
	}
	if htmlOutputPath != "" {
		fmt.Fprintf(w, "HTML Report Saved   : %s\n", htmlOutputPath)
	}
}

func compactOneLine(s string, max int) string {
	s = strings.Join(strings.Fields(s), " ")
	if len(s) <= max {
		return s
	}
	return s[:max] + "..."
}
