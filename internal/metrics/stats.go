package metrics

import (
	"math"
	"sort"
	"time"
)

// Distribution holds summary statistics and percentiles for a numeric metric.
type Distribution struct {
	Count  int     `json:"count"`
	Mean   float64 `json:"mean"`
	Min    float64 `json:"min"`
	P50    float64 `json:"p50"`
	P90    float64 `json:"p90"`
	P95    float64 `json:"p95"`
	P99    float64 `json:"p99"`
	Max    float64 `json:"max"`
	StdDev float64 `json:"std_dev"`
}

// RequestResult stores all measured metrics for one individual completion request.
type RequestResult struct {
	Index                 int     `json:"index"`
	WorkerID              int     `json:"worker_id"`
	Success               bool    `json:"success"`
	HTTPStatus            int     `json:"http_status"`
	Error                 string  `json:"error,omitempty"`
	IsContextLimitError   bool    `json:"is_context_limit_error,omitempty"`
	FinishReason          string  `json:"finish_reason,omitempty"`
	EstimatedPromptTokens int     `json:"estimated_prompt_tokens"`
	PromptTokens          int     `json:"prompt_tokens"`
	CompletionTokens      int     `json:"completion_tokens"`
	CompletionTokensExact bool    `json:"completion_tokens_exact"`
	TTFTMS                float64 `json:"ttft_ms"`
	TimeToFirstContentMS  float64 `json:"time_to_first_content_ms"`
	E2EMS                 float64 `json:"e2e_ms"`
	DecodeDurationMS      float64 `json:"decode_duration_ms"`
	PrefillTPS            float64 `json:"prefill_tps"`
	DecodeTPS             float64 `json:"decode_tps"`
	MeanITLMS             float64 `json:"mean_itl_ms"`
	P95ITLMS              float64 `json:"p95_itl_ms"`
	MaxStallMS            float64 `json:"max_stall_ms"`
	ReasoningChunks       int     `json:"reasoning_chunks"`
	ContentChunks         int     `json:"content_chunks"`
	ServerPromptTPS       float64 `json:"server_prompt_tps,omitempty"`
	ServerDecodeTPS       float64 `json:"server_decode_tps,omitempty"`

	// RawITLsMS is retained only in-memory for scenario-wide ITL percentile aggregation.
	RawITLsMS []float64 `json:"-"`
}

// ScenarioStatus categorizes the execution outcome of one (Context x Concurrency) scenario.
type ScenarioStatus string

const (
	StatusOK              ScenarioStatus = "ok"
	StatusPartial         ScenarioStatus = "partial"
	StatusContextLimit    ScenarioStatus = "context_limit"
	StatusSkippedCtxLimit ScenarioStatus = "skipped_ctx_limit"
	StatusError           ScenarioStatus = "error"
	StatusCancelled       ScenarioStatus = "cancelled"
)

// ScenarioSummary aggregates all requests in one (ContextTier x Concurrency) scenario.
type ScenarioSummary struct {
	ContextLabel          string          `json:"context_label"`
	ContextCategory       string          `json:"context_category"`
	TargetContextTokens   int             `json:"target_context_tokens"`
	Concurrency           int             `json:"concurrency"`
	Status                ScenarioStatus  `json:"status"`
	StatusDetail          string          `json:"status_detail,omitempty"`
	TotalRequests         int             `json:"total_requests"`
	SuccessfulRequests    int             `json:"successful_requests"`
	FailedRequests        int             `json:"failed_requests"`
	SuccessRate           float64         `json:"success_rate"`
	WallClockSeconds      float64         `json:"wall_clock_seconds"`
	AvgPromptTokens       float64         `json:"avg_prompt_tokens"`
	AvgCompletionTokens   float64         `json:"avg_completion_tokens"`
	TotalPromptTokens     int             `json:"total_prompt_tokens"`
	TotalCompletionTokens int             `json:"total_completion_tokens"`
	TTFT                  Distribution    `json:"ttft_ms"`
	E2E                   Distribution    `json:"e2e_ms"`
	ITL                   Distribution    `json:"itl_ms"`
	MaxStallMS            float64         `json:"max_stall_ms"`
	PrefillTPS            Distribution    `json:"prefill_tps"`
	DecodeTPS             Distribution    `json:"decode_tps"`
	AggregateOutputTPS    float64         `json:"aggregate_output_tps"`
	AggregateTotalTPS     float64         `json:"aggregate_total_tps"`
	RequestsPerSecond     float64         `json:"requests_per_second"`
	ServerPrefillTPS      float64         `json:"server_prefill_tps,omitempty"`
	ServerDecodeTPS       float64         `json:"server_decode_tps,omitempty"`
	FinishReasons         map[string]int  `json:"finish_reasons,omitempty"`
	Requests              []RequestResult `json:"requests,omitempty"`

	// Scaling metrics relative to the shortest successful context at the same concurrency.
	TTFTScaleVsBaseline float64 `json:"ttft_scale_vs_baseline,omitempty"`
	DecodeRetentionPct  float64 `json:"decode_retention_pct,omitempty"`
	PrefillRetentionPct float64 `json:"prefill_retention_pct,omitempty"`
}

// ConfigSummary records the run settings embedded in the final report.
type ConfigSummary struct {
	Contexts       []string `json:"contexts"`
	Concurrency    []int    `json:"concurrency"`
	MaxTokens      int      `json:"max_tokens"`
	Iterations     int      `json:"iterations"`
	Warmup         int      `json:"warmup"`
	Timeout        string   `json:"timeout"`
	Temperature    float64  `json:"temperature"`
	AllowCache     bool     `json:"allow_cache"`
	StopOnCtxLimit bool     `json:"stop_on_ctx_limit"`
}

// ExecutiveKPIs holds top-level highlights for the HTML dashboard and terminal summary.
type ExecutiveKPIs struct {
	BaselineContextLabel     string  `json:"baseline_context_label"`
	BaselineTTFTMS           float64 `json:"baseline_ttft_ms"`
	BaselineDecodeTPS        float64 `json:"baseline_decode_tps"`
	BaselinePrefillTPS       float64 `json:"baseline_prefill_tps"`
	PeakDecodeTPS            float64 `json:"peak_decode_tps"`
	PeakDecodeScenario       string  `json:"peak_decode_scenario"`
	PeakPrefillTPS           float64 `json:"peak_prefill_tps"`
	PeakPrefillScenario      string  `json:"peak_prefill_scenario"`
	PeakAggregateTPS         float64 `json:"peak_aggregate_tps"`
	PeakAggregateScenario    string  `json:"peak_aggregate_scenario"`
	MaxVerifiedContextLabel  string  `json:"max_verified_context_label"`
	MaxVerifiedContextTokens int     `json:"max_verified_context_tokens"`
	TotalRequests            int     `json:"total_requests"`
	SuccessfulRequests       int     `json:"successful_requests"`
	OverallSuccessRate       float64 `json:"overall_success_rate"`
}

// BenchmarkReport is the complete structured result of a benchmark execution.
type BenchmarkReport struct {
	GeneratedAt         time.Time         `json:"generated_at"`
	DurationSeconds     float64           `json:"duration_seconds"`
	Interrupted         bool              `json:"interrupted"`
	Endpoint            string            `json:"endpoint"`
	Model               string            `json:"model"`
	ServerHeader        string            `json:"server_header,omitempty"`
	ServerMaxContext    int               `json:"server_max_context,omitempty"`
	ServerTotalSlots    int               `json:"server_total_slots,omitempty"`
	TokenizerCalibrated bool              `json:"tokenizer_calibrated"`
	CharsPerToken       float64           `json:"chars_per_token"`
	ClientOS            string            `json:"client_os"`
	ClientArch          string            `json:"client_arch"`
	ClientCPUs          int               `json:"client_cpus"`
	GoVersion           string            `json:"go_version"`
	ConfigSummary       ConfigSummary     `json:"config"`
	Scenarios           []ScenarioSummary `json:"scenarios"`
	KPIs                ExecutiveKPIs     `json:"kpis"`
}

// ComputeDistribution computes summary statistics and linear-interpolated percentiles.
func ComputeDistribution(values []float64) Distribution {
	n := len(values)
	if n == 0 {
		return Distribution{}
	}
	sorted := make([]float64, n)
	copy(sorted, values)
	sort.Float64s(sorted)

	var sum float64
	for _, v := range sorted {
		sum += v
	}
	mean := sum / float64(n)

	var variance float64
	for _, v := range sorted {
		d := v - mean
		variance += d * d
	}
	stddev := math.Sqrt(variance / float64(n))

	return Distribution{
		Count:  n,
		Mean:   mean,
		Min:    sorted[0],
		P50:    percentile(sorted, 50),
		P90:    percentile(sorted, 90),
		P95:    percentile(sorted, 95),
		P99:    percentile(sorted, 99),
		Max:    sorted[n-1],
		StdDev: stddev,
	}
}

func percentile(sorted []float64, p float64) float64 {
	n := len(sorted)
	if n == 0 {
		return 0
	}
	if n == 1 {
		return sorted[0]
	}
	rank := (p / 100.0) * float64(n-1)
	lower := int(math.Floor(rank))
	upper := int(math.Ceil(rank))
	if lower == upper {
		return sorted[lower]
	}
	frac := rank - float64(lower)
	return sorted[lower] + frac*(sorted[upper]-sorted[lower])
}

// SummarizeScenario aggregates per-request measurements into a ScenarioSummary.
func SummarizeScenario(
	contextLabel string,
	contextCategory string,
	targetTokens int,
	concurrency int,
	wallClock time.Duration,
	requests []RequestResult,
) ScenarioSummary {
	summary := ScenarioSummary{
		ContextLabel:        contextLabel,
		ContextCategory:     contextCategory,
		TargetContextTokens: targetTokens,
		Concurrency:         concurrency,
		TotalRequests:       len(requests),
		WallClockSeconds:    wallClock.Seconds(),
		FinishReasons:       make(map[string]int),
		Requests:            requests,
	}

	var (
		ttfts         []float64
		e2es          []float64
		itls          []float64
		prefillTPS    []float64
		decodeTPS     []float64
		srvPrefillSum float64
		srvPrefillCnt int
		srvDecodeSum  float64
		srvDecodeCnt  int
		ctxLimitFails int
		firstErr      string
	)

	for _, r := range requests {
		if !r.Success {
			summary.FailedRequests++
			if r.IsContextLimitError {
				ctxLimitFails++
			}
			if firstErr == "" && r.Error != "" {
				firstErr = r.Error
			}
			summary.FinishReasons["error"]++
			continue
		}

		summary.SuccessfulRequests++
		summary.TotalPromptTokens += r.PromptTokens
		summary.TotalCompletionTokens += r.CompletionTokens
		ttfts = append(ttfts, r.TTFTMS)
		e2es = append(e2es, r.E2EMS)
		if r.PrefillTPS > 0 {
			prefillTPS = append(prefillTPS, r.PrefillTPS)
		}
		if r.DecodeTPS > 0 {
			decodeTPS = append(decodeTPS, r.DecodeTPS)
		}
		if r.MaxStallMS > summary.MaxStallMS {
			summary.MaxStallMS = r.MaxStallMS
		}
		if len(r.RawITLsMS) > 0 {
			itls = append(itls, r.RawITLsMS...)
		} else if r.MeanITLMS > 0 {
			itls = append(itls, r.MeanITLMS)
		}
		if r.ServerPromptTPS > 0 {
			srvPrefillSum += r.ServerPromptTPS
			srvPrefillCnt++
		}
		if r.ServerDecodeTPS > 0 {
			srvDecodeSum += r.ServerDecodeTPS
			srvDecodeCnt++
		}
		reason := r.FinishReason
		if reason == "" {
			reason = "unknown"
		}
		summary.FinishReasons[reason]++
	}

	if summary.TotalRequests > 0 {
		summary.SuccessRate = (float64(summary.SuccessfulRequests) / float64(summary.TotalRequests)) * 100.0
	}

	switch {
	case summary.SuccessfulRequests == summary.TotalRequests && summary.TotalRequests > 0:
		summary.Status = StatusOK
	case summary.SuccessfulRequests > 0:
		summary.Status = StatusPartial
		summary.StatusDetail = firstErr
	case ctxLimitFails > 0:
		summary.Status = StatusContextLimit
		summary.StatusDetail = firstErr
	default:
		summary.Status = StatusError
		summary.StatusDetail = firstErr
	}

	if summary.SuccessfulRequests > 0 {
		summary.AvgPromptTokens = float64(summary.TotalPromptTokens) / float64(summary.SuccessfulRequests)
		summary.AvgCompletionTokens = float64(summary.TotalCompletionTokens) / float64(summary.SuccessfulRequests)
		summary.TTFT = ComputeDistribution(ttfts)
		summary.E2E = ComputeDistribution(e2es)
		summary.ITL = ComputeDistribution(itls)
		summary.PrefillTPS = ComputeDistribution(prefillTPS)
		summary.DecodeTPS = ComputeDistribution(decodeTPS)
		if wallClock > 0 {
			sec := wallClock.Seconds()
			summary.AggregateOutputTPS = float64(summary.TotalCompletionTokens) / sec
			summary.AggregateTotalTPS = float64(summary.TotalPromptTokens+summary.TotalCompletionTokens) / sec
			summary.RequestsPerSecond = float64(summary.SuccessfulRequests) / sec
		}
		if srvPrefillCnt > 0 {
			summary.ServerPrefillTPS = srvPrefillSum / float64(srvPrefillCnt)
		}
		if srvDecodeCnt > 0 {
			summary.ServerDecodeTPS = srvDecodeSum / float64(srvDecodeCnt)
		}
	}

	return summary
}

// ComputeScalingAndKPIs populates context-scaling comparisons and top-level ExecutiveKPIs.
func ComputeScalingAndKPIs(report *BenchmarkReport) {
	if report == nil {
		return
	}

	// Find shortest successful context baseline per concurrency level.
	type baseline struct {
		tokens     int
		ttftMean   float64
		decodeMean float64
		prefill    float64
	}
	baselines := make(map[int]baseline)

	for _, sc := range report.Scenarios {
		if sc.SuccessfulRequests == 0 {
			continue
		}
		cur, exists := baselines[sc.Concurrency]
		if !exists || sc.TargetContextTokens < cur.tokens {
			baselines[sc.Concurrency] = baseline{
				tokens:     sc.TargetContextTokens,
				ttftMean:   sc.TTFT.Mean,
				decodeMean: sc.DecodeTPS.Mean,
				prefill:    sc.PrefillTPS.Mean,
			}
		}
	}

	var kpis ExecutiveKPIs
	bestBaselineConc := math.MaxInt
	bestBaselineTokens := math.MaxInt

	for i := range report.Scenarios {
		sc := &report.Scenarios[i]
		kpis.TotalRequests += sc.TotalRequests
		kpis.SuccessfulRequests += sc.SuccessfulRequests

		if sc.SuccessfulRequests == 0 {
			continue
		}

		if base, ok := baselines[sc.Concurrency]; ok {
			if base.ttftMean > 0 {
				sc.TTFTScaleVsBaseline = sc.TTFT.Mean / base.ttftMean
			}
			if base.decodeMean > 0 {
				sc.DecodeRetentionPct = (sc.DecodeTPS.Mean / base.decodeMean) * 100.0
			}
			if base.prefill > 0 {
				sc.PrefillRetentionPct = (sc.PrefillTPS.Mean / base.prefill) * 100.0
			}
		}

		label := sc.ContextLabel
		if sc.Concurrency > 1 {
			label = sc.ContextLabel + " @ C=" + itoa(sc.Concurrency)
		}

		if sc.Concurrency < bestBaselineConc ||
			(sc.Concurrency == bestBaselineConc && sc.TargetContextTokens < bestBaselineTokens) {
			bestBaselineConc = sc.Concurrency
			bestBaselineTokens = sc.TargetContextTokens
			kpis.BaselineContextLabel = sc.ContextLabel
			kpis.BaselineTTFTMS = sc.TTFT.Mean
			kpis.BaselineDecodeTPS = sc.DecodeTPS.Mean
			kpis.BaselinePrefillTPS = sc.PrefillTPS.Mean
		}

		if sc.DecodeTPS.Mean > kpis.PeakDecodeTPS {
			kpis.PeakDecodeTPS = sc.DecodeTPS.Mean
			kpis.PeakDecodeScenario = label
		}
		if sc.PrefillTPS.Mean > kpis.PeakPrefillTPS {
			kpis.PeakPrefillTPS = sc.PrefillTPS.Mean
			kpis.PeakPrefillScenario = label
		}
		if sc.AggregateOutputTPS > kpis.PeakAggregateTPS {
			kpis.PeakAggregateTPS = sc.AggregateOutputTPS
			kpis.PeakAggregateScenario = label
		}
		if sc.TargetContextTokens > kpis.MaxVerifiedContextTokens {
			kpis.MaxVerifiedContextTokens = sc.TargetContextTokens
			kpis.MaxVerifiedContextLabel = sc.ContextLabel
		}
	}

	if kpis.TotalRequests > 0 {
		kpis.OverallSuccessRate = (float64(kpis.SuccessfulRequests) / float64(kpis.TotalRequests)) * 100.0
	}
	report.KPIs = kpis
}

func itoa(n int) string {
	if n == 0 {
		return "0"
	}
	var buf [20]byte
	i := len(buf)
	for n > 0 {
		i--
		buf[i] = byte('0' + n%10)
		n /= 10
	}
	return string(buf[i:])
}
