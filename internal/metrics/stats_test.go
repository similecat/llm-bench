package metrics

import (
	"math"
	"testing"
	"time"
)

func TestComputeDistributionPercentiles(t *testing.T) {
	d := ComputeDistribution([]float64{10, 20, 30, 40, 50})
	if d.Count != 5 || d.Mean != 30 || d.Min != 10 || d.Max != 50 {
		t.Fatalf("unexpected basic stats: %+v", d)
	}
	if d.P50 != 30 {
		t.Errorf("P50 = %v, want 30", d.P50)
	}
	if math.Abs(d.P95-48.0) > 1e-9 {
		t.Errorf("P95 = %v, want 48", d.P95)
	}
	if math.Abs(d.StdDev-math.Sqrt(200)) > 1e-6 {
		t.Errorf("StdDev = %v, want %v", d.StdDev, math.Sqrt(200))
	}
}

func TestSummarizeScenarioAndScalingKPIs(t *testing.T) {
	s4k := SummarizeScenario("4K", "Short", 4096, 1, 4*time.Second, []RequestResult{
		{
			Index: 1, Success: true, PromptTokens: 4096, CompletionTokens: 200,
			TTFTMS: 200, E2EMS: 2200, DecodeDurationMS: 2000,
			PrefillTPS: 20480, DecodeTPS: 99.5, MaxStallMS: 18,
			RawITLsMS: []float64{10, 11, 18}, FinishReason: "length",
		},
		{
			Index: 2, Success: true, PromptTokens: 4096, CompletionTokens: 200,
			TTFTMS: 220, E2EMS: 2220, DecodeDurationMS: 2000,
			PrefillTPS: 18618, DecodeTPS: 100.5, MaxStallMS: 22,
			RawITLsMS: []float64{9, 10, 22}, FinishReason: "length",
		},
	})

	s64k := SummarizeScenario("64K", "Medium", 65536, 1, 10*time.Second, []RequestResult{
		{
			Index: 1, Success: true, PromptTokens: 65536, CompletionTokens: 200,
			TTFTMS: 4200, E2EMS: 8200, DecodeDurationMS: 4000,
			PrefillTPS: 15603, DecodeTPS: 50.0, MaxStallMS: 45,
			RawITLsMS: []float64{20, 25, 45}, FinishReason: "length",
		},
	})

	rep := &BenchmarkReport{
		Scenarios: []ScenarioSummary{s4k, s64k},
	}
	ComputeScalingAndKPIs(rep)

	if rep.Scenarios[0].TTFTScaleVsBaseline != 1.0 || rep.Scenarios[0].DecodeRetentionPct != 100.0 {
		t.Errorf("baseline scaling mismatch: %+v", rep.Scenarios[0])
	}
	if math.Abs(rep.Scenarios[1].TTFTScaleVsBaseline-20.0) > 1e-6 {
		t.Errorf("64K TTFT scale = %v, want 20.0", rep.Scenarios[1].TTFTScaleVsBaseline)
	}
	if math.Abs(rep.Scenarios[1].DecodeRetentionPct-50.0) > 1e-6 {
		t.Errorf("64K Decode retention = %v, want 50.0", rep.Scenarios[1].DecodeRetentionPct)
	}
	if rep.KPIs.MaxVerifiedContextLabel != "64K" || rep.KPIs.PeakDecodeTPS != 100.0 {
		t.Errorf("unexpected KPIs: %+v", rep.KPIs)
	}
	if s4k.AggregateOutputTPS != 100.0 {
		t.Errorf("AggregateOutputTPS = %v, want 100.0", s4k.AggregateOutputTPS)
	}
}
