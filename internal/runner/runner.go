package runner

import (
	"context"
	"fmt"
	"runtime"
	"sync"
	"sync/atomic"
	"time"

	"llm-bench/internal/client"
	"llm-bench/internal/config"
	"llm-bench/internal/metrics"
	"llm-bench/internal/prompt"
)

// ProgressCallbacks allows callers (such as the CLI terminal printer) to observe live benchmark progress.
type ProgressCallbacks struct {
	OnProbeComplete func(info *client.ServerInfo)
	OnWarmupStart   func(count int)
	OnWarmupDone    func(succeeded, total int)
	OnScenarioStart func(index, total int, tier config.ContextTier, concurrency int)
	OnScenarioDone  func(index, total int, summary metrics.ScenarioSummary)
}

// Runner orchestrates server probing, warmup, and scenario execution.
type Runner struct {
	cfg *config.Config
	cli *client.Client
	gen *prompt.Generator
	cb  ProgressCallbacks
	seq atomic.Int64
}

// New creates a Runner.
func New(cfg *config.Config, cli *client.Client, gen *prompt.Generator, cb *ProgressCallbacks) *Runner {
	var callbacks ProgressCallbacks
	if cb != nil {
		callbacks = *cb
	}
	return &Runner{
		cfg: cfg,
		cli: cli,
		gen: gen,
		cb:  callbacks,
	}
}

// Run executes the full benchmark plan and returns a populated BenchmarkReport.
// If ctx is cancelled mid-run (e.g. Ctrl+C), completed scenarios are still returned with Interrupted=true.
func (r *Runner) Run(ctx context.Context) (*metrics.BenchmarkReport, error) {
	runStart := time.Now()

	info, err := r.cli.Probe(ctx, r.cfg.Model, r.gen.CalibrationSample())
	if err != nil {
		return nil, err
	}
	if info.TokenizerCalibrated && info.CharsPerToken > 0 {
		r.gen.SetCharsPerToken(info.CharsPerToken)
	}
	if r.cb.OnProbeComplete != nil {
		r.cb.OnProbeComplete(info)
	}

	ctxLabels := make([]string, len(r.cfg.Contexts))
	for i, c := range r.cfg.Contexts {
		ctxLabels[i] = c.Label
	}

	report := &metrics.BenchmarkReport{
		GeneratedAt:         time.Now(),
		Endpoint:            info.Endpoint,
		Model:               info.Model,
		ServerHeader:        info.ServerHeader,
		ServerMaxContext:    info.MaxContextTokens,
		ServerTotalSlots:    info.TotalSlots,
		TokenizerCalibrated: info.TokenizerCalibrated,
		CharsPerToken:       r.gen.CharsPerToken(),
		ClientOS:            runtime.GOOS,
		ClientArch:          runtime.GOARCH,
		ClientCPUs:          runtime.NumCPU(),
		GoVersion:           runtime.Version(),
		ConfigSummary: metrics.ConfigSummary{
			Contexts:       ctxLabels,
			Concurrency:    append([]int(nil), r.cfg.Concurrency...),
			MaxTokens:      r.cfg.MaxTokens,
			Iterations:     r.cfg.Iterations,
			Warmup:         r.cfg.Warmup,
			Timeout:        r.cfg.Timeout.String(),
			Temperature:    r.cfg.Temperature,
			AllowCache:     r.cfg.AllowCache,
			StopOnCtxLimit: r.cfg.StopOnCtxLimit,
		},
	}

	if r.cfg.DryRun {
		report.DurationSeconds = time.Since(runStart).Seconds()
		return report, nil
	}

	// Warmup phase (unmeasured) to load model weights and initialize KV caches.
	if r.cfg.Warmup > 0 && ctx.Err() == nil {
		if r.cb.OnWarmupStart != nil {
			r.cb.OnWarmupStart(r.cfg.Warmup)
		}
		warmOK := 0
		warmMaxTok := 32
		if r.cfg.MaxTokens < warmMaxTok {
			warmMaxTok = r.cfg.MaxTokens
		}
		for i := 0; i < r.cfg.Warmup; i++ {
			if ctx.Err() != nil {
				break
			}
			sysP, userP, _ := r.gen.Build(256, warmMaxTok, r.seq.Add(1))
			reqCtx, cancel := context.WithTimeout(ctx, r.cfg.Timeout)
			sm := r.cli.StreamChatCompletion(reqCtx, client.ChatRequest{
				Model:        info.Model,
				SystemPrompt: sysP,
				UserPrompt:   userP,
				MaxTokens:    warmMaxTok,
				Temperature:  r.cfg.Temperature,
			})
			cancel()
			if sm.Error == "" {
				warmOK++
			}
		}
		if r.cb.OnWarmupDone != nil {
			r.cb.OnWarmupDone(warmOK, r.cfg.Warmup)
		}
	}

	totalScenarios := len(r.cfg.Concurrency) * len(r.cfg.Contexts)
	scenarioIdx := 0

	// Track the smallest context size that hit a hard server context limit at base concurrency.
	globalCtxLimitTokens := 0
	globalCtxLimitLabel := ""

	for _, conc := range r.cfg.Concurrency {
		concCtxLimitTokens := globalCtxLimitTokens
		concCtxLimitLabel := globalCtxLimitLabel

		for _, tier := range r.cfg.Contexts {
			if ctx.Err() != nil {
				report.Interrupted = true
				break
			}
			scenarioIdx++

			if r.cb.OnScenarioStart != nil {
				r.cb.OnScenarioStart(scenarioIdx, totalScenarios, tier, conc)
			}

			if r.cfg.StopOnCtxLimit && concCtxLimitTokens > 0 && tier.TargetTokens >= concCtxLimitTokens {
				skipped := metrics.ScenarioSummary{
					ContextLabel:        tier.Label,
					ContextCategory:     tier.Category,
					TargetContextTokens: tier.TargetTokens,
					Concurrency:         conc,
					Status:              metrics.StatusSkippedCtxLimit,
					StatusDetail:        fmt.Sprintf("Skipped automatically: %s tier exceeded server context limit", concCtxLimitLabel),
				}
				report.Scenarios = append(report.Scenarios, skipped)
				if r.cb.OnScenarioDone != nil {
					r.cb.OnScenarioDone(scenarioIdx, totalScenarios, skipped)
				}
				continue
			}

			summary := r.runScenario(ctx, info.Model, tier, conc)
			if ctx.Err() != nil && summary.SuccessfulRequests == 0 {
				summary.Status = metrics.StatusCancelled
				summary.StatusDetail = "Cancelled by user"
				report.Interrupted = true
			}

			if summary.Status == metrics.StatusContextLimit {
				if concCtxLimitTokens == 0 || tier.TargetTokens < concCtxLimitTokens {
					concCtxLimitTokens = tier.TargetTokens
					concCtxLimitLabel = tier.Label
				}
				if conc == r.cfg.Concurrency[0] {
					if globalCtxLimitTokens == 0 || tier.TargetTokens < globalCtxLimitTokens {
						globalCtxLimitTokens = tier.TargetTokens
						globalCtxLimitLabel = tier.Label
					}
				}
			}

			report.Scenarios = append(report.Scenarios, summary)
			if r.cb.OnScenarioDone != nil {
				r.cb.OnScenarioDone(scenarioIdx, totalScenarios, summary)
			}
		}

		if report.Interrupted {
			break
		}
	}

	report.GeneratedAt = time.Now()
	report.DurationSeconds = time.Since(runStart).Seconds()
	metrics.ComputeScalingAndKPIs(report)
	return report, nil
}

func (r *Runner) runScenario(ctx context.Context, model string, tier config.ContextTier, concurrency int) metrics.ScenarioSummary {
	totalReqs := r.cfg.Iterations * concurrency
	results := make([]metrics.RequestResult, 0, totalReqs)
	var totalWallClock time.Duration
	reqNum := 0

	for iter := 0; iter < r.cfg.Iterations; iter++ {
		if ctx.Err() != nil {
			break
		}

		// Pre-build prompts for this wave so prompt generation overhead never skews timing.
		type preparedPrompt struct {
			index   int
			worker  int
			sys     string
			user    string
			estToks int
		}
		wave := make([]preparedPrompt, concurrency)
		for w := 0; w < concurrency; w++ {
			reqNum++
			sysP, userP, est := r.gen.Build(tier.TargetTokens, r.cfg.MaxTokens, r.seq.Add(1))
			wave[w] = preparedPrompt{
				index:   reqNum,
				worker:  w + 1,
				sys:     sysP,
				user:    userP,
				estToks: est,
			}
		}

		waveResults := make([]metrics.RequestResult, concurrency)
		startGate := make(chan struct{})
		var wg sync.WaitGroup
		wg.Add(concurrency)

		for w := 0; w < concurrency; w++ {
			wp := wave[w]
			go func(slot int, p preparedPrompt) {
				defer wg.Done()
				<-startGate
				reqCtx, cancel := context.WithTimeout(ctx, r.cfg.Timeout)
				defer cancel()
				sm := r.cli.StreamChatCompletion(reqCtx, client.ChatRequest{
					Model:        model,
					SystemPrompt: p.sys,
					UserPrompt:   p.user,
					MaxTokens:    r.cfg.MaxTokens,
					Temperature:  r.cfg.Temperature,
				})
				waveResults[slot] = toRequestResult(p.index, p.worker, p.estToks, sm)
			}(w, wp)
		}

		waveStart := time.Now()
		close(startGate)
		wg.Wait()
		totalWallClock += time.Since(waveStart)

		results = append(results, waveResults...)

		// If every request in the first wave hit a hard context-length error, avoid repeating identical failing waves.
		if iter == 0 && allContextLimitErrors(waveResults) {
			break
		}
	}

	return metrics.SummarizeScenario(
		tier.Label,
		tier.Category,
		tier.TargetTokens,
		concurrency,
		totalWallClock,
		results,
	)
}

func allContextLimitErrors(rs []metrics.RequestResult) bool {
	if len(rs) == 0 {
		return false
	}
	for _, r := range rs {
		if r.Success || !r.IsContextLimitError {
			return false
		}
	}
	return true
}

func toRequestResult(index, workerID, estPromptTokens int, sm client.StreamMetrics) metrics.RequestResult {
	res := metrics.RequestResult{
		Index:                 index,
		WorkerID:              workerID,
		HTTPStatus:            sm.HTTPStatus,
		Error:                 sm.Error,
		IsContextLimitError:   sm.IsContextLimitError,
		FinishReason:          sm.FinishReason,
		EstimatedPromptTokens: estPromptTokens,
		PromptTokens:          sm.PromptTokens,
		CompletionTokens:      sm.CompletionTokens,
		CompletionTokensExact: sm.CompletionTokensFromUsage,
		TTFTMS:                durationMS(sm.TTFT),
		TimeToFirstContentMS:  durationMS(sm.TimeToFirstContent),
		E2EMS:                 durationMS(sm.E2E),
		DecodeDurationMS:      durationMS(sm.DecodeDuration),
		ReasoningChunks:       sm.ReasoningChunkCount,
		ContentChunks:         sm.ContentChunkCount,
	}

	if res.PromptTokens == 0 {
		res.PromptTokens = estPromptTokens
	}

	if sm.Error != "" {
		res.Success = false
		return res
	}
	res.Success = true

	if sm.TTFT > 0 && res.PromptTokens > 0 {
		res.PrefillTPS = float64(res.PromptTokens) / sm.TTFT.Seconds()
	}

	// Standard decode speed: (output_tokens - 1) / decode_duration because token #1 is part of TTFT.
	if res.CompletionTokens > 1 && sm.DecodeDuration > 0 {
		res.DecodeTPS = float64(res.CompletionTokens-1) / sm.DecodeDuration.Seconds()
	} else if res.CompletionTokens > 0 && sm.E2E > sm.TTFT {
		res.DecodeTPS = float64(res.CompletionTokens) / (sm.E2E - sm.TTFT).Seconds()
	}

	if len(sm.ITLs) > 0 {
		itlsMS := make([]float64, len(sm.ITLs))
		var maxStall float64
		for i, d := range sm.ITLs {
			ms := durationMS(d)
			itlsMS[i] = ms
			if ms > maxStall {
				maxStall = ms
			}
		}
		dist := metrics.ComputeDistribution(itlsMS)
		res.MeanITLMS = dist.Mean
		res.P95ITLMS = dist.P95
		res.MaxStallMS = maxStall
		res.RawITLsMS = itlsMS
	}

	if sm.ServerTimings != nil {
		res.ServerPromptTPS = sm.ServerTimings.PromptPerSecond
		res.ServerDecodeTPS = sm.ServerTimings.PredictedPerSecond
	}

	return res
}

func durationMS(d time.Duration) float64 {
	return float64(d) / float64(time.Millisecond)
}
