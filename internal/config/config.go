package config

import (
	"errors"
	"flag"
	"fmt"
	"io"
	"math"
	"net/url"
	"os"
	"strconv"
	"strings"
	"time"
)

// DefaultEndpoint is the default local LLM inference server address.
const DefaultEndpoint = "http://127.0.0.1:8080/"

// DefaultContexts defines the default context length tiers.
const DefaultContexts = "4k,16k,64k,256k,1m"

// ContextTier describes one prompt context length tier to benchmark.
type ContextTier struct {
	Label        string `json:"label"`
	Category     string `json:"category"` // Short, Medium, Long
	TargetTokens int    `json:"target_tokens"`
}

// Config holds all runtime benchmark configuration.
type Config struct {
	Endpoint       string        `json:"endpoint"`
	APIKey         string        `json:"-"`
	Model          string        `json:"model"`
	Contexts       []ContextTier `json:"contexts"`
	Concurrency    []int         `json:"concurrency"`
	MaxTokens      int           `json:"max_tokens"`
	Iterations     int           `json:"iterations"`
	Warmup         int           `json:"warmup"`
	Timeout        time.Duration `json:"timeout"`
	Temperature    float64       `json:"temperature"`
	AllowCache     bool          `json:"allow_cache"`
	StopOnCtxLimit bool          `json:"stop_on_ctx_limit"`
	OutputPath     string        `json:"output_path"`
	DryRun         bool          `json:"dry_run"`
}

// ParseFlags parses CLI arguments into a validated Config.
func ParseFlags(args []string, stderr io.Writer) (*Config, error) {
	fs := flag.NewFlagSet("llm-bench", flag.ContinueOnError)
	if stderr != nil {
		fs.SetOutput(stderr)
	}

	var (
		endpoint       string
		apiKey         string
		model          string
		contextsSpec   string
		concurSpec     string
		maxTokens      int
		iterations     int
		warmup         int
		timeout        time.Duration
		temperature    float64
		allowCache     bool
		stopOnCtxLimit bool
		outputPath     string
		dryRun         bool
	)

	fs.StringVar(&endpoint, "endpoint", DefaultEndpoint, "Base URL of the local OpenAI-compatible inference server")
	fs.StringVar(&apiKey, "api-key", "", "Optional Bearer API key (falls back to OPENAI_API_KEY env var)")
	fs.StringVar(&model, "model", "", "Model ID to benchmark (auto-discovered via /v1/models if omitted)")
	fs.StringVar(&contextsSpec, "contexts", DefaultContexts, "Comma-separated context token tiers (e.g. 4k,16k,64k,256k,1m)")
	fs.StringVar(&concurSpec, "concurrency", "1", "Comma-separated concurrency levels (e.g. 1 or 1,2,4)")
	fs.IntVar(&maxTokens, "max-tokens", 256, "Maximum output tokens to generate per request")
	fs.IntVar(&iterations, "iterations", 3, "Measured rounds per (context, concurrency) scenario")
	fs.IntVar(&warmup, "warmup", 1, "Unmeasured warmup requests before benchmarking")
	fs.DurationVar(&timeout, "timeout", 30*time.Minute, "Per-request timeout (increase for very large contexts on slow hardware)")
	fs.Float64Var(&temperature, "temperature", 0.0, "Sampling temperature")
	fs.BoolVar(&allowCache, "allow-cache", false, "Allow server KV prefix caching across requests (default false injects unique prefix nonces)")
	fs.BoolVar(&stopOnCtxLimit, "stop-on-ctx-limit", true, "Automatically skip larger context tiers when a smaller tier exceeds server context limits")
	fs.StringVar(&outputPath, "output", "", "Output HTML report file path (default llm-bench-report-<timestamp>.html)")
	fs.BoolVar(&dryRun, "dry-run", false, "Probe server, detect model/capabilities, and display planned scenarios without running")

	if err := fs.Parse(args); err != nil {
		return nil, err
	}

	normEndpoint, err := NormalizeEndpoint(endpoint)
	if err != nil {
		return nil, fmt.Errorf("invalid --endpoint: %w", err)
	}

	if apiKey == "" {
		apiKey = strings.TrimSpace(os.Getenv("OPENAI_API_KEY"))
	}

	contexts, err := ParseContexts(contextsSpec)
	if err != nil {
		return nil, fmt.Errorf("invalid --contexts: %w", err)
	}

	concurrency, err := ParseConcurrency(concurSpec)
	if err != nil {
		return nil, fmt.Errorf("invalid --concurrency: %w", err)
	}

	if maxTokens < 2 {
		return nil, errors.New("--max-tokens must be at least 2 to measure decode speed")
	}
	if iterations < 1 {
		return nil, errors.New("--iterations must be at least 1")
	}
	if warmup < 0 {
		return nil, errors.New("--warmup must be >= 0")
	}
	if timeout <= 0 {
		return nil, errors.New("--timeout must be > 0")
	}
	if temperature < 0 || temperature > 2 {
		return nil, errors.New("--temperature must be between 0 and 2")
	}

	if outputPath == "" {
		outputPath = fmt.Sprintf("llm-bench-report-%s.html", time.Now().Format("20060102-150405"))
	}

	return &Config{
		Endpoint:       normEndpoint,
		APIKey:         apiKey,
		Model:          strings.TrimSpace(model),
		Contexts:       contexts,
		Concurrency:    concurrency,
		MaxTokens:      maxTokens,
		Iterations:     iterations,
		Warmup:         warmup,
		Timeout:        timeout,
		Temperature:    temperature,
		AllowCache:     allowCache,
		StopOnCtxLimit: stopOnCtxLimit,
		OutputPath:     outputPath,
		DryRun:         dryRun,
	}, nil
}

// NormalizeEndpoint validates and cleans an HTTP(S) base URL.
func NormalizeEndpoint(raw string) (string, error) {
	trimmed := strings.TrimSpace(raw)
	if trimmed == "" {
		return "", errors.New("endpoint cannot be empty")
	}
	if !strings.Contains(trimmed, "://") {
		trimmed = "http://" + trimmed
	}
	u, err := url.Parse(trimmed)
	if err != nil {
		return "", err
	}
	if u.Scheme != "http" && u.Scheme != "https" {
		return "", fmt.Errorf("unsupported scheme %q (expected http or https)", u.Scheme)
	}
	if u.Host == "" {
		return "", errors.New("endpoint host is required")
	}
	u.Path = strings.TrimRight(u.Path, "/")
	return u.String(), nil
}

// ParseContexts parses comma-separated token sizes such as "4k,16k,64k,256k,1m".
// K uses 1024 and M uses 1024*1024 to match standard LLM context window conventions.
func ParseContexts(spec string) ([]ContextTier, error) {
	parts := strings.Split(spec, ",")
	tiers := make([]ContextTier, 0, len(parts))
	seen := make(map[int]bool, len(parts))

	for _, raw := range parts {
		tokenStr := strings.TrimSpace(raw)
		if tokenStr == "" {
			continue
		}
		tokens, label, err := parseTokenSize(tokenStr)
		if err != nil {
			return nil, fmt.Errorf("tier %q: %w", tokenStr, err)
		}
		if tokens < 16 {
			return nil, fmt.Errorf("tier %q: must be at least 16 tokens", tokenStr)
		}
		if seen[tokens] {
			continue
		}
		seen[tokens] = true
		tiers = append(tiers, ContextTier{
			Label:        label,
			Category:     CategorizeContext(tokens),
			TargetTokens: tokens,
		})
	}
	if len(tiers) == 0 {
		return nil, errors.New("at least one context tier is required")
	}
	return tiers, nil
}

func parseTokenSize(s string) (int, string, error) {
	lower := strings.ToLower(strings.TrimSpace(s))
	multiplier := 1.0
	suffix := ""
	switch {
	case strings.HasSuffix(lower, "k"):
		multiplier = 1024
		suffix = "K"
		lower = strings.TrimSuffix(lower, "k")
	case strings.HasSuffix(lower, "m"):
		multiplier = 1024 * 1024
		suffix = "M"
		lower = strings.TrimSuffix(lower, "m")
	}
	val, err := strconv.ParseFloat(lower, 64)
	if err != nil || math.IsNaN(val) || math.IsInf(val, 0) || val <= 0 {
		return 0, "", fmt.Errorf("invalid token count %q", s)
	}
	tokens := int(math.Round(val * multiplier))
	if tokens <= 0 {
		return 0, "", fmt.Errorf("token count must be positive")
	}
	if suffix != "" {
		if val == math.Trunc(val) {
			return tokens, fmt.Sprintf("%d%s", int(val), suffix), nil
		}
		return tokens, fmt.Sprintf("%g%s", val, suffix), nil
	}
	return tokens, FormatTokenLabel(tokens), nil
}

// FormatTokenLabel produces a concise display label for a token count.
func FormatTokenLabel(tokens int) string {
	if tokens >= 1024*1024 && tokens%(1024*1024) == 0 {
		return fmt.Sprintf("%dM", tokens/(1024*1024))
	}
	if tokens >= 1024 && tokens%1024 == 0 {
		return fmt.Sprintf("%dK", tokens/1024)
	}
	return strconv.Itoa(tokens)
}

// CategorizeContext classifies a context length into Short, Medium, or Long.
func CategorizeContext(tokens int) string {
	switch {
	case tokens <= 4096:
		return "Short"
	case tokens <= 65536:
		return "Medium"
	default:
		return "Long"
	}
}

// ParseConcurrency parses comma-separated positive integers such as "1,2,4".
func ParseConcurrency(spec string) ([]int, error) {
	parts := strings.Split(spec, ",")
	levels := make([]int, 0, len(parts))
	seen := make(map[int]bool, len(parts))
	for _, raw := range parts {
		s := strings.TrimSpace(raw)
		if s == "" {
			continue
		}
		n, err := strconv.Atoi(s)
		if err != nil || n < 1 {
			return nil, fmt.Errorf("invalid concurrency level %q (must be integer >= 1)", s)
		}
		if seen[n] {
			continue
		}
		seen[n] = true
		levels = append(levels, n)
	}
	if len(levels) == 0 {
		return nil, errors.New("at least one concurrency level is required")
	}
	return levels, nil
}
