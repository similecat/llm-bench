# llm-bench

A standalone, zero-dependency Go CLI tool for benchmarking local OpenAI-compatible LLM inference servers (`llama.cpp` / `llama-server`, vLLM, Ollama, LM Studio, SGLang, etc.) across short, medium, and ultra-long contexts (`4K`, `16K`, `64K`, `256K`, `1M`) and configurable concurrency levels, generating a self-contained offline HTML report with interactive SVG charts.

## Features

- **Single independent executable** — built purely with the Go standard library (no CGO, no runtime dependencies, HTML template embedded via `//go:embed`).
- **Configurable OpenAI-compatible endpoint** — defaults to `http://127.0.0.1:8080/`, auto-discovers the active model via `GET /v1/models`, and optionally probes `llama.cpp`'s `/props` (`n_ctx`, slots) and `/tokenize` (exact prompt token-ratio calibration).
- **Short to ultra-long context presets** — defaults to `4K, 16K, 64K, 256K, 1M` tokens with memory-efficient prose generation, anti-KV-cache nonces (for accurate cold TTFT), and automatic skipping of larger tiers when a server's `n_ctx` limit is exceeded.
- **Single-stream & concurrency scaling** — supports `--concurrency 1` (default) or multi-level sweeps such as `--concurrency 1,2,4`.
- **Comprehensive metrics suite**:
  - **TTFT (Time To First Token)**: Mean, P50, P90, P95, P99, Min, Max, StdDev (supports reasoning models emitting `reasoning_content` + `content`).
  - **Per-Request Decode Speed (tok/s)**: `(output_tokens - 1) / (t_last_token - t_first_token)`.
  - **Prefill / Prompt Processing Speed (tok/s)**: `prompt_tokens / TTFT`.
  - **ITL / TPOT (Inter-Token Latency)** & **Max Stall / Jitter (ms)**: P50, P95, P99 inter-chunk latency and worst single-token pause.
  - **End-to-End Latency (ms/s)** & **Request Throughput (RPS)**.
  - **Aggregate Output & Total Throughput (tok/s)**: System capacity across concurrent workers.
  - **Context Scaling Ratios**: TTFT multiplier and decode/prefill retention (%) vs shortest baseline context.
  - **Server-Reported Telemetry**: Captures `usage` (`stream_options.include_usage`) and optional `llama.cpp` `timings` alongside client-observed metrics.
- **Standalone offline HTML report**:
  - Executive KPI cards, interactive inline SVG charts with hover tooltips (including Linear/Log10 toggle for TTFT), full benchmark matrix, context scaling table, collapsible per-request raw traces, Light/Dark theme toggle, Print/PDF stylesheet, and client-side **Export JSON** / **Copy Markdown** actions.
  - Graceful `Ctrl+C` handling saves completed scenarios to the HTML report so partial runs are never lost.

## Build

```powershell
go build -trimpath -ldflags="-s -w" -o llm-bench.exe ./cmd/llm-bench
```

For Linux/macOS:

```bash
go build -trimpath -ldflags="-s -w" -o llm-bench ./cmd/llm-bench
```

## Usage Examples

```powershell
# Default benchmark against http://127.0.0.1:8080/ across 4K, 16K, 64K, 256K, 1M
.\llm-bench.exe

# Probe endpoint & preview planned scenarios without sending completions
.\llm-bench.exe --dry-run

# Benchmark a custom endpoint, specific context tiers, and concurrency scaling
.\llm-bench.exe --endpoint http://127.0.0.1:11434/v1 --model qwen3:32b --contexts 4k,16k,64k --concurrency 1,2,4 --output report.html

# Benchmark warm KV prefix-cache behavior (allow shared prompt prefix across runs)
.\llm-bench.exe --contexts 4k,16k,64k --allow-cache --iterations 5
```

## CLI Flags

| Flag | Default | Description |
| --- | --- | --- |
| `--endpoint` | `http://127.0.0.1:8080/` | Base URL of the local OpenAI-compatible server |
| `--model` | *(auto-detect)* | Model ID (auto-discovered via `/v1/models` if omitted) |
| `--api-key` | *(none)* | Optional Bearer API key (falls back to `OPENAI_API_KEY`) |
| `--contexts` | `4k,16k,64k,256k,1m` | Comma-separated target context token sizes (`k`=1024, `m`=1048576) |
| `--concurrency` | `1` | Comma-separated concurrent worker levels (e.g. `1,2,4`) |
| `--max-tokens` | `256` | Maximum output tokens to generate per request |
| `--iterations` | `3` | Measured waves/iterations per `(context, concurrency)` scenario |
| `--warmup` | `1` | Unmeasured warmup requests before timing begins |
| `--timeout` | `30m` | Per-request timeout (supports multi-minute ultra-long prefills) |
| `--temperature` | `0.0` | Sampling temperature |
| `--allow-cache` | `false` | Reuse identical prefixes across requests (default injects unique nonces for cold TTFT) |
| `--stop-on-ctx-limit` | `true` | Skip larger context tiers automatically after a tier exceeds server `n_ctx` |
| `--output` | `llm-bench-report-<timestamp>.html` | Output HTML report file path |
| `--dry-run` | `false` | Probe server metadata and print planned scenarios without running |
