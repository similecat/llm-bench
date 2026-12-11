package prompt

import (
	"crypto/rand"
	"encoding/hex"
	"fmt"
	"math"
	"strings"
)

// DefaultCharsPerToken is the baseline BPE approximation for English technical prose.
const DefaultCharsPerToken = 4.0

// SystemPrompt is kept concise and constant across benchmark tiers.
const SystemPrompt = "You are a senior systems architect performing an in-depth technical review. Provide detailed, structured, continuous prose."

// Generator constructs realistic, memory-efficient prompts sized to target token counts
// up to 1M+ tokens, optionally injecting unique nonces to prevent KV prefix caching.
type Generator struct {
	allowCache    bool
	charsPerToken float64
	sessionSalt   string
}

// NewGenerator creates a prompt generator with the given cache policy and chars-per-token ratio.
func NewGenerator(allowCache bool, charsPerToken float64) *Generator {
	if charsPerToken <= 0 {
		charsPerToken = DefaultCharsPerToken
	}
	var saltBytes [6]byte
	_, _ = rand.Read(saltBytes[:])
	return &Generator{
		allowCache:    allowCache,
		charsPerToken: charsPerToken,
		sessionSalt:   hex.EncodeToString(saltBytes[:]),
	}
}

// SetCharsPerToken updates the calibrated characters-per-token ratio.
func (g *Generator) SetCharsPerToken(ratio float64) {
	if ratio >= 1.5 && ratio <= 8.0 {
		g.charsPerToken = ratio
	}
}

// CharsPerToken returns the active characters-per-token ratio.
func (g *Generator) CharsPerToken() float64 {
	return g.charsPerToken
}

// CalibrationSample returns a representative ~600-token prose block for optional /tokenize calibration.
func (g *Generator) CalibrationSample() string {
	var b strings.Builder
	b.Grow(3000)
	for i := 0; i < 6; i++ {
		b.WriteString(corpusParagraphs[i%len(corpusParagraphs)])
		b.WriteString("\n\n")
	}
	return b.String()
}

// Build generates (systemPrompt, userPrompt, estimatedPromptTokens) targeting targetTokens.
// Pre-allocates the exact builder capacity to avoid quadratic memory growth for 256K/1M prompts.
func (g *Generator) Build(targetTokens int, maxOutputTokens int, requestSeq int64) (string, string, int) {
	if targetTokens < 16 {
		targetTokens = 16
	}

	// Reserve ~16 tokens for chat template role/framing overhead.
	const chatTemplateOverheadTokens = 16
	sysTokens := int(math.Ceil(float64(len(SystemPrompt)) / g.charsPerToken))
	userTargetTokens := targetTokens - sysTokens - chatTemplateOverheadTokens
	if userTargetTokens < 16 {
		userTargetTokens = 16
	}

	targetChars := int(math.Round(float64(userTargetTokens) * g.charsPerToken))

	var header string
	if g.allowCache {
		header = "Technical Architecture Dossier — Continuous Reference Corpus\n\n"
	} else {
		header = fmt.Sprintf(
			"[Run-ID: %s-%06d] Unique Technical Architecture Dossier (Cold Prefill Evaluation)\n\n",
			g.sessionSalt, requestSeq,
		)
	}

	footer := fmt.Sprintf(
		"\n\nTask: Write a comprehensive, uninterrupted technical synthesis covering the architectural trade-offs, memory hierarchy bottlenecks, scheduling strategies, and reliability guarantees discussed across the dossier above. Aim for a thorough response of at least %d tokens without meta-commentary or early truncation.",
		maxOutputTokens,
	)

	var b strings.Builder
	b.Grow(targetChars + 512)
	b.WriteString(header)

	bodyBudget := targetChars - len(header) - len(footer)
	if bodyBudget > 0 {
		startIdx := 0
		if !g.allowCache {
			startIdx = int(requestSeq % int64(len(corpusParagraphs)))
		}
		sectionNum := 1
		n := len(corpusParagraphs)
		for b.Len()-len(header) < bodyBudget {
			p := corpusParagraphs[(startIdx+sectionNum-1)%n]
			prefix := fmt.Sprintf("Section %d.%d — ", sectionNum, (sectionNum*7)%13+1)
			remaining := bodyBudget - (b.Len() - len(header))
			if remaining <= len(prefix)+16 {
				// Trim cleanly to the remaining budget on a word boundary when possible.
				snippet := p
				if len(snippet) > remaining {
					snippet = trimToWordBoundary(snippet, remaining)
				}
				b.WriteString(snippet)
				break
			}
			b.WriteString(prefix)
			if len(prefix)+len(p)+2 <= remaining {
				b.WriteString(p)
				b.WriteString("\n\n")
			} else {
				avail := remaining - len(prefix)
				b.WriteString(trimToWordBoundary(p, avail))
				break
			}
			sectionNum++
		}
	}

	b.WriteString(footer)
	userPrompt := b.String()
	estimatedTotal := int(math.Round(float64(len(SystemPrompt)+len(userPrompt))/g.charsPerToken)) + chatTemplateOverheadTokens
	return SystemPrompt, userPrompt, estimatedTotal
}

func trimToWordBoundary(s string, maxLen int) string {
	if maxLen <= 0 {
		return ""
	}
	if len(s) <= maxLen {
		return s
	}
	cut := s[:maxLen]
	if idx := strings.LastIndexByte(cut, ' '); idx > maxLen/2 {
		return cut[:idx]
	}
	return cut
}

// corpusParagraphs contains varied realistic English technical prose so BPE tokenizers
// encounter natural vocabulary distributions instead of degenerate repetition.
var corpusParagraphs = []string{
	"Modern transformer inference splits sharply into two hardware-bound regimes: prompt prefill and autoregressive token decode. During prefill, matrix multiplications operate over large sequence batches and achieve high arithmetic intensity, saturating GPU tensor cores and compute units. Once the first output token is emitted, decode switches to memory-bandwidth-bound execution because every generated token must stream model weights and the accumulated key-value cache from high-bandwidth memory or unified RAM.",
	"As context windows scale from four thousand tokens toward one million tokens, the key-value cache becomes the dominant capacity and bandwidth bottleneck. Grouped-query attention and multi-head latent attention reduce KV memory footprints significantly, while paged attention allocates non-contiguous physical memory blocks to eliminate external fragmentation across concurrent request slots.",
	"Quantization formats such as INT4, FP8, and mixed-precision k-quants trade minimal perplexity degradation for dramatic reductions in memory traffic. When evaluating local engines on desktop GPUs or Apple Silicon unified memory, weight dequantization overhead must be balanced against effective DRAM throughput so that decode latency remains predictable under sustained load.",
	"Continuous batching schedulers interleave prefill chunks from newly arriving prompts with ongoing decode steps from active requests. Without chunked prefill, a single long-context prompt of sixty-four thousand tokens can stall decode steps for every concurrent client, causing severe tail spikes in inter-token latency and degrading perceived responsiveness.",
	"Distributed storage engines rely on log-structured merge trees to convert random write workloads into sequential disk appends. Compaction workers asynchronously merge sorted string tables across levels, balancing write amplification against read amplification and space overhead while maintaining snapshot isolation through multi-version concurrency control.",
	"High-throughput HTTP streaming proxies must avoid excessive buffering when forwarding server-sent events from local inference backends. Disabling Nagle's algorithm and flushing chunks immediately after each token ensures that client-observed time-to-first-token and inter-token jitter accurately reflect inference kernel timing rather than transport batching artifacts.",
	"Kernel-level memory allocators segregate allocations into size classes to minimize lock contention across multi-core processors. Thread-local caches satisfy small allocations in nanoseconds, falling back to central arenas only when slabs are exhausted or reclaimed during periodic scavenging cycles.",
	"Speculative decoding accelerates autoregressive generation by pairing a lightweight draft model with a full-sized target verifier. The draft model proposes several candidate tokens sequentially, and the target model verifies all candidates in a single parallel forward pass, guaranteeing mathematically identical output distributions when rejection sampling is applied.",
	"FlashAttention restructures scaled dot-product attention into tiled blocks that reside inside fast on-chip SRAM, avoiding materialization of the quadratic attention score matrix in off-chip DRAM. This IO-aware formulation reduces memory usage from quadratic to linear in sequence length while accelerating long-context prefill by multiple factors.",
	"Consensus protocols such as Raft separate leader election from log replication to simplify correctness proofs and operational debugging. Followers grant votes only to candidates whose logs are at least as up-to-date as their own, and committed entries survive arbitrary network partitions as long as a strict majority quorum remains reachable.",
	"Optimizing compilers construct static single assignment intermediate representations to simplify dataflow analyses like constant propagation, dead code elimination, and global value numbering. Register allocators then map virtual values onto finite physical registers via graph coloring or linear scan heuristics, inserting spill code only on low-frequency paths.",
	"Network congestion control algorithms estimate bottleneck link capacity and propagation delay to keep queues shallow while maintaining high utilization. Delay-sensitive controllers react early to rising round-trip times, preventing bufferbloat that would otherwise inflate tail latencies for interactive RPC streams.",
	"Relational query optimizers evaluate join orders and physical access paths using dynamic programming over cardinality histograms. Skewed attribute distributions or correlated predicates can mislead cost models into choosing nested-loop joins over hash joins, making adaptive runtime re-optimization valuable for complex analytical queries.",
	"Prefix caching stores computed KV cache blocks keyed by cryptographic hashes of prompt token prefixes. Repeated system instructions, few-shot exemplars, and shared document contexts can skip redundant prefill computation entirely, reducing time-to-first-token by an order of magnitude when cache hit rates are high.",
	"Zero-copy serialization formats align struct fields directly to wire representations so readers can traverse nested records without heap allocations or parsing loops. Schema evolution remains safe through forward-compatible field tables and optional default values.",
	"Observability pipelines correlate distributed traces, structured logs, and high-cardinality metrics using propagated trace context headers. Tail-based sampling retains anomalous slow requests and error traces while downsampling healthy traffic to keep storage and indexing costs bounded.",
	"Operating system virtual memory subsystems translate virtual addresses through multi-level page tables accelerated by translation lookaside buffers. Transparent huge pages reduce TLB misses for large contiguous tensor buffers, improving memory access latency during CPU-offloaded matrix operations.",
	"Vector databases combine hierarchical navigable small-world graphs with product quantization to answer approximate nearest-neighbor queries over millions of high-dimensional embeddings in milliseconds. Tuning graph degree and search beam width exposes a smooth trade-off between recall accuracy and query latency.",
	"Hardware thermal management dynamically scales boost clocks when package power or junction temperature approaches design limits. Long benchmark runs with repeated multi-minute prefills can trigger thermal throttling, making iteration variance and late-run speed drift important signals when evaluating sustained workstation performance.",
	"Lock-free ring buffers enable single-producer single-consumer telemetry queues with minimal synchronization overhead. By padding head and tail indices onto separate cache lines, implementations avoid false sharing that would otherwise cause costly cache-coherency invalidations between CPU cores.",
	"Cryptographic transport protocols perform ephemeral elliptic-curve key exchanges to guarantee forward secrecy, followed by authenticated encryption with associated data for bulk record protection. Hardware AES and SHA extensions keep TLS encryption overhead negligible compared to neural network inference latency.",
	"Garbage-collected runtimes trade deterministic deallocation for developer productivity and memory safety. Pre-allocating large request buffers and reusing scratch slices prevents heap spikes during long-context stress tests, ensuring benchmark harness overhead never contaminates server latency measurements.",
	"Container runtimes isolate process namespaces, network stacks, and resource cgroups while sharing the host kernel. GPU passthrough plugins expose device nodes and compute libraries into containers without virtualization penalties, allowing reproducible inference deployments across workstations and clusters.",
	"Numerical stability in mixed-precision neural networks depends on careful accumulation in higher precision formats during reductions such as layer normalization and softmax. Subtle rounding errors compound across dozens of transformer layers and hundreds of thousands of positional embeddings if rotary frequencies lose precision.",
}
