# Rust CPU Inference Engine — Project Pack

**Project:** Independent native Rust CPU inference library  
**Platform:** Linux, x86-64 and AArch64  
**Model container:** GGUF first  
**Primary objective:** Maximize correct LLM prompt-processing (prefill) throughput  
**Secondary objective:** Competitive autoregressive generation performance  
**Distribution:** Rust library / SDK; CLI utilities for inspection and benchmarking  
**GPU:** Out of scope for the initial project

## Documents

- [PROJECT_PLAN.md](PROJECT_PLAN.md) — goals, scope, architecture, workstreams, dependencies, risks and delivery strategy.
- [ROADMAP.md](ROADMAP.md) — staged releases, milestones, exit criteria and sequencing.
- [IMPLEMENTATION_SPEC.md](IMPLEMENTATION_SPEC.md) — crate layout, interfaces, data flow and technical decisions.
- [KERNEL_PLAN.md](KERNEL_PLAN.md) — kernel inventory, implementation order, dispatch and optimization strategy.
- [BENCHMARK_PROTOCOL.md](BENCHMARK_PROTOCOL.md) — reproducible comparison protocol against llama.cpp.
- [TEST_PLAN.md](TEST_PLAN.md) — correctness, compatibility, portability, safety and performance acceptance tests.
- [SPRINT_01.md](SPRINT_01.md) — first 10-working-day sprint with tasks and deliverables.
- [DECISIONS_AND_RISKS.md](DECISIONS_AND_RISKS.md) — decision register, assumptions, risks and mitigations.

## Project rules

1. Never claim a kernel, instruction set or acceleration path was used unless runtime dispatch confirms it.
2. Keep a correct scalar implementation as the reference for every optimized operation.
3. Do not silently reinterpret unsupported GGUF tensor types or model architectures.
4. Benchmark against an optimized, pinned llama.cpp build using equivalent inputs and settings.
5. Report prefill and generation separately.
6. Treat model files as untrusted input and validate all offsets, lengths and arithmetic.
7. Do not claim support for a model architecture until its complete execution path passes integration tests.
8. Keep the core inference library independent of HTTP servers, Python and mandatory C++ inference runtimes.

## Status

The documents define the project plan. Workspace foundations, hardware discovery, checked tensor views, scalar FP32 kernels, bounded GGUF inspection, memory foundations, deterministic dispatch and verified microbenchmarks are implemented; model execution and performance targets have not been achieved. See the implementation status below for verified scope.

## Development

The Sprint 01 foundation is implemented. See the [sprint review](docs/SPRINT_01_REPORT.md)
for qualification evidence, API boundaries and known limitations. Install Rust
using rustup, then run:

```sh
cargo check --workspace --locked
cargo fmt --all --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test --workspace --locked
```

The toolchain is pinned in `rust-toolchain.toml`. See
[CONTRIBUTING.md](CONTRIBUTING.md) for all checks and the unsafe-code policy, and
[implementation status](docs/IMPLEMENTATION_STATUS.md) for completed scope and
next steps. One FP32 `stories260K` checkpoint is qualified by an ignored test;
general checkpoint support and executable architecture-registry entries are not
implemented.

Inspect this machine as JSON:

```sh
cargo run -p rci-hardware --example inspect-hardware --locked
```

See [hardware discovery](docs/HARDWARE_DISCOVERY.md) for field meanings and
platform limitations.

Tensor shapes, strides, alignment and borrowed views are available in
`rci-tensor`; see [tensor contracts](docs/TENSOR_CONTRACTS.md) for examples,
supported types and validation rules.

Scalar FP32 elementwise, dot, GEMM/GEMV and RMSNorm references are available in
`rci-kernels::scalar`; see [scalar kernels](docs/SCALAR_KERNELS.md) for their
numerical contracts and current limits.

Inspect an unpacked GGUF model directory as JSON:

```sh
cargo run -p rci-gguf --example inspect-model --locked -- /path/to/model.gguf
```

See [GGUF inspection](docs/GGUF_INSPECTION.md) for limits and supported tensor
types. Q4_0, Q4_1, Q5_0, Q5_1 and Q8_0 directories are recognized and sized;
execution covers all five formats. F32, F16 and BF16 tensors can also travel
through the packed path as unquantized fallbacks when their row width is not
block aligned. Other quantized types are not implemented.

`rci-memory` provides file storage, aligned scratch bytes, arenas and advisory
memory admission; see [memory foundations](docs/MEMORY_FOUNDATIONS.md) for
mapping safety requirements and current limits.

The built-in kernel registry dispatches forty-nine scalar operations, including
format-specific packed dot, matvec, matmul and embedding, with eligibility
diagnostics. Inspect its compiled kernels
and an executed dot product:

```sh
cargo run -p rci-kernels --example inspect-kernels --locked
```

See [kernel registry](docs/KERNEL_REGISTRY.md) for selection and fallback rules.

Measure a synthetic FP32 kernel and emit JSON:

```sh
cargo run --release -p rci-bench --locked -- gemm --m 32 --k 64 --n 32
cargo bench -p rci-bench --bench scalar --locked
```

See [benchmark harness](docs/BENCHMARK_HARNESS.md) for report fields, timing
scope and limits. These commands measure kernels; model inference is pending.

The first M1 runtime slice adds contiguous owning tensors and checked sequential
FP32 execution plans. Run a synthetic projection/residual graph:

```sh
cargo run -p rci-runtime --example synthetic-plan --locked
```

See [initial runtime core](docs/RUNTIME_CORE.md) for IDs, shape inference, payload
budgets, lifetime analysis, exact-shape buffer reuse and synchronous sessions
with explicit reset. Model execution is pending.

A larger synthetic normalization/projection/gating/residual graph and explicit
single-worker configuration are also available:

```sh
cargo run -p rci-runtime --example synthetic-feed-forward --locked
```

The graph is checked against independent f64 mathematics. Direct/session execution uses one calling-thread worker. A bounded request pool
can run independent graphs on multiple workers:

```sh
cargo run -p rci-runtime --example pooled-requests --locked
```

The request pool enforces an aggregate payload reservation budget across queued
work, active requests and retained results. A diagnostic scaling command emits
JSON with verified outputs and build/environment provenance:

```sh
cargo run --release -p rci-bench --example pool-scaling --locked
```

See the [benchmark guide](docs/BENCHMARK_HARNESS.md) for its timing scope and limits.

Abstract decoder metadata, vocabulary/token-ID validation and tokenizer contracts
are available, with a synthetic UTF-8 byte tokenizer for fixtures:

```sh
cargo run -p rci-model --example token-boundary --locked
```

See [model/token interfaces](docs/MODEL_TOKEN_INTERFACES.md). `LlamaSpec` now
validates a complete Llama-family GGUF tensor map, dimensions, storage types and
tied/untied output for F32/F16/BF16 and all supported quantized types. It does
not decode weights. A
separate bounded decoder turns one validated tensor range into row-major FP32
storage:

```sh
cargo run -p rci-model --example decode-tensor --locked
```

`LlamaSpec::load_weights` then decodes a whole validated map into owning FP32
weights under an aggregate byte budget, including tied/untied output handling.
`LlamaSpec::load_packed` instead borrows validated packed projection matrices
without FP32 expansion and decodes only normalization vectors. Packed tensors
may be Q4_0/Q4_1/Q5_0/Q5_1/Q8_0 or unquantized F32/F16/BF16 for rows whose
width is not block aligned.
See [weight decoding](docs/WEIGHT_DECODING.md) for accepted types, validation
order and the FP32-expansion limit.

`LlamaSpec::ffn_plan` builds a checked one-token residual FFN plan whose gate, up
and down projections are `QuantizedGemv` nodes over borrowed packed matrices.
`LlamaSpec::layer_plan` extends this to a full decoder layer with cached RoPE,
cache-backed attention, output projection and the residual FFN block.
`LlamaSpec::model_plan` starts at a packed token embedding, runs every block over
one shared per-layer KV cache and ends at vocabulary logits; `prefill`,
`greedy_decode` and `greedy_generate` reuse that plan for incremental prompt
processing and single-token argmax decode; `sample_decode`/`sample_generate`
add seeded temperature, top-k, top-p and history-based penalties. The public
`LlamaDecoder` owns the reusable normalization buffers and packed-matrix
handles for one cache, exposing `prefill`, `step`, `position` and the
`greedy_decode`/`greedy_generate`/`sample_decode`/`sample_generate` methods; the
text adapter keeps one decoder across a stop-string loop instead of rebuilding
it.
`generate_text` adapts any caller-supplied tokenizer whose vocabulary size
matches the plan. `LlamaSpec::tokenizer_metadata()` exposes the GGUF token
strings, scores, token types and merges, and `LlamaSpec::sentence_piece_tokenizer()`
builds a reference SentencePiece-style BPE tokenizer with score-ranked merges,
dummy-prefix whitespace handling and `<0xXX>` byte fallback.
`Gpt2BpeTokenizer` provides GPT-2-style byte-level BPE with rank-ordered merges
and optional GPT-2 or Llama-3 chunk boundaries. Neither tokenizer applies
Unicode normalization; SentencePiece still omits model-family normalization.
RoPE
parameters are derived from optional `llama.rope.*` metadata through
`LlamaSpec::rope_config()`, with `rope_config_with_layout` for interleaved
pairing. Linear, YaRN and fixed dynamic-NTK scaling and explicit frequency
multipliers are supported; the attention scale remains explicit. See
[Llama planning](docs/LLAMA_PLANNING.md) for input contracts, packed order and
current scope. `LlamaSpec::batch_plan` and `prefill_batch` process a fixed-size
prompt in one graph execution; `prefill_batch_for` builds a plan for any
nonempty prompt length per call, `LlamaBatchPlanCache` reuses plans by token
count in bounded LRU order, provides cached greedy/sampled generation, and
`greedy_generate_batched` / `sample_generate_batched` continue from a batch
plan's final prompt row. The architecture registry still has no
executable entries; in-graph dynamic resizing and model-family tokenizer
normalization remain pending.

Execution plans also accept separate bounded u32 token inputs for embedding,
SiLU/SwiGLU and masked softmax nodes. Run a synthetic token-scoring graph:

```sh
cargo run -p rci-runtime --example token-scores --locked
```

Plans can also execute borrowed quantized projections through
`Operator::QuantizedGemv` and `execute_with_packed` without decoding weights into
plan-owned FP32 storage. See [runtime contracts](docs/RUNTIME_CORE.md) for packed
binding rules, token namespaces, ownership and payload accounting. A complete
synthetic decoder is available below; checkpoint inference is pending.

A direct scalar causal MHA/GQA/MQA reference is available with explicit position
ranges and caller-owned scratch; see [causal attention](docs/CAUSAL_ATTENTION.md).
Attention dispatch is available in runtime plans with bounded scratch accounting.
A complete synthetic decoder forward pass is available:


```sh
cargo run -p rci-runtime --example synthetic-transformer --locked
```

It connects embeddings, RoPE, causal MHA/GQA/MQA attention, SwiGLU blocks and
final logits, validated against independent f64 mathematics. See
[synthetic transformer](docs/SYNTHETIC_TRANSFORMER.md) for scope and limits.

A bounded persistent KV cache stores populated key/value rows per layer and
exposes exactly the prefix that incremental decoding may attend to:

```sh
cargo run -p rci-attention --example kv-cache --locked
```

See [persistent KV cache](docs/KV_CACHE.md) for append atomicity, staged
transactions, capacity, rewind and reset semantics; `KvCache::rewind` supports
reusing a shared prompt prefix. `PagedKvCache` adds lazily allocated block
storage behind the same `KvCacheAccess` trait; cached execution accepts either
backend and materializes the paged visible rows for the attention kernel.
Runtime plans can now use
`Operator::CachedAttention`, `Operator::CachedRope` and `execute_with_cache`,
`LlamaSpec::layer_plan` builds a one-layer decoder plan, `LlamaSpec::model_plan`
builds a full one-token decoder, `prefill`/`greedy_generate` run incremental
prompt and decode steps, fixed-size batched prefill plus variable-prompt
`prefill_batch_for` and a bounded batch-plan cache are available, seeded
sampling with penalties is available,
`MultiSequenceScheduler` owns independent flat or paged per-sequence KV caches,
interleaves prompt or decode rows under a configurable row budget, selects
tokens greedily or with the existing sampler, and can fork a committed prefix
(`fork_sequence`) by copying flat rows or sharing paged blocks with
copy-on-write, and `generate_text`
adapts caller tokenizers. Reference SentencePiece and GPT-2 BPE
tokenizers are available, including explicit GPT-2/Llama-3 byte-level chunk
boundaries. In-graph dynamic resizing and model-family tokenizer normalization
remain pending.

`rci-quant` decodes GGUF Q4_0/Q4_1/Q5_0/Q5_1/Q8_0 blocks, plus unquantized
F32/F16/BF16 fallbacks, and provides scalar dot, matvec and fused multi-token
matmul references:

```sh
cargo run -p rci-quant --example dequantize --locked
```

See [quantization blocks](docs/QUANTIZATION.md) for block layouts, GGUF type
sizing, kernel-registry dispatch and limits.
