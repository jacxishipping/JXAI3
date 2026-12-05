# Implementation status

## Sprint 01, Day 1

Created the thirteen crate boundaries proposed by IMPLEMENTATION_SPEC.md, with
minimal library targets and no external dependencies. Rust 1.85.0 is pinned to
exercise the proposed minimum compiler and edition 2024. Crate publishing is
disabled pending the open licensing decision. No inference API is exposed yet.

Linux CI covers formatting, Clippy, tests, documentation and release builds on
native x86-64 and AArch64 runners. CI results must be observed before claiming
both platforms pass. Empty crate test suites are infrastructure checks only.

## Day 1 local validation

On 2026-12-03, with Rust 1.85.0 on Linux x86-64, workspace check, formatting,
Clippy with warnings denied, test/doc-test harnesses, release build and docs
with warnings denied all passed. The scaffolds contain zero functional tests.
Native AArch64 validation remains pending CI execution.

Rust was absent from the environment; the validation toolchain was installed
under `/tmp/jxai2-cargo` and `/tmp/jxai2-rustup` without changing the user PATH.
To reuse it in this environment:

```sh
export RUSTUP_HOME=/tmp/jxai2-rustup
export CARGO_HOME=/tmp/jxai2-cargo
export PATH=/tmp/jxai2-cargo/bin:$PATH
```

## Sprint 01, Day 2

Implemented `rci-hardware` best-effort discovery and a JSON inspector. The report
includes CPU identity, feature evidence, compile-time feature settings, online
logical/physical cores, process parallelism, caches, host memory, kernel release
and NUMA nodes. Unknown values serialize as null. x86 uses safe raw-cpuid APIs
and Rust runtime detection; ARM uses Rust runtime detection for NEON/SVE/SVE2.
No project-owned unsafe code or optional SIMD kernels were added.

On 2026-12-03, Rust 1.85.0 Linux x86-64 workspace check, formatting, strict
Clippy, all seven hardware tests, release build, documentation and the JSON
inspector passed. An all-targets workspace check for AArch64 also passed;
native AArch64 execution is still pending CI/hardware. The lockfile now pins
serde, serde_json, raw-cpuid and their transitive dependencies; they build with
the pinned minimum compiler. See HARDWARE_DISCOVERY.md for interpretation limits.

## Sprint 01, Day 3

Implemented `rci-tensor`: checked shapes and byte spans, scalar dtype metadata,
nonnegative element strides, contiguous/strided layouts, alignment validation,
and borrowed immutable/mutable views. Metadata invariants are private. Mutable
views require a conservative nonoverlap proof. Quantized formats are explicit
unsupported placeholders; F16/BF16 currently have metadata only. No unsafe code
or runtime dependencies were added. See TENSOR_CONTRACTS.md for semantics.

On 2026-12-03, Rust 1.85.0 Linux x86-64 workspace checks, formatting, strict
Clippy, release build and documentation passed. All 20 hardware/tensor tests
and the tensor documentation example passed, including four property tests
for shape products, stride overflow, coordinate indexing and nonoverlap.
All-targets AArch64 cross-compilation passed; native ARM execution is pending.
Proptest 1.6.0 and its development-only dependencies are pinned in Cargo.lock.

## Sprint 01, Day 4

Implemented single-threaded FP32 reference addition, multiplication, scaling,
dot product, GEMM, GEMV and weighted RMSNorm in `rci-kernels::scalar`. Kernels
use validated tensor views and support explicit strided inputs and nonoverlapping
outputs. All rank/shape validation precedes writes; empty-reduction semantics
are defined. No unsafe code or external runtime dependency was added. See
SCALAR_KERNELS.md for numerical behavior and API limits.

On 2026-12-03, Rust 1.85.0 Linux x86-64 workspace checks, formatting, strict
Clippy, release build and documentation passed. All 30 hardware/tensor/kernel
tests and both documentation examples passed. Kernel checks include exact
fixtures and a 150-shape GEMM sweep against f64 sums, with GEMV comparisons.
All-targets AArch64 cross-compilation passed; native ARM execution is pending.
No optimized kernel dispatch or performance benchmark has been implemented.

## Sprint 01, Day 5

Implemented bounded little-endian GGUF v2/v3 header, metadata and tensor-directory
inspection plus a JSON inspect-model example. All metadata tags, bounded nested
arrays and eight unpacked tensor types are handled. Invalid ranges, overlapping
tensors, duplicate keys/names, overflow and unsupported quantized types fail
explicitly. No architecture execution or tensor decoding is claimed. Parser
limits bound directory, strings, values, nesting and counts. No unsafe code was
added. See GGUF_INSPECTION.md for the supported subset and format provenance.

On 2026-12-03, Rust 1.85.0 Linux x86-64 workspace checks, formatting, strict
Clippy, release build and documentation passed. All 43 tests and two existing
documentation examples passed. Thirteen GGUF tests cover malformed/truncated
fixtures, resource limits and two property tests. The JSON inspector matched an
independently encoded fixture and rejected its truncated form. All-targets
AArch64 cross-compilation passed; native ARM execution and sustained parser
fuzzing remain pending. No external model/checkpoint was loaded.

## Sprint 01, Day 6

Implemented `rci-memory` file mapping and safe owned reads, optional preload,
aligned zeroed byte workspaces, a bounded arena with disjoint live allocations,
checked memory estimates/admission and best-effort process RSS/page-fault metrics.
Mapping is an explicitly unsafe constructor requiring immutable backing files;
one documented unsafe block is isolated to the mapping module. The remaining
memory code is safe Rust. No model-loader integration or typed workspace views
are claimed. See MEMORY_FOUNDATIONS.md for contracts and limitations.

On 2026-12-03, Rust 1.85.0 Linux x86-64 workspace checks, formatting, strict
Clippy, release build and documentation passed. All 57 tests and four documentation
tests passed, including the arena borrow compile-fail check. All-targets AArch64
cross-compilation passed. Miri is unavailable on the pinned toolchain; native
ARM, sanitizers and independent unsafe-code review remain pending. Dependencies
memmap2 and development-only tempfile are locked and build on Rust 1.85.

## Foundation commit and CI

Committed and pushed Days 1–6 to origin/main as
`640beb067cff1c806285c2f06fad9efa71ab2f2d`. Both native Linux x86-64 and AArch64
CI jobs passed check, formatting, Clippy, tests, release build and docs:
[workflow run](https://github.com/jacxishipping/JXAI2/actions/runs/47176179393).
This supersedes earlier pending native ARM notes for that commit. Miri,
sanitizers and independent unsafe review remain unverified.

## Sprint 01, Day 7

Implemented an immutable built-in kernel registry, typed FP32 operation requests,
seven scalar descriptors with executable implementations, deterministic selection,
feature/layout/alignment/shape eligibility checks and JSON diagnostics. Shared
validation helpers keep direct scalar and dispatcher checks consistent. Only
compiled implementations can participate; no SIMD implementation is claimed.
The registry's hardware report now lists its compiled kernel IDs. See
KERNEL_REGISTRY.md and the inspect-kernels example for usage.

On 2026-12-03, Rust 1.85.0 Linux x86-64 workspace checks, formatting, strict
Clippy, release build and warning-free documentation passed. All 67 tests and
five documentation tests passed, including ten new dispatch tests. All-targets
AArch64 cross-compilation passed. The JSON inspector confirmed seven scalar
kernels and executed dot product 14. These Day 7 changes were subsequently pushed in `71f9862`; native ARM CI
passed as recorded below.

## Sprint 01, Day 8

Implemented `rci-bench` with a JSON GEMM/GEMV command, deterministic hashed
inputs, pre/post f64 reference checks, raw timing samples and latency/GFLOP/s
statistics. Reports include actual dispatch, hardware, process metrics, affinity,
compiler/build configuration, Git state and a compiled-source SHA-256. Six
Criterion workloads measure direct scalar paths; the JSON runner includes
registry overhead. A Criterion correctness smoke command is now part of CI.
No model inference or llama.cpp comparison is implemented. See
BENCHMARK_HARNESS.md for commands, schema interpretation and provenance limits.

On 2026-12-03, Rust 1.85.0 Linux x86-64 workspace checks, formatting, strict
Clippy, release build and docs passed. All 74 tests and six documentation tests
passed, with seven new harness tests. All-targets AArch64 cross-compilation,
six Criterion smoke cases, one timed Criterion case and release JSON GEMM/GEMV
measurements passed. Local reports are in target/benchmark-reports; timings are
diagnostic, without CPU isolation or a comparison engine. Native ARM execution
for Days 7–8 subsequently passed in remote CI as recorded below. Criterion 0.5.1 and SHA-256 dependencies
are locked and verified with Rust 1.85. These changes were committed and pushed as `71f9862`.

## Sprint 01, Day 9

Fixed aggregate nested-array reservation accounting and minimum encoded-payload
checks before GGUF allocations. Added regression tests, structured nested-array
properties with exact budgets, and a cross-crate owned GGUF → validated FP32 views
→ scalar GEMV integration test. Reviewed the production unsafe mapping boundary,
arena arithmetic and locked dependency tree. See [FOUNDATION_REVIEW.md](FOUNDATION_REVIEW.md)
for findings, commands and qualification gaps.

On 2026-12-03, pinned Rust 1.85.0 Linux x86-64 formatting, strict Clippy,
workspace tests (78 tests and six doctests), release build, warning-free docs
and all-target AArch64 cross-compilation passed. Three parser properties each
passed 10,000 cases. Native x86-64 and AArch64 CI passed for pushed Days 7–8
commit `71f9862`: [workflow run](https://github.com/jacxishipping/JXAI2/actions/runs/47184109619).
Day 9 was committed and pushed as `18000ca`; its native Linux x86-64 and
AArch64 CI both passed: [workflow run](https://github.com/jacxishipping/JXAI2/actions/runs/47204680604). Miri,
sanitizers, sustained coverage-guided fuzzing and independent unsafe review
remain unverified.

## Sprint 01, Day 10

Completed public-interface and crate-boundary review and clean-checkout checks
at `18000ca`. A new source clone and target directory passed all documented
checks, 78 tests/six doctests, release build, warning-free docs, all-target
AArch64 cross-compilation and all six Criterion smoke/timed workloads. Inspector
examples passed, including independently encoded valid/truncated GGUF fixtures.
Retained clean-revision JSON GEMM/GEMV reports (50 samples each), raw Criterion
samples/estimates and checksums in docs/baselines/18000ca. See the
[Sprint 01 report](SPRINT_01_REPORT.md) for results and limitations.

The foundation milestone is a provisional source snapshot. Cargo publishing
remains disabled with repository licensing unresolved. No complete inference,
stable API, SIMD, quantized execution or competitive performance is claimed.

## M1 — Owning tensors and initial execution plans

Implemented `OwnedTensor<T>` for contiguous native scalar storage, with exact
length validation, checked retained-capacity budgets, initialized fallible
payload allocation and borrowed checked views. Implemented immutable sequential
FP32 execution plans with single-assignment IDs, shape inference, forward/self
reference rejection, metadata/payload limits, actual input-capacity preflight,
private owning intermediates and successful per-node registry reports. All seven
existing scalar operations are supported; Dot results are rank-zero tensors.

The synthetic projection/residual example produces `[8, 12]` and squared norm
`208`, using 52 payload bytes with four reported scalar kernels. Inputs stay
read-only, repeated executions have fresh storage and failed executions expose
no partial result. All intermediates stay live until execution drop; buffer
reuse and session lifecycle are not implemented. See [RUNTIME_CORE.md](RUNTIME_CORE.md)
for APIs, budgets and limitations.

On 2026-12-03, Rust 1.85.0 Linux x86-64 workspace formatting, strict all-target
Clippy, 93 tests and nine doctests, release build, warning-free docs and
all-target AArch64 cross-compilation passed. Fifteen new tests and three new
doctests cover ownership, capacities, graph validation, all operations, repeated
execution, empty reductions and lifetimes. The runnable example matches its
expected values. No new unsafe code or external dependency was added. These M1
changes are local/uncommitted; native ARM execution awaits the next push/CI.
The pushed foundation tag's main/tag CI runs both passed at `ea1cbb0`.

## M1 — Lifetime analysis and intermediate buffer reuse

Added a deterministic exact-shape slot planner. Last-consumer analysis prevents
reuse while an operand is still read; selected outputs are pinned through the
end of execution. Plans expose read-only lifetime/slot diagnostics and logical
versus planned payload sizes. Execution borrows inputs and owns reusable slots,
checking actual capacities against the budget. No in-place operation, unsafe
code, dead-node elimination or reuse across executions was added.

A tested 100-node FP32 Scale chain needs 48 retained bytes (one input and two
alternating intermediate buffers), versus 1,616 logical bytes without reuse.
The 48-byte budget passes and 47 bytes fails. Six new tests cover chains,
output pinning, late/repeated consumers, exact-shape constraints, zero-byte
storage and 100 generated 40-node DAGs checked against an independent interpreter
without reuse. Each generated plan runs twice; shared-slot lifetimes must not
overlap. This is memory accounting evidence, not a performance speedup claim.

On 2026-12-03, pinned Rust 1.85.0 Linux x86-64 formatting, strict all-target
Clippy, 99 tests and nine doctests, release build, warning-free docs and
all-target AArch64 cross-compilation passed. M1 changes remain local/uncommitted;
native ARM execution awaits push/CI. See [RUNTIME_CORE.md](RUNTIME_CORE.md) for
budget semantics and the conservative planner's limits.

## M1 — Session lifecycle

Committed and pushed the owning tensor, execution-plan and buffer-reuse slices
as `f5ba009`. Native Linux x86-64 and AArch64 CI passed:
[workflow run](https://github.com/jacxishipping/JXAI2/actions/runs/47218504836).
This supersedes the earlier pending native ARM notes for those slices.

Added synchronous sessions borrowing an immutable plan/registry and owning each
run's input tensors, buffer slots and successful reports. Run/reset/drop have
explicit state and ownership contracts. A failed run clears previous success,
drops supplied inputs and partial results, and exposes no stale output. Sessions
can recover directly after failure. Reset releases all per-run container capacity;
no scratch payload is retained across runs. Direct and session execution share
the same validated implementation. No unsafe code or new dependency was added.

On 2026-12-03, pinned Rust 1.85.0 Linux x86-64 formatting, strict all-target
Clippy, 107 tests and eleven doctests, release build, warning-free docs and
all-target AArch64 cross-compilation passed. Eight new session tests include
200 changing-input runs, failed-run recovery, shared-plan independence on native
threads, and slot reuse/output pinning. New executable/compile-fail doctests
verify API use and output/reset borrowing. Session changes remain local and
uncommitted; their native ARM execution awaits push/CI.

## M1 — Worker policy and larger synthetic graph

Added validated explicit `WorkerConfig` and configurable direct/session entry
points. One calling-thread worker is implemented; zero and multiple workers
fail explicitly. Default entry points retain the same policy and execution
reports expose it. No internal worker pool or parallel speedup is claimed.

Added a three-layer synthetic feed-forward example with weighted RMSNorm, two
shared GEMV projections, multiplicative gating, down projection and residual
addition per layer, plus final Dot. Its 19 nodes produce a squared norm near
0.14096543 and use 444 planned payload bytes versus 684 logical bytes before
reuse. It uses seven intermediate slots and releases run state on session reset.
This is not a complete transformer: attention/nonlinear activation are absent.

Two new tests check worker-policy rejection/default parity and 36 graph
shape/depth combinations against independent f64 mathematics. They also verify
kernel/threading evidence, actual capacity, direct/session parity and reset.
On 2026-12-03, pinned Rust 1.85.0 Linux x86-64 formatting, strict all-target
Clippy, 109 tests and eleven doctests, release build, warning-free docs and
all-target AArch64 cross-compilation passed. No unsafe code or external dependency
was added. Session/worker/graph changes remain local/uncommitted; their native
ARM execution awaits push/CI. See [RUNTIME_CORE.md](RUNTIME_CORE.md).

## M1 — Bounded request worker pool

Committed and pushed session lifecycle, worker policy and larger synthetic graph
as `c911812`; native Linux x86-64 and AArch64 CI passed:
[workflow run](https://github.com/jacxishipping/JXAI2/actions/runs/47220956519).
This supersedes pending ARM notes for those changes. Added a fixed-thread request pool with validated worker/queue limits,
nonblocking full-queue rejection, owning result handles and draining/joining
shutdown. Each request uses the same checked execution engine; its operators
remain serial. The existing direct/session worker policy remains single-threaded.
Queue access is released before execution. Invalid requests and unwinding panics
return structured errors without poisoning subsequent work. Results can outlive
pool/plan/registry; abandoned handles release unobserved completed results.

Eight tests cover one/two/four-worker parity, bounded saturation/concurrency,
shutdown draining, panic/failure recovery, result lifetimes and repeated teardown.
The pooled synthetic example returns four independent 19-node graph results
with 444 retained bytes each. No throughput or scaling speedup is claimed.

On 2026-12-03, pinned Rust 1.85.0 Linux x86-64 formatting, strict all-target
Clippy, 117 tests and eleven doctests, release build, warning-free docs and
all-target AArch64 cross-compilation passed. Pool changes remain local/uncommitted;
their native ARM execution awaits push/CI. No unsafe code or new dependency was
added. See [RUNTIME_CORE.md](RUNTIME_CORE.md) for shutdown and memory-budget scope.

## M1 — Aggregate pool payload admission and scaling diagnostic

Extended `PoolConfig` with an explicit aggregate payload budget. Admission
validates inputs before queueing and atomically reserves the full per-plan
payload allowance. Success shrinks that reservation to actual retained input/slot
capacity. Owning results hold their reservation until dropped, including after
pool shutdown. Queue rejection, failed requests, panic unwinding and abandoned
results release reservations. This is conservative accounting, not physical RAM
reservation or RSS accounting; metadata, allocator overhead, thread stacks and
external caller-owned allocations are excluded. Existing PoolConfig literals
must now supply max_payload_bytes; see the runtime guide for migration examples.

Five new tests cover result-held admission, shrink/drop, oversized input rejection,
zero budgets, queue rollback/abandonment, and 16-contender atomic admission with
panic cleanup (some concerns share one test). The suite has 122 tests and eleven
doctests. Rust 1.85.0 Linux x86-64 formatting, strict all-target Clippy, workspace
tests, release build, warning-free docs and all-target AArch64 cross-compilation
passed on 2026-12-03.

Added `rci-bench --example pool-scaling` with runtime as a development-only
dependency. A release example runs 16-request batches of a 32-wide, 64-hidden,
three-layer synthetic graph on one/two/four pool workers. It retains five measured
batch samples per worker count after two warmups, verifies every result against
direct execution, and records input hash, actual scalar kernel IDs, build/source,
hardware/environment and timing scope. Admission charges return to zero after
each batch. Local diagnostic medians were approximately 19.2k/38.0k/49.7k graph
requests/second; these short uncontrolled measurements do not establish model
throughput or stable regression thresholds. Full local JSON is retained in
`target/benchmark-reports/pool-scaling.json`, with dirty source SHA-256
`f899ea797e5569066e6ce45be6933db579b9c24d9c7273c756062adec81145c9`.
Pool/admission/scaling changes remain local/uncommitted and await native ARM CI.
No unsafe code or new external dependency was added.

## M1 — Abstract model metadata and tokenizer interfaces

Implemented token IDs, validated vocabulary/optional special IDs, explicit bounded
encode/decode contracts and a synthetic normalization-free UTF-8 byte tokenizer.
Implemented abstract decoder dimensions with positive/head-relationship/product
checks, derived head/KV widths and model vocabulary/context validation. The
built-in architecture registry remains empty and rejects all execution requests;
metadata validity cannot enable a model architecture. No GGUF/checkpoint tokenizer,
weight loader or inference session is claimed. Model depends only on tokenizer;
no unsafe code or new external dependency was added.

Ten new tests cover UTF-8/special/limit boundaries, invalid IDs, Unicode-plane
round trips, decoder dimensions, head relationships, overflow and token-context
validation. The example validates 12 synthetic IDs for `hello 🌍` with BOS/EOS,
then explicitly reports absent architecture execution support. On 2026-12-03,
Rust 1.85.0 Linux x86-64 formatting, strict all-target Clippy, 132 tests and twelve
doctests, release build, warning-free docs and all-target AArch64 cross-compilation
passed. These changes and the earlier pool work remain local/uncommitted and
await native ARM CI. See [MODEL_TOKEN_INTERFACES.md](MODEL_TOKEN_INTERFACES.md).

## M1 — Checked decoder kernels

Added scalar FP32 embedding lookup, SiLU, SwiGLU and max-subtracted softmax,
with eleven actual compiled registry entries in total. Embedding accepts a
separate u32 ID slice and validates all IDs before copying, including zero-width
tables. SiLU avoids exponential overflow and defines infinity limits. Softmax
accepts finite logits and negative-infinity masks, rejects NaN/positive infinity
and nonempty fully masked input before writes, and accepts empty input. All
operations support existing validated strided views and use no scratch storage.
No unsafe code or new external dependency was added.

Eight new tests cover independent f64 activation/softmax comparisons, extreme
values, masks, invalid late IDs, repeated rows, zero-width/empty cases,
nonfinite limits, broadcast/strided views, padding, actual selected kernel IDs
and output preservation on errors. The execution-plan runtime still exposes
its original seven operators; typed token and decoder-node integration is next.

The preceding pool/model/tokenizer commit c2901be was pushed and passed native
x86-64 and AArch64 CI: [run 47228728507](https://github.com/jacxishipping/JXAI2/actions/runs/47228728507).
This supersedes the local/uncommitted and ARM-pending notes in prior entries.
On 2026-12-03, pinned Rust 1.85.0 Linux x86-64 formatting, strict all-target
Clippy, 140 tests and twelve doctests, release build, warning-free docs, six
Criterion smoke workloads and all-target AArch64 cross-compilation passed.
The decoder kernels in this entry remain local/uncommitted; their native ARM
execution awaits push/CI.

## M1 — Typed token inputs and decoder execution plans

Added bounded owning u32 token buffers in a namespace separate from FP32 tensor
IDs, fixed-length token declarations and embedding/SiLU/SwiGLU/softmax nodes.
Direct execution borrows tokens; sessions and pool results own them. Existing
FP32-only APIs delegate to the same implementation with no tokens. Shared
preflight validates token counts/lengths, capacities and every embedding ID
against each inferred table shape before intermediate allocation or pool
reservation/queueing. Logical/planned/retained payload and pool leases include
token capacity; reset, failure and result drop release it.

Added a separate six-node synthetic token-scoring example with embeddings,
projections, activations and softmax. It reports 180 retained payload bytes and
probabilities approximately [0.37075496,0.25849012,0.37075496]. Ten integration
tests add independent f64 comparisons across twelve width/token fixtures,
invalid namespace/arity/shape/count/length/ID checks, capacity/metadata limits,
shared/computed tables, empty/zero-width cases, session cleanup/recovery and pool
admission/failure/result ownership. This is token scoring, not a transformer or
checkpoint inference. Vector operators still require rank one. No unsafe code
or new external dependency was added.

The kernel commit f7aa898 was pushed and passed native x86-64 and AArch64 CI:
[run 47230137284](https://github.com/jacxishipping/JXAI2/actions/runs/47230137284).
This supersedes the preceding kernel slice's local/uncommitted and ARM-pending
note. On 2026-12-03, pinned Rust 1.85.0 Linux x86-64 formatting, strict all-target
Clippy, 150 tests and twelve doctests, release build, warning-free docs, six
Criterion smoke workloads and all-target AArch64 cross-compilation passed.
The runtime/token integration in this entry remains local/uncommitted and
awaits its own push/native ARM CI.

## M1 — Explicit rotary positions

Added validated RoPE parameters with adjacent-pair and split-half layouts,
partial rotary widths, base, position divisor and context limit. The scalar
rank-three kernel accepts explicit integer positions or checked contiguous ranges,
copies unrotated tails, supports validated striding and requires no scratch.
Angles/trigonometry use f64 with f32 coefficients/products. Shape/position checks
precede writes and registry selection. Runtime nodes use fixed contiguous
positions, validate them at compilation and participate in buffer reuse and
session/pool execution. The registry now has twelve actual scalar entries.

Six kernel and two runtime tests add independent rotation mathematics, pairing,
norm preservation, partial tails, explicit/contiguous parity, extreme positions,
striding/padding, malformed configurations, position overflow, empty axes,
ten-rotation slot reuse and direct/session/pool parity. RoPE configuration is
explicit; no checkpoint scaling adapter, frequency cache or KV/attention state
was added. The new runtime/token and rotary work remains local/uncommitted;
native ARM execution awaits its push/CI. No unsafe code or dependency was added.
On 2026-12-04, pinned Rust 1.85.0 Linux x86-64 formatting, strict all-target
Clippy, 158 tests and twelve doctests, release build, warning-free docs and
all-target AArch64 cross-compilation passed.

## M1 — Direct causal MHA/GQA reference

Added a scalar rci-attention reference with explicit contiguous query/key
position ranges, validated MHA/GQA/MQA shapes and caller-owned f64 row scratch.
Q/K/V/output are FP32 views; scores, max-subtracted softmax and weighted-value
sums use f64 to provide an oracle for future optimized implementations. Shared
shape/position/scratch and all finite-value checks precede any output/scratch
writes, including masked future inputs. The implementation allocates nothing.

Nine tests cover 48 shape/head/position/width fixtures against independently
materialized f64 scores, known causal averages, GQA head mapping, future-key
isolation, prefill versus incremental-prefix parity, extreme finite data,
strided/broadcast views, padding, empty axes and validation failure preservation.
An executable GQA example returns [2,2,10,10,3,3,15,15,5,5,20,20] with 24 scratch
bytes. This is direct reference execution; registry/runtime dispatch, runtime
scratch accounting and cache ownership remain pending. No unsafe code or external
dependency was added; attention now depends on the existing tensor crate.

Token-input/RoPE work was committed and pushed as da6b6d3 and passed native
x86-64 and ARM CI: [run 47236435398](https://github.com/jacxishipping/JXAI2/actions/runs/47236435398).
On 2026-12-04, pinned Rust 1.85.0 Linux x86-64 formatting, strict all-target
Clippy, 167 tests and twelve doctests, release build, warning-free docs,
all-target AArch64 cross-compilation and six Criterion smoke workloads passed.
The attention reference remains local/uncommitted and awaits native ARM CI after push.
See [CAUSAL_ATTENTION.md](CAUSAL_ATTENTION.md) for its numerical and resource scope.

## M1 — Attention dispatch and bounded runtime scratch

Integrated the causal reference as the thirteenth actual registry implementation,
scalar.f32.causal_attention. Requests carry typed f64 scratch; selection shares
nonmutating shape/position/value/workspace validation with execution. Reports
record FP32 storage, F64 accumulation and request-dependent scratch bytes,
separately from fixed candidate minima. Errors retain the typed attention source.

Added three-input attention plan nodes with inferred/validated output shapes.
Plans reserve one scratch buffer sized to their largest nonempty attention node.
Planned budgets include scratch; logical tensor totals exclude it. Execution
allocates through the fallible owning-tensor path, checks actual scratch capacity,
reuses it serially and retains/charges it through result lifetime. Session failure,
reset and pool lease/drop accounting release it with other request payloads.

Two dispatch tests and seven runtime tests cover preview/report correctness,
output/scratch preservation on errors, three-operand validation, exact budget
boundaries, capacity preflight, serial reuse, zero-byte empty queries, session/pool
cleanup/recovery/result charges and RoPE Q/K nodes feeding attention. A session
example prints known GQA averages with 24 scratch and 168 total retained bytes,
then resets to zero. No unsafe code or external dependency was added.

The direct-reference commit 7e5a7e2 passed native x86-64/ARM CI:
[run 47238146511](https://github.com/jacxishipping/JXAI2/actions/runs/47238146511).
On 2026-12-04, pinned Rust 1.85.0 Linux x86-64 formatting, strict all-target
Clippy, 176 tests and twelve doctests, release build, warning-free docs,
all-target AArch64 cross-compilation and six Criterion smoke workloads passed.
Integration changes remain local/uncommitted; native ARM execution awaits push/CI.

## M1 — Complete synthetic transformer forward pass

Added explicit rank-two AddRows, RmsNormRows and SwiGluRows plus contiguous
copying reshape, with seventeen actual registry implementations. Runtime
SplitHeads/MergeHeads check positive head dimensions/products and copy between
matrix/head layouts into separately budgeted slots. Existing vector contracts
remain rank one. Four new kernel tests validate independent numerical sweeps,
striding/broadcast/padding, actual dispatch, shape/epsilon/layout rejection,
bit-preserving copies and huge unused empty axes.

Built a bounded deterministic synthetic decoder with per-layer weights,
embeddings, pre-norm Q/K/V projections, split-half RoPE, causal MHA/GQA/MQA,
attention output/residual, pre-norm SwiGLU feed-forward/residual, final RMSNorm
and untied logits. Five runtime tests compare 48 configurations against a
separate token-oriented f64 interpreter, plus causal future-token isolation,
exact prefix-only parity, session/pool ownership and failure/recovery, empty
sequences and invalid shape/arity/product rejection. The two-layer example
executes 41 nodes and produces [3,7] logits with 3,184 logical tensor/token bytes,
2,008 retained bytes including 24 scratch bytes, then resets to zero.

This completes the synthetic decoder forward-pass slice; it does not enable
trained/checkpoint inference, generation or persistent KV state. The earlier
raw-product benchmarks retain their original semantics. Attention integration
and this decoder work remain local/uncommitted; native ARM execution awaits
push/CI. No unsafe code or new external dependency was added.
On 2026-12-04, pinned Rust 1.85.0 Linux x86-64 formatting, strict all-target
Clippy, 185 tests and twelve doctests, release build, warning-free docs,
all-target AArch64 cross-compilation and six Criterion smoke workloads passed.
See [SYNTHETIC_TRANSFORMER.md](SYNTHETIC_TRANSFORMER.md).

## M2/M6 — Persistent KV cache foundation

Added `rci_attention::KvCache`, a session-owned bounded store of contiguous
`[max_context, kv_heads, head_dim]` keys and values per layer. A single shared
position is the first unwritten row. `append` validates layer count, rank,
head/width dimensions, equal row counts and capacity for every layer before
writing any byte, so a failed append cannot leave a partially advanced cursor.
Per-layer views expose exactly the populated prefix for use with `causal`; reset
retains capacity and never exposes stale rows. Retained and used byte counts are
reported separately.

Six tests cover configuration and overflow rejection, per-buffer and aggregate
byte limits, atomic multi-layer validation, empty appends, reset/reuse, and
incremental decode parity. The parity test pre-fills two of six positions, then
appends one row before each single-query decode and matches a one-shot f64
causal reference for GQA. A new example prints position, bytes and an
incremental attention result. No model, generation loop, architecture execution
or execution-plan cache integration is claimed. See [KV_CACHE.md](KV_CACHE.md).

On 2026-12-04, pinned Rust 1.85.0 Linux x86-64 `cargo fmt`, strict all-target
Clippy, the attention crate tests and the new example passed. Full workspace,
docs and AArch64 qualification are recorded after the combined run below.

## M4 — Q4_0/Q8_0 block decoders and GGUF sizing

Implemented `rci-quant` block contracts for GGUF Q4_0 and Q8_0. Q4_0 uses an
f16 scale plus 16 packed bytes with low/high nibble order matching the GGUF
encoder; Q8_0 uses an f16 scale plus 32 signed bytes. Binary16 decoding handles
signed zero, subnormals, normals, infinities and NaN without a dependency.
`dequantize`, `dot` and `matvec` validate row alignment, exact element counts and
matrix shape before writing; dot accumulates in f64 and rounds once. Eight
tests plus a 256-case-per-format property test cover nibble order, signed values,
f16 edge cases, length/alignment errors, dot equivalence, multi-row matvec and
pre-write preservation. See [QUANTIZATION.md](QUANTIZATION.md).

Also filled the `rci-tensor` packed-format contracts: Q4_0/Q8_0 now expose exact
32-element/18-or-34-byte block metadata and accept only contiguous, block-aligned
shapes, with logical/storage bytes derived from block count. Strided quantized
layouts and unaligned shapes fail explicitly; no typed packed view is created.
The tensor contract test was rewritten for the filled metadata.

Extended `rci-gguf` to recognize tensor type IDs 2 (Q4_0) and 8 (Q8_0). Because
GGUF dimensions are fastest-first, dimension zero must be block-aligned and
byte lengths use `elements / 32 * block_bytes`; Q4_1/Q5_0/Q5_1 remain explicit
`UnsupportedTensorType` errors. The parser suite now has seventeen tests.

Added kernel-registry `QuantizedDot` and `QuantizedMatvec` requests with
`scalar.q4_0.dot`, `scalar.q8_0.dot`, `scalar.q4_0.matvec` and
`scalar.q8_0.matvec` candidates. Requests carry an explicit `QuantType` and
packed bytes, never typed packed views; FP32 vector operands must be contiguous
and the reduction width must be block-aligned. Descriptor dtype records the
packed format, accumulation remains F32, and the other format is rejected with
`Rejection::DType`. Four new dispatch tests cover dot, matvec, format rejection
and shape/alignment errors. Fused block-decode matmul exists for multiple
tokens, but no SIMD path or
quantized checkpoint execution is claimed.

## M2 — Llama GGUF metadata and tensor-map validation

Added `rci_model::LlamaSpec`, which consumes a bounded `GgufInfo` snapshot and
validates `general.architecture = "llama"`, all required `llama.*` dimensions,
positive finite RMSNorm epsilon, the string tokenizer vocabulary and optional
special IDs. It builds the existing `ModelMetadata` and then validates the whole
expected tensor map: embeddings, final norm, optional output projection, and per
layer attention/FFN norms, Q/K/V projections, attention output and gate/up/down
projections. GGUF fastest-first dimensions are checked exactly, including
GQA/MQA KV widths; accepted storage types are F32, F16, BF16, Q4_0 and Q8_0.

Missing, duplicate, extra, dimensionally wrong and unsupported tensors fail
explicitly, so optional bias variants are rejected rather than silently ignored.
A missing `output.weight` records a tied output. `LlamaSpec` itself does not
decode weight bytes, build a graph, or claim inference; the architecture registry
remains empty. Three tests cover valid tied/untied maps and metadata/tensor failures. See
[MODEL_TOKEN_INTERFACES.md](MODEL_TOKEN_INTERFACES.md).

## M2 — Bounded GGUF tensor decoding

Added `rci_model::decode_tensor`, which decodes one named tensor from a supplied
file-byte snapshot into contiguous row-major FP32 storage. F32, F16, BF16, Q4_0
and Q8_0 are supported; other GGUF types fail explicitly. The decoder revalidates
the tensor byte length, block alignment, file range, reversed row-major shape and
the caller's byte budget before allocating, so it is safe to point at untrusted
directories. GGUF `[in, out]` matrices become `[out, in]`, matching the existing
row-major GEMV plans.

Extended it with `LlamaSpec::load_weights`, which decodes a validated Llama map
into `LlamaWeights`: token embedding, final norm, optional untied output and all
per-layer attention/FFN matrices. Loading passes only the remaining aggregate
budget to each tensor, so retained capacity never exceeds the caller's limit.
Tied specs expose the token embedding as the output projection. GGUF
fastest-first dimensions are reversed into row-major weight shapes.

Added `packed_matrix` and `LlamaSpec::load_packed`, which borrow validated
Q4_0/Q8_0 projection matrices as `rci_quant::QuantizedMatrix` views while
decoding only rank-one normalization vectors. `PackedLlamaWeights` reports
borrowed packed bytes separately from retained FP32 norm bytes, so projection
storage is not expanded to FP32. Tied output reuses the borrowed token matrix.

Tests cover F32/F16/BF16 conversion, Q4_0/Q8_0 block order, missing tensors,
out-of-range offsets, byte-length and quantized-alignment mismatches,
unsupported types, allocation limits, tied/untied full loads, quantized
end-to-end loading, loader-time revalidation, packed Q4_0/Q8_0 views, tied
packed output, packed-format rejection and packed scalar budgets. The example
decodes an F32 matrix, a Q4_0 row and a borrowed packed matrix. Loading itself
builds no graph; FFN plan construction is a separate step. See
[WEIGHT_DECODING.md](WEIGHT_DECODING.md).

## M2/M4 — Runtime packed projection nodes

Added `Operator::QuantizedGemv` and `ExecutionPlan::new_with_packed_weights`.
Plans describe borrowed Q4_0/Q8_0 matrices by `(rows, cols)` only and own no
packed bytes or decoded weights. `execute_with_packed(inputs, tokens, packed,
registry)` checks the packed-weight count and every matrix shape before any node
runs, then dispatches `scalar.q4_0.matvec` or `scalar.q8_0.matvec` through the
registry. Construction rejects non-block-aligned columns, shape inference
enforces `[K]` input against `(M,K)` weights, and plain execution of a plan that
needs packed weights fails explicitly. The follow-up section adds packed
session and pool entry points.

Four tests cover Q4_0/Q8_0 dispatch with reported kernel IDs, plain-execution
rejection, borrowed-shape checks and construction errors. This section adds only
projection nodes; later sections build layer and full-model graphs on top. See
[RUNTIME_CORE.md](RUNTIME_CORE.md).

## M2 — Packed sessions and queued packed requests

Added `PackedSession`, created by `ExecutionPlan::create_packed_session` or
`create_packed_session_with_config`. It validates borrowed packed matrices once
at construction, keeps them for every run and exposes the same request state,
output/report access and reset behavior as `Session`. Reset drops run buffers
but retains the packed-weight borrows.

`rci-quant` gained `OwnedQuantizedMatrix`, a validated reference-counted byte
owner with a zero-copy `as_matrix` view. `WorkerPool::try_submit_packed` and
`try_submit_packed_with_tokens` validate shapes before admission, move the
owned matrices into the request and release them with the result. Packed bytes
are intentionally outside the pool payload lease, while inputs and intermediate
FP32 payload stay under existing limits.

Tests cover packed-session reuse/reset and construction rejection, plus pooled
Q4_0 requests matching direct execution and shape rejection before reservation.
Session and pool behavior remains synchronous/serial within each request; no
parallel or performance claim is added.

## M2 — Q4_1, Q5_0 and Q5_1 quantized formats

Extended `rci-quant` with GGUF Q4_1, Q5_0 and Q5_1 32-element block decoders,
plus generic dequantize/dot/matvec support and convenience wrappers. Q4_1 adds a
binary16 minimum to the Q4 layout. Q5_0 and Q5_1 add four high-bit bytes; Q5_0
then offsets by 16 and Q5_1 adds a minimum.

The formats propagate through `rci-tensor` block metadata, GGUF type IDs 3/6/7,
weight decoding and packed borrowing, `LlamaSpec` accepted types, and
`rci-kernels` with twelve new scalar candidates and `Precision` variants.
Tests cover decoder bit layouts, generic paths, tensor metadata, GGUF parsing,
full and packed model loading, kernel dispatch, and model-derived FFN/layer
execution for every format. These remain scalar reference implementations:
`matmul` fuses block decode with accumulation, but there is no SIMD or
separately dequantized GEMM or performance claim.

## M4 — Llama FFN block plan

Added `LlamaSpec::ffn_plan` and `LlamaFfnPlan`, which build a checked
one-token residual FFN plan from a validated spec. The graph is RMSNorm, packed
gate/up GEMV, SwiGLU, packed down GEMV and residual add; the plan owns only
shapes, while `packed_weights(layer)` returns the layer's borrowed gate, up and
down matrices in plan order. Both widths must be 32-element block aligned.
Callers supply the hidden `[D]` vector and the layer's FP32 `[D]` norm vector as
plan inputs. One integration test runs Q4_0 and Q8_0 fixtures end to end and
checks reported kernel IDs. Attention, token embedding, cache-aware decoding and
full model execution are outside this FFN-only plan. See
[LLAMA_PLANNING.md](LLAMA_PLANNING.md).

## M2/M6 — Runtime cache-backed attention

Added `Operator::CachedAttention` and `ExecutionPlan::execute_with_cache`.
Current Q/K/V rows are staged into a caller-borrowed `KvCache`; attention reads
the committed prefix plus the staged rows and uses the cache position as the
query start. The plan owns no cache and can be reused across decode steps.

`KvCache` gained staged multi-layer transactions: `stage` writes one layer
beyond the cursor, `layer_keys_staged`/`layer_values_staged` expose that layer's
staged view, `commit` advances the shared cursor only after every layer is
staged, and `abort_staged` discards uncommitted rows. Runtime execution
preflights cache shape, capacity, layer and transaction state, and aborts staged
rows on any error. Plain execution of a cache plan fails with `MissingCache`.

Twelve tests cover staged visibility, all-or-nothing commit, abort, duplicate
and mixed append rejection, two-step cached attention equivalence, missing/busy
caches, capacity, shape and multi-layer coverage rejection, rollback after a
failed node, cached RoPE positions and rank-one flattening. The operator reuses
`scalar.f32.causal_attention`; no new numerical path is claimed. See
[KV_CACHE.md](KV_CACHE.md) and [RUNTIME_CORE.md](RUNTIME_CORE.md).

## M2/M4 — Cached RoPE and Llama layer plan

Added `Operator::CachedRope`, which starts RoPE at the cache's committed
position, and `Operator::Flatten`, which copies any contiguous tensor to
rank one through the existing reshape kernel. `SplitHeads` now also accepts a
single `[H*D]` vector and produces `[1,H,D]`, avoiding a separate squeeze node.

Added `LlamaSpec::layer_plan` and `LlamaLayerPlan`. The 20-node plan covers
RMSNorm, packed Q/K/V, head splits, cached RoPE on Q/K, cache-backed attention,
head merge/flatten, packed output projection, residual add, and the packed FFN
residual block. RoPE parameters and attention scale are explicit inputs;
`LlamaSpec::rope_config()` can derive RoPE from metadata. Execution requires a one-layer
`KvCache`; the same plan is reused across decode steps.

Three runtime tests cover cached RoPE against explicit positions, missing cache
rejection and flattening. Two model tests cover dependency-free parameter
rejection and two cached decode steps over Q4_0 and Q8_0 fixtures with cache
position and kernel-ID checks. See [LLAMA_PLANNING.md](LLAMA_PLANNING.md).

## M2/M4 — Packed embedding, full model and greedy decode

Added `Operator::QuantizedEmbedding` and matching Q4_0/Q8_0 kernel candidates.
The operator validates every token ID, gathers only selected packed rows and
returns `[tokens, width]`; it takes no FP32 operand. The registry now has 23
scalar descriptors, eight of them quantized.

Added `LlamaModelPlan`. Its one-token graph starts at the packed token embedding,
runs every block over one shared multi-layer KV cache, applies the final norm
and ends at vocabulary logits. The plan owns shapes only; `norm_inputs` copies
normalization vectors under a byte budget and `packed_weights` lists the token
matrix, seven matrices per block and the tied/untied output projection.
`cache_config()` returns the required cache shape.

Added `prefill`, which appends prompt tokens one at a time into the same cache
and returns the last logits, and `greedy_decode`, which repeatedly executes the
full-model plan, selects the lowest-ID finite argmax and optionally stops after
a supplied token. `greedy_generate` combines incremental prefill with decode
without executing the final prompt token twice. These greedy entry points do
not sample; the sampled variants are described below.

Tests execute Q4_0/Q8_0 full-model plans over two cached tokens, check logits
shape, cache position, embedding/attention/projection kernel IDs, and exercise
tied and untied output projections. A two-layer plan runs over one shared
two-layer cache, checking normalized input order and all-layer staging. Greedy
decode tests cover step count, cache advance and stop-token inclusion, while
prefill tests cover incremental cache growth, continued decode and empty-prompt
rejection. Sampling and stop sequences are described below.

## M2 — KV cache rewind and prefix reuse

Added `KvCache::rewind(position)`. It moves the committed cursor back to an
earlier position while retaining buffer capacity, rejects targets beyond the
current position, and rejects a staged transaction instead of committing or
discarding it. Stale suffix bytes are never exposed and are overwritten by later
appends.

Tests cover truncation, repeated rewind, out-of-range rejection, staged
rejection, overwriting a rewound row, and a model-level shared-prefix reuse that
matches fresh three-token logits after rewinding to a one-token prefix.

## M2 — Reusable decoder state

Exposed `LlamaDecoder` from `rci-model`. It borrows one model plan, its packed
weights and a mutable KV cache, copies normalization inputs once under a byte
budget, and then serves repeated `prefill`, `step` and `position` calls. The
existing free functions construct one internally, while the text stop-string
loop now keeps a single decoder across marker checks instead of rebuilding the
same buffers for every token.

Tests compare a prefill-plus-step sequence with a single incremental prefill over
an independent cache and verify cache positions. This changes no graph math and
makes no performance claim.

## M2 — Decoder generation methods

Added high-level `LlamaDecoder` methods: `greedy_decode`, `greedy_generate`,
`sample_decode` and `sample_generate`. They reuse the decoder's normalization
buffers and packed-matrix handles, so a caller can prefill a shared prefix and
then run generation without constructing a new decoder. The free generation
functions now delegate to these methods.

Tests prefill one prefix segment, generate the rest through the decoder method
and compare it with a free-function run over a fresh cache, covering both greedy
and seeded sampling paths and final cache positions.

## M2 — Batched prefill plan

Added `Operator::QuantizedMatmul` and matching Q4_0/Q8_0 candidates, taking a
`[tokens, cols]` FP32 matrix to `[tokens, rows]`. The registry now has 37 scalar
descriptors, twenty quantized.

Added `LlamaSpec::batch_plan` and `LlamaBatchPlan`. The fixed token count is
chosen at construction so runtime shapes and storage remain statically
validated. The graph embeds all rows, uses row-wise normalization, residual and
SwiGLU nodes plus packed matmul projections, stages every cache row in one
transaction, and returns row-major `[tokens, vocabulary]` logits. Added
`prefill_batch`, which validates the exact plan token count and advances the
cache once per prompt.

Tests cover kernel/operator row projection and compare every batched logits row
against token-by-token prefill over a two-layer shared cache, including cache
position and empty-prompt behavior. Each batch plan also carries a one-token
decode plan sharing its cache configuration; `greedy_generate_batched` and
`sample_generate_batched` use the final prompt row to start decoding without
re-executing it. Tests compare both with incremental generation. This is still a
reference graph, not a throughput claim.

## M2 — Variable-prompt batched prefill

Added `LlamaSpec::prefill_batch_for`, `BatchPrefillOptions` and
`BatchPrefillError`. For a nonempty prompt of any length it builds a
fixed-size batch plan for exactly that row count, then reuses `prefill_batch`.
This removes the need for callers to predeclare a token count, but each call
constructs a plan; it is not in-graph dynamic shape support. Empty prompts
return `None` without touching the cache, and plan/execution failures remain
distinguishable. Tests compare a four-token batched run against incremental
prefill prefixes, plus empty input and invalid attention-scale handling.

## M2 — Bounded batch plan cache

Added `LlamaBatchPlanCache`, a cloned-spec wrapper that retains validated batch
plans keyed by token count. Hits move an entry to the front of the retention
order; misses build and validate first, then evict the least-recently-used entry
only when the configurable `NonZeroUsize` capacity is reached. Its `prefill`
method accepts a prompt of any nonempty length and returns `None` for empty
input without building a plan or touching the cache. Failed plan builds leave
the cache unchanged.

Tests check pointer-stable reuse, LRU ordering, eviction, invalid token counts,
empty input, cache position and parity with direct batched prefill after a
rewound shared prefix.

Added `LlamaBatchPlanCache::greedy_generate` and `sample_generate`. They prefill
through the cached plan, use its final row for the first generated token and
continue through that plan's embedded decoder, so callers avoid rebuilding the
batch graph for generation. Empty prompts fail before touching the cache. Tests
compare both paths with incremental generation and check cache positions and the
empty-prompt error.

## M2 — Seeded sampling, penalties and stop sequences

Added `Sampler` with finite positive temperature, optional positive top-k and
top-p mass, and a deterministic xorshift seed. Candidates are finite logits
sorted by value with lower token IDs breaking ties; top-p keeps the smallest
prefix meeting the threshold and always retains one candidate. Added
`sample_decode` and `sample_generate`, which mirror the greedy entry points but
select through the sampler.

Added `PenaltyOptions` for repetition, frequency and presence penalties.
Samplers record observed tokens; sampled decode records its first token and
generated tokens, while sampled generation records its prompt and generated
tokens. `clear_history` restores neutral behavior.

`GreedyOptions` also accepts token-ID stop sequences. Matching is suffix-based
over generated tokens, empty sequences are ignored, and the matching sequence is
included without being executed as another input.

A zero `max_steps` still prefills the prompt but selects no token, so it does
not consume sampler randomness or extend sampled history beyond the prompt.

Tests cover option and penalty validation, deterministic replay,
top-k/top-p/penalty selection, history recording and clearing, all-nonfinite
logits, cache advancement, stop-token and stop-sequence inclusion, ignored
empty sequences, empty-prompt rejection and zero-step sampler neutrality.
This is reference sampling only; no distribution or quality claim is made.

## M2 — Tokenizer text adapter

Added `generate_text`, which encodes a prompt with a caller-supplied
`rci_tokenizer::Tokenizer`, requires an exact vocabulary-size match with the
model plan, and decodes only generated token IDs. It runs `greedy_generate` by
default, optionally uses `sample_generate` with penalties, and defaults the stop
token to the tokenizer's EOS. `TextOptions.stop_strings` adds decoded-text
stops: the token completing a marker is returned in `tokens` but is not
executed, so the cache ends before it, and `text` is truncated before the first
marker. A mismatch returns an explicit `VocabularyMismatch`; tokenizer and
generation errors preserve their sources. Tests cover prompt-plus-generation
cache growth, stop-token inclusion, size mismatch, empty prompts, sampled text,
default EOS stopping and text-level stop strings.

This is an adapter boundary, not full checkpoint tokenization: matching size
alone does not prove token-ID compatibility. `LlamaSpec::tokenizer_metadata()`
preserves the GGUF tokenizer model/pre labels, token strings, optional scores,
optional int32 token types and optional merges, with array-type and length
validation. Tests cover absent and present arrays plus malformed containers,
elements and score/token-type length mismatches.

## M2 — SentencePiece reference tokenizer

Added `rci_tokenizer::SentencePieceTokenizer`, a score-ranked adjacent-merge BPE
over caller-supplied pieces. It supports optional dummy-prefix whitespace,
`<0xXX>` byte fallback, special-token classification, token/byte limits and
explicit configuration errors. `LlamaSpec::sentence_piece_tokenizer()` builds it
from preserved GGUF arrays when scores are present and the model label is
`"llama"` or `"spm"`. Tests cover merge priority, whitespace round trips, byte
fallback, unknown handling, specials, limits and malformed configurations, plus
end-to-end `generate_text` with a model-derived tokenizer. No normalization or
model-family pre-tokenization is applied, so this is not a full checkpoint
compatibility claim.

## M2 — GPT-2 byte-level BPE

Added `rci_tokenizer::Gpt2BpeTokenizer`. It implements the standard
byte-to-Unicode mapping, rank-ordered adjacent merges from `"<left> <right>"`
strings, special-token classification, token/byte limits and explicit
configuration errors. Merge operands and results must exist in the vocabulary;
duplicate pairs are rejected. Tests cover ASCII and non-ASCII round trips,
multi-word merges, specials, limits, missing pieces, malformed merges and
unmapped decode characters. Input special-token strings and Unicode
normalization remain unsupported.

## M2 — Byte-level pre-tokenization boundaries

Added `ByteLevelPreTokenizer::{None,Gpt2,Llama3}` and
`Gpt2BpeTokenizer::with_pre_tokenizer`. Chunks are computed before the
byte-to-Unicode mapping and merged independently, so BPE merges do not cross
reference-like category boundaries. GPT-2 mode handles contractions, optional
spaces before letters/numbers, number runs and punctuation runs. Llama-3 mode
adds one non-newline punctuation prefix before letters and groups at most three
digits. The default constructor keeps the earlier whole-input behavior.

Added `LlamaSpec::gpt2_tokenizer(pre_tokenizer)` and
`TokenizerError::MissingMerges`; GGUF `tokens`/`merges`/types are reused with
the model label checked when present. Tests cover boundary-sensitive merges,
digit grouping, punctuation prefixes, round trips and model-derived builders.
Rust Unicode classes approximate the model regexes, so non-ASCII chunking can
differ; no Unicode normalization is added.

## M2 — Paged block KV storage

Added `PagedKvCache` and `PagedKvCacheConfig`. Logical rows are mapped through a
block table; each block stores `[block_size, kv_heads, head_dim]` keys and values
for every layer. Blocks are allocated on demand, charged against a retained-byte
ceiling, released by `rewind`/`reset`, and reused through a free list. Appends
validate every layer and absolute capacity before allocating, and a failed
allocation rolls back newly reserved blocks. `materialize_layer_keys` and
`materialize_layer_values` produce flat contiguous copies for existing attention
kernels.

Cached runtime execution now accepts either backend through `KvCacheAccess`.
`PagedKvCache` implements staged transactions and materializes committed plus
staged rows for the existing contiguous attention kernel. Model prefill and
decode are covered by a test that compares paged and flat logits, decode tokens,
positions and rewind behavior. Attention is not yet gather-based; block sharing
across sequences, eviction and a paged-attention kernel remain future work.

## M2 — YaRN, dynamic-NTK and frequency multipliers

Added `RopeConfig::with_frequency_scales`, `RopeConfig::yarn` and
`RopeConfig::dynamic_ntk`. Up to 128 per-pair multipliers and a global
sine/cosine amplitude are retained inline, keeping `RopeConfig` copyable. The
scalar RoPE kernel multiplies each inverse frequency by its pair scale and both
coefficients by the amplitude.

`LlamaRopeScaling` records absent, linear, YaRN and fixed dynamic-NTK metadata.
`rope_config` now builds YaRN interpolation from
`llama.rope.scaling.original_context_length`, `yarn_beta_fast`,
`yarn_beta_slow` and an optional `attn_factor`, and applies dynamic-NTK base
adjustment from the original to model context. Tests cover independent
frequency/amplitude rotation, YaRN/dynamic parameter validation and
metadata-derived configurations. Layout detection and arbitrary checkpoint
frequency arrays beyond the inline limit remain unsupported.

## M2 — Llama RoPE metadata

`LlamaSpec` parses optional `llama.rope.dimension_count`,
`llama.rope.freq_base`, `llama.rope.scaling.type` and
`llama.rope.scaling.factor`. Missing fields default to the full head width,
base 10000 and unit position scale. Linear scaling maps the factor to the
position divisor; other scaling types and invalid widths/bases/factors fail
explicitly. `rope_config()` validates that the derived settings fit the model
context and uses consecutive-pair (interleaved) pairing to match llama.cpp's
`LLAMA_ROPE_TYPE_NORM`; `rope_config_with_layout` selects split-half pairing
explicitly because GGUF has no portable layout key. Tests cover defaults,
linear scaling, invalid rotary width, unsupported scaling type and explicit
layout selection.

## M2 — CI hardening: Miri, AddressSanitizer and fuzzing

CI now runs three additional jobs. Miri executes the integration tests for
`rci-tensor`, `rci-quant` and `rci-attention` with strict provenance and
isolation disabled (proptest file persistence needs `getcwd`); the
`f16_conversion_handles_special_and_subnormal_values` test is skipped because
Miri's `f32::powi` rounding differs from native execution. AddressSanitizer runs
the same crate tests under nightly with `-Zsanitizer=address`.

A detached `fuzz/` workspace provides `GGUF` directory parsing and packed-block
decoding targets. Each CI run performs a 10,000-input smoke campaign. Locally,
both targets built and completed 10,000 runs without findings. These checks
supplement, but do not replace, independent unsafe review; all library crates
still deny project-owned unsafe code.

## M2 — Multi-sequence row scheduling

`MultiSequenceScheduler` owns one cache per sequence and precomputes
normalization inputs and packed projections once. The default flat backend
reserves the full context; `new_paged` or `new_with_cache_kind` select a
`PagedKvCache` per sequence so short prompts allocate blocks lazily.
`add_sequence` accepts a nonempty prompt plus per-sequence `max_steps`,
single-token stop and owned stop sequences. `add_sequence_with` also accepts a
greedy or sampled `SequenceSelection`; each sampled sequence owns its sampler
with prompt and generated history. Invalid sampling options fail before cache
allocation. `step` advances active sequences round-robin, counting each prompt
or decode row against a configurable positive row budget; `set_row_budget`
changes the limit between steps and `run` drains all work. Done sequences are
skipped. A failed prompt row remains retryable; a failed decode execution
removes the selected token, while an exhausted max-step or stop condition
leaves the final selected token unexecuted.
`fork_sequence(source, suffix, options)` reuses a source's committed cache
position and prefills only the suffix. `fork_sequence_with` selects greedily or
by sampling, with sampled history starting at the suffix. The flat backend
copies prefix rows; the paged backend shares committed blocks and copies a
shared partial block before writing.

Tests compare generated tokens, positions and completion against independent
`greedy_generate` and `sample_generate` runs after interleaving prompts under
changing budgets. They also compare flat and paged backends, forked prefixes
against a full-prompt reference, and cover stop tokens, stop sequences, empty
prompts, zero row budgets, zero paged block sizes and invalid sampling. This is
dynamic scheduling of independent rows, not a fused multi-sequence graph.
Unforked sequences do not share state; flat memory grows with sequence count
times context length while paged memory grows with allocated blocks. Local
verification also passed all-target AArch64 cross-compilation, the full CI Miri
and AddressSanitizer jobs, release-mode workspace tests, and 10,000-run
campaigns for both fuzz targets; native ARM CI remains pending. Automatic
prefix detection, admission, eviction and continuous batching remain future
work.

## M2 — Unquantized packed fallback and real-checkpoint qualification

Added `QuantType::F32`, `QuantType::F16` and `QuantType::BF16` as unquantized
packed formats with one-element blocks. `row_bytes` now derives alignment from
the format, so these rows accept any column count and the same
`QuantizedMatrix`, kernel registry and runtime plan path can carry half- or
full-precision tensors whose width is not a multiple of 32. The plan
constructor no longer rejects packed weights by 32-element alignment; the
`QuantizedMatrix` constructor and kernel validation still enforce alignment for
every quantized format. `packed_matrix` and `load_packed` accept F32, F16 and
BF16 GGUF tensors, and the kernel registry dispatches them through
`scalar.{f32,f16,bf16}.packed_{dot,matvec,matmul,embedding}` with a reduction
multiple of one. F16 and BF16 variants of `stories260K` also match the
llama.cpp reference, so the unaligned 172-wide fallback is covered beyond FP32.

This unblocks the real `ggml-org/models` `stories260K.gguf` checkpoint, whose
`ffn_down` rows are 172 elements wide. An ignored integration test
(`crates/rci-model/tests/checkpoint.rs`) loads the pinned SHA-256 checkpoint
given by `RCI_CHECKPOINT` and checks three greedy 16-token continuations
against pinned token IDs. The pins match an independent llama.cpp b13005
F32 CPU greedy reference exactly; for example `prompt=[1,403,407]` continues
with `" a time, there was a little girl named Lily. She loved"`. Reaching that
required changing the GGUF Llama default RoPE layout from split-half to
consecutive-pair (interleaved), matching llama.cpp's `LLAMA_ROPE_TYPE_NORM`;
`rope_config_with_layout` still exposes split-half for unpermuted tensors.
This certifies one real checkpoint on the scalar execution path and exact
greedy parity for the qualified prompts; it does not establish quality, other
model families or performance.

## M2 — Larger and quantized checkpoint parity

`llama.attention.head_count_kv` is now optional in `LlamaSpec::from_gguf` and
defaults to the query head count, matching the GGUF convention for multi-head
attention files that predate explicit KV-head metadata. This unblocked the
`stories15M.gguf` checkpoint, which omits the key.

Ignored tests in `crates/rci-model/tests/checkpoint.rs` now cover
`stories15M` FP32, F16, BF16, Q8_0 and Q4_0 (six layers, 288-wide embeddings),
including two greedy 16-token cases where the sequence is stable. The F16,
Q8_0 and Q4_0 files match the llama.cpp b13005 reference token sequences exactly
and exercise the real half-precision and quantized packed paths; BF16 is pinned
only on the stable BOS-only case because its longer prompt contains a near-tie
that accumulation order can flip. A further FP32 test uses a 24-token prompt
through the single-execution `greedy_generate_batched` path and matches the same
reference, so batched prefill and incremental prefill agree with llama.cpp on
real weights. An end-to-end `generate_text` test on the FP32 file uses the
metadata-derived SentencePiece tokenizer with an added BOS, then asserts both
the generated token IDs and the decoded text for `"Once upon a time"`; both
match llama.cpp b13005 exactly, exercising encode, generation and decode across
the real checkpoint boundary. A second tokenizer test pins six ASCII prompts
(with and without BOS) covering leading/trailing whitespace, punctuation,
digits and multi-word merges, all matching `llama-tokenize`. This extends parity
from one 260K checkpoint to a larger model, several packed formats, a longer
batched prompt and text/tokenizer round trips; it still does not establish other
model families, long contexts or performance.

## Next work

Add in-graph dynamic batch resizing, multi-token graph variants and
model-family normalization. Add automatic rotary-layout detection for
checkpoint families where it is well-defined. Add a half-precision checkpoint
fixture alongside the FP32 one. Extend reference parity to other model families,
longer contexts and prefill-heavy shapes. SIMD and performance qualification
remain pending. Broader isolated pool scaling remains qualification work.
