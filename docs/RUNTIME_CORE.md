# Initial runtime core

`rci-tensor::OwnedTensor<T>` owns contiguous scalar storage and exposes the
existing checked immutable/mutable views. Native types supported by the sealed
`TensorElement` trait are accepted; runtime tensor operands/results use FP32; separate bounded u32 token inputs are
also supported (see below).
Construct from a Vec with `from_vec(shape, data, max_bytes)` or allocate initialized
storage with `filled(shape, value, max_bytes)`. Exact element count is required.
Rank-zero scalars and empty dimensions retain the existing tensor contracts.

The byte limit includes the Vec's retained capacity, which can exceed its length.
Oversized supplied capacity is rejected without silently shrinking it. Allocation
checks logical bytes before fallible payload reservation and rechecks capacity
before initialization. Shape and length remain private; mutable slice access can
change values but cannot invalidate metadata. Strong SIMD alignment is not
promised. No unsafe code or new external dependency was introduced.

## Sequential plans

`rci-runtime::ExecutionPlan::new` takes ordered input shapes, nodes, output IDs
and limits. Input IDs are `0..input_count`; node N produces ID `input_count+N`.
IDs are scoped to their plan. Each node may reference inputs and preceding nodes
only. This single-assignment representation rejects forward/self references and
cycles without a scheduler. Inputs can be shared by multiple operations.
Output IDs may repeat or refer to original inputs without copying payloads.
Empty plans and empty output lists are valid.

Available operators cover the built-in scalar implementations (head-shape
operators share one copying reshape implementation, and quantized GEMV/embedding
select format-specific candidates):

| Operator | Input shapes | Inferred output |
| --- | --- | --- |
| Add / Multiply | Two equal `[N]` vectors | `[N]` |
| Scale | `[N]` and embedded factor | `[N]` |
| Dot | Two equal `[N]` vectors | Rank-zero scalar |
| GEMM | `[M,K]`, `[K,N]` | `[M,N]` |
| GEMV | `[M,K]`, `[K]` | `[M]` |
| QuantizedGEMV | `[K]`, packed weight `(M,K)` bound at execution | `[M]` |
| QuantizedMatmul | `[T,K]`, packed weight `(M,K)` bound at execution | `[T,M]` |
| RMSNorm | Two equal `[N]` vectors, finite positive epsilon | `[N]` |
| Embedding | FP32 table `[V,D]`, separate token input of length T | `[T,D]` |
| QuantizedEmbedding | packed `(V,D)` weight bound at execution, separate token input of length T | `[T,D]` |
| SiLU | `[N]` | `[N]` |
| SwiGLU | Equal gate/up `[N]` vectors | `[N]` |
| Softmax | `[N]`, finite logits and negative-infinity masks | `[N]` |
| CausalAttention | Q `[T,H,D]`, K `[S,G,D]`, V `[S,G,E]`, config | `[T,H,E]` |
| CachedAttention | Q/K/V `[T,*,D]` plus a caller-borrowed KV cache | `[T,H,D]` |
| CachedRope | `[T,H,D]` plus a caller-borrowed KV cache | `[T,H,D]` |
| Flatten | any contiguous shape | `[elements]` |
| AddRows / SwiGluRows | Equal `[T,D]` matrices | `[T,D]` |
| RmsNormRows | `[T,D]`, shared weights `[D]`, finite positive epsilon | `[T,D]` |
| SplitHeads | `[H*D]` or `[T,H*D]`, explicit positive H and D | `[1,H,D]` or `[T,H,D]` |
| MergeHeads | `[T,H,D]`, positive H and D | `[T,H*D]` |
| RoPE | `[T,H,D]`, validated config and contiguous start position | `[T,H,D]` |

Compilation validates operand counts/references, infers shapes, checks storage
arithmetic, validates outputs and bounds planned buffer storage before payload
allocation. Rank and numerical behavior match the scalar kernel contracts;
nonfinite inputs/factors follow the operation-specific contracts; softmax rejects
NaN, positive infinity and nonempty fully masked input. Empty reductions
produce zero. Scalar Dot results are stored as an owning rank-zero FP32 tensor.

`plan.execute(&inputs, &registry)` checks every supplied owning tensor's shape
and actual capacity against the plan before running nodes. It then constructs
owning buffer slots for that execution and executes each operation through the registry in
declaration order. Reports identify the implementations that actually completed.
No input is mutated. An error drops private partial results; no partial execution
is returned. Results are deterministic on the same kernel/build with identical
inputs, subject to the documented FP32 behavior; cross-platform bit identity is
not promised.

## Packed weights

`ExecutionPlan::new_with_packed_weights` accepts `PackedWeightShape` descriptors
and `Operator::QuantizedGemv { weight }` nodes. The plan owns only shape
metadata; the caller supplies matching `rci_quant::QuantizedMatrix` views to
`execute_with_packed(inputs, tokens, packed, registry)`. Before any node runs,
the packed-weight count and every matrix's `rows`/`cols` must match the plan.
Construction rejects non-block-aligned column counts. A plan requiring packed
weights rejects plain `execute` with `PackedWeightCount`. `PackedSession`
validates and retains borrowed matrices across runs, while
`WorkerPool::try_submit_packed[_with_tokens]` moves validated
`OwnedQuantizedMatrix` buffers into a queued request. Packed weight bytes are
never decoded into plan-owned FP32 storage and are not charged to the pool's
FP32 payload lease.

## Cache-backed attention

`Operator::CachedAttention { scale, context_length, layer }` takes current
Q/K/V rows, stages K/V into the caller-borrowed `KvCache`, and attends over the
committed prefix plus those staged rows. The query position is the cache
position captured at execution, so one plan is reused for repeated decode steps.
`execute_with_cache(inputs, tokens, packed, cache, registry)` preflights scale,
context length, layer, cache shape, capacity and the absence of an unfinished
transaction before running any node.

`Operator::CachedRope { config }` applies the same rotary kernel with the
cache's committed position as the contiguous start. It does not stage rows. A
plan containing cached attention must still stage every cache layer; cached
RoPE contributes no staged layer.

Execution is transactional: successful plans commit every staged layer once;
any error aborts all staged rows, leaving the committed prefix and cursor
unchanged. Because `KvCache::commit` requires every cache layer, a plan using a
multi-layer cache must stage each layer in the same execution. `CachedAttention`
still uses the scalar causal-attention implementation and adds no new numerical
path.

`Operator::Flatten` copies any contiguous tensor into a rank-one tensor without
changing element order. It uses the existing reshape kernel and is useful for
squeezing a one-token `[1,D]` result back to `[D]`.

`Execution` owns intermediate buffer slots and borrows its input array. `output(index)`
returns a shared reference whose lifetime is bounded by the execution. Rust
prevents mutation or destruction of borrowed input storage while results are
live. Each call uses fresh intermediates, so a plan may be rerun without retaining
previous execution state. The execution does not borrow the plan or registry.

## Resource scope and current limits

Defaults allow at most 4,096 total FP32 tensors/token inputs, 4,096 nodes and 128 MiB of
retained FP32/u32 payload. The output-ID count is also bounded by the tensor limit. Compilation
budgets logical input bytes plus planned slot bytes and shared attention scratch. The diagnostic
`logical_payload_bytes()` still sums every logical result before reuse and may
exceed that budget. At execution, actual input and slot capacities count; a plan
that fits logically can fail with oversized input Vec capacity or allocation
rounding. Checks do not reserve RAM.

## Lifetime analysis and buffer reuse

`plan.memory_plan()` exposes computed tensor lifetimes, assigned slots, shapes,
logical bytes before reuse, and planned payload after reuse. Each computed
value is live from its producing node through its last consuming node. Results
with no consumers are live through their producing node. Selected outputs are
pinned through the execution end, including repeated output IDs. Inputs are
externally owned and are never reusable scratch buffers.

Planning visits nodes in declaration order and chooses the first compatible
slot whose former value's final consumer is strictly earlier than the current
node. Compatibility requires identical shape, including rank; equal byte size
alone is insufficient. This deterministic greedy policy is conservative and
is not an optimal memory planner. It retains slots of obsolete shapes rather
than reallocating them, so planned storage may exceed the minimum live payload.

At execution, the output slot is temporarily taken out of the slot table while
its operands are borrowed. A node never reuses a slot containing one of its own
operands, even on their final use. Kernels overwrite every logical output;
reused storage is not zeroed between nodes. Dot explicitly writes its returned
scalar into the rank-zero output slot. No raw pointer or unsafe aliasing is
involved. Slots allocate lazily and remain allocated until execution drop;
values whose lifetimes ended may be overwritten and are not externally exposed.
Only selected outputs and per-node reports escape execution.

For example, 100 Scale nodes on a four-element FP32 input have 1,616 logical
bytes before reuse. The chain requires two alternating 16-byte intermediate
slots plus its 16-byte read-only input: 48 planned and retained payload bytes.
A 48-byte budget passes; 47 bytes fails at compilation. Adjacent nodes use
distinct slots because the current operand must remain readable while the
output is written. This is a storage reduction, not a measured speedup claim.

No in-place write, dead-node elimination or reuse across executions is implemented.
Payload budgets exclude metadata, reports, allocator overhead, registry storage
and any other live executions. Metadata counts are bounded; this is not a process
RSS or concurrency admission guarantee. Payload allocation is fallible; ordinary
metadata/report allocations follow Rust allocation behavior.

The runtime has no cancellation, tokenizer, architecture registry, KV cache or
model-loading path. Causal attention nodes are available as described below. M1 is partially
implemented; the complete synthetic forward-pass fixture is now described in
SYNTHETIC_TRANSFORMER.md. This projection/residual graph exercises the initial execution slice:

```sh
cargo run -p rci-runtime --example synthetic-plan --locked
```

Expected outputs: residual `[8, 12]`, squared norm `[208]`, 52 retained payload
bytes and four reported scalar implementations. The inputs account for 24 bytes;
three vector intermediates and one scalar account for another 28.

## Verification

Four ownership tests cover native types, scalar/empty shapes, exact lengths,
retained capacity, mutation through checked views, allocation limits and byte
overflow. Seventeen runtime tests cover all seven operations, branching/shared
inputs, repeated executions, reports, invalid references/arity/shapes/epsilon,
input validation, payload and metadata limits, actual capacity preflight, output
sharing, empty reductions and result-storage overflow. Reuse coverage includes
100-node budget-bound chains, output pinning, repeated/late consumers, exact-shape
compatibility and zero-byte slots. One generated test checks 100 deterministic
40-node DAGs against an independent interpreter that stores all logical results,
runs each plan twice and checks disjoint lifetimes within every shared slot.
Executable docs demonstrate
plan construction, while compile-fail docs cover owner-view and execution-output
lifetimes. Native x86-64 and ARM CI passed for the earlier runtime slices.

The newer typed-token, RoPE, attention and synthetic decoder slices are
documented below and in SYNTHETIC_TRANSFORMER.md.

## Session lifecycle

`plan.create_session(&registry)` creates a synchronous session in `Idle` state,
borrowing the immutable plan and registry. `session.run(Vec<OwnedTensor<f32>>)`
consumes the run's inputs and invokes the same validated execution implementation
as direct `plan.execute`. Successful runs enter `Completed` and expose outputs,
reports and retained-payload bytes through read-only accessors. Input passthrough
outputs refer to the session-owned input tensors; computed outputs refer to its
owned reusable slots. There are no self-referential borrows or payload copies.

Every new run releases the previous run's inputs, slots and reports first.
Validation or execution errors enter `Failed` and retain no supplied inputs,
partial results or previous outputs. The error is returned to the caller rather
than stored in the session. A failed session may run again directly or reset.
Numerical nonfinite values retain the scalar contracts and do not automatically
mark a run failed. Empty plans may complete with zero outputs.

`reset()` releases all per-run payloads, reports and container capacity and
returns to `Idle`; repeated resets are valid. Drop releases the same owned state
automatically. The plan and registry remain external shared resources. Sessions
do not preserve scratch buffers across runs. This conservative reset contract
avoids stale request data; it does not promise zeroization of deallocated memory.
Output references borrow the session, so Rust prevents reset/rerun/drop while
those references remain in use.

Independent sessions may share the same immutable plan and registry. Native
thread tests exercise separate sessions on four threads; each kernel still
executes on one calling thread. No internal worker pool, asynchronous run,
cancellation, KV state or model inference session is implemented. Payload budgets
apply per execution and exclude other sessions and metadata/report overhead.

Eight session tests cover run/reset/drop behavior, 200 changing-input runs,
failed shape/count/capacity validation, clearing previous success on failure,
recovery, passthrough/duplicate outputs, direct-execution parity, independent
sessions/threads and reused slots with pinned outputs. Two additional doctests
cover the public API and reject reset while an output is borrowed.

## Explicit worker policy

`WorkerConfig::new(count)` validates the worker request. The current synchronous
backend accepts exactly one worker, running on the calling thread. Zero and
multiple workers return `RuntimeError::UnsupportedWorkerCount`; there is no
silent fallback or automatic CPU-count selection. The count is private, so
callers cannot construct an unchecked configuration.

`plan.execute_with_config(inputs, registry, config)` and
`plan.create_session_with_config(registry, config)` select the explicit policy.
Existing execute/create_session methods use the same one-worker default.
`worker_config()` on an execution or session reports that policy; reset preserves
it. No internal threads, nested parallelism, affinity or NUMA placement are
introduced. Independent caller-managed sessions can still run concurrently.
A separate request-level pool is documented below. A diagnostic scaling
command is described in [the benchmark guide](BENCHMARK_HARNESS.md).

## Larger synthetic feed-forward graph

```sh
cargo run -p rci-runtime --example synthetic-feed-forward --locked
```

This fixture builds three layers at width four and hidden width six. Each layer
computes weighted RMSNorm, two GEMV projections, their elementwise product, a
down projection and a residual addition. A final Dot computes squared norm.
Normalization and projection weights are shared across layers; the original
input, final residual and scalar norm are selected outputs. This is synthetic
multiplicative gating with no SiLU, attention, RoPE, KV state or model loader.
It does not qualify a complete transformer or any model architecture.

The example uses one explicit worker, executes 19 nodes, prints every actual
scalar implementation and resets its session. It reports 684 logical payload
bytes before reuse and 444 planned bytes in inputs/seven reusable slots. Reset
returns to Idle with zero retained payload. The residual is approximately
`[-0.14326325, -0.04610340, 0.2930153, -0.1801599]` and squared norm `0.14096543`.
These are numerical/storage examples, not throughput measurements.

Two integration tests validate worker requests/default parity and the synthetic
graph across four widths, three hidden widths and three depths (36 combinations,
up to eight layers). Independent f64 mathematics checks outputs with absolute
plus relative tolerance `2e-5 * (1 + abs(expected))`. Each graph also verifies
per-node scalar/threading reports, planned versus actual retained capacity,
unchanged passthrough input, direct/session parity and reset behavior.

## Bounded request worker pool

`WorkerPool::new(PoolConfig { workers, queue_capacity, max_payload_bytes })` creates a fixed set of
named threads and a bounded FIFO request channel. Supported limits are 1–64
workers and 1–1024 waiting requests. Queue access is serialized; execution runs
outside the queue lock. Request completion order is unspecified. Within each
request, declaration-order operators and scalar kernels remain single-threaded.
This is request-level concurrency, not parallel GEMM or graph-node scheduling.
Direct/session `WorkerConfig` therefore still accepts only one calling-thread
worker. The pool creates no nested pools and does not infer CPU availability.

`try_submit(Arc<ExecutionPlan>, Arc<KernelRegistry>, Vec<OwnedTensor<f32>>)` moves
inputs into a request and returns a `JobHandle`. Input count, shapes and retained
capacity are validated before queueing. Full queues return `QueueFull`
immediately, dropping that rejected request's inputs. Active work is bounded
by the worker count; queue slots count waiting requests. Completed results are
outside the queue-count bound but remain inside the payload budget.

Admission atomically reserves the entire per-plan `max_payload_bytes` allowance
against the pool's aggregate budget before queueing. A request that cannot obtain
that allowance returns `PayloadBudgetExceeded`. Using the full plan allowance
conservatively covers slot allocation rounding and excess input capacity. Choose
per-plan limits deliberately: a default 128 MiB plan reserves 128 MiB even for a
small graph. This may reject work that a tighter plan could admit.

Success shrinks the reservation to the result's actual input/slot Vec capacities.
The result keeps that reservation until it drops, including while buffered in an
unobserved handle or retained after pool shutdown. Queue rejection, failed work,
unwinding panics and abandoned result handles release their reservations.
`pool.reserved_payload_bytes()` reports current reserved bytes, not RSS. Atomic
checked addition prevents concurrent over-admission; zero budgets accept only
requests with zero plan allowance. There is no blocking admission or fairness
promise among concurrent submitters.

The budget excludes thread stacks, plan/registry data, metadata/reports, allocator
overhead, OS memory and input buffers still owned outside the pool. It also
does not reserve physical RAM or guarantee allocation success. Inputs must be
constructed before submission, so their initial allocations cannot be governed
by this pool's admission check. Other pools have independent budgets.

`job.wait()` returns `OwnedExecution`, which owns input tensors and computed slots
and exposes outputs/reports/capacity without borrowing a plan or registry. Shared
resource Arcs are retained while a request runs. Duplicate output IDs share
storage. Dropping a job handle abandons result observation, not execution; the
worker finishes and releases an unobserved result. Invalid execution returns a
structured `PoolError::Execution` without exposing partial state. Unwinding
request panics become `WorkerPanicked` and the worker can process another request.
The normal panic hook may still log. Abort builds and allocation aborts cannot
be recovered by catch_unwind.

Dropping the pool disconnects submission, drains accepted work and joins every
worker. This can block until requests finish; there is no timeout or cancellation.
Thread-spawn failure cleans up workers already created. Finished results and
handles remain usable after the pool drops. No unsafe code or external thread
runtime dependency was introduced.

```sh
cargo run -p rci-runtime --example pooled-requests --locked
```

The example submits four three-layer synthetic graphs to two workers and observes
their owning results after pool shutdown. Every result has 19 scalar-node reports,
444 retained payload bytes and squared norm near 0.14096543. It does not measure
throughput or establish thread-scaling speedup.

Thirteen pool tests cover configuration limits, parity with direct execution at
one/two/four workers, reverse-order result observation, failure isolation,
abandoned handles, result/resource lifetimes and repeated pool teardown. Private
barrier-controlled tests verify concurrent work and nonblocking queue saturation,
drain/join behavior and panic recovery. Admission tests cover retained result
charges, shrink/release, queue rejection rollback, input validation, zero budgets
and atomic admission from 16 simultaneous contenders. Native x86-64 and ARM CI passed for the pool commit c2901be;
affinity, NUMA placement and performance qualification remain pending.

## Typed token inputs and decoder nodes

`TokenInput::from_vec(Vec<u32>, max_bytes)` owns integer IDs and bounds their
retained Vec capacity, including unused capacity. It exposes only a shared slice
and capacity byte count; it does not validate a vocabulary until used by an
embedding node. No FP32 storage is reinterpreted, and no tokenizer dependency is
introduced. Convert external `TokenId` values explicitly to their u32 IDs;
checkpoint/tokenizer compatibility remains the caller's responsibility.

`ExecutionPlan::new_with_tokens(fp32_shapes, token_lengths, nodes, outputs, limits)`
declares fixed-length token input buffers. `TokenInputId` indexes that separate
list; `TensorId` continues to index FP32 inputs followed by computed FP32 results.
Token inputs do not shift computed TensorIds. An embedding node has one TensorId
operand (the table) and `Operator::Embedding { tokens: TokenInputId(index) }`.
Its result shape is `[token_length, table_width]`. Token IDs cannot name computed
FP32 results, and token buffers cannot be selected as FP32 outputs.

Use `plan.execute_with_tokens(&fp32_inputs, &token_inputs, &registry)` for direct
execution, `session.run_with_tokens(fp32_inputs, token_inputs)` for an owning
session, and `pool.try_submit_with_tokens(plan, registry, fp32_inputs, token_inputs)`
for pool submission. The direct API also has execute_with_tokens_and_config.
Existing methods pass no token inputs and retain their behavior for FP32-only
plans. Calling those methods on a plan requiring tokens returns TokenInputCount.
`token_input_length(id)` inspects a declaration; `token_inputs()` on an execution,
session or pool result exposes retained buffers read-only.

Shared preflight checks counts, FP32 shapes, token lengths, all retained input
capacities and planned slot capacity. It checks every embedding ID against each
table's inferred vocabulary before allocating intermediates or reserving/queueing
pool work. This includes shared tokens used with different vocabularies, computed
tables and zero-width embeddings. Empty sequences are valid. Token declaration
byte arithmetic and metadata counts are bounded during compilation.

Logical/planned memory totals include token bytes; actual execution and pool
reservations include token Vec capacity. Tokens remain live with all other inputs
through result drop or session reset. They are not scratch slots and are never
reused as float outputs. Failed runs release tokens and partial results, as for
FP32 input failures. Direct results borrow token buffers; session/pool results
own them. The pool's same reservation/shrink/drop accounting covers both types.
Other payload-budget exclusions continue to apply.

SiLU, SwiGLU and softmax currently operate on rank-one vectors and use the scalar
numerical/mask contracts in SCALAR_KERNELS.md. They do not silently flatten an
embedding matrix or implement batched transformer blocks.

```sh
cargo run -p rci-runtime --example token-scores --locked
```

This separate synthetic fixture embeds `[4,0,4]` from a five-row, width-three
table, projects rows onto two vectors, computes SiLU and SwiGLU scores, and
softmaxes the scores across tokens. It reports six actual kernel selections,
180 retained payload bytes, and probabilities approximately
`[0.37075496, 0.25849012, 0.37075496]`. Duplicate output IDs share storage.
These are token-scoring probabilities, not model logits or inference results.
The existing feed-forward benchmark fixture retains its original raw product.

Ten integration tests compare twelve width/token fixtures against independent
f64 embedding/projection/activation/softmax mathematics, and cover declaration
errors, metadata limits, token capacity/logical accounting, count/length errors,
late invalid IDs, shared/computed tables, empty/zero-width cases, session
reset/failure/recovery, pool rejection/result charges, one/two/four-worker parity
and result lifetime after shared resource destruction. A failure after a completed
SiLU node also verifies session cleanup and pool lease release on softmax errors.

## RoPE plan nodes

`Operator::Rope { config: RopeConfig, start_position: u32 }` takes one rank-three
FP32 operand and preserves its shape. Compilation validates rotary width, rank
and the contiguous position range against the config's context length, including
empty shapes. The runtime re-exports RopeConfig and RopeLayout. Position settings
belong to the immutable plan; different offsets currently require different plans.
They are separate from token IDs and do not allocate a per-request position array.
Kernel-level requests additionally support explicit nonmonotonic position slices.
See SCALAR_KERNELS.md for layout, partial-rotation and numerical contracts.

Nodes dispatch through scalar.f32.rope and participate in the same exact-shape
buffer reuse, reports, direct/session/pool ownership and budget accounting as
other FP32 nodes. RoPE does not create KV state or implement attention. The token
scoring fixture still has no attention/rotary transformer block.

## Causal attention nodes and scratch

`Operator::CausalAttention { config: CausalConfig }` has three FP32 operands in
Q,K,V order. Runtime re-exports CausalConfig. Compilation enforces the reference
shape/head/context contracts and infers `[query_tokens,query_heads,value_width]`.
Request-level numeric validation occurs through kernel dispatch, with errors
retaining the node index and typed attention source. No partial result escapes.

Compilation sizes one reusable f64 scratch buffer to the maximum key count of
any nonempty-query attention node. `memory_plan().workspace_bytes()` reports this
planned amount. `planned_payload_bytes()` includes it; `logical_payload_bytes()`
continues to sum only logical tensors/token inputs. Both compilation and preflight
include scratch alongside inputs and reusable slots in the payload limit.

Each execution allocates scratch through the checked/fallible owning tensor path,
then checks its actual capacity and available slot capacity before running nodes.
It remains owned in ExecutionStorage through result drop, session reset or error.
Pool admission reserves the full plan allowance, and result shrink retains the
actual scratch capacity charge. Scratch is separate from FP32 slots and never
exposed as an output. Reports distinguish FP32 storage from F64 accumulation and
show per-request workspace bytes. No persistent KV cache or scratch across runs
is introduced. Existing metadata/RSS exclusions apply.

The `causal-attention` example runs GQA through a session, reporting 24 scratch
bytes and 168 retained payload bytes, then resets. See CAUSAL_ATTENTION.md for
numeric validation, causal positions, typed scratch and integration tests.

## Matrix decoder operations and complete synthetic graph

AddRows, RmsNormRows and SwiGluRows explicitly operate on rank-two matrices;
normalization shares a rank-one weight vector across rows. SplitHeads and
MergeHeads copy contiguous storage into new output slots with checked head
products; both report scalar.f32.reshape. Existing rank-one operators keep their
original contracts. The complete synthetic decoder example connects these with
embeddings, GEMM, RoPE, attention and final logits. See SYNTHETIC_TRANSFORMER.md
for numerical validation, output/memory diagnostics and remaining limitations.
