# Kernel registry

`rci-kernels::registry::KernelRegistry` selects and executes built-in FP32 kernels.
Create a registry once to detect process capabilities, then pass typed Request
values to `run`. The registry module has a runnable dot-product example.

```sh
cargo run -p rci-kernels --example inspect-kernels --locked
```

The inspector prints detected hardware, thirty-seven compiled scalar descriptors,
and the selection report from an executed dot product whose result is 14. It
makes no SIMD or throughput claim.

## Contract

Requests cover Add, Multiply, Scale, Dot, Gemm, Gemv, QuantizedDot,
QuantizedMatvec, QuantizedMatmul, QuantizedEmbedding, RmsNorm, Embedding, Silu, SwiGlu, Softmax,
Rope, CausalAttention, AddRows, RmsNormRows, SwiGluRows and Reshape. They hold
validated FP32 tensor views and exclusively borrow output where applicable.
The request's operation, shapes, layouts and actual starting alignments come
from those views, rather than caller-supplied workload summaries. Shared
validation helpers enforce the same scalar and dispatch contracts before any
selection or output write; RMSNorm epsilon, every embedding ID and softmax
logit/mask validity are checked too. Embedding carries a separate u32 ID slice;
its tensor operands and precision descriptors describe the FP32 table/output.
Embedding workload dimensions are vocabulary,tokens,width; vector workloads
report length. See SCALAR_KERNELS.md for numerical and mask contracts.

Every internal candidate couples a descriptor with an executable function.
Descriptors include operation, operand storage/accumulation precision, backend,
architecture restriction, required process-usable features, supported layout,
starting alignment, reduction-size multiple, empty-shape support, scratch bytes,
threading ownership and priority. The registry is immutable after construction.
External callers can inspect descriptors but cannot insert arbitrary descriptors,
provide fake CPU capabilities or claim an implementation was compiled.

Selection checks only candidates compiled for the requested operation:

1. Validate input/output ranks, dimensions and operation parameters.
2. Check architecture and required feature usability, including OS enablement.
3. Check layouts, starting alignment, reduction size and empty-shape constraints.
4. Reject unsupported fixed candidate scratch; validate attention’s typed request scratch.
5. Choose the highest-priority eligible implementation, breaking ties by kernel ID.
6. Execute that exact candidate and return its selection report after success.

Unknown or absent process feature evidence fails eligibility. Raw CPUID flags
and global compile-time target features do not establish eligibility on their
own. Scalar candidates require no optional ISA, accept all validated tensor
layouts and valid empty shapes. Attention requires caller-supplied f64 scratch;
other scalar candidates need none. They always provide a
fallback for valid FP32 requests in the built-in registry. Malformed requests
return typed errors, rather than being made valid by fallback.

Quantized dot, matvec, matmul and embedding requests carry an explicit
`QuantType` plus packed byte slices, never typed packed tensors. FP32 operands
and outputs remain views and must be contiguous. Twenty scalar candidates cover
Q4_0/Q4_1/Q5_0/Q5_1/Q8_0 dot, matvec, row-wise matmul and row gather;
descriptor `dtype`
records the packed format and
accumulation stays F32. The other format's candidate is rejected with
`Rejection::DType`, reduction width must be a multiple of 32, and row/matrix
lengths and embedding IDs are validated before any write. Packed bytes are not
reinterpreted as scalars.

Only scalar candidates exist in production today. Tests inject private mock
candidates to check rejection and deterministic ordering; those mocks are not
optimized implementations and never establish SIMD execution support. Adding
future optimized candidates requires actual compiled entry points plus tests and
operation-specific stride/alignment constraints. The current descriptor schema
is a foundation and does not express every future SIMD packing requirement.

## Diagnostics and limits

`select(&request)` previews selection without executing or writing output. A
preview does not prove a kernel ran. `run(request)` returns DispatchResult with
an optional dot-product scalar value and the successful execution's report.
Reports serialize to JSON and include the workload, selected descriptor and
eligibility/rejection reasons for every compiled candidate for that operation.
Uncompiled backends are absent, not presented as available.

`registry.hardware_info()` fills compiled_kernels from the actual registry.
`HardwareInfo::detect()` and the standalone hardware inspector still leave
that field empty because hardware discovery does not depend on the kernel
crate. This avoids implying that hardware capability creates executable code.

Capabilities are sampled at construction, not pinned to a CPU or continuously
refreshed. The existing heterogeneous-CPU and compiler target-feature caveats
in HARDWARE_DISCOVERY.md apply. There is no autotuning, affinity, parallel
execution, external registration, forced backend option, SIMD, packing or
separately dequantized GEMM.
Only attention has a typed scratch handoff; generic fixed candidate scratch remains unsupported. Source scalar loops may be autovectorized by the compiler.
Reports and metadata are allocated during dispatch; overhead has not been tuned.

The initial ten dispatch tests check the original seven executable paths, preview serialization, invalid
requests without writes, strided/empty requests, missing/unknown/unusable
features, architecture/layout/alignment/shape/scratch rejection, deterministic
priority and explicit no-candidate errors. Existing numerical kernel tests
continue to verify the shared validation refactor.

```sh
cargo test -p rci-kernels --locked
```

Eight decoder-operator tests additionally execute embedding, SiLU, SwiGLU and
softmax, check their selected IDs, and verify invalid embedding/softmax previews
fail without writing. The built-in registry now has thirty-seven scalar
descriptors, including twenty quantized dot/matvec/matmul/embedding entries.

RoPE requests carry validated RopeConfig and explicit or contiguous integer
positions. Selection checks rank-three equal shapes, rotary width and the full
position range before any writes. Its workload dimensions are tokens,heads,width;
reduction size is one. The selected implementation is scalar.f32.rope.

Causal attention carries Q/K/V and mutable f64 scratch, and reports FP32 dtype
with F64 accumulation. The candidate workspace_bytes is its fixed minimum (zero);
SelectionReport.workspace_bytes records the actual request-dependent requirement,
validated against supplied scratch. Other reports carry zero. Attention workload
dimensions are query_tokens,key_tokens,query_heads,kv_heads,key_width,value_width.
Preview validates all finite inputs and scratch without writes. See CAUSAL_ATTENTION.md.

The row helper workloads report rows,width (normalization reduction width, other
row helpers one). Reshape reports element count and requires contiguous layouts;
it copies equal-element-count storage and never exposes aliasing views. Runtime
SplitHeads/MergeHeads share that implementation. See SYNTHETIC_TRANSFORMER.md.
