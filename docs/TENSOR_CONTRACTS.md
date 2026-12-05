# Tensor contracts

`rci-tensor` provides checked metadata and borrowed native scalar views. It has
no runtime dependencies and forbids unsafe code. Owning allocations, device
storage, arithmetic kernels and model loading are later work.

```rust
use rci_tensor::{DType, TensorMetadata, TensorShape, TensorViewMut};

let shape = TensorShape::new(&[2, 3])?;
let metadata = TensorMetadata::contiguous(DType::F32, shape)?;
let mut values = [0.0f32; 6];
let mut view = TensorViewMut::new(&mut values, metadata)?;
*view.get_mut(&[1, 2]).unwrap() = 7.0;
assert_eq!(view.as_view().get(&[1, 2]), Some(&7.0));
# Ok::<(), rci_tensor::TensorError>(())
```

The same example runs as a crate documentation test.

| Contract | Behavior |
| --- | --- |
| Rank | At most 32 dimensions; rank zero is a one-element scalar |
| Empty tensors | Any zero dimension means zero elements and zero required storage |
| Shape size | Checked product; empty tensors allow other dimensions of any size |
| Strides | Nonnegative element strides, with exactly one stride per dimension |
| Layout | Row-major contiguous or strided; singleton strides are irrelevant |
| Logical bytes | Element count times scalar byte size, including broadcasts |
| Storage bytes | Reachable span including padding, times scalar byte size |
| Backing storage | Must cover the required span; trailing storage is permitted |
| Indexing | Full coordinate required; invalid indices return None |
| Alignment | Measured from the actual view starting address; optional requirements checked |
| Ownership | Borrowed slices; mutable views hold exclusive storage borrows |

All shape products, span additions, byte sizes and index offsets use checked
arithmetic. Metadata fields are private and can only be built through validation.
For a nonempty strided tensor the minimum element span is
`1 + sum((dimension - 1) * stride)`. Empty tensors have zero span and canonical
contiguous strides of zero. Rank-zero scalars have span one and no strides.
Empty layouts are classified as contiguous. Contiguous slice access exposes
only logical elements, excluding unused trailing storage.

Immutable views support zero-stride broadcasts and overlapping reads. Mutable
views accept contiguous, transposed and ordinary padded layouts only when a
nonoverlap proof succeeds: sort nonsingleton axes by stride and require each
stride to cover the span of preceding axes. Broadcasts and overlaps fail with
UnsupportedMutableLayout. Some nonoverlapping interleaved layouts also fail
this conservative check; no general arbitrary-stride mutation is promised.

Typed views support f32, f64, i8, u8 and i32. The sealed TensorElement trait
prevents an external type from claiming a mismatched dtype. F16 and BF16 have
metadata byte sizes but no typed view implementation yet. Raw bytes cannot be
passed off as float or quantized values.

Q4_0, Q4_1, Q5_0, Q5_1 and Q8_0 describe 32-element blocks of 18, 20, 22, 24
and 34 encoded bytes. For these
packed dtypes, TensorMetadata accepts only contiguous row-major shapes whose
element count is block-aligned, computes logical/storage bytes from block
count, and rejects strided layouts and unaligned shapes explicitly. Packed
metadata is never a scalar storage view. Scale/minimum content validation and
decoding live in `rci-quant`.

Tests cover scalar/empty dimensions, rank and dtype errors, overflow, padding,
transposition, broadcasts, overlap, alignment, bounds and unsupported formats.
Property tests compare shape/stride arithmetic with wider arithmetic and
validate reachable storage spans and accepted mutable layouts against explicit
coordinate enumeration. Proptest 1.6.0 is a development-only dependency, pinned
for the Rust 1.85 baseline with process-forking features disabled.

```sh
cargo test -p rci-tensor --locked
```

## Owning native storage

`OwnedTensor<T>` now provides exact-length contiguous ownership, bounded retained
Vec capacity and checked views. See [runtime core](RUNTIME_CORE.md) for allocation,
mutation and execution-lifetime rules. Borrowed strided views remain available
independently; owning strided or quantized storage is not implemented.
