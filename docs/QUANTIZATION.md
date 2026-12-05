# Quantization blocks

`rci-quant` implements the byte-level contracts for the Q4_0, Q4_1, Q5_0, Q5_1
and Q8_0 block formats used by GGUF, plus unquantized F32, F16 and BF16
fallbacks. It provides scalar decode, dot-product and matvec references, and
the kernel registry exposes format-specific dispatch entries.

The unquantized fallbacks exist so checkpoints can travel through the packed
matrix path even when a row width is not a multiple of 32 (for example the
172-wide `ffn_down` tensor in `stories260K`). They store one element per block
and therefore accept any column count.

## Block layouts

The quantized formats use `QK = 32` elements per block.

| Format | Bytes per block | Layout |
|---|---|---|
| F32 | 4 | little-endian IEEE 754 binary32, one element per block |
| F16 | 2 | little-endian IEEE 754 binary16, one element per block |
| BF16 | 2 | little-endian bfloat16, one element per block |
| Q4_0 | 18 | little-endian binary16 `d`, then 16 packed bytes |
| Q4_1 | 20 | binary16 `d`, binary16 `m`, then 16 packed bytes |
| Q5_0 | 22 | binary16 `d`, four high-bit bytes, then 16 packed bytes |
| Q5_1 | 24 | binary16 `d`, binary16 `m`, four high-bit bytes, then 16 packed bytes |
| Q8_0 | 34 | little-endian binary16 `d`, then 32 signed bytes |

Q4_0 element order follows the GGUF encoder: packed byte `j` stores element `j`
in its low nibble and element `j + 16` in its high nibble, each decoded as
`d * (nibble - 8)`. Q4_1 decodes `d * nibble + m`. Q5_0 uses the low/high
nibble plus its corresponding high bit, then `d * (code - 16)`. Q5_1 applies
`d * code + m`. Q8_0 decodes byte `j` as `d * int8(byte_j)`.

`f16_bits_to_f32` decodes signed zero, subnormals, normals, infinities and NaN
without an external dependency.

## Operations

- `decode_q4_0_block` / `decode_q8_0_block` validate exact block length and
  return `[f32; 32]`.
- `dequantize(format, row, out)` requires the row to be an exact number of
  blocks and `out.len()` to equal the decoded element count. F32, F16 and BF16
  rows accept any column count because their block size is one.
- `dot(format, row, x)` requires one input per decoded element. Products are
  accumulated in f64 and rounded once to f32, independent of block order.
- `matvec(format, matrix, rows, cols, x, out)` requires quantized columns to be
  block-aligned (unquantized columns are unrestricted), exact matrix/input/output
  lengths, and validates the whole shape before writing any output.
- `matmul(format, matrix, rows, cols, x, tokens, out)` consumes contiguous
  `[tokens, cols]` input and writes `[tokens, rows]`. Each packed block is
  decoded once per row and accumulated across all tokens, with the same
  per-token f64 accumulation order as `dot`.
- `row_bytes(format, cols)` rejects non-block-aligned column counts and checked
  multiplication overflow.
- `OwnedQuantizedMatrix` validates the same layout, owns an immutable
  reference-counted byte buffer and exposes a zero-copy `as_matrix` view for
  queued or multi-session execution.
- `QuantizedMatrix::new` borrows packed bytes for a validated `rows`/`cols`
  shape; `matvec` delegates to the same scalar reference without decoding the
  whole matrix into FP32.
- `Request::QuantizedMatmul` applies the same row product to every row of a
  `[tokens, cols]` FP32 matrix, producing `[tokens, rows]`.
- `Request::QuantizedEmbedding` gathers `ids.len()` rows from a packed
  `(rows, cols)` matrix into `[ids.len(), cols]` by validating every ID first
  and decoding only the selected rows.

Errors distinguish row alignment, length mismatch, invalid matrix shape,
unaligned columns and arithmetic overflow.

## Kernel-registry integration

`rci-kernels` now has `Request::QuantizedDot`, `Request::QuantizedMatvec`,
`Request::QuantizedMatmul` and `Request::QuantizedEmbedding`.
Packed matrix bytes stay untyped; the request carries an explicit `QuantType`
and FP32 tensor views for the vector operands, so packed data is never
reinterpreted as scalar storage. Dot takes one packed row and a contiguous FP32
vector. Matvec takes `rows` packed rows of `cols` values, plus contiguous FP32
input/output vectors.

Selection exposes one dot, matvec, matmul and embedding candidate for each of
F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1 and Q8_0; the unquantized candidates
are named `scalar.f32.packed_dot`, `scalar.f16.packed_dot` and so on. Their
descriptor dtype records the stored format while accumulation remains F32. A
request's format rejects the other formats' candidates with
`Rejection::DType`. Quantized candidates require contiguous vector operands and
a 32-element reduction multiple; the unquantized fallbacks use a reduction
multiple of one. Shape, row length, matrix length and
block alignment are validated before selection or output writes. Embedding also
rejects any out-of-vocabulary ID before writing. Dispatch is scalar; no SIMD or
fused path is claimed.

## Tensor metadata integration

`rci-tensor` exposes block metadata for every format (32 elements; 18/20/22/24/34
encoded bytes)
and accepts contiguous, block-aligned quantized shapes. Logical and storage byte
lengths derive from the block count; strided quantized layouts and unaligned
shapes fail explicitly. No typed view or scalar interpretation is created for
packed data.

## GGUF directory integration

`rci-gguf` recognizes GGUF tensor type IDs 2 (Q4_0), 3 (Q4_1), 6 (Q5_0), 7
(Q5_1) and 8 (Q8_0). Because
GGUF dimensions are fastest-first, the parser requires dimension zero to be a
multiple of 32 and computes `byte_len = elements / 32 * block_bytes`. Other
quantized IDs (for example Q4_1, Q5_0, Q5_1) still fail explicitly with
`UnsupportedTensorType`. Recognizing a directory entry is not an inference
claim.

## Tests and example

Eight tests cover binary16 edge cases, nibble order, signed Q8 values,
dequantization length/alignment errors, dot equivalence, multi-row matvec and
pre-write validation. A property test checks 256 cases per format that `dot`
matches dequantized products.

```sh
cargo test -p rci-quant --locked
cargo run -p rci-quant --example dequantize --locked
```

## Limits

- No K-quant block families.
- No SIMD, packing, autotuning or separately dequantized GEMM. `matmul` fuses
  block decode with accumulation but remains a scalar reference.
- The registry does not execute decoded model weights or a quantized checkpoint.
- Dot/matvec are scalar references intended as correctness oracles.
