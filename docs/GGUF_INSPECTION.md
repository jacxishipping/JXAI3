# GGUF inspection

Inspect a local file without loading its tensor payloads:

```sh
cargo run -p rci-gguf --example inspect-model --locked -- /path/to/model.gguf
```

The example emits JSON to stdout and exits nonzero on parsing failure. It uses
buffered reads for directory inspection, so a small amount of adjacent data may
be read ahead. Tensor weights are not materialized or decoded. Library users can
call `GgufInfo::read(&mut reader, &ParseLimits::default())` with any Read + Seek
source. Parsing starts at byte zero and leaves the source at the directory end.

## Supported subset

Little-endian GGUF versions 2 and 3 are supported. Big-endian encodings and other
versions are rejected. All thirteen metadata types are represented, including
nested homogeneous arrays and UTF-8 strings. Float metadata is exposed as
F32Bits/F64Bits to preserve every bit pattern, including nonfinite values, in
JSON. Convert using f32::from_bits or f64::from_bits when numeric values are
needed. Empty arrays retain their element type.

Tensor types F32, F16, BF16, I8, I16, I32, I64 and F64 have explicit byte sizes.
Q4_0, Q4_1, Q5_0, Q5_1 and Q8_0 directories are recognized: dimension zero must be a multiple of
32 and byte lengths use the block encodings from `rci-quant`. Other quantized
types fail with UnsupportedTensorType carrying the tensor name and type ID.
Inspection does not claim execution support for any dtype or for the architecture
string in metadata. No model graph or compatibility validation is implemented yet.

Dimensions are preserved in GGUF order: dimension zero varies fastest. This
is different from the tensor crate's row-major dimension order. No implicit
conversion or typed data view is constructed. Rank must be 1 through 4 and
dimensions must be positive. Products and byte offsets use checked u64 arithmetic.

Alignment defaults to 32. A general.alignment override must be a positive U32
multiple of eight. Both the data-section start and each tensor's relative offset
are aligned. Nonoverlapping ranges may be out of order and may have gaps. All
ranges must fit the observed file length. Extra trailing bytes are accepted.
Metadata-only files may end at the directory without data-section padding;
there are no tensor ranges to access, and the reported hypothetical data offset
may exceed the file length. Padding byte contents are not checked.

## Resource and input validation

Default limits are:

| Resource | Limit |
| --- | --- |
| Metadata entries | 65,536 |
| Tensors | 100,000 |
| Individual string bytes | 1 MiB |
| Total decoded string bytes | 32 MiB |
| Metadata value nodes, including arrays | 1,000,000 |
| Total reserved array slots, including nested arrays | Same as metadata value budget |
| Elements in one array | 1,000,000 |
| Array nesting | 8; absolute recursion cap 32 even with custom limits |
| Directory bytes consumed | 64 MiB |

Keys are additionally limited to 65,535 bytes and tensor names to 64 bytes.
Keys require nonempty dot-separated segments of lowercase ASCII letters,
digits or underscores. Tensor names must be nonempty UTF-8 without NUL. Duplicate
metadata keys and duplicate tensor names are rejected. Bool encodings other than
zero or one, unknown metadata tags, invalid UTF-8, truncated fields and arithmetic
overflow fail explicitly. Arrays and strings check limits and remaining input
before reserving storage; arrays require enough remaining input for their
element type's minimum wire size. Array reservations are counted globally,
including unfilled ancestor slots. Fallible vector reservation handles resource errors.

These limits bound parser-controlled work and storage, not exact RSS: enum,
collection and allocator overhead add to wire sizes. Requested array slots are
bounded independently of decoded value counts. Increasing limits authorizes larger
resource use. Default limits can reject unusually large otherwise valid model
directories; callers may supply deliberate budgets. Payload size does not cause
a full-file allocation. No project-owned unsafe code is used.

Inspection observes a file snapshot, not immutable ownership. Callers must
prevent modifications/truncation before later using reported ranges. This
stage does not provide mmap, architecture loading, cancellation or a fuzzing
campaign. Random/property tests supplement targeted fixtures; they do not
establish exhaustive parser safety.

## Validation and format sources

Seventeen parser tests cover valid v2/v3 fixtures, all metadata tags, unpacked
types, quantized block sizing, alignment overrides, invalid shapes and ranges,
overlaps, unsupported formats, resource limits, malformed strings/keys/bools,
nested arrays and truncation at every byte of a valid fixture. Three property tests exercise random bytes,
mutations of valid directories, and structured nested arrays with exact value
budgets and truncations. A separate cross-crate integration test reads an owned
GGUF snapshot, decodes FP32 ranges with explicit dimension reversal, validates
tensor views, and executes scalar GEMV. A custom reader verifies no payload reads by
the parser. The inspector is also checked against a separately encoded Python
fixture and rejects its truncated form.

Format definitions were checked against the upstream
[GGUF specification](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md)
and [GGML type IDs](https://github.com/ggml-org/ggml/blob/master/include/ggml.h)
on 2026-12-03. Downloaded source SHA-256 values:

- docs/gguf.md: `64caa0360e093f1ff66bfa67016d24879b8d23acaf11095c0410ab778a2cb2a9`
- include/ggml.h: `b0d10baf33283843b70f36665be917ce38ddceb32ae19052739e64a1b26e7e94`

```sh
cargo test -p rci-gguf --locked
```
