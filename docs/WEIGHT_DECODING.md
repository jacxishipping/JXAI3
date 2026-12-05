# Bounded GGUF Tensor Decoding

`rci_model::decode_tensor` turns one validated tensor range into a contiguous
row-major `OwnedTensor<f32>`. It is a decode primitive, not a checkpoint loader:
the caller supplies the parsed `GgufInfo` and a byte snapshot of the file, and
receives only the requested tensor.

## Accepted inputs

- F32: little-endian IEEE 754 binary32.
- F16: IEEE 754 binary16, widened through `rci_quant::f16_bits_to_f32`.
- BF16: truncated binary32 bits, widened by shifting into the float exponent.
- Q4_0, Q4_1, Q5_0, Q5_1 and Q8_0: 32-element blocks decoded by
  `rci_quant::dequantize`.

Other GGUF tensor types are reported as `UnsupportedType`; widening integers or
F64 is not guessed. A tensor type must match the byte length it declares.

## Validation order

1. Locate the tensor by name or fail with `MissingTensor`.
2. Compute the element count with checked arithmetic.
3. Derive the expected encoded byte length from the tensor type and, for
   quantized formats, the 32-element block layout. Quantized element counts must
   be block-aligned.
4. Require the declared `byte_len` to equal the expected length.
5. Bounds-check `file_offset..file_offset + byte_len` against the supplied
   storage snapshot.
6. Reverse GGUF fastest-first dimensions to a row-major shape and confirm the
   element count matches.
7. Enforce the caller's FP32 byte budget before allocating.
8. Decode the whole range into owning FP32 storage.

Storage order is unchanged by decoding; only shape interpretation reverses. For
a GGUF `[in, out]` matrix the result is `[out, in]`, suitable for the existing
row-major GEMV plans. Quantized rows remain contiguous because dimension zero is
block-aligned and is the fastest dimension.

## Validated Llama loading

`LlamaSpec::load_weights(info, storage, max_bytes)` applies the decoder to every
tensor in a validated Llama map and returns `LlamaWeights`: token embedding,
final norm, optional untied output projection, and per-layer attention/FFN
weights. Loading is deterministic and eager in mapping order (embeddings, norm,
output, then layer blocks). A shared retained-capacity counter passes only the
remaining budget to each tensor, so the aggregate never exceeds `max_bytes`.

When the spec reports a tied output, `output_weight()` is `None` and
`output_projection()` returns the token embedding. Decoded GGUF `[embedding,
vocabulary]` becomes row-major `[vocabulary, embedding]`, which is also the
logit-projection orientation. Layer matrices follow the same reversal, for
example GGUF `[embedding, kv_width]` becomes `[kv_width, embedding]`.

Even a successful load is only FP32 storage: no graph, session, tokenizer state
or inference is created, and packed tensors are widened in memory.

## Zero-expansion packed path

`rci_model::packed_matrix` validates and borrows one quantized rank-two tensor as
a `rci_quant::QuantizedMatrix`, without decoding or copying. `LlamaSpec::
load_packed` uses it for every projection matrix and decodes only the rank-one
normalization vectors. `PackedLlamaWeights` therefore keeps encoded matrices
pointing into the caller's storage and allocates FP32 space only for norms;
`packed_bytes()` reports borrowed encoded bytes, while `retained_bytes()` covers
decoded norms and excludes metadata.

Matrix views expose `rows`, `cols`, `format`, encoded `bytes` and `matvec`, which
delegates to the validated scalar quantized matvec. Untied output matrices are
borrowed too; a tied output returns a copy of the token-matrix view. All
acceptance rules still apply: matrices must be rank two and one of the
supported quantized formats, byte
lengths and ranges are revalidated, and GGUF `[cols, rows]` becomes borrowed
`rows`/`cols` accessors. A packed load itself builds no graph; `LlamaSpec::ffn_plan`
separately constructs a checked residual FFN plan over these views (see
[LLAMA_PLANNING.md](LLAMA_PLANNING.md)).

```sh
cargo run -p rci-model --example decode-tensor --locked
```

## Limits

- The single-tensor decoder loads one range at a time; `LlamaSpec::load_weights`
  and `load_packed` loop over a validated map but perform no execution.
- The packed path still decodes rank-one norms to FP32; the FFN plan builder
  consumes borrowed projections but does not fuse dequantization.
- Decoding widens F16/BF16 and every quantized format to FP32, so retained bytes are four per
  element even for packed inputs. Streaming or packed execution is future work.
- The byte snapshot may come from a memory map, but this API does not own or map
  files itself.
- Trailing or overlapping ranges are validated per tensor, not as a global
  checkpoint layout.
