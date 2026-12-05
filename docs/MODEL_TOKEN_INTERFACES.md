# Model metadata and token interfaces

These interfaces validate abstract decoder dimensions, token-ID boundaries and
one Llama-family GGUF tensor map. They do not decode weights, implement model
tokenizers or execute an architecture. `rci-model` depends on `rci-tokenizer` and
the bounded `rci-gguf` directory parser; no unsafe code is added.

## Token contract

`TokenId(u32)` preserves numeric IDs without interpreting them as bytes or text.
`Vocabulary::new(size, specials)` requires a nonempty vocabulary and validates
optional BOS, EOS and unknown IDs. IDs are zero-based and must be smaller than
size. Missing specials remain None; BOS/EOS may share an ID. A maximum vocabulary
size of u32::MAX is supported (ID u32::MAX is therefore out of range).

`vocabulary.validate(ids, max_tokens)` checks sequence length and every ID before
an embedding lookup. It accepts empty sequences; execution layers may add
nonempty-input rules. Token count limits include special IDs.

`Tokenizer: Send + Sync` declares vocabulary, encode and decode. Encode options
control explicit BOS/EOS insertion and output-token limit. Decode options control
special skipping, input-token limit and decoded-byte limit. Backends must document
normalization, special handling and provenance. This trait does not bound an
external backend's internal allocations or prove checkpoint compatibility.
`MissingSpecial` is available to adapters that cannot satisfy an insertion request.

`ByteTokenizer` is a synthetic normalization-free UTF-8 fixture. IDs 0..255 map
to bytes, BOS is 256, EOS is 257 and no unknown token is declared. Encoding
preserves every UTF-8 byte; characters may take multiple tokens. Special insertion
is opt-in. Decoding rejects out-of-vocabulary IDs even when special skipping is
requested. In-vocabulary specials require explicit skipping, and malformed UTF-8
is rejected without lossy replacement. Byte/token counts are checked before
fallible output-vector reservation. Budgets are logical output limits and do
not include enum/allocator overhead or the caller's existing input allocations.
This fixture has no GGUF, BPE, SentencePiece or checkpoint compatibility.

## SentencePiece reference tokenizer

`SentencePieceTokenizer::new(pieces, scores, token_types, specials,
add_dummy_prefix)` implements the score-ranked adjacent-merge algorithm over
caller-supplied pieces. IDs follow piece order. Scores must be finite and match
the piece count; optional int32 token types must also match. Duplicate pieces,
empty pieces, type values outside 0..=6 and malformed type-6 byte tokens fail
explicitly. Tokens named `<0xXX>` provide byte fallback, using type 6 when token
types are present. Without token types, the `<0xXX>` shape identifies bytes and
special IDs classify control tokens.

Encoding prepends the `U+2581` dummy marker when configured, replaces ASCII
spaces with that marker, merges the highest-scoring adjacent pair whose
concatenation is a non-special piece, and falls back to bytes or the unknown ID.
Decoding maps `U+2581` back to a space, joins byte tokens, validates UTF-8 and
removes one leading dummy space. Special tokens require explicit skipping.
Token and byte limits are enforced.

`LlamaSpec::sentence_piece_tokenizer()` builds this from preserved GGUF arrays:
scores are required, `tokenizer.ggml.model` must be `"llama"` or `"spm"` when
present, and the dummy prefix is enabled. The type does not normalize text or
apply llama3-style regex pre-tokenization, so full checkpoint compatibility is
not claimed.

## GPT-2 byte-level BPE

`Gpt2BpeTokenizer::new(pieces, merges, token_types, specials)` implements the
standard GPT-2 byte-to-Unicode mapping and rank-ordered adjacent merges. IDs
follow piece order; merge indices are ranks. Each merge string must be
`"<left> <right>"`, both operands and the concatenated result must be pieces,
and duplicate pairs fail explicitly. Encoding maps input bytes to Unicode
symbols, repeatedly merges the lowest-rank adjacent pair, then maps symbols to
IDs. Decoding reverses the byte mapping and validates UTF-8. Token and byte
limits use the same contract as other backends. Special tokens require explicit
skipping. Special-token strings in input are not recognized specially, and no
Unicode normalization is applied.

`Gpt2BpeTokenizer::with_pre_tokenizer` selects `ByteLevelPreTokenizer::Gpt2` or
`Llama3` chunk boundaries before merging. The GPT-2 mode keeps contractions,
optional leading spaces with letters/numbers, number runs and punctuation runs
in one chunk. The Llama-3 mode groups at most three digits, allows one
non-newline punctuation prefix before letters and attaches trailing CR/LF to
punctuation. Chunking prevents merges across reference-like boundaries. It uses
Rust's Unicode character classes rather than the exact model regex, so
non-ASCII segmentation can differ. `LlamaSpec::gpt2_tokenizer(pre_tokenizer)`
builds this type from GGUF `tokens`, `merges` and token types when the model
label is `"gpt2"`.

## Abstract decoder metadata

Construct `ModelMetadata::new(architecture, dimensions, vocabulary)` from explicit
caller configuration. The architecture identifier is 1..64 lowercase ASCII
letters/digits/underscores. It is a label, not a supported-model claim.
`DecoderDimensions` records context, embedding and feed-forward lengths, block
count, attention heads and KV heads. All must be positive. The conventional
head layout requires embedding length divisible by attention heads and KV heads
dividing attention heads. Derived head dimension and KV width are exposed from
private validated state.

Construction checks representability of embedding/projection element products
and a per-layer K+V context product. These checks do not estimate all model bytes,
all-layer cache size, dtype storage or process RAM. The concrete Llama loader
adds optional RoPE metadata parsing, but this abstract metadata object does not;
architectures with other head dimensions, rotary layouts or tensor layouts still
need explicit adapters and their own validation.

`metadata.validate_tokens(ids)` checks IDs against the metadata vocabulary and
length against its context limit. This includes inserted specials. An arbitrary
external tokenizer with the same vocabulary size is not necessarily compatible:
matching ID-to-piece mappings, normalization, special IDs and model provenance
will be required by a future loader.

## Llama GGUF mapping

`LlamaSpec::from_gguf(&GgufInfo)` requires `general.architecture = "llama"` and
reads context, embedding, feed-forward, block, attention-head and KV-head counts
from `llama.*` metadata, RMSNorm epsilon from
`llama.attention.layer_norm_rms_epsilon`, vocabulary size from the
`tokenizer.ggml.tokens` string array, and optional BOS/EOS/unknown IDs.
`tokenizer_metadata()` preserves the tokenizer model/pre labels, token strings,
optional float scores, optional int32 token types and optional merge strings.
Scores and token types must match the token count when present; malformed array
containers or elements fail explicitly. This is data preservation, not an
encoder, normalization rule, merge algorithm or byte fallback. It then validates
the complete expected tensor set:

- `token_embd.weight`, `output_norm.weight`, optional `output.weight`
- per layer `attn_norm`, `attn_q`, `attn_k`, `attn_v`, `attn_output`,
  `ffn_norm`, `ffn_gate`, `ffn_up`, `ffn_down`

GGUF fastest-first dimensions are checked exactly. For example `attn_q` is
`[embedding, attention_heads * head_dim]` and `attn_k`/`attn_v` use the KV width.
Tensor types F32, F16, BF16, Q4_0 and Q8_0 are accepted. Missing, duplicated,
dimensionally wrong, extra or unsupported tensors fail explicitly; optional bias
variants are currently rejected rather than ignored. A missing `output.weight`
records a tied output projection. `required_tensor_count`, `rms_epsilon`,
`metadata` and `tied_output` are exposed.

This is a mapping validator, not a loader: weight bytes are not decoded, no
graph is built, and no inference or architecture-compatibility claim is made.
Exposing tokenizer arrays also does not make their IDs compatible with the
synthetic `ByteTokenizer`.

The built-in `ArchitectureRegistry` still has no supported entries.
`require_execution_support(metadata)` returns `UnsupportedArchitecture` for all
labels, including names that resemble existing model families. Private metadata
invariants establish dimensional consistency only. There is no weight ownership,
tokenizer loading, RoPE/attention configuration or inference session in this
crate yet.

```sh
cargo run -p rci-model --example token-boundary --locked
```

The example encodes `hello 🌍` with synthetic BOS/EOS, validates 12 token IDs
against a 128-token context, reports head dimension eight and KV width 16, then
reports that no executable architecture is available.

## Validation and next operators

Three new Llama tests cover untied and tied maps, metadata type/range failures,
invalid head relationships, duplicate/extra/missing/wrong-dimension tensors and
unsupported storage types. Five tokenizer tests cover vocabulary/special bounds,
normalization-free UTF-8, embedded NULs, explicit special handling, token/byte
budget edges, malformed UTF-8 and deterministic Unicode scalar coverage across
planes. Five model tests cover MHA/GQA dimensions, zero/invalid head
configurations, overflow, model-context and
vocabulary validation, and the empty execution-support registry. An executable
tokenizer doctest verifies Unicode round trips.

The current synthetic graph has RMSNorm, linear projections, a raw multiplicative
gate and residual additions. To approach the planned transformer fixture, add:

The complete synthetic decoder now includes matrix operations and final logits;
see SYNTHETIC_TRANSFORMER.md. Checkpoint mapping, tokenizer provenance, persistent
KV state and generation remain separate work.

Embedding, SiLU/SwiGLU and softmax now have scalar numerical/boundary tests
and built-in kernel dispatch entries; see SCALAR_KERNELS.md. Execution plans now
expose these operators with separate bounded u32 token inputs, including direct,
session and pool execution; see RUNTIME_CORE.md. The token-scoring example is
synthetic and does not establish checkpoint or tokenizer compatibility. RoPE now has explicit validated scalar/runtime settings; a causal MHA/GQA/MQA reference now participates in kernel and runtime dispatch
with bounded scratch accounting. See CAUSAL_ATTENTION.md. No metadata/checkpoint adapter selects those settings automatically. A complete synthetic decoder forward pass is validated independently; this does
not qualify any real checkpoint. A real
checkpoint, tokenizer provenance, supported dtype and reference comparison must
be chosen and validated separately before claiming model inference support.
