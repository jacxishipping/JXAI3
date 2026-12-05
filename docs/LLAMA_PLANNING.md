# Llama FFN Plan Construction

`LlamaSpec::ffn_plan` builds a checked `rci_runtime::ExecutionPlan` for one
token's residual feed-forward block. Attention, token embedding, KV caching and
sampling are covered by later plan sections, not this FFN-only plan.

## Graph

The plan has two FP32 inputs and one FP32 output:

| ID | Value | Shape |
| --- | --- | --- |
| 0 | hidden state | `[D]` |
| 1 | layer FFN RMSNorm weights | `[D]` |

| Node | Operation | Inputs | Result |
| --- | --- | --- | --- |
| 0 | RMSNorm with the spec epsilon | 0, 1 | `[D]` |
| 1 | `QuantizedGemv` weight 0 (gate) | 0 | `[F]` |
| 2 | `QuantizedGemv` weight 1 (up) | 0 | `[F]` |
| 3 | SwiGLU | 1, 2 | `[F]` |
| 4 | `QuantizedGemv` weight 2 (down) | 3 | `[D]` |
| 5 | Add residual | 0, 4 | `[D]` |

The output is node result ID 7. `D` is the embedding length and `F` is the
feed-forward length.

## Packed weights

`LlamaFfnPlan::packed_weights(layer)` returns:

1. `layer.ffn_gate()`, shape `(F, D)`;
2. `layer.ffn_up()`, shape `(F, D)`;
3. `layer.ffn_down()`, shape `(D, F)`.

The plan records these as `PackedWeightShape` values only. At execution the
caller passes the matching `QuantizedMatrix` views to
`ExecutionPlan::execute_with_packed`. The execution borrows them for that call;
decoded FP32 projections are never materialized.

For every quantized format both `D` and `F` must be multiples of the 32-element
block width, because each packed row is block encoded. The unquantized F32,
F16 and BF16 fallbacks use one-element blocks, so their row width is
unrestricted and tensors such as a 172-wide `ffn_down` can execute without
padding. Alignment is validated when the `QuantizedMatrix` is constructed and
again by the kernel.

## Input contract

`ExecutionPlan::execute_with_packed` compares every supplied tensor's shape and
capacity and every matrix's `(rows, cols)` before any node runs. On failure no
partial result is returned. The caller keeps ownership of the hidden vector and
the copied norm vector for the duration of the execution.

The FFN norm is an FP32 plan input rather than model-owned storage. A caller can
copy `layer.ffn_norm()` into an `OwnedTensor` for each execution; for a real
decoder this copy and the plan's per-run intermediates should be assessed against
the payload budget.

## Limits

- One token and one FFN block per plan.
- The plan does not include Q/K/V projection, RoPE, attention or cache state.
- It does not read logits, apply the final norm, or sample tokens.
- Scalar packed evaluation only; `matmul` fuses block decode with accumulation,
  but there is no SIMD or separately dequantized GEMM.
- The plan is derived from a validated tensor map, so its dimensions inherit the
  spec's checked arithmetic, but it remains untrusted-input-safe only through the
  runtime's normal shape/capacity validation.

## Llama layer plan

`LlamaSpec::layer_plan(rope, attention_scale, limits)` extends the FFN plan to
one complete decoder layer for a single token. It uses `ExecutionPlan::execute_with_cache`,
so execution must supply a **one-layer** `KvCache` or `PagedKvCache` at the
layer's position.
`LlamaSpec::rope_config()` derives RoPE parameters from `llama.rope.*` when
available; callers can still supply an explicit `RopeConfig`. The attention
scale remains explicit.

## Inputs and packed order

Inputs are `[hidden D]`, `[attention RMSNorm D]`, `[FFN RMSNorm D]`.
`LlamaLayerPlan::packed_weights(layer)` returns, in plan order:

1. `attn_q`, `(query_width, D)`;
2. `attn_k`, `(kv_width, D)`;
3. `attn_v`, `(kv_width, D)`;
4. `attn_output`, `(D, query_width)`;
5. `ffn_gate`, `(F, D)`;
6. `ffn_up`, `(F, D)`;
7. `ffn_down`, `(D, F)`.

## Graph

The 20-node graph is:

1. attention RMSNorm;
2. packed Q/K/V projections;
3. three `SplitHeads` reshapes;
4. cached RoPE on Q and K;
5. cache-backed attention, which stages K/V and reads the growing prefix;
6. `MergeHeads` and `Flatten` back to `[D]`;
7. packed attention output projection and residual add;
8. FFN RMSNorm, packed gate/up, SwiGLU, packed down and residual add.

The cache position becomes the RoPE start and the attention query position, so
the same plan is reused for successive decode steps. Success commits one K/V row
to the cache; any failure aborts the staged row.

## Constraints

- One token per execution and one cache layer per plan. Use one cache and one
  plan instance per model layer.
- `rope.context_length()` must equal the model context length and the cache
  capacity. `LlamaSpec::rope_config()` returns a matching metadata-derived
  configuration.
- `attention_scale` must be finite and positive; it is not inferred.
- Projection widths still need 32-element block alignment for packed GEMV.
- Token embedding, final norm/logits, sampling and complete model execution are
  outside this layer-only plan; see the full model plan below.

The integration test executes two cached steps for both Q4_0 and Q8_0 fixtures
and checks cache positions and selected kernel IDs.

## Full model plan

`LlamaSpec::model_plan(rope, attention_scale, limits)` builds a one-token
decoder from a packed token embedding through every block to vocabulary logits.
It has no FP32 tensor inputs. Instead, the input list contains every layer's
`attn_norm` and `ffn_norm` vectors followed by `output_norm`, in that order;
`LlamaModelPlan::norm_inputs(&packed_weights, max_bytes)` copies them into the
required layout under a byte budget.

`packed_weights(&packed_weights)` returns, in plan order:

1. token embedding, `(V, D)`;
2. for each block in order: Q `(query_width, D)`, K `(kv_width, D)`,
   V `(kv_width, D)`, attention output `(D, query_width)`, gate `(F, D)`,
   up `(F, D)`, down `(D, F)`;
3. the output projection `(V, D)`, which is the token matrix when tied.

The first two nodes are `QuantizedEmbedding` and `Flatten`; each block reuses
the 20-node layer graph; the final two nodes apply `output_norm` and a packed
GEMV to logits. `LlamaSpec::rope_config()` provides the common metadata-derived
`RopeConfig` using consecutive-pair (interleaved) pairing, matching llama.cpp's
`LLAMA_ROPE_TYPE_NORM` for GGUF Llama tensors; `rope_config_with_layout` selects
split-half pairing for unpermuted checkpoints. GGUF carries no portable layout
key, so layout is not auto-detected. Execution uses `execute_with_cache` and requires one cache
implementing `KvCacheAccess` whose layer count equals the model block count;
`PagedKvCache` is accepted and materializes visible rows for attention. `cache_config()` returns the
matching context, KV-head, head-width and layer configuration. All blocks share
the cache cursor, so one call advances every layer by one token.

`LlamaSpec::batch_plan(rope, attention_scale, tokens, limits)` builds a batched
variant with a fixed token count chosen at construction. One execution embeds
all prompt rows, uses row-wise normalization/residual/SwiGLU nodes and packed
matmul nodes, stages all cache rows in one transaction, and returns row-major
`[tokens, vocabulary]` logits. `prefill_batch` checks the plan's token count,
runs that graph once and advances the shared cache by the whole prompt.
`LlamaSpec::prefill_batch_for` wraps this for a prompt of any nonempty length:
it builds a plan for exactly that many rows and executes it, so callers do not
predeclare a fixed count. Empty input returns `None` without touching the cache.
`LlamaBatchPlanCache` wraps a cloned spec and keeps validated plans keyed by
token count in bounded least-recently-used order; `plan` returns a cached plan
or builds one, `prefill` executes it, and `greedy_generate`/`sample_generate`
continue from the final row. A failed build leaves the cache unchanged.
Each `LlamaBatchPlan` also carries a one-token decode plan sharing its cache
configuration, exposed by `decoder()`. `greedy_generate_batched` and
`sample_generate_batched` use it to select from the final prompt row and decode
without re-executing that token. Tests compare every batched logits row with
token-by-token prefill over the same weights and cache shape and compare both
batched generation paths with their incremental counterparts.

`prefill(model, weights, cache, registry, tokens, max_bytes)` appends prompt
tokens one at a time and returns the final token's logits. This is incremental
prefill, not a batched multi-token graph; every call advances the shared cache
by one position per token. `LlamaDecoder` exposes the same loop as reusable
state: construct it once and call `prefill`, `step`, `position`, the greedy
decode/generate methods or the sampled decode/generate methods repeatedly while
it holds the cache borrow. `KvCache::rewind(position)` truncates the
committed prefix so a caller can reuse a shared prompt prefix before prefilling
the rest. `greedy_decode(model, weights, cache, registry,
first_token, GreedyOptions)` continues from an established position, selecting
the lowest-ID argmax among finite logits. `greedy_generate` combines both: it
prefills a nonempty prompt, uses those final logits for the first generated
token without running that token twice, then decodes. `GreedyOptions` supplies
the step count, optional stop token, token-ID stop sequences and byte budget; a
supplied stop token or matching sequence is included in the result.
`generate_text` accepts a caller-supplied `rci_tokenizer::Tokenizer`, rejects a
vocabulary-size mismatch, encodes the prompt, and decodes only generated IDs.
It can also stop on decoded text markers: the marker token is included in the
token list but not executed, so the cache ends before it, and the returned text
is truncated before the first marker. The model still embeds no checkpoint
tokenizer, and matching vocabulary size alone does not prove ID compatibility.

## Multi-sequence schedule

`MultiSequenceScheduler` owns one cache and prompt cursor per sequence and
shares the model plan, normalization inputs, packed projections and registry.
`add_sequence(prompt, SequenceOptions)` requires a nonempty prompt and records
per-sequence `max_steps`, a single-token stop and owned stop sequences.
`add_sequence_with` additionally accepts `SequenceSelection::Greedy` or
`SequenceSelection::Sampled { sampling, penalties }`, constructing an
independent sampler per sequence. Sampled history starts with the prompt and
then each selected token. `step()` advances up to the current `row_budget`
active sequences round-robin; a row is one prompt token or one decode token.
`set_row_budget` changes the limit between steps and `run()` drains all active
work. The default flat cache reserves the full context, while `new_paged` or
`new_with_cache_kind` allocate a `PagedKvCache` per sequence with lazy blocks.
`fork_sequence(source, suffix, options)` starts a new sequence from the source's
committed cache prefix and prefills only the suffix; its generated tokens and
limits apply to the suffix. `fork_sequence_with` also accepts a selection, whose
sampled history starts at the suffix. The flat backend copies the prefix, while
paged forks share committed blocks and copy a shared partial block before
writing.

Generated tokens, cache positions and completion match independent
`greedy_generate` runs under interleaving. Stop tokens and stop sequences are
included in the result and are not executed; an exhausted max-step executes its
final selected token. The scheduler does not detect shared prefixes
automatically, fuse sequences into one graph, admit requests dynamically or
evict blocks.

## Current limits

- Batched plans have a fixed token count; `prefill_batch_for` rebuilds one per
  prompt length unless `LlamaBatchPlanCache` already holds that length. A batch
  plan embeds its own one-token decode plan, so batched
  generation does not accept a separately configured decoder. Multi-sequence
  scheduling interleaves independent one-token rows; there is no fused
  multi-sequence graph or in-graph dynamic shape resizing.
- `llama.rope.dimension_count`, `llama.rope.freq_base`, linear scaling plus
  factor, YaRN parameters (`original_context_length`, `yarn_beta_fast`,
  `yarn_beta_slow`, `attn_factor`) and a fixed `dynamic_ntk` original context
  are parsed. `RopeConfig::with_frequency_scales` accepts up to 128 per-pair
  frequency multipliers. Layout remains explicit via `rope_config_with_layout`;
  automatic per-checkpoint layout detection is not supported. Attention scale
  remains explicit.
- Packed projections for model execution, either quantized or an unquantized
  F32/F16/BF16 fallback for non-block-aligned rows; owning FP32 weights are a
  separate loading result.
- Greedy argmax plus seeded temperature, top-k and top-p sampling with
  repetition, frequency and presence penalties. Text generation uses a
  caller-supplied tokenizer, supports greedy or sampled decoding and text-level
  stop strings. `SentencePieceTokenizer` implements score-ranked BPE merges and
  `<0xXX>` byte fallback from GGUF pieces/scores, but applies no normalization;
  the GPT-2 byte-level tokenizer can apply explicit GPT-2/Llama-3 chunk
  boundaries. No architecture-registry entry is embedded.
- Scalar reference kernels only; fused block-decode matmul exists, but there is
  no SIMD or separately dequantized GEMM or performance claim. One FP32
  `stories260K` checkpoint is qualified by an ignored integration test; broader
  checkpoint provenance, llama.cpp parity and inference quality remain separate
  work.
