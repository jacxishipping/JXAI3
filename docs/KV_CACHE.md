# Persistent KV cache

`rci_attention::KvCache` owns the growing key/value state for incremental
decoder attention. It is a storage and validation primitive, not a model or
generation loop.

## Configuration

`KvCacheConfig::new(max_context, kv_heads, head_dim, layers)` requires four
nonzero dimensions and a representable aggregate element count. Each layer owns
one contiguous zeroed `[max_context, kv_heads, head_dim]` key buffer and one
value buffer of the same shape. `KvCache::new(config, max_bytes)` checks the
aggregate logical and retained capacity against `max_bytes` before returning.

`max_context` is the absolute position limit. Keys and values use a single
shared cursor: `position()` is both the first unwritten row and the number of
rows currently visible to attention.

## Append contract

`append(&[keys], &[values])` requires exactly one view per layer. Every view must
be `[rows, kv_heads, head_dim]` F32. The following are validated for all layers
before any destination byte is written:

1. layer count,
2. rank and head/width dimensions,
3. equal row counts across all key and value views,
4. `position + rows <= max_context`.

A failed append therefore leaves the cursor and every populated row unchanged.
Empty appends are accepted and report the current position. Appended rows are
copied in GGUF/attention order `[row, head, channel]`; strided source views are
supported through checked element access.

## Paged block storage

`PagedKvCache` is a single-sequence block cache. `PagedKvCacheConfig::new(
max_context, block_size, kv_heads, head_dim, layers)` maps logical rows through
a block table and allocates a block only when an append first needs it. Each
block owns `[block_size, kv_heads, head_dim]` key and value tensors for every
layer; `block_bytes()` reports the retained cost of one fully allocated block.

`append()` validates all layers and the absolute capacity before allocating.
If a block allocation would exceed the `max_bytes` ceiling, the append fails
with `ByteLimit` and the newly reserved blocks are released, leaving the table,
cursor and retained bytes unchanged. `rewind(position)` releases whole trailing
blocks and keeps a partially used block; `reset()` releases every block.

`PagedKvCache` supports the same staged multi-layer transaction contract as the
flat cache. `KvCacheAccess::keys_staged` and `values_staged` expose the committed
prefix plus the calling layer's staged rows: the flat cache returns a borrowed
view, while the paged cache materializes the visible rows into
`[position, kv_heads, head_dim]` flat vectors. Runtime cached execution accepts
either backend through `KvCacheAccess`, so `PagedKvCache` now works with model
prefill and decode.

Attention itself still consumes contiguous views. This is not a gather-based
paged-attention kernel: the paged recency storage copies each visible layer
before attention. `PagedKvCache::fork_prefix` creates an independent cache over the
same committed blocks, and `MultiSequenceScheduler::fork_sequence` prefills only
the suffix while reusing a source sequence's prefix. The fork starts at the
source position with its own table and cursor. Appending into a shared partial
block copies that block first; full shared blocks remain shared. Populated
blocks are not evicted.

## Staged multi-layer transactions

`stage(layer, keys, values)` writes one layer's rows beyond the committed
cursor without advancing `position()`. It validates the layer, `[rows,
kv_heads, head_dim]` shape, duplicate staging, equal row counts and capacity
before writing. `layer_keys_staged(layer)` and `layer_values_staged(layer)`
expose the committed prefix plus that layer's staged rows, so a runtime node can
attend immediately after staging its own layer.

`commit()` succeeds only after every cache layer has been staged with the same
row count; it advances the shared cursor once and clears the transaction.
`abort_staged()` discards staged rows and leaves the committed prefix unchanged.
`append()` is rejected while a transaction is staged. Failed stages and failed
executions therefore cannot advance or partially commit the cursor.
`reset()` also aborts any staged transaction.

## Reading, rewind and reset

`layer_keys(layer)` and `layer_values(layer)` return views of exactly
`[position, kv_heads, head_dim]`. They can be passed directly to
`rci_attention::causal` with an absolute `CausalConfig` query range. Because the
view stops at the populated prefix, stale bytes after `reset()` are never
exposed or read as attention keys.

`rewind(position)` moves the cursor back to an earlier committed position. It
rejects values beyond the current position, and rejects a staged transaction
rather than committing or discarding it. Like `reset()`, it retains buffer
capacity and does not clear stale bytes; later appends overwrite them and views
never expose them. This supports reusing a shared prompt prefix: rewind to the
prefix length and run prefill again.

`reset()` drops the position to zero while retaining buffer capacity. The stale
bytes are deliberately not cleared; correctness depends only on the view
length. `used_bytes()` reports the populated prefix; `retained_bytes()` reports
the retained Vec capacity of all buffers, excluding metadata and allocator
overhead.

## Incremental equivalence

The integration test `incremental_decode_matches_one_shot_causal_attention`
compares a six-position, four-query-head, two-KV-head sequence against a single
full-prefix attention call. The first two rows are pre-filled, then one row is
appended before each single-query decode. Results match within the existing f32
attention tolerance. This establishes storage correctness; it does not measure
latency or claim that generation is implemented.

## Running the example

```sh
cargo run -p rci-attention --example kv-cache --locked
```

## Limits

- `PagedKvCache` provides lazy block allocation and integrates through
  `KvCacheAccess`, but attention materializes layer copies rather than
  gathering blocks. Explicit `fork_prefix` and scheduler `fork_sequence` share
  committed blocks; sharing is not automatic, and there is no block eviction or
  sliding window. `rewind` truncates one cursor; it does not preserve branches.
  `MultiSequenceScheduler` uses one flat or paged cache per sequence.
- Full-model plans, incremental prefill, batched prefill, reusable decoder state,
  greedy and seeded sampled generation, text adaptation and reference
  SentencePiece/GPT-2 tokenizers exist.
- Runtime plans can use `Operator::CachedAttention`,
  `Operator::CachedRope` and `ExecutionPlan::execute_with_cache`. Single-layer
  and full-model Llama plans exist; a plan that stages a subset of a
  multi-layer cache cannot commit. `rci-model::prefill`, `greedy_decode` and
  `greedy_generate` reuse a full-model plan across steps. Batched prefill,
  sampling, tokenizer integration and flat/paged multi-sequence scheduling
  exist.
- Capacity is charged by retained Vec capacity, not by physical RSS.
