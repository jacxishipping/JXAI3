//! Build checked execution plans for validated Llama blocks and full decoders.
//!
//! Plans use borrowed packed projections and caller-supplied FP32 normalization
//! weights. The full-model plan starts at a packed token embedding and ends at
//! vocabulary logits over a persistent per-layer KV cache.

use crate::{LlamaSpec, PackedLlamaLayer, PackedLlamaWeights};
use rci_quant::QuantizedMatrix;
use rci_runtime::{
    ExecutionPlan, KvCacheConfig, KvCacheError, Node, Operator, PackedWeightShape, PlanLimits,
    RopeConfig, RuntimeError, TensorId, TokenInputId,
};
use rci_tensor::{OwnedTensor, TensorShape};

/// One-token residual FFN block for a validated Llama layer.
///
/// Inputs are `[embedding]` hidden state followed by the layer's `[embedding]`
/// FFN normalization weights. The plan result is the residual-updated
/// `[embedding]` vector. Packed weights must be supplied in gate, up, down order.
#[derive(Debug)]
pub struct LlamaFfnPlan {
    plan: ExecutionPlan,
}
impl LlamaFfnPlan {
    /// Build the FFN plan from a validated spec. Both the embedding and
    /// feed-forward widths must be 32-element block aligned because every
    /// projection is a packed quantized GEMV.
    pub fn new(spec: &LlamaSpec, limits: PlanLimits) -> Result<Self, RuntimeError> {
        let dimensions = spec.metadata().dimensions();
        let embedding = dimensions.embedding_length;
        let feed_forward = dimensions.feed_forward_length;
        let hidden = TensorShape::new(&[embedding]).map_err(RuntimeError::from)?;
        let inputs = [hidden.clone(), hidden];
        let weights = [
            PackedWeightShape {
                rows: feed_forward,
                cols: embedding,
            },
            PackedWeightShape {
                rows: feed_forward,
                cols: embedding,
            },
            PackedWeightShape {
                rows: embedding,
                cols: feed_forward,
            },
        ];
        let nodes = vec![
            Node {
                operator: Operator::RmsNorm {
                    epsilon: spec.rms_epsilon(),
                },
                inputs: vec![TensorId(0), TensorId(1)],
            },
            Node {
                operator: Operator::QuantizedGemv { weight: 0 },
                inputs: vec![TensorId(2)],
            },
            Node {
                operator: Operator::QuantizedGemv { weight: 1 },
                inputs: vec![TensorId(2)],
            },
            Node {
                operator: Operator::SwiGlu,
                inputs: vec![TensorId(3), TensorId(4)],
            },
            Node {
                operator: Operator::QuantizedGemv { weight: 2 },
                inputs: vec![TensorId(5)],
            },
            Node {
                operator: Operator::Add,
                inputs: vec![TensorId(0), TensorId(6)],
            },
        ];
        let plan = ExecutionPlan::new_with_packed_weights(
            &inputs,
            &[],
            &weights,
            nodes,
            vec![TensorId(7)],
            limits,
        )?;
        Ok(Self { plan })
    }
    pub fn plan(&self) -> &ExecutionPlan {
        &self.plan
    }
    /// Packed matrices in the order this plan expects.
    pub fn packed_weights<'a>(&self, layer: &PackedLlamaLayer<'a>) -> [QuantizedMatrix<'a>; 3] {
        [*layer.ffn_gate(), *layer.ffn_up(), *layer.ffn_down()]
    }
}
impl LlamaSpec {
    /// Build a residual FFN plan for one layer. See [`LlamaFfnPlan`].
    pub fn ffn_plan(&self, limits: PlanLimits) -> Result<LlamaFfnPlan, RuntimeError> {
        LlamaFfnPlan::new(self, limits)
    }
}

#[derive(Debug)]
pub enum LlamaLayerError {
    Runtime(RuntimeError),
    InvalidAttentionScale,
    ContextTooLarge,
    InvalidBatchTokens,
    RopeContextMismatch { expected: u32, actual: u32 },
}
impl std::fmt::Display for LlamaLayerError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Runtime(e) => write!(f, "layer plan: {e}"),
            Self::InvalidAttentionScale => {
                write!(f, "attention scale must be finite and positive")
            }
            Self::ContextTooLarge => write!(f, "context length does not fit u32"),
            Self::InvalidBatchTokens => {
                write!(f, "batch token count must be positive and fit the context")
            }
            Self::RopeContextMismatch { expected, actual } => write!(
                f,
                "RoPE context length {actual} does not match the model context {expected}"
            ),
        }
    }
}
impl std::error::Error for LlamaLayerError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Runtime(e) => Some(e),
            _ => None,
        }
    }
}
impl From<RuntimeError> for LlamaLayerError {
    fn from(e: RuntimeError) -> Self {
        Self::Runtime(e)
    }
}

/// One-token Llama decoder layer over a caller-borrowed one-layer KV cache.
///
/// Inputs are the `[D]` hidden state, the `[D]` attention RMSNorm weights and
/// the `[D]` FFN RMSNorm weights, in that order. The output is the residual
/// `[D]` hidden state after attention and feed-forward. RoPE parameters and the
/// attention scale are supplied explicitly because they are not yet derived
/// from checkpoint metadata.
#[derive(Debug)]
pub struct LlamaLayerPlan {
    plan: ExecutionPlan,
}
impl LlamaLayerPlan {
    pub fn new(
        spec: &LlamaSpec,
        rope: RopeConfig,
        attention_scale: f32,
        limits: PlanLimits,
    ) -> Result<Self, LlamaLayerError> {
        if !attention_scale.is_finite() || attention_scale <= 0. {
            return Err(LlamaLayerError::InvalidAttentionScale);
        }
        let dimensions = spec.metadata().dimensions();
        let context = u32::try_from(dimensions.context_length)
            .map_err(|_| LlamaLayerError::ContextTooLarge)?;
        if rope.context_length() != context {
            return Err(LlamaLayerError::RopeContextMismatch {
                expected: context,
                actual: rope.context_length(),
            });
        }
        let embedding = dimensions.embedding_length;
        let feed_forward = dimensions.feed_forward_length;
        let head_dimension = spec.metadata().head_dimension();
        let query_width = head_dimension * dimensions.attention_heads;
        let kv_width = head_dimension * dimensions.kv_heads;
        let hidden = TensorShape::new(&[embedding]).map_err(RuntimeError::from)?;
        let inputs = [hidden.clone(), hidden.clone(), hidden];
        let weights = [
            PackedWeightShape {
                rows: query_width,
                cols: embedding,
            },
            PackedWeightShape {
                rows: kv_width,
                cols: embedding,
            },
            PackedWeightShape {
                rows: kv_width,
                cols: embedding,
            },
            PackedWeightShape {
                rows: embedding,
                cols: query_width,
            },
            PackedWeightShape {
                rows: feed_forward,
                cols: embedding,
            },
            PackedWeightShape {
                rows: feed_forward,
                cols: embedding,
            },
            PackedWeightShape {
                rows: embedding,
                cols: feed_forward,
            },
        ];
        let nodes = vec![
            Node {
                operator: Operator::RmsNorm {
                    epsilon: spec.rms_epsilon(),
                },
                inputs: vec![TensorId(0), TensorId(1)],
            },
            Node {
                operator: Operator::QuantizedGemv { weight: 0 },
                inputs: vec![TensorId(3)],
            },
            Node {
                operator: Operator::QuantizedGemv { weight: 1 },
                inputs: vec![TensorId(3)],
            },
            Node {
                operator: Operator::QuantizedGemv { weight: 2 },
                inputs: vec![TensorId(3)],
            },
            Node {
                operator: Operator::SplitHeads {
                    heads: dimensions.attention_heads,
                    head_width: head_dimension,
                },
                inputs: vec![TensorId(4)],
            },
            Node {
                operator: Operator::SplitHeads {
                    heads: dimensions.kv_heads,
                    head_width: head_dimension,
                },
                inputs: vec![TensorId(5)],
            },
            Node {
                operator: Operator::SplitHeads {
                    heads: dimensions.kv_heads,
                    head_width: head_dimension,
                },
                inputs: vec![TensorId(6)],
            },
            Node {
                operator: Operator::CachedRope { config: rope },
                inputs: vec![TensorId(7)],
            },
            Node {
                operator: Operator::CachedRope { config: rope },
                inputs: vec![TensorId(8)],
            },
            Node {
                operator: Operator::CachedAttention {
                    scale: attention_scale,
                    context_length: context,
                    layer: 0,
                },
                inputs: vec![TensorId(10), TensorId(11), TensorId(9)],
            },
            Node {
                operator: Operator::MergeHeads,
                inputs: vec![TensorId(12)],
            },
            Node {
                operator: Operator::Flatten,
                inputs: vec![TensorId(13)],
            },
            Node {
                operator: Operator::QuantizedGemv { weight: 3 },
                inputs: vec![TensorId(14)],
            },
            Node {
                operator: Operator::Add,
                inputs: vec![TensorId(0), TensorId(15)],
            },
            Node {
                operator: Operator::RmsNorm {
                    epsilon: spec.rms_epsilon(),
                },
                inputs: vec![TensorId(16), TensorId(2)],
            },
            Node {
                operator: Operator::QuantizedGemv { weight: 4 },
                inputs: vec![TensorId(17)],
            },
            Node {
                operator: Operator::QuantizedGemv { weight: 5 },
                inputs: vec![TensorId(17)],
            },
            Node {
                operator: Operator::SwiGlu,
                inputs: vec![TensorId(18), TensorId(19)],
            },
            Node {
                operator: Operator::QuantizedGemv { weight: 6 },
                inputs: vec![TensorId(20)],
            },
            Node {
                operator: Operator::Add,
                inputs: vec![TensorId(16), TensorId(21)],
            },
        ];
        let plan = ExecutionPlan::new_with_packed_weights(
            &inputs,
            &[],
            &weights,
            nodes,
            vec![TensorId(22)],
            limits,
        )?;
        Ok(Self { plan })
    }
    pub fn plan(&self) -> &ExecutionPlan {
        &self.plan
    }
    /// Packed matrices in the order this plan expects: attention Q, K, V,
    /// output, then FFN gate, up and down.
    pub fn packed_weights<'a>(&self, layer: &PackedLlamaLayer<'a>) -> [QuantizedMatrix<'a>; 7] {
        [
            *layer.attn_q(),
            *layer.attn_k(),
            *layer.attn_v(),
            *layer.attn_output(),
            *layer.ffn_gate(),
            *layer.ffn_up(),
            *layer.ffn_down(),
        ]
    }
}
impl LlamaSpec {
    /// Build a one-token decoder layer plan using a caller-supplied one-layer
    /// `rci_runtime::KvCache` at execution. See [`LlamaLayerPlan`].
    pub fn layer_plan(
        &self,
        rope: RopeConfig,
        attention_scale: f32,
        limits: PlanLimits,
    ) -> Result<LlamaLayerPlan, LlamaLayerError> {
        LlamaLayerPlan::new(self, rope, attention_scale, limits)
    }
}

/// One-token full Llama forward pass over per-layer caches.
///
/// The plan starts from a packed token embedding and ends at vocabulary logits.
/// It has no FP32 tensor inputs; every normalization vector is a plan input in
/// layer order (`attn_norm`, `ffn_norm`, repeated), followed by `output_norm`.
/// Use [`LlamaModelPlan::norm_inputs`] to copy those vectors in the required
/// order. Execution needs one `KvCache` with exactly `block_count` layers.
#[derive(Debug)]
pub struct LlamaModelPlan {
    plan: ExecutionPlan,
    embedding: usize,
    vocabulary: usize,
    context: usize,
    kv_heads: usize,
    head_dim: usize,
    block_count: usize,
}
impl LlamaModelPlan {
    pub fn new(
        spec: &LlamaSpec,
        rope: RopeConfig,
        attention_scale: f32,
        limits: PlanLimits,
    ) -> Result<Self, LlamaLayerError> {
        if !attention_scale.is_finite() || attention_scale <= 0. {
            return Err(LlamaLayerError::InvalidAttentionScale);
        }
        let dimensions = spec.metadata().dimensions();
        let context = u32::try_from(dimensions.context_length)
            .map_err(|_| LlamaLayerError::ContextTooLarge)?;
        if rope.context_length() != context {
            return Err(LlamaLayerError::RopeContextMismatch {
                expected: context,
                actual: rope.context_length(),
            });
        }
        let embedding = dimensions.embedding_length;
        let feed_forward = dimensions.feed_forward_length;
        let vocabulary = spec.metadata().vocabulary().size() as usize;
        let block_count = dimensions.block_count;
        let head_dim = spec.metadata().head_dimension();
        let query_width = head_dim * dimensions.attention_heads;
        let kv_width = head_dim * dimensions.kv_heads;
        let hidden = TensorShape::new(&[embedding]).map_err(RuntimeError::from)?;
        let norm_inputs = block_count
            .checked_mul(2)
            .and_then(|n| n.checked_add(1))
            .ok_or(LlamaLayerError::Runtime(RuntimeError::LimitExceeded(
                "model plan inputs",
            )))?;
        let inputs = vec![hidden; norm_inputs];
        let layer_weights = block_count.checked_mul(7).ok_or(LlamaLayerError::Runtime(
            RuntimeError::LimitExceeded("model plan weights"),
        ))?;
        let weight_count = layer_weights
            .checked_add(2)
            .ok_or(LlamaLayerError::Runtime(RuntimeError::LimitExceeded(
                "model plan weights",
            )))?;
        let mut weights = Vec::with_capacity(weight_count);
        weights.push(PackedWeightShape {
            rows: vocabulary,
            cols: embedding,
        });
        for _ in 0..block_count {
            weights.extend([
                PackedWeightShape {
                    rows: query_width,
                    cols: embedding,
                },
                PackedWeightShape {
                    rows: kv_width,
                    cols: embedding,
                },
                PackedWeightShape {
                    rows: kv_width,
                    cols: embedding,
                },
                PackedWeightShape {
                    rows: embedding,
                    cols: query_width,
                },
                PackedWeightShape {
                    rows: feed_forward,
                    cols: embedding,
                },
                PackedWeightShape {
                    rows: feed_forward,
                    cols: embedding,
                },
                PackedWeightShape {
                    rows: embedding,
                    cols: feed_forward,
                },
            ]);
        }
        weights.push(PackedWeightShape {
            rows: vocabulary,
            cols: embedding,
        });

        let node_count = block_count
            .checked_mul(20)
            .and_then(|n| n.checked_add(4))
            .ok_or(LlamaLayerError::Runtime(RuntimeError::LimitExceeded(
                "model plan nodes",
            )))?;
        let mut nodes = Vec::with_capacity(node_count);
        let mut next = norm_inputs;
        let mut push = |operator: Operator, inputs: Vec<TensorId>| {
            let id = TensorId(next);
            nodes.push(Node { operator, inputs });
            next += 1;
            id
        };
        let embedded = push(
            Operator::QuantizedEmbedding {
                weight: 0,
                tokens: TokenInputId(0),
            },
            Vec::new(),
        );
        let mut current = push(Operator::Flatten, vec![embedded]);
        let mut weight = 1;
        for layer in 0..block_count {
            let attn_norm = TensorId(layer * 2);
            let ffn_norm = TensorId(layer * 2 + 1);
            let normalized = push(
                Operator::RmsNorm {
                    epsilon: spec.rms_epsilon(),
                },
                vec![current, attn_norm],
            );
            let q = push(Operator::QuantizedGemv { weight }, vec![normalized]);
            weight += 1;
            let k = push(Operator::QuantizedGemv { weight }, vec![normalized]);
            weight += 1;
            let v = push(Operator::QuantizedGemv { weight }, vec![normalized]);
            weight += 1;
            let q = push(
                Operator::SplitHeads {
                    heads: dimensions.attention_heads,
                    head_width: head_dim,
                },
                vec![q],
            );
            let k = push(
                Operator::SplitHeads {
                    heads: dimensions.kv_heads,
                    head_width: head_dim,
                },
                vec![k],
            );
            let v = push(
                Operator::SplitHeads {
                    heads: dimensions.kv_heads,
                    head_width: head_dim,
                },
                vec![v],
            );
            let q = push(Operator::CachedRope { config: rope }, vec![q]);
            let k = push(Operator::CachedRope { config: rope }, vec![k]);
            let attended = push(
                Operator::CachedAttention {
                    scale: attention_scale,
                    context_length: context,
                    layer,
                },
                vec![q, k, v],
            );
            let merged = push(Operator::MergeHeads, vec![attended]);
            let flat = push(Operator::Flatten, vec![merged]);
            let projected = push(Operator::QuantizedGemv { weight }, vec![flat]);
            weight += 1;
            let residual = push(Operator::Add, vec![current, projected]);
            let normalized = push(
                Operator::RmsNorm {
                    epsilon: spec.rms_epsilon(),
                },
                vec![residual, ffn_norm],
            );
            let gate = push(Operator::QuantizedGemv { weight }, vec![normalized]);
            weight += 1;
            let up = push(Operator::QuantizedGemv { weight }, vec![normalized]);
            weight += 1;
            let swiglu = push(Operator::SwiGlu, vec![gate, up]);
            let down = push(Operator::QuantizedGemv { weight }, vec![swiglu]);
            weight += 1;
            current = push(Operator::Add, vec![residual, down]);
        }
        let normalized = push(
            Operator::RmsNorm {
                epsilon: spec.rms_epsilon(),
            },
            vec![current, TensorId(block_count * 2)],
        );
        let logits = push(Operator::QuantizedGemv { weight }, vec![normalized]);
        let plan = ExecutionPlan::new_with_packed_weights(
            &inputs,
            &[1],
            &weights,
            nodes,
            vec![logits],
            limits,
        )
        .map_err(LlamaLayerError::Runtime)?;
        Ok(Self {
            plan,
            embedding,
            vocabulary,
            context: dimensions.context_length,
            kv_heads: dimensions.kv_heads,
            head_dim,
            block_count,
        })
    }
    pub fn plan(&self) -> &ExecutionPlan {
        &self.plan
    }
    pub fn vocabulary_size(&self) -> usize {
        self.vocabulary
    }
    /// Cache shape required by this plan: model context, KV heads, head width
    /// and exactly one layer per decoder block.
    pub fn cache_config(&self) -> Result<KvCacheConfig, KvCacheError> {
        KvCacheConfig::new(self.context, self.kv_heads, self.head_dim, self.block_count)
    }
    /// Copy normalization vectors into the exact order this plan expects.
    pub fn norm_inputs(
        &self,
        weights: &PackedLlamaWeights<'_>,
        max_bytes: u64,
    ) -> Result<Vec<OwnedTensor<f32>>, RuntimeError> {
        let shape = TensorShape::new(&[self.embedding]).map_err(RuntimeError::from)?;
        let mut remaining = max_bytes;
        let mut out = Vec::with_capacity(self.block_count * 2 + 1);
        for layer in weights.layers() {
            for tensor in [layer.attn_norm(), layer.ffn_norm()] {
                let copied =
                    OwnedTensor::from_vec(shape.clone(), tensor.as_slice().to_vec(), remaining)
                        .map_err(RuntimeError::from)?;
                remaining = remaining
                    .checked_sub(copied.allocation_bytes())
                    .ok_or(RuntimeError::LimitExceeded("model normalization inputs"))?;
                out.push(copied);
            }
        }
        let copied =
            OwnedTensor::from_vec(shape, weights.output_norm().as_slice().to_vec(), remaining)
                .map_err(RuntimeError::from)?;
        out.push(copied);
        Ok(out)
    }
    /// Packed matrices in plan order: token embedding, each layer's seven
    /// projections, then the output projection (a duplicate when tied).
    pub fn packed_weights<'a>(&self, weights: &PackedLlamaWeights<'a>) -> Vec<QuantizedMatrix<'a>> {
        let mut out = Vec::with_capacity(self.block_count * 7 + 2);
        out.push(*weights.token_embedding());
        for layer in weights.layers() {
            out.extend([
                *layer.attn_q(),
                *layer.attn_k(),
                *layer.attn_v(),
                *layer.attn_output(),
                *layer.ffn_gate(),
                *layer.ffn_up(),
                *layer.ffn_down(),
            ]);
        }
        out.push(weights.output_projection());
        out
    }
}
impl LlamaSpec {
    /// Build a one-token full-model plan ending in vocabulary logits. See
    /// [`LlamaModelPlan`].
    pub fn model_plan(
        &self,
        rope: RopeConfig,
        attention_scale: f32,
        limits: PlanLimits,
    ) -> Result<LlamaModelPlan, LlamaLayerError> {
        LlamaModelPlan::new(self, rope, attention_scale, limits)
    }
    /// Build a batched full-model plan that processes all supplied token rows in
    /// one execution. See [`LlamaBatchPlan`].
    pub fn batch_plan(
        &self,
        rope: RopeConfig,
        attention_scale: f32,
        tokens: usize,
        limits: PlanLimits,
    ) -> Result<LlamaBatchPlan, LlamaLayerError> {
        LlamaBatchPlan::new(self, rope, attention_scale, tokens, limits)
    }
}

/// Batched full Llama forward pass over per-layer caches.
///
/// One execution consumes a variable token count and returns `[tokens,
/// vocabulary]` logits. The graph mirrors [`LlamaModelPlan`] but uses row-wise
/// normalization, residual, SwiGLU and packed matmul nodes so no rank-one
/// flattening occurs between blocks. `CachedRope` and `CachedAttention` use the
/// cache's committed position as the first query position. The token count is
/// fixed at plan construction so shapes and storage remain statically validated;
/// build one plan per prompt length.
#[derive(Debug)]
pub struct LlamaBatchPlan {
    plan: ExecutionPlan,
    decoder: LlamaModelPlan,
    embedding: usize,
    vocabulary: usize,
    context: usize,
    kv_heads: usize,
    head_dim: usize,
    block_count: usize,
    tokens: usize,
}
impl LlamaBatchPlan {
    pub fn new(
        spec: &LlamaSpec,
        rope: RopeConfig,
        attention_scale: f32,
        tokens: usize,
        limits: PlanLimits,
    ) -> Result<Self, LlamaLayerError> {
        if !attention_scale.is_finite() || attention_scale <= 0. {
            return Err(LlamaLayerError::InvalidAttentionScale);
        }
        if tokens == 0 {
            return Err(LlamaLayerError::InvalidBatchTokens);
        }
        let dimensions = spec.metadata().dimensions();
        let context = u32::try_from(dimensions.context_length)
            .map_err(|_| LlamaLayerError::ContextTooLarge)?;
        if tokens > context as usize {
            return Err(LlamaLayerError::InvalidBatchTokens);
        }
        if rope.context_length() != context {
            return Err(LlamaLayerError::RopeContextMismatch {
                expected: context,
                actual: rope.context_length(),
            });
        }
        let decoder = LlamaModelPlan::new(spec, rope, attention_scale, limits)?;
        let embedding = dimensions.embedding_length;
        let feed_forward = dimensions.feed_forward_length;
        let vocabulary = spec.metadata().vocabulary().size() as usize;
        let block_count = dimensions.block_count;
        let head_dim = spec.metadata().head_dimension();
        let query_width = head_dim * dimensions.attention_heads;
        let kv_width = head_dim * dimensions.kv_heads;
        let hidden = TensorShape::new(&[embedding]).map_err(RuntimeError::from)?;
        let norm_inputs = block_count
            .checked_mul(2)
            .and_then(|n| n.checked_add(1))
            .ok_or(LlamaLayerError::Runtime(RuntimeError::LimitExceeded(
                "batch plan inputs",
            )))?;
        let inputs = vec![hidden; norm_inputs];
        let layer_weights = block_count.checked_mul(7).ok_or(LlamaLayerError::Runtime(
            RuntimeError::LimitExceeded("batch plan weights"),
        ))?;
        let weight_count = layer_weights
            .checked_add(2)
            .ok_or(LlamaLayerError::Runtime(RuntimeError::LimitExceeded(
                "batch plan weights",
            )))?;
        let mut weights = Vec::with_capacity(weight_count);
        weights.push(PackedWeightShape {
            rows: vocabulary,
            cols: embedding,
        });
        for _ in 0..block_count {
            weights.extend([
                PackedWeightShape {
                    rows: query_width,
                    cols: embedding,
                },
                PackedWeightShape {
                    rows: kv_width,
                    cols: embedding,
                },
                PackedWeightShape {
                    rows: kv_width,
                    cols: embedding,
                },
                PackedWeightShape {
                    rows: embedding,
                    cols: query_width,
                },
                PackedWeightShape {
                    rows: feed_forward,
                    cols: embedding,
                },
                PackedWeightShape {
                    rows: feed_forward,
                    cols: embedding,
                },
                PackedWeightShape {
                    rows: embedding,
                    cols: feed_forward,
                },
            ]);
        }
        weights.push(PackedWeightShape {
            rows: vocabulary,
            cols: embedding,
        });

        let node_count = block_count
            .checked_mul(19)
            .and_then(|n| n.checked_add(3))
            .ok_or(LlamaLayerError::Runtime(RuntimeError::LimitExceeded(
                "batch plan nodes",
            )))?;
        let mut nodes = Vec::with_capacity(node_count);
        let mut next = norm_inputs;
        let mut push = |operator: Operator, inputs: Vec<TensorId>| {
            let id = TensorId(next);
            nodes.push(Node { operator, inputs });
            next += 1;
            id
        };
        let mut current = push(
            Operator::QuantizedEmbedding {
                weight: 0,
                tokens: TokenInputId(0),
            },
            Vec::new(),
        );
        let mut weight = 1;
        for layer in 0..block_count {
            let attn_norm = TensorId(layer * 2);
            let ffn_norm = TensorId(layer * 2 + 1);
            let normalized = push(
                Operator::RmsNormRows {
                    epsilon: spec.rms_epsilon(),
                },
                vec![current, attn_norm],
            );
            let q = push(Operator::QuantizedMatmul { weight }, vec![normalized]);
            weight += 1;
            let k = push(Operator::QuantizedMatmul { weight }, vec![normalized]);
            weight += 1;
            let v = push(Operator::QuantizedMatmul { weight }, vec![normalized]);
            weight += 1;
            let q = push(
                Operator::SplitHeads {
                    heads: dimensions.attention_heads,
                    head_width: head_dim,
                },
                vec![q],
            );
            let k = push(
                Operator::SplitHeads {
                    heads: dimensions.kv_heads,
                    head_width: head_dim,
                },
                vec![k],
            );
            let v = push(
                Operator::SplitHeads {
                    heads: dimensions.kv_heads,
                    head_width: head_dim,
                },
                vec![v],
            );
            let q = push(Operator::CachedRope { config: rope }, vec![q]);
            let k = push(Operator::CachedRope { config: rope }, vec![k]);
            let attended = push(
                Operator::CachedAttention {
                    scale: attention_scale,
                    context_length: context,
                    layer,
                },
                vec![q, k, v],
            );
            let merged = push(Operator::MergeHeads, vec![attended]);
            let projected = push(Operator::QuantizedMatmul { weight }, vec![merged]);
            weight += 1;
            let residual = push(Operator::AddRows, vec![current, projected]);
            let normalized = push(
                Operator::RmsNormRows {
                    epsilon: spec.rms_epsilon(),
                },
                vec![residual, ffn_norm],
            );
            let gate = push(Operator::QuantizedMatmul { weight }, vec![normalized]);
            weight += 1;
            let up = push(Operator::QuantizedMatmul { weight }, vec![normalized]);
            weight += 1;
            let swiglu = push(Operator::SwiGluRows, vec![gate, up]);
            let down = push(Operator::QuantizedMatmul { weight }, vec![swiglu]);
            weight += 1;
            current = push(Operator::AddRows, vec![residual, down]);
        }
        let normalized = push(
            Operator::RmsNormRows {
                epsilon: spec.rms_epsilon(),
            },
            vec![current, TensorId(block_count * 2)],
        );
        let logits = push(Operator::QuantizedMatmul { weight }, vec![normalized]);
        let plan = ExecutionPlan::new_with_packed_weights(
            &inputs,
            &[tokens],
            &weights,
            nodes,
            vec![logits],
            limits,
        )
        .map_err(LlamaLayerError::Runtime)?;
        Ok(Self {
            plan,
            decoder,
            embedding,
            vocabulary,
            context: dimensions.context_length,
            kv_heads: dimensions.kv_heads,
            head_dim,
            block_count,
            tokens,
        })
    }
    pub fn plan(&self) -> &ExecutionPlan {
        &self.plan
    }
    pub fn vocabulary_size(&self) -> usize {
        self.vocabulary
    }
    /// Fixed token count this plan accepts per execution.
    pub fn token_count(&self) -> usize {
        self.tokens
    }
    /// One-token decode plan sharing this plan's cache configuration.
    pub fn decoder(&self) -> &LlamaModelPlan {
        &self.decoder
    }
    /// Cache shape required by this plan: model context, KV heads, head width
    /// and exactly one layer per decoder block.
    pub fn cache_config(&self) -> Result<KvCacheConfig, KvCacheError> {
        KvCacheConfig::new(self.context, self.kv_heads, self.head_dim, self.block_count)
    }
    /// Copy normalization vectors into the exact order this plan expects.
    pub fn norm_inputs(
        &self,
        weights: &PackedLlamaWeights<'_>,
        max_bytes: u64,
    ) -> Result<Vec<OwnedTensor<f32>>, RuntimeError> {
        let shape = TensorShape::new(&[self.embedding]).map_err(RuntimeError::from)?;
        let mut remaining = max_bytes;
        let mut out = Vec::with_capacity(self.block_count * 2 + 1);
        for layer in weights.layers() {
            for tensor in [layer.attn_norm(), layer.ffn_norm()] {
                let copied =
                    OwnedTensor::from_vec(shape.clone(), tensor.as_slice().to_vec(), remaining)
                        .map_err(RuntimeError::from)?;
                remaining = remaining
                    .checked_sub(copied.allocation_bytes())
                    .ok_or(RuntimeError::LimitExceeded("batch normalization inputs"))?;
                out.push(copied);
            }
        }
        let copied =
            OwnedTensor::from_vec(shape, weights.output_norm().as_slice().to_vec(), remaining)
                .map_err(RuntimeError::from)?;
        out.push(copied);
        Ok(out)
    }
    /// Packed matrices in plan order: token embedding, each layer's seven
    /// projections, then the output projection (a duplicate when tied).
    pub fn packed_weights<'a>(&self, weights: &PackedLlamaWeights<'a>) -> Vec<QuantizedMatrix<'a>> {
        let mut out = Vec::with_capacity(self.block_count * 7 + 2);
        out.push(*weights.token_embedding());
        for layer in weights.layers() {
            out.extend([
                *layer.attn_q(),
                *layer.attn_k(),
                *layer.attn_v(),
                *layer.attn_output(),
                *layer.ffn_gate(),
                *layer.ffn_up(),
                *layer.ffn_down(),
            ]);
        }
        out.push(weights.output_projection());
        out
    }
}
