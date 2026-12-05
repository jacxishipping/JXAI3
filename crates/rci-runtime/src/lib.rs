//! Checked sequential FP32 execution plans over the built-in kernel registry.
//! Plans use single-assignment tensor IDs: inputs first, then one result per
//! node in declaration order. Forward references and cycles are rejected.
//! Lifetime analysis reuses exact-shape intermediate buffers after their final
//! consumer, while pinning selected outputs. Sessions own per-run inputs and
//! results with explicit reset. A bounded pool runs independent requests.
//! Architecture-specific model plans are built by `rci-model`.
//!
//! ```
//! use rci_runtime::{ExecutionPlan, Node, Operator, PlanLimits, TensorId};
//! use rci_tensor::{OwnedTensor, TensorShape};
//! use rci_kernels::registry::KernelRegistry;
//! let shape = TensorShape::new(&[2])?;
//! let plan = ExecutionPlan::new(&[shape.clone()], vec![Node {
//!     operator: Operator::Scale { factor: 3. }, inputs: vec![TensorId(0)],
//! }], vec![TensorId(1)], PlanLimits::default())?;
//! let inputs = [OwnedTensor::from_vec(shape, vec![1f32, 2.], 8)?];
//! let result = plan.execute(&inputs, &KernelRegistry::new())?;
//! assert_eq!(result.output(0).unwrap().as_slice(), &[3., 6.]);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

#![deny(unsafe_code)]

use rci_kernels::{
    KernelError,
    registry::{KernelRegistry, Request, SelectionReport},
};
use rci_quant::QuantizedMatrix;
use rci_tensor::{OwnedTensor, TensorError, TensorShape};

mod config;
mod memory_plan;
mod pool;
mod session;
mod tokens;
pub use config::WorkerConfig;
pub use memory_plan::{MemoryPlan, TensorLifetime};
pub use pool::{JobHandle, OwnedExecution, PoolConfig, PoolError, WorkerPool};
pub use rci_attention::{
    KvCache, KvCacheAccess, KvCacheConfig, KvCacheError, KvLayerView, PagedKvCache,
    PagedKvCacheConfig,
};
pub use rci_kernels::CausalConfig;
use rci_kernels::rope::RopePositions;
pub use rci_kernels::rope::{RopeConfig, RopeLayout};
pub use session::{PackedSession, Session, SessionState};
pub use tokens::{TokenInput, TokenInputId};

/// Index scoped to a plan: input IDs precede node-result IDs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TensorId(pub usize);

#[derive(Debug, Clone, Copy)]
#[allow(clippy::large_enum_variant)]
pub enum Operator {
    Add,
    Multiply,
    Scale {
        factor: f32,
    },
    Dot,
    Gemm,
    Gemv,
    /// Packed matrix-vector product using externally borrowed weights. The
    /// node takes one FP32 vector; `weight` indexes the plan's packed weights.
    QuantizedGemv {
        weight: usize,
    },
    /// Packed matrix-matrix product using externally borrowed weights. The node
    /// takes one `[tokens, cols]` FP32 matrix; `weight` indexes a `(rows, cols)`
    /// packed matrix and the result is `[tokens, rows]`.
    QuantizedMatmul {
        weight: usize,
    },
    /// Packed token lookup. The node takes no FP32 operand; token IDs refer to
    /// a separate request input and `weight` indexes a `(vocabulary, width)`
    /// packed matrix. The result is `[tokens, width]`.
    QuantizedEmbedding {
        weight: usize,
        tokens: TokenInputId,
    },
    RmsNorm {
        epsilon: f32,
    },
    /// One FP32 table operand; token IDs refer to a separate request input.
    Embedding {
        tokens: TokenInputId,
    },
    Silu,
    SwiGlu,
    Softmax,
    AddRows,
    RmsNormRows {
        epsilon: f32,
    },
    SwiGluRows,
    /// Copy `[T,H*D]` to `[T,H,D]`. Dimensions are checked; no aliasing view is returned.
    SplitHeads {
        heads: usize,
        head_width: usize,
    },
    /// Copy `[T,H,D]` to `[T,H*D]`.
    MergeHeads,
    CausalAttention {
        config: CausalConfig,
    },
    /// Causal attention over a caller-borrowed KV cache. The operator stages
    /// this layer's K/V rows, then attends over the committed prefix plus those
    /// staged rows. The query position is the cache position at execution.
    CachedAttention {
        scale: f32,
        context_length: u32,
        layer: usize,
    },
    Rope {
        config: RopeConfig,
        start_position: u32,
    },
    /// RoPE starting at the caller-borrowed cache position.
    CachedRope {
        config: RopeConfig,
    },
    /// Copy any contiguous tensor to a rank-one `[elements]` tensor.
    Flatten,
}
/// Plan-time shape of one externally borrowed packed matrix.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PackedWeightShape {
    pub rows: usize,
    pub cols: usize,
}

#[derive(Debug, Clone)]
pub struct Node {
    pub operator: Operator,
    pub inputs: Vec<TensorId>,
}
/// Bounds metadata counts and retained tensor payload capacity, excluding
/// allocator/metadata/report overhead and external registry storage.
#[derive(Debug, Clone, Copy)]
pub struct PlanLimits {
    pub max_tensors: usize,
    pub max_nodes: usize,
    pub max_payload_bytes: u64,
}
impl Default for PlanLimits {
    fn default() -> Self {
        Self {
            max_tensors: 4096,
            max_nodes: 4096,
            max_payload_bytes: 128 * 1024 * 1024,
        }
    }
}

#[derive(Debug)]
pub enum RuntimeError {
    UnsupportedWorkerCount { requested: usize },
    Tensor(TensorError),
    Kernel { node: usize, source: KernelError },
    InvalidTensor { id: TensorId, available: usize },
    InvalidNode { node: usize, reason: &'static str },
    InputCount { expected: usize, actual: usize },
    PackedWeightCount { expected: usize, actual: usize },
    PackedWeightShape { index: usize },
    InvalidPackedWeight { index: usize, reason: &'static str },
    InvalidCache { node: usize, reason: &'static str },
    MissingCache { node: usize },
    CacheBusy,
    Cache(KvCacheError),
    InputShape { index: usize },
    TokenInputCount { expected: usize, actual: usize },
    TokenInputLength { index: usize },
    InvalidTokenInput { id: TokenInputId, available: usize },
    LimitExceeded(&'static str),
}
impl std::fmt::Display for RuntimeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnsupportedWorkerCount { requested } => write!(
                f,
                "requested {requested} workers; only one calling-thread worker is implemented"
            ),
            Self::Tensor(e) => write!(f, "runtime tensor: {e}"),
            Self::Kernel { node, source } => write!(f, "node {node}: {source}"),
            Self::InvalidTensor { id, available } => write!(
                f,
                "tensor {} is unavailable; {available} tensors precede this reference",
                id.0
            ),
            Self::InvalidNode { node, reason } => write!(f, "invalid node {node}: {reason}"),
            Self::InputCount { expected, actual } => {
                write!(f, "plan requires {expected} inputs, got {actual}")
            }
            Self::TokenInputCount { expected, actual } => {
                write!(f, "plan requires {expected} token inputs, got {actual}")
            }
            Self::TokenInputLength { index } => {
                write!(f, "token input {index} has an incompatible length")
            }
            Self::InvalidTokenInput { id, available } => write!(
                f,
                "token input {} is unavailable; plan declares {available} token inputs",
                id.0
            ),
            Self::InputShape { index } => write!(f, "input {index} has an incompatible shape"),
            Self::PackedWeightCount { expected, actual } => {
                write!(f, "plan requires {expected} packed weights, got {actual}")
            }
            Self::PackedWeightShape { index } => {
                write!(f, "packed weight {index} has an incompatible shape")
            }
            Self::InvalidPackedWeight { index, reason } => {
                write!(f, "invalid packed weight {index}: {reason}")
            }
            Self::InvalidCache { node, reason } => {
                write!(f, "node {node} requires a KV cache: {reason}")
            }
            Self::MissingCache { node } => {
                write!(f, "node {node} requires a KV cache but none was supplied")
            }
            Self::CacheBusy => write!(f, "KV cache already has uncommitted staged rows"),
            Self::Cache(e) => write!(f, "KV cache: {e}"),
            Self::LimitExceeded(resource) => write!(f, "plan {resource} budget exceeded"),
        }
    }
}
impl std::error::Error for RuntimeError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Tensor(e) => Some(e),
            Self::Kernel { source, .. } => Some(source),
            Self::Cache(e) => Some(e),
            _ => None,
        }
    }
}
impl From<TensorError> for RuntimeError {
    fn from(e: TensorError) -> Self {
        Self::Tensor(e)
    }
}

/// Validated immutable plan. Compilation infers shapes without allocating payloads.
#[derive(Debug)]
pub struct ExecutionPlan {
    input_count: usize,
    token_lengths: Vec<usize>,
    packed_weights: Vec<PackedWeightShape>,
    shapes: Vec<TensorShape>,
    nodes: Vec<Node>,
    outputs: Vec<TensorId>,
    limits: PlanLimits,
    memory: MemoryPlan,
}
impl ExecutionPlan {
    pub fn new(
        inputs: &[TensorShape],
        nodes: Vec<Node>,
        outputs: Vec<TensorId>,
        limits: PlanLimits,
    ) -> Result<Self, RuntimeError> {
        Self::new_with_tokens(inputs, &[], nodes, outputs, limits)
    }
    /// Declare separate, fixed-length u32 token inputs. TensorId remains scoped
    /// to FP32 inputs/results; TokenInputId indexes only this token-length list.
    pub fn new_with_tokens(
        inputs: &[TensorShape],
        token_lengths: &[usize],
        nodes: Vec<Node>,
        outputs: Vec<TensorId>,
        limits: PlanLimits,
    ) -> Result<Self, RuntimeError> {
        Self::new_with_packed_weights(inputs, token_lengths, &[], nodes, outputs, limits)
    }
    /// Plan with externally borrowed packed matrices. Weights are described only
    /// by shape here; the matching `QuantizedMatrix` values are supplied at
    /// execution, so the plan owns no packed bytes or decoded weights.
    pub fn new_with_packed_weights(
        inputs: &[TensorShape],
        token_lengths: &[usize],
        weights: &[PackedWeightShape],
        nodes: Vec<Node>,
        outputs: Vec<TensorId>,
        limits: PlanLimits,
    ) -> Result<Self, RuntimeError> {
        for (index, weight) in weights.iter().enumerate() {
            weight
                .rows
                .checked_mul(weight.cols)
                .ok_or(RuntimeError::InvalidPackedWeight {
                    index,
                    reason: "shape arithmetic overflows",
                })?;
        }
        let count = inputs
            .len()
            .checked_add(token_lengths.len())
            .and_then(|count| count.checked_add(nodes.len()))
            .ok_or(RuntimeError::LimitExceeded("tensor count"))?;
        if count > limits.max_tensors || outputs.len() > limits.max_tensors {
            return Err(RuntimeError::LimitExceeded("tensor count"));
        }
        if nodes.len() > limits.max_nodes {
            return Err(RuntimeError::LimitExceeded("node count"));
        }
        let mut token_bytes = 0;
        for &length in token_lengths {
            token_bytes = add_payload(
                token_bytes,
                tokens::logical_bytes(length)?,
                limits.max_payload_bytes,
            )?;
        }
        let mut shapes = inputs.to_vec();
        for (index, node) in nodes.iter().enumerate() {
            let arity = if matches!(node.operator, Operator::QuantizedEmbedding { .. }) {
                0
            } else if matches!(
                node.operator,
                Operator::CausalAttention { .. } | Operator::CachedAttention { .. }
            ) {
                3
            } else if matches!(
                node.operator,
                Operator::Scale { .. }
                    | Operator::Silu
                    | Operator::SplitHeads { .. }
                    | Operator::MergeHeads
                    | Operator::Softmax
                    | Operator::Rope { .. }
                    | Operator::CachedRope { .. }
                    | Operator::Flatten
                    | Operator::Embedding { .. }
                    | Operator::QuantizedGemv { .. }
                    | Operator::QuantizedMatmul { .. }
            ) {
                1
            } else {
                2
            };
            if node.inputs.len() != arity {
                return Err(RuntimeError::InvalidNode {
                    node: index,
                    reason: "wrong operand count",
                });
            }
            let mut operands = Vec::with_capacity(arity);
            for &id in &node.inputs {
                operands.push(shapes.get(id.0).ok_or(RuntimeError::InvalidTensor {
                    id,
                    available: shapes.len(),
                })?);
            }
            let token_length = match node.operator {
                Operator::Embedding { tokens } | Operator::QuantizedEmbedding { tokens, .. } => {
                    Some(
                        *token_lengths
                            .get(tokens.0)
                            .ok_or(RuntimeError::InvalidTokenInput {
                                id: tokens,
                                available: token_lengths.len(),
                            })?,
                    )
                }
                _ => None,
            };
            let shape =
                infer(node.operator, &operands, token_length, weights).map_err(|reason| {
                    RuntimeError::InvalidNode {
                        node: index,
                        reason,
                    }
                })?;
            shapes.push(shape);
        }
        for &id in &outputs {
            if id.0 >= shapes.len() {
                return Err(RuntimeError::InvalidTensor {
                    id,
                    available: shapes.len(),
                });
            }
        }
        let mut memory = MemoryPlan::build(
            inputs.len(),
            &shapes,
            &nodes,
            &outputs,
            limits.max_payload_bytes,
            token_bytes,
        )?;
        let mut workspace_elements = 0;
        for (index, node) in nodes.iter().enumerate() {
            let required = match node.operator {
                Operator::CausalAttention { config } => config
                    .workspace_elements(
                        &shapes[node.inputs[0].0],
                        &shapes[node.inputs[1].0],
                        &shapes[node.inputs[2].0],
                        &shapes[inputs.len() + index],
                    )
                    .map_err(|_| RuntimeError::InvalidNode {
                        node: index,
                        reason: "invalid attention workspace",
                    })?,
                Operator::CachedAttention { context_length, .. } => usize::try_from(context_length)
                    .map_err(|_| RuntimeError::InvalidNode {
                        node: index,
                        reason: "cached attention context does not fit usize",
                    })?,
                _ => continue,
            };
            workspace_elements = workspace_elements.max(required);
        }
        memory.reserve_workspace(workspace_elements, limits.max_payload_bytes)?;
        Ok(Self {
            input_count: inputs.len(),
            token_lengths: token_lengths.to_vec(),
            packed_weights: weights.to_vec(),
            shapes,
            nodes,
            outputs,
            limits,
            memory,
        })
    }
    pub fn token_input_length(&self, id: TokenInputId) -> Option<usize> {
        self.token_lengths.get(id.0).copied()
    }
    pub fn tensor_shape(&self, id: TensorId) -> Option<&TensorShape> {
        self.shapes.get(id.0)
    }
    /// Shapes of the externally borrowed packed matrices this plan expects.
    pub fn packed_weight_shapes(&self) -> &[PackedWeightShape] {
        &self.packed_weights
    }
    /// Logical payload sum before reuse, including dead results. This can exceed
    /// the execution budget when disjoint lifetimes permit buffer reuse.
    pub fn logical_payload_bytes(&self) -> u64 {
        self.memory.logical_payload_bytes()
    }
    pub fn memory_plan(&self) -> &MemoryPlan {
        &self.memory
    }
    /// Validate all input shapes/capacities before execution. Inputs are borrowed
    /// read-only. On failure, private intermediates are dropped and inputs remain
    /// unchanged; no partial result escapes.
    pub fn execute<'a>(
        &self,
        inputs: &'a [OwnedTensor<f32>],
        registry: &KernelRegistry,
    ) -> Result<Execution<'a>, RuntimeError> {
        self.execute_with_config(inputs, registry, WorkerConfig::default())
    }
    /// Execute with an explicit supported worker policy. No internal thread is
    /// spawned; the configuration is retained as execution evidence.
    pub fn execute_with_config<'a>(
        &self,
        inputs: &'a [OwnedTensor<f32>],
        registry: &KernelRegistry,
        config: WorkerConfig,
    ) -> Result<Execution<'a>, RuntimeError> {
        self.execute_with_tokens_and_config(inputs, &[], registry, config)
    }
    /// Borrow FP32 tensors and bounded u32 token buffers for one request.
    pub fn execute_with_tokens<'a>(
        &self,
        inputs: &'a [OwnedTensor<f32>],
        tokens: &'a [TokenInput],
        registry: &KernelRegistry,
    ) -> Result<Execution<'a>, RuntimeError> {
        self.execute_with_tokens_and_config(inputs, tokens, registry, WorkerConfig::default())
    }
    pub fn execute_with_tokens_and_config<'a>(
        &self,
        inputs: &'a [OwnedTensor<f32>],
        tokens: &'a [TokenInput],
        registry: &KernelRegistry,
        config: WorkerConfig,
    ) -> Result<Execution<'a>, RuntimeError> {
        Ok(Execution {
            inputs,
            tokens,
            storage: self.execute_storage(inputs, tokens, &[], registry)?,
            config,
        })
    }
    /// Execute with externally borrowed packed matrices. `tokens` may be empty
    /// when the plan declares none. Shape agreement is checked before any node
    /// runs; packed bytes remain owned by the caller.
    pub fn execute_with_packed<'a>(
        &self,
        inputs: &'a [OwnedTensor<f32>],
        tokens: &'a [TokenInput],
        packed: &[QuantizedMatrix<'_>],
        registry: &KernelRegistry,
    ) -> Result<Execution<'a>, RuntimeError> {
        Ok(Execution {
            inputs,
            tokens,
            storage: self.execute_storage(inputs, tokens, packed, registry)?,
            config: WorkerConfig::default(),
        })
    }
    /// Create a synchronous session borrowing this plan and registry. Input and
    /// result payloads belong to each run and are released by reset or drop.
    pub fn create_session<'a>(&'a self, registry: &'a KernelRegistry) -> Session<'a> {
        self.create_session_with_config(registry, WorkerConfig::default())
    }
    pub fn create_session_with_config<'a>(
        &'a self,
        registry: &'a KernelRegistry,
        config: WorkerConfig,
    ) -> Session<'a> {
        Session::new(self, registry, config)
    }
    /// Create a synchronous session with validated borrowed packed weights.
    ///
    /// The packed matrices are shape-checked against this plan immediately and
    /// then retained by reference for every run.
    pub fn create_packed_session<'a, 'w>(
        &'a self,
        registry: &'a KernelRegistry,
        packed: Vec<QuantizedMatrix<'w>>,
    ) -> Result<PackedSession<'a, 'w>, RuntimeError> {
        self.create_packed_session_with_config(registry, packed, WorkerConfig::default())
    }
    pub fn create_packed_session_with_config<'a, 'w>(
        &'a self,
        registry: &'a KernelRegistry,
        packed: Vec<QuantizedMatrix<'w>>,
        config: WorkerConfig,
    ) -> Result<PackedSession<'a, 'w>, RuntimeError> {
        PackedSession::new(self, registry, packed, config)
    }
    fn validate_inputs(
        &self,
        inputs: &[OwnedTensor<f32>],
        tokens: &[TokenInput],
    ) -> Result<u64, RuntimeError> {
        if inputs.len() != self.input_count {
            return Err(RuntimeError::InputCount {
                expected: self.input_count,
                actual: inputs.len(),
            });
        }
        let mut retained = 0;
        for (index, input) in inputs.iter().enumerate() {
            if input.metadata().shape() != &self.shapes[index] {
                return Err(RuntimeError::InputShape { index });
            }
            retained = add_payload(
                retained,
                input.allocation_bytes(),
                self.limits.max_payload_bytes,
            )?;
        }
        if tokens.len() != self.token_lengths.len() {
            return Err(RuntimeError::TokenInputCount {
                expected: self.token_lengths.len(),
                actual: tokens.len(),
            });
        }
        for (index, input) in tokens.iter().enumerate() {
            if input.as_slice().len() != self.token_lengths[index] {
                return Err(RuntimeError::TokenInputLength { index });
            }
            retained = add_payload(
                retained,
                input.allocation_bytes(),
                self.limits.max_payload_bytes,
            )?;
        }
        // Table vocabulary dimensions are fixed at compilation, even for tables
        // produced by earlier nodes. Validate every embedding ID before queueing
        // or allocating intermediate payloads.
        for (node, operation) in self.nodes.iter().enumerate() {
            match operation.operator {
                Operator::Embedding { tokens: id } => {
                    let vocabulary = self.shapes[operation.inputs[0].0].dimensions()[0];
                    tokens[id.0]
                        .validate_ids(vocabulary)
                        .map_err(|source| RuntimeError::Kernel { node, source })?;
                }
                Operator::QuantizedEmbedding { weight, tokens: id } => {
                    let vocabulary = self
                        .packed_weights
                        .get(weight)
                        .ok_or(RuntimeError::InvalidNode {
                            node,
                            reason: "packed embedding weight is out of range",
                        })?
                        .rows;
                    tokens[id.0]
                        .validate_ids(vocabulary)
                        .map_err(|source| RuntimeError::Kernel { node, source })?;
                }
                _ => {}
            }
        }
        add_payload(
            retained,
            add_payload(
                self.memory.slot_bytes,
                self.memory.workspace_bytes(),
                self.limits.max_payload_bytes,
            )?,
            self.limits.max_payload_bytes,
        )?;
        Ok(retained)
    }
    fn validate_packed(&self, packed: &[QuantizedMatrix<'_>]) -> Result<(), RuntimeError> {
        if packed.len() != self.packed_weights.len() {
            return Err(RuntimeError::PackedWeightCount {
                expected: self.packed_weights.len(),
                actual: packed.len(),
            });
        }
        for (index, (matrix, shape)) in packed.iter().zip(&self.packed_weights).enumerate() {
            if matrix.rows() != shape.rows || matrix.cols() != shape.cols {
                return Err(RuntimeError::PackedWeightShape { index });
            }
        }
        Ok(())
    }
    pub fn execute_with_cache<'a>(
        &self,
        inputs: &'a [OwnedTensor<f32>],
        tokens: &'a [TokenInput],
        packed: &[QuantizedMatrix<'_>],
        cache: &mut dyn KvCacheAccess,
        registry: &KernelRegistry,
    ) -> Result<Execution<'a>, RuntimeError> {
        let mut cache = Some(cache);
        let storage =
            self.execute_storage_with_cache(inputs, tokens, packed, &mut cache, registry)?;
        Ok(Execution {
            inputs,
            tokens,
            storage,
            config: WorkerConfig::default(),
        })
    }
    fn validate_cache(&self, cache: &dyn KvCacheAccess) -> Result<(), RuntimeError> {
        if cache.has_staged() {
            return Err(RuntimeError::CacheBusy);
        }
        let config = cache.config();
        let mut seen = vec![false; config.layers()];
        let mut cached_nodes = 0;
        for (node, data) in self.nodes.iter().enumerate() {
            if let Operator::CachedRope { config: rope } = data.operator {
                if usize::try_from(rope.context_length()).ok() != Some(config.max_context()) {
                    return Err(RuntimeError::InvalidCache {
                        node,
                        reason: "RoPE context length does not match the cache",
                    });
                }
                let shape = &self.shapes[data.inputs[0].0];
                let start = cache.position();
                let start = u32::try_from(start).map_err(|_| RuntimeError::InvalidCache {
                    node,
                    reason: "cache position does not fit u32",
                })?;
                rope.validate(shape, RopePositions::Contiguous { start })
                    .map_err(|_| RuntimeError::InvalidCache {
                        node,
                        reason: "invalid cached RoPE shape or position",
                    })?;
                continue;
            }
            let Operator::CachedAttention {
                scale,
                context_length,
                layer,
            } = data.operator
            else {
                continue;
            };
            cached_nodes += 1;
            if !scale.is_finite()
                || scale <= 0.
                || usize::try_from(context_length).ok() != Some(config.max_context())
            {
                return Err(RuntimeError::InvalidCache {
                    node,
                    reason: "context length or scale does not match the cache",
                });
            }
            if layer >= config.layers() {
                return Err(RuntimeError::InvalidCache {
                    node,
                    reason: "layer is outside the cache",
                });
            }
            let q = self.shapes[data.inputs[0].0].dimensions();
            let k = self.shapes[data.inputs[1].0].dimensions();
            let v = self.shapes[data.inputs[2].0].dimensions();
            if q.len() != 3
                || k.len() != 3
                || v.len() != 3
                || q[0] != k[0]
                || q[0] != v[0]
                || q[2] != config.head_dim()
                || k[1] != config.kv_heads()
                || k[2] != config.head_dim()
                || v[1] != config.kv_heads()
                || v[2] != config.head_dim()
                || q[1] == 0
                || q[1] % config.kv_heads() != 0
            {
                return Err(RuntimeError::InvalidCache {
                    node,
                    reason: "Q/K/V shapes do not match the cache",
                });
            }
            if cache
                .position()
                .checked_add(q[0])
                .is_none_or(|end| end > config.max_context())
            {
                return Err(RuntimeError::InvalidCache {
                    node,
                    reason: "cache capacity would be exceeded",
                });
            }
            seen[layer] = true;
        }
        if cached_nodes != 0 && seen.contains(&false) {
            return Err(RuntimeError::InvalidCache {
                node: 0,
                reason: "plan must stage every KV cache layer",
            });
        }
        Ok(())
    }
    fn execute_storage(
        &self,
        inputs: &[OwnedTensor<f32>],
        tokens: &[TokenInput],
        packed: &[QuantizedMatrix<'_>],
        registry: &KernelRegistry,
    ) -> Result<ExecutionStorage, RuntimeError> {
        let mut cache = None;
        self.execute_storage_with_cache(inputs, tokens, packed, &mut cache, registry)
    }
    fn execute_storage_with_cache(
        &self,
        inputs: &[OwnedTensor<f32>],
        tokens: &[TokenInput],
        packed: &[QuantizedMatrix<'_>],
        cache: &mut Option<&mut dyn KvCacheAccess>,
        registry: &KernelRegistry,
    ) -> Result<ExecutionStorage, RuntimeError> {
        if let Some(current) = cache.as_deref() {
            self.validate_cache(current)?;
        }
        match self.execute_storage_inner(inputs, tokens, packed, cache, registry) {
            Ok(storage) => {
                if let Some(current) = cache.as_deref_mut() {
                    if current.has_staged() {
                        if let Err(source) = current.commit() {
                            current.abort_staged();
                            return Err(RuntimeError::Cache(source));
                        }
                    }
                }
                Ok(storage)
            }
            Err(error) => {
                if let Some(current) = cache.as_deref_mut() {
                    current.abort_staged();
                }
                Err(error)
            }
        }
    }
    fn execute_storage_inner(
        &self,
        inputs: &[OwnedTensor<f32>],
        tokens: &[TokenInput],
        packed: &[QuantizedMatrix<'_>],
        cache: &mut Option<&mut dyn KvCacheAccess>,
        registry: &KernelRegistry,
    ) -> Result<ExecutionStorage, RuntimeError> {
        self.validate_packed(packed)?;
        let mut retained = self.validate_inputs(inputs, tokens)?;
        let mut workspace = OwnedTensor::filled(
            TensorShape::new(&[self.memory.workspace_elements])?,
            0f64,
            self.limits.max_payload_bytes - retained,
        )?;
        retained = add_payload(
            retained,
            workspace.allocation_bytes(),
            self.limits.max_payload_bytes,
        )?;
        // Preflight again using actual workspace capacity before allocating slots.
        add_payload(
            retained,
            self.memory.slot_bytes,
            self.limits.max_payload_bytes,
        )?;
        let mut slots: Vec<Option<OwnedTensor<f32>>> =
            (0..self.memory.slot_count()).map(|_| None).collect();
        let mut reports = Vec::new();
        for (index, node) in self.nodes.iter().enumerate() {
            let slot = self.memory.lifetimes[index].slot;
            let mut out = if let Some(buffer) = slots[slot].take() {
                buffer
            } else {
                let buffer = OwnedTensor::filled(
                    self.shapes[self.input_count + index].clone(),
                    0f32,
                    self.limits.max_payload_bytes - retained,
                )?;
                retained = add_payload(
                    retained,
                    buffer.allocation_bytes(),
                    self.limits.max_payload_bytes,
                )?;
                buffer
            };
            let resolve = |id: TensorId| -> &OwnedTensor<f32> {
                if id.0 < inputs.len() {
                    &inputs[id.0]
                } else {
                    slots[self.memory.lifetimes[id.0 - inputs.len()].slot]
                        .as_ref()
                        .expect("live operand slot")
                }
            };
            if let Operator::QuantizedEmbedding { weight, tokens: id } = node.operator {
                let matrix = &packed[weight];
                let mut view = out.view_mut();
                let result = registry
                    .run(Request::QuantizedEmbedding {
                        format: matrix.format(),
                        matrix: matrix.bytes(),
                        rows: matrix.rows(),
                        cols: matrix.cols(),
                        ids: tokens[id.0].as_slice(),
                        out: &mut view,
                    })
                    .map_err(|source| RuntimeError::Kernel {
                        node: index,
                        source,
                    })?;
                slots[slot] = Some(out);
                reports.push(result.report);
                continue;
            }
            let a = resolve(node.inputs[0]).view();
            let b = node.inputs.get(1).map(|&id| resolve(id).view());
            let c = node.inputs.get(2).map(|&id| resolve(id).view());
            let mut view = out.view_mut();
            let (report, scalar) = if let Operator::CachedRope { config } = node.operator {
                let current = cache
                    .as_deref()
                    .ok_or(RuntimeError::MissingCache { node: index })?;
                let start =
                    u32::try_from(current.position()).map_err(|_| RuntimeError::InvalidCache {
                        node: index,
                        reason: "cache position does not fit u32",
                    })?;
                let result = registry
                    .run(Request::Rope {
                        input: &a,
                        positions: RopePositions::Contiguous { start },
                        config,
                        out: &mut view,
                    })
                    .map_err(|source| RuntimeError::Kernel {
                        node: index,
                        source,
                    })?;
                (result.report, result.scalar_value)
            } else if let Operator::CachedAttention {
                scale,
                context_length,
                layer,
            } = node.operator
            {
                let current = cache
                    .as_deref_mut()
                    .ok_or(RuntimeError::MissingCache { node: index })?;
                let position = current.position();
                current
                    .stage(layer, b.as_ref().unwrap(), c.as_ref().unwrap())
                    .map_err(RuntimeError::Cache)?;
                let keys = current.keys_staged(layer).map_err(RuntimeError::Cache)?;
                let values = current.values_staged(layer).map_err(RuntimeError::Cache)?;
                let key_view = keys.as_view().map_err(RuntimeError::Cache)?;
                let value_view = values.as_view().map_err(RuntimeError::Cache)?;
                let query_start =
                    u32::try_from(position).map_err(|_| RuntimeError::InvalidCache {
                        node: index,
                        reason: "cache position does not fit u32",
                    })?;
                let config =
                    CausalConfig::new(scale, query_start, 0, context_length).map_err(|_| {
                        RuntimeError::InvalidCache {
                            node: index,
                            reason: "invalid cached attention config",
                        }
                    })?;
                let result = registry
                    .run(Request::CausalAttention {
                        q: &a,
                        k: &key_view,
                        v: &value_view,
                        config,
                        workspace: workspace.as_mut_slice(),
                        out: &mut view,
                    })
                    .map_err(|source| RuntimeError::Kernel {
                        node: index,
                        source,
                    })?;
                (result.report, result.scalar_value)
            } else {
                let request = match node.operator {
                    Operator::AddRows => Request::AddRows {
                        a: &a,
                        b: b.as_ref().unwrap(),
                        out: &mut view,
                    },
                    Operator::SwiGluRows => Request::SwiGluRows {
                        gate: &a,
                        up: b.as_ref().unwrap(),
                        out: &mut view,
                    },
                    Operator::RmsNormRows { epsilon } => Request::RmsNormRows {
                        input: &a,
                        weight: b.as_ref().unwrap(),
                        epsilon,
                        out: &mut view,
                    },
                    Operator::SplitHeads { .. } | Operator::MergeHeads => Request::Reshape {
                        input: &a,
                        out: &mut view,
                    },
                    Operator::CausalAttention { config } => Request::CausalAttention {
                        q: &a,
                        k: b.as_ref().unwrap(),
                        v: c.as_ref().unwrap(),
                        config,
                        workspace: workspace.as_mut_slice(),
                        out: &mut view,
                    },
                    Operator::CachedAttention { .. } => {
                        unreachable!("cached attention is handled before request construction")
                    }
                    Operator::Rope {
                        config,
                        start_position,
                    } => Request::Rope {
                        input: &a,
                        positions: RopePositions::Contiguous {
                            start: start_position,
                        },
                        config,
                        out: &mut view,
                    },
                    Operator::CachedRope { .. } => {
                        unreachable!("cached RoPE is handled before request construction")
                    }
                    Operator::Flatten => Request::Reshape {
                        input: &a,
                        out: &mut view,
                    },
                    Operator::Embedding { tokens: id } => Request::Embedding {
                        table: &a,
                        ids: tokens[id.0].as_slice(),
                        out: &mut view,
                    },
                    Operator::Silu => Request::Silu {
                        input: &a,
                        out: &mut view,
                    },
                    Operator::SwiGlu => Request::SwiGlu {
                        gate: &a,
                        up: b.as_ref().unwrap(),
                        out: &mut view,
                    },
                    Operator::Softmax => Request::Softmax {
                        input: &a,
                        out: &mut view,
                    },
                    Operator::Add => Request::Add {
                        a: &a,
                        b: b.as_ref().unwrap(),
                        out: &mut view,
                    },
                    Operator::Multiply => Request::Multiply {
                        a: &a,
                        b: b.as_ref().unwrap(),
                        out: &mut view,
                    },
                    Operator::Scale { factor } => Request::Scale {
                        input: &a,
                        factor,
                        out: &mut view,
                    },
                    Operator::Dot => Request::Dot {
                        a: &a,
                        b: b.as_ref().unwrap(),
                    },
                    Operator::Gemm => Request::Gemm {
                        a: &a,
                        b: b.as_ref().unwrap(),
                        out: &mut view,
                    },
                    Operator::Gemv => Request::Gemv {
                        a: &a,
                        x: b.as_ref().unwrap(),
                        out: &mut view,
                    },
                    Operator::QuantizedGemv { weight } => {
                        let matrix = &packed[weight];
                        Request::QuantizedMatvec {
                            format: matrix.format(),
                            matrix: matrix.bytes(),
                            rows: matrix.rows(),
                            cols: matrix.cols(),
                            x: &a,
                            out: &mut view,
                        }
                    }
                    Operator::QuantizedMatmul { weight } => {
                        let matrix = &packed[weight];
                        Request::QuantizedMatmul {
                            format: matrix.format(),
                            matrix: matrix.bytes(),
                            rows: matrix.rows(),
                            cols: matrix.cols(),
                            x: &a,
                            out: &mut view,
                        }
                    }
                    Operator::QuantizedEmbedding { .. } => {
                        unreachable!("quantized embedding is handled before request construction")
                    }
                    Operator::RmsNorm { epsilon } => Request::RmsNorm {
                        input: &a,
                        weight: b.as_ref().unwrap(),
                        epsilon,
                        out: &mut view,
                    },
                };
                let result = registry
                    .run(request)
                    .map_err(|source| RuntimeError::Kernel {
                        node: index,
                        source,
                    })?;
                (result.report, result.scalar_value)
            };
            if let Some(value) = scalar {
                out.as_mut_slice()[0] = value;
            }
            slots[slot] = Some(out);
            reports.push(report);
        }
        Ok(ExecutionStorage {
            _workspace: workspace,
            slots,
            output_locations: self
                .outputs
                .iter()
                .map(|&TensorId(id)| {
                    if id < self.input_count {
                        OutputLocation::Input(id)
                    } else {
                        OutputLocation::Slot(self.memory.lifetimes[id - self.input_count].slot)
                    }
                })
                .collect(),
            reports,
            retained_payload_bytes: retained,
        })
    }
}

/// Owns reusable intermediate slots and borrows inputs. Output references cannot outlive
/// their backing execution/input storage. Repeated output IDs share one tensor.
///
/// ```compile_fail
/// use rci_runtime::{ExecutionPlan, PlanLimits, TensorId};
/// use rci_tensor::{OwnedTensor, TensorShape};
/// use rci_kernels::registry::KernelRegistry;
/// let shape = TensorShape::new(&[1]).unwrap();
/// let plan = ExecutionPlan::new(&[shape.clone()], vec![], vec![TensorId(0)], PlanLimits::default()).unwrap();
/// let inputs = [OwnedTensor::from_vec(shape, vec![1f32], 4).unwrap()];
/// let result = plan.execute(&inputs, &KernelRegistry::new()).unwrap();
/// let output = result.output(0).unwrap();
/// drop(result); // output still borrows execution storage
/// assert_eq!(output.as_slice(), &[1.]);
/// ```
#[derive(Debug)]
pub struct Execution<'a> {
    inputs: &'a [OwnedTensor<f32>],
    tokens: &'a [TokenInput],
    storage: ExecutionStorage,
    config: WorkerConfig,
}
#[derive(Debug)]
struct ExecutionStorage {
    _workspace: OwnedTensor<f64>,
    slots: Vec<Option<OwnedTensor<f32>>>,
    output_locations: Vec<OutputLocation>,
    reports: Vec<SelectionReport>,
    retained_payload_bytes: u64,
}
#[derive(Debug)]
enum OutputLocation {
    Input(usize),
    Slot(usize),
}
impl Execution<'_> {
    pub fn token_inputs(&self) -> &[TokenInput] {
        self.tokens
    }
    pub fn worker_config(&self) -> WorkerConfig {
        self.config
    }
    pub fn output(&self, index: usize) -> Option<&OwnedTensor<f32>> {
        self.storage.output(self.inputs, index)
    }
    pub fn output_count(&self) -> usize {
        self.storage.output_locations.len()
    }
    pub fn reports(&self) -> &[SelectionReport] {
        &self.storage.reports
    }
    pub fn retained_payload_bytes(&self) -> u64 {
        self.storage.retained_payload_bytes
    }
}
impl ExecutionStorage {
    fn output<'a>(
        &'a self,
        inputs: &'a [OwnedTensor<f32>],
        index: usize,
    ) -> Option<&'a OwnedTensor<f32>> {
        match self.output_locations.get(index)? {
            OutputLocation::Input(id) => inputs.get(*id),
            OutputLocation::Slot(slot) => self.slots.get(*slot)?.as_ref(),
        }
    }
}
fn add_payload(a: u64, b: u64, limit: u64) -> Result<u64, RuntimeError> {
    a.checked_add(b)
        .filter(|&n| n <= limit)
        .ok_or(RuntimeError::LimitExceeded("payload bytes"))
}
fn infer(
    op: Operator,
    inputs: &[&TensorShape],
    token_length: Option<usize>,
    weights: &[PackedWeightShape],
) -> Result<TensorShape, &'static str> {
    let a = inputs.first().map(|s| s.dimensions()).unwrap_or(&[]);
    let b = inputs.get(1).map(|s| s.dimensions()).unwrap_or(&[]);
    let dims = match op {
        Operator::AddRows | Operator::SwiGluRows if a.len() == 2 && a == b => a.to_vec(),
        Operator::RmsNormRows { epsilon }
            if a.len() == 2 && b == [a[1]] && epsilon.is_finite() && epsilon > 0. =>
        {
            a.to_vec()
        }
        Operator::SplitHeads { heads, head_width } if heads > 0 && head_width > 0 => {
            let width = heads
                .checked_mul(head_width)
                .ok_or("split head width overflow")?;
            if a.len() == 1 && a[0] == width {
                vec![1, heads, head_width]
            } else if a.len() == 2 && a[1] == width {
                vec![a[0], heads, head_width]
            } else {
                return Err("split heads requires [H*D] or [T,H*D]");
            }
        }
        Operator::MergeHeads if a.len() == 3 && a[1] > 0 && a[2] > 0 => vec![
            a[0],
            a[1].checked_mul(a[2]).ok_or("merged head width overflow")?,
        ],
        Operator::CausalAttention { config } => {
            let v = inputs[2].dimensions();
            if a.len() != 3 || b.len() != 3 || v.len() != 3 {
                return Err("attention requires rank-three Q/K/V");
            }
            let output = TensorShape::new(&[a[0], a[1], v[2]])
                .map_err(|_| "attention result shape overflow")?;
            config
                .workspace_elements(inputs[0], inputs[1], inputs[2], &output)
                .map_err(|_| "invalid attention shapes, heads or positions")?;
            output.dimensions().to_vec()
        }
        Operator::CachedAttention {
            scale,
            context_length,
            layer: _,
        } => {
            let v = inputs[2].dimensions();
            if a.len() != 3 || b.len() != 3 || v.len() != 3 {
                return Err("cached attention requires rank-three Q/K/V");
            }
            if !scale.is_finite()
                || scale <= 0.
                || context_length == 0
                || a[0] > context_length as usize
            {
                return Err("invalid cached attention scale, context or token count");
            }
            if a[0] != b[0] || b[0] != v[0] {
                return Err("cached attention requires equal Q/K/V token counts");
            }
            if a[2] == 0
                || b[2] != a[2]
                || v[2] == 0
                || a[1] == 0
                || b[1] == 0
                || b[1] != v[1]
                || a[1] % b[1] != 0
            {
                return Err("invalid cached attention head or channel dimensions");
            }
            vec![a[0], a[1], v[2]]
        }
        Operator::Rope {
            config,
            start_position,
        } => {
            config
                .validate(
                    inputs[0],
                    RopePositions::Contiguous {
                        start: start_position,
                    },
                )
                .map_err(|_| "invalid RoPE shape or position range")?;
            a.to_vec()
        }
        Operator::CachedRope { config } => {
            config
                .validate(inputs[0], RopePositions::Contiguous { start: 0 })
                .map_err(|_| "invalid cached RoPE shape or context")?;
            a.to_vec()
        }
        Operator::Flatten => {
            let elements = a
                .iter()
                .try_fold(1usize, |n, &d| n.checked_mul(d))
                .ok_or("flatten element count overflow")?;
            vec![elements]
        }
        Operator::Gemm if a.len() == 2 && b.len() == 2 && a[1] == b[0] => vec![a[0], b[1]],
        Operator::Gemv if a.len() == 2 && b.len() == 1 && a[1] == b[0] => vec![a[0]],
        Operator::QuantizedGemv { weight } if a.len() == 1 => {
            let weight = weights
                .get(weight)
                .ok_or("packed weight index is out of range")?;
            if a[0] != weight.cols {
                return Err("packed GEMV input width mismatch");
            }
            vec![weight.rows]
        }
        Operator::QuantizedMatmul { weight } if a.len() == 2 => {
            let weight = weights
                .get(weight)
                .ok_or("packed weight index is out of range")?;
            if a[1] != weight.cols {
                return Err("packed matmul input width mismatch");
            }
            vec![a[0], weight.rows]
        }
        Operator::QuantizedEmbedding { weight, .. } => {
            let weight = weights
                .get(weight)
                .ok_or("packed weight index is out of range")?;
            let tokens = token_length.ok_or("quantized embedding needs a token input")?;
            vec![tokens, weight.cols]
        }
        Operator::Embedding { .. } if a.len() == 2 => {
            vec![token_length.expect("validated token input"), a[1]]
        }
        Operator::Scale { .. } | Operator::Silu | Operator::Softmax if a.len() == 1 => a.to_vec(),
        Operator::Add | Operator::Multiply | Operator::SwiGlu if a.len() == 1 && a == b => {
            a.to_vec()
        }
        Operator::Dot if a.len() == 1 && a == b => vec![],
        Operator::RmsNorm { epsilon }
            if a.len() == 1 && a == b && epsilon.is_finite() && epsilon > 0. =>
        {
            a.to_vec()
        }
        _ => return Err("incompatible ranks, dimensions or RMSNorm epsilon"),
    };
    TensorShape::new(&dims).map_err(|_| "result shape overflow")
}
