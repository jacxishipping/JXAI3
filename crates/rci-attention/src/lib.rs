//! Scalar causal MHA/GQA reference over FP32 [tokens, heads, channels] views.
//! Caller-owned row scratch bounds working storage; f64 arithmetic provides an
//! oracle for future optimized implementations. An optional bounded persistent
//! KV cache stores populated key/value rows for incremental decoding; attention
//! itself still reads caller-supplied views.
#![deny(unsafe_code)]

mod kv;
mod paged;
pub use kv::{KvCache, KvCacheConfig, KvCacheError};
pub use paged::{PagedKvCache, PagedKvCacheConfig};

use rci_tensor::{TensorMetadata, TensorShape, TensorView, TensorViewMut};

/// A layer view produced by a cache backend.
///
/// The flat cache returns a borrowed view; the paged cache materializes the
/// visible rows because blocks are not contiguous with each other.
#[derive(Debug)]
pub enum KvLayerView<'a> {
    Borrowed(TensorView<'a, f32>),
    Owned {
        metadata: TensorMetadata,
        data: Vec<f32>,
    },
}
impl KvLayerView<'_> {
    /// Build a contiguous view over the visible rows. Callers keep the returned
    /// value (and any owned bytes) alive for the duration of attention.
    pub fn as_view(&self) -> Result<TensorView<'_, f32>, KvCacheError> {
        match self {
            Self::Borrowed(view) => Ok(view.clone()),
            Self::Owned { metadata, data } => {
                TensorView::new(data, metadata.clone()).map_err(KvCacheError::from)
            }
        }
    }
    pub fn metadata(&self) -> Result<&TensorMetadata, KvCacheError> {
        match self {
            Self::Borrowed(view) => Ok(view.metadata()),
            Self::Owned { metadata, .. } => Ok(metadata),
        }
    }
}

/// Backend-independent cache operations needed by cached execution.
///
/// `keys_staged` and `values_staged` include the committed prefix plus the
/// calling layer's staged rows. Implementations must not advance `position`
/// until every layer has been staged and `commit` succeeds.
pub trait KvCacheAccess {
    fn config(&self) -> KvCacheConfig;
    fn position(&self) -> usize;
    fn has_staged(&self) -> bool;
    fn stage(
        &mut self,
        layer: usize,
        keys: &TensorView<'_, f32>,
        values: &TensorView<'_, f32>,
    ) -> Result<usize, KvCacheError>;
    fn commit(&mut self) -> Result<usize, KvCacheError>;
    fn abort_staged(&mut self);
    fn keys_staged(&self, layer: usize) -> Result<KvLayerView<'_>, KvCacheError>;
    fn values_staged(&self, layer: usize) -> Result<KvLayerView<'_>, KvCacheError>;
    /// Create an independent cache with the current committed prefix.
    ///
    /// Staged transactions are rejected. The flat backend copies prefix rows;
    /// the paged backend shares committed blocks and copies a shared partial
    /// block before a later write.
    fn fork_prefix(&self, max_bytes: u64) -> Result<Box<dyn KvCacheAccess>, KvCacheError>;
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AttentionError {
    InvalidConfig,
    InvalidShape,
    InvalidHeads,
    PositionOverflow,
    WorkspaceOverflow,
    NoVisibleKey {
        query: usize,
    },
    WorkspaceTooSmall {
        required: usize,
        actual: usize,
    },
    NonFiniteInput {
        operand: &'static str,
        index: [usize; 3],
    },
}
impl std::fmt::Display for AttentionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidConfig => write!(
                f,
                "attention scale must be finite and positive; context must be nonzero"
            ),
            Self::InvalidShape => write!(
                f,
                "attention requires Q[T,H,D], K[S,G,D], V[S,G,E], output[T,H,E], with positive D and E"
            ),
            Self::InvalidHeads => write!(
                f,
                "positive query heads must be divisible by positive KV heads"
            ),
            Self::WorkspaceOverflow => write!(f, "attention workspace byte count overflows"),
            Self::PositionOverflow => write!(f, "attention position range exceeds context"),
            Self::NoVisibleKey { query } => write!(f, "query {query} has no causally visible key"),
            Self::WorkspaceTooSmall { required, actual } => write!(
                f,
                "attention requires {required} f64 scratch elements, got {actual}"
            ),
            Self::NonFiniteInput { operand, index } => {
                write!(f, "attention {operand}{index:?} is nonfinite")
            }
        }
    }
}
impl std::error::Error for AttentionError {}

/// Contiguous absolute query/key position ranges. Visible keys satisfy
/// key_start + key_index <= query_start + query_index. No external mask is used.
#[derive(Debug, Clone, Copy)]
pub struct CausalConfig {
    scale: f32,
    query_start: u32,
    key_start: u32,
    context_length: u32,
}
impl CausalConfig {
    pub fn new(
        scale: f32,
        query_start: u32,
        key_start: u32,
        context_length: u32,
    ) -> Result<Self, AttentionError> {
        if !scale.is_finite() || scale <= 0. || context_length == 0 {
            return Err(AttentionError::InvalidConfig);
        }
        Ok(Self {
            scale,
            query_start,
            key_start,
            context_length,
        })
    }
    pub fn scale(&self) -> f32 {
        self.scale
    }
    pub fn query_start(&self) -> u32 {
        self.query_start
    }
    pub fn key_start(&self) -> u32 {
        self.key_start
    }
    pub fn context_length(&self) -> u32 {
        self.context_length
    }

    /// Validate shapes/positions without touching payloads. Returns required f64
    /// scratch elements (one per key, zero for empty queries).
    pub fn workspace_elements(
        &self,
        q: &TensorShape,
        k: &TensorShape,
        v: &TensorShape,
        out: &TensorShape,
    ) -> Result<usize, AttentionError> {
        let (q, k, v, o) = (
            q.dimensions(),
            k.dimensions(),
            v.dimensions(),
            out.dimensions(),
        );
        if q.len() != 3 || k.len() != 3 || v.len() != 3 || o.len() != 3 {
            return Err(AttentionError::InvalidShape);
        }
        if q[2] == 0
            || v[2] == 0
            || q[2] != k[2]
            || k[0] != v[0]
            || k[1] != v[1]
            || o != [q[0], q[1], v[2]]
        {
            return Err(AttentionError::InvalidShape);
        }
        if q[1] == 0 || k[1] == 0 || q[1] % k[1] != 0 {
            return Err(AttentionError::InvalidHeads);
        }
        range(self.query_start, q[0], self.context_length)?;
        range(self.key_start, k[0], self.context_length)?;
        if q[0] != 0 && (k[0] == 0 || self.query_start < self.key_start) {
            return Err(AttentionError::NoVisibleKey { query: 0 });
        }
        Ok(if q[0] == 0 { 0 } else { k[0] })
    }
}
fn range(start: u32, length: usize, context: u32) -> Result<(), AttentionError> {
    if start >= context {
        return Err(AttentionError::PositionOverflow);
    }
    if length != 0 {
        let last = u32::try_from(length - 1)
            .ok()
            .and_then(|offset| start.checked_add(offset))
            .ok_or(AttentionError::PositionOverflow)?;
        if last >= context {
            return Err(AttentionError::PositionOverflow);
        }
    }
    Ok(())
}
fn finite(input: &TensorView<'_, f32>, operand: &'static str) -> Result<(), AttentionError> {
    let d = input.metadata().shape().dimensions();
    if d.contains(&0) {
        return Ok(());
    }
    for t in 0..d[0] {
        for h in 0..d[1] {
            for c in 0..d[2] {
                let index = [t, h, c];
                if !input
                    .get(&index)
                    .expect("validated attention index")
                    .is_finite()
                {
                    return Err(AttentionError::NonFiniteInput { operand, index });
                }
            }
        }
    }
    Ok(())
}

/// Overwrite causal attention output. Head h reads KV head h/(H/G).
/// Shape/position/scratch and *all* input values (including masked future keys)
/// are validated before output or scratch writes. Scratch beyond the required
/// prefix is preserved. No allocation, dropout, padding mask or in-place output.
/// Scores use increasing-channel f64 dot sums and max-subtracted exponentials;
/// weighted values use increasing-key f64 sums, then round once to f32.
pub fn causal(
    q: &TensorView<'_, f32>,
    k: &TensorView<'_, f32>,
    v: &TensorView<'_, f32>,
    config: CausalConfig,
    workspace: &mut [f64],
    out: &mut TensorViewMut<'_, f32>,
) -> Result<(), AttentionError> {
    validate(q, k, v, config, workspace.len(), out.metadata().shape())?;
    let qd = q.metadata().shape().dimensions();
    let kd = k.metadata().shape().dimensions();
    let vd = v.metadata().shape().dimensions();
    let group = qd[1] / kd[1];
    for t in 0..qd[0] {
        let position = u64::from(config.query_start) + t as u64;
        let visible = usize::try_from(position - u64::from(config.key_start) + 1)
            .unwrap_or(usize::MAX)
            .min(kd[0]);
        for h in 0..qd[1] {
            let kv = h / group;
            let mut maximum = f64::NEG_INFINITY;
            for (s, score) in workspace[..visible].iter_mut().enumerate() {
                let mut dot = 0.;
                for c in 0..qd[2] {
                    dot += f64::from(*q.get(&[t, h, c]).unwrap())
                        * f64::from(*k.get(&[s, kv, c]).unwrap());
                }
                *score = dot * f64::from(config.scale);
                maximum = maximum.max(*score);
            }
            let mut denominator = 0.;
            for score in &mut workspace[..visible] {
                *score = (*score - maximum).exp();
                denominator += *score;
            }
            for c in 0..vd[2] {
                let mut sum = 0.;
                for (s, &weight) in workspace[..visible].iter().enumerate() {
                    sum += weight * f64::from(*v.get(&[s, kv, c]).unwrap());
                }
                *out.get_mut(&[t, h, c]).unwrap() = (sum / denominator) as f32;
            }
        }
    }
    Ok(())
}

/// Check a request without modifying output or scratch. Returns required f64
/// scratch elements; shared by direct execution and kernel selection previews.
pub fn validate(
    q: &TensorView<'_, f32>,
    k: &TensorView<'_, f32>,
    v: &TensorView<'_, f32>,
    config: CausalConfig,
    workspace_len: usize,
    output_shape: &TensorShape,
) -> Result<usize, AttentionError> {
    let required = config.workspace_elements(
        q.metadata().shape(),
        k.metadata().shape(),
        v.metadata().shape(),
        output_shape,
    )?;
    if workspace_len < required {
        return Err(AttentionError::WorkspaceTooSmall {
            required,
            actual: workspace_len,
        });
    }
    finite(q, "q")?;
    finite(k, "k")?;
    finite(v, "v")?;
    Ok(required)
}
