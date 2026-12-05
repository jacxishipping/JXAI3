//! Bounded persistent key/value storage for incremental decoder attention.
//!
//! The cache owns one contiguous `[max_context, kv_heads, head_dim]` buffer per
//! layer for keys and values. Callers append a chunk of equally-sized rows to
//! every layer atomically; the current length only advances after all layers
//! pass validation and are written. Views expose exactly the populated prefix,
//! which can be passed directly to [`crate::causal`]. No allocation, model
//! weights, tokenizer state or generation policy is owned here.

use rci_tensor::{DType, OwnedTensor, TensorError, TensorMetadata, TensorShape, TensorView};

use crate::{KvCacheAccess, KvLayerView};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvCacheConfig {
    max_context: usize,
    kv_heads: usize,
    head_dim: usize,
    layers: usize,
}

impl KvCacheConfig {
    /// Every dimension must be nonzero and the cache byte count must be
    /// representable. Positions are bounded to `max_context`.
    pub fn new(
        max_context: usize,
        kv_heads: usize,
        head_dim: usize,
        layers: usize,
    ) -> Result<Self, KvCacheError> {
        if max_context == 0 || kv_heads == 0 || head_dim == 0 || layers == 0 {
            return Err(KvCacheError::InvalidConfig);
        }
        let config = Self {
            max_context,
            kv_heads,
            head_dim,
            layers,
        };
        config.checked_elements()?;
        Ok(config)
    }
    pub fn max_context(&self) -> usize {
        self.max_context
    }
    pub fn kv_heads(&self) -> usize {
        self.kv_heads
    }
    pub fn head_dim(&self) -> usize {
        self.head_dim
    }
    pub fn layers(&self) -> usize {
        self.layers
    }
    /// Elements in one populated layer row: `kv_heads * head_dim`.
    pub fn row_elements(&self) -> usize {
        self.kv_heads * self.head_dim
    }
    /// Total f32 elements for all key and value buffers.
    pub fn checked_elements(&self) -> Result<usize, KvCacheError> {
        self.max_context
            .checked_mul(self.kv_heads)
            .and_then(|n| n.checked_mul(self.head_dim))
            .and_then(|n| n.checked_mul(self.layers))
            .and_then(|n| n.checked_mul(2))
            .ok_or(KvCacheError::ArithmeticOverflow)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KvCacheError {
    InvalidConfig,
    InvalidLayer {
        layer: usize,
        layers: usize,
    },
    InvalidShape {
        layer: usize,
    },
    LayerCount {
        expected: usize,
        actual: usize,
    },
    RowCountMismatch {
        layer: usize,
        expected: usize,
        actual: usize,
    },
    CapacityExceeded {
        requested: usize,
        capacity: usize,
    },
    ByteLimit {
        required: u64,
        limit: u64,
    },
    StagingInProgress,
    DuplicateStage {
        layer: usize,
    },
    IncompleteStage {
        expected: usize,
        staged: usize,
    },
    RewindBeyondPosition {
        requested: usize,
        position: usize,
    },
    ArithmeticOverflow,
    Tensor(TensorError),
}

impl std::fmt::Display for KvCacheError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidConfig => {
                write!(f, "KV cache dimensions must be nonzero and representable")
            }
            Self::InvalidLayer { layer, layers } => {
                write!(
                    f,
                    "KV cache layer {layer} is out of range for {layers} layers"
                )
            }
            Self::InvalidShape { layer } => write!(
                f,
                "KV cache layer {layer} requires [rows, kv_heads, head_dim] F32 views"
            ),
            Self::LayerCount { expected, actual } => write!(
                f,
                "KV cache append requires {expected} per-layer views, got {actual}"
            ),
            Self::RowCountMismatch {
                layer,
                expected,
                actual,
            } => write!(
                f,
                "KV cache layer {layer} has {actual} rows; expected {expected}"
            ),
            Self::CapacityExceeded {
                requested,
                capacity,
            } => write!(
                f,
                "KV cache append would reach {requested} rows beyond capacity {capacity}"
            ),
            Self::ByteLimit { required, limit } => write!(
                f,
                "KV cache requires {required} bytes, exceeding limit {limit}"
            ),
            Self::StagingInProgress => {
                write!(
                    f,
                    "KV cache has staged rows; commit or abort before appending"
                )
            }
            Self::DuplicateStage { layer } => {
                write!(f, "KV cache layer {layer} was already staged")
            }
            Self::IncompleteStage { expected, staged } => write!(
                f,
                "KV cache commit requires {expected} staged layers, found {staged}"
            ),
            Self::RewindBeyondPosition {
                requested,
                position,
            } => write!(
                f,
                "KV cache cannot rewind to {requested}; committed position is {position}"
            ),
            Self::ArithmeticOverflow => write!(f, "KV cache element or byte count overflows"),
            Self::Tensor(e) => write!(f, "KV cache tensor: {e}"),
        }
    }
}
impl std::error::Error for KvCacheError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Tensor(e) => Some(e),
            _ => None,
        }
    }
}
impl From<TensorError> for KvCacheError {
    fn from(e: TensorError) -> Self {
        Self::Tensor(e)
    }
}

/// Session-owned persistent cache. All layers share one absolute position cursor.
/// A failed append leaves the cursor and all prior rows unchanged.
#[derive(Debug)]
pub struct KvCache {
    config: KvCacheConfig,
    keys: Vec<OwnedTensor<f32>>,
    values: Vec<OwnedTensor<f32>>,
    length: usize,
    retained_bytes: u64,
    pending_rows: Option<usize>,
    staged: Vec<bool>,
}

impl KvCache {
    /// Allocate zeroed key and value buffers, charging retained Vec capacity
    /// against `max_bytes`. `max_bytes` bounds each buffer allocation; the
    /// aggregate is checked against the same limit before allocating.
    pub fn new(config: KvCacheConfig, max_bytes: u64) -> Result<Self, KvCacheError> {
        let elements = config.checked_elements()?;
        let bytes = elements
            .checked_mul(std::mem::size_of::<f32>())
            .and_then(|n| u64::try_from(n).ok())
            .ok_or(KvCacheError::ArithmeticOverflow)?;
        if bytes > max_bytes {
            return Err(KvCacheError::ByteLimit {
                required: bytes,
                limit: max_bytes,
            });
        }
        let shape = TensorShape::new(&[config.max_context, config.kv_heads, config.head_dim])?;
        let mut keys = Vec::new();
        let mut values = Vec::new();
        let mut staged = Vec::new();
        keys.try_reserve_exact(config.layers)
            .map_err(|_| TensorError::AllocationFailed)?;
        values
            .try_reserve_exact(config.layers)
            .map_err(|_| TensorError::AllocationFailed)?;
        staged
            .try_reserve_exact(config.layers)
            .map_err(|_| TensorError::AllocationFailed)?;
        staged.resize(config.layers, false);
        let mut retained_bytes: u64 = 0;
        for _ in 0..config.layers {
            let key = OwnedTensor::filled(shape.clone(), 0f32, max_bytes)?;
            let value = OwnedTensor::filled(shape.clone(), 0f32, max_bytes)?;
            retained_bytes = retained_bytes
                .checked_add(key.allocation_bytes())
                .and_then(|n| n.checked_add(value.allocation_bytes()))
                .ok_or(KvCacheError::ArithmeticOverflow)?;
            keys.push(key);
            values.push(value);
        }
        if retained_bytes > max_bytes {
            return Err(KvCacheError::ByteLimit {
                required: retained_bytes,
                limit: max_bytes,
            });
        }
        Ok(Self {
            config,
            keys,
            values,
            length: 0,
            retained_bytes,
            pending_rows: None,
            staged,
        })
    }
    pub fn config(&self) -> KvCacheConfig {
        self.config
    }
    /// Absolute position of the first not-yet-written row. Also the number of
    /// populated rows visible to attention.
    pub fn position(&self) -> usize {
        self.length
    }
    pub fn is_empty(&self) -> bool {
        self.length == 0
    }
    /// Bytes in the populated prefix across all key and value layers.
    pub fn used_bytes(&self) -> u64 {
        let elements = u64::try_from(self.length)
            .ok()
            .and_then(|rows| rows.checked_mul(u64::try_from(self.config.row_elements()).ok()?))
            .and_then(|n| n.checked_mul(u64::try_from(self.config.layers).ok()?))
            .and_then(|n| n.checked_mul(2))
            .and_then(|n| n.checked_mul(u64::try_from(std::mem::size_of::<f32>()).ok()?));
        elements.unwrap_or(u64::MAX)
    }
    /// Retained Vec capacity of all buffers, excluding metadata and allocator
    /// overhead.
    pub fn retained_bytes(&self) -> u64 {
        self.retained_bytes
    }
    /// Copy the committed prefix into a new full-context cache.
    ///
    /// Staged rows are rejected. The new cache retains its own buffers and can
    /// diverge without changing this cache.
    pub fn fork_prefix(&self, max_bytes: u64) -> Result<Self, KvCacheError> {
        if self.has_staged() {
            return Err(KvCacheError::StagingInProgress);
        }
        let mut fork = Self::new(self.config, max_bytes)?;
        if self.length == 0 {
            return Ok(fork);
        }
        let mut keys = Vec::new();
        let mut values = Vec::new();
        keys.try_reserve_exact(self.config.layers)
            .map_err(|_| TensorError::AllocationFailed)?;
        values
            .try_reserve_exact(self.config.layers)
            .map_err(|_| TensorError::AllocationFailed)?;
        for layer in 0..self.config.layers {
            keys.push(self.layer_keys(layer)?);
            values.push(self.layer_values(layer)?);
        }
        fork.append(&keys, &values)?;
        Ok(fork)
    }
    /// Append `rows` to every layer. All views must be `[rows, kv_heads,
    /// head_dim]` F32. Validation covers every layer before any row is written,
    /// so failure cannot leave the cursor partially advanced. Empty appends are
    /// accepted and leave the position unchanged.
    pub fn append(
        &mut self,
        keys: &[TensorView<'_, f32>],
        values: &[TensorView<'_, f32>],
    ) -> Result<usize, KvCacheError> {
        if self.has_staged() {
            return Err(KvCacheError::StagingInProgress);
        }
        if keys.len() != self.config.layers {
            return Err(KvCacheError::LayerCount {
                expected: self.config.layers,
                actual: keys.len(),
            });
        }
        if values.len() != self.config.layers {
            return Err(KvCacheError::LayerCount {
                expected: self.config.layers,
                actual: values.len(),
            });
        }
        let rows = shape_rows(keys, 0, &self.config)?;
        let value_rows = shape_rows(values, 0, &self.config)?;
        if value_rows != rows {
            return Err(KvCacheError::RowCountMismatch {
                layer: 0,
                expected: rows,
                actual: value_rows,
            });
        }
        for layer in 1..self.config.layers {
            let key_rows = shape_rows(keys, layer, &self.config)?;
            let value_rows = shape_rows(values, layer, &self.config)?;
            if key_rows != rows {
                return Err(KvCacheError::RowCountMismatch {
                    layer,
                    expected: rows,
                    actual: key_rows,
                });
            }
            if value_rows != rows {
                return Err(KvCacheError::RowCountMismatch {
                    layer,
                    expected: rows,
                    actual: value_rows,
                });
            }
        }
        let requested = self
            .length
            .checked_add(rows)
            .ok_or(KvCacheError::CapacityExceeded {
                requested: usize::MAX,
                capacity: self.config.max_context,
            })?;
        if requested > self.config.max_context {
            return Err(KvCacheError::CapacityExceeded {
                requested,
                capacity: self.config.max_context,
            });
        }
        if rows != 0 {
            let start = self.length;
            for layer in 0..self.config.layers {
                copy_into(
                    self.keys[layer].as_mut_slice(),
                    start,
                    &self.config,
                    &keys[layer],
                );
                copy_into(
                    self.values[layer].as_mut_slice(),
                    start,
                    &self.config,
                    &values[layer],
                );
            }
            self.length = requested;
        }
        Ok(self.length)
    }
    /// True while a transaction has staged at least one layer but not committed.
    pub fn has_staged(&self) -> bool {
        self.pending_rows.is_some()
    }
    /// Rows staged for the next commit; zero when no transaction is active.
    pub fn staged_rows(&self) -> usize {
        self.pending_rows.unwrap_or(0)
    }
    /// Stage `rows` for one layer without advancing the shared position. Every
    /// layer must be staged with the same row count before [`Self::commit`].
    /// Staged rows are written beyond the committed cursor and become invisible
    /// again after [`Self::abort_staged`]. Validation covers both views and the
    /// layer's duplicate state before any write, so a failed stage changes
    /// neither the cursor nor the staged flags.
    pub fn stage(
        &mut self,
        layer: usize,
        keys: &TensorView<'_, f32>,
        values: &TensorView<'_, f32>,
    ) -> Result<usize, KvCacheError> {
        if layer >= self.config.layers {
            return Err(KvCacheError::InvalidLayer {
                layer,
                layers: self.config.layers,
            });
        }
        if self.staged[layer] {
            return Err(KvCacheError::DuplicateStage { layer });
        }
        let key_rows = view_rows(keys, layer, &self.config)?;
        let value_rows = view_rows(values, layer, &self.config)?;
        if key_rows != value_rows {
            return Err(KvCacheError::RowCountMismatch {
                layer,
                expected: key_rows,
                actual: value_rows,
            });
        }
        if let Some(rows) = self.pending_rows {
            if rows != key_rows {
                return Err(KvCacheError::RowCountMismatch {
                    layer,
                    expected: rows,
                    actual: key_rows,
                });
            }
        }
        let requested =
            self.length
                .checked_add(key_rows)
                .ok_or(KvCacheError::CapacityExceeded {
                    requested: usize::MAX,
                    capacity: self.config.max_context,
                })?;
        if requested > self.config.max_context {
            return Err(KvCacheError::CapacityExceeded {
                requested,
                capacity: self.config.max_context,
            });
        }
        if key_rows != 0 {
            let start = self.length;
            copy_into(self.keys[layer].as_mut_slice(), start, &self.config, keys);
            copy_into(
                self.values[layer].as_mut_slice(),
                start,
                &self.config,
                values,
            );
        }
        self.pending_rows = Some(key_rows);
        self.staged[layer] = true;
        Ok(key_rows)
    }
    /// Advance the shared cursor once every layer has been staged. Returns the
    /// new committed position. Failure leaves the transaction and cursor intact.
    pub fn commit(&mut self) -> Result<usize, KvCacheError> {
        let rows = self.pending_rows.ok_or(KvCacheError::IncompleteStage {
            expected: self.config.layers,
            staged: 0,
        })?;
        let staged = self.staged.iter().filter(|&&flag| flag).count();
        if staged != self.config.layers {
            return Err(KvCacheError::IncompleteStage {
                expected: self.config.layers,
                staged,
            });
        }
        let requested = self
            .length
            .checked_add(rows)
            .ok_or(KvCacheError::CapacityExceeded {
                requested: usize::MAX,
                capacity: self.config.max_context,
            })?;
        if requested > self.config.max_context {
            return Err(KvCacheError::CapacityExceeded {
                requested,
                capacity: self.config.max_context,
            });
        }
        self.length = requested;
        self.abort_staged();
        Ok(self.length)
    }
    /// Discard every staged layer and keep the committed prefix unchanged.
    pub fn abort_staged(&mut self) {
        self.pending_rows = None;
        self.staged.fill(false);
    }
    /// Populated key rows `[position, kv_heads, head_dim]` for one layer.
    pub fn layer_keys(&self, layer: usize) -> Result<TensorView<'_, f32>, KvCacheError> {
        self.layer_view(&self.keys, layer)
    }
    /// Populated value rows `[position, kv_heads, head_dim]` for one layer.
    pub fn layer_values(&self, layer: usize) -> Result<TensorView<'_, f32>, KvCacheError> {
        self.layer_view(&self.values, layer)
    }
    /// Key rows visible to a staged layer: the committed prefix plus that
    /// layer's staged rows. Layers without staged rows expose the prefix only.
    pub fn layer_keys_staged(&self, layer: usize) -> Result<TensorView<'_, f32>, KvCacheError> {
        self.layer_view_at(&self.keys, layer, self.visible_rows(layer))
    }
    /// Value rows visible to a staged layer, with the same rules as
    /// [`Self::layer_keys_staged`].
    pub fn layer_values_staged(&self, layer: usize) -> Result<TensorView<'_, f32>, KvCacheError> {
        self.layer_view_at(&self.values, layer, self.visible_rows(layer))
    }
    fn visible_rows(&self, layer: usize) -> usize {
        match self.staged.get(layer) {
            Some(true) => self.length + self.pending_rows.unwrap_or(0),
            _ => self.length,
        }
    }
    fn layer_view<'a>(
        &'a self,
        buffers: &'a [OwnedTensor<f32>],
        layer: usize,
    ) -> Result<TensorView<'a, f32>, KvCacheError> {
        self.layer_view_at(buffers, layer, self.length)
    }
    fn layer_view_at<'a>(
        &'a self,
        buffers: &'a [OwnedTensor<f32>],
        layer: usize,
        rows: usize,
    ) -> Result<TensorView<'a, f32>, KvCacheError> {
        let buffer = buffers.get(layer).ok_or(KvCacheError::InvalidLayer {
            layer,
            layers: self.config.layers,
        })?;
        let shape = TensorShape::new(&[rows, self.config.kv_heads, self.config.head_dim])?;
        let elements = shape.elements();
        TensorView::new(
            &buffer.as_slice()[..elements],
            TensorMetadata::contiguous(DType::F32, shape)?,
        )
        .map_err(KvCacheError::from)
    }
    /// Move the cursor back to an earlier committed position.
    ///
    /// `position` must not exceed the current [`Self::position`]. Rewinding
    /// discards the logical suffix while retaining buffer capacity; those stale
    /// bytes are never exposed or read as attention keys and can be overwritten
    /// by later appends. A staged transaction is rejected rather than committed
    /// or silently discarded. Rewinding to zero is equivalent to [`Self::reset`]
    /// but reports an out-of-range value instead of accepting any input.
    pub fn rewind(&mut self, position: usize) -> Result<(), KvCacheError> {
        if self.has_staged() {
            return Err(KvCacheError::StagingInProgress);
        }
        if position > self.length {
            return Err(KvCacheError::RewindBeyondPosition {
                requested: position,
                position: self.length,
            });
        }
        self.length = position;
        Ok(())
    }
    /// Release all populated rows while retaining buffer capacity. Stale bytes
    /// beyond the new position are never exposed or read as attention keys.
    pub fn reset(&mut self) {
        self.length = 0;
        self.abort_staged();
    }
}

fn shape_rows(
    views: &[TensorView<'_, f32>],
    layer: usize,
    config: &KvCacheConfig,
) -> Result<usize, KvCacheError> {
    view_rows(&views[layer], layer, config)
}

pub(crate) fn view_rows(
    view: &TensorView<'_, f32>,
    layer: usize,
    config: &KvCacheConfig,
) -> Result<usize, KvCacheError> {
    let dimensions = view.metadata().shape().dimensions();
    if view.metadata().dtype() != DType::F32
        || dimensions.len() != 3
        || dimensions[1] != config.kv_heads
        || dimensions[2] != config.head_dim
    {
        return Err(KvCacheError::InvalidShape { layer });
    }
    Ok(dimensions[0])
}

fn copy_into(
    destination: &mut [f32],
    start: usize,
    config: &KvCacheConfig,
    source: &TensorView<'_, f32>,
) {
    let kv_heads = config.kv_heads;
    let head_dim = config.head_dim;
    let rows = source.metadata().shape().dimensions()[0];
    for row in 0..rows {
        for head in 0..kv_heads {
            for channel in 0..head_dim {
                let value = *source
                    .get(&[row, head, channel])
                    .expect("validated KV source index");
                let offset = (((start + row) * kv_heads + head) * head_dim) + channel;
                destination[offset] = value;
            }
        }
    }
}

impl KvCacheAccess for KvCache {
    fn config(&self) -> KvCacheConfig {
        self.config
    }
    fn position(&self) -> usize {
        self.position()
    }
    fn has_staged(&self) -> bool {
        self.has_staged()
    }
    fn stage(
        &mut self,
        layer: usize,
        keys: &TensorView<'_, f32>,
        values: &TensorView<'_, f32>,
    ) -> Result<usize, KvCacheError> {
        self.stage(layer, keys, values)
    }
    fn commit(&mut self) -> Result<usize, KvCacheError> {
        self.commit()
    }
    fn abort_staged(&mut self) {
        self.abort_staged();
    }
    fn keys_staged(&self, layer: usize) -> Result<KvLayerView<'_>, KvCacheError> {
        self.layer_keys_staged(layer).map(KvLayerView::Borrowed)
    }
    fn values_staged(&self, layer: usize) -> Result<KvLayerView<'_>, KvCacheError> {
        self.layer_values_staged(layer).map(KvLayerView::Borrowed)
    }
    fn fork_prefix(&self, max_bytes: u64) -> Result<Box<dyn KvCacheAccess>, KvCacheError> {
        KvCache::fork_prefix(self, max_bytes).map(|cache| Box::new(cache) as Box<dyn KvCacheAccess>)
    }
}
