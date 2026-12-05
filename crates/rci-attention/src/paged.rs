//! Lazily allocated block storage for incremental decoder key/value state.
//!
//! Each block stores `block_size` positions for every layer's keys and values.
//! Logical rows map through a block table, so capacity is committed on demand
//! rather than reserved for the whole context. Committed blocks can be forked
//! into another cache for prefix reuse; appending into a shared partial block
//! copies that block before writing. It does not evict populated blocks.

use rci_tensor::{OwnedTensor, TensorError, TensorShape, TensorView};
use std::sync::Arc;

use crate::{KvCacheAccess, KvCacheError, KvLayerView, kv::view_rows};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PagedKvCacheConfig {
    max_context: usize,
    block_size: usize,
    kv_heads: usize,
    head_dim: usize,
    layers: usize,
}

impl PagedKvCacheConfig {
    pub fn new(
        max_context: usize,
        block_size: usize,
        kv_heads: usize,
        head_dim: usize,
        layers: usize,
    ) -> Result<Self, KvCacheError> {
        if max_context == 0 || block_size == 0 || kv_heads == 0 || head_dim == 0 || layers == 0 {
            return Err(KvCacheError::InvalidConfig);
        }
        let config = Self {
            max_context,
            block_size,
            kv_heads,
            head_dim,
            layers,
        };
        config.max_blocks()?;
        config.block_bytes()?;
        Ok(config)
    }
    pub fn max_context(&self) -> usize {
        self.max_context
    }
    pub fn block_size(&self) -> usize {
        self.block_size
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
    pub fn row_elements(&self) -> usize {
        self.kv_heads * self.head_dim
    }
    /// Maximum number of logical blocks needed to cover `max_context`.
    pub fn max_blocks(&self) -> Result<usize, KvCacheError> {
        self.max_context
            .checked_add(self.block_size - 1)
            .map(|n| n / self.block_size)
            .ok_or(KvCacheError::ArithmeticOverflow)
    }
    /// Bytes retained by one fully allocated block across both buffers.
    pub fn block_bytes(&self) -> Result<u64, KvCacheError> {
        self.block_size
            .checked_mul(self.row_elements())
            .and_then(|n| n.checked_mul(self.layers))
            .and_then(|n| n.checked_mul(2))
            .and_then(|n| n.checked_mul(std::mem::size_of::<f32>()))
            .and_then(|n| u64::try_from(n).ok())
            .ok_or(KvCacheError::ArithmeticOverflow)
    }
}

#[derive(Debug)]
struct Block {
    keys: Vec<OwnedTensor<f32>>,
    values: Vec<OwnedTensor<f32>>,
}
impl Block {
    fn deep_clone(&self, max_bytes: u64) -> Result<Self, KvCacheError> {
        let mut keys = Vec::new();
        let mut values = Vec::new();
        keys.try_reserve_exact(self.keys.len())
            .map_err(|_| TensorError::AllocationFailed)?;
        values
            .try_reserve_exact(self.values.len())
            .map_err(|_| TensorError::AllocationFailed)?;
        for tensor in &self.keys {
            keys.push(OwnedTensor::from_vec(
                tensor.metadata().shape().clone(),
                tensor.as_slice().to_vec(),
                max_bytes,
            )?);
        }
        for tensor in &self.values {
            values.push(OwnedTensor::from_vec(
                tensor.metadata().shape().clone(),
                tensor.as_slice().to_vec(),
                max_bytes,
            )?);
        }
        Ok(Self { keys, values })
    }
}

/// Block table over lazily allocated key/value blocks.
///
/// `fork_prefix` clones the table with shared block references. The first
/// append into a shared partially filled block copies that block, so forks can
/// diverge without changing each other's rows.
#[derive(Debug)]
pub struct PagedKvCache {
    config: PagedKvCacheConfig,
    blocks: Vec<Option<Arc<Block>>>,
    free: Vec<usize>,
    table: Vec<usize>,
    length: usize,
    retained_bytes: u64,
    max_bytes: u64,
    pending_rows: Option<usize>,
    staged: Vec<bool>,
}

impl PagedKvCache {
    /// Validate the configuration and retained-byte ceiling. No blocks are
    /// allocated until [`Self::append`] needs them.
    pub fn new(config: PagedKvCacheConfig, max_bytes: u64) -> Result<Self, KvCacheError> {
        let block_bytes = config.block_bytes()?;
        if block_bytes > max_bytes {
            return Err(KvCacheError::ByteLimit {
                required: block_bytes,
                limit: max_bytes,
            });
        }
        Ok(Self {
            config,
            blocks: Vec::new(),
            free: Vec::new(),
            table: Vec::new(),
            length: 0,
            retained_bytes: 0,
            max_bytes,
            pending_rows: None,
            staged: Vec::new(),
        })
    }
    pub fn config(&self) -> PagedKvCacheConfig {
        self.config
    }
    pub fn position(&self) -> usize {
        self.length
    }
    pub fn is_empty(&self) -> bool {
        self.length == 0
    }
    pub fn block_table(&self) -> &[usize] {
        &self.table
    }
    pub fn allocated_blocks(&self) -> usize {
        self.blocks.iter().filter(|block| block.is_some()).count()
    }
    pub fn used_bytes(&self) -> u64 {
        u64::try_from(self.length)
            .ok()
            .and_then(|rows| rows.checked_mul(u64::try_from(self.config.row_elements()).ok()?))
            .and_then(|n| n.checked_mul(u64::try_from(self.config.layers).ok()?))
            .and_then(|n| n.checked_mul(2))
            .and_then(|n| n.checked_mul(u64::try_from(std::mem::size_of::<f32>()).ok()?))
            .unwrap_or(u64::MAX)
    }
    pub fn retained_bytes(&self) -> u64 {
        self.retained_bytes
    }
    /// Number of blocks whose storage is currently referenced by another cache.
    pub fn shared_blocks(&self) -> usize {
        self.blocks
            .iter()
            .flatten()
            .filter(|block| Arc::strong_count(block) > 1)
            .count()
    }
    /// Fork the committed prefix into a new cache with shared blocks.
    ///
    /// The fork starts at the same position and block table but owns an
    /// independent cursor and table. Staged rows are rejected. Shared blocks
    /// count fully against both caches' `retained_bytes`; a later write into a
    /// shared partial block copies it first.
    pub fn fork_prefix(&self, max_bytes: u64) -> Result<Self, KvCacheError> {
        if self.has_staged() {
            return Err(KvCacheError::StagingInProgress);
        }
        let block_bytes = self.config.block_bytes()?;
        if block_bytes > max_bytes {
            return Err(KvCacheError::ByteLimit {
                required: block_bytes,
                limit: max_bytes,
            });
        }
        if self.retained_bytes > max_bytes {
            return Err(KvCacheError::ByteLimit {
                required: self.retained_bytes,
                limit: max_bytes,
            });
        }
        Ok(Self {
            config: self.config,
            blocks: self.blocks.clone(),
            free: self.free.clone(),
            table: self.table.clone(),
            length: self.length,
            retained_bytes: self.retained_bytes,
            max_bytes,
            pending_rows: None,
            staged: Vec::new(),
        })
    }
    /// Append equal row counts to every layer. All views are validated before
    /// any block is allocated or row is written, so a rejected append leaves
    /// the table, cursor and retained bytes unchanged.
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
        let rows = view_rows(&keys[0], 0, &self.config_as_flat())?;
        let value_rows = view_rows(&values[0], 0, &self.config_as_flat())?;
        if value_rows != rows {
            return Err(KvCacheError::RowCountMismatch {
                layer: 0,
                expected: rows,
                actual: value_rows,
            });
        }
        for layer in 1..self.config.layers {
            let key_rows = view_rows(&keys[layer], layer, &self.config_as_flat())?;
            let value_rows = view_rows(&values[layer], layer, &self.config_as_flat())?;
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
        let needed = requested.div_ceil(self.config.block_size);
        let original_blocks = self.table.len();
        self.reserve_blocks(needed)?;
        if rows != 0 {
            let start = self.length;
            if let Err(error) = self.ensure_unique_range(start, rows) {
                self.truncate_blocks(original_blocks);
                return Err(error);
            }
            for layer in 0..self.config.layers {
                copy_layer_rows(self, layer, start, rows, &keys[layer], &values[layer]);
            }
            self.length = requested;
        }
        Ok(self.length)
    }
    /// True while a staged transaction has started and not committed.
    pub fn has_staged(&self) -> bool {
        self.pending_rows.is_some()
    }
    /// Rows staged for the next commit; zero when no transaction is active.
    pub fn staged_rows(&self) -> usize {
        self.pending_rows.unwrap_or(0)
    }
    /// Stage one layer without advancing the cursor. Every layer must be staged
    /// with the same row count before [`Self::commit`].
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
        if self.staged.get(layer).copied().unwrap_or(false) {
            return Err(KvCacheError::DuplicateStage { layer });
        }
        let flat = self.config_as_flat();
        let key_rows = view_rows(keys, layer, &flat)?;
        let value_rows = view_rows(values, layer, &flat)?;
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
            let needed = requested.div_ceil(self.config.block_size);
            let original_blocks = self.table.len();
            self.reserve_blocks(needed)?;
            if let Err(error) = self.ensure_unique_range(self.length, key_rows) {
                self.truncate_blocks(original_blocks);
                return Err(error);
            }
            copy_layer_rows(self, layer, self.length, key_rows, keys, values);
        }
        self.pending_rows = Some(key_rows);
        if self.staged.len() < self.config.layers {
            self.staged.resize(self.config.layers, false);
        }
        self.staged[layer] = true;
        Ok(key_rows)
    }
    /// Advance the cursor once every layer has been staged.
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
    /// Discard staged layers while keeping the committed prefix.
    pub fn abort_staged(&mut self) {
        self.pending_rows = None;
        self.staged.fill(false);
    }
    fn visible_rows(&self, layer: usize) -> usize {
        match self.staged.get(layer) {
            Some(true) => self.length + self.pending_rows.unwrap_or(0),
            _ => self.length,
        }
    }
    fn layer_staged(&self, layer: usize, keys: bool) -> Result<KvLayerView<'_>, KvCacheError> {
        let rows = self.visible_rows(layer);
        let data = self.materialize(layer, rows, keys)?;
        let metadata = rci_tensor::TensorMetadata::contiguous(
            rci_tensor::DType::F32,
            rci_tensor::TensorShape::new(&[rows, self.config.kv_heads, self.config.head_dim])?,
        )?;
        Ok(KvLayerView::Owned { metadata, data })
    }
    /// Flat `[position, kv_heads, head_dim]` key copy for one layer.
    pub fn materialize_layer_keys(&self, layer: usize) -> Result<Vec<f32>, KvCacheError> {
        self.materialize(layer, self.length, true)
    }
    /// Flat `[position, kv_heads, head_dim]` value copy for one layer.
    pub fn materialize_layer_values(&self, layer: usize) -> Result<Vec<f32>, KvCacheError> {
        self.materialize(layer, self.length, false)
    }
    /// Move the cursor back, releasing whole blocks that no longer contain
    /// visible rows. A partially used block is retained and overwritten by
    /// later appends.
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
        let keep = position.div_ceil(self.config.block_size);
        while self.table.len() > keep {
            if let Some(id) = self.table.pop() {
                self.release_block(id);
            }
        }
        self.length = position;
        Ok(())
    }
    /// Release every allocated block and reset the cursor.
    pub fn reset(&mut self) {
        while let Some(id) = self.table.pop() {
            self.release_block(id);
        }
        self.length = 0;
        self.abort_staged();
    }
    fn config_as_flat(&self) -> crate::KvCacheConfig {
        crate::KvCacheConfig::new(
            self.config.max_context,
            self.config.kv_heads,
            self.config.head_dim,
            self.config.layers,
        )
        .expect("paged configuration was validated")
    }
    fn reserve_blocks(&mut self, needed: usize) -> Result<(), KvCacheError> {
        let original_len = self.table.len();
        let block_bytes = self.config.block_bytes()?;
        while self.table.len() < needed {
            let id = match self.allocate_block() {
                Ok(id) => id,
                Err(error) => {
                    self.truncate_blocks(original_len);
                    return Err(error);
                }
            };
            self.table.push(id);
            let Some(retained) = self.retained_bytes.checked_add(block_bytes) else {
                self.truncate_blocks(original_len);
                return Err(KvCacheError::ArithmeticOverflow);
            };
            self.retained_bytes = retained;
        }
        Ok(())
    }
    fn truncate_blocks(&mut self, len: usize) {
        while self.table.len() > len {
            if let Some(id) = self.table.pop() {
                self.release_block(id);
            }
        }
    }
    fn ensure_unique_range(&mut self, start: usize, rows: usize) -> Result<(), KvCacheError> {
        if rows == 0 {
            return Ok(());
        }
        let first = start / self.config.block_size;
        let last = (start + rows - 1) / self.config.block_size;
        for block in first..=last {
            let id = *self.table.get(block).ok_or(KvCacheError::InvalidConfig)?;
            self.ensure_unique_block(id)?;
        }
        Ok(())
    }
    fn ensure_unique_block(&mut self, id: usize) -> Result<(), KvCacheError> {
        let is_shared = self
            .blocks
            .get(id)
            .and_then(Option::as_ref)
            .is_some_and(|block| Arc::strong_count(block) > 1);
        if !is_shared {
            if self.blocks.get(id).and_then(Option::as_ref).is_none() {
                return Err(KvCacheError::InvalidConfig);
            }
            return Ok(());
        }
        let block_bytes = self.config.block_bytes()?;
        let retained = self
            .retained_bytes
            .checked_add(block_bytes)
            .ok_or(KvCacheError::ArithmeticOverflow)?;
        if retained > self.max_bytes {
            return Err(KvCacheError::ByteLimit {
                required: retained,
                limit: self.max_bytes,
            });
        }
        let cloned = self.blocks[id]
            .as_ref()
            .expect("shared block must exist")
            .deep_clone(self.max_bytes)?;
        self.blocks[id] = Some(Arc::new(cloned));
        self.retained_bytes = retained;
        Ok(())
    }
    fn allocate_block(&mut self) -> Result<usize, KvCacheError> {
        let block_bytes = self.config.block_bytes()?;
        let retained = self
            .retained_bytes
            .checked_add(block_bytes)
            .ok_or(KvCacheError::ArithmeticOverflow)?;
        if retained > self.max_bytes {
            return Err(KvCacheError::ByteLimit {
                required: retained,
                limit: self.max_bytes,
            });
        }
        let (id, recycled) = match self.free.pop() {
            Some(id) => (id, true),
            None => {
                if self.blocks.len() >= self.config.max_blocks()? {
                    return Err(KvCacheError::CapacityExceeded {
                        requested: self.blocks.len() + 1,
                        capacity: self.config.max_blocks()?,
                    });
                }
                self.blocks.push(None);
                (self.blocks.len() - 1, false)
            }
        };
        match self.make_block() {
            Ok(block) => {
                self.blocks[id] = Some(Arc::new(block));
                Ok(id)
            }
            Err(error) => {
                if recycled {
                    self.free.push(id);
                } else {
                    self.blocks.pop();
                }
                Err(error)
            }
        }
    }
    fn make_block(&self) -> Result<Block, KvCacheError> {
        let shape = TensorShape::new(&[
            self.config.block_size,
            self.config.kv_heads,
            self.config.head_dim,
        ])?;
        let mut keys = Vec::new();
        let mut values = Vec::new();
        keys.try_reserve_exact(self.config.layers)
            .map_err(|_| TensorError::AllocationFailed)?;
        values
            .try_reserve_exact(self.config.layers)
            .map_err(|_| TensorError::AllocationFailed)?;
        for _ in 0..self.config.layers {
            keys.push(OwnedTensor::filled(shape.clone(), 0f32, self.max_bytes)?);
            values.push(OwnedTensor::filled(shape.clone(), 0f32, self.max_bytes)?);
        }
        Ok(Block { keys, values })
    }
    fn release_block(&mut self, id: usize) {
        if let Some(block) = self.blocks.get_mut(id).and_then(Option::take) {
            let bytes = block
                .keys
                .iter()
                .chain(block.values.iter())
                .map(OwnedTensor::allocation_bytes)
                .sum::<u64>();
            self.retained_bytes = self.retained_bytes.saturating_sub(bytes);
            self.free.push(id);
        }
    }
    fn materialize(&self, layer: usize, rows: usize, keys: bool) -> Result<Vec<f32>, KvCacheError> {
        if layer >= self.config.layers {
            return Err(KvCacheError::InvalidLayer {
                layer,
                layers: self.config.layers,
            });
        }
        let total = rows
            .checked_mul(self.config.row_elements())
            .ok_or(KvCacheError::ArithmeticOverflow)?;
        let mut flat = Vec::new();
        flat.try_reserve_exact(total)
            .map_err(|_| TensorError::AllocationFailed)?;
        flat.resize(total, 0f32);
        for row in 0..rows {
            let block_id = self.table[row / self.config.block_size];
            let block = self
                .blocks
                .get(block_id)
                .and_then(Option::as_ref)
                .ok_or(KvCacheError::InvalidConfig)?;
            let tensor = if keys {
                &block.keys[layer]
            } else {
                &block.values[layer]
            };
            let source = tensor.as_slice();
            let offset = (row % self.config.block_size) * self.config.row_elements();
            let destination = row * self.config.row_elements();
            flat[destination..destination + self.config.row_elements()]
                .copy_from_slice(&source[offset..offset + self.config.row_elements()]);
        }
        Ok(flat)
    }
}

fn copy_layer_rows(
    cache: &mut PagedKvCache,
    layer: usize,
    start: usize,
    rows: usize,
    keys: &TensorView<'_, f32>,
    values: &TensorView<'_, f32>,
) {
    let config = cache.config;
    for row in 0..rows {
        let logical = start + row;
        let block_id = cache.table[logical / config.block_size];
        let offset = (logical % config.block_size) * config.row_elements();
        let block = Arc::get_mut(
            cache.blocks[block_id]
                .as_mut()
                .expect("reserved paged block must be allocated"),
        )
        .expect("rows are written only to unique paged blocks");
        for head in 0..config.kv_heads {
            for channel in 0..config.head_dim {
                let source = *keys
                    .get(&[row, head, channel])
                    .expect("validated paged key index");
                let target = offset + head * config.head_dim + channel;
                block.keys[layer].as_mut_slice()[target] = source;
                let source = *values
                    .get(&[row, head, channel])
                    .expect("validated paged value index");
                block.values[layer].as_mut_slice()[target] = source;
            }
        }
    }
}

impl KvCacheAccess for PagedKvCache {
    fn config(&self) -> crate::KvCacheConfig {
        self.config_as_flat()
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
        self.layer_staged(layer, true)
    }
    fn values_staged(&self, layer: usize) -> Result<KvLayerView<'_>, KvCacheError> {
        self.layer_staged(layer, false)
    }
    fn fork_prefix(&self, max_bytes: u64) -> Result<Box<dyn KvCacheAccess>, KvCacheError> {
        PagedKvCache::fork_prefix(self, max_bytes)
            .map(|cache| Box::new(cache) as Box<dyn KvCacheAccess>)
    }
}
