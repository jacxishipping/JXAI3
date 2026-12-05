use crate::TensorError;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantizationFormat {
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
}

/// Block layout exposed by a packed format. `TensorMetadata` accepts only
/// contiguous, last-dimension-aligned shapes; it never presents packed blocks as
/// scalar element storage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QuantizedBlockMetadata {
    pub format: QuantizationFormat,
    pub elements_per_block: Option<usize>,
    pub encoded_bytes_per_block: Option<usize>,
}

impl QuantizationFormat {
    pub const fn elements_per_block(self) -> usize {
        32
    }
    pub const fn encoded_bytes_per_block(self) -> usize {
        match self {
            Self::Q4_0 => 18,
            Self::Q4_1 => 20,
            Self::Q5_0 => 22,
            Self::Q5_1 => 24,
            Self::Q8_0 => 34,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DType {
    F32,
    F64,
    F16,
    BF16,
    I8,
    U8,
    I32,
    Quantized(QuantizationFormat),
}

impl DType {
    /// Size of one unpacked element; packed formats have no element byte size.
    pub const fn element_size(self) -> Option<usize> {
        match self {
            Self::F64 => Some(8),
            Self::F32 | Self::I32 => Some(4),
            Self::F16 | Self::BF16 => Some(2),
            Self::I8 | Self::U8 => Some(1),
            Self::Quantized(_) => None,
        }
    }

    /// Block `(elements, encoded bytes)` for packed formats.
    pub const fn quantized_layout(self) -> Option<(usize, usize)> {
        match self {
            Self::Quantized(format) => Some((
                format.elements_per_block(),
                format.encoded_bytes_per_block(),
            )),
            _ => None,
        }
    }

    pub const fn quantized_block_metadata(self) -> Option<QuantizedBlockMetadata> {
        match self {
            Self::Quantized(format) => Some(QuantizedBlockMetadata {
                format,
                elements_per_block: Some(format.elements_per_block()),
                encoded_bytes_per_block: Some(format.encoded_bytes_per_block()),
            }),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorShape {
    dimensions: Vec<usize>,
    elements: usize,
}

impl TensorShape {
    /// Rank is bounded to keep metadata and indexing work bounded.
    pub const MAX_RANK: usize = 32;

    pub fn new(dimensions: &[usize]) -> Result<Self, TensorError> {
        if dimensions.len() > Self::MAX_RANK {
            return Err(TensorError::RankTooLarge {
                rank: dimensions.len(),
                maximum: Self::MAX_RANK,
            });
        }
        // Empty shapes need no storage, regardless of other dimensions.
        let elements = if dimensions.contains(&0) {
            0
        } else {
            dimensions
                .iter()
                .try_fold(1usize, |n, &d| n.checked_mul(d))
                .ok_or(TensorError::ArithmeticOverflow)?
        };
        Ok(Self {
            dimensions: dimensions.to_vec(),
            elements,
        })
    }

    pub fn dimensions(&self) -> &[usize] {
        &self.dimensions
    }
    pub fn rank(&self) -> usize {
        self.dimensions.len()
    }
    pub fn elements(&self) -> usize {
        self.elements
    }
    pub fn is_empty(&self) -> bool {
        self.elements == 0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Layout {
    /// Row-major, ignoring strides on singleton dimensions. Empty tensors count as contiguous.
    Contiguous,
    Strided,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorMetadata {
    dtype: DType,
    shape: TensorShape,
    strides: Vec<usize>,
    layout: Layout,
    logical_byte_len: usize,
    storage_byte_len: usize,
}

impl TensorMetadata {
    pub fn contiguous(dtype: DType, shape: TensorShape) -> Result<Self, TensorError> {
        let mut strides = vec![0; shape.rank()];
        if !shape.is_empty() {
            let mut stride = 1usize;
            for axis in (0..shape.rank()).rev() {
                strides[axis] = stride;
                stride = stride
                    .checked_mul(shape.dimensions[axis])
                    .ok_or(TensorError::ArithmeticOverflow)?;
            }
        }
        Self::strided(dtype, shape, &strides)
    }

    /// Validates element counts and the entire reachable storage span.
    /// Zero strides are allowed for immutable broadcast views.
    pub fn strided(
        dtype: DType,
        shape: TensorShape,
        strides: &[usize],
    ) -> Result<Self, TensorError> {
        if shape.rank() != strides.len() {
            return Err(TensorError::RankMismatch {
                dimensions: shape.rank(),
                strides: strides.len(),
            });
        }
        if let Some((block_elements, block_bytes)) = dtype.quantized_layout() {
            return strided_quantized(dtype, shape, strides, block_elements, block_bytes);
        }
        let element_size = dtype
            .element_size()
            .ok_or(TensorError::UnsupportedDType(dtype))?;
        let logical_byte_len = shape
            .elements
            .checked_mul(element_size)
            .ok_or(TensorError::ArithmeticOverflow)?;
        let span = if shape.is_empty() {
            0
        } else {
            shape
                .dimensions
                .iter()
                .zip(strides)
                .try_fold(1usize, |span, (&d, &s)| {
                    (d - 1).checked_mul(s)?.checked_add(span)
                })
                .ok_or(TensorError::ArithmeticOverflow)?
        };
        let storage_byte_len = span
            .checked_mul(element_size)
            .ok_or(TensorError::ArithmeticOverflow)?;
        let mut expected = 1usize;
        let mut contiguous = true;
        if !shape.is_empty() {
            for (&d, &s) in shape.dimensions.iter().zip(strides).rev() {
                if d > 1 && s != expected {
                    contiguous = false;
                }
                expected = expected
                    .checked_mul(d)
                    .ok_or(TensorError::ArithmeticOverflow)?;
            }
        }
        Ok(Self {
            dtype,
            shape,
            strides: strides.to_vec(),
            layout: if contiguous {
                Layout::Contiguous
            } else {
                Layout::Strided
            },
            logical_byte_len,
            storage_byte_len,
        })
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }
    pub fn shape(&self) -> &TensorShape {
        &self.shape
    }
    /// Element strides, never bytes.
    pub fn strides(&self) -> &[usize] {
        &self.strides
    }
    pub fn layout(&self) -> Layout {
        self.layout
    }
    /// Logical element bytes, including repeated elements in a broadcast view.
    pub fn logical_byte_len(&self) -> usize {
        self.logical_byte_len
    }
    /// Minimum backing storage bytes, including gaps between elements.
    pub fn storage_byte_len(&self) -> usize {
        self.storage_byte_len
    }

    /// Returns an element offset only for a complete, in-bounds coordinate.
    pub fn element_offset(&self, indices: &[usize]) -> Option<usize> {
        if indices.len() != self.shape.rank() {
            return None;
        }
        indices
            .iter()
            .zip(&self.shape.dimensions)
            .zip(&self.strides)
            .try_fold(0usize, |offset, ((&i, &d), &s)| {
                if i >= d {
                    return None;
                }
                i.checked_mul(s)?.checked_add(offset)
            })
    }

    /// Sufficient proof for ordinary contiguous, transposed and padded layouts.
    /// Some interleaved nonoverlapping layouts are conservatively rejected.
    pub(crate) fn supports_mutable_view(&self) -> bool {
        if self.shape.is_empty() {
            return true;
        }
        let mut axes: Vec<_> = self
            .shape
            .dimensions
            .iter()
            .copied()
            .zip(self.strides.iter().copied())
            .filter(|&(d, _)| d > 1)
            .collect();
        axes.sort_unstable_by_key(|&(_, stride)| stride);
        let mut covered = 1usize;
        for (dimension, stride) in axes {
            if stride < covered {
                return false;
            }
            let Some(next) = (dimension - 1)
                .checked_mul(stride)
                .and_then(|n| n.checked_add(covered))
            else {
                return false;
            };
            covered = next;
        }
        true
    }
}

fn strided_quantized(
    dtype: DType,
    shape: TensorShape,
    strides: &[usize],
    block_elements: usize,
    block_bytes: usize,
) -> Result<TensorMetadata, TensorError> {
    // Packed blocks have no scalar element stride. Only row-major contiguous
    // storage is representable; adjacent packed blocks occupy `block_bytes`.
    let mut expected = 1usize;
    let mut contiguous = true;
    if !shape.is_empty() {
        for (&d, &s) in shape.dimensions.iter().zip(strides).rev() {
            if d > 1 && s != expected {
                contiguous = false;
            }
            expected = expected
                .checked_mul(d)
                .ok_or(TensorError::ArithmeticOverflow)?;
        }
    }
    if !contiguous {
        return Err(TensorError::UnsupportedDType(dtype));
    }
    let elements = shape.elements;
    if elements % block_elements != 0 {
        return Err(TensorError::UnalignedQuantizedShape {
            elements,
            block_elements,
        });
    }
    let byte_len = (elements / block_elements)
        .checked_mul(block_bytes)
        .ok_or(TensorError::ArithmeticOverflow)?;
    Ok(TensorMetadata {
        dtype,
        shape,
        strides: strides.to_vec(),
        layout: Layout::Contiguous,
        logical_byte_len: byte_len,
        storage_byte_len: byte_len,
    })
}
