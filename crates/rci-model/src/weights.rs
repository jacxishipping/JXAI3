//! Decode validated GGUF tensor ranges into owning FP32 tensors.
//!
//! This is a bounded decoder, not a full checkpoint loader: callers supply the
//! already-parsed directory and a byte snapshot of the file. GGUF keeps
//! dimensions fastest-first, so the returned shape reverses them into row-major
//! order. F32/F16/BF16 are converted element-by-element; quantized rows are
//! decoded through `rci-quant`. No training, graph building or execution state
//! is produced.

use rci_gguf::{GgufInfo, TensorInfo, TensorType};
use rci_quant::{QuantError, QuantType};
use rci_tensor::{OwnedTensor, TensorError, TensorShape};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WeightError {
    MissingTensor(String),
    RangeOutOfBounds {
        name: String,
        offset: u64,
        length: u64,
        file_len: usize,
    },
    ByteLengthMismatch {
        name: String,
        expected: u64,
        actual: u64,
    },
    UnalignedQuantized {
        name: String,
        elements: u64,
        block_elements: u64,
    },
    UnsupportedType {
        name: String,
        tensor_type: TensorType,
    },
    UnsupportedPackedType {
        name: String,
        tensor_type: TensorType,
    },
    UnsupportedPackedRank {
        name: String,
        rank: usize,
    },
    ArithmeticOverflow,
    AllocationFailed,
    Tensor(TensorError),
    Quant(QuantError),
}
impl std::fmt::Display for WeightError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::MissingTensor(name) => write!(f, "GGUF tensor {name:?} is absent"),
            Self::RangeOutOfBounds {
                name,
                offset,
                length,
                file_len,
            } => write!(
                f,
                "GGUF tensor {name:?} range {offset}..{} exceeds {file_len} bytes",
                offset.saturating_add(*length)
            ),
            Self::ByteLengthMismatch {
                name,
                expected,
                actual,
            } => write!(
                f,
                "GGUF tensor {name:?} has {actual} encoded bytes; expected {expected}"
            ),
            Self::UnalignedQuantized {
                name,
                elements,
                block_elements,
            } => write!(
                f,
                "GGUF tensor {name:?} has {elements} elements, not a multiple of {block_elements}"
            ),
            Self::UnsupportedType { name, tensor_type } => write!(
                f,
                "GGUF tensor {name:?} type {tensor_type:?} cannot be decoded to FP32"
            ),
            Self::UnsupportedPackedType { name, tensor_type } => write!(
                f,
                "GGUF tensor {name:?} type {tensor_type:?} is not a packed matrix format"
            ),
            Self::UnsupportedPackedRank { name, rank } => write!(
                f,
                "GGUF tensor {name:?} has rank {rank}; packed matrices need rank 2"
            ),
            Self::ArithmeticOverflow => write!(f, "GGUF tensor element arithmetic overflows"),
            Self::AllocationFailed => write!(f, "cannot allocate decoded GGUF tensor storage"),
            Self::Tensor(e) => write!(f, "decoded GGUF tensor: {e}"),
            Self::Quant(e) => write!(f, "quantized GGUF tensor: {e}"),
        }
    }
}
impl std::error::Error for WeightError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Tensor(e) => Some(e),
            Self::Quant(e) => Some(e),
            _ => None,
        }
    }
}
impl From<TensorError> for WeightError {
    fn from(e: TensorError) -> Self {
        Self::Tensor(e)
    }
}
impl From<QuantError> for WeightError {
    fn from(e: QuantError) -> Self {
        Self::Quant(e)
    }
}

/// Decode one named tensor from `storage` (the file bytes from offset zero) into
/// a contiguous row-major FP32 tensor. `max_bytes` bounds the retained payload
/// capacity. The directory's byte length, range and dtype are revalidated here
/// because callers may construct `GgufInfo` directly in tests or adapters.
pub fn decode_tensor(
    info: &GgufInfo,
    storage: &[u8],
    name: &str,
    max_bytes: u64,
) -> Result<OwnedTensor<f32>, WeightError> {
    let tensor = info
        .tensors
        .iter()
        .find(|tensor| tensor.name == name)
        .ok_or_else(|| WeightError::MissingTensor(name.into()))?;
    let elements = element_count(tensor)?;
    let expected = expected_bytes(tensor, elements)?;
    if tensor.byte_len != expected {
        return Err(WeightError::ByteLengthMismatch {
            name: name.into(),
            expected,
            actual: tensor.byte_len,
        });
    }
    let bytes = range(storage, tensor)?;
    let shape = row_major_shape(tensor, elements)?;
    let bytes_per_element = std::mem::size_of::<f32>();
    let required = elements
        .checked_mul(bytes_per_element as u64)
        .ok_or(WeightError::ArithmeticOverflow)?;
    if required > max_bytes {
        return Err(WeightError::Tensor(TensorError::AllocationLimit {
            required,
            limit: max_bytes,
        }));
    }
    let length = usize::try_from(elements).map_err(|_| WeightError::ArithmeticOverflow)?;
    let data = match tensor.tensor_type {
        TensorType::F32 => decode_f32(bytes)?,
        TensorType::F16 => decode_f16(bytes),
        TensorType::BF16 => decode_bf16(bytes),
        TensorType::Q4_0 => decode_quant(bytes, length, QuantType::Q4_0, name)?,
        TensorType::Q4_1 => decode_quant(bytes, length, QuantType::Q4_1, name)?,
        TensorType::Q5_0 => decode_quant(bytes, length, QuantType::Q5_0, name)?,
        TensorType::Q5_1 => decode_quant(bytes, length, QuantType::Q5_1, name)?,
        TensorType::Q8_0 => decode_quant(bytes, length, QuantType::Q8_0, name)?,
        other => {
            return Err(WeightError::UnsupportedType {
                name: name.into(),
                tensor_type: other,
            });
        }
    };
    OwnedTensor::from_vec(shape, data, max_bytes).map_err(WeightError::from)
}

/// Borrow one validated packed rank-two tensor as a `QuantizedMatrix`.
/// F32, F16 and BF16 tensors are accepted as an unquantized fallback for rows
/// whose width is not block-aligned; every other supported type is quantized.
/// No decoded allocation or copy occurs; the returned view borrows `storage`.
pub fn packed_matrix<'a>(
    info: &GgufInfo,
    storage: &'a [u8],
    name: &str,
) -> Result<rci_quant::QuantizedMatrix<'a>, WeightError> {
    let tensor = info
        .tensors
        .iter()
        .find(|tensor| tensor.name == name)
        .ok_or_else(|| WeightError::MissingTensor(name.into()))?;
    let format = match tensor.tensor_type {
        TensorType::F32 => QuantType::F32,
        TensorType::F16 => QuantType::F16,
        TensorType::BF16 => QuantType::BF16,
        TensorType::Q4_0 => QuantType::Q4_0,
        TensorType::Q4_1 => QuantType::Q4_1,
        TensorType::Q5_0 => QuantType::Q5_0,
        TensorType::Q5_1 => QuantType::Q5_1,
        TensorType::Q8_0 => QuantType::Q8_0,
        other => {
            return Err(WeightError::UnsupportedPackedType {
                name: name.into(),
                tensor_type: other,
            });
        }
    };
    let rank = tensor.dimensions.len();
    if rank != 2 {
        return Err(WeightError::UnsupportedPackedRank {
            name: name.into(),
            rank,
        });
    }
    let elements = element_count(tensor)?;
    let expected = expected_bytes(tensor, elements)?;
    if tensor.byte_len != expected {
        return Err(WeightError::ByteLengthMismatch {
            name: name.into(),
            expected,
            actual: tensor.byte_len,
        });
    }
    let bytes = range(storage, tensor)?;
    let cols =
        usize::try_from(tensor.dimensions[0]).map_err(|_| WeightError::ArithmeticOverflow)?;
    let rows =
        usize::try_from(tensor.dimensions[1]).map_err(|_| WeightError::ArithmeticOverflow)?;
    rci_quant::QuantizedMatrix::new(format, rows, cols, bytes).map_err(WeightError::from)
}

fn element_count(tensor: &TensorInfo) -> Result<u64, WeightError> {
    tensor
        .dimensions
        .iter()
        .try_fold(1u64, |n, &d| n.checked_mul(d))
        .ok_or(WeightError::ArithmeticOverflow)
}

fn expected_bytes(tensor: &TensorInfo, elements: u64) -> Result<u64, WeightError> {
    let per_element = match tensor.tensor_type {
        TensorType::F32 => 4,
        TensorType::F16 | TensorType::BF16 => 2,
        TensorType::Q4_0
        | TensorType::Q4_1
        | TensorType::Q5_0
        | TensorType::Q5_1
        | TensorType::Q8_0 => {
            let (block_elements, block_bytes) = tensor
                .tensor_type
                .block_layout()
                .ok_or(WeightError::ArithmeticOverflow)?;
            if elements % block_elements != 0 {
                return Err(WeightError::UnalignedQuantized {
                    name: tensor.name.clone(),
                    elements,
                    block_elements,
                });
            }
            return (elements / block_elements)
                .checked_mul(block_bytes)
                .ok_or(WeightError::ArithmeticOverflow);
        }
        other => {
            return Err(WeightError::UnsupportedType {
                name: tensor.name.clone(),
                tensor_type: other,
            });
        }
    };
    elements
        .checked_mul(per_element)
        .ok_or(WeightError::ArithmeticOverflow)
}

fn range<'a>(storage: &'a [u8], tensor: &TensorInfo) -> Result<&'a [u8], WeightError> {
    let offset =
        usize::try_from(tensor.file_offset).map_err(|_| WeightError::ArithmeticOverflow)?;
    let length = usize::try_from(tensor.byte_len).map_err(|_| WeightError::ArithmeticOverflow)?;
    let end = offset
        .checked_add(length)
        .ok_or(WeightError::ArithmeticOverflow)?;
    storage
        .get(offset..end)
        .ok_or_else(|| WeightError::RangeOutOfBounds {
            name: tensor.name.clone(),
            offset: tensor.file_offset,
            length: tensor.byte_len,
            file_len: storage.len(),
        })
}

fn row_major_shape(tensor: &TensorInfo, elements: u64) -> Result<TensorShape, WeightError> {
    let mut dimensions = Vec::new();
    dimensions
        .try_reserve_exact(tensor.dimensions.len())
        .map_err(|_| WeightError::AllocationFailed)?;
    for &dimension in tensor.dimensions.iter().rev() {
        dimensions.push(usize::try_from(dimension).map_err(|_| WeightError::ArithmeticOverflow)?);
    }
    let shape = TensorShape::new(&dimensions)?;
    if shape.elements() as u64 != elements {
        return Err(WeightError::ArithmeticOverflow);
    }
    Ok(shape)
}

fn decode_f32(bytes: &[u8]) -> Result<Vec<f32>, WeightError> {
    if bytes.len() % 4 != 0 {
        return Err(WeightError::ArithmeticOverflow);
    }
    let mut data = Vec::new();
    data.try_reserve_exact(bytes.len() / 4)
        .map_err(|_| WeightError::AllocationFailed)?;
    for chunk in bytes.chunks_exact(4) {
        data.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok(data)
}

fn decode_f16(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(2)
        .map(|chunk| rci_quant::f16_bits_to_f32(u16::from_le_bytes([chunk[0], chunk[1]])))
        .collect()
}

fn decode_bf16(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(2)
        .map(|chunk| f32::from_bits(u32::from(u16::from_le_bytes([chunk[0], chunk[1]])) << 16))
        .collect()
}

fn decode_quant(
    bytes: &[u8],
    elements: usize,
    format: QuantType,
    name: &str,
) -> Result<Vec<f32>, WeightError> {
    let mut data = Vec::new();
    data.try_reserve_exact(elements)
        .map_err(|_| WeightError::AllocationFailed)?;
    data.resize(elements, 0f32);
    rci_quant::dequantize(format, bytes, &mut data).map_err(|e| match e {
        QuantError::InvalidRowLength { .. } => WeightError::ByteLengthMismatch {
            name: name.into(),
            expected: expected_quant_bytes(format, elements).unwrap_or(u64::MAX),
            actual: bytes.len() as u64,
        },
        other => WeightError::Quant(other),
    })?;
    Ok(data)
}

fn expected_quant_bytes(format: QuantType, elements: usize) -> Option<u64> {
    let block_elements = format.block_elements();
    (elements % block_elements == 0)
        .then(|| (elements / block_elements) as u64 * format.block_bytes() as u64)
}
