//! Bounded GGUF v2/v3 little-endian directory inspection, without loading weights.
//! Files remain untrusted: parsing validates ranges, not architecture compatibility
//! or tensor contents. Use an immutable file snapshot when consuming ranges later.

#![deny(unsafe_code)]

mod parser;

use serde::Serialize;
use std::collections::BTreeMap;

/// Explicit parser limits. Raise only for trusted resource budgets.
#[derive(Debug, Clone)]
pub struct ParseLimits {
    pub max_metadata_entries: u64,
    pub max_tensors: u64,
    pub max_string_bytes: u64,
    pub max_total_string_bytes: u64,
    /// Includes all scalar, string and array value nodes, including nested nodes.
    /// Also caps the total slots reserved by all metadata arrays before decoding.
    pub max_values: u64,
    pub max_array_elements: u64,
    pub max_array_depth: u32,
    pub max_directory_bytes: u64,
}
impl Default for ParseLimits {
    fn default() -> Self {
        Self {
            max_metadata_entries: 65_536,
            max_tensors: 100_000,
            max_string_bytes: 1024 * 1024,
            max_total_string_bytes: 32 * 1024 * 1024,
            max_values: 1_000_000,
            max_array_elements: 1_000_000,
            max_array_depth: 8,
            max_directory_bytes: 64 * 1024 * 1024,
        }
    }
}

#[derive(Debug)]
pub enum GgufError {
    Io(std::io::Error),
    Invalid { offset: u64, reason: &'static str },
    LimitExceeded { offset: u64, resource: &'static str },
    UnsupportedVersion(u32),
    UnsupportedTensorType { name: String, type_id: u32 },
    AllocationFailed,
}
impl std::fmt::Display for GgufError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(e) => write!(f, "GGUF input: {e}"),
            Self::Invalid { offset, reason } => {
                write!(f, "invalid GGUF at byte {offset}: {reason}")
            }
            Self::LimitExceeded { offset, resource } => {
                write!(f, "GGUF {resource} limit exceeded at byte {offset}")
            }
            Self::UnsupportedVersion(v) => write!(
                f,
                "unsupported GGUF version {v}; expected little-endian v2/v3"
            ),
            Self::UnsupportedTensorType { name, type_id } => {
                write!(f, "unsupported GGUF tensor type {type_id} for {name:?}")
            }
            Self::AllocationFailed => write!(f, "cannot allocate bounded GGUF directory storage"),
        }
    }
}
impl std::error::Error for GgufError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(e) => Some(e),
            _ => None,
        }
    }
}
impl From<std::io::Error> for GgufError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

/// Float bit patterns preserve NaNs and infinities losslessly in JSON reports.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(tag = "type", content = "value")]
pub enum MetadataValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32Bits(u32),
    Bool(bool),
    String(String),
    Array {
        element_type: u32,
        values: Vec<MetadataValue>,
    },
    U64(u64),
    I64(i64),
    F64Bits(u64),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum TensorType {
    F32,
    F16,
    BF16,
    I8,
    I16,
    I32,
    I64,
    F64,
    /// 32-element `f16`-scaled 4-bit blocks from `rci-quant`.
    Q4_0,
    /// 32-element `f16`-scaled 4-bit blocks with an added minimum.
    Q4_1,
    /// 32-element `f16`-scaled 5-bit blocks with high bits.
    Q5_0,
    /// 32-element `f16`-scaled 5-bit blocks with high bits and a minimum.
    Q5_1,
    /// 32-element `f16`-scaled 8-bit blocks from `rci-quant`.
    Q8_0,
}
impl TensorType {
    /// Unpacked byte size per element, or `None` for block-quantized formats.
    pub fn element_bytes(self) -> Option<u64> {
        Some(match self {
            Self::I8 => 1,
            Self::F16 | Self::BF16 | Self::I16 => 2,
            Self::F32 | Self::I32 => 4,
            Self::F64 | Self::I64 => 8,
            Self::Q4_0 | Self::Q4_1 | Self::Q5_0 | Self::Q5_1 | Self::Q8_0 => return None,
        })
    }
    /// `(elements_per_block, encoded_bytes_per_block)` for block-quantized types.
    pub fn block_layout(self) -> Option<(u64, u64)> {
        match self {
            Self::Q4_0 => Some((rci_quant::QK as u64, rci_quant::Q4_0_BLOCK_BYTES as u64)),
            Self::Q4_1 => Some((rci_quant::QK as u64, rci_quant::Q4_1_BLOCK_BYTES as u64)),
            Self::Q5_0 => Some((rci_quant::QK as u64, rci_quant::Q5_0_BLOCK_BYTES as u64)),
            Self::Q5_1 => Some((rci_quant::QK as u64, rci_quant::Q5_1_BLOCK_BYTES as u64)),
            Self::Q8_0 => Some((rci_quant::QK as u64, rci_quant::Q8_0_BLOCK_BYTES as u64)),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct TensorInfo {
    pub name: String,
    /// GGUF order: the first dimension is contiguous, unlike Rust row-major shape order.
    pub dimensions: Vec<u64>,
    pub tensor_type: TensorType,
    pub relative_offset: u64,
    pub file_offset: u64,
    pub byte_len: u64,
}

/// Inspection snapshot, not a model execution object. No architecture is accepted.
#[derive(Debug, Clone, Serialize)]
pub struct GgufInfo {
    pub version: u32,
    pub file_len: u64,
    pub alignment: u32,
    pub data_offset: u64,
    pub metadata: BTreeMap<String, MetadataValue>,
    pub tensors: Vec<TensorInfo>,
}
impl GgufInfo {
    /// Parses from byte zero. Only directory bytes are read; weights are not loaded.
    pub fn read<R: std::io::Read + std::io::Seek>(
        reader: &mut R,
        limits: &ParseLimits,
    ) -> Result<Self, GgufError> {
        parser::parse(reader, limits)
    }
}
