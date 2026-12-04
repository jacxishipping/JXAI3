//! Single-threaded FP32 reference kernels with explicit strided tensor inputs.
//!
//! All operations validate ranks and dimensions before writing output. Matrix
//! operations overwrite output; empty reductions produce zero. These are scalar
//! source implementations, with no specialized SIMD backend yet.
//! The compiler may autovectorize ordinary Rust loops.
//!
//! ```
//! use rci_kernels::scalar;
//! use rci_tensor::{DType, TensorMetadata, TensorShape, TensorView, TensorViewMut};
//!
//! let a_meta = TensorMetadata::contiguous(DType::F32, TensorShape::new(&[2, 2])?)?;
//! let x_meta = TensorMetadata::contiguous(DType::F32, TensorShape::new(&[2])?)?;
//! let a = TensorView::new(&[1., 2., 3., 4.], a_meta)?;
//! let x = TensorView::new(&[2., 1.], x_meta.clone())?;
//! let mut y = [0.; 2];
//! scalar::gemv(&a, &x, &mut TensorViewMut::new(&mut y, x_meta)?)?;
//! assert_eq!(y, [4., 10.]);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

#![deny(unsafe_code)]

pub use rci_attention::{AttentionError, CausalConfig};
pub use rci_quant::QuantType;
pub mod registry;
pub mod rope;
pub mod rows;
pub mod scalar;
mod validation;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KernelError {
    InvalidRank {
        operand: &'static str,
        expected: usize,
        actual: usize,
    },
    ShapeMismatch {
        operation: &'static str,
    },
    InvalidEpsilon,
    InvalidLayout {
        operation: &'static str,
    },
    Attention(AttentionError),
    Quantized(rci_quant::QuantError),
    InvalidRopeConfig(&'static str),
    InvalidRopePosition {
        index: usize,
        position: u32,
        context: u32,
    },
    RopePositionOverflow,
    InvalidEmbeddingId {
        index: usize,
        id: u32,
        vocabulary: usize,
    },
    InvalidSoftmaxValue {
        index: usize,
    },
    AllMaskedSoftmax,
    KernelUnavailable,
}

impl std::fmt::Display for KernelError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidRank {
                operand,
                expected,
                actual,
            } => write!(f, "{operand} requires rank {expected}, got {actual}"),
            Self::ShapeMismatch { operation } => {
                write!(f, "incompatible operand shapes for {operation}")
            }
            Self::KernelUnavailable => write!(f, "no compiled kernel is eligible for this request"),
            Self::InvalidEmbeddingId {
                index,
                id,
                vocabulary,
            } => write!(
                f,
                "embedding ID {id} at index {index} exceeds vocabulary size {vocabulary}"
            ),
            Self::InvalidSoftmaxValue { index } => write!(
                f,
                "softmax input at index {index} must be finite or negative infinity"
            ),
            Self::AllMaskedSoftmax => {
                write!(f, "nonempty softmax input must contain a finite logit")
            }
            Self::InvalidRopeConfig(reason) => write!(f, "invalid RoPE configuration: {reason}"),
            Self::InvalidRopePosition {
                index,
                position,
                context,
            } => write!(
                f,
                "RoPE position {position} at index {index} exceeds context length {context}"
            ),
            Self::RopePositionOverflow => write!(f, "RoPE position range overflows u32"),
            Self::Attention(source) => write!(f, "causal attention: {source}"),
            Self::Quantized(source) => write!(f, "quantized kernel: {source}"),
            Self::InvalidLayout { operation } => {
                write!(f, "{operation} requires contiguous operands")
            }
            Self::InvalidEpsilon => write!(f, "RMSNorm epsilon must be finite and positive"),
        }
    }
}
impl std::error::Error for KernelError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Attention(source) => Some(source),
            Self::Quantized(source) => Some(source),
            _ => None,
        }
    }
}
impl From<rci_quant::QuantError> for KernelError {
    fn from(source: rci_quant::QuantError) -> Self {
        Self::Quantized(source)
    }
}
impl From<AttentionError> for KernelError {
    fn from(source: AttentionError) -> Self {
        Self::Attention(source)
    }
}
