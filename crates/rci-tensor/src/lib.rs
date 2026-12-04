//! Checked tensor metadata, owning native scalar storage and borrowed typed views.
//!
//! Strides are nonnegative and measured in elements. Rank-zero shapes are
//! scalars; a shape with any zero dimension is empty. Packed quantization exposes
//! block sizing for contiguous, block-aligned shapes but is never interpreted as
//! ordinary scalar storage.
//!
//! ```
//! use rci_tensor::{DType, TensorMetadata, TensorShape, TensorViewMut};
//!
//! let metadata = TensorMetadata::contiguous(DType::F32, TensorShape::new(&[2, 3])?)?;
//! let mut values = [0.0f32; 6];
//! let mut view = TensorViewMut::new(&mut values, metadata)?;
//! *view.get_mut(&[1, 2]).unwrap() = 7.0;
//! assert_eq!(view.as_view().get(&[1, 2]), Some(&7.0));
//! # Ok::<(), rci_tensor::TensorError>(())
//! ```

#![deny(unsafe_code)]

mod metadata;
mod owned;
mod view;

pub use metadata::{
    DType, Layout, QuantizationFormat, QuantizedBlockMetadata, TensorMetadata, TensorShape,
};
pub use owned::OwnedTensor;
pub use view::{Alignment, TensorElement, TensorView, TensorViewMut};

/// Errors in metadata construction or storage validation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TensorError {
    RankTooLarge {
        rank: usize,
        maximum: usize,
    },
    RankMismatch {
        dimensions: usize,
        strides: usize,
    },
    ArithmeticOverflow,
    ElementCountMismatch {
        expected: usize,
        actual: usize,
    },
    AllocationFailed,
    AllocationLimit {
        required: u64,
        limit: u64,
    },
    UnsupportedDType(DType),
    UnalignedQuantizedShape {
        elements: usize,
        block_elements: usize,
    },
    DTypeMismatch {
        expected: DType,
        actual: DType,
    },
    StorageTooSmall {
        required_bytes: usize,
        actual_bytes: usize,
    },
    InvalidAlignment(usize),
    Misaligned {
        required: usize,
        actual: usize,
    },
    UnsupportedMutableLayout,
}

impl std::fmt::Display for TensorError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::RankTooLarge { rank, maximum } => {
                write!(f, "tensor rank {rank} exceeds {maximum}")
            }
            Self::RankMismatch {
                dimensions,
                strides,
            } => write!(
                f,
                "{dimensions} dimensions require {dimensions} strides, got {strides}"
            ),
            Self::ArithmeticOverflow => write!(f, "tensor size or offset overflows usize"),
            Self::ElementCountMismatch { expected, actual } => {
                write!(f, "tensor needs {expected} elements, got {actual}")
            }
            Self::AllocationFailed => write!(f, "cannot allocate tensor storage"),
            Self::AllocationLimit { required, limit } => write!(
                f,
                "tensor storage needs {required} bytes, exceeding limit {limit}"
            ),
            Self::UnsupportedDType(dtype) => {
                write!(f, "storage layout for {dtype:?} is not implemented")
            }
            Self::UnalignedQuantizedShape {
                elements,
                block_elements,
            } => write!(
                f,
                "quantized shape has {elements} elements, not a multiple of {block_elements}"
            ),
            Self::DTypeMismatch { expected, actual } => write!(
                f,
                "tensor dtype {expected:?} does not match storage dtype {actual:?}"
            ),
            Self::StorageTooSmall {
                required_bytes,
                actual_bytes,
            } => write!(
                f,
                "tensor needs {required_bytes} storage bytes, got {actual_bytes}"
            ),
            Self::InvalidAlignment(n) => write!(f, "alignment {n} must be a nonzero power of two"),
            Self::Misaligned { required, actual } => write!(
                f,
                "storage alignment {actual} is less than required alignment {required}"
            ),
            Self::UnsupportedMutableLayout => {
                write!(f, "mutable view requires provably nonoverlapping strides")
            }
        }
    }
}

impl std::error::Error for TensorError {}
