//! Explicit GGUF quantization block formats and scalar decoders.
//!
//! This crate owns the byte-level contracts for the block formats used by GGUF
//! files. Q4_0 and Q8_0 use 32-element blocks: Q4_0 stores one IEEE binary16
//! scale followed by 16 packed bytes (low nibbles are elements 0..16, high
//! nibbles are elements 16..32, offset by -8); Q8_0 stores one binary16 scale
//! followed by 32 signed bytes. Dequantization and dot products are scalar
//! references for later lookup-table or SIMD kernels. No model, tensor or
//! dispatch integration is implied.

#![deny(unsafe_code)]

/// Elements in one Q4_0 or Q8_0 block.
pub const QK: usize = 32;
pub const Q4_0_BLOCK_BYTES: usize = 2 + QK / 2;
pub const Q8_0_BLOCK_BYTES: usize = 2 + QK;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantType {
    Q4_0,
    Q8_0,
}

impl QuantType {
    pub const fn block_elements(self) -> usize {
        QK
    }
    pub const fn block_bytes(self) -> usize {
        match self {
            Self::Q4_0 => Q4_0_BLOCK_BYTES,
            Self::Q8_0 => Q8_0_BLOCK_BYTES,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum QuantError {
    /// Row byte length is not an exact number of blocks.
    InvalidRowLength {
        format: QuantType,
        bytes: usize,
        block_bytes: usize,
    },
    /// Input or output length disagrees with the encoded element count.
    LengthMismatch {
        expected: usize,
        actual: usize,
    },
    /// Matrix shape is inconsistent with the encoded byte length.
    InvalidMatrix {
        rows: usize,
        cols: usize,
        bytes: usize,
    },
    /// Matrix column count is not a multiple of the block size.
    UnalignedColumns {
        cols: usize,
        block_elements: usize,
    },
    ArithmeticOverflow,
}

impl std::fmt::Display for QuantError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidRowLength {
                format,
                bytes,
                block_bytes,
            } => write!(
                f,
                "{format:?} row of {bytes} bytes is not a multiple of {block_bytes}"
            ),
            Self::LengthMismatch { expected, actual } => {
                write!(
                    f,
                    "quantized operation expects {expected} values, got {actual}"
                )
            }
            Self::InvalidMatrix { rows, cols, bytes } => write!(
                f,
                "quantized {rows}x{cols} matrix does not match {bytes} encoded bytes"
            ),
            Self::UnalignedColumns {
                cols,
                block_elements,
            } => write!(
                f,
                "quantized matrix has {cols} columns, not a multiple of {block_elements}"
            ),
            Self::ArithmeticOverflow => write!(f, "quantized length arithmetic overflows"),
        }
    }
}
impl std::error::Error for QuantError {}

/// Decode IEEE 754 binary16 bits to `f32`, including signed zero, subnormals,
/// infinities and NaN. Pure arithmetic; no lookup table or external dependency.
pub fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = if bits & 0x8000 == 0 { 1.0 } else { -1.0 };
    let exponent = i32::from((bits >> 10) & 0x1f);
    let mantissa = f64::from(bits & 0x03ff);
    let magnitude = if exponent == 0 {
        mantissa * 2f64.powi(-24)
    } else if exponent == 31 {
        if mantissa == 0. {
            f64::INFINITY
        } else {
            f64::NAN
        }
    } else {
        (1. + mantissa / 1024.) * 2f64.powi(exponent - 15)
    };
    (sign * magnitude) as f32
}

fn f16_at(bytes: &[u8], offset: usize) -> f32 {
    f16_bits_to_f32(u16::from_le_bytes([bytes[offset], bytes[offset + 1]]))
}

/// Number of encoded bytes for `cols` values of `format`.
pub fn row_bytes(format: QuantType, cols: usize) -> Result<usize, QuantError> {
    if cols % QK != 0 {
        return Err(QuantError::UnalignedColumns {
            cols,
            block_elements: QK,
        });
    }
    (cols / QK)
        .checked_mul(format.block_bytes())
        .ok_or(QuantError::ArithmeticOverflow)
}

fn block_count(format: QuantType, bytes: usize) -> Result<usize, QuantError> {
    if bytes % format.block_bytes() != 0 {
        return Err(QuantError::InvalidRowLength {
            format,
            bytes,
            block_bytes: format.block_bytes(),
        });
    }
    Ok(bytes / format.block_bytes())
}

/// Decode one Q4_0 block. `block` must be exactly [`Q4_0_BLOCK_BYTES`] bytes.
pub fn decode_q4_0_block(block: &[u8]) -> Result<[f32; QK], QuantError> {
    if block.len() != Q4_0_BLOCK_BYTES {
        return Err(QuantError::InvalidRowLength {
            format: QuantType::Q4_0,
            bytes: block.len(),
            block_bytes: Q4_0_BLOCK_BYTES,
        });
    }
    let scale = f16_at(block, 0);
    let mut values = [0f32; QK];
    for (index, &packed) in block[2..].iter().enumerate() {
        let low = i32::from(packed & 0x0f) - 8;
        let high = i32::from(packed >> 4) - 8;
        values[index] = scale * low as f32;
        values[index + QK / 2] = scale * high as f32;
    }
    Ok(values)
}

/// Decode one Q8_0 block. `block` must be exactly [`Q8_0_BLOCK_BYTES`] bytes.
pub fn decode_q8_0_block(block: &[u8]) -> Result<[f32; QK], QuantError> {
    if block.len() != Q8_0_BLOCK_BYTES {
        return Err(QuantError::InvalidRowLength {
            format: QuantType::Q8_0,
            bytes: block.len(),
            block_bytes: Q8_0_BLOCK_BYTES,
        });
    }
    let scale = f16_at(block, 0);
    let mut values = [0f32; QK];
    for (index, &quantized) in block[2..].iter().enumerate() {
        values[index] = scale * f32::from(quantized as i8);
    }
    Ok(values)
}

/// Decode a packed row into `out`. The row must describe exactly `out.len()`
/// values and be block-aligned.
pub fn dequantize(format: QuantType, row: &[u8], out: &mut [f32]) -> Result<(), QuantError> {
    let blocks = block_count(format, row.len())?;
    let elements = blocks
        .checked_mul(QK)
        .ok_or(QuantError::ArithmeticOverflow)?;
    if out.len() != elements {
        return Err(QuantError::LengthMismatch {
            expected: elements,
            actual: out.len(),
        });
    }
    for (index, chunk) in row.chunks_exact(format.block_bytes()).enumerate() {
        let decoded = match format {
            QuantType::Q4_0 => decode_q4_0_block(chunk)?,
            QuantType::Q8_0 => decode_q8_0_block(chunk)?,
        };
        out[index * QK..(index + 1) * QK].copy_from_slice(&decoded);
    }
    Ok(())
}

/// Dot product of one packed row with an f32 vector. Products are accumulated
/// in f64 and rounded once to f32, independent of block order.
pub fn dot(format: QuantType, row: &[u8], x: &[f32]) -> Result<f32, QuantError> {
    let blocks = block_count(format, row.len())?;
    let elements = blocks
        .checked_mul(QK)
        .ok_or(QuantError::ArithmeticOverflow)?;
    if x.len() != elements {
        return Err(QuantError::LengthMismatch {
            expected: elements,
            actual: x.len(),
        });
    }
    let mut sum = 0f64;
    for (index, chunk) in row.chunks_exact(format.block_bytes()).enumerate() {
        let decoded = match format {
            QuantType::Q4_0 => decode_q4_0_block(chunk)?,
            QuantType::Q8_0 => decode_q8_0_block(chunk)?,
        };
        for (value, &input) in decoded.iter().zip(&x[index * QK..(index + 1) * QK]) {
            sum += f64::from(*value) * f64::from(input);
        }
    }
    Ok(sum as f32)
}

/// Quantized matrix-vector product. `matrix` holds `rows` block-aligned packed
/// rows of `cols` values each; `out[row] = dot(row, x)`. Every row is validated
/// before any output is written.
pub fn matvec(
    format: QuantType,
    matrix: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<(), QuantError> {
    let row_bytes = row_bytes(format, cols)?;
    let expected = rows
        .checked_mul(row_bytes)
        .ok_or(QuantError::ArithmeticOverflow)?;
    if matrix.len() != expected {
        return Err(QuantError::InvalidMatrix {
            rows,
            cols,
            bytes: matrix.len(),
        });
    }
    if x.len() != cols {
        return Err(QuantError::LengthMismatch {
            expected: cols,
            actual: x.len(),
        });
    }
    if out.len() != rows {
        return Err(QuantError::LengthMismatch {
            expected: rows,
            actual: out.len(),
        });
    }
    if row_bytes == 0 {
        out.fill(0.);
        return Ok(());
    }
    for (row, target) in out.iter_mut().enumerate() {
        let start = row
            .checked_mul(row_bytes)
            .ok_or(QuantError::ArithmeticOverflow)?;
        *target = dot(format, &matrix[start..start + row_bytes], x)?;
    }
    Ok(())
}

/// Convenience wrappers for the two supported formats.
pub fn dot_q4_0(row: &[u8], x: &[f32]) -> Result<f32, QuantError> {
    dot(QuantType::Q4_0, row, x)
}
pub fn dot_q8_0(row: &[u8], x: &[f32]) -> Result<f32, QuantError> {
    dot(QuantType::Q8_0, row, x)
}
pub fn matvec_q4_0(
    matrix: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<(), QuantError> {
    matvec(QuantType::Q4_0, matrix, rows, cols, x, out)
}
pub fn matvec_q8_0(
    matrix: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<(), QuantError> {
    matvec(QuantType::Q8_0, matrix, rows, cols, x, out)
}

/// Borrowed packed matrix with `rows` rows of `cols` values. Construction
/// validates block alignment, shape arithmetic and the exact byte length, so
/// later products need no reinterpretation of the packed storage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QuantizedMatrix<'a> {
    format: QuantType,
    rows: usize,
    cols: usize,
    bytes: &'a [u8],
}
impl<'a> QuantizedMatrix<'a> {
    pub fn new(
        format: QuantType,
        rows: usize,
        cols: usize,
        bytes: &'a [u8],
    ) -> Result<Self, QuantError> {
        let row_bytes = row_bytes(format, cols)?;
        let expected = rows
            .checked_mul(row_bytes)
            .ok_or(QuantError::ArithmeticOverflow)?;
        if bytes.len() != expected {
            return Err(QuantError::InvalidMatrix {
                rows,
                cols,
                bytes: bytes.len(),
            });
        }
        Ok(Self {
            format,
            rows,
            cols,
            bytes,
        })
    }
    pub fn format(&self) -> QuantType {
        self.format
    }
    pub fn rows(&self) -> usize {
        self.rows
    }
    pub fn cols(&self) -> usize {
        self.cols
    }
    pub fn bytes(&self) -> &'a [u8] {
        self.bytes
    }
    /// `out[row] = dot(row, x)`; lengths and packed rows were validated at
    /// construction, and the whole shape is checked again before writing.
    pub fn matvec(&self, x: &[f32], out: &mut [f32]) -> Result<(), QuantError> {
        matvec(self.format, self.bytes, self.rows, self.cols, x, out)
    }
}
