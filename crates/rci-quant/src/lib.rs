//! Explicit GGUF quantization block formats and scalar decoders.
//!
//! This crate owns the byte-level contracts for the block formats used by GGUF
//! files. The packed formats use 32-element blocks; additional unquantized
//! [`QuantType::F32`], [`QuantType::F16`] and [`QuantType::BF16`] formats store
//! one element per block so that tensors whose row width is not block-aligned
//! can still travel through the same packed-matrix path. Q4_0 stores an IEEE
//! binary16 scale then 16 packed bytes (low nibbles are elements 0..16, high
//! nibbles are elements 16..32, offset by -8). Q4_1 adds a binary16 minimum and
//! scales raw nibbles without an offset. Q5_0/Q5_1 add four high-bit bytes to
//! the Q4 layouts; Q5_0 offsets the five-bit code by -16, Q5_1 scales it and
//! adds a minimum. Q8_0 stores one binary16 scale followed by 32 signed bytes.
//! Dequantization and dot products are scalar references for later
//! lookup-table or SIMD kernels. No model, tensor or dispatch integration is
//! implied.

#![deny(unsafe_code)]

use std::sync::Arc;

/// Elements in one supported quantization block.
pub const QK: usize = 32;
pub const Q4_0_BLOCK_BYTES: usize = 2 + QK / 2;
pub const Q4_1_BLOCK_BYTES: usize = 2 + 2 + QK / 2;
pub const Q5_0_BLOCK_BYTES: usize = 2 + 4 + QK / 2;
pub const Q5_1_BLOCK_BYTES: usize = 2 + 2 + 4 + QK / 2;
pub const Q8_0_BLOCK_BYTES: usize = 2 + QK;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantType {
    /// Unquantized little-endian IEEE 754 binary32, one element per block.
    F32,
    /// Unquantized little-endian IEEE 754 binary16, one element per block.
    F16,
    /// Unquantized little-endian bfloat16, one element per block.
    BF16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
}

impl QuantType {
    /// Elements per encoded block. This is one for the unquantized formats and
    /// [`QK`] for every quantized format.
    pub const fn block_elements(self) -> usize {
        match self {
            Self::F32 | Self::F16 | Self::BF16 => 1,
            Self::Q4_0 | Self::Q4_1 | Self::Q5_0 | Self::Q5_1 | Self::Q8_0 => QK,
        }
    }
    pub const fn block_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::BF16 => 2,
            Self::Q4_0 => Q4_0_BLOCK_BYTES,
            Self::Q4_1 => Q4_1_BLOCK_BYTES,
            Self::Q5_0 => Q5_0_BLOCK_BYTES,
            Self::Q5_1 => Q5_1_BLOCK_BYTES,
            Self::Q8_0 => Q8_0_BLOCK_BYTES,
        }
    }
    /// Whether this format stores one unquantized element per block.
    const fn is_unquantized(self) -> bool {
        matches!(self, Self::F32 | Self::F16 | Self::BF16)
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
    let block_elements = format.block_elements();
    if cols % block_elements != 0 {
        return Err(QuantError::UnalignedColumns {
            cols,
            block_elements,
        });
    }
    (cols / block_elements)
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

/// Decode one Q4_1 block. `block` must be exactly [`Q4_1_BLOCK_BYTES`] bytes.
pub fn decode_q4_1_block(block: &[u8]) -> Result<[f32; QK], QuantError> {
    if block.len() != Q4_1_BLOCK_BYTES {
        return Err(QuantError::InvalidRowLength {
            format: QuantType::Q4_1,
            bytes: block.len(),
            block_bytes: Q4_1_BLOCK_BYTES,
        });
    }
    let scale = f16_at(block, 0);
    let minimum = f16_at(block, 2);
    let mut values = [0f32; QK];
    for (index, &packed) in block[4..].iter().enumerate() {
        let low = f32::from(packed & 0x0f);
        let high = f32::from(packed >> 4);
        values[index] = scale * low + minimum;
        values[index + QK / 2] = scale * high + minimum;
    }
    Ok(values)
}

/// Decode one Q5_0 block. `block` must be exactly [`Q5_0_BLOCK_BYTES`] bytes.
pub fn decode_q5_0_block(block: &[u8]) -> Result<[f32; QK], QuantError> {
    if block.len() != Q5_0_BLOCK_BYTES {
        return Err(QuantError::InvalidRowLength {
            format: QuantType::Q5_0,
            bytes: block.len(),
            block_bytes: Q5_0_BLOCK_BYTES,
        });
    }
    let scale = f16_at(block, 0);
    let high_bits = u32::from_le_bytes([block[2], block[3], block[4], block[5]]);
    let mut values = [0f32; QK];
    for (index, &packed) in block[6..].iter().enumerate() {
        let low = i32::from(packed & 0x0f) | ((((high_bits >> index) & 1) as i32) << 4);
        let high = i32::from(packed >> 4) | ((((high_bits >> (index + QK / 2)) & 1) as i32) << 4);
        values[index] = scale * (low - 16) as f32;
        values[index + QK / 2] = scale * (high - 16) as f32;
    }
    Ok(values)
}

/// Decode one Q5_1 block. `block` must be exactly [`Q5_1_BLOCK_BYTES`] bytes.
pub fn decode_q5_1_block(block: &[u8]) -> Result<[f32; QK], QuantError> {
    if block.len() != Q5_1_BLOCK_BYTES {
        return Err(QuantError::InvalidRowLength {
            format: QuantType::Q5_1,
            bytes: block.len(),
            block_bytes: Q5_1_BLOCK_BYTES,
        });
    }
    let scale = f16_at(block, 0);
    let minimum = f16_at(block, 2);
    let high_bits = u32::from_le_bytes([block[4], block[5], block[6], block[7]]);
    let mut values = [0f32; QK];
    for (index, &packed) in block[8..].iter().enumerate() {
        let low = i32::from(packed & 0x0f) | ((((high_bits >> index) & 1) as i32) << 4);
        let high = i32::from(packed >> 4) | ((((high_bits >> (index + QK / 2)) & 1) as i32) << 4);
        values[index] = scale * low as f32 + minimum;
        values[index + QK / 2] = scale * high as f32 + minimum;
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

fn decode_block(format: QuantType, block: &[u8]) -> Result<[f32; QK], QuantError> {
    match format {
        QuantType::Q4_0 => decode_q4_0_block(block),
        QuantType::Q4_1 => decode_q4_1_block(block),
        QuantType::Q5_0 => decode_q5_0_block(block),
        QuantType::Q5_1 => decode_q5_1_block(block),
        QuantType::Q8_0 => decode_q8_0_block(block),
        QuantType::F32 | QuantType::F16 | QuantType::BF16 => {
            unreachable!(
                "unquantized formats have one element per block and are decoded separately"
            )
        }
    }
}

fn unquantized_at(format: QuantType, bytes: &[u8]) -> f32 {
    match format {
        QuantType::F32 => f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
        QuantType::F16 => f16_bits_to_f32(u16::from_le_bytes([bytes[0], bytes[1]])),
        QuantType::BF16 => {
            f32::from_bits(u32::from(u16::from_le_bytes([bytes[0], bytes[1]])) << 16)
        }
        _ => unreachable!("only unquantized formats use this decoder"),
    }
}

/// Decode a packed row into `out`. The row must describe exactly `out.len()`
/// values and be block-aligned.
pub fn dequantize(format: QuantType, row: &[u8], out: &mut [f32]) -> Result<(), QuantError> {
    let blocks = block_count(format, row.len())?;
    let elements = blocks
        .checked_mul(format.block_elements())
        .ok_or(QuantError::ArithmeticOverflow)?;
    if out.len() != elements {
        return Err(QuantError::LengthMismatch {
            expected: elements,
            actual: out.len(),
        });
    }
    if format.is_unquantized() {
        for (value, chunk) in out.iter_mut().zip(row.chunks_exact(format.block_bytes())) {
            *value = unquantized_at(format, chunk);
        }
        return Ok(());
    }
    let block_elements = format.block_elements();
    for (index, chunk) in row.chunks_exact(format.block_bytes()).enumerate() {
        let decoded = decode_block(format, chunk)?;
        let start = index * block_elements;
        out[start..start + block_elements].copy_from_slice(&decoded);
    }
    Ok(())
}

/// Dot product of one packed row with an f32 vector. Products are accumulated
/// in f64 and rounded once to f32, independent of block order.
pub fn dot(format: QuantType, row: &[u8], x: &[f32]) -> Result<f32, QuantError> {
    let blocks = block_count(format, row.len())?;
    let elements = blocks
        .checked_mul(format.block_elements())
        .ok_or(QuantError::ArithmeticOverflow)?;
    if x.len() != elements {
        return Err(QuantError::LengthMismatch {
            expected: elements,
            actual: x.len(),
        });
    }
    let mut sum = 0f64;
    if format.is_unquantized() {
        for (chunk, &input) in row.chunks_exact(format.block_bytes()).zip(x) {
            sum += f64::from(unquantized_at(format, chunk)) * f64::from(input);
        }
        return Ok(sum as f32);
    }
    let block_elements = format.block_elements();
    for (index, chunk) in row.chunks_exact(format.block_bytes()).enumerate() {
        let decoded = decode_block(format, chunk)?;
        let start = index * block_elements;
        for (value, &input) in decoded.iter().zip(&x[start..start + block_elements]) {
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

/// Fused quantized matrix-matrix product. `matrix` holds `rows` block-aligned
/// packed rows of `cols` values; `x` is contiguous `[tokens, cols]`; `out` is
/// `[tokens, rows]`. Each packed block is decoded once per row and accumulated
/// across all tokens, unlike repeated [`matvec`] calls. Per-token accumulation
/// order matches [`dot`], and every shape is validated before writing.
pub fn matmul(
    format: QuantType,
    matrix: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    tokens: usize,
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
    let input_elements = tokens
        .checked_mul(cols)
        .ok_or(QuantError::ArithmeticOverflow)?;
    if x.len() != input_elements {
        return Err(QuantError::LengthMismatch {
            expected: input_elements,
            actual: x.len(),
        });
    }
    let output_elements = tokens
        .checked_mul(rows)
        .ok_or(QuantError::ArithmeticOverflow)?;
    if out.len() != output_elements {
        return Err(QuantError::LengthMismatch {
            expected: output_elements,
            actual: out.len(),
        });
    }
    if row_bytes == 0 || tokens == 0 {
        out.fill(0.);
        return Ok(());
    }
    let mut sums = vec![0f64; tokens];
    if format.is_unquantized() {
        for row in 0..rows {
            sums.fill(0.);
            let start = row
                .checked_mul(row_bytes)
                .ok_or(QuantError::ArithmeticOverflow)?;
            let packed = &matrix[start..start + row_bytes];
            for (column, chunk) in packed.chunks_exact(format.block_bytes()).enumerate() {
                let value = f64::from(unquantized_at(format, chunk));
                for (token, sum) in sums.iter_mut().enumerate() {
                    let index = token
                        .checked_mul(cols)
                        .and_then(|base| base.checked_add(column))
                        .ok_or(QuantError::ArithmeticOverflow)?;
                    *sum += value * f64::from(x[index]);
                }
            }
            for (token, &sum) in sums.iter().enumerate() {
                out[token * rows + row] = sum as f32;
            }
        }
        return Ok(());
    }
    let block_bytes = format.block_bytes();
    let block_elements = format.block_elements();
    for row in 0..rows {
        sums.fill(0.);
        let start = row
            .checked_mul(row_bytes)
            .ok_or(QuantError::ArithmeticOverflow)?;
        let packed = &matrix[start..start + row_bytes];
        for (block, chunk) in packed.chunks_exact(block_bytes).enumerate() {
            let decoded = decode_block(format, chunk)?;
            let column = block
                .checked_mul(block_elements)
                .ok_or(QuantError::ArithmeticOverflow)?;
            for (element, &value) in decoded.iter().enumerate() {
                let input_column = column
                    .checked_add(element)
                    .ok_or(QuantError::ArithmeticOverflow)?;
                let value = f64::from(value);
                for (token, sum) in sums.iter_mut().enumerate() {
                    let index = token
                        .checked_mul(cols)
                        .and_then(|base| base.checked_add(input_column))
                        .ok_or(QuantError::ArithmeticOverflow)?;
                    *sum += value * f64::from(x[index]);
                }
            }
        }
        for (token, &sum) in sums.iter().enumerate() {
            out[token * rows + row] = sum as f32;
        }
    }
    Ok(())
}

/// Convenience wrappers for every supported format.
pub fn dot_f32(row: &[u8], x: &[f32]) -> Result<f32, QuantError> {
    dot(QuantType::F32, row, x)
}
pub fn dot_f16(row: &[u8], x: &[f32]) -> Result<f32, QuantError> {
    dot(QuantType::F16, row, x)
}
pub fn dot_bf16(row: &[u8], x: &[f32]) -> Result<f32, QuantError> {
    dot(QuantType::BF16, row, x)
}
pub fn dot_q4_0(row: &[u8], x: &[f32]) -> Result<f32, QuantError> {
    dot(QuantType::Q4_0, row, x)
}
pub fn dot_q4_1(row: &[u8], x: &[f32]) -> Result<f32, QuantError> {
    dot(QuantType::Q4_1, row, x)
}
pub fn dot_q5_0(row: &[u8], x: &[f32]) -> Result<f32, QuantError> {
    dot(QuantType::Q5_0, row, x)
}
pub fn dot_q5_1(row: &[u8], x: &[f32]) -> Result<f32, QuantError> {
    dot(QuantType::Q5_1, row, x)
}
pub fn dot_q8_0(row: &[u8], x: &[f32]) -> Result<f32, QuantError> {
    dot(QuantType::Q8_0, row, x)
}
pub fn matvec_f32(
    matrix: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<(), QuantError> {
    matvec(QuantType::F32, matrix, rows, cols, x, out)
}
pub fn matvec_f16(
    matrix: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<(), QuantError> {
    matvec(QuantType::F16, matrix, rows, cols, x, out)
}
pub fn matvec_bf16(
    matrix: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<(), QuantError> {
    matvec(QuantType::BF16, matrix, rows, cols, x, out)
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
pub fn matvec_q4_1(
    matrix: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<(), QuantError> {
    matvec(QuantType::Q4_1, matrix, rows, cols, x, out)
}
pub fn matvec_q5_0(
    matrix: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<(), QuantError> {
    matvec(QuantType::Q5_0, matrix, rows, cols, x, out)
}
pub fn matvec_q5_1(
    matrix: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<(), QuantError> {
    matvec(QuantType::Q5_1, matrix, rows, cols, x, out)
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

pub fn matmul_f32(
    matrix: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    tokens: usize,
    out: &mut [f32],
) -> Result<(), QuantError> {
    matmul(QuantType::F32, matrix, rows, cols, x, tokens, out)
}
pub fn matmul_f16(
    matrix: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    tokens: usize,
    out: &mut [f32],
) -> Result<(), QuantError> {
    matmul(QuantType::F16, matrix, rows, cols, x, tokens, out)
}
pub fn matmul_bf16(
    matrix: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    tokens: usize,
    out: &mut [f32],
) -> Result<(), QuantError> {
    matmul(QuantType::BF16, matrix, rows, cols, x, tokens, out)
}
pub fn matmul_q4_0(
    matrix: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    tokens: usize,
    out: &mut [f32],
) -> Result<(), QuantError> {
    matmul(QuantType::Q4_0, matrix, rows, cols, x, tokens, out)
}
pub fn matmul_q4_1(
    matrix: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    tokens: usize,
    out: &mut [f32],
) -> Result<(), QuantError> {
    matmul(QuantType::Q4_1, matrix, rows, cols, x, tokens, out)
}
pub fn matmul_q5_0(
    matrix: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    tokens: usize,
    out: &mut [f32],
) -> Result<(), QuantError> {
    matmul(QuantType::Q5_0, matrix, rows, cols, x, tokens, out)
}
pub fn matmul_q5_1(
    matrix: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    tokens: usize,
    out: &mut [f32],
) -> Result<(), QuantError> {
    matmul(QuantType::Q5_1, matrix, rows, cols, x, tokens, out)
}
pub fn matmul_q8_0(
    matrix: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    tokens: usize,
    out: &mut [f32],
) -> Result<(), QuantError> {
    matmul(QuantType::Q8_0, matrix, rows, cols, x, tokens, out)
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

/// Owned packed matrix for queueing or sharing across threads.
///
/// Construction performs the same validation as [`QuantizedMatrix::new`]. The
/// byte storage is reference-counted and immutable, so [`Self::clone`] is cheap
/// and [`Self::as_matrix`] never copies the payload.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OwnedQuantizedMatrix {
    format: QuantType,
    rows: usize,
    cols: usize,
    bytes: Arc<[u8]>,
}
impl OwnedQuantizedMatrix {
    pub fn new(
        format: QuantType,
        rows: usize,
        cols: usize,
        bytes: Vec<u8>,
    ) -> Result<Self, QuantError> {
        QuantizedMatrix::new(format, rows, cols, &bytes)?;
        Ok(Self::from_bytes(format, rows, cols, Arc::from(bytes)))
    }
    pub fn from_arc(
        format: QuantType,
        rows: usize,
        cols: usize,
        bytes: Arc<[u8]>,
    ) -> Result<Self, QuantError> {
        QuantizedMatrix::new(format, rows, cols, &bytes)?;
        Ok(Self::from_bytes(format, rows, cols, bytes))
    }
    fn from_bytes(format: QuantType, rows: usize, cols: usize, bytes: Arc<[u8]>) -> Self {
        Self {
            format,
            rows,
            cols,
            bytes,
        }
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
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }
    pub fn as_matrix(&self) -> QuantizedMatrix<'_> {
        QuantizedMatrix {
            format: self.format,
            rows: self.rows,
            cols: self.cols,
            bytes: &self.bytes,
        }
    }
}
