use crate::{KernelError, QuantType};
use rci_tensor::TensorMetadata;

pub(crate) fn dimensions<'a>(
    metadata: &'a TensorMetadata,
    rank: usize,
    operand: &'static str,
) -> Result<&'a [usize], KernelError> {
    let actual = metadata.shape().rank();
    if actual != rank {
        return Err(KernelError::InvalidRank {
            operand,
            expected: rank,
            actual,
        });
    }
    Ok(metadata.shape().dimensions())
}

pub(crate) fn vectors(
    operation: &'static str,
    operands: &[(&TensorMetadata, &'static str)],
) -> Result<usize, KernelError> {
    let n = dimensions(operands[0].0, 1, operands[0].1)?[0];
    for &(metadata, name) in &operands[1..] {
        if dimensions(metadata, 1, name)?[0] != n {
            return Err(KernelError::ShapeMismatch { operation });
        }
    }
    Ok(n)
}
pub(crate) fn gemm(
    a: &TensorMetadata,
    b: &TensorMetadata,
    out: &TensorMetadata,
) -> Result<(usize, usize, usize), KernelError> {
    let a = dimensions(a, 2, "a")?;
    let (m, k) = (a[0], a[1]);
    let b = dimensions(b, 2, "b")?;
    let n = b[1];
    if b[0] != k || dimensions(out, 2, "out")? != [m, n] {
        return Err(KernelError::ShapeMismatch { operation: "gemm" });
    }
    Ok((m, k, n))
}
pub(crate) fn gemv(
    a: &TensorMetadata,
    x: &TensorMetadata,
    out: &TensorMetadata,
) -> Result<(usize, usize), KernelError> {
    let a = dimensions(a, 2, "a")?;
    let (m, k) = (a[0], a[1]);
    if dimensions(x, 1, "x")?[0] != k || dimensions(out, 1, "out")?[0] != m {
        return Err(KernelError::ShapeMismatch { operation: "gemv" });
    }
    Ok((m, k))
}
pub(crate) fn epsilon(epsilon: f32) -> Result<(), KernelError> {
    if !epsilon.is_finite() || epsilon <= 0.0 {
        return Err(KernelError::InvalidEpsilon);
    }
    Ok(())
}

/// Validate all IDs, including for a zero-width table, before any copying.
pub(crate) fn embedding(
    table: &TensorMetadata,
    ids: &[u32],
    out: &TensorMetadata,
) -> Result<(usize, usize), KernelError> {
    let table = dimensions(table, 2, "table")?;
    let (vocabulary, width) = (table[0], table[1]);
    if dimensions(out, 2, "out")? != [ids.len(), width] {
        return Err(KernelError::ShapeMismatch {
            operation: "embedding",
        });
    }
    for (index, &id) in ids.iter().enumerate() {
        if usize::try_from(id).map_or(true, |id| id >= vocabulary) {
            return Err(KernelError::InvalidEmbeddingId {
                index,
                id,
                vocabulary,
            });
        }
    }
    Ok((ids.len(), width))
}

/// Return length and maximum after checking the full vector without writes.
pub(crate) fn softmax(
    input: &rci_tensor::TensorView<'_, f32>,
    out: &TensorMetadata,
) -> Result<(usize, f32), KernelError> {
    let n = vectors("softmax", &[(input.metadata(), "input"), (out, "out")])?;
    let mut maximum = f32::NEG_INFINITY;
    for i in 0..n {
        let value = *input.get(&[i]).expect("validated vector index");
        if value.is_nan() || value == f32::INFINITY {
            return Err(KernelError::InvalidSoftmaxValue { index: i });
        }
        maximum = maximum.max(value);
    }
    if n != 0 && maximum == f32::NEG_INFINITY {
        return Err(KernelError::AllMaskedSoftmax);
    }
    Ok((n, maximum))
}

pub(crate) fn rope(
    input: &TensorMetadata,
    positions: crate::rope::RopePositions<'_>,
    config: crate::rope::RopeConfig,
    out: &TensorMetadata,
) -> Result<[usize; 3], KernelError> {
    let dims = config.validate(input.shape(), positions)?;
    if dimensions(out, 3, "out")? != dims {
        return Err(KernelError::ShapeMismatch { operation: "rope" });
    }
    Ok(dims)
}

pub(crate) fn matrices(
    operation: &'static str,
    operands: &[(&TensorMetadata, &'static str)],
) -> Result<(usize, usize), KernelError> {
    let dims = dimensions(operands[0].0, 2, operands[0].1)?;
    for &(metadata, name) in &operands[1..] {
        if dimensions(metadata, 2, name)? != dims {
            return Err(KernelError::ShapeMismatch { operation });
        }
    }
    Ok((dims[0], dims[1]))
}
pub(crate) fn rms_rows(
    input: &TensorMetadata,
    weight: &TensorMetadata,
    epsilon_value: f32,
    out: &TensorMetadata,
) -> Result<(usize, usize), KernelError> {
    epsilon(epsilon_value)?;
    let (rows, width) = matrices("rms_norm_rows", &[(input, "input"), (out, "out")])?;
    if dimensions(weight, 1, "weight")? != [width] {
        return Err(KernelError::ShapeMismatch {
            operation: "rms_norm_rows",
        });
    }
    Ok((rows, width))
}
pub(crate) fn reshape(input: &TensorMetadata, out: &TensorMetadata) -> Result<usize, KernelError> {
    if input.shape().elements() != out.shape().elements() {
        return Err(KernelError::ShapeMismatch {
            operation: "reshape",
        });
    }
    if input.layout() != rci_tensor::Layout::Contiguous
        || out.layout() != rci_tensor::Layout::Contiguous
    {
        return Err(KernelError::InvalidLayout {
            operation: "reshape",
        });
    }
    Ok(input.shape().elements())
}

/// Validate one packed row against a rank-one FP32 vector.
pub(crate) fn quantized_row(
    format: QuantType,
    row: &[u8],
    x: &TensorMetadata,
) -> Result<usize, KernelError> {
    let n = dimensions(x, 1, "x")?[0];
    if row.len() != rci_quant::row_bytes(format, n)? {
        return Err(KernelError::ShapeMismatch {
            operation: "quantized_dot",
        });
    }
    Ok(n)
}

/// Validate packed matrix bytes and rank-one FP32 input/output shapes.
pub(crate) fn quantized_matvec(
    format: QuantType,
    matrix: &[u8],
    rows: usize,
    cols: usize,
    x: &TensorMetadata,
    out: &TensorMetadata,
) -> Result<(), KernelError> {
    if dimensions(x, 1, "x")?[0] != cols || dimensions(out, 1, "out")?[0] != rows {
        return Err(KernelError::ShapeMismatch {
            operation: "quantized_matvec",
        });
    }
    let row_bytes = rci_quant::row_bytes(format, cols)?;
    let expected = rows
        .checked_mul(row_bytes)
        .ok_or(rci_quant::QuantError::ArithmeticOverflow)?;
    if matrix.len() != expected {
        return Err(KernelError::ShapeMismatch {
            operation: "quantized_matvec",
        });
    }
    Ok(())
}

/// Validate packed matrix bytes and rank-two FP32 input/output shapes.
pub(crate) fn quantized_matmul(
    format: QuantType,
    matrix: &[u8],
    rows: usize,
    cols: usize,
    x: &TensorMetadata,
    out: &TensorMetadata,
) -> Result<usize, KernelError> {
    let x = dimensions(x, 2, "x")?;
    let (tokens, width) = (x[0], x[1]);
    if width != cols || dimensions(out, 2, "out")? != [tokens, rows] {
        return Err(KernelError::ShapeMismatch {
            operation: "quantized_matmul",
        });
    }
    let row_bytes = rci_quant::row_bytes(format, cols)?;
    let expected = rows
        .checked_mul(row_bytes)
        .ok_or(rci_quant::QuantError::ArithmeticOverflow)?;
    if matrix.len() != expected {
        return Err(KernelError::ShapeMismatch {
            operation: "quantized_matmul",
        });
    }
    Ok(tokens)
}

/// Validate packed embedding bytes, output shape and every row ID before writes.
pub(crate) fn quantized_embedding(
    format: QuantType,
    matrix: &[u8],
    rows: usize,
    cols: usize,
    ids: &[u32],
    out: &TensorMetadata,
) -> Result<(), KernelError> {
    if dimensions(out, 2, "out")? != [ids.len(), cols] {
        return Err(KernelError::ShapeMismatch {
            operation: "quantized_embedding",
        });
    }
    let row_bytes = rci_quant::row_bytes(format, cols)?;
    let expected = rows
        .checked_mul(row_bytes)
        .ok_or(rci_quant::QuantError::ArithmeticOverflow)?;
    if matrix.len() != expected {
        return Err(KernelError::ShapeMismatch {
            operation: "quantized_embedding",
        });
    }
    for (index, &id) in ids.iter().enumerate() {
        if usize::try_from(id).map_or(true, |id| id >= rows) {
            return Err(KernelError::InvalidEmbeddingId {
                index,
                id,
                vocabulary: rows,
            });
        }
    }
    Ok(())
}
