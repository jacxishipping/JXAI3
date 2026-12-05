//! FP32 scalar references. Accumulation follows increasing reduction index in
//! f32, without explicit fused multiply-add. NaN and infinity follow IEEE
//! arithmetic, except softmax, whose explicit logit/mask contract rejects NaN,
//! positive infinity and nonempty fully masked vectors.

use crate::KernelError;
use crate::validation;
use rci_tensor::{TensorView, TensorViewMut};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinaryOp {
    Add,
    Multiply,
}

/// Rank-one elementwise addition or multiplication, without implicit broadcasting.
pub fn elementwise(
    operation: BinaryOp,
    a: &TensorView<'_, f32>,
    b: &TensorView<'_, f32>,
    out: &mut TensorViewMut<'_, f32>,
) -> Result<(), KernelError> {
    let n = validation::vectors(
        "elementwise",
        &[
            (a.metadata(), "a"),
            (b.metadata(), "b"),
            (out.metadata(), "out"),
        ],
    )?;
    for i in 0..n {
        let a = *a.get(&[i]).expect("validated vector index");
        let b = *b.get(&[i]).expect("validated vector index");
        *out.get_mut(&[i]).expect("validated output index") = match operation {
            BinaryOp::Add => a + b,
            BinaryOp::Multiply => a * b,
        };
    }
    Ok(())
}

/// Rank-one scaling. The scale may be any f32 value.
pub fn scale(
    input: &TensorView<'_, f32>,
    factor: f32,
    out: &mut TensorViewMut<'_, f32>,
) -> Result<(), KernelError> {
    let n = validation::vectors(
        "scale",
        &[(input.metadata(), "input"), (out.metadata(), "out")],
    )?;
    for i in 0..n {
        *out.get_mut(&[i]).expect("validated output index") =
            *input.get(&[i]).expect("validated vector index") * factor;
    }
    Ok(())
}

/// Dot product of rank-one tensors. Empty vectors return positive zero.
pub fn dot(a: &TensorView<'_, f32>, b: &TensorView<'_, f32>) -> Result<f32, KernelError> {
    let n = validation::vectors("dot", &[(a.metadata(), "a"), (b.metadata(), "b")])?;
    let mut sum = 0.0f32;
    for i in 0..n {
        sum += *a.get(&[i]).expect("validated vector index")
            * *b.get(&[i]).expect("validated vector index");
    }
    Ok(sum)
}

/// Overwrite `C[M,N] = A[M,K] * B[K,N]`. Supports transposed/padded views.
/// K=0 overwrites C with zero. M=0 or N=0 performs no writes.
pub fn gemm(
    a: &TensorView<'_, f32>,
    b: &TensorView<'_, f32>,
    out: &mut TensorViewMut<'_, f32>,
) -> Result<(), KernelError> {
    let (m, k, n) = validation::gemm(a.metadata(), b.metadata(), out.metadata())?;
    // Avoid iterating huge unused dimensions when an output axis is empty.
    if m == 0 || n == 0 {
        return Ok(());
    }
    for i in 0..m {
        for j in 0..n {
            let mut sum = 0.0f32;
            for p in 0..k {
                sum += *a.get(&[i, p]).expect("validated matrix index")
                    * *b.get(&[p, j]).expect("validated matrix index");
            }
            *out.get_mut(&[i, j]).expect("validated output index") = sum;
        }
    }
    Ok(())
}

/// Overwrite `y[M] = A[M,K] * x[K]`. K=0 writes zero, M=0 writes nothing.
pub fn gemv(
    a: &TensorView<'_, f32>,
    x: &TensorView<'_, f32>,
    out: &mut TensorViewMut<'_, f32>,
) -> Result<(), KernelError> {
    let (m, k) = validation::gemv(a.metadata(), x.metadata(), out.metadata())?;
    for i in 0..m {
        let mut sum = 0.0f32;
        for p in 0..k {
            sum += *a.get(&[i, p]).expect("validated matrix index")
                * *x.get(&[p]).expect("validated vector index");
        }
        *out.get_mut(&[i]).expect("validated output index") = sum;
    }
    Ok(())
}

/// Rank-one weighted RMSNorm: `y[i] = (x[i] / sqrt(mean(x²)+epsilon)) * weight[i]`.
/// Epsilon must be finite and positive. Empty vectors are a no-op after validation.
/// Squaring/summing is f32; large inputs may overflow, as in the scalar oracle.
pub fn rms_norm(
    input: &TensorView<'_, f32>,
    weight: &TensorView<'_, f32>,
    epsilon: f32,
    out: &mut TensorViewMut<'_, f32>,
) -> Result<(), KernelError> {
    validation::epsilon(epsilon)?;
    let n = validation::vectors(
        "rms_norm",
        &[
            (input.metadata(), "input"),
            (weight.metadata(), "weight"),
            (out.metadata(), "out"),
        ],
    )?;
    if n == 0 {
        return Ok(());
    }
    let mean_square = dot(input, input)? / n as f32;
    let inverse_rms = 1.0 / (mean_square + epsilon).sqrt();
    for i in 0..n {
        *out.get_mut(&[i]).expect("validated output index") =
            (*input.get(&[i]).expect("validated vector index") * inverse_rms)
                * *weight.get(&[i]).expect("validated vector index");
    }
    Ok(())
}

/// Copy table rows `[vocabulary, width]` into output `[ids.len(), width]`.
/// IDs are checked integer indices, never reinterpreted floating-point values.
/// Every ID is validated before any writes, even when width is zero.
pub fn embedding(
    table: &TensorView<'_, f32>,
    ids: &[u32],
    out: &mut TensorViewMut<'_, f32>,
) -> Result<(), KernelError> {
    let (tokens, width) = validation::embedding(table.metadata(), ids, out.metadata())?;
    if width == 0 {
        return Ok(());
    }
    for (i, &id) in ids.iter().enumerate().take(tokens) {
        let row = usize::try_from(id).expect("validated embedding ID");
        for j in 0..width {
            *out.get_mut(&[i, j]).expect("validated output index") =
                *table.get(&[row, j]).expect("validated table index");
        }
    }
    Ok(())
}

pub(crate) fn silu_value(x: f32) -> f32 {
    if x == f32::NEG_INFINITY {
        return -0.0;
    }
    if x >= 0.0 {
        x / (1.0 + (-x).exp())
    } else {
        let exponential = x.exp();
        (x * exponential) / (1.0 + exponential)
    }
}

/// Rank-one SiLU, `x * sigmoid(x)`, using sign-dependent exponential evaluation.
/// Negative infinity maps to negative zero; positive infinity and NaN propagate.
pub fn silu(
    input: &TensorView<'_, f32>,
    out: &mut TensorViewMut<'_, f32>,
) -> Result<(), KernelError> {
    let n = validation::vectors(
        "silu",
        &[(input.metadata(), "input"), (out.metadata(), "out")],
    )?;
    for i in 0..n {
        *out.get_mut(&[i]).expect("validated output index") =
            silu_value(*input.get(&[i]).expect("validated vector index"));
    }
    Ok(())
}

/// Rank-one SwiGLU: `silu(gate[i]) * up[i]`, without concatenation or broadcasting.
pub fn swiglu(
    gate: &TensorView<'_, f32>,
    up: &TensorView<'_, f32>,
    out: &mut TensorViewMut<'_, f32>,
) -> Result<(), KernelError> {
    let n = validation::vectors(
        "swiglu",
        &[
            (gate.metadata(), "gate"),
            (up.metadata(), "up"),
            (out.metadata(), "out"),
        ],
    )?;
    for i in 0..n {
        *out.get_mut(&[i]).expect("validated output index") =
            silu_value(*gate.get(&[i]).expect("validated vector index"))
                * *up.get(&[i]).expect("validated vector index");
    }
    Ok(())
}

/// Rank-one softmax using max subtraction and increasing-index f32 summation.
/// Accepts finite logits and negative-infinity masks. Rejects NaN, positive
/// infinity and nonempty fully masked input before any write. Empty is a no-op.
pub fn softmax(
    input: &TensorView<'_, f32>,
    out: &mut TensorViewMut<'_, f32>,
) -> Result<(), KernelError> {
    let (n, maximum) = validation::softmax(input, out.metadata())?;
    let mut sum = 0.0f32;
    for i in 0..n {
        sum += (*input.get(&[i]).expect("validated vector index") - maximum).exp();
    }
    for i in 0..n {
        *out.get_mut(&[i]).expect("validated output index") =
            (*input.get(&[i]).expect("validated vector index") - maximum).exp() / sum;
    }
    Ok(())
}

/// Rotate the first configured channels of [tokens, heads, head_width].
/// Frequency/angle/trigonometry use f64, then coefficients are rounded to f32;
/// output products and sums are f32. Nonfinite input channels follow IEEE arithmetic.
/// No scratch allocation; all shape/position checks precede output writes.
pub fn rope(
    input: &TensorView<'_, f32>,
    positions: crate::rope::RopePositions<'_>,
    config: crate::rope::RopeConfig,
    out: &mut TensorViewMut<'_, f32>,
) -> Result<(), KernelError> {
    let [tokens, heads, width] =
        validation::rope(input.metadata(), positions, config, out.metadata())?;
    if tokens == 0 || heads == 0 {
        return Ok(());
    }
    let rotary = config.rotary_width();
    for token in 0..tokens {
        let position = f64::from(positions.at(token)) / f64::from(config.position_scale());
        for pair in 0..rotary / 2 {
            let frequency = f64::from(config.base()).powf(-2.0 * pair as f64 / rotary as f64)
                * f64::from(config.frequency_scale(pair));
            let (sin, cos) = (position * frequency).sin_cos();
            let amplitude = f64::from(config.amplitude());
            let (sin, cos) = ((sin * amplitude) as f32, (cos * amplitude) as f32);
            let (first, second) = match config.layout() {
                crate::rope::RopeLayout::Interleaved => (2 * pair, 2 * pair + 1),
                crate::rope::RopeLayout::SplitHalf => (pair, pair + rotary / 2),
            };
            for head in 0..heads {
                let a = *input
                    .get(&[token, head, first])
                    .expect("validated RoPE index");
                let b = *input
                    .get(&[token, head, second])
                    .expect("validated RoPE index");
                *out.get_mut(&[token, head, first])
                    .expect("validated RoPE output") = a * cos - b * sin;
                *out.get_mut(&[token, head, second])
                    .expect("validated RoPE output") = a * sin + b * cos;
            }
        }
        for head in 0..heads {
            for channel in rotary..width {
                *out.get_mut(&[token, head, channel])
                    .expect("validated tail output") = *input
                    .get(&[token, head, channel])
                    .expect("validated tail index");
            }
        }
    }
    Ok(())
}
