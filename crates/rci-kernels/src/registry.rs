//! Deterministic dispatch over implementations actually compiled into this crate.
//! Registry construction detects process capabilities; callers cannot inject
//! synthetic capabilities or register a descriptor without an implementation.
//!
//! ```
//! use rci_kernels::registry::{KernelRegistry, Request};
//! use rci_tensor::{DType, TensorMetadata, TensorShape, TensorView};
//!
//! let registry = KernelRegistry::new();
//! let metadata = TensorMetadata::contiguous(DType::F32, TensorShape::new(&[3])?)?;
//! let a = TensorView::new(&[1., 2., 3.], metadata)?;
//! let result = registry.run(Request::Dot { a: &a, b: &a })?;
//! assert_eq!(result.scalar_value, Some(14.));
//! assert_eq!(result.report.selected.id, "scalar.f32.dot");
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

use crate::{KernelError, scalar, validation};
use rci_hardware::{Architecture, HardwareInfo};
use rci_tensor::{Layout, TensorMetadata, TensorView, TensorViewMut};
use serde::Serialize;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Operation {
    Add,
    Multiply,
    Scale,
    Dot,
    Gemm,
    Gemv,
    QuantizedDot,
    QuantizedMatvec,
    QuantizedMatmul,
    QuantizedEmbedding,
    RmsNorm,
    Embedding,
    Silu,
    SwiGlu,
    Softmax,
    Rope,
    CausalAttention,
    AddRows,
    RmsNormRows,
    SwiGluRows,
    Reshape,
}

/// Typed requests prevent scalar/quantized storage reinterpretation. Construction
/// borrows output exclusively; selection alone never writes it.
#[allow(clippy::large_enum_variant)]
pub enum Request<'a, 'data> {
    AddRows {
        a: &'a TensorView<'data, f32>,
        b: &'a TensorView<'data, f32>,
        out: &'a mut TensorViewMut<'data, f32>,
    },
    RmsNormRows {
        input: &'a TensorView<'data, f32>,
        weight: &'a TensorView<'data, f32>,
        epsilon: f32,
        out: &'a mut TensorViewMut<'data, f32>,
    },
    SwiGluRows {
        gate: &'a TensorView<'data, f32>,
        up: &'a TensorView<'data, f32>,
        out: &'a mut TensorViewMut<'data, f32>,
    },
    Reshape {
        input: &'a TensorView<'data, f32>,
        out: &'a mut TensorViewMut<'data, f32>,
    },
    CausalAttention {
        q: &'a TensorView<'data, f32>,
        k: &'a TensorView<'data, f32>,
        v: &'a TensorView<'data, f32>,
        config: crate::CausalConfig,
        workspace: &'a mut [f64],
        out: &'a mut TensorViewMut<'data, f32>,
    },
    Rope {
        input: &'a TensorView<'data, f32>,
        positions: crate::rope::RopePositions<'a>,
        config: crate::rope::RopeConfig,
        out: &'a mut TensorViewMut<'data, f32>,
    },
    Embedding {
        table: &'a TensorView<'data, f32>,
        ids: &'a [u32],
        out: &'a mut TensorViewMut<'data, f32>,
    },
    Silu {
        input: &'a TensorView<'data, f32>,
        out: &'a mut TensorViewMut<'data, f32>,
    },
    SwiGlu {
        gate: &'a TensorView<'data, f32>,
        up: &'a TensorView<'data, f32>,
        out: &'a mut TensorViewMut<'data, f32>,
    },
    Softmax {
        input: &'a TensorView<'data, f32>,
        out: &'a mut TensorViewMut<'data, f32>,
    },
    Add {
        a: &'a TensorView<'data, f32>,
        b: &'a TensorView<'data, f32>,
        out: &'a mut TensorViewMut<'data, f32>,
    },
    Multiply {
        a: &'a TensorView<'data, f32>,
        b: &'a TensorView<'data, f32>,
        out: &'a mut TensorViewMut<'data, f32>,
    },
    Scale {
        input: &'a TensorView<'data, f32>,
        factor: f32,
        out: &'a mut TensorViewMut<'data, f32>,
    },
    Dot {
        a: &'a TensorView<'data, f32>,
        b: &'a TensorView<'data, f32>,
    },
    Gemm {
        a: &'a TensorView<'data, f32>,
        b: &'a TensorView<'data, f32>,
        out: &'a mut TensorViewMut<'data, f32>,
    },
    Gemv {
        a: &'a TensorView<'data, f32>,
        x: &'a TensorView<'data, f32>,
        out: &'a mut TensorViewMut<'data, f32>,
    },
    /// Dot product of one packed row with a contiguous FP32 vector.
    QuantizedDot {
        format: crate::QuantType,
        row: &'a [u8],
        x: &'a TensorView<'data, f32>,
    },
    /// Matrix-vector product over packed rows with contiguous FP32 operands.
    QuantizedMatvec {
        format: crate::QuantType,
        matrix: &'a [u8],
        rows: usize,
        cols: usize,
        x: &'a TensorView<'data, f32>,
        out: &'a mut TensorViewMut<'data, f32>,
    },
    /// Row-wise matrix-matrix product over packed rows with contiguous FP32
    /// operands: `[tokens, cols]` times `(rows, cols)` to `[tokens, rows]`.
    QuantizedMatmul {
        format: crate::QuantType,
        matrix: &'a [u8],
        rows: usize,
        cols: usize,
        x: &'a TensorView<'data, f32>,
        out: &'a mut TensorViewMut<'data, f32>,
    },
    /// Gather `ids.len()` rows from one packed `(rows, cols)` matrix.
    QuantizedEmbedding {
        format: crate::QuantType,
        matrix: &'a [u8],
        rows: usize,
        cols: usize,
        ids: &'a [u32],
        out: &'a mut TensorViewMut<'data, f32>,
    },
    RmsNorm {
        input: &'a TensorView<'data, f32>,
        weight: &'a TensorView<'data, f32>,
        epsilon: f32,
        out: &'a mut TensorViewMut<'data, f32>,
    },
}
impl Request<'_, '_> {
    pub fn operation(&self) -> Operation {
        match self {
            Self::AddRows { .. } => Operation::AddRows,
            Self::RmsNormRows { .. } => Operation::RmsNormRows,
            Self::SwiGluRows { .. } => Operation::SwiGluRows,
            Self::Reshape { .. } => Operation::Reshape,
            Self::CausalAttention { .. } => Operation::CausalAttention,
            Self::Rope { .. } => Operation::Rope,
            Self::Embedding { .. } => Operation::Embedding,
            Self::Silu { .. } => Operation::Silu,
            Self::SwiGlu { .. } => Operation::SwiGlu,
            Self::Softmax { .. } => Operation::Softmax,
            Self::Add { .. } => Operation::Add,
            Self::Multiply { .. } => Operation::Multiply,
            Self::Scale { .. } => Operation::Scale,
            Self::Dot { .. } => Operation::Dot,
            Self::Gemm { .. } => Operation::Gemm,
            Self::Gemv { .. } => Operation::Gemv,
            Self::QuantizedDot { .. } => Operation::QuantizedDot,
            Self::QuantizedMatvec { .. } => Operation::QuantizedMatvec,
            Self::QuantizedMatmul { .. } => Operation::QuantizedMatmul,
            Self::QuantizedEmbedding { .. } => Operation::QuantizedEmbedding,
            Self::RmsNorm { .. } => Operation::RmsNorm,
        }
    }
    /// Requested operand storage precision, used to reject format-specific
    /// quantized candidates. FP32 requests leave this unset.
    fn precision(&self) -> Option<Precision> {
        match self {
            Self::QuantizedDot { format, .. }
            | Self::QuantizedMatvec { format, .. }
            | Self::QuantizedMatmul { format, .. }
            | Self::QuantizedEmbedding { format, .. } => Some(match format {
                crate::QuantType::F32 => Precision::F32,
                crate::QuantType::F16 => Precision::F16,
                crate::QuantType::BF16 => Precision::BF16,
                crate::QuantType::Q4_0 => Precision::Q4_0,
                crate::QuantType::Q4_1 => Precision::Q4_1,
                crate::QuantType::Q5_0 => Precision::Q5_0,
                crate::QuantType::Q5_1 => Precision::Q5_1,
                crate::QuantType::Q8_0 => Precision::Q8_0,
            }),
            _ => None,
        }
    }
    fn workspace_bytes(&self) -> Result<usize, KernelError> {
        if let Self::CausalAttention {
            q,
            k,
            v,
            config,
            out,
            ..
        } = self
        {
            let elements = config.workspace_elements(
                q.metadata().shape(),
                k.metadata().shape(),
                v.metadata().shape(),
                out.metadata().shape(),
            )?;
            elements
                .checked_mul(std::mem::size_of::<f64>())
                .ok_or_else(|| crate::AttentionError::WorkspaceOverflow.into())
        } else {
            Ok(0)
        }
    }
    fn operands(&self) -> Vec<(&TensorMetadata, usize)> {
        match self {
            Self::CausalAttention { q, k, v, out, .. } => vec![
                (q.metadata(), q.alignment().bytes()),
                (k.metadata(), k.alignment().bytes()),
                (v.metadata(), v.alignment().bytes()),
                (out.metadata(), out.alignment().bytes()),
            ],
            Self::AddRows { a, b, out }
            | Self::Add { a, b, out }
            | Self::Multiply { a, b, out }
            | Self::Gemm { a, b, out } => {
                vec![
                    (a.metadata(), a.alignment().bytes()),
                    (b.metadata(), b.alignment().bytes()),
                    (out.metadata(), out.alignment().bytes()),
                ]
            }
            Self::Embedding { table, out, .. } => vec![
                (table.metadata(), table.alignment().bytes()),
                (out.metadata(), out.alignment().bytes()),
            ],
            Self::SwiGluRows { gate, up, out } | Self::SwiGlu { gate, up, out } => vec![
                (gate.metadata(), gate.alignment().bytes()),
                (up.metadata(), up.alignment().bytes()),
                (out.metadata(), out.alignment().bytes()),
            ],
            Self::Reshape { input, out }
            | Self::Rope { input, out, .. }
            | Self::Silu { input, out }
            | Self::Softmax { input, out }
            | Self::Scale { input, out, .. } => vec![
                (input.metadata(), input.alignment().bytes()),
                (out.metadata(), out.alignment().bytes()),
            ],
            Self::Dot { a, b } => vec![
                (a.metadata(), a.alignment().bytes()),
                (b.metadata(), b.alignment().bytes()),
            ],
            Self::Gemv { a, x, out } => vec![
                (a.metadata(), a.alignment().bytes()),
                (x.metadata(), x.alignment().bytes()),
                (out.metadata(), out.alignment().bytes()),
            ],
            Self::QuantizedDot { x, .. } => vec![(x.metadata(), x.alignment().bytes())],
            Self::QuantizedMatvec { x, out, .. } | Self::QuantizedMatmul { x, out, .. } => vec![
                (x.metadata(), x.alignment().bytes()),
                (out.metadata(), out.alignment().bytes()),
            ],
            Self::QuantizedEmbedding { out, .. } => {
                vec![(out.metadata(), out.alignment().bytes())]
            }
            Self::RmsNormRows {
                input, weight, out, ..
            }
            | Self::RmsNorm {
                input, weight, out, ..
            } => vec![
                (input.metadata(), input.alignment().bytes()),
                (weight.metadata(), weight.alignment().bytes()),
                (out.metadata(), out.alignment().bytes()),
            ],
        }
    }
    fn validate(&self) -> Result<Workload, KernelError> {
        let vector = |name, operands: &[(&TensorMetadata, &'static str)]| {
            validation::vectors(name, operands).map(|n| Workload {
                dimensions: vec![n],
                reduction_size: n,
            })
        };
        match self {
            Self::AddRows { a, b, out } => {
                let (r, w) = validation::matrices(
                    "add_rows",
                    &[
                        (a.metadata(), "a"),
                        (b.metadata(), "b"),
                        (out.metadata(), "out"),
                    ],
                )?;
                Ok(Workload {
                    dimensions: vec![r, w],
                    reduction_size: 1,
                })
            }
            Self::SwiGluRows { gate, up, out } => {
                let (r, w) = validation::matrices(
                    "swiglu_rows",
                    &[
                        (gate.metadata(), "gate"),
                        (up.metadata(), "up"),
                        (out.metadata(), "out"),
                    ],
                )?;
                Ok(Workload {
                    dimensions: vec![r, w],
                    reduction_size: 1,
                })
            }
            Self::RmsNormRows {
                input,
                weight,
                epsilon,
                out,
            } => {
                let (r, w) = validation::rms_rows(
                    input.metadata(),
                    weight.metadata(),
                    *epsilon,
                    out.metadata(),
                )?;
                Ok(Workload {
                    dimensions: vec![r, w],
                    reduction_size: w,
                })
            }
            Self::Reshape { input, out } => {
                let n = validation::reshape(input.metadata(), out.metadata())?;
                Ok(Workload {
                    dimensions: vec![n],
                    reduction_size: 1,
                })
            }
            Self::CausalAttention {
                q,
                k,
                v,
                config,
                workspace,
                out,
            } => {
                rci_attention::validate(q, k, v, *config, workspace.len(), out.metadata().shape())?;
                let qd = q.metadata().shape().dimensions();
                let kd = k.metadata().shape().dimensions();
                let vd = v.metadata().shape().dimensions();
                Ok(Workload {
                    dimensions: vec![qd[0], kd[0], qd[1], kd[1], qd[2], vd[2]],
                    reduction_size: qd[2],
                })
            }
            Self::Rope {
                input,
                positions,
                config,
                out,
            } => {
                let dims = validation::rope(input.metadata(), *positions, *config, out.metadata())?;
                Ok(Workload {
                    dimensions: dims.to_vec(),
                    reduction_size: 1,
                })
            }
            Self::Embedding { table, ids, out } => {
                let (tokens, width) = validation::embedding(table.metadata(), ids, out.metadata())?;
                Ok(Workload {
                    dimensions: vec![table.metadata().shape().dimensions()[0], tokens, width],
                    reduction_size: 1,
                })
            }
            Self::Silu { input, out } => vector(
                "silu",
                &[(input.metadata(), "input"), (out.metadata(), "out")],
            ),
            Self::SwiGlu { gate, up, out } => vector(
                "swiglu",
                &[
                    (gate.metadata(), "gate"),
                    (up.metadata(), "up"),
                    (out.metadata(), "out"),
                ],
            ),
            Self::Softmax { input, out } => {
                let (n, _) = validation::softmax(input, out.metadata())?;
                Ok(Workload {
                    dimensions: vec![n],
                    reduction_size: n,
                })
            }
            Self::Add { a, b, out } | Self::Multiply { a, b, out } => vector(
                "elementwise",
                &[
                    (a.metadata(), "a"),
                    (b.metadata(), "b"),
                    (out.metadata(), "out"),
                ],
            ),
            Self::Scale { input, out, .. } => vector(
                "scale",
                &[(input.metadata(), "input"), (out.metadata(), "out")],
            ),
            Self::Dot { a, b } => vector("dot", &[(a.metadata(), "a"), (b.metadata(), "b")]),
            Self::Gemm { a, b, out } => {
                let (m, k, n) = validation::gemm(a.metadata(), b.metadata(), out.metadata())?;
                Ok(Workload {
                    dimensions: vec![m, k, n],
                    reduction_size: k,
                })
            }
            Self::Gemv { a, x, out } => {
                let (m, k) = validation::gemv(a.metadata(), x.metadata(), out.metadata())?;
                Ok(Workload {
                    dimensions: vec![m, k],
                    reduction_size: k,
                })
            }
            Self::QuantizedDot { format, row, x } => {
                let n = validation::quantized_row(*format, row, x.metadata())?;
                Ok(Workload {
                    dimensions: vec![n],
                    reduction_size: n,
                })
            }
            Self::QuantizedMatvec {
                format,
                matrix,
                rows,
                cols,
                x,
                out,
            } => {
                validation::quantized_matvec(
                    *format,
                    matrix,
                    *rows,
                    *cols,
                    x.metadata(),
                    out.metadata(),
                )?;
                Ok(Workload {
                    dimensions: vec![*rows, *cols],
                    reduction_size: *cols,
                })
            }
            Self::QuantizedMatmul {
                format,
                matrix,
                rows,
                cols,
                x,
                out,
            } => {
                let tokens = validation::quantized_matmul(
                    *format,
                    matrix,
                    *rows,
                    *cols,
                    x.metadata(),
                    out.metadata(),
                )?;
                Ok(Workload {
                    dimensions: vec![*rows, tokens, *cols],
                    reduction_size: *cols,
                })
            }
            Self::QuantizedEmbedding {
                format,
                matrix,
                rows,
                cols,
                ids,
                out,
            } => {
                validation::quantized_embedding(
                    *format,
                    matrix,
                    *rows,
                    *cols,
                    ids,
                    out.metadata(),
                )?;
                Ok(Workload {
                    dimensions: vec![*rows, ids.len(), *cols],
                    reduction_size: *cols,
                })
            }
            Self::RmsNorm {
                input,
                weight,
                epsilon,
                out,
            } => {
                validation::epsilon(*epsilon)?;
                vector(
                    "rms_norm",
                    &[
                        (input.metadata(), "input"),
                        (weight.metadata(), "weight"),
                        (out.metadata(), "out"),
                    ],
                )
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Backend {
    Scalar,
    Simd,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum LayoutSupport {
    AnyValidated,
    Contiguous,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum Precision {
    F32,
    F64,
    F16,
    BF16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Threading {
    SingleThreaded,
}

/// Descriptor attached to an internal executable candidate. Quantized candidates
/// advertise their packed storage in `dtype` and always expose FP32 vector
/// operands and accumulation. Attention accumulates in f64. Required features
/// mean process usability, including OS state; raw hardware advertisement never
/// establishes eligibility.
#[derive(Debug, Clone, Serialize)]
pub struct KernelDescriptor {
    pub id: &'static str,
    pub operation: Operation,
    pub backend: Backend,
    pub dtype: Precision,
    pub accumulation: Precision,
    pub architecture: Option<Architecture>,
    pub required_features: &'static [&'static str],
    pub layouts: LayoutSupport,
    /// Every operand start must meet this byte alignment.
    pub alignment: usize,
    /// One means unrestricted; zero is invalid and ineligible.
    pub reduction_multiple: usize,
    pub accepts_empty: bool,
    /// Fixed candidate scratch minimum; request-dependent scratch is reported separately.
    pub workspace_bytes: usize,
    pub threading: Threading,
    /// Highest priority wins, followed by lexicographically smallest ID.
    pub priority: u32,
}

#[derive(Debug, Clone, Serialize)]
pub struct Workload {
    /// GEMM: M,K,N; GEMV: M,K; embedding: vocabulary,tokens,width; vectors: length.
    /// Attention: query_tokens,key_tokens,query_heads,kv_heads,key_width,value_width.
    pub dimensions: Vec<usize>,
    pub reduction_size: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(tag = "reason", content = "detail", rename_all = "snake_case")]
pub enum Rejection {
    Architecture,
    FeatureNotUsable(&'static str),
    Layout,
    Alignment,
    DType,
    Shape,
    WorkspaceUnavailable,
}

#[derive(Debug, Clone, Serialize)]
pub struct CandidateReport {
    pub id: &'static str,
    pub eligible: bool,
    pub rejections: Vec<Rejection>,
}
#[derive(Debug, Clone, Serialize)]
pub struct SelectionReport {
    /// Actual scratch bytes required by this validated request, excluding excess capacity.
    pub workspace_bytes: usize,
    pub operation: Operation,
    pub workload: Workload,
    pub selected: KernelDescriptor,
    pub candidates: Vec<CandidateReport>,
}
#[derive(Debug)]
pub struct DispatchResult {
    /// Only dot product returns a scalar; other operations write output.
    pub scalar_value: Option<f32>,
    /// Returned only after successful execution of the selected implementation.
    pub report: SelectionReport,
}

type Execute = for<'a, 'data> fn(Request<'a, 'data>) -> Result<Option<f32>, KernelError>;
struct Candidate {
    descriptor: KernelDescriptor,
    execute: Execute,
}

/// Immutable built-in registry, with capabilities detected at construction.
/// Only scalar implementations are compiled today. SIMD availability by itself
/// never creates a candidate. Recreate after changes to process capabilities.
pub struct KernelRegistry {
    hardware: HardwareInfo,
    candidates: Vec<Candidate>,
}
impl Default for KernelRegistry {
    fn default() -> Self {
        Self::new()
    }
}
impl KernelRegistry {
    pub fn new() -> Self {
        let operations = [
            (Operation::Add, "scalar.f32.add"),
            (Operation::Multiply, "scalar.f32.multiply"),
            (Operation::Scale, "scalar.f32.scale"),
            (Operation::Dot, "scalar.f32.dot"),
            (Operation::Gemm, "scalar.f32.gemm"),
            (Operation::Gemv, "scalar.f32.gemv"),
            (Operation::RmsNorm, "scalar.f32.rms_norm"),
            (Operation::Embedding, "scalar.f32.embedding"),
            (Operation::Silu, "scalar.f32.silu"),
            (Operation::SwiGlu, "scalar.f32.swiglu"),
            (Operation::Softmax, "scalar.f32.softmax"),
            (Operation::Rope, "scalar.f32.rope"),
            (Operation::AddRows, "scalar.f32.add_rows"),
            (Operation::RmsNormRows, "scalar.f32.rms_norm_rows"),
            (Operation::SwiGluRows, "scalar.f32.swiglu_rows"),
            (Operation::Reshape, "scalar.f32.reshape"),
            (Operation::CausalAttention, "scalar.f32.causal_attention"),
        ];
        let mut candidates: Vec<_> = operations
            .into_iter()
            .map(|(operation, id)| Candidate {
                descriptor: KernelDescriptor {
                    id,
                    operation,
                    backend: Backend::Scalar,
                    dtype: Precision::F32,
                    accumulation: if operation == Operation::CausalAttention {
                        Precision::F64
                    } else {
                        Precision::F32
                    },
                    architecture: None,
                    required_features: &[],
                    layouts: if operation == Operation::Reshape {
                        LayoutSupport::Contiguous
                    } else {
                        LayoutSupport::AnyValidated
                    },
                    alignment: 4,
                    reduction_multiple: 1,
                    accepts_empty: true,
                    workspace_bytes: 0,
                    threading: Threading::SingleThreaded,
                    priority: 0,
                },
                execute: execute_scalar,
            })
            .collect();
        for (operation, dtype, id) in [
            (
                Operation::QuantizedDot,
                Precision::F32,
                "scalar.f32.packed_dot",
            ),
            (
                Operation::QuantizedMatvec,
                Precision::F32,
                "scalar.f32.packed_matvec",
            ),
            (
                Operation::QuantizedMatmul,
                Precision::F32,
                "scalar.f32.packed_matmul",
            ),
            (
                Operation::QuantizedEmbedding,
                Precision::F32,
                "scalar.f32.packed_embedding",
            ),
            (
                Operation::QuantizedDot,
                Precision::F16,
                "scalar.f16.packed_dot",
            ),
            (
                Operation::QuantizedMatvec,
                Precision::F16,
                "scalar.f16.packed_matvec",
            ),
            (
                Operation::QuantizedMatmul,
                Precision::F16,
                "scalar.f16.packed_matmul",
            ),
            (
                Operation::QuantizedEmbedding,
                Precision::F16,
                "scalar.f16.packed_embedding",
            ),
            (
                Operation::QuantizedDot,
                Precision::BF16,
                "scalar.bf16.packed_dot",
            ),
            (
                Operation::QuantizedMatvec,
                Precision::BF16,
                "scalar.bf16.packed_matvec",
            ),
            (
                Operation::QuantizedMatmul,
                Precision::BF16,
                "scalar.bf16.packed_matmul",
            ),
            (
                Operation::QuantizedEmbedding,
                Precision::BF16,
                "scalar.bf16.packed_embedding",
            ),
            (Operation::QuantizedDot, Precision::Q4_0, "scalar.q4_0.dot"),
            (Operation::QuantizedDot, Precision::Q8_0, "scalar.q8_0.dot"),
            (
                Operation::QuantizedMatvec,
                Precision::Q4_0,
                "scalar.q4_0.matvec",
            ),
            (
                Operation::QuantizedMatvec,
                Precision::Q8_0,
                "scalar.q8_0.matvec",
            ),
            (
                Operation::QuantizedMatmul,
                Precision::Q4_0,
                "scalar.q4_0.matmul",
            ),
            (
                Operation::QuantizedMatmul,
                Precision::Q8_0,
                "scalar.q8_0.matmul",
            ),
            (
                Operation::QuantizedEmbedding,
                Precision::Q4_0,
                "scalar.q4_0.embedding",
            ),
            (
                Operation::QuantizedEmbedding,
                Precision::Q8_0,
                "scalar.q8_0.embedding",
            ),
            (Operation::QuantizedDot, Precision::Q4_1, "scalar.q4_1.dot"),
            (Operation::QuantizedDot, Precision::Q5_0, "scalar.q5_0.dot"),
            (Operation::QuantizedDot, Precision::Q5_1, "scalar.q5_1.dot"),
            (
                Operation::QuantizedMatvec,
                Precision::Q4_1,
                "scalar.q4_1.matvec",
            ),
            (
                Operation::QuantizedMatvec,
                Precision::Q5_0,
                "scalar.q5_0.matvec",
            ),
            (
                Operation::QuantizedMatvec,
                Precision::Q5_1,
                "scalar.q5_1.matvec",
            ),
            (
                Operation::QuantizedMatmul,
                Precision::Q4_1,
                "scalar.q4_1.matmul",
            ),
            (
                Operation::QuantizedMatmul,
                Precision::Q5_0,
                "scalar.q5_0.matmul",
            ),
            (
                Operation::QuantizedMatmul,
                Precision::Q5_1,
                "scalar.q5_1.matmul",
            ),
            (
                Operation::QuantizedEmbedding,
                Precision::Q4_1,
                "scalar.q4_1.embedding",
            ),
            (
                Operation::QuantizedEmbedding,
                Precision::Q5_0,
                "scalar.q5_0.embedding",
            ),
            (
                Operation::QuantizedEmbedding,
                Precision::Q5_1,
                "scalar.q5_1.embedding",
            ),
        ] {
            candidates.push(Candidate {
                descriptor: KernelDescriptor {
                    id,
                    operation,
                    backend: Backend::Scalar,
                    dtype,
                    accumulation: Precision::F32,
                    architecture: None,
                    required_features: &[],
                    layouts: LayoutSupport::Contiguous,
                    alignment: 1,
                    reduction_multiple: if matches!(
                        dtype,
                        Precision::F32 | Precision::F16 | Precision::BF16
                    ) {
                        1
                    } else {
                        rci_quant::QK
                    },
                    accepts_empty: true,
                    workspace_bytes: 0,
                    threading: Threading::SingleThreaded,
                    priority: 0,
                },
                execute: execute_scalar,
            });
        }
        let mut hardware = HardwareInfo::detect();
        hardware.compiled_kernels = candidates
            .iter()
            .map(|c| c.descriptor.id.to_owned())
            .collect();
        Self {
            hardware,
            candidates,
        }
    }
    pub fn hardware_info(&self) -> &HardwareInfo {
        &self.hardware
    }
    pub fn descriptors(&self) -> impl Iterator<Item = &KernelDescriptor> {
        self.candidates.iter().map(|c| &c.descriptor)
    }
    /// Validate and preview a deterministic selection without executing it.
    pub fn select(&self, request: &Request<'_, '_>) -> Result<SelectionReport, KernelError> {
        self.selection(request).map(|(_, report)| report)
    }
    /// Select and execute the same candidate; all validation precedes writes.
    pub fn run(&self, request: Request<'_, '_>) -> Result<DispatchResult, KernelError> {
        let (index, report) = self.selection(&request)?;
        let scalar_value = (self.candidates[index].execute)(request)?;
        Ok(DispatchResult {
            scalar_value,
            report,
        })
    }
    fn selection(
        &self,
        request: &Request<'_, '_>,
    ) -> Result<(usize, SelectionReport), KernelError> {
        let workload = request.validate()?;
        let operands = request.operands();
        let operation = request.operation();
        let precision = request.precision();
        let mut reports = Vec::new();
        let mut selected: Option<usize> = None;
        for (index, candidate) in self.candidates.iter().enumerate() {
            let d = &candidate.descriptor;
            if d.operation != operation {
                continue;
            }
            let rejections = eligibility(d, &self.hardware, &workload, &operands, precision);
            let eligible = rejections.is_empty();
            reports.push(CandidateReport {
                id: d.id,
                eligible,
                rejections,
            });
            if eligible
                && selected.is_none_or(|previous| {
                    let old = &self.candidates[previous].descriptor;
                    d.priority > old.priority || (d.priority == old.priority && d.id < old.id)
                })
            {
                selected = Some(index);
            }
        }
        let index = selected.ok_or(KernelError::KernelUnavailable)?;
        Ok((
            index,
            SelectionReport {
                workspace_bytes: request.workspace_bytes()?,
                operation,
                workload,
                selected: self.candidates[index].descriptor.clone(),
                candidates: reports,
            },
        ))
    }
}

fn eligibility(
    d: &KernelDescriptor,
    hardware: &HardwareInfo,
    workload: &Workload,
    operands: &[(&TensorMetadata, usize)],
    precision: Option<Precision>,
) -> Vec<Rejection> {
    let mut failures = Vec::new();
    if precision.is_some_and(|precision| d.dtype != precision) {
        failures.push(Rejection::DType);
    }
    if d.architecture.is_some_and(|a| a != hardware.architecture) {
        failures.push(Rejection::Architecture);
    }
    for &feature in d.required_features {
        if !hardware
            .features
            .iter()
            .any(|f| f.name == feature && f.process_usable == Some(true))
        {
            failures.push(Rejection::FeatureNotUsable(feature));
        }
    }
    if d.layouts == LayoutSupport::Contiguous
        && operands
            .iter()
            .any(|(m, _)| m.layout() != Layout::Contiguous)
    {
        failures.push(Rejection::Layout);
    }
    if !d.alignment.is_power_of_two() || operands.iter().any(|(_, a)| *a < d.alignment) {
        failures.push(Rejection::Alignment);
    }
    if d.reduction_multiple == 0
        || workload.reduction_size % d.reduction_multiple != 0
        || (!d.accepts_empty && operands.iter().any(|(m, _)| m.shape().is_empty()))
    {
        failures.push(Rejection::Shape);
    }
    // Fixed candidate scratch remains unsupported. Attention carries typed
    // request-dependent f64 scratch, validated separately before eligibility.
    if d.workspace_bytes != 0 {
        failures.push(Rejection::WorkspaceUnavailable);
    }
    failures
}

fn execute_scalar(request: Request<'_, '_>) -> Result<Option<f32>, KernelError> {
    match request {
        Request::AddRows { a, b, out } => crate::rows::add(a, b, out)?,
        Request::RmsNormRows {
            input,
            weight,
            epsilon,
            out,
        } => crate::rows::rms_norm(input, weight, epsilon, out)?,
        Request::SwiGluRows { gate, up, out } => crate::rows::swiglu(gate, up, out)?,
        Request::Reshape { input, out } => crate::rows::reshape(input, out)?,
        Request::CausalAttention {
            q,
            k,
            v,
            config,
            workspace,
            out,
        } => rci_attention::causal(q, k, v, config, workspace, out)?,
        Request::Rope {
            input,
            positions,
            config,
            out,
        } => scalar::rope(input, positions, config, out)?,
        Request::Embedding { table, ids, out } => scalar::embedding(table, ids, out)?,
        Request::Silu { input, out } => scalar::silu(input, out)?,
        Request::SwiGlu { gate, up, out } => scalar::swiglu(gate, up, out)?,
        Request::Softmax { input, out } => scalar::softmax(input, out)?,
        Request::Add { a, b, out } => scalar::elementwise(scalar::BinaryOp::Add, a, b, out)?,
        Request::Multiply { a, b, out } => {
            scalar::elementwise(scalar::BinaryOp::Multiply, a, b, out)?
        }
        Request::Scale { input, factor, out } => scalar::scale(input, factor, out)?,
        Request::Dot { a, b } => return scalar::dot(a, b).map(Some),
        Request::Gemm { a, b, out } => scalar::gemm(a, b, out)?,
        Request::Gemv { a, x, out } => scalar::gemv(a, x, out)?,
        Request::QuantizedDot { format, row, x } => {
            let x = x.as_contiguous_slice().ok_or(KernelError::InvalidLayout {
                operation: "quantized_dot",
            })?;
            return rci_quant::dot(format, row, x)
                .map(Some)
                .map_err(KernelError::from);
        }
        Request::QuantizedMatvec {
            format,
            matrix,
            rows,
            cols,
            x,
            out,
        } => {
            let x = x.as_contiguous_slice().ok_or(KernelError::InvalidLayout {
                operation: "quantized_matvec",
            })?;
            let out = out
                .as_contiguous_slice_mut()
                .ok_or(KernelError::InvalidLayout {
                    operation: "quantized_matvec",
                })?;
            rci_quant::matvec(format, matrix, rows, cols, x, out)?;
        }
        Request::QuantizedMatmul {
            format,
            matrix,
            rows,
            cols,
            x,
            out,
        } => {
            let token_count = x.metadata().shape().dimensions()[0];
            let x = x.as_contiguous_slice().ok_or(KernelError::InvalidLayout {
                operation: "quantized_matmul",
            })?;
            let out = out
                .as_contiguous_slice_mut()
                .ok_or(KernelError::InvalidLayout {
                    operation: "quantized_matmul",
                })?;
            rci_quant::matmul(format, matrix, rows, cols, x, token_count, out)?;
        }
        Request::QuantizedEmbedding {
            format,
            matrix,
            rows,
            cols,
            ids,
            out,
        } => {
            let out = out
                .as_contiguous_slice_mut()
                .ok_or(KernelError::InvalidLayout {
                    operation: "quantized_embedding",
                })?;
            let row_bytes = rci_quant::row_bytes(format, cols)?;
            for (index, &id) in ids.iter().enumerate() {
                let id = usize::try_from(id).ok().filter(|&id| id < rows).ok_or(
                    KernelError::InvalidEmbeddingId {
                        index,
                        id,
                        vocabulary: rows,
                    },
                )?;
                let start = id
                    .checked_mul(row_bytes)
                    .ok_or(rci_quant::QuantError::ArithmeticOverflow)?;
                let end = start
                    .checked_add(row_bytes)
                    .ok_or(rci_quant::QuantError::ArithmeticOverflow)?;
                let start_out = index
                    .checked_mul(cols)
                    .ok_or(rci_quant::QuantError::ArithmeticOverflow)?;
                let end_out = start_out
                    .checked_add(cols)
                    .ok_or(rci_quant::QuantError::ArithmeticOverflow)?;
                rci_quant::dequantize(format, &matrix[start..end], &mut out[start_out..end_out])?;
            }
        }
        Request::RmsNorm {
            input,
            weight,
            epsilon,
            out,
        } => scalar::rms_norm(input, weight, epsilon, out)?,
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rci_hardware::CpuFeature;
    use rci_tensor::{DType, TensorShape};

    fn vector_meta() -> TensorMetadata {
        TensorMetadata::contiguous(DType::F32, TensorShape::new(&[3]).unwrap()).unwrap()
    }
    fn must_not_execute(_: Request<'_, '_>) -> Result<Option<f32>, KernelError> {
        panic!("ineligible candidate was executed")
    }
    fn candidate() -> Candidate {
        let registry = KernelRegistry::new();
        let mut descriptor = registry
            .candidates
            .iter()
            .find(|c| c.descriptor.operation == Operation::Dot)
            .unwrap()
            .descriptor
            .clone();
        descriptor.id = "test.simd.dot";
        descriptor.backend = Backend::Simd;
        descriptor.priority = 100;
        Candidate {
            descriptor,
            execute: must_not_execute,
        }
    }

    #[test]
    fn advertised_or_unknown_features_never_establish_usability() {
        for usable in [None, Some(false)] {
            let mut registry = KernelRegistry::new();
            registry.hardware.features = vec![CpuFeature {
                name: "avx2",
                hardware_advertised: Some(true),
                process_usable: usable,
                enabled_at_compile_time: true,
            }];
            let mut candidate = candidate();
            candidate.descriptor.required_features = &["avx2"];
            registry.candidates.push(candidate);
            let a = TensorView::new(&[1., 2., 3.], vector_meta()).unwrap();
            let result = registry.run(Request::Dot { a: &a, b: &a }).unwrap();
            assert_eq!(result.scalar_value, Some(14.));
            assert_eq!(result.report.selected.id, "scalar.f32.dot");
            let rejected = result.report.candidates.last().unwrap();
            assert_eq!(
                rejected.rejections,
                vec![Rejection::FeatureNotUsable("avx2")]
            );
        }
    }

    #[test]
    fn missing_feature_entry_also_forces_scalar_fallback() {
        let mut registry = KernelRegistry::new();
        registry.hardware.features.clear();
        let mut candidate = candidate();
        candidate.descriptor.required_features = &["avx2"];
        registry.candidates.push(candidate);
        let a = TensorView::new(&[1., 2., 3.], vector_meta()).unwrap();
        let report = registry.select(&Request::Dot { a: &a, b: &a }).unwrap();
        assert_eq!(report.selected.backend, Backend::Scalar);
        assert!(!report.candidates.last().unwrap().eligible);
    }

    #[test]
    fn architecture_layout_alignment_shape_and_workspace_are_checked() {
        let mut registry = KernelRegistry::new();
        registry.hardware.architecture = Architecture::X86_64;
        let mut restricted = candidate();
        restricted.descriptor.architecture = Some(Architecture::Aarch64);
        restricted.descriptor.layouts = LayoutSupport::Contiguous;
        restricted.descriptor.alignment = 64;
        restricted.descriptor.reduction_multiple = 4;
        restricted.descriptor.workspace_bytes = 1;
        registry.candidates.push(restricted);
        #[repr(align(64))]
        struct Data([f32; 8]);
        let data = Data([1.; 8]);
        let meta =
            TensorMetadata::strided(DType::F32, TensorShape::new(&[3]).unwrap(), &[2]).unwrap();
        // The offset ensures exactly f32 alignment despite the aligned allocation.
        let a = TensorView::new(&data.0[1..], meta).unwrap();
        let result = registry.run(Request::Dot { a: &a, b: &a }).unwrap();
        assert_eq!(result.scalar_value, Some(3.));
        assert_eq!(result.report.selected.backend, Backend::Scalar);
        assert_eq!(
            result.report.candidates.last().unwrap().rejections,
            vec![
                Rejection::Architecture,
                Rejection::Layout,
                Rejection::Alignment,
                Rejection::Shape,
                Rejection::WorkspaceUnavailable
            ]
        );
    }

    #[test]
    fn empty_and_invalid_descriptor_constraints_are_ineligible() {
        let registry = KernelRegistry::new();
        let meta = TensorMetadata::contiguous(DType::F32, TensorShape::new(&[0]).unwrap()).unwrap();
        let workload = Workload {
            dimensions: vec![0],
            reduction_size: 0,
        };
        let mut c = candidate();
        c.descriptor.accepts_empty = false;
        assert!(
            eligibility(
                &c.descriptor,
                &registry.hardware,
                &workload,
                &[(&meta, 4)],
                None,
            )
            .contains(&Rejection::Shape)
        );
        c.descriptor.accepts_empty = true;
        c.descriptor.reduction_multiple = 0;
        c.descriptor.alignment = 3;
        let rejections = eligibility(
            &c.descriptor,
            &registry.hardware,
            &workload,
            &[(&meta, 4)],
            None,
        );
        assert!(rejections.contains(&Rejection::Shape));
        assert!(rejections.contains(&Rejection::Alignment));
    }

    #[test]
    fn selection_is_priority_then_id_independent_of_registration_order() {
        let mut registry = KernelRegistry::new();
        let mut first = candidate();
        first.descriptor.id = "test.z.dot";
        let mut second = candidate();
        second.descriptor.id = "test.a.dot";
        registry.candidates.extend([first, second]);
        let a = TensorView::new(&[1., 2., 3.], vector_meta()).unwrap();
        // Test-only mock descriptors are previewed, never claimed as executed SIMD.
        let report = registry.select(&Request::Dot { a: &a, b: &a }).unwrap();
        assert_eq!(report.selected.id, "test.a.dot");
        registry.candidates.reverse();
        let reversed = registry.select(&Request::Dot { a: &a, b: &a }).unwrap();
        assert_eq!(reversed.selected.id, report.selected.id);
    }

    #[test]
    fn no_eligible_candidate_returns_an_explicit_error() {
        let mut registry = KernelRegistry::new();
        registry.candidates.clear();
        let a = TensorView::new(&[1., 2., 3.], vector_meta()).unwrap();
        assert!(matches!(
            registry.run(Request::Dot { a: &a, b: &a }),
            Err(KernelError::KernelUnavailable)
        ));
    }
}
