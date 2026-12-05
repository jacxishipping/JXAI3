use rci_kernels::registry::{KernelRegistry, Precision, Rejection, Request};
use rci_kernels::{KernelError, QuantType};
use rci_tensor::{DType, TensorMetadata, TensorShape, TensorView, TensorViewMut};

fn metadata(length: usize) -> TensorMetadata {
    TensorMetadata::contiguous(DType::F32, TensorShape::new(&[length]).unwrap()).unwrap()
}

fn q4_row(scale: u16, packed: u8) -> Vec<u8> {
    let mut row = scale.to_le_bytes().to_vec();
    row.extend_from_slice(&[packed; 16]);
    row
}

fn q8_row(scale: u16, value: i8) -> Vec<u8> {
    let mut row = scale.to_le_bytes().to_vec();
    row.extend(std::iter::repeat_n(value as u8, 32));
    row
}

#[test]
fn q4_0_dot_selects_its_format_candidate() {
    let registry = KernelRegistry::new();
    let row = q4_row(0x3C00, 0x99);
    let x = vec![1f32; 32];
    let input = TensorView::new(&x, metadata(32)).unwrap();

    let result = registry
        .run(Request::QuantizedDot {
            format: QuantType::Q4_0,
            row: &row,
            x: &input,
        })
        .unwrap();
    assert_eq!(result.scalar_value, Some(32.0));
    assert_eq!(result.report.selected.id, "scalar.q4_0.dot");
    assert_eq!(result.report.selected.dtype, Precision::Q4_0);
    assert_eq!(result.report.selected.accumulation, Precision::F32);
    let other = result
        .report
        .candidates
        .iter()
        .find(|candidate| candidate.id == "scalar.q8_0.dot")
        .unwrap();
    assert!(!other.eligible);
    assert!(other.rejections.contains(&Rejection::DType));
}

#[test]
fn q8_0_dot_selects_its_format_candidate() {
    let registry = KernelRegistry::new();
    let row = q8_row(0x3C00, 1);
    let x = vec![1f32; 32];
    let input = TensorView::new(&x, metadata(32)).unwrap();

    let result = registry
        .run(Request::QuantizedDot {
            format: QuantType::Q8_0,
            row: &row,
            x: &input,
        })
        .unwrap();
    assert_eq!(result.scalar_value, Some(32.0));
    assert_eq!(result.report.selected.id, "scalar.q8_0.dot");
    assert_eq!(result.report.selected.dtype, Precision::Q8_0);
}

#[test]
fn f32_dot_accepts_rows_that_are_not_quantization_aligned() {
    let registry = KernelRegistry::new();
    let mut row = Vec::new();
    for value in [1.5f32, -2.0, 0.5] {
        row.extend_from_slice(&value.to_le_bytes());
    }
    let x = vec![2f32, 4., -1.];
    let input = TensorView::new(&x, metadata(3)).unwrap();

    let result = registry
        .run(Request::QuantizedDot {
            format: QuantType::F32,
            row: &row,
            x: &input,
        })
        .unwrap();
    assert_eq!(result.scalar_value, Some(-5.5));
    assert_eq!(result.report.selected.id, "scalar.f32.packed_dot");
    assert_eq!(result.report.selected.dtype, Precision::F32);
    assert_eq!(result.report.selected.reduction_multiple, 1);
    let quantized = result
        .report
        .candidates
        .iter()
        .find(|candidate| candidate.id == "scalar.q4_0.dot")
        .unwrap();
    assert!(!quantized.eligible);
    assert!(quantized.rejections.contains(&Rejection::DType));
}

#[test]
fn half_precision_packed_dot_selects_its_format_candidate() {
    let registry = KernelRegistry::new();
    let x = vec![2f32, 4., -1.];
    let input = TensorView::new(&x, metadata(3)).unwrap();
    for (format, bits, selected, precision) in [
        (
            QuantType::F16,
            [0x3E00u16, 0xC000, 0x3800],
            "scalar.f16.packed_dot",
            Precision::F16,
        ),
        (
            QuantType::BF16,
            [0x3FC0u16, 0xC000, 0x3F00],
            "scalar.bf16.packed_dot",
            Precision::BF16,
        ),
    ] {
        let row: Vec<u8> = bits.iter().flat_map(|bits| bits.to_le_bytes()).collect();
        let result = registry
            .run(Request::QuantizedDot {
                format,
                row: &row,
                x: &input,
            })
            .unwrap();
        assert_eq!(result.scalar_value, Some(-5.5));
        assert_eq!(result.report.selected.id, selected);
        assert_eq!(result.report.selected.dtype, precision);
        assert_eq!(result.report.selected.reduction_multiple, 1);
    }
}

#[test]
fn q4_0_matvec_writes_each_row_without_crossing_formats() {
    let registry = KernelRegistry::new();
    let mut matrix = q4_row(0x3C00, 0x99);
    matrix.extend_from_slice(&q4_row(0x3C00, 0x88));
    let x = vec![1f32; 32];
    let input = TensorView::new(&x, metadata(32)).unwrap();
    let mut values = [7f32; 2];
    let mut output = TensorViewMut::new(&mut values, metadata(2)).unwrap();

    let result = registry
        .run(Request::QuantizedMatvec {
            format: QuantType::Q4_0,
            matrix: &matrix,
            rows: 2,
            cols: 32,
            x: &input,
            out: &mut output,
        })
        .unwrap();
    assert_eq!(result.scalar_value, None);
    assert_eq!(result.report.selected.id, "scalar.q4_0.matvec");
    assert_eq!(values, [32.0, 0.0]);
}

#[test]
fn quantized_shape_and_alignment_errors_are_explicit() {
    let registry = KernelRegistry::new();
    let x = vec![1f32; 16];
    let input = TensorView::new(&x, metadata(16)).unwrap();
    let row = q4_row(0x3C00, 0x88);
    assert!(matches!(
        registry
            .select(&Request::QuantizedDot {
                format: QuantType::Q4_0,
                row: &row,
                x: &input,
            })
            .unwrap_err(),
        KernelError::Quantized(rci_quant::QuantError::UnalignedColumns { .. })
    ));

    let x = vec![1f32; 32];
    let input = TensorView::new(&x, metadata(32)).unwrap();
    let wrong = q4_row(0x3C00, 0x88);
    assert!(matches!(
        registry
            .select(&Request::QuantizedDot {
                format: QuantType::Q8_0,
                row: &wrong,
                x: &input,
            })
            .unwrap_err(),
        KernelError::ShapeMismatch { .. }
    ));

    let mut values = [0f32; 2];
    let mut output = TensorViewMut::new(&mut values, metadata(2)).unwrap();
    assert!(matches!(
        registry
            .select(&Request::QuantizedMatvec {
                format: QuantType::Q4_0,
                matrix: &wrong,
                rows: 2,
                cols: 32,
                x: &input,
                out: &mut output,
            })
            .unwrap_err(),
        KernelError::ShapeMismatch { .. }
    ));
}

fn metadata_2d(rows: usize, cols: usize) -> TensorMetadata {
    TensorMetadata::contiguous(DType::F32, TensorShape::new(&[rows, cols]).unwrap()).unwrap()
}

#[test]
fn quantized_embedding_gathers_rows_and_rejects_bad_ids() {
    let registry = KernelRegistry::new();
    for (format, row, expected, kernel) in [
        (
            QuantType::Q4_0,
            q4_row(0x3C00, 0x99),
            1.0f32,
            "scalar.q4_0.embedding",
        ),
        (
            QuantType::Q8_0,
            q8_row(0x3C00, 1),
            1.0f32,
            "scalar.q8_0.embedding",
        ),
    ] {
        let mut matrix = row.clone();
        matrix.extend_from_slice(&row);
        let mut values = [7f32; 64];
        let mut output = TensorViewMut::new(&mut values, metadata_2d(2, 32)).unwrap();
        let result = registry
            .run(Request::QuantizedEmbedding {
                format,
                matrix: &matrix,
                rows: 2,
                cols: 32,
                ids: &[0, 1],
                out: &mut output,
            })
            .unwrap();
        assert_eq!(result.report.selected.id, kernel);
        assert_eq!(values[0], expected);
        assert_eq!(values[32], expected);
    }

    let row = q4_row(0x3C00, 0x88);
    let mut values = [0f32; 32];
    let mut output = TensorViewMut::new(&mut values, metadata_2d(1, 32)).unwrap();
    assert!(matches!(
        registry
            .select(&Request::QuantizedEmbedding {
                format: QuantType::Q4_0,
                matrix: &row,
                rows: 1,
                cols: 32,
                ids: &[1],
                out: &mut output,
            })
            .unwrap_err(),
        KernelError::InvalidEmbeddingId {
            id: 1,
            vocabulary: 1,
            ..
        }
    ));
}

#[test]
fn quantized_matmul_writes_one_output_row_per_token() {
    let registry = KernelRegistry::new();
    let mut x = vec![1f32; 32];
    x.extend(std::iter::repeat_n(2f32, 32));
    let input = TensorView::new(&x, metadata_2d(2, 32)).unwrap();
    for (format, row, selected) in [
        (QuantType::Q4_0, q4_row(0x3C00, 0x99), "scalar.q4_0.matmul"),
        (QuantType::Q8_0, q8_row(0x3C00, 1), "scalar.q8_0.matmul"),
    ] {
        let mut matrix = row.clone();
        matrix.extend_from_slice(&if format == QuantType::Q4_0 {
            q4_row(0x3C00, 0x88)
        } else {
            q8_row(0x3C00, 0)
        });
        let mut values = [7f32; 4];
        let mut output = TensorViewMut::new(&mut values, metadata_2d(2, 2)).unwrap();
        let result = registry
            .run(Request::QuantizedMatmul {
                format,
                matrix: &matrix,
                rows: 2,
                cols: 32,
                x: &input,
                out: &mut output,
            })
            .unwrap();
        assert_eq!(result.report.selected.id, selected);
        assert_eq!(values, [32.0, 0.0, 64.0, 0.0]);
    }

    let matrix = q4_row(0x3C00, 0x88);
    let mut values = [0f32; 4];
    let mut output = TensorViewMut::new(&mut values, metadata_2d(1, 2)).unwrap();
    let x = vec![1f32; 32];
    let input = TensorView::new(&x, metadata_2d(1, 32)).unwrap();
    assert!(matches!(
        registry
            .select(&Request::QuantizedMatmul {
                format: QuantType::Q4_0,
                matrix: &matrix,
                rows: 2,
                cols: 32,
                x: &input,
                out: &mut output,
            })
            .unwrap_err(),
        KernelError::ShapeMismatch { .. }
    ));
}

fn q4_1_row() -> Vec<u8> {
    let mut row = 0x3C00u16.to_le_bytes().to_vec();
    row.extend_from_slice(&0u16.to_le_bytes());
    row.extend_from_slice(&[0x99; 16]);
    row
}

fn q5_0_row() -> Vec<u8> {
    let mut row = 0x3C00u16.to_le_bytes().to_vec();
    row.extend_from_slice(&0u32.to_le_bytes());
    row.extend_from_slice(&[0x99; 16]);
    row
}

fn q5_1_row() -> Vec<u8> {
    let mut row = 0x3C00u16.to_le_bytes().to_vec();
    row.extend_from_slice(&0u16.to_le_bytes());
    row.extend_from_slice(&0u32.to_le_bytes());
    row.extend_from_slice(&[0x99; 16]);
    row
}

#[test]
fn q4_1_q5_0_q5_1_select_their_own_candidates() {
    let registry = KernelRegistry::new();
    let x = vec![1f32; 32];
    let input = TensorView::new(&x, metadata(32)).unwrap();
    for (format, row, expected, precision, prefix) in [
        (QuantType::Q4_1, q4_1_row(), 288.0, Precision::Q4_1, "q4_1"),
        (QuantType::Q5_0, q5_0_row(), -224.0, Precision::Q5_0, "q5_0"),
        (QuantType::Q5_1, q5_1_row(), 288.0, Precision::Q5_1, "q5_1"),
    ] {
        let result = registry
            .run(Request::QuantizedDot {
                format,
                row: &row,
                x: &input,
            })
            .unwrap();
        assert_eq!(result.scalar_value, Some(expected));
        assert_eq!(result.report.selected.id, format!("scalar.{prefix}.dot"));
        assert_eq!(result.report.selected.dtype, precision);

        let mut matrix = row.clone();
        matrix.extend_from_slice(&row);
        let mut values = [7f32; 2];
        let mut output = TensorViewMut::new(&mut values, metadata(2)).unwrap();
        let result = registry
            .run(Request::QuantizedMatvec {
                format,
                matrix: &matrix,
                rows: 2,
                cols: 32,
                x: &input,
                out: &mut output,
            })
            .unwrap();
        assert_eq!(values, [expected, expected]);
        assert_eq!(result.report.selected.id, format!("scalar.{prefix}.matvec"));
    }
}
