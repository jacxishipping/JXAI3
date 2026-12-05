use proptest::prelude::*;
use rci_quant::{
    Q4_0_BLOCK_BYTES, Q8_0_BLOCK_BYTES, QK, QuantError, QuantType, decode_q4_0_block,
    decode_q8_0_block, dequantize, dot, dot_q4_0, dot_q8_0, f16_bits_to_f32, matmul, matmul_q4_0,
    matmul_q8_0, matvec, matvec_q4_0, matvec_q8_0, row_bytes,
};

fn f16(bits: u16) -> [u8; 2] {
    bits.to_le_bytes()
}

fn q4_block(scale_bits: u16, qs: [u8; 16]) -> Vec<u8> {
    let mut block = Vec::with_capacity(Q4_0_BLOCK_BYTES);
    block.extend_from_slice(&f16(scale_bits));
    block.extend_from_slice(&qs);
    block
}

fn q8_block(scale_bits: u16, qs: [i8; 32]) -> Vec<u8> {
    let mut block = Vec::with_capacity(Q8_0_BLOCK_BYTES);
    block.extend_from_slice(&f16(scale_bits));
    block.extend(qs.iter().map(|&q| q as u8));
    block
}

#[test]
fn f16_conversion_handles_special_and_subnormal_values() {
    assert_eq!(f16_bits_to_f32(0x0000), 0.0);
    assert!(f16_bits_to_f32(0x8000).is_sign_negative());
    assert_eq!(f16_bits_to_f32(0x3c00), 1.0);
    assert_eq!(f16_bits_to_f32(0xc000), -2.0);
    assert_eq!(f16_bits_to_f32(0x3800), 0.5);
    assert_eq!(f16_bits_to_f32(0x7c00), f32::INFINITY);
    assert_eq!(f16_bits_to_f32(0xfc00), f32::NEG_INFINITY);
    assert!(f16_bits_to_f32(0x7e00).is_nan());
    assert_eq!(f16_bits_to_f32(0x0001), 2f32.powi(-24));
    assert_eq!(f16_bits_to_f32(0x03ff), 1023. * 2f32.powi(-24));
}

#[test]
fn q4_0_block_low_and_high_nibbles_decode_in_gguf_order() {
    let qs = std::array::from_fn(|index| index as u8);
    let block = q4_block(0x3c00, qs);
    let decoded = decode_q4_0_block(&block).unwrap();
    for index in 0..16 {
        assert_eq!(decoded[index], index as f32 - 8.);
        assert_eq!(decoded[index + 16], -8.);
    }
}

#[test]
fn q8_0_block_scales_signed_bytes() {
    let qs = std::array::from_fn(|i| i as i8 - 16);
    let block = q8_block(0x4000, qs);
    let decoded = decode_q8_0_block(&block).unwrap();
    for (index, &value) in decoded.iter().enumerate() {
        assert_eq!(value, 2. * (index as f32 - 16.));
    }
}

#[test]
fn dequantize_requires_exact_lengths_and_alignment() {
    let block = q4_block(0x3c00, [0x88; 16]);
    let mut out = [0.; QK];
    dequantize(QuantType::Q4_0, &block, &mut out).unwrap();
    assert_eq!(out, [0.; QK]);

    assert_eq!(
        dequantize(QuantType::Q4_0, &block, &mut [0.; QK - 1]).err(),
        Some(QuantError::LengthMismatch {
            expected: QK,
            actual: QK - 1
        })
    );
    assert_eq!(
        dequantize(QuantType::Q4_0, &block[..Q4_0_BLOCK_BYTES - 1], &mut out).err(),
        Some(QuantError::InvalidRowLength {
            format: QuantType::Q4_0,
            bytes: Q4_0_BLOCK_BYTES - 1,
            block_bytes: Q4_0_BLOCK_BYTES
        })
    );
    assert_eq!(
        decode_q4_0_block(&block[..Q4_0_BLOCK_BYTES - 1]).err(),
        Some(QuantError::InvalidRowLength {
            format: QuantType::Q4_0,
            bytes: Q4_0_BLOCK_BYTES - 1,
            block_bytes: Q4_0_BLOCK_BYTES
        })
    );
    assert_eq!(
        decode_q8_0_block(&block).err(),
        Some(QuantError::InvalidRowLength {
            format: QuantType::Q8_0,
            bytes: Q4_0_BLOCK_BYTES,
            block_bytes: Q8_0_BLOCK_BYTES
        })
    );
    assert_eq!(
        row_bytes(QuantType::Q4_0, 33),
        Err(QuantError::UnalignedColumns {
            cols: 33,
            block_elements: QK
        })
    );
    assert_eq!(
        row_bytes(QuantType::Q8_0, 64).unwrap(),
        2 * Q8_0_BLOCK_BYTES
    );
    assert_eq!(
        row_bytes(QuantType::Q4_0, usize::MAX),
        Err(QuantError::UnalignedColumns {
            cols: usize::MAX,
            block_elements: QK
        })
    );
}

#[test]
fn dot_matches_dequantized_products_for_both_formats() {
    let q4 = q4_block(0x3c00, std::array::from_fn(|i| (i as u8) * 17));
    let q8 = q8_block(0x3800, std::array::from_fn(|i| i as i8 - 16));
    let x: Vec<f32> = (0..QK).map(|i| (i as f32 - 11.) / 3.).collect();

    for (format, row) in [(QuantType::Q4_0, &q4), (QuantType::Q8_0, &q8)] {
        let mut decoded = [0.; QK];
        dequantize(format, row, &mut decoded).unwrap();
        let expected: f64 = decoded
            .iter()
            .zip(&x)
            .map(|(a, b)| f64::from(*a) * f64::from(*b))
            .sum();
        let actual = dot(format, row, &x).unwrap();
        assert!((f64::from(actual) - expected).abs() < 1e-5 * (1. + expected.abs()));
    }
    assert!(dot_q4_0(&q4, &x).is_ok());
    assert!(dot_q8_0(&q8, &x).is_ok());
    assert_eq!(
        dot_q4_0(&q4, &x[..QK - 1]),
        Err(QuantError::LengthMismatch {
            expected: QK,
            actual: QK - 1
        })
    );
}

#[test]
fn matvec_supports_multiple_rows_and_validates_before_writing() {
    let first = q4_block(0x3c00, [0x88; 16]);
    let second = q4_block(
        0x4000,
        std::array::from_fn(|i| (i as u8) | ((i as u8) << 4)),
    );
    let mut matrix = first.clone();
    matrix.extend_from_slice(&second);
    let x = [1.; QK];
    let mut out = [123.; 2];
    matvec_q4_0(&matrix, 2, QK, &x, &mut out).unwrap();
    let expected_first: f32 = decode_q4_0_block(&first).unwrap().iter().sum();
    let expected_second: f32 = decode_q4_0_block(&second).unwrap().iter().sum();
    assert_eq!(out[0], expected_first);
    assert_eq!(out[1], expected_second);
    assert_eq!(out[0], 0.);
    assert_eq!(out[1], -32.);

    let mut untouched = [7.; 2];
    assert_eq!(
        matvec_q4_0(&matrix, 2, 33, &x, &mut untouched),
        Err(QuantError::UnalignedColumns {
            cols: 33,
            block_elements: QK
        })
    );
    assert_eq!(untouched, [7.; 2]);
    assert_eq!(
        matvec_q4_0(&matrix[..matrix.len() - 1], 2, QK, &x, &mut untouched),
        Err(QuantError::InvalidMatrix {
            rows: 2,
            cols: QK,
            bytes: matrix.len() - 1
        })
    );
    assert_eq!(
        matvec_q4_0(&matrix, 2, QK, &x[..QK - 1], &mut untouched),
        Err(QuantError::LengthMismatch {
            expected: QK,
            actual: QK - 1
        })
    );
    assert_eq!(
        matvec_q4_0(&matrix, 2, QK, &x, &mut untouched[..1]),
        Err(QuantError::LengthMismatch {
            expected: 2,
            actual: 1
        })
    );
    let q8 = q8_block(0x3c00, [1; QK]);
    assert!(matvec_q8_0(&q8, 1, QK, &x, &mut [0.; 1]).is_ok());
}

#[test]
fn fused_matmul_decodes_each_block_once_across_tokens() {
    let first = q4_block(0x3c00, [0x88; 16]);
    let second = q4_block(
        0x4000,
        std::array::from_fn(|i| (i as u8) | ((i as u8) << 4)),
    );
    let mut matrix = first.clone();
    matrix.extend_from_slice(&second);
    let mut x = [0f32; 2 * QK];
    x[..QK].fill(1.);
    x[QK..].fill(2.);
    let mut fused = [0f32; 4];
    matmul_q4_0(&matrix, 2, QK, &x, 2, &mut fused).unwrap();

    let mut expected = [0f32; 4];
    for token in 0..2 {
        matvec_q4_0(
            &matrix,
            2,
            QK,
            &x[token * QK..(token + 1) * QK],
            &mut expected[token * 2..(token + 1) * 2],
        )
        .unwrap();
    }
    assert_eq!(fused, expected);
    assert_eq!(fused, [0., -32., 0., -64.]);

    let mut untouched = [7f32; 4];
    assert_eq!(
        matmul_q4_0(&matrix, 2, 33, &x, 2, &mut untouched),
        Err(QuantError::UnalignedColumns {
            cols: 33,
            block_elements: QK
        })
    );
    assert_eq!(untouched, [7.; 4]);
    assert_eq!(
        matmul_q4_0(&matrix, 2, QK, &x[..QK], 2, &mut untouched),
        Err(QuantError::LengthMismatch {
            expected: 2 * QK,
            actual: QK
        })
    );
    assert_eq!(
        matmul_q4_0(&matrix, 2, QK, &x, 2, &mut untouched[..3]),
        Err(QuantError::LengthMismatch {
            expected: 4,
            actual: 3
        })
    );
    let q8 = q8_block(0x3c00, [1; QK]);
    let mut q8_out = [0f32; 2];
    matmul_q8_0(&q8, 1, QK, &x, 2, &mut q8_out).unwrap();
    matmul(QuantType::Q4_0, &matrix, 2, QK, &x, 2, &mut fused).unwrap();
    assert_eq!(fused, expected);
}

#[test]
fn zero_column_matvec_is_empty() {
    let mut out = [0.; 3];
    matvec(QuantType::Q4_0, &[], 3, 0, &[], &mut out).unwrap();
    assert_eq!(out, [0.; 3]);
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]

    #[test]
    fn dot_accumulates_decoded_products(
        q4_bits in any::<[u8; 16]>(),
        q8_scale in any::<u16>(),
        q8_values in any::<[i8; 32]>(),
        x in prop::collection::vec(-8f32..8f32, QK),
    ) {
        let q4 = q4_block(0x3c00, q4_bits);
        let q8 = q8_block(q8_scale, q8_values);
        for (format, row) in [(QuantType::Q4_0, &q4), (QuantType::Q8_0, &q8)] {
            let mut decoded = [0f32; QK];
            dequantize(format, row, &mut decoded).unwrap();
            let expected: f64 = decoded.iter().zip(&x).map(|(a,b)| f64::from(*a)*f64::from(*b)).sum();
            let actual = dot(format, row, &x).unwrap();
            if expected.is_finite() {
                prop_assert!((f64::from(actual) - expected).abs() <= 1e-4 * (1. + expected.abs()), "{} != {}", actual, expected);
            }
        }
    }
}

#[test]
fn quantized_matrix_view_validates_and_multiplies() {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&0x3C00u16.to_le_bytes());
    bytes.extend_from_slice(&[0x99; 16]);
    bytes.extend_from_slice(&0x3C00u16.to_le_bytes());
    bytes.extend_from_slice(&[0x88; 16]);

    let matrix =
        rci_quant::QuantizedMatrix::new(rci_quant::QuantType::Q4_0, 2, 32, &bytes).unwrap();
    assert_eq!(
        (matrix.rows(), matrix.cols(), matrix.format()),
        (2, 32, rci_quant::QuantType::Q4_0)
    );
    let x = vec![1f32; 32];
    let mut out = [7f32; 2];
    matrix.matvec(&x, &mut out).unwrap();
    assert_eq!(out, [32.0, 0.0]);

    assert!(matches!(
        rci_quant::QuantizedMatrix::new(rci_quant::QuantType::Q4_0, 2, 32, &bytes[..35]),
        Err(rci_quant::QuantError::InvalidMatrix { .. })
    ));
    assert!(matches!(
        rci_quant::QuantizedMatrix::new(rci_quant::QuantType::Q4_0, 1, 16, &bytes),
        Err(rci_quant::QuantError::UnalignedColumns { .. })
    ));
}

#[test]
fn owned_quantized_matrix_shares_validated_bytes() {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&0x3C00u16.to_le_bytes());
    bytes.extend_from_slice(&[0x99; 16]);
    bytes.extend_from_slice(&0x3C00u16.to_le_bytes());
    bytes.extend_from_slice(&[0x88; 16]);

    let owned =
        rci_quant::OwnedQuantizedMatrix::new(rci_quant::QuantType::Q4_0, 2, 32, bytes.clone())
            .unwrap();
    assert_eq!(
        (owned.rows(), owned.cols(), owned.format()),
        (2, 32, rci_quant::QuantType::Q4_0)
    );
    assert_eq!(owned.bytes(), bytes.as_slice());

    let clone = owned.clone();
    let view = clone.as_matrix();
    let mut out = [7f32; 2];
    view.matvec(&[1f32; 32], &mut out).unwrap();
    assert_eq!(out, [32.0, 0.0]);

    assert!(matches!(
        rci_quant::OwnedQuantizedMatrix::new(
            rci_quant::QuantType::Q4_0,
            2,
            32,
            bytes[..35].to_vec()
        ),
        Err(rci_quant::QuantError::InvalidMatrix { .. })
    ));
}

#[test]
fn q4_1_uses_scale_and_minimum_without_nibble_offset() {
    let mut block = f16(0x3C00).to_vec();
    block.extend_from_slice(&f16(0x3800));
    let mut qs = [0u8; 16];
    qs[0] = 0x10;
    block.extend_from_slice(&qs);
    let values = rci_quant::decode_q4_1_block(&block).unwrap();
    assert_eq!(values[0], 0.5);
    assert_eq!(values[16], 1.5);
    assert_eq!(values[1], 0.5);
}

#[test]
fn q5_0_reads_high_bits_before_offsetting_by_sixteen() {
    let mut block = f16(0x3C00).to_vec();
    block.extend_from_slice(&0u32.to_le_bytes());
    let mut qs = [0u8; 16];
    qs[0] = 0x0f;
    block.extend_from_slice(&qs);
    let values = rci_quant::decode_q5_0_block(&block).unwrap();
    assert_eq!(values[0], -1.0);
    assert_eq!(values[16], -16.0);

    let mut high = f16(0x3C00).to_vec();
    high.extend_from_slice(&0x0001_0001u32.to_le_bytes());
    high.extend_from_slice(&[0xff; 16]);
    let values = rci_quant::decode_q5_0_block(&high).unwrap();
    assert_eq!(values[0], 15.0);
    assert_eq!(values[16], 15.0);
}

#[test]
fn q5_1_reads_high_bits_and_adds_minimum() {
    let mut block = f16(0x3C00).to_vec();
    block.extend_from_slice(&f16(0x3800));
    block.extend_from_slice(&0u32.to_le_bytes());
    let mut qs = [0u8; 16];
    qs[0] = 0x0f;
    block.extend_from_slice(&qs);
    let values = rci_quant::decode_q5_1_block(&block).unwrap();
    assert_eq!(values[0], 15.5);
    assert_eq!(values[16], 0.5);
}

#[test]
fn new_formats_dequantize_and_dot_through_the_generic_paths() {
    for (format, bytes) in [
        (QuantType::Q4_1, {
            let mut block = f16(0x3C00).to_vec();
            block.extend_from_slice(&f16(0x0000));
            block.extend_from_slice(&[0x01; 16]);
            block
        }),
        (QuantType::Q5_0, {
            let mut block = f16(0x3C00).to_vec();
            block.extend_from_slice(&0u32.to_le_bytes());
            block.extend_from_slice(&[0x00; 16]);
            block
        }),
        (QuantType::Q5_1, {
            let mut block = f16(0x3C00).to_vec();
            block.extend_from_slice(&f16(0x0000));
            block.extend_from_slice(&0u32.to_le_bytes());
            block.extend_from_slice(&[0x00; 16]);
            block
        }),
    ] {
        assert_eq!(bytes.len(), format.block_bytes());
        let mut decoded = [0f32; QK];
        dequantize(format, &bytes, &mut decoded).unwrap();
        let dot = dot(format, &bytes, &[1f32; QK]).unwrap();
        let expected: f32 = decoded.iter().sum();
        assert!((dot - expected).abs() <= 1e-6, "{format:?}");
        assert_eq!(row_bytes(format, QK).unwrap(), bytes.len());
    }
}

#[test]
fn f32_format_handles_unaligned_rows_and_matches_scalar_products() {
    let values = [1.5f32, -2.0, 0.25, 3.0, -4.5, 2.0, 0.5];
    let mut bytes = Vec::new();
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }

    assert_eq!(
        row_bytes(QuantType::F32, values.len()).unwrap(),
        4 * values.len()
    );
    let mut decoded = [0f32; 7];
    dequantize(QuantType::F32, &bytes, &mut decoded).unwrap();
    assert_eq!(decoded, values);

    let x = [2f32, 1., -1., 0.5, 3., -2., 1.];
    let expected: f64 = values
        .iter()
        .zip(x)
        .map(|(weight, input)| f64::from(*weight) * f64::from(input))
        .sum();
    assert_eq!(dot(QuantType::F32, &bytes, &x).unwrap(), expected as f32);

    let mut out = [7f32; 1];
    matvec(QuantType::F32, &bytes, 1, 7, &x, &mut out).unwrap();
    assert_eq!(out, [expected as f32]);

    assert_eq!(quantized_f32_matrix(&bytes, 1, 7).unwrap().cols(), 7);
}

#[test]
fn f32_matmul_accumulates_each_token_with_the_same_order_as_dot() {
    let rows = 2;
    let cols = 3;
    let values = [1f32, 2., 3., -1., 0.5, 4.];
    let mut bytes = Vec::new();
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    let x = [1f32, 2., -1., 3., 0.5, 2.];
    let mut out = [0f32; 4];
    matmul(QuantType::F32, &bytes, rows, cols, &x, 2, &mut out).unwrap();

    for token in 0..2 {
        for row in 0..rows {
            let mut sum = 0f64;
            for column in 0..cols {
                sum += f64::from(values[row * cols + column]) * f64::from(x[token * cols + column]);
            }
            assert_eq!(out[token * rows + row], sum as f32);
        }
    }
}

fn quantized_f32_matrix(
    bytes: &[u8],
    rows: usize,
    cols: usize,
) -> Result<rci_quant::QuantizedMatrix<'_>, QuantError> {
    rci_quant::QuantizedMatrix::new(QuantType::F32, rows, cols, bytes)
}

#[test]
fn unquantized_half_formats_decode_and_multiply_unaligned_rows() {
    let f16_bits = [0x3C00u16, 0xC000, 0x3E00, 0xB800, 0x4000, 0x3400];
    let bf16_bits = [0x3F80u16, 0xC000, 0x3FC0, 0xBF00, 0x4000, 0x3E80];
    let values = [1f32, -2., 1.5, -0.5, 2., 0.25];
    let x = [2f32, 4., -1.];
    let expected = [-7.5f32, 6.75];

    for (format, bits) in [
        (QuantType::F16, f16_bits.as_slice()),
        (QuantType::BF16, bf16_bits.as_slice()),
    ] {
        let bytes: Vec<u8> = bits.iter().flat_map(|bits| bits.to_le_bytes()).collect();
        assert_eq!(row_bytes(format, 3).unwrap(), 6);

        let mut decoded = [0f32; 6];
        dequantize(format, &bytes, &mut decoded).unwrap();
        assert_eq!(decoded, values);

        let mut out = [0f32; 2];
        matvec(format, &bytes, 2, 3, &x, &mut out).unwrap();
        assert_eq!(out, expected);

        let token_input: Vec<f32> = x.iter().chain(x.iter()).copied().collect();
        let mut tokens = [0f32; 4];
        matmul(format, &bytes, 2, 3, &token_input, 2, &mut tokens).unwrap();
        assert_eq!(tokens, [expected[0], expected[1], expected[0], expected[1]]);
        assert!(rci_quant::QuantizedMatrix::new(format, 2, 3, &bytes).is_ok());
    }
}
