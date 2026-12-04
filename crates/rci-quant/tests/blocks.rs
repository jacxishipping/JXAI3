use proptest::prelude::*;
use rci_quant::{
    Q4_0_BLOCK_BYTES, Q8_0_BLOCK_BYTES, QK, QuantError, QuantType, decode_q4_0_block,
    decode_q8_0_block, dequantize, dot, dot_q4_0, dot_q8_0, f16_bits_to_f32, matvec, matvec_q4_0,
    matvec_q8_0, row_bytes,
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

    for format in [QuantType::Q4_0, QuantType::Q8_0] {
        let row = match format {
            QuantType::Q4_0 => &q4,
            QuantType::Q8_0 => &q8,
        };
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
        for format in [QuantType::Q4_0, QuantType::Q8_0] {
            let row = match format { QuantType::Q4_0 => &q4, QuantType::Q8_0 => &q8 };
            let expected: f64 = match format {
                QuantType::Q4_0 => decode_q4_0_block(row).unwrap().iter().zip(&x).map(|(a,b)| f64::from(*a)*f64::from(*b)).sum(),
                QuantType::Q8_0 => decode_q8_0_block(row).unwrap().iter().zip(&x).map(|(a,b)| f64::from(*a)*f64::from(*b)).sum(),
            };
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
