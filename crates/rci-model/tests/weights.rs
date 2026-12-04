use std::collections::BTreeMap;

use rci_gguf::{GgufInfo, TensorInfo, TensorType};
use rci_model::{WeightError, decode_tensor};

const LIMIT: u64 = 1 << 20;

fn info(tensor: TensorInfo) -> GgufInfo {
    GgufInfo {
        version: 3,
        file_len: 0,
        alignment: 32,
        data_offset: 0,
        metadata: BTreeMap::new(),
        tensors: vec![tensor],
    }
}

fn tensor(
    name: &str,
    dimensions: Vec<u64>,
    tensor_type: TensorType,
    offset: u64,
    byte_len: u64,
) -> TensorInfo {
    TensorInfo {
        name: name.into(),
        dimensions,
        tensor_type,
        relative_offset: 0,
        file_offset: offset,
        byte_len,
    }
}

fn at_offset(offset: usize, payload: &[u8]) -> Vec<u8> {
    let mut storage = vec![0xAA; offset];
    storage.extend_from_slice(payload);
    storage
}

#[test]
fn f32_tensor_reverses_gguf_dimensions() {
    let values = [0f32, 1., 2., 3., 4., 5.];
    let payload: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let directory = info(tensor("w", vec![2, 3], TensorType::F32, 7, 24));
    let storage = at_offset(7, &payload);

    let decoded = decode_tensor(&directory, &storage, "w", LIMIT).unwrap();
    assert_eq!(decoded.metadata().shape().dimensions(), &[3, 2]);
    assert_eq!(decoded.as_slice(), &values);
}

#[test]
fn f16_tensor_decodes_half_precision() {
    let bits = [0x3C00u16, 0x3800, 0xC000];
    let payload: Vec<u8> = bits.iter().flat_map(|b| b.to_le_bytes()).collect();
    let directory = info(tensor("h", vec![3], TensorType::F16, 0, 6));
    let storage = at_offset(0, &payload);

    let decoded = decode_tensor(&directory, &storage, "h", LIMIT).unwrap();
    assert_eq!(decoded.metadata().shape().dimensions(), &[3]);
    assert_eq!(decoded.as_slice(), &[1.0, 0.5, -2.0]);
}

#[test]
fn bf16_tensor_decodes_bfloat16() {
    let bits = [0x3F80u16, 0x4000, 0xBF80];
    let payload: Vec<u8> = bits.iter().flat_map(|b| b.to_le_bytes()).collect();
    let directory = info(tensor("b", vec![3], TensorType::BF16, 0, 6));
    let storage = at_offset(0, &payload);

    let decoded = decode_tensor(&directory, &storage, "b", LIMIT).unwrap();
    assert_eq!(decoded.as_slice(), &[1.0, 2.0, -1.0]);
}

#[test]
fn q4_0_tensor_decodes_blocks_in_gguf_order() {
    let mut payload = Vec::new();
    payload.extend_from_slice(&0x3C00u16.to_le_bytes());
    payload.extend_from_slice(&[0x89; 16]);
    payload.extend_from_slice(&0x3C00u16.to_le_bytes());
    payload.extend_from_slice(&[0x88; 16]);

    let directory = info(tensor("q", vec![32, 2], TensorType::Q4_0, 0, 36));
    let storage = at_offset(0, &payload);

    let decoded = decode_tensor(&directory, &storage, "q", LIMIT).unwrap();
    assert_eq!(decoded.metadata().shape().dimensions(), &[2, 32]);
    let values = decoded.as_slice();
    assert!(values[..16].iter().all(|value| *value == 1.0));
    assert!(values[16..32].iter().all(|value| *value == 0.0));
    assert!(values[32..].iter().all(|value| *value == 0.0));
}

#[test]
fn q8_0_tensor_decodes_blocks_in_gguf_order() {
    let mut payload = Vec::new();
    payload.extend_from_slice(&0x3C00u16.to_le_bytes());
    payload.extend_from_slice(&[0x01u8; 32]);
    payload.extend_from_slice(&0x3800u16.to_le_bytes());
    payload.extend_from_slice(&[0xFEu8; 32]);

    let directory = info(tensor("q", vec![64], TensorType::Q8_0, 0, 68));
    let storage = at_offset(0, &payload);

    let decoded = decode_tensor(&directory, &storage, "q", LIMIT).unwrap();
    assert_eq!(decoded.metadata().shape().dimensions(), &[64]);
    assert!(decoded.as_slice()[..32].iter().all(|v| *v == 1.0));
    assert!(decoded.as_slice()[32..].iter().all(|v| *v == -1.0));
}

#[test]
fn absent_tensor_is_reported() {
    let directory = info(tensor("present", vec![1], TensorType::F32, 0, 4));
    let storage = vec![0u8; 4];
    assert_eq!(
        decode_tensor(&directory, &storage, "absent", LIMIT).unwrap_err(),
        WeightError::MissingTensor("absent".into())
    );
}

#[test]
fn range_past_end_is_reported() {
    let directory = info(tensor("w", vec![1], TensorType::F32, 0, 4));
    let storage = vec![0u8; 2];
    assert!(matches!(
        decode_tensor(&directory, &storage, "w", LIMIT).unwrap_err(),
        WeightError::RangeOutOfBounds { file_len: 2, .. }
    ));
}

#[test]
fn byte_length_mismatch_is_reported() {
    let directory = info(tensor("w", vec![2], TensorType::F32, 0, 4));
    let storage = vec![0u8; 8];
    assert!(matches!(
        decode_tensor(&directory, &storage, "w", LIMIT).unwrap_err(),
        WeightError::ByteLengthMismatch {
            expected: 8,
            actual: 4,
            ..
        }
    ));
}

#[test]
fn unaligned_quantized_length_is_reported() {
    let directory = info(tensor("q", vec![16], TensorType::Q4_0, 0, 18));
    let storage = vec![0u8; 18];
    assert!(matches!(
        decode_tensor(&directory, &storage, "q", LIMIT).unwrap_err(),
        WeightError::UnalignedQuantized {
            elements: 16,
            block_elements: 32,
            ..
        }
    ));
}

#[test]
fn unsupported_type_is_reported() {
    let directory = info(tensor("w", vec![1], TensorType::F64, 0, 8));
    let storage = vec![0u8; 8];
    assert!(matches!(
        decode_tensor(&directory, &storage, "w", LIMIT).unwrap_err(),
        WeightError::UnsupportedType {
            tensor_type: TensorType::F64,
            ..
        }
    ));
}

#[test]
fn allocation_limit_is_enforced_before_decoding() {
    let directory = info(tensor("w", vec![2], TensorType::F32, 0, 8));
    let storage = vec![0u8; 8];
    assert!(matches!(
        decode_tensor(&directory, &storage, "w", 4).unwrap_err(),
        WeightError::Tensor(rci_tensor::TensorError::AllocationLimit {
            required: 8,
            limit: 4
        })
    ));
}
