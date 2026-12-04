use std::collections::BTreeMap;

use rci_gguf::{GgufInfo, TensorInfo, TensorType};
use rci_model::{decode_tensor, packed_matrix};

fn tensor(name: &str, dimensions: Vec<u64>, tensor_type: TensorType, byte_len: u64) -> TensorInfo {
    TensorInfo {
        name: name.into(),
        dimensions,
        tensor_type,
        relative_offset: 0,
        file_offset: 0,
        byte_len,
    }
}

fn info(tensor: TensorInfo, file_len: u64) -> GgufInfo {
    GgufInfo {
        version: 3,
        file_len,
        alignment: 32,
        data_offset: 0,
        metadata: BTreeMap::new(),
        tensors: vec![tensor],
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let f32_info = info(tensor("f32", vec![2, 3], TensorType::F32, 24), 24);
    let f32_bytes: Vec<u8> = (0..6)
        .flat_map(|index| (index as f32).to_le_bytes())
        .collect();
    let float = decode_tensor(&f32_info, &f32_bytes, "f32", 1 << 20)?;
    println!(
        "f32 shape={:?} values={:?}",
        float.metadata().shape().dimensions(),
        float.as_slice()
    );

    let mut q4_bytes = Vec::new();
    q4_bytes.extend_from_slice(&0x3C00u16.to_le_bytes());
    q4_bytes.extend_from_slice(&[0x99; 16]);
    let q4_info = info(tensor("q4", vec![32], TensorType::Q4_0, 18), 18);
    let quantized = decode_tensor(&q4_info, &q4_bytes, "q4", 1 << 20)?;
    println!(
        "q4_0 shape={:?} first={} last={}",
        quantized.metadata().shape().dimensions(),
        quantized.as_slice()[0],
        quantized.as_slice()[31]
    );

    let mut packed_bytes = q4_bytes.clone();
    packed_bytes.extend_from_slice(&q4_bytes);
    let packed_info = info(tensor("packed", vec![32, 2], TensorType::Q4_0, 36), 36);
    let matrix = packed_matrix(&packed_info, &packed_bytes, "packed")?;
    println!(
        "packed format={:?} rows={} cols={} encoded_bytes={}",
        matrix.format(),
        matrix.rows(),
        matrix.cols(),
        matrix.bytes().len()
    );
    Ok(())
}
