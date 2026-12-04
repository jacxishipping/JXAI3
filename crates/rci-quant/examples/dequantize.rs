use rci_quant::{QK, QuantType, decode_q4_0_block, dot, f16_bits_to_f32, row_bytes};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("binary16 1.0 = {}", f16_bits_to_f32(0x3c00));
    let mut block = Vec::with_capacity(18);
    block.extend_from_slice(&0x3c00u16.to_le_bytes());
    block.extend(std::array::from_fn::<u8, 16, _>(|index| index as u8));
    let decoded = decode_q4_0_block(&block)?;
    println!("Q4_0 first half: {:?}", &decoded[..QK / 2]);
    let input = [1f32; QK];
    println!("dot(row, ones) = {}", dot(QuantType::Q4_0, &block, &input)?);
    println!(
        "row_bytes(Q8_0, 128) = {}",
        row_bytes(QuantType::Q8_0, 128)?
    );
    Ok(())
}
