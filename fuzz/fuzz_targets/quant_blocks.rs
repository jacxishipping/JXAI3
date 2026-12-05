#![no_main]

use libfuzzer_sys::fuzz_target;
use rci_quant::{dequantize, QuantType};

const FORMATS: [QuantType; 5] = [
    QuantType::Q4_0,
    QuantType::Q4_1,
    QuantType::Q5_0,
    QuantType::Q5_1,
    QuantType::Q8_0,
];

fuzz_target!(|data: &[u8]| {
    for format in FORMATS {
        let block_bytes = format.block_bytes();
        let blocks = data.len() / block_bytes;
        if blocks == 0 {
            continue;
        }
        let mut decoded = vec![0f32; blocks * 32];
        let _ = dequantize(format, &data[..blocks * block_bytes], &mut decoded);
    }
});
