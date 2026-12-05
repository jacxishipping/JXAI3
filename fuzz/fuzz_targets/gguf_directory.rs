#![no_main]

use std::io::Cursor;

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let _ = rci_gguf::GgufInfo::read(&mut Cursor::new(data), &rci_gguf::ParseLimits::default());
});
