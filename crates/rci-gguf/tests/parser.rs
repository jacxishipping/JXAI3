use proptest::prelude::*;
use rci_gguf::{GgufError, GgufInfo, MetadataValue, ParseLimits, TensorType};
use std::io::{Cursor, Read, Seek, SeekFrom};

fn u32v(out: &mut Vec<u8>, n: u32) {
    out.extend(n.to_le_bytes());
}
fn u64v(out: &mut Vec<u8>, n: u64) {
    out.extend(n.to_le_bytes());
}
fn string(out: &mut Vec<u8>, s: &str) {
    u64v(out, s.len() as u64);
    out.extend(s.as_bytes());
}
fn header(version: u32, tensors: u64, metadata: u64) -> Vec<u8> {
    let mut out = b"GGUF".to_vec();
    u32v(&mut out, version);
    u64v(&mut out, tensors);
    u64v(&mut out, metadata);
    out
}
fn kv(out: &mut Vec<u8>, key: &str, tag: u32, bytes: &[u8]) {
    string(out, key);
    u32v(out, tag);
    out.extend(bytes);
}
fn tensor(out: &mut Vec<u8>, name: &str, dims: &[u64], tag: u32, offset: u64) {
    string(out, name);
    u32v(out, dims.len() as u32);
    for &d in dims {
        u64v(out, d);
    }
    u32v(out, tag);
    u64v(out, offset);
}
fn pad(out: &mut Vec<u8>, alignment: usize) {
    out.resize(out.len().div_ceil(alignment) * alignment, 0);
}
fn parse(bytes: &[u8]) -> Result<GgufInfo, GgufError> {
    GgufInfo::read(&mut Cursor::new(bytes), &ParseLimits::default())
}
fn fixture(version: u32) -> Vec<u8> {
    let mut out = header(version, 1, 1);
    let mut arch = Vec::new();
    string(&mut arch, "llama");
    kv(&mut out, "general.architecture", 8, &arch);
    tensor(&mut out, "weight", &[3, 2], 0, 0);
    pad(&mut out, 32);
    for n in [1f32, 2., 3., 4., 5., 6.] {
        out.extend(n.to_le_bytes());
    }
    out
}

#[test]
fn valid_v2_v3_parse_absolute_ranges_without_architecture_claims() {
    for version in [2, 3] {
        let bytes = fixture(version);
        let info = parse(&bytes).unwrap();
        assert_eq!(info.version, version);
        assert_eq!(info.alignment, 32);
        assert_eq!(
            info.metadata["general.architecture"],
            MetadataValue::String("llama".into())
        );
        let t = &info.tensors[0];
        assert_eq!(t.dimensions, [3, 2]);
        assert_eq!(t.tensor_type, TensorType::F32);
        assert_eq!(t.byte_len, 24);
        assert_eq!(t.file_offset + t.byte_len, bytes.len() as u64);
        assert_eq!(t.file_offset % 32, 0);
        let start = t.file_offset as usize;
        assert_eq!(&bytes[start..start + 4], &1f32.to_le_bytes());
    }
}

#[test]
fn every_truncated_prefix_of_valid_tensor_file_fails() {
    let bytes = fixture(3);
    for end in 0..bytes.len() {
        assert!(parse(&bytes[..end]).is_err(), "prefix {end}");
    }
}

#[test]
fn metadata_types_and_nested_arrays_preserve_values() {
    let mut out = header(3, 0, 13);
    let values: Vec<(u32, Vec<u8>, MetadataValue)> = vec![
        (0, vec![255], MetadataValue::U8(255)),
        (1, vec![128], MetadataValue::I8(-128)),
        (
            2,
            65535u16.to_le_bytes().to_vec(),
            MetadataValue::U16(65535),
        ),
        (
            3,
            (-123i16).to_le_bytes().to_vec(),
            MetadataValue::I16(-123),
        ),
        (4, 1234u32.to_le_bytes().to_vec(), MetadataValue::U32(1234)),
        (
            5,
            (-1234i32).to_le_bytes().to_vec(),
            MetadataValue::I32(-1234),
        ),
        (
            6,
            f32::NAN.to_bits().to_le_bytes().to_vec(),
            MetadataValue::F32Bits(f32::NAN.to_bits()),
        ),
        (7, vec![1], MetadataValue::Bool(true)),
        (
            8,
            {
                let mut b = vec![];
                string(&mut b, "héllo");
                b
            },
            MetadataValue::String("héllo".into()),
        ),
        (
            9,
            {
                let mut b = vec![];
                u32v(&mut b, 9);
                u64v(&mut b, 1);
                u32v(&mut b, 0);
                u64v(&mut b, 2);
                b.extend([7, 8]);
                b
            },
            MetadataValue::Array {
                element_type: 9,
                values: vec![MetadataValue::Array {
                    element_type: 0,
                    values: vec![MetadataValue::U8(7), MetadataValue::U8(8)],
                }],
            },
        ),
        (
            10,
            u64::MAX.to_le_bytes().to_vec(),
            MetadataValue::U64(u64::MAX),
        ),
        (
            11,
            i64::MIN.to_le_bytes().to_vec(),
            MetadataValue::I64(i64::MIN),
        ),
        (
            12,
            f64::INFINITY.to_bits().to_le_bytes().to_vec(),
            MetadataValue::F64Bits(f64::INFINITY.to_bits()),
        ),
    ];
    for (tag, bytes, _) in &values {
        kv(&mut out, &format!("test.value_{tag}"), *tag, bytes);
    }
    let info = parse(&out).unwrap();
    for (tag, _, expected) in values {
        assert_eq!(info.metadata[&format!("test.value_{tag}")], expected);
    }
    let json = serde_json::to_string(&info).unwrap();
    assert!(!json.contains("null"));
}

#[test]
fn unsupported_versions_magic_and_types_fail_explicitly() {
    for version in [0, 1, 4, 3u32.swap_bytes()] {
        assert!(
            matches!(parse(&header(version, 0, 0)), Err(GgufError::UnsupportedVersion(v)) if v == version)
        );
    }
    assert!(parse(b"FUGG\x03\0\0\0").is_err());
    for type_id in [4, 5, 9, 31, u32::MAX] {
        let mut out = header(3, 1, 0);
        tensor(&mut out, "quant", &[32], type_id, 0);
        assert!(
            matches!(parse(&out), Err(GgufError::UnsupportedTensorType { type_id: id, .. }) if id == type_id)
        );
    }
}

#[test]
fn q4_1_q5_0_q5_1_tensor_ids_parse_with_block_layouts() {
    for (id, tensor_type, block_bytes) in [
        (3, TensorType::Q4_1, 20),
        (6, TensorType::Q5_0, 22),
        (7, TensorType::Q5_1, 24),
    ] {
        let mut out = header(3, 1, 0);
        tensor(&mut out, "quant", &[32], id, 0);
        pad(&mut out, 32);
        out.resize(out.len() + 32, 0);
        let info = parse(&out).unwrap();
        assert_eq!(info.tensors[0].tensor_type, tensor_type);
        assert_eq!(info.tensors[0].byte_len, block_bytes);
        assert_eq!(tensor_type.block_layout(), Some((32, block_bytes)));
    }
}

#[test]
fn unpacked_tensor_types_have_explicit_byte_sizes() {
    for (id, size) in [
        (0, 4),
        (1, 2),
        (24, 1),
        (25, 2),
        (26, 4),
        (27, 8),
        (28, 8),
        (30, 2),
    ] {
        let mut out = header(3, 1, 0);
        tensor(&mut out, "test", &[3], id, 0);
        pad(&mut out, 32);
        out.resize(out.len() + 3 * size, 0);
        assert_eq!(parse(&out).unwrap().tensors[0].byte_len, (3 * size) as u64);
    }
}

#[test]
fn q4_0_and_q8_0_tensors_validate_block_alignment_and_bytes() {
    for (id, block_bytes) in [(2u32, 18u64), (8, 34)] {
        let mut out = header(3, 1, 0);
        tensor(&mut out, "quant", &[32, 2], id, 0);
        pad(&mut out, 32);
        out.resize(out.len() + 2 * block_bytes as usize, 0);
        let info = parse(&out).unwrap();
        assert_eq!(info.tensors[0].dimensions, [32, 2]);
        assert_eq!(info.tensors[0].byte_len, 2 * block_bytes);

        let mut unaligned = header(3, 1, 0);
        tensor(&mut unaligned, "quant", &[3], id, 0);
        pad(&mut unaligned, 32);
        assert!(parse(&unaligned).is_err());
    }
}

#[test]
fn alignment_uses_relative_offsets_and_supports_multiples_of_eight() {
    for alignment in [8, 24, 32, 64] {
        let mut out = header(3, 2, 1);
        kv(
            &mut out,
            "general.alignment",
            4,
            &(alignment as u32).to_le_bytes(),
        );
        tensor(&mut out, "a", &[1], 0, alignment as u64);
        tensor(&mut out, "b", &[1], 0, 0);
        pad(&mut out, alignment);
        out.resize(out.len() + alignment + 4, 0);
        let info = parse(&out).unwrap();
        assert_eq!(info.data_offset % alignment as u64, 0);
        assert_eq!(
            info.tensors[0].file_offset,
            info.data_offset + alignment as u64
        );
    }
    for n in [0u32, 1, 7, 12] {
        let mut out = header(3, 0, 1);
        kv(&mut out, "general.alignment", 4, &n.to_le_bytes());
        assert!(parse(&out).is_err());
    }
    let mut out = header(3, 0, 1);
    kv(&mut out, "general.alignment", 10, &32u64.to_le_bytes());
    assert!(parse(&out).is_err());
}

#[test]
fn invalid_shapes_names_offsets_and_overlaps_are_rejected() {
    for dims in [
        vec![],
        vec![0],
        vec![1; 5],
        vec![u64::MAX, 2],
        vec![u64::MAX],
    ] {
        let mut out = header(3, 1, 0);
        tensor(&mut out, "a", &dims, 0, 0);
        pad(&mut out, 32);
        assert!(parse(&out).is_err());
    }
    for name in ["", "a\0b", &"x".repeat(65)] {
        let mut out = header(3, 1, 0);
        tensor(&mut out, name, &[1], 0, 0);
        pad(&mut out, 32);
        out.extend([0; 4]);
        assert!(parse(&out).is_err());
    }
    for offset in [1, 32, u64::MAX - 31] {
        let mut out = header(3, 1, 0);
        tensor(&mut out, "a", &[1], 0, offset);
        pad(&mut out, 32);
        out.extend([0; 4]);
        assert!(parse(&out).is_err());
    }
    for (name, offset) in [("a", 32), ("b", 0), ("b", 32)] {
        let mut out = header(3, 2, 0);
        tensor(&mut out, "a", &[16], 0, 0);
        tensor(&mut out, name, &[1], 0, offset);
        pad(&mut out, 32);
        out.extend([0; 128]);
        assert!(parse(&out).is_err());
    }
}

#[test]
fn malformed_metadata_rejects_duplicates_encoding_keys_and_values() {
    for key in ["", "general..name", "UPPER", "a.b-c", "héllo"] {
        let mut out = header(3, 0, 1);
        kv(&mut out, key, 0, &[0]);
        assert!(parse(&out).is_err());
    }
    let mut out = header(3, 0, 2);
    kv(&mut out, "a", 0, &[0]);
    kv(&mut out, "a", 0, &[1]);
    assert!(parse(&out).is_err());
    for (tag, bytes) in [
        (7, vec![2]),
        (13, vec![]),
        (8, {
            let mut b = 1u64.to_le_bytes().to_vec();
            b.push(255);
            b
        }),
        (9, {
            let mut b = 13u32.to_le_bytes().to_vec();
            b.extend(0u64.to_le_bytes());
            b
        }),
    ] {
        let mut out = header(3, 0, 1);
        kv(&mut out, "a", tag, &bytes);
        assert!(parse(&out).is_err());
    }
}

#[test]
fn counts_strings_values_and_directory_have_enforced_budgets() {
    let defaults = ParseLimits::default();
    for bytes in [header(3, u64::MAX, 0), header(3, 0, u64::MAX)] {
        assert!(matches!(
            parse(&bytes),
            Err(GgufError::LimitExceeded { .. })
        ));
    }
    let mut huge_string = header(3, 0, 1);
    u64v(&mut huge_string, u64::MAX);
    assert!(matches!(
        parse(&huge_string),
        Err(GgufError::LimitExceeded { .. })
    ));
    let mut huge_array = header(3, 0, 1);
    let mut value = 0u32.to_le_bytes().to_vec();
    value.extend(u64::MAX.to_le_bytes());
    kv(&mut huge_array, "a", 9, &value);
    assert!(matches!(
        parse(&huge_array),
        Err(GgufError::LimitExceeded { .. })
    ));
    let bytes = fixture(3);
    for limits in [
        ParseLimits {
            max_metadata_entries: 0,
            ..defaults.clone()
        },
        ParseLimits {
            max_tensors: 0,
            ..defaults.clone()
        },
        ParseLimits {
            max_string_bytes: 1,
            ..defaults.clone()
        },
        ParseLimits {
            max_total_string_bytes: 21,
            ..defaults.clone()
        },
        ParseLimits {
            max_values: 0,
            ..defaults.clone()
        },
        ParseLimits {
            max_directory_bytes: 24,
            ..defaults.clone()
        },
    ] {
        assert!(matches!(
            GgufInfo::read(&mut Cursor::new(&bytes), &limits),
            Err(GgufError::LimitExceeded { .. })
        ));
    }
    for limits in [
        ParseLimits {
            max_array_elements: 1,
            ..defaults.clone()
        },
        ParseLimits {
            max_values: 2,
            ..defaults.clone()
        },
        ParseLimits {
            max_array_depth: 0,
            ..defaults
        },
    ] {
        let mut out = header(3, 0, 1);
        let mut array = 0u32.to_le_bytes().to_vec();
        array.extend(2u64.to_le_bytes());
        array.extend([1, 2]);
        kv(&mut out, "a", 9, &array);
        assert!(matches!(
            GgufInfo::read(&mut Cursor::new(out), &limits),
            Err(GgufError::LimitExceeded { .. })
        ));
    }
}

#[test]
fn deeply_nested_arrays_hit_a_depth_limit_without_unbounded_recursion() {
    let mut bytes = header(3, 0, 1);
    string(&mut bytes, "a");
    u32v(&mut bytes, 9);
    for _ in 0..100 {
        u32v(&mut bytes, 9);
        u64v(&mut bytes, 1);
    }
    assert!(matches!(
        parse(&bytes),
        Err(GgufError::LimitExceeded {
            resource: "array nesting depth",
            ..
        })
    ));
    let limits = ParseLimits {
        max_array_depth: u32::MAX,
        ..ParseLimits::default()
    };
    assert!(GgufInfo::read(&mut Cursor::new(bytes), &limits).is_err());
}

struct DirectoryOnly {
    cursor: Cursor<Vec<u8>>,
    data_offset: u64,
}
impl Read for DirectoryOnly {
    fn read(&mut self, bytes: &mut [u8]) -> std::io::Result<usize> {
        assert!(
            self.cursor.position() + bytes.len() as u64 <= self.data_offset,
            "parser attempted weight read"
        );
        self.cursor.read(bytes)
    }
}
impl Seek for DirectoryOnly {
    fn seek(&mut self, position: SeekFrom) -> std::io::Result<u64> {
        self.cursor.seek(position)
    }
}
#[test]
fn parser_seeks_to_start_and_never_reads_tensor_payload() {
    let bytes = fixture(3);
    let info = parse(&bytes).unwrap();
    let mut input = DirectoryOnly {
        cursor: Cursor::new(bytes),
        data_offset: info.data_offset,
    };
    input.cursor.set_position(5);
    assert!(GgufInfo::read(&mut input, &ParseLimits::default()).is_ok());
}

proptest! {
    #[test]
    fn arbitrary_bytes_do_not_panic(bytes in prop::collection::vec(any::<u8>(),0..2048)) {
        let _ = parse(&bytes);
    }
    #[test]
    fn mutated_valid_directories_are_bounded(index in any::<usize>(), value in any::<u8>()) {
        let mut bytes=fixture(3);
        let i=index%bytes.len(); bytes[i]=value;
        if let Ok(info)=parse(&bytes) {
            for tensor in info.tensors {
                prop_assert!(tensor.file_offset >= info.data_offset);
                prop_assert!(tensor.file_offset.checked_add(tensor.byte_len).unwrap() <= bytes.len() as u64);
                prop_assert_eq!(tensor.relative_offset%u64::from(info.alignment),0);
            }
        }
    }
}

#[test]
fn nested_arrays_share_a_reservation_budget() {
    let mut bytes = header(3, 0, 1);
    string(&mut bytes, "a");
    u32v(&mut bytes, 9);
    u32v(&mut bytes, 9);
    u64v(&mut bytes, 4);
    u32v(&mut bytes, 0);
    u64v(&mut bytes, 4);
    // Supply enough bytes for both minimum-wire-size checks. The first
    // descendant reservation exceeds the global budget before values decode.
    bytes.extend([0; 48]);
    let limits = ParseLimits {
        max_values: 6,
        ..ParseLimits::default()
    };
    assert!(matches!(
        GgufInfo::read(&mut Cursor::new(bytes), &limits),
        Err(GgufError::LimitExceeded {
            resource: "reserved array slots",
            ..
        })
    ));
}

#[test]
fn array_reservations_require_the_minimum_encoded_payload() {
    for (tag, width) in [(0, 1), (2, 2), (4, 4), (8, 8), (9, 12), (12, 8)] {
        let mut bytes = header(3, 0, 1);
        string(&mut bytes, "a");
        u32v(&mut bytes, 9);
        u32v(&mut bytes, tag);
        u64v(&mut bytes, 3);
        bytes.resize(bytes.len() + 3 * width - 1, 0);
        assert!(
            matches!(
                parse(&bytes),
                Err(GgufError::Invalid {
                    reason: "truncated directory",
                    ..
                })
            ),
            "element tag {tag}"
        );
    }
}

proptest! {
    #[test]
    fn structured_nested_arrays_round_trip(rows in prop::collection::vec(prop::collection::vec(any::<u16>(), 0..16), 0..16)) {
        let mut bytes = header(3, 0, 1);
        string(&mut bytes, "test.rows");
        u32v(&mut bytes, 9);
        u32v(&mut bytes, 9);
        u64v(&mut bytes, rows.len() as u64);
        for row in &rows {
            u32v(&mut bytes, 2);
            u64v(&mut bytes, row.len() as u64);
            for n in row { bytes.extend(n.to_le_bytes()); }
        }
        let expected = MetadataValue::Array {
            element_type: 9,
            values: rows.iter().map(|row| MetadataValue::Array {
                element_type: 2,
                values: row.iter().copied().map(MetadataValue::U16).collect(),
            }).collect(),
        };
        let limits = ParseLimits {
            max_values: 1 + rows.len() as u64 + rows.iter().map(|r| r.len() as u64).sum::<u64>(),
            ..ParseLimits::default()
        };
        let info = GgufInfo::read(&mut Cursor::new(&bytes), &limits).unwrap();
        prop_assert_eq!(&info.metadata["test.rows"], &expected);
        // Removing the final byte always truncates a nonempty encoded directory.
        bytes.pop();
        prop_assert!(parse(&bytes).is_err());
    }
}
