use crate::{GgufError, GgufInfo, MetadataValue, ParseLimits, TensorInfo, TensorType};
use std::collections::{BTreeMap, BTreeSet};
use std::io::{Read, Seek, SeekFrom};

type Result<T> = std::result::Result<T, GgufError>;
struct Parser<'a, R> {
    reader: &'a mut R,
    limits: &'a ParseLimits,
    position: u64,
    file_len: u64,
    string_bytes: u64,
    values: u64,
    reserved_array_slots: u64,
}
impl<R: Read + Seek> Parser<'_, R> {
    fn invalid(&self, reason: &'static str) -> GgufError {
        GgufError::Invalid {
            offset: self.position,
            reason,
        }
    }
    fn limit(&self, resource: &'static str) -> GgufError {
        GgufError::LimitExceeded {
            offset: self.position,
            resource,
        }
    }
    fn check_read(&self, bytes: u64) -> Result<u64> {
        let end = self
            .position
            .checked_add(bytes)
            .ok_or_else(|| self.invalid("directory offset overflow"))?;
        if end > self.limits.max_directory_bytes {
            return Err(self.limit("directory bytes"));
        }
        if end > self.file_len {
            return Err(self.invalid("truncated directory"));
        }
        Ok(end)
    }
    fn bytes<const N: usize>(&mut self) -> Result<[u8; N]> {
        let end = self.check_read(N as u64)?;
        let mut bytes = [0u8; N];
        self.reader.read_exact(&mut bytes)?;
        self.position = end;
        Ok(bytes)
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.bytes()?))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.bytes()?))
    }
    fn string(&mut self, maximum: u64) -> Result<String> {
        let len = self.u64()?;
        if len > maximum.min(self.limits.max_string_bytes) {
            return Err(self.limit("string bytes"));
        }
        let total = self
            .string_bytes
            .checked_add(len)
            .ok_or_else(|| self.limit("total string bytes"))?;
        if total > self.limits.max_total_string_bytes {
            return Err(self.limit("total string bytes"));
        }
        let end = self.check_read(len)?;
        let len = usize::try_from(len).map_err(|_| self.limit("addressable string bytes"))?;
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(len)
            .map_err(|_| GgufError::AllocationFailed)?;
        bytes.resize(len, 0);
        self.reader.read_exact(&mut bytes)?;
        self.position = end;
        self.string_bytes = total;
        String::from_utf8(bytes).map_err(|_| self.invalid("string is not UTF-8"))
    }
    fn value(&mut self, tag: u32, depth: u32) -> Result<MetadataValue> {
        self.values = self
            .values
            .checked_add(1)
            .ok_or_else(|| self.limit("value count"))?;
        if self.values > self.limits.max_values {
            return Err(self.limit("value count"));
        }
        use MetadataValue::*;
        Ok(match tag {
            0 => U8(self.bytes::<1>()?[0]),
            1 => I8(i8::from_le_bytes(self.bytes()?)),
            2 => U16(u16::from_le_bytes(self.bytes()?)),
            3 => I16(i16::from_le_bytes(self.bytes()?)),
            4 => U32(self.u32()?),
            5 => I32(i32::from_le_bytes(self.bytes()?)),
            6 => F32Bits(self.u32()?),
            7 => Bool(match self.bytes::<1>()?[0] {
                0 => false,
                1 => true,
                _ => return Err(self.invalid("boolean must be 0 or 1")),
            }),
            8 => String(self.string(u64::MAX)?),
            9 => {
                if depth >= self.limits.max_array_depth.min(32) {
                    return Err(self.limit("array nesting depth"));
                }
                let element_type = self.u32()?;
                if element_type > 12 {
                    return Err(self.invalid("unknown array element type"));
                }
                let len = self.u64()?;
                if len > self.limits.max_array_elements
                    || len > self.limits.max_values.saturating_sub(self.values)
                {
                    return Err(self.limit("array elements"));
                }
                // Count reservations globally: ancestors still own their unfilled
                // slots while a nested array is being decoded.
                let reserved = self
                    .reserved_array_slots
                    .checked_add(len)
                    .filter(|&n| n <= self.limits.max_values)
                    .ok_or_else(|| self.limit("reserved array slots"))?;
                let minimum_bytes = match element_type {
                    0 | 1 | 7 => 1,
                    2 | 3 => 2,
                    4..=6 => 4,
                    8 | 10..=12 => 8,
                    9 => 12,
                    _ => unreachable!(),
                };
                let bytes = len
                    .checked_mul(minimum_bytes)
                    .ok_or_else(|| self.invalid("array byte length overflow"))?;
                self.check_read(bytes)?;
                self.reserved_array_slots = reserved;
                let len =
                    usize::try_from(len).map_err(|_| self.limit("addressable array elements"))?;
                let mut values = Vec::new();
                values
                    .try_reserve_exact(len)
                    .map_err(|_| GgufError::AllocationFailed)?;
                for _ in 0..len {
                    values.push(self.value(element_type, depth + 1)?);
                }
                Array {
                    element_type,
                    values,
                }
            }
            10 => U64(self.u64()?),
            11 => I64(i64::from_le_bytes(self.bytes()?)),
            12 => F64Bits(self.u64()?),
            _ => return Err(self.invalid("unknown metadata type")),
        })
    }
}

pub(crate) fn parse<R: Read + Seek>(reader: &mut R, limits: &ParseLimits) -> Result<GgufInfo> {
    let file_len = reader.seek(SeekFrom::End(0))?;
    reader.seek(SeekFrom::Start(0))?;
    let mut p = Parser {
        reader,
        limits,
        position: 0,
        file_len,
        string_bytes: 0,
        values: 0,
        reserved_array_slots: 0,
    };
    if p.bytes::<4>()? != *b"GGUF" {
        return Err(p.invalid("bad magic"));
    }
    let version = p.u32()?;
    if !matches!(version, 2 | 3) {
        return Err(GgufError::UnsupportedVersion(version));
    }
    let tensor_count = p.u64()?;
    let metadata_count = p.u64()?;
    if tensor_count > limits.max_tensors {
        return Err(p.limit("tensor count"));
    }
    if metadata_count > limits.max_metadata_entries {
        return Err(p.limit("metadata count"));
    }
    let mut metadata = BTreeMap::new();
    for _ in 0..metadata_count {
        let key = p.string(65_535)?;
        // Standard keys contain lower_snake_case segments, including numeric indices.
        if key.split('.').any(|s| {
            s.is_empty()
                || !s
                    .bytes()
                    .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
        }) {
            return Err(p.invalid("invalid metadata key"));
        }
        if metadata.contains_key(&key) {
            return Err(p.invalid("duplicate metadata key"));
        }
        let tag = p.u32()?;
        let value = p.value(tag, 0)?;
        metadata.insert(key, value);
    }
    let alignment = match metadata.get("general.alignment") {
        None => 32,
        Some(MetadataValue::U32(n)) if *n != 0 && n % 8 == 0 => *n,
        _ => return Err(p.invalid("alignment must be a positive uint32 multiple of 8")),
    };
    let mut tensors = Vec::new();
    let mut names = BTreeSet::new();
    for _ in 0..tensor_count {
        let name = p.string(64)?;
        if name.is_empty() || name.contains('\0') {
            return Err(p.invalid("invalid tensor name"));
        }
        if !names.insert(name.clone()) {
            return Err(p.invalid("duplicate tensor name"));
        }
        let rank = p.u32()?;
        if !(1..=4).contains(&rank) {
            return Err(p.invalid("tensor rank must be 1 through 4"));
        }
        let mut dimensions = Vec::new();
        let mut elements = 1u64;
        for _ in 0..rank {
            let d = p.u64()?;
            if d == 0 {
                return Err(p.invalid("zero tensor dimension"));
            }
            elements = elements
                .checked_mul(d)
                .ok_or_else(|| p.invalid("tensor element count overflow"))?;
            dimensions.push(d);
        }
        let type_id = p.u32()?;
        let tensor_type = match type_id {
            0 => TensorType::F32,
            1 => TensorType::F16,
            2 => TensorType::Q4_0,
            3 => TensorType::Q4_1,
            6 => TensorType::Q5_0,
            7 => TensorType::Q5_1,
            8 => TensorType::Q8_0,
            24 => TensorType::I8,
            25 => TensorType::I16,
            26 => TensorType::I32,
            27 => TensorType::I64,
            28 => TensorType::F64,
            30 => TensorType::BF16,
            _ => return Err(GgufError::UnsupportedTensorType { name, type_id }),
        };
        let byte_len = if let Some((block_elements, block_bytes)) = tensor_type.block_layout() {
            // GGUF dimensions are ordered fastest-first, so the block format
            // applies to dimension zero. Total elements then remain divisible.
            if dimensions[0] % block_elements != 0 {
                return Err(p.invalid("quantized tensor row is not block-aligned"));
            }
            elements
                .checked_div(block_elements)
                .and_then(|blocks| blocks.checked_mul(block_bytes))
                .ok_or_else(|| p.invalid("tensor byte length overflow"))?
        } else {
            elements
                .checked_mul(
                    tensor_type
                        .element_bytes()
                        .ok_or_else(|| p.invalid("missing tensor element size"))?,
                )
                .ok_or_else(|| p.invalid("tensor byte length overflow"))?
        };
        let relative_offset = p.u64()?;
        if relative_offset % u64::from(alignment) != 0 {
            return Err(p.invalid("unaligned tensor offset"));
        }
        tensors
            .try_reserve(1)
            .map_err(|_| GgufError::AllocationFailed)?;
        tensors.push(TensorInfo {
            name,
            dimensions,
            tensor_type,
            relative_offset,
            file_offset: 0,
            byte_len,
        });
    }
    let alignment = u64::from(alignment);
    let padding = (alignment - p.position % alignment) % alignment;
    let data_offset = p
        .position
        .checked_add(padding)
        .ok_or_else(|| p.invalid("data offset overflow"))?;
    // Metadata-only files may end immediately after their directory.
    if !tensors.is_empty() && data_offset > file_len {
        return Err(p.invalid("truncated data alignment padding"));
    }
    let mut ranges = Vec::new();
    ranges
        .try_reserve_exact(tensors.len())
        .map_err(|_| GgufError::AllocationFailed)?;
    for tensor in &mut tensors {
        tensor.file_offset = data_offset
            .checked_add(tensor.relative_offset)
            .ok_or_else(|| p.invalid("tensor offset overflow"))?;
        let end = tensor
            .file_offset
            .checked_add(tensor.byte_len)
            .ok_or_else(|| p.invalid("tensor end overflow"))?;
        if end > file_len {
            return Err(p.invalid("tensor range exceeds file length"));
        }
        ranges.push((tensor.file_offset, end));
    }
    ranges.sort_unstable();
    if ranges.windows(2).any(|r| r[0].1 > r[1].0) {
        return Err(p.invalid("overlapping tensor ranges"));
    }
    Ok(GgufInfo {
        version,
        file_len,
        alignment: alignment as u32,
        data_offset,
        metadata,
        tensors,
    })
}
