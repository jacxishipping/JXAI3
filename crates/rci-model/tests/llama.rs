use rci_gguf::{GgufInfo, MetadataValue, TensorInfo, TensorType};
use rci_model::{LlamaError, LlamaSpec, ModelError};
use std::collections::BTreeMap;

fn meta_u32(map: &mut BTreeMap<String, MetadataValue>, key: &str, value: u32) {
    map.insert(key.into(), MetadataValue::U32(value));
}
fn metadata() -> BTreeMap<String, MetadataValue> {
    let mut map = BTreeMap::new();
    map.insert(
        "general.architecture".into(),
        MetadataValue::String("llama".into()),
    );
    meta_u32(&mut map, "llama.context_length", 128);
    meta_u32(&mut map, "llama.embedding_length", 8);
    meta_u32(&mut map, "llama.feed_forward_length", 16);
    meta_u32(&mut map, "llama.block_count", 1);
    meta_u32(&mut map, "llama.attention.head_count", 2);
    meta_u32(&mut map, "llama.attention.head_count_kv", 1);
    map.insert(
        "llama.attention.layer_norm_rms_epsilon".into(),
        MetadataValue::F32Bits(1e-5f32.to_bits()),
    );
    map.insert(
        "tokenizer.ggml.tokens".into(),
        MetadataValue::Array {
            element_type: 8,
            values: (0..8)
                .map(|index| MetadataValue::String(format!("t{index}")))
                .collect(),
        },
    );
    meta_u32(&mut map, "tokenizer.ggml.bos_token_id", 0);
    meta_u32(&mut map, "tokenizer.ggml.eos_token_id", 1);
    map
}
fn tensor(name: &str, dimensions: &[u64], tensor_type: TensorType) -> TensorInfo {
    TensorInfo {
        name: name.into(),
        dimensions: dimensions.to_vec(),
        tensor_type,
        relative_offset: 0,
        file_offset: 0,
        byte_len: 0,
    }
}
fn tensors(tied_output: bool) -> Vec<TensorInfo> {
    let mut tensors = vec![
        tensor("token_embd.weight", &[8, 8], TensorType::F32),
        tensor("output_norm.weight", &[8], TensorType::F32),
    ];
    for layer in 0..1 {
        let prefix = format!("blk.{layer}.");
        tensors.extend([
            tensor(&format!("{prefix}attn_norm.weight"), &[8], TensorType::F32),
            tensor(&format!("{prefix}attn_q.weight"), &[8, 8], TensorType::F32),
            tensor(&format!("{prefix}attn_k.weight"), &[8, 4], TensorType::Q4_0),
            tensor(&format!("{prefix}attn_v.weight"), &[8, 4], TensorType::Q8_0),
            tensor(
                &format!("{prefix}attn_output.weight"),
                &[8, 8],
                TensorType::F16,
            ),
            tensor(&format!("{prefix}ffn_norm.weight"), &[8], TensorType::F32),
            tensor(
                &format!("{prefix}ffn_gate.weight"),
                &[8, 16],
                TensorType::BF16,
            ),
            tensor(&format!("{prefix}ffn_up.weight"), &[8, 16], TensorType::F32),
            tensor(
                &format!("{prefix}ffn_down.weight"),
                &[16, 8],
                TensorType::F32,
            ),
        ]);
    }
    if !tied_output {
        tensors.push(tensor("output.weight", &[8, 8], TensorType::F32));
    }
    tensors
}
fn info(tied_output: bool) -> GgufInfo {
    GgufInfo {
        version: 3,
        file_len: 0,
        alignment: 32,
        data_offset: 0,
        metadata: metadata(),
        tensors: tensors(tied_output),
    }
}

#[test]
fn valid_untied_and_tied_llama_maps_are_accepted() {
    let untied = LlamaSpec::from_gguf(&info(false)).unwrap();
    assert_eq!(untied.metadata().architecture(), "llama");
    let d = untied.metadata().dimensions();
    assert_eq!(
        (d.context_length, d.embedding_length, d.block_count),
        (128, 8, 1)
    );
    assert_eq!(untied.metadata().head_dimension(), 4);
    assert_eq!(untied.metadata().kv_embedding_length(), 4);
    assert_eq!(untied.metadata().vocabulary().size(), 8);
    assert!(!untied.tied_output());
    assert_eq!(untied.required_tensor_count().unwrap(), 12);

    let tied = LlamaSpec::from_gguf(&info(true)).unwrap();
    assert!(tied.tied_output());
    assert_eq!(tied.required_tensor_count().unwrap(), 11);
    assert!((tied.rms_epsilon() - 1e-5).abs() < 1e-12);
}

#[test]
fn metadata_failures_are_explicit() {
    let mut wrong_arch = info(false);
    wrong_arch.metadata.insert(
        "general.architecture".into(),
        MetadataValue::String("qwen2".into()),
    );
    assert_eq!(
        LlamaSpec::from_gguf(&wrong_arch).err(),
        Some(LlamaError::UnsupportedArchitecture("qwen2".into()))
    );

    let mut missing = info(false);
    missing.metadata.remove("llama.context_length");
    assert_eq!(
        LlamaSpec::from_gguf(&missing).err(),
        Some(LlamaError::MissingMetadata("llama.context_length"))
    );

    let mut negative = info(false);
    negative
        .metadata
        .insert("llama.context_length".into(), MetadataValue::I32(-1));
    assert_eq!(
        LlamaSpec::from_gguf(&negative).err(),
        Some(LlamaError::NegativeMetadata("llama.context_length"))
    );

    let mut bad_type = info(false);
    bad_type.metadata.insert(
        "llama.block_count".into(),
        MetadataValue::String("1".into()),
    );
    assert_eq!(
        LlamaSpec::from_gguf(&bad_type).err(),
        Some(LlamaError::UnexpectedMetadataType {
            key: "llama.block_count",
            found: "string"
        })
    );

    let mut bad_heads = info(false);
    meta_u32(&mut bad_heads.metadata, "llama.attention.head_count", 3);
    assert!(matches!(
        LlamaSpec::from_gguf(&bad_heads),
        Err(LlamaError::Model(ModelError::InvalidDimensions(_)))
    ));

    let mut zero_epsilon = info(false);
    zero_epsilon.metadata.insert(
        "llama.attention.layer_norm_rms_epsilon".into(),
        MetadataValue::F32Bits(0f32.to_bits()),
    );
    assert_eq!(
        LlamaSpec::from_gguf(&zero_epsilon).err(),
        Some(LlamaError::InvalidEpsilon)
    );

    let mut empty_tokens = info(false);
    empty_tokens.metadata.insert(
        "tokenizer.ggml.tokens".into(),
        MetadataValue::Array {
            element_type: 8,
            values: vec![],
        },
    );
    assert_eq!(
        LlamaSpec::from_gguf(&empty_tokens).err(),
        Some(LlamaError::EmptyVocabulary)
    );

    let mut non_string_tokens = info(false);
    non_string_tokens.metadata.insert(
        "tokenizer.ggml.tokens".into(),
        MetadataValue::Array {
            element_type: 4,
            values: vec![],
        },
    );
    assert_eq!(
        LlamaSpec::from_gguf(&non_string_tokens).err(),
        Some(LlamaError::InvalidTokenElementType(4))
    );

    let mut bad_bos = info(false);
    meta_u32(&mut bad_bos.metadata, "tokenizer.ggml.bos_token_id", 8);
    assert!(matches!(
        LlamaSpec::from_gguf(&bad_bos),
        Err(LlamaError::Model(ModelError::Tokenizer(_)))
    ));
}

#[test]
fn tensor_map_failures_are_explicit() {
    let mut missing = info(false);
    missing
        .tensors
        .retain(|tensor| tensor.name != "blk.0.attn_v.weight");
    assert_eq!(
        LlamaSpec::from_gguf(&missing).err(),
        Some(LlamaError::MissingTensor("blk.0.attn_v.weight".into()))
    );

    let mut wrong_dimension = info(false);
    wrong_dimension.tensors[3].dimensions = vec![8, 5];
    assert_eq!(
        LlamaSpec::from_gguf(&wrong_dimension).err(),
        Some(LlamaError::DimensionMismatch {
            name: "blk.0.attn_q.weight".into(),
            expected: vec![8, 8],
            actual: vec![8, 5]
        })
    );

    let mut unexpected = info(false);
    unexpected
        .tensors
        .push(tensor("blk.0.attn_q.bias", &[8], TensorType::F32));
    assert_eq!(
        LlamaSpec::from_gguf(&unexpected).err(),
        Some(LlamaError::UnexpectedTensor("blk.0.attn_q.bias".into()))
    );

    let mut unsupported = info(false);
    unsupported.tensors[3].tensor_type = TensorType::F64;
    assert_eq!(
        LlamaSpec::from_gguf(&unsupported).err(),
        Some(LlamaError::UnsupportedTensorType {
            name: "blk.0.attn_q.weight".into(),
            tensor_type: TensorType::F64
        })
    );

    let mut extra_layer = info(false);
    extra_layer
        .metadata
        .insert("llama.block_count".into(), MetadataValue::U32(2));
    assert_eq!(
        LlamaSpec::from_gguf(&extra_layer).err(),
        Some(LlamaError::MissingTensor("blk.1.attn_k.weight".into()))
    );
}
