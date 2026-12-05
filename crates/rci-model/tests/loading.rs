use std::collections::BTreeMap;
use std::num::NonZeroUsize;

use rci_gguf::{GgufInfo, MetadataValue, TensorInfo, TensorType};
use rci_kernels::registry::{KernelRegistry, Precision};
use rci_model::{
    BatchPrefillError, BatchPrefillOptions, GenerationError, GreedyOptions, LlamaBatchPlanCache,
    LlamaDecoder, LlamaError, LlamaLayerError, LlamaRopeScaling, LlamaSpec, MultiSequenceScheduler,
    PenaltyOptions, Sampler, SamplingOptions, SequenceCacheKind, SequenceOptions,
    SequenceSelection, TextGenerationError, TextOptions, WeightError, generate_text, greedy_decode,
    greedy_generate, greedy_generate_batched, prefill, prefill_batch, sample_decode,
    sample_generate, sample_generate_batched,
};
use rci_quant::QuantType;
use rci_runtime::{
    KvCache, KvCacheConfig, PagedKvCache, PagedKvCacheConfig, PlanLimits, RopeConfig, RopeLayout,
    TokenInput,
};
use rci_tensor::{OwnedTensor, TensorError, TensorShape};
use rci_tokenizer::{
    ByteLevelPreTokenizer, ByteTokenizer, DecodeOptions, EncodeOptions, SpecialTokens, TokenId,
    Tokenizer, TokenizerError, Vocabulary,
};

const EMBEDDING: u64 = 32;
const FEED_FORWARD: u64 = 32;
const VOCABULARY: u64 = 64;
const HEADS: u64 = 2;
const KV_HEADS: u64 = 1;
const HEAD_DIMENSION: u64 = EMBEDDING / HEADS;
const QUERY_WIDTH: u64 = HEAD_DIMENSION * HEADS;
const KV_WIDTH: u64 = HEAD_DIMENSION * KV_HEADS;

fn metadata_blocks(blocks: u32) -> BTreeMap<String, MetadataValue> {
    let mut map = BTreeMap::new();
    map.insert(
        "general.architecture".into(),
        MetadataValue::String("llama".into()),
    );
    let values = [
        ("llama.context_length", 128),
        ("llama.embedding_length", EMBEDDING as u32),
        ("llama.feed_forward_length", FEED_FORWARD as u32),
        ("llama.block_count", blocks),
        ("llama.attention.head_count", HEADS as u32),
        ("llama.attention.head_count_kv", KV_HEADS as u32),
        ("tokenizer.ggml.bos_token_id", 0),
        ("tokenizer.ggml.eos_token_id", 1),
    ];
    for (key, value) in values {
        map.insert(key.into(), MetadataValue::U32(value));
    }
    map.insert(
        "llama.attention.layer_norm_rms_epsilon".into(),
        MetadataValue::F32Bits(1e-5f32.to_bits()),
    );
    map.insert(
        "tokenizer.ggml.tokens".into(),
        MetadataValue::Array {
            element_type: 8,
            values: (0..VOCABULARY)
                .map(|index| MetadataValue::String(format!("t{index}")))
                .collect(),
        },
    );
    map
}

fn expected_tensors_blocks(tied: bool, blocks: u64) -> Vec<(String, Vec<u64>)> {
    let mut tensors = vec![
        ("token_embd.weight".into(), vec![EMBEDDING, VOCABULARY]),
        ("output_norm.weight".into(), vec![EMBEDDING]),
    ];
    for layer in 0..blocks {
        let prefix = format!("blk.{layer}.");
        tensors.extend([
            (format!("{prefix}attn_norm.weight"), vec![EMBEDDING]),
            (
                format!("{prefix}attn_q.weight"),
                vec![EMBEDDING, QUERY_WIDTH],
            ),
            (format!("{prefix}attn_k.weight"), vec![EMBEDDING, KV_WIDTH]),
            (format!("{prefix}attn_v.weight"), vec![EMBEDDING, KV_WIDTH]),
            (
                format!("{prefix}attn_output.weight"),
                vec![QUERY_WIDTH, EMBEDDING],
            ),
            (format!("{prefix}ffn_norm.weight"), vec![EMBEDDING]),
            (
                format!("{prefix}ffn_gate.weight"),
                vec![EMBEDDING, FEED_FORWARD],
            ),
            (
                format!("{prefix}ffn_up.weight"),
                vec![EMBEDDING, FEED_FORWARD],
            ),
            (
                format!("{prefix}ffn_down.weight"),
                vec![FEED_FORWARD, EMBEDDING],
            ),
        ]);
    }
    if !tied {
        tensors.push(("output.weight".into(), vec![EMBEDDING, VOCABULARY]));
    }
    tensors
}

fn encoded_len(elements: u64, tensor_type: TensorType) -> u64 {
    match tensor_type {
        TensorType::F32 => elements * 4,
        TensorType::F16 | TensorType::BF16 => elements * 2,
        TensorType::Q4_0 => elements / 32 * 18,
        TensorType::Q4_1 => elements / 32 * 20,
        TensorType::Q5_0 => elements / 32 * 22,
        TensorType::Q5_1 => elements / 32 * 24,
        TensorType::Q8_0 => elements / 32 * 34,
        other => panic!("fixture does not encode {other:?}"),
    }
}

fn push_payload(storage: &mut Vec<u8>, elements: u64, tensor_type: TensorType) {
    match tensor_type {
        TensorType::F32 => storage.resize(storage.len() + elements as usize * 4, 0),
        TensorType::F16 | TensorType::BF16 => {
            storage.resize(storage.len() + elements as usize * 2, 0);
        }
        TensorType::Q4_0 => {
            for _ in 0..elements / 32 {
                storage.extend_from_slice(&0x3C00u16.to_le_bytes());
                storage.extend_from_slice(&[0x88; 16]);
            }
        }
        TensorType::Q4_1 => {
            for _ in 0..elements / 32 {
                storage.extend_from_slice(&0x3C00u16.to_le_bytes());
                storage.extend_from_slice(&0u16.to_le_bytes());
                storage.extend_from_slice(&[0u8; 16]);
            }
        }
        TensorType::Q5_0 => {
            for _ in 0..elements / 32 {
                storage.extend_from_slice(&0x3C00u16.to_le_bytes());
                storage.extend_from_slice(&u32::MAX.to_le_bytes());
                storage.extend_from_slice(&[0u8; 16]);
            }
        }
        TensorType::Q5_1 => {
            for _ in 0..elements / 32 {
                storage.extend_from_slice(&0x3C00u16.to_le_bytes());
                storage.extend_from_slice(&0u16.to_le_bytes());
                storage.extend_from_slice(&0u32.to_le_bytes());
                storage.extend_from_slice(&[0u8; 16]);
            }
        }
        TensorType::Q8_0 => {
            for _ in 0..elements / 32 {
                storage.extend_from_slice(&0x3C00u16.to_le_bytes());
                storage.extend_from_slice(&[0u8; 32]);
            }
        }
        other => panic!("fixture does not encode {other:?}"),
    }
}

fn fixture_blocks(
    tied: bool,
    matrix_type: TensorType,
    scalar_type: TensorType,
    blocks: u64,
) -> (GgufInfo, Vec<u8>) {
    let mut storage = Vec::new();
    let mut tensors = Vec::new();
    for (name, dimensions) in expected_tensors_blocks(tied, blocks) {
        while storage.len() % 32 != 0 {
            storage.push(0);
        }
        let tensor_type = if dimensions.len() == 1 {
            scalar_type
        } else {
            matrix_type
        };
        let elements = dimensions.iter().product::<u64>();
        let byte_len = encoded_len(elements, tensor_type);
        tensors.push(TensorInfo {
            name,
            dimensions,
            tensor_type,
            relative_offset: storage.len() as u64,
            file_offset: storage.len() as u64,
            byte_len,
        });
        push_payload(&mut storage, elements, tensor_type);
    }
    let info = GgufInfo {
        version: 3,
        file_len: storage.len() as u64,
        alignment: 32,
        data_offset: 0,
        metadata: metadata_blocks(blocks as u32),
        tensors,
    };
    (info, storage)
}

fn fixture_types(
    tied: bool,
    matrix_type: TensorType,
    scalar_type: TensorType,
) -> (GgufInfo, Vec<u8>) {
    fixture_blocks(tied, matrix_type, scalar_type, 1)
}

fn fixture(tied: bool, tensor_type: TensorType) -> (GgufInfo, Vec<u8>) {
    fixture_types(tied, tensor_type, tensor_type)
}

const BUDGET: u64 = 1 << 20;
const EXPECTED_ELEMENTS: u64 = EMBEDDING * VOCABULARY
    + EMBEDDING
    + EMBEDDING
    + EMBEDDING
    + EMBEDDING * QUERY_WIDTH
    + 2 * EMBEDDING * KV_WIDTH
    + QUERY_WIDTH * EMBEDDING
    + 2 * EMBEDDING * FEED_FORWARD
    + FEED_FORWARD * EMBEDDING;

#[test]
fn loads_tied_and_untied_f32_weights() {
    for tied in [true, false] {
        let (info, storage) = fixture(tied, TensorType::F32);
        let spec = LlamaSpec::from_gguf(&info).unwrap();
        let weights = spec.load_weights(&info, &storage, BUDGET).unwrap();

        assert_eq!(weights.layers().len(), 1);
        assert_eq!(weights.output_weight().is_some(), !tied);
        assert_eq!(
            weights.token_embedding().metadata().shape().dimensions(),
            &[VOCABULARY as usize, EMBEDDING as usize]
        );
        assert_eq!(
            weights.output_projection().metadata().shape().dimensions(),
            &[VOCABULARY as usize, EMBEDDING as usize]
        );
        let layer = weights.layer(0).unwrap();
        assert_eq!(
            layer.attn_k().metadata().shape().dimensions(),
            &[KV_WIDTH as usize, EMBEDDING as usize]
        );
        assert_eq!(
            layer.attn_output().metadata().shape().dimensions(),
            &[QUERY_WIDTH as usize, EMBEDDING as usize]
        );
        assert_eq!(
            layer.ffn_down().metadata().shape().dimensions(),
            &[EMBEDDING as usize, FEED_FORWARD as usize]
        );
        assert!(weights.retained_bytes() >= EXPECTED_ELEMENTS * 4);
        assert!(weights.retained_bytes() <= BUDGET);
    }
}

#[test]
fn tied_output_projection_reuses_token_embedding() {
    let (info, storage) = fixture(true, TensorType::F32);
    let weights = LlamaSpec::from_gguf(&info)
        .unwrap()
        .load_weights(&info, &storage, BUDGET)
        .unwrap();
    assert!(weights.output_weight().is_none());
    assert_eq!(
        weights.output_projection().as_slice().as_ptr(),
        weights.token_embedding().as_slice().as_ptr()
    );
}

#[test]
fn quantized_tensors_decode_to_fp32_storage() {
    let (info, storage) = fixture(false, TensorType::Q4_0);
    let weights = LlamaSpec::from_gguf(&info)
        .unwrap()
        .load_weights(&info, &storage, BUDGET)
        .unwrap();
    assert_eq!(
        weights.token_embedding().metadata().shape().dimensions(),
        &[VOCABULARY as usize, EMBEDDING as usize]
    );
    assert!(
        weights
            .token_embedding()
            .as_slice()
            .iter()
            .all(|value| *value == 0.0)
    );
    assert!(weights.retained_bytes() >= EXPECTED_ELEMENTS * 4);
}

#[test]
fn all_quantized_formats_decode_to_fp32_storage() {
    for tensor_type in [TensorType::Q4_1, TensorType::Q5_0, TensorType::Q5_1] {
        let (info, storage) = fixture(false, tensor_type);
        let weights = LlamaSpec::from_gguf(&info)
            .unwrap()
            .load_weights(&info, &storage, BUDGET)
            .unwrap();
        assert_eq!(
            weights.token_embedding().metadata().shape().dimensions(),
            &[VOCABULARY as usize, EMBEDDING as usize]
        );
        assert!(
            weights
                .token_embedding()
                .as_slice()
                .iter()
                .all(|value| *value == 0.0),
            "{tensor_type:?}"
        );
        assert!(weights.retained_bytes() >= EXPECTED_ELEMENTS * 4);
    }
}

#[test]
fn aggregate_budget_stops_eager_loading() {
    let (info, storage) = fixture(false, TensorType::F32);
    let spec = LlamaSpec::from_gguf(&info).unwrap();
    assert!(matches!(
        spec.load_weights(&info, &storage, 1024).unwrap_err(),
        WeightError::Tensor(TensorError::AllocationLimit { .. })
    ));
}

#[test]
fn loader_revalidates_declared_byte_lengths() {
    let (mut info, storage) = fixture(false, TensorType::F32);
    let spec = LlamaSpec::from_gguf(&info).unwrap();
    let tensor = info
        .tensors
        .iter_mut()
        .find(|tensor| tensor.name == "token_embd.weight")
        .unwrap();
    tensor.byte_len -= 4;
    assert!(matches!(
        spec.load_weights(&info, &storage, BUDGET).unwrap_err(),
        WeightError::ByteLengthMismatch { .. }
    ));
}

#[test]
fn packed_weights_borrow_quantized_matrices_and_decode_norms() {
    for (tensor_type, format) in [
        (TensorType::Q4_0, QuantType::Q4_0),
        (TensorType::Q4_1, QuantType::Q4_1),
        (TensorType::Q5_0, QuantType::Q5_0),
        (TensorType::Q5_1, QuantType::Q5_1),
        (TensorType::Q8_0, QuantType::Q8_0),
    ] {
        let (info, storage) = fixture_types(false, tensor_type, TensorType::F32);
        let weights = LlamaSpec::from_gguf(&info)
            .unwrap()
            .load_packed(&info, &storage, BUDGET)
            .unwrap();

        let embedding = weights.token_embedding();
        assert_eq!(embedding.format(), format);
        assert_eq!((embedding.rows(), embedding.cols()), (64, 32));
        assert_eq!(
            weights.output_weight().unwrap().bytes().as_ptr(),
            info.tensors
                .iter()
                .find(|tensor| tensor.name == "output.weight")
                .map(|tensor| storage[tensor.file_offset as usize..].as_ptr())
                .unwrap()
        );

        let layer = weights.layer(0).unwrap();
        assert_eq!((layer.attn_q().rows(), layer.attn_q().cols()), (32, 32));
        assert_eq!((layer.attn_k().rows(), layer.attn_k().cols()), (16, 32));
        assert_eq!(
            (layer.attn_output().rows(), layer.attn_output().cols()),
            (32, 32)
        );
        assert_eq!((layer.ffn_down().rows(), layer.ffn_down().cols()), (32, 32));
        assert_eq!(layer.attn_norm().as_slice(), &[0f32; 32]);
        assert_eq!(layer.ffn_norm().as_slice(), &[0f32; 32]);
        assert_eq!(weights.output_norm().as_slice(), &[0f32; 32]);

        let x = vec![1f32; 32];
        let mut out = vec![7f32; 64];
        embedding.matvec(&x, &mut out).unwrap();
        assert!(out.iter().all(|value| *value == 0.0));

        assert!(weights.retained_bytes() >= 3 * 32 * 4);
        assert!(weights.packed_bytes() > 0);
        assert!(weights.packed_bytes() < EXPECTED_ELEMENTS * 4);
    }
}

#[test]
fn packed_tied_output_reuses_the_token_matrix() {
    let (info, storage) = fixture_types(true, TensorType::Q4_0, TensorType::F32);
    let weights = LlamaSpec::from_gguf(&info)
        .unwrap()
        .load_packed(&info, &storage, BUDGET)
        .unwrap();
    assert!(weights.output_weight().is_none());
    let projection = weights.output_projection();
    assert_eq!((projection.rows(), projection.cols()), (64, 32));
    assert_eq!(
        projection.bytes().as_ptr(),
        weights.token_embedding().bytes().as_ptr()
    );
}

#[test]
fn packed_loader_accepts_unquantized_matrices_as_a_fallback() {
    for (tensor_type, format) in [
        (TensorType::F32, QuantType::F32),
        (TensorType::F16, QuantType::F16),
        (TensorType::BF16, QuantType::BF16),
    ] {
        let (info, storage) = fixture_types(false, tensor_type, TensorType::F32);
        let spec = LlamaSpec::from_gguf(&info).unwrap();
        let weights = spec.load_packed(&info, &storage, BUDGET).unwrap();
        assert_eq!(weights.token_embedding().format(), format);
        assert_eq!(
            (
                weights.token_embedding().rows(),
                weights.token_embedding().cols()
            ),
            (64, 32)
        );
        let layer = weights.layer(0).unwrap();
        assert_eq!(layer.ffn_down().format(), format);
        assert_eq!((layer.ffn_down().rows(), layer.ffn_down().cols()), (32, 32));
    }
}

#[test]
fn packed_loader_bounds_only_decoded_scalars() {
    let (info, storage) = fixture_types(false, TensorType::Q4_0, TensorType::F32);
    let spec = LlamaSpec::from_gguf(&info).unwrap();
    assert!(matches!(
        spec.load_packed(&info, &storage, 0).unwrap_err(),
        WeightError::Tensor(TensorError::AllocationLimit {
            required: 128,
            limit: 0
        })
    ));
}

#[test]
fn packed_ffn_plan_dispatches_model_derived_projection_shapes() {
    for (tensor_type, kernel, precision) in [
        (TensorType::Q4_0, "scalar.q4_0.matvec", Precision::Q4_0),
        (TensorType::Q4_1, "scalar.q4_1.matvec", Precision::Q4_1),
        (TensorType::Q5_0, "scalar.q5_0.matvec", Precision::Q5_0),
        (TensorType::Q5_1, "scalar.q5_1.matvec", Precision::Q5_1),
        (TensorType::Q8_0, "scalar.q8_0.matvec", Precision::Q8_0),
    ] {
        let (info, storage) = fixture_types(false, tensor_type, TensorType::F32);
        let spec = LlamaSpec::from_gguf(&info).unwrap();
        let weights = spec.load_packed(&info, &storage, BUDGET).unwrap();
        let layer = weights.layer(0).unwrap();
        let block = spec.ffn_plan(PlanLimits::default()).unwrap();
        assert_eq!(
            block.plan().packed_weight_shapes(),
            &[
                rci_runtime::PackedWeightShape {
                    rows: FEED_FORWARD as usize,
                    cols: EMBEDDING as usize
                },
                rci_runtime::PackedWeightShape {
                    rows: FEED_FORWARD as usize,
                    cols: EMBEDDING as usize
                },
                rci_runtime::PackedWeightShape {
                    rows: EMBEDDING as usize,
                    cols: FEED_FORWARD as usize
                },
            ]
        );
        assert_eq!(
            block
                .plan()
                .tensor_shape(rci_runtime::TensorId(7))
                .unwrap()
                .dimensions(),
            &[EMBEDDING as usize]
        );

        let hidden = OwnedTensor::from_vec(
            TensorShape::new(&[EMBEDDING as usize]).unwrap(),
            vec![1f32; EMBEDDING as usize],
            BUDGET,
        )
        .unwrap();
        let norm = OwnedTensor::from_vec(
            TensorShape::new(&[EMBEDDING as usize]).unwrap(),
            layer.ffn_norm().as_slice().to_vec(),
            BUDGET,
        )
        .unwrap();
        let packed = block.packed_weights(layer);
        let inputs = [hidden, norm];
        let execution = block
            .plan()
            .execute_with_packed(&inputs, &[], &packed, &KernelRegistry::new())
            .unwrap();

        assert_eq!(
            execution.output(0).unwrap().as_slice(),
            &[1f32; EMBEDDING as usize]
        );
        let reports = execution.reports();
        assert_eq!(reports.len(), 6);
        for node in [1, 2, 4] {
            assert_eq!(reports[node].selected.id, kernel);
            assert_eq!(reports[node].selected.dtype, precision);
        }
    }
}

#[test]
fn packed_layer_plan_runs_two_cached_steps() {
    for (tensor_type, kernel) in [
        (TensorType::Q4_0, "scalar.q4_0.matvec"),
        (TensorType::Q4_1, "scalar.q4_1.matvec"),
        (TensorType::Q5_0, "scalar.q5_0.matvec"),
        (TensorType::Q5_1, "scalar.q5_1.matvec"),
        (TensorType::Q8_0, "scalar.q8_0.matvec"),
    ] {
        let (info, storage) = fixture_types(false, tensor_type, TensorType::F32);
        let spec = LlamaSpec::from_gguf(&info).unwrap();
        let weights = spec.load_packed(&info, &storage, BUDGET).unwrap();
        let layer = weights.layer(0).unwrap();
        let dimensions = spec.metadata().dimensions();
        let context = u32::try_from(dimensions.context_length).unwrap();
        let head_dimension = spec.metadata().head_dimension();
        let rope = RopeConfig::new(
            head_dimension,
            10_000.,
            1.,
            context,
            RopeLayout::Interleaved,
        )
        .unwrap();
        let scale = 1. / (head_dimension as f32).sqrt();
        let block = spec.layer_plan(rope, scale, PlanLimits::default()).unwrap();
        assert_eq!(
            block.plan().packed_weight_shapes(),
            &[
                rci_runtime::PackedWeightShape {
                    rows: QUERY_WIDTH as usize,
                    cols: EMBEDDING as usize
                },
                rci_runtime::PackedWeightShape {
                    rows: KV_WIDTH as usize,
                    cols: EMBEDDING as usize
                },
                rci_runtime::PackedWeightShape {
                    rows: KV_WIDTH as usize,
                    cols: EMBEDDING as usize
                },
                rci_runtime::PackedWeightShape {
                    rows: EMBEDDING as usize,
                    cols: QUERY_WIDTH as usize
                },
                rci_runtime::PackedWeightShape {
                    rows: FEED_FORWARD as usize,
                    cols: EMBEDDING as usize
                },
                rci_runtime::PackedWeightShape {
                    rows: FEED_FORWARD as usize,
                    cols: EMBEDDING as usize
                },
                rci_runtime::PackedWeightShape {
                    rows: EMBEDDING as usize,
                    cols: FEED_FORWARD as usize
                },
            ]
        );

        let mut cache = KvCache::new(
            KvCacheConfig::new(
                dimensions.context_length,
                dimensions.kv_heads,
                head_dimension,
                1,
            )
            .unwrap(),
            BUDGET,
        )
        .unwrap();
        let packed = block.packed_weights(layer);
        let registry = KernelRegistry::new();
        for step in 0..2 {
            let hidden = OwnedTensor::from_vec(
                TensorShape::new(&[EMBEDDING as usize]).unwrap(),
                vec![1f32; EMBEDDING as usize],
                BUDGET,
            )
            .unwrap();
            let attn_norm = OwnedTensor::from_vec(
                TensorShape::new(&[EMBEDDING as usize]).unwrap(),
                layer.attn_norm().as_slice().to_vec(),
                BUDGET,
            )
            .unwrap();
            let ffn_norm = OwnedTensor::from_vec(
                TensorShape::new(&[EMBEDDING as usize]).unwrap(),
                layer.ffn_norm().as_slice().to_vec(),
                BUDGET,
            )
            .unwrap();
            let inputs = [hidden, attn_norm, ffn_norm];
            let execution = block
                .plan()
                .execute_with_cache(&inputs, &[], &packed, &mut cache, &registry)
                .unwrap();
            assert_eq!(
                execution.output(0).unwrap().as_slice(),
                &[1f32; EMBEDDING as usize]
            );
            assert_eq!(cache.position(), step + 1);
            let reports = execution.reports();
            assert_eq!(reports.len(), 20);
            assert_eq!(reports[9].selected.id, "scalar.f32.causal_attention");
            assert_eq!(reports[7].selected.id, "scalar.f32.rope");
            assert_eq!(reports[11].selected.id, "scalar.f32.reshape");
            for node in [1, 2, 3, 12, 15, 16, 18] {
                assert_eq!(reports[node].selected.id, kernel);
            }
        }
    }
}

#[test]
fn layer_plan_rejects_invalid_attention_parameters() {
    let (info, _storage) = fixture_types(false, TensorType::Q4_0, TensorType::F32);
    let spec = LlamaSpec::from_gguf(&info).unwrap();
    let dimensions = spec.metadata().dimensions();
    let context = u32::try_from(dimensions.context_length).unwrap();
    let head_dimension = spec.metadata().head_dimension();
    let rope = RopeConfig::new(
        head_dimension,
        10_000.,
        1.,
        context,
        RopeLayout::Interleaved,
    )
    .unwrap();
    assert!(matches!(
        spec.layer_plan(rope, 0., PlanLimits::default()),
        Err(LlamaLayerError::InvalidAttentionScale)
    ));
    let short = RopeConfig::new(
        head_dimension,
        10_000.,
        1.,
        context - 1,
        RopeLayout::Interleaved,
    )
    .unwrap();
    assert!(matches!(
        spec.layer_plan(short, 1., PlanLimits::default()),
        Err(LlamaLayerError::RopeContextMismatch {
            expected: 128,
            actual: 127
        })
    ));
}

#[test]
fn packed_model_plan_produces_logits_over_two_cached_tokens() {
    for (tensor_type, embedding_kernel, matvec_kernel) in [
        (
            TensorType::Q4_0,
            "scalar.q4_0.embedding",
            "scalar.q4_0.matvec",
        ),
        (
            TensorType::Q8_0,
            "scalar.q8_0.embedding",
            "scalar.q8_0.matvec",
        ),
    ] {
        let (info, storage) = fixture_types(true, tensor_type, TensorType::F32);
        let spec = LlamaSpec::from_gguf(&info).unwrap();
        let weights = spec.load_packed(&info, &storage, BUDGET).unwrap();
        let dimensions = spec.metadata().dimensions();
        let context = u32::try_from(dimensions.context_length).unwrap();
        let head_dimension = spec.metadata().head_dimension();
        let rope = RopeConfig::new(
            head_dimension,
            10_000.,
            1.,
            context,
            RopeLayout::Interleaved,
        )
        .unwrap();
        let scale = 1. / (head_dimension as f32).sqrt();
        let model = spec.model_plan(rope, scale, PlanLimits::default()).unwrap();
        assert_eq!(model.vocabulary_size(), VOCABULARY as usize);
        assert_eq!(model.plan().packed_weight_shapes().len(), 9);
        assert_eq!(model.packed_weights(&weights).len(), 9);
        let inputs = model.norm_inputs(&weights, BUDGET).unwrap();
        assert_eq!(inputs.len(), 3);
        let packed = model.packed_weights(&weights);
        let mut cache = KvCache::new(model.cache_config().unwrap(), BUDGET).unwrap();
        let registry = KernelRegistry::new();
        for (step, token) in [3u32, 5].into_iter().enumerate() {
            let tokens = [TokenInput::from_vec(vec![token], 64).unwrap()];
            let execution = model
                .plan()
                .execute_with_cache(&inputs, &tokens, &packed, &mut cache, &registry)
                .unwrap();
            let logits = execution.output(0).unwrap();
            assert_eq!(
                logits.metadata().shape().dimensions(),
                &[VOCABULARY as usize]
            );
            assert!(logits.as_slice().iter().all(|value| value.is_finite()));
            assert_eq!(cache.position(), step + 1);
            let reports = execution.reports();
            assert_eq!(reports.len(), 24);
            assert_eq!(reports[0].selected.id, embedding_kernel);
            for node in [3, 4, 5, 14, 17, 18, 20, 23] {
                assert_eq!(reports[node].selected.id, matvec_kernel);
            }
            assert_eq!(reports[11].selected.id, "scalar.f32.causal_attention");
        }
    }
}

#[test]
fn paged_cache_matches_flat_cache_for_prefill_and_decode() {
    let (info, storage) = fixture_types(true, TensorType::Q4_0, TensorType::F32);
    let spec = LlamaSpec::from_gguf(&info).unwrap();
    let weights = spec.load_packed(&info, &storage, BUDGET).unwrap();
    let model = spec
        .model_plan(
            spec.rope_config().unwrap(),
            1. / (spec.metadata().head_dimension() as f32).sqrt(),
            PlanLimits::default(),
        )
        .unwrap();
    let registry = KernelRegistry::new();
    let config = model.cache_config().unwrap();
    let prompt = [3, 4, 5, 6];

    let mut flat = KvCache::new(config, BUDGET).unwrap();
    let flat_logits = prefill(&model, &weights, &mut flat, &registry, &prompt, BUDGET)
        .unwrap()
        .unwrap();

    let paged_config = PagedKvCacheConfig::new(
        config.max_context(),
        2,
        config.kv_heads(),
        config.head_dim(),
        config.layers(),
    )
    .unwrap();
    let mut paged = PagedKvCache::new(paged_config, BUDGET).unwrap();
    let paged_logits = prefill(&model, &weights, &mut paged, &registry, &prompt, BUDGET)
        .unwrap()
        .unwrap();
    assert_eq!(paged.position(), prompt.len());
    assert_eq!(paged.allocated_blocks(), 2);
    assert_eq!(paged_logits, flat_logits);

    let options = GreedyOptions {
        max_steps: 3,
        stop: None,
        stop_sequences: &[],
        max_bytes: BUDGET,
    };
    let flat_tokens = greedy_decode(&model, &weights, &mut flat, &registry, 0, options).unwrap();
    let paged_tokens = greedy_decode(&model, &weights, &mut paged, &registry, 0, options).unwrap();
    assert_eq!(paged_tokens, flat_tokens);
    assert_eq!(paged.position(), flat.position());

    paged.rewind(prompt.len()).unwrap();
    assert_eq!(paged.position(), prompt.len());
    assert_eq!(paged.allocated_blocks(), 2);
    let rerun = prefill(&model, &weights, &mut paged, &registry, &prompt, BUDGET)
        .unwrap()
        .unwrap();
    assert_eq!(rerun, flat_logits);
}

#[test]
fn greedy_decode_advances_the_model_cache_and_honors_stop() {
    for (tied, tensor_type) in [(true, TensorType::Q4_0), (false, TensorType::Q8_0)] {
        let (info, storage) = fixture_types(tied, tensor_type, TensorType::F32);
        let spec = LlamaSpec::from_gguf(&info).unwrap();
        let weights = spec.load_packed(&info, &storage, BUDGET).unwrap();
        let dimensions = spec.metadata().dimensions();
        let context = u32::try_from(dimensions.context_length).unwrap();
        let head_dimension = spec.metadata().head_dimension();
        let rope = RopeConfig::new(
            head_dimension,
            10_000.,
            1.,
            context,
            RopeLayout::Interleaved,
        )
        .unwrap();
        let scale = 1. / (head_dimension as f32).sqrt();
        let model = spec.model_plan(rope, scale, PlanLimits::default()).unwrap();
        let registry = KernelRegistry::new();

        let mut cache = KvCache::new(model.cache_config().unwrap(), BUDGET).unwrap();
        let generated = greedy_decode(
            &model,
            &weights,
            &mut cache,
            &registry,
            3,
            GreedyOptions {
                max_steps: 3,
                stop: None,
                stop_sequences: &[],
                max_bytes: BUDGET,
            },
        )
        .unwrap();
        assert_eq!(generated, [0, 0, 0]);
        assert_eq!(cache.position(), 3);

        let mut cache = KvCache::new(model.cache_config().unwrap(), BUDGET).unwrap();
        let generated = greedy_decode(
            &model,
            &weights,
            &mut cache,
            &registry,
            3,
            GreedyOptions {
                max_steps: 8,
                stop: Some(0),
                stop_sequences: &[],
                max_bytes: BUDGET,
            },
        )
        .unwrap();
        assert_eq!(generated, [0]);
        assert_eq!(cache.position(), 1);
    }
}

#[test]
fn full_model_plan_runs_two_layers_over_one_shared_cache() {
    let (info, storage) = fixture_blocks(true, TensorType::Q4_0, TensorType::F32, 2);
    let spec = LlamaSpec::from_gguf(&info).unwrap();
    let weights = spec.load_packed(&info, &storage, BUDGET).unwrap();
    assert_eq!(weights.layers().len(), 2);
    let dimensions = spec.metadata().dimensions();
    let context = u32::try_from(dimensions.context_length).unwrap();
    let head_dimension = spec.metadata().head_dimension();
    let rope = RopeConfig::new(
        head_dimension,
        10_000.,
        1.,
        context,
        RopeLayout::Interleaved,
    )
    .unwrap();
    let model = spec
        .model_plan(
            rope,
            1. / (head_dimension as f32).sqrt(),
            PlanLimits::default(),
        )
        .unwrap();
    assert_eq!(model.cache_config().unwrap().layers(), 2);
    assert_eq!(model.plan().packed_weight_shapes().len(), 16);
    let inputs = model.norm_inputs(&weights, BUDGET).unwrap();
    assert_eq!(inputs.len(), 5);
    let packed = model.packed_weights(&weights);
    assert_eq!(packed.len(), 16);
    let mut cache = KvCache::new(model.cache_config().unwrap(), BUDGET).unwrap();
    let registry = KernelRegistry::new();
    for step in 0..2usize {
        let tokens = [TokenInput::from_vec(vec![step as u32 + 1], 64).unwrap()];
        let execution = model
            .plan()
            .execute_with_cache(&inputs, &tokens, &packed, &mut cache, &registry)
            .unwrap();
        assert_eq!(cache.position(), step + 1);
        assert_eq!(
            execution.output(0).unwrap().metadata().shape().dimensions(),
            &[VOCABULARY as usize]
        );
        assert_eq!(execution.reports().len(), 44);
    }
}

#[test]
fn rope_metadata_defaults_and_linear_scaling_are_validated() {
    let (info, _storage) = fixture_types(true, TensorType::Q4_0, TensorType::F32);
    let spec = LlamaSpec::from_gguf(&info).unwrap();
    let rope = spec.rope_config().unwrap();
    assert_eq!(rope.rotary_width(), HEAD_DIMENSION as usize);
    assert_eq!(rope.base(), 10_000.);
    assert_eq!(rope.position_scale(), 1.);
    assert_eq!(rope.context_length(), 128);
    assert_eq!(rope.layout(), RopeLayout::SplitHalf);

    let mut info = info;
    info.metadata
        .insert("llama.rope.dimension_count".into(), MetadataValue::U32(8));
    info.metadata.insert(
        "llama.rope.freq_base".into(),
        MetadataValue::F32Bits(500_000f32.to_bits()),
    );
    info.metadata.insert(
        "llama.rope.scaling.type".into(),
        MetadataValue::String("linear".into()),
    );
    info.metadata.insert(
        "llama.rope.scaling.factor".into(),
        MetadataValue::F32Bits(2f32.to_bits()),
    );
    let spec = LlamaSpec::from_gguf(&info).unwrap();
    let rope = spec.rope_config().unwrap();
    assert_eq!(rope.rotary_width(), 8);
    assert_eq!(rope.base(), 500_000.);
    assert_eq!(rope.position_scale(), 2.);
    assert_eq!(rope.layout(), RopeLayout::SplitHalf);

    info.metadata
        .insert("llama.rope.dimension_count".into(), MetadataValue::U32(15));
    assert!(matches!(
        LlamaSpec::from_gguf(&info),
        Err(LlamaError::InvalidRopeMetadata(_))
    ));
    info.metadata
        .insert("llama.rope.dimension_count".into(), MetadataValue::U32(8));
    info.metadata.insert(
        "llama.rope.scaling.type".into(),
        MetadataValue::String("yarn".into()),
    );
    assert!(matches!(
        LlamaSpec::from_gguf(&info),
        Err(LlamaError::InvalidRopeMetadata(_))
    ));
    info.metadata.insert(
        "llama.rope.scaling.original_context_length".into(),
        MetadataValue::U32(64),
    );
    let spec = LlamaSpec::from_gguf(&info).unwrap();
    assert!(matches!(
        spec.rope_spec().scaling(),
        LlamaRopeScaling::Yarn {
            original_context: 64,
            ..
        }
    ));
    let yarn = spec.rope_config().unwrap();
    assert_eq!(yarn.frequency_scales().len(), 4);
    assert!(yarn.amplitude() > 1.0);

    info.metadata.insert(
        "llama.rope.scaling.type".into(),
        MetadataValue::String("dynamic_ntk".into()),
    );
    let spec = LlamaSpec::from_gguf(&info).unwrap();
    assert!(matches!(
        spec.rope_spec().scaling(),
        LlamaRopeScaling::DynamicNtk {
            original_context: 64
        }
    ));
    assert!(spec.rope_config().unwrap().base() > 500_000.);

    info.metadata.insert(
        "llama.rope.scaling.type".into(),
        MetadataValue::String("unknown".into()),
    );
    assert!(matches!(
        LlamaSpec::from_gguf(&info),
        Err(LlamaError::UnsupportedRopeScaling(kind)) if kind == "unknown"
    ));
}

#[test]
fn reusable_decoder_matches_prefill_and_advances_cache() {
    let (info, storage) = fixture_types(true, TensorType::Q4_0, TensorType::F32);
    let spec = LlamaSpec::from_gguf(&info).unwrap();
    let weights = spec.load_packed(&info, &storage, BUDGET).unwrap();
    let model = spec
        .model_plan(
            spec.rope_config().unwrap(),
            1. / (spec.metadata().head_dimension() as f32).sqrt(),
            PlanLimits::default(),
        )
        .unwrap();
    let registry = KernelRegistry::new();

    let mut cache = KvCache::new(model.cache_config().unwrap(), BUDGET).unwrap();
    let mut decoder = LlamaDecoder::new(&model, &weights, &mut cache, &registry, BUDGET).unwrap();
    let logits = decoder.prefill(&[3, 4]).unwrap().unwrap();
    assert_eq!(logits.len(), VOCABULARY as usize);
    assert_eq!(decoder.position(), 2);
    let stepped = decoder.step(5).unwrap();
    assert_eq!(decoder.position(), 3);
    drop(decoder);

    let mut reference_cache = KvCache::new(model.cache_config().unwrap(), BUDGET).unwrap();
    let expected = prefill(
        &model,
        &weights,
        &mut reference_cache,
        &registry,
        &[3, 4, 5],
        BUDGET,
    )
    .unwrap()
    .unwrap();
    assert_eq!(stepped, expected);
    assert_eq!(reference_cache.position(), 3);
}

#[test]
fn decoder_generation_methods_reuse_state_and_match_free_functions() {
    let (info, storage) = fixture_types(true, TensorType::Q4_0, TensorType::F32);
    let spec = LlamaSpec::from_gguf(&info).unwrap();
    let weights = spec.load_packed(&info, &storage, BUDGET).unwrap();
    let model = spec
        .model_plan(
            spec.rope_config().unwrap(),
            1. / (spec.metadata().head_dimension() as f32).sqrt(),
            PlanLimits::default(),
        )
        .unwrap();
    let registry = KernelRegistry::new();
    let options = GreedyOptions {
        max_steps: 3,
        stop: None,
        stop_sequences: &[],
        max_bytes: BUDGET,
    };

    let mut reference_cache = KvCache::new(model.cache_config().unwrap(), BUDGET).unwrap();
    let expected = greedy_generate(
        &model,
        &weights,
        &mut reference_cache,
        &registry,
        &[3, 4, 5],
        options,
    )
    .unwrap();

    let mut cache = KvCache::new(model.cache_config().unwrap(), BUDGET).unwrap();
    let mut decoder = LlamaDecoder::new(&model, &weights, &mut cache, &registry, BUDGET).unwrap();
    decoder.prefill(&[3]).unwrap().unwrap();
    let actual = decoder.greedy_generate(&[4, 5], options).unwrap();
    assert_eq!(actual, expected);
    assert_eq!(decoder.position(), reference_cache.position());
    drop(decoder);

    let sampling = SamplingOptions {
        temperature: 1.,
        top_k: Some(1),
        top_p: None,
        seed: 7,
    };
    let mut reference_sampler = Sampler::new(sampling).unwrap();
    let mut reference_cache = KvCache::new(model.cache_config().unwrap(), BUDGET).unwrap();
    let expected = sample_generate(
        &model,
        &weights,
        &mut reference_cache,
        &registry,
        &[3, 4, 5],
        options,
        &mut reference_sampler,
    )
    .unwrap();

    let mut cache = KvCache::new(model.cache_config().unwrap(), BUDGET).unwrap();
    let mut decoder = LlamaDecoder::new(&model, &weights, &mut cache, &registry, BUDGET).unwrap();
    let mut sampler = Sampler::new(sampling).unwrap();
    let actual = decoder
        .sample_generate(&[3, 4, 5], options, &mut sampler)
        .unwrap();
    assert_eq!(actual, expected);
    assert_eq!(decoder.position(), reference_cache.position());
}

#[test]
fn rewind_reuses_a_shared_prompt_prefix() {
    let (info, storage) = fixture_types(true, TensorType::Q4_0, TensorType::F32);
    let spec = LlamaSpec::from_gguf(&info).unwrap();
    let weights = spec.load_packed(&info, &storage, BUDGET).unwrap();
    let model = spec
        .model_plan(
            spec.rope_config().unwrap(),
            1. / (spec.metadata().head_dimension() as f32).sqrt(),
            PlanLimits::default(),
        )
        .unwrap();
    let registry = KernelRegistry::new();

    let mut reference_cache = KvCache::new(model.cache_config().unwrap(), BUDGET).unwrap();
    let expected = prefill(
        &model,
        &weights,
        &mut reference_cache,
        &registry,
        &[3, 4, 5],
        BUDGET,
    )
    .unwrap()
    .unwrap();

    let mut cache = KvCache::new(model.cache_config().unwrap(), BUDGET).unwrap();
    prefill(&model, &weights, &mut cache, &registry, &[3, 4], BUDGET).unwrap();
    assert_eq!(cache.position(), 2);
    cache.rewind(1).unwrap();
    assert_eq!(cache.position(), 1);
    let reused = prefill(&model, &weights, &mut cache, &registry, &[4, 5], BUDGET)
        .unwrap()
        .unwrap();
    assert_eq!(cache.position(), 3);
    assert_eq!(reused, expected);
}

#[test]
fn incremental_prefill_and_greedy_generate_share_the_cache() {
    let (info, storage) = fixture_types(true, TensorType::Q4_0, TensorType::F32);
    let spec = LlamaSpec::from_gguf(&info).unwrap();
    let weights = spec.load_packed(&info, &storage, BUDGET).unwrap();
    let model = spec
        .model_plan(
            spec.rope_config().unwrap(),
            1. / (spec.metadata().head_dimension() as f32).sqrt(),
            PlanLimits::default(),
        )
        .unwrap();
    let registry = KernelRegistry::new();

    let mut cache = KvCache::new(model.cache_config().unwrap(), BUDGET).unwrap();
    let logits = prefill(&model, &weights, &mut cache, &registry, &[3, 4], BUDGET)
        .unwrap()
        .unwrap();
    assert_eq!(logits.len(), VOCABULARY as usize);
    assert_eq!(cache.position(), 2);
    let decoded = greedy_decode(
        &model,
        &weights,
        &mut cache,
        &registry,
        0,
        GreedyOptions {
            max_steps: 2,
            stop: None,
            stop_sequences: &[],
            max_bytes: BUDGET,
        },
    )
    .unwrap();
    assert_eq!(decoded, [0, 0]);
    assert_eq!(cache.position(), 4);

    let mut cache = KvCache::new(model.cache_config().unwrap(), BUDGET).unwrap();
    let generated = greedy_generate(
        &model,
        &weights,
        &mut cache,
        &registry,
        &[3, 4, 5],
        GreedyOptions {
            max_steps: 3,
            stop: None,
            stop_sequences: &[],
            max_bytes: BUDGET,
        },
    )
    .unwrap();
    assert_eq!(generated, [0, 0, 0]);
    assert_eq!(cache.position(), 6);

    let mut cache = KvCache::new(model.cache_config().unwrap(), BUDGET).unwrap();
    let generated = greedy_generate(
        &model,
        &weights,
        &mut cache,
        &registry,
        &[3],
        GreedyOptions {
            max_steps: 8,
            stop: Some(0),
            stop_sequences: &[],
            max_bytes: BUDGET,
        },
    )
    .unwrap();
    assert_eq!(generated, [0]);
    assert_eq!(cache.position(), 1);

    assert!(matches!(
        greedy_generate(
            &model,
            &weights,
            &mut cache,
            &registry,
            &[],
            GreedyOptions {
                max_steps: 1,
                stop: None,
                stop_sequences: &[],
                max_bytes: BUDGET,
            },
        ),
        Err(GenerationError::EmptyPrompt)
    ));
}

struct FixtureTokenizer {
    vocabulary: Vocabulary,
}
impl FixtureTokenizer {
    fn new(size: u32) -> Self {
        Self {
            vocabulary: Vocabulary::new(size, SpecialTokens::default()).unwrap(),
        }
    }
    fn with_specials(size: u32, specials: SpecialTokens) -> Self {
        Self {
            vocabulary: Vocabulary::new(size, specials).unwrap(),
        }
    }
}
impl Tokenizer for FixtureTokenizer {
    fn vocabulary(&self) -> &Vocabulary {
        &self.vocabulary
    }
    fn encode(&self, text: &str, options: EncodeOptions) -> Result<Vec<TokenId>, TokenizerError> {
        let size = self.vocabulary.size();
        let count = text
            .len()
            .checked_add(usize::from(options.add_bos))
            .and_then(|n| n.checked_add(usize::from(options.add_eos)))
            .ok_or(TokenizerError::ArithmeticOverflow)?;
        if count > options.max_tokens {
            return Err(TokenizerError::TokenLimit {
                required: count,
                limit: options.max_tokens,
            });
        }
        let mut ids = Vec::new();
        if options.add_bos {
            return Err(TokenizerError::MissingSpecial("BOS"));
        }
        ids.extend(text.bytes().map(|b| TokenId(u32::from(b) % size)));
        if options.add_eos {
            return Err(TokenizerError::MissingSpecial("EOS"));
        }
        Ok(ids)
    }
    fn decode(&self, tokens: &[TokenId], options: DecodeOptions) -> Result<String, TokenizerError> {
        self.vocabulary.validate(tokens, options.max_tokens)?;
        if tokens.len() > options.max_bytes {
            return Err(TokenizerError::ByteLimit {
                required: tokens.len(),
                limit: options.max_bytes,
            });
        }
        let specials = self.vocabulary.specials();
        let mut text = String::new();
        for &id in tokens {
            if [specials.bos, specials.eos, specials.unknown]
                .into_iter()
                .flatten()
                .any(|special| special == id)
            {
                if options.skip_special_tokens {
                    continue;
                }
                return Err(TokenizerError::SpecialNotDecodable(id));
            }
            let character = char::from_u32(id.0 + 32).ok_or(TokenizerError::InvalidUtf8)?;
            text.push(character);
        }
        Ok(text)
    }
}

#[test]
fn text_generation_requires_a_matching_tokenizer_and_decodes_only_generated_ids() {
    let (info, storage) = fixture_types(true, TensorType::Q4_0, TensorType::F32);
    let spec = LlamaSpec::from_gguf(&info).unwrap();
    let weights = spec.load_packed(&info, &storage, BUDGET).unwrap();
    let model = spec
        .model_plan(
            spec.rope_config().unwrap(),
            1. / (spec.metadata().head_dimension() as f32).sqrt(),
            PlanLimits::default(),
        )
        .unwrap();
    let registry = KernelRegistry::new();
    let tokenizer = FixtureTokenizer::new(VOCABULARY as u32);

    let mut cache = KvCache::new(model.cache_config().unwrap(), BUDGET).unwrap();
    let generated = generate_text(
        &model,
        &weights,
        &mut cache,
        &registry,
        &tokenizer,
        "abc",
        TextOptions {
            sampling: None,
            penalties: PenaltyOptions::default(),
            stop_strings: &[],
            encode: EncodeOptions::default(),
            decode: DecodeOptions::default(),
            generation: GreedyOptions {
                max_steps: 3,
                stop: None,
                stop_sequences: &[],
                max_bytes: BUDGET,
            },
        },
    )
    .unwrap();
    assert_eq!(generated.tokens, [0, 0, 0]);
    assert_eq!(generated.text, "   ");
    assert_eq!(cache.position(), 6);

    let mut cache = KvCache::new(model.cache_config().unwrap(), BUDGET).unwrap();
    let generated = generate_text(
        &model,
        &weights,
        &mut cache,
        &registry,
        &tokenizer,
        "abc",
        TextOptions {
            sampling: None,
            penalties: PenaltyOptions::default(),
            stop_strings: &[],
            encode: EncodeOptions::default(),
            decode: DecodeOptions::default(),
            generation: GreedyOptions {
                max_steps: 8,
                stop: Some(0),
                stop_sequences: &[],
                max_bytes: BUDGET,
            },
        },
    )
    .unwrap();
    assert_eq!(generated.tokens, [0]);
    assert_eq!(cache.position(), 3);

    let mut cache = KvCache::new(model.cache_config().unwrap(), BUDGET).unwrap();
    assert!(matches!(
        generate_text(
            &model,
            &weights,
            &mut cache,
            &registry,
            &ByteTokenizer::default(),
            "abc",
            TextOptions {
                sampling: None,
                penalties: PenaltyOptions::default(),
                stop_strings: &[],
                encode: EncodeOptions::default(),
                decode: DecodeOptions::default(),
                generation: GreedyOptions {
                    max_steps: 1,
                    stop: None,
                    stop_sequences: &[],
                    max_bytes: BUDGET,
                },
            },
        ),
        Err(TextGenerationError::VocabularyMismatch {
            model: 64,
            tokenizer: 258
        })
    ));

    let mut cache = KvCache::new(model.cache_config().unwrap(), BUDGET).unwrap();
    assert!(matches!(
        generate_text(
            &model,
            &weights,
            &mut cache,
            &registry,
            &tokenizer,
            "",
            TextOptions {
                sampling: None,
                penalties: PenaltyOptions::default(),
                stop_strings: &[],
                encode: EncodeOptions::default(),
                decode: DecodeOptions::default(),
                generation: GreedyOptions {
                    max_steps: 1,
                    stop: None,
                    stop_sequences: &[],
                    max_bytes: BUDGET,
                },
            },
        ),
        Err(TextGenerationError::Generation(
            GenerationError::EmptyPrompt
        ))
    ));
}

#[test]
fn sampler_validates_options_is_deterministic_and_honors_top_k_top_p() {
    let mut sampler = Sampler::new(SamplingOptions {
        temperature: 1.,
        top_k: Some(1),
        top_p: None,
        seed: 7,
    })
    .unwrap();
    assert_eq!(sampler.sample(&[0., 2., 1.]).unwrap(), 1);

    let mut sampler = Sampler::new(SamplingOptions {
        temperature: 1.,
        top_k: None,
        top_p: Some(1e-6),
        seed: 7,
    })
    .unwrap();
    assert_eq!(sampler.sample(&[0., 2., 1.]).unwrap(), 1);

    let options = SamplingOptions {
        temperature: 0.8,
        top_k: None,
        top_p: None,
        seed: 42,
    };
    let mut first = Sampler::new(options).unwrap();
    let mut second = Sampler::new(options).unwrap();
    let logits = [0.; 8];
    for _ in 0..32 {
        assert_eq!(
            first.sample(&logits).unwrap(),
            second.sample(&logits).unwrap()
        );
    }

    let mut sampler = Sampler::new(SamplingOptions {
        temperature: 1.,
        top_k: None,
        top_p: None,
        seed: 1,
    })
    .unwrap();
    assert!(matches!(
        sampler.sample(&[f32::NAN, f32::INFINITY]),
        Err(GenerationError::NoFiniteLogit)
    ));

    let mut sampler = Sampler::new(SamplingOptions {
        temperature: 1.,
        top_k: Some(1),
        top_p: None,
        seed: 1,
    })
    .unwrap();
    sampler
        .set_penalties(PenaltyOptions {
            presence: 1.,
            ..PenaltyOptions::default()
        })
        .unwrap();
    sampler.observe(1);
    assert_eq!(sampler.sample(&[0., 0.5]).unwrap(), 0);
    sampler.clear_history();
    assert!(sampler.history().is_empty());
    assert_eq!(sampler.sample(&[0.5, 0.4]).unwrap(), 0);

    sampler
        .set_penalties(PenaltyOptions {
            frequency: 1.,
            ..PenaltyOptions::default()
        })
        .unwrap();
    sampler.observe_all(&[1, 1]);
    assert_eq!(sampler.sample(&[0., 1.]).unwrap(), 0);
    sampler.clear_history();

    sampler
        .set_penalties(PenaltyOptions {
            repetition: 2.,
            ..PenaltyOptions::default()
        })
        .unwrap();
    sampler.observe(0);
    assert_eq!(sampler.sample(&[2., 1.5]).unwrap(), 1);
    sampler.clear_history();

    for penalties in [
        PenaltyOptions {
            repetition: 0.,
            ..PenaltyOptions::default()
        },
        PenaltyOptions {
            frequency: -1.,
            ..PenaltyOptions::default()
        },
        PenaltyOptions {
            presence: f32::NAN,
            ..PenaltyOptions::default()
        },
    ] {
        assert!(matches!(
            sampler.set_penalties(penalties),
            Err(GenerationError::InvalidSampling(_))
        ));
    }

    for invalid in [
        SamplingOptions {
            temperature: 0.,
            top_k: None,
            top_p: None,
            seed: 1,
        },
        SamplingOptions {
            temperature: 1.,
            top_k: Some(0),
            top_p: None,
            seed: 1,
        },
        SamplingOptions {
            temperature: 1.,
            top_k: None,
            top_p: Some(0.),
            seed: 1,
        },
        SamplingOptions {
            temperature: 1.,
            top_k: None,
            top_p: Some(1.5),
            seed: 1,
        },
    ] {
        assert!(matches!(
            Sampler::new(invalid),
            Err(GenerationError::InvalidSampling(_))
        ));
    }
}

#[test]
fn sampled_generation_matches_top_k_greedy_and_advances_the_cache() {
    let (info, storage) = fixture_types(true, TensorType::Q4_0, TensorType::F32);
    let spec = LlamaSpec::from_gguf(&info).unwrap();
    let weights = spec.load_packed(&info, &storage, BUDGET).unwrap();
    let model = spec
        .model_plan(
            spec.rope_config().unwrap(),
            1. / (spec.metadata().head_dimension() as f32).sqrt(),
            PlanLimits::default(),
        )
        .unwrap();
    let registry = KernelRegistry::new();
    let mut sampler = Sampler::new(SamplingOptions {
        temperature: 1.,
        top_k: Some(1),
        top_p: None,
        seed: 42,
    })
    .unwrap();

    sampler.clear_history();
    let mut cache = KvCache::new(model.cache_config().unwrap(), BUDGET).unwrap();
    let generated = sample_decode(
        &model,
        &weights,
        &mut cache,
        &registry,
        3,
        GreedyOptions {
            max_steps: 3,
            stop: None,
            stop_sequences: &[],
            max_bytes: BUDGET,
        },
        &mut sampler,
    )
    .unwrap();
    assert_eq!(generated, [0, 0, 0]);
    assert_eq!(cache.position(), 3);
    assert_eq!(sampler.history(), &[3, 0, 0, 0]);

    sampler.clear_history();
    let mut cache = KvCache::new(model.cache_config().unwrap(), BUDGET).unwrap();
    let generated = sample_generate(
        &model,
        &weights,
        &mut cache,
        &registry,
        &[3, 4],
        GreedyOptions {
            max_steps: 2,
            stop: None,
            stop_sequences: &[],
            max_bytes: BUDGET,
        },
        &mut sampler,
    )
    .unwrap();
    assert_eq!(generated, [0, 0]);
    assert_eq!(cache.position(), 4);
    assert_eq!(sampler.history(), &[3, 4, 0, 0]);

    sampler.clear_history();
    let mut cache = KvCache::new(model.cache_config().unwrap(), BUDGET).unwrap();
    let generated = sample_generate(
        &model,
        &weights,
        &mut cache,
        &registry,
        &[3],
        GreedyOptions {
            max_steps: 8,
            stop: Some(0),
            stop_sequences: &[],
            max_bytes: BUDGET,
        },
        &mut sampler,
    )
    .unwrap();
    assert_eq!(generated, [0]);
    assert_eq!(cache.position(), 1);
    assert_eq!(sampler.history(), &[3, 0]);

    assert!(matches!(
        sample_generate(
            &model,
            &weights,
            &mut cache,
            &registry,
            &[],
            GreedyOptions {
                max_steps: 1,
                stop: None,
                stop_sequences: &[],
                max_bytes: BUDGET,
            },
            &mut sampler,
        ),
        Err(GenerationError::EmptyPrompt)
    ));
}

#[test]
fn text_generation_supports_sampling_and_defaults_to_tokenizer_eos() {
    let (info, storage) = fixture_types(true, TensorType::Q4_0, TensorType::F32);
    let spec = LlamaSpec::from_gguf(&info).unwrap();
    let weights = spec.load_packed(&info, &storage, BUDGET).unwrap();
    let model = spec
        .model_plan(
            spec.rope_config().unwrap(),
            1. / (spec.metadata().head_dimension() as f32).sqrt(),
            PlanLimits::default(),
        )
        .unwrap();
    let registry = KernelRegistry::new();

    let tokenizer = FixtureTokenizer::new(VOCABULARY as u32);
    let mut cache = KvCache::new(model.cache_config().unwrap(), BUDGET).unwrap();
    let generated = generate_text(
        &model,
        &weights,
        &mut cache,
        &registry,
        &tokenizer,
        "abc",
        TextOptions {
            encode: EncodeOptions::default(),
            decode: DecodeOptions::default(),
            generation: GreedyOptions {
                max_steps: 3,
                stop: None,
                stop_sequences: &[],
                max_bytes: BUDGET,
            },
            sampling: Some(SamplingOptions {
                temperature: 1.,
                top_k: Some(1),
                top_p: None,
                seed: 42,
            }),
            penalties: PenaltyOptions::default(),
            stop_strings: &[],
        },
    )
    .unwrap();
    assert_eq!(generated.tokens, [0, 0, 0]);
    assert_eq!(generated.text, "   ");
    assert_eq!(cache.position(), 6);

    let tokenizer = FixtureTokenizer::with_specials(
        VOCABULARY as u32,
        SpecialTokens {
            eos: Some(TokenId(0)),
            ..SpecialTokens::default()
        },
    );
    let mut cache = KvCache::new(model.cache_config().unwrap(), BUDGET).unwrap();
    let generated = generate_text(
        &model,
        &weights,
        &mut cache,
        &registry,
        &tokenizer,
        "abc",
        TextOptions {
            encode: EncodeOptions::default(),
            decode: DecodeOptions {
                skip_special_tokens: true,
                ..DecodeOptions::default()
            },
            generation: GreedyOptions {
                max_steps: 3,
                stop: None,
                stop_sequences: &[],
                max_bytes: BUDGET,
            },
            sampling: None,
            penalties: PenaltyOptions::default(),
            stop_strings: &[],
        },
    )
    .unwrap();
    assert_eq!(generated.tokens, [0]);
    assert_eq!(generated.text, "");
    assert_eq!(cache.position(), 3);
}

#[test]
fn text_generation_stops_on_decoded_strings_before_executing_marker_token() {
    let (info, storage) = fixture_types(true, TensorType::Q4_0, TensorType::F32);
    let spec = LlamaSpec::from_gguf(&info).unwrap();
    let weights = spec.load_packed(&info, &storage, BUDGET).unwrap();
    let model = spec
        .model_plan(
            spec.rope_config().unwrap(),
            1. / (spec.metadata().head_dimension() as f32).sqrt(),
            PlanLimits::default(),
        )
        .unwrap();
    let registry = KernelRegistry::new();
    let tokenizer = FixtureTokenizer::new(VOCABULARY as u32);

    let mut cache = KvCache::new(model.cache_config().unwrap(), BUDGET).unwrap();
    let generated = generate_text(
        &model,
        &weights,
        &mut cache,
        &registry,
        &tokenizer,
        "abc",
        TextOptions {
            encode: EncodeOptions::default(),
            decode: DecodeOptions::default(),
            generation: GreedyOptions {
                max_steps: 4,
                stop: None,
                stop_sequences: &[],
                max_bytes: BUDGET,
            },
            sampling: None,
            penalties: PenaltyOptions::default(),
            stop_strings: &[" "],
        },
    )
    .unwrap();
    assert_eq!(generated.tokens, [0]);
    assert_eq!(generated.text, "");
    assert_eq!(cache.position(), 3);

    let mut cache = KvCache::new(model.cache_config().unwrap(), BUDGET).unwrap();
    let generated = generate_text(
        &model,
        &weights,
        &mut cache,
        &registry,
        &tokenizer,
        "abc",
        TextOptions {
            encode: EncodeOptions::default(),
            decode: DecodeOptions::default(),
            generation: GreedyOptions {
                max_steps: 3,
                stop: None,
                stop_sequences: &[],
                max_bytes: BUDGET,
            },
            sampling: None,
            penalties: PenaltyOptions::default(),
            stop_strings: &["z"],
        },
    )
    .unwrap();
    assert_eq!(generated.tokens, [0, 0, 0]);
    assert_eq!(generated.text, "   ");
    assert_eq!(cache.position(), 6);
}

#[test]
fn generation_stops_on_token_sequences_and_ignores_empty_sequences() {
    let (info, storage) = fixture_types(true, TensorType::Q4_0, TensorType::F32);
    let spec = LlamaSpec::from_gguf(&info).unwrap();
    let weights = spec.load_packed(&info, &storage, BUDGET).unwrap();
    let model = spec
        .model_plan(
            spec.rope_config().unwrap(),
            1. / (spec.metadata().head_dimension() as f32).sqrt(),
            PlanLimits::default(),
        )
        .unwrap();
    let registry = KernelRegistry::new();
    let stops: [&[u32]; 1] = [&[0, 0]];

    let mut cache = KvCache::new(model.cache_config().unwrap(), BUDGET).unwrap();
    let generated = greedy_generate(
        &model,
        &weights,
        &mut cache,
        &registry,
        &[3],
        GreedyOptions {
            max_steps: 8,
            stop: None,
            stop_sequences: &stops,
            max_bytes: BUDGET,
        },
    )
    .unwrap();
    assert_eq!(generated, [0, 0]);
    assert_eq!(cache.position(), 2);

    let mut cache = KvCache::new(model.cache_config().unwrap(), BUDGET).unwrap();
    let generated = greedy_decode(
        &model,
        &weights,
        &mut cache,
        &registry,
        3,
        GreedyOptions {
            max_steps: 8,
            stop: None,
            stop_sequences: &stops,
            max_bytes: BUDGET,
        },
    )
    .unwrap();
    assert_eq!(generated, [0, 0]);
    assert_eq!(cache.position(), 2);

    let empty: [&[u32]; 1] = [&[]];
    let mut cache = KvCache::new(model.cache_config().unwrap(), BUDGET).unwrap();
    let generated = greedy_generate(
        &model,
        &weights,
        &mut cache,
        &registry,
        &[3],
        GreedyOptions {
            max_steps: 1,
            stop: None,
            stop_sequences: &empty,
            max_bytes: BUDGET,
        },
    )
    .unwrap();
    assert_eq!(generated, [0]);
    assert_eq!(cache.position(), 2);
}

#[test]
fn tokenizer_metadata_preserves_arrays_and_validates_lengths() {
    let (info, _) = fixture(true, TensorType::F32);
    let spec = LlamaSpec::from_gguf(&info).unwrap();
    let metadata = spec.tokenizer_metadata();
    assert_eq!(metadata.tokens.len(), VOCABULARY as usize);
    assert_eq!(metadata.tokens[0], "t0");
    assert_eq!(metadata.tokens[VOCABULARY as usize - 1], "t63");
    assert!(metadata.model.is_none());
    assert!(metadata.pre.is_none());
    assert!(metadata.scores.is_none());
    assert!(metadata.token_types.is_none());
    assert!(metadata.merges.is_none());

    let mut info = info;
    info.metadata.insert(
        "tokenizer.ggml.model".into(),
        MetadataValue::String("llama".into()),
    );
    info.metadata.insert(
        "tokenizer.ggml.pre".into(),
        MetadataValue::String("llama3".into()),
    );
    info.metadata.insert(
        "tokenizer.ggml.scores".into(),
        MetadataValue::Array {
            element_type: 6,
            values: (0..VOCABULARY)
                .map(|_| MetadataValue::F32Bits(0.5f32.to_bits()))
                .collect(),
        },
    );
    info.metadata.insert(
        "tokenizer.ggml.token_type".into(),
        MetadataValue::Array {
            element_type: 5,
            values: (0..VOCABULARY).map(|_| MetadataValue::I32(1)).collect(),
        },
    );
    info.metadata.insert(
        "tokenizer.ggml.merges".into(),
        MetadataValue::Array {
            element_type: 8,
            values: vec![MetadataValue::String("t0 t1".into())],
        },
    );
    let spec = LlamaSpec::from_gguf(&info).unwrap();
    let metadata = spec.tokenizer_metadata();
    assert_eq!(metadata.model.as_deref(), Some("llama"));
    assert_eq!(metadata.pre.as_deref(), Some("llama3"));
    assert_eq!(metadata.scores.as_deref(), Some([0.5f32; 64].as_slice()));
    assert!(
        metadata
            .token_types
            .as_deref()
            .is_some_and(|types| types.iter().all(|kind| *kind == 1))
    );
    assert_eq!(
        metadata.merges.as_deref(),
        Some(["t0 t1".to_string()].as_slice())
    );

    let mut bad = info.clone();
    bad.metadata.insert(
        "tokenizer.ggml.scores".into(),
        MetadataValue::Array {
            element_type: 6,
            values: vec![MetadataValue::F32Bits(0); VOCABULARY as usize - 1],
        },
    );
    assert!(matches!(
        LlamaSpec::from_gguf(&bad),
        Err(LlamaError::TokenizerLengthMismatch {
            key: "tokenizer.ggml.scores",
            expected: 64,
            actual: 63
        })
    ));

    let mut bad = info.clone();
    bad.metadata.insert(
        "tokenizer.ggml.scores".into(),
        MetadataValue::Array {
            element_type: 5,
            values: vec![MetadataValue::I32(0); VOCABULARY as usize],
        },
    );
    assert!(matches!(
        LlamaSpec::from_gguf(&bad),
        Err(LlamaError::InvalidArrayElementType {
            key: "tokenizer.ggml.scores",
            found: 5
        })
    ));

    let mut bad = info.clone();
    bad.metadata.insert(
        "tokenizer.ggml.merges".into(),
        MetadataValue::Array {
            element_type: 8,
            values: vec![MetadataValue::I32(0)],
        },
    );
    assert!(matches!(
        LlamaSpec::from_gguf(&bad),
        Err(LlamaError::UnexpectedArrayElement {
            key: "tokenizer.ggml.merges",
            found: "int32"
        })
    ));
}

#[test]
fn llama_spec_builds_a_sentence_piece_tokenizer_from_preserved_arrays() {
    let (info, _) = fixture(true, TensorType::F32);
    let spec = LlamaSpec::from_gguf(&info).unwrap();
    assert!(matches!(
        spec.sentence_piece_tokenizer(),
        Err(TokenizerError::MissingScores)
    ));

    let mut info = info;
    info.metadata.insert(
        "tokenizer.ggml.model".into(),
        MetadataValue::String("llama".into()),
    );
    info.metadata.insert(
        "tokenizer.ggml.scores".into(),
        MetadataValue::Array {
            element_type: 6,
            values: (0..VOCABULARY).map(|_| MetadataValue::F32Bits(0)).collect(),
        },
    );
    let spec = LlamaSpec::from_gguf(&info).unwrap();
    let tokenizer = spec.sentence_piece_tokenizer().unwrap();
    assert_eq!(tokenizer.vocabulary().size(), VOCABULARY as u32);
    assert!(tokenizer.add_dummy_prefix());
    assert!(
        !spec
            .sentence_piece_tokenizer_with_prefix(false)
            .unwrap()
            .add_dummy_prefix()
    );

    info.metadata.insert(
        "tokenizer.ggml.model".into(),
        MetadataValue::String("gpt2".into()),
    );
    let spec = LlamaSpec::from_gguf(&info).unwrap();
    assert!(matches!(
        spec.sentence_piece_tokenizer(),
        Err(TokenizerError::UnsupportedModel(model)) if model == "gpt2"
    ));
}

#[test]
fn llama_spec_builds_a_gpt2_tokenizer_with_explicit_chunking() {
    let (mut info, _) = fixture(true, TensorType::F32);
    info.metadata.insert(
        "tokenizer.ggml.model".into(),
        MetadataValue::String("gpt2".into()),
    );
    let spec = LlamaSpec::from_gguf(&info).unwrap();
    assert!(matches!(
        spec.gpt2_tokenizer(ByteLevelPreTokenizer::Gpt2),
        Err(TokenizerError::MissingMerges)
    ));

    info.metadata.insert(
        "tokenizer.ggml.merges".into(),
        MetadataValue::Array {
            element_type: 8,
            values: Vec::new(),
        },
    );
    let spec = LlamaSpec::from_gguf(&info).unwrap();
    let tokenizer = spec.gpt2_tokenizer(ByteLevelPreTokenizer::Gpt2).unwrap();
    assert_eq!(tokenizer.vocabulary().size(), VOCABULARY as u32);
    assert_eq!(tokenizer.pre_tokenizer(), ByteLevelPreTokenizer::Gpt2);

    info.metadata.insert(
        "tokenizer.ggml.model".into(),
        MetadataValue::String("llama".into()),
    );
    let spec = LlamaSpec::from_gguf(&info).unwrap();
    assert!(matches!(
        spec.gpt2_tokenizer(ByteLevelPreTokenizer::Llama3),
        Err(TokenizerError::UnsupportedModel(model)) if model == "llama"
    ));
}

#[test]
fn sentence_piece_tokenizer_drives_text_generation_without_byte_fixtures() {
    let (mut info, storage) = fixture_types(true, TensorType::Q4_0, TensorType::F32);
    info.metadata.remove("tokenizer.ggml.bos_token_id");
    info.metadata.remove("tokenizer.ggml.eos_token_id");
    let mut tokens: Vec<String> = (0..VOCABULARY).map(|index| format!("f{index}")).collect();
    tokens[0] = "\u{2581}a".into();
    tokens[1] = "\u{2581}".into();
    tokens[2] = "a".into();
    info.metadata.insert(
        "tokenizer.ggml.tokens".into(),
        MetadataValue::Array {
            element_type: 8,
            values: tokens.into_iter().map(MetadataValue::String).collect(),
        },
    );
    info.metadata.insert(
        "tokenizer.ggml.model".into(),
        MetadataValue::String("llama".into()),
    );
    info.metadata.insert(
        "tokenizer.ggml.scores".into(),
        MetadataValue::Array {
            element_type: 6,
            values: (0..VOCABULARY).map(|_| MetadataValue::F32Bits(0)).collect(),
        },
    );
    let spec = LlamaSpec::from_gguf(&info).unwrap();
    let weights = spec.load_packed(&info, &storage, BUDGET).unwrap();
    let model = spec
        .model_plan(
            spec.rope_config().unwrap(),
            1. / (spec.metadata().head_dimension() as f32).sqrt(),
            PlanLimits::default(),
        )
        .unwrap();
    let tokenizer = spec.sentence_piece_tokenizer().unwrap();
    assert_eq!(
        tokenizer.encode("a", EncodeOptions::default()).unwrap(),
        [TokenId(0)]
    );

    let registry = KernelRegistry::new();
    let mut cache = KvCache::new(model.cache_config().unwrap(), BUDGET).unwrap();
    let generated = generate_text(
        &model,
        &weights,
        &mut cache,
        &registry,
        &tokenizer,
        "a",
        TextOptions {
            encode: EncodeOptions::default(),
            decode: DecodeOptions::default(),
            generation: GreedyOptions {
                max_steps: 1,
                stop: None,
                stop_sequences: &[],
                max_bytes: BUDGET,
            },
            sampling: None,
            penalties: PenaltyOptions::default(),
            stop_strings: &[],
        },
    )
    .unwrap();
    assert_eq!(generated.tokens, [0]);
    assert_eq!(generated.text, "a");
    assert_eq!(cache.position(), 2);
}

#[test]
fn rope_layout_can_be_selected_explicitly() {
    let (info, _) = fixture(true, TensorType::F32);
    let spec = LlamaSpec::from_gguf(&info).unwrap();
    let split = spec.rope_config().unwrap();
    let interleaved = spec
        .rope_config_with_layout(RopeLayout::Interleaved)
        .unwrap();
    assert_eq!(split.layout(), RopeLayout::SplitHalf);
    assert_eq!(interleaved.layout(), RopeLayout::Interleaved);
    assert_eq!(split.rotary_width(), interleaved.rotary_width());
    assert_eq!(split.base(), interleaved.base());
    assert_eq!(split.position_scale(), interleaved.position_scale());
    assert_eq!(split.context_length(), interleaved.context_length());
}

#[test]
fn batched_prompt_generation_matches_incremental_paths() {
    let (info, storage) = fixture_blocks(true, TensorType::Q4_0, TensorType::F32, 2);
    let spec = LlamaSpec::from_gguf(&info).unwrap();
    let weights = spec.load_packed(&info, &storage, BUDGET).unwrap();
    let rope = spec.rope_config().unwrap();
    let scale = 1. / (spec.metadata().head_dimension() as f32).sqrt();
    let model = spec.model_plan(rope, scale, PlanLimits::default()).unwrap();
    let batch = spec
        .batch_plan(rope, scale, 3, PlanLimits::default())
        .unwrap();
    let registry = KernelRegistry::new();
    let prompt = [3u32, 4, 5];
    let options = GreedyOptions {
        max_steps: 4,
        stop: None,
        stop_sequences: &[],
        max_bytes: BUDGET,
    };

    let mut incremental_cache = KvCache::new(model.cache_config().unwrap(), BUDGET).unwrap();
    let expected = greedy_generate(
        &model,
        &weights,
        &mut incremental_cache,
        &registry,
        &prompt,
        options,
    )
    .unwrap();
    let mut batch_cache = KvCache::new(batch.cache_config().unwrap(), BUDGET).unwrap();
    let actual = greedy_generate_batched(
        &batch,
        &weights,
        &mut batch_cache,
        &registry,
        &prompt,
        options,
    )
    .unwrap();
    assert_eq!(actual, expected);
    assert_eq!(batch_cache.position(), incremental_cache.position());

    let sampling = SamplingOptions {
        temperature: 1.,
        top_k: Some(1),
        top_p: None,
        seed: 7,
    };
    let mut incremental_sampler = Sampler::new(sampling).unwrap();
    let mut incremental_cache = KvCache::new(model.cache_config().unwrap(), BUDGET).unwrap();
    let expected = sample_generate(
        &model,
        &weights,
        &mut incremental_cache,
        &registry,
        &prompt,
        options,
        &mut incremental_sampler,
    )
    .unwrap();
    let mut batch_sampler = Sampler::new(sampling).unwrap();
    let mut batch_cache = KvCache::new(batch.cache_config().unwrap(), BUDGET).unwrap();
    let actual = sample_generate_batched(
        &batch,
        &weights,
        &mut batch_cache,
        &registry,
        &prompt,
        options,
        &mut batch_sampler,
    )
    .unwrap();
    assert_eq!(actual, expected);
    assert_eq!(batch_cache.position(), incremental_cache.position());

    let mut cache = KvCache::new(batch.cache_config().unwrap(), BUDGET).unwrap();
    assert!(matches!(
        greedy_generate_batched(&batch, &weights, &mut cache, &registry, &[], options),
        Err(GenerationError::EmptyPrompt)
    ));
    assert_eq!(cache.position(), 0);
    assert!(matches!(
        greedy_generate_batched(&batch, &weights, &mut cache, &registry, &[3], options),
        Err(GenerationError::BatchLength {
            expected: 3,
            actual: 1
        })
    ));
    assert_eq!(cache.position(), 0);
}

#[test]
fn batch_plan_cache_reuses_entries_and_evicts_lru() {
    let (info, _) = fixture(true, TensorType::F32);
    let spec = LlamaSpec::from_gguf(&info).unwrap();
    let rope = spec.rope_config().unwrap();
    let scale = 1. / (spec.metadata().head_dimension() as f32).sqrt();
    let mut plans = LlamaBatchPlanCache::new(
        spec,
        rope,
        scale,
        PlanLimits::default(),
        NonZeroUsize::new(2).unwrap(),
    );
    assert!(plans.is_empty());

    let first = plans.plan(3).unwrap() as *const _;
    let again = plans.plan(3).unwrap() as *const _;
    assert_eq!(first, again);
    assert_eq!(plans.cached_lengths().collect::<Vec<_>>(), [3]);

    plans.plan(4).unwrap();
    assert_eq!(plans.cached_lengths().collect::<Vec<_>>(), [4, 3]);
    plans.plan(3).unwrap();
    assert_eq!(plans.cached_lengths().collect::<Vec<_>>(), [3, 4]);
    assert!(matches!(
        plans.plan(0),
        Err(LlamaLayerError::InvalidBatchTokens)
    ));
    assert_eq!(plans.cached_lengths().collect::<Vec<_>>(), [3, 4]);

    plans.plan(5).unwrap();
    assert_eq!(plans.cached_lengths().collect::<Vec<_>>(), [5, 3]);
    assert_eq!(plans.len(), 2);
}

#[test]
fn batch_plan_cache_prefill_matches_direct_batch_prefill() {
    let (info, storage) = fixture_blocks(true, TensorType::Q4_0, TensorType::F32, 2);
    let spec = LlamaSpec::from_gguf(&info).unwrap();
    let weights = spec.load_packed(&info, &storage, BUDGET).unwrap();
    let rope = spec.rope_config().unwrap();
    let scale = 1. / (spec.metadata().head_dimension() as f32).sqrt();
    let model = spec.model_plan(rope, scale, PlanLimits::default()).unwrap();
    let registry = KernelRegistry::new();
    let options = BatchPrefillOptions {
        rope,
        attention_scale: scale,
        limits: PlanLimits::default(),
        max_bytes: BUDGET,
    };

    let mut reference_cache = KvCache::new(model.cache_config().unwrap(), BUDGET).unwrap();
    let expected = spec
        .prefill_batch_for(
            &weights,
            &mut reference_cache,
            &registry,
            &[3, 4, 5],
            options,
        )
        .unwrap()
        .unwrap();

    let mut cache = KvCache::new(model.cache_config().unwrap(), BUDGET).unwrap();
    let mut plans = LlamaBatchPlanCache::new(
        spec,
        rope,
        scale,
        PlanLimits::default(),
        NonZeroUsize::new(2).unwrap(),
    );
    let empty = plans
        .prefill(&weights, &mut cache, &registry, &[], BUDGET)
        .unwrap();
    assert!(empty.is_none());
    assert_eq!(cache.position(), 0);
    plans
        .prefill(&weights, &mut cache, &registry, &[3, 4], BUDGET)
        .unwrap()
        .unwrap();
    cache.rewind(1).unwrap();
    let reused = plans
        .prefill(&weights, &mut cache, &registry, &[4, 5], BUDGET)
        .unwrap()
        .unwrap();
    assert_eq!(cache.position(), 3);
    let width = expected.len() / 3;
    let reused_last = &reused[reused.len() - width..];
    let expected_last = &expected[expected.len() - width..];
    for (index, (value, expected)) in reused_last.iter().zip(expected_last).enumerate() {
        assert!(
            (value - expected).abs() <= 1e-5 * (1. + expected.abs()),
            "logit {index}: {value} != {expected}"
        );
    }
    assert_eq!(plans.cached_lengths().collect::<Vec<_>>(), [2]);
}

#[test]
fn batch_plan_cache_generation_matches_incremental_paths() {
    let (info, storage) = fixture_blocks(true, TensorType::Q4_0, TensorType::F32, 2);
    let spec = LlamaSpec::from_gguf(&info).unwrap();
    let weights = spec.load_packed(&info, &storage, BUDGET).unwrap();
    let rope = spec.rope_config().unwrap();
    let scale = 1. / (spec.metadata().head_dimension() as f32).sqrt();
    let model = spec.model_plan(rope, scale, PlanLimits::default()).unwrap();
    let registry = KernelRegistry::new();
    let options = GreedyOptions {
        max_steps: 3,
        stop: None,
        stop_sequences: &[],
        max_bytes: BUDGET,
    };
    let prompt = [3u32, 4, 5];

    let mut incremental_cache = KvCache::new(model.cache_config().unwrap(), BUDGET).unwrap();
    let expected = greedy_generate(
        &model,
        &weights,
        &mut incremental_cache,
        &registry,
        &prompt,
        options,
    )
    .unwrap();

    let mut plans = LlamaBatchPlanCache::new(
        spec,
        rope,
        scale,
        PlanLimits::default(),
        NonZeroUsize::new(2).unwrap(),
    );
    let mut cache = KvCache::new(model.cache_config().unwrap(), BUDGET).unwrap();
    let actual = plans
        .greedy_generate(&weights, &mut cache, &registry, &prompt, options)
        .unwrap();
    assert_eq!(actual, expected);
    assert_eq!(cache.position(), incremental_cache.position());
    assert_eq!(plans.cached_lengths().collect::<Vec<_>>(), [3]);

    let position = cache.position();
    assert!(matches!(
        plans.greedy_generate(&weights, &mut cache, &registry, &[], options),
        Err(BatchPrefillError::Generation(GenerationError::EmptyPrompt))
    ));
    assert_eq!(cache.position(), position);

    let sampling = SamplingOptions {
        temperature: 1.,
        top_k: Some(1),
        top_p: None,
        seed: 7,
    };
    let mut incremental_sampler = Sampler::new(sampling).unwrap();
    let mut incremental_cache = KvCache::new(model.cache_config().unwrap(), BUDGET).unwrap();
    let expected = sample_generate(
        &model,
        &weights,
        &mut incremental_cache,
        &registry,
        &prompt,
        options,
        &mut incremental_sampler,
    )
    .unwrap();
    let mut cache = KvCache::new(model.cache_config().unwrap(), BUDGET).unwrap();
    let mut sampler = Sampler::new(sampling).unwrap();
    let actual = plans
        .sample_generate(
            &weights,
            &mut cache,
            &registry,
            &prompt,
            options,
            &mut sampler,
        )
        .unwrap();
    assert_eq!(actual, expected);
    assert_eq!(cache.position(), incremental_cache.position());
}

#[test]
fn variable_prompt_batch_prefill_builds_a_plan_per_length() {
    let (info, storage) = fixture_blocks(true, TensorType::Q4_0, TensorType::F32, 2);
    let spec = LlamaSpec::from_gguf(&info).unwrap();
    let weights = spec.load_packed(&info, &storage, BUDGET).unwrap();
    let rope = spec.rope_config().unwrap();
    let scale = 1. / (spec.metadata().head_dimension() as f32).sqrt();
    let model = spec.model_plan(rope, scale, PlanLimits::default()).unwrap();
    let registry = KernelRegistry::new();
    let options = BatchPrefillOptions {
        rope,
        attention_scale: scale,
        limits: PlanLimits::default(),
        max_bytes: BUDGET,
    };
    let tokens = [3u32, 4, 5, 6];
    let width = VOCABULARY as usize;

    let mut batch_cache = KvCache::new(model.cache_config().unwrap(), BUDGET).unwrap();
    let batched = spec
        .prefill_batch_for(&weights, &mut batch_cache, &registry, &tokens, options)
        .unwrap()
        .unwrap();
    assert_eq!(batched.len(), tokens.len() * width);
    assert_eq!(batch_cache.position(), tokens.len());

    for (prefix, row) in (1..=tokens.len()).zip(0..) {
        let mut cache = KvCache::new(model.cache_config().unwrap(), BUDGET).unwrap();
        let expected = prefill(
            &model,
            &weights,
            &mut cache,
            &registry,
            &tokens[..prefix],
            BUDGET,
        )
        .unwrap()
        .unwrap();
        for (value, expected) in batched[row * width..(row + 1) * width]
            .iter()
            .zip(&expected)
        {
            assert!(
                (value - expected).abs() <= 1e-4 * (1. + expected.abs()),
                "{value} != {expected}"
            );
        }
    }

    let mut cache = KvCache::new(model.cache_config().unwrap(), BUDGET).unwrap();
    assert!(
        spec.prefill_batch_for(&weights, &mut cache, &registry, &[], options)
            .unwrap()
            .is_none()
    );
    assert_eq!(cache.position(), 0);

    let mut cache = KvCache::new(model.cache_config().unwrap(), BUDGET).unwrap();
    assert!(matches!(
        spec.prefill_batch_for(
            &weights,
            &mut cache,
            &registry,
            &tokens,
            BatchPrefillOptions {
                attention_scale: 0.,
                ..options
            }
        ),
        Err(BatchPrefillError::Plan(
            LlamaLayerError::InvalidAttentionScale
        ))
    ));
    assert_eq!(cache.position(), 0);
}

#[test]
fn batched_prefill_matches_incremental_logits_and_advances_the_cache_once() {
    let (info, storage) = fixture_blocks(true, TensorType::Q4_0, TensorType::F32, 2);
    let spec = LlamaSpec::from_gguf(&info).unwrap();
    let weights = spec.load_packed(&info, &storage, BUDGET).unwrap();
    let rope = spec.rope_config().unwrap();
    let scale = 1. / (spec.metadata().head_dimension() as f32).sqrt();
    let model = spec.model_plan(rope, scale, PlanLimits::default()).unwrap();
    let batch = spec
        .batch_plan(rope, scale, 3, PlanLimits::default())
        .unwrap();
    let registry = KernelRegistry::new();
    let tokens = [3u32, 4, 5];

    let mut sequential_cache = KvCache::new(model.cache_config().unwrap(), BUDGET).unwrap();
    let sequential = prefill(
        &model,
        &weights,
        &mut sequential_cache,
        &registry,
        &tokens,
        BUDGET,
    )
    .unwrap()
    .unwrap();
    assert_eq!(sequential_cache.position(), 3);

    let mut batch_cache = KvCache::new(batch.cache_config().unwrap(), BUDGET).unwrap();
    let batched = prefill_batch(
        &batch,
        &weights,
        &mut batch_cache,
        &registry,
        &tokens,
        BUDGET,
    )
    .unwrap()
    .unwrap();
    assert_eq!(batch_cache.position(), 3);
    assert_eq!(batched.len(), tokens.len() * VOCABULARY as usize);
    let width = VOCABULARY as usize;
    for (value, expected) in batched[2 * width..].iter().zip(&sequential) {
        assert!(
            (value - expected).abs() <= 1e-4 * (1. + expected.abs()),
            "{value} != {expected}"
        );
    }

    for (prefix, row) in (1..=tokens.len()).zip(0..) {
        let mut cache = KvCache::new(model.cache_config().unwrap(), BUDGET).unwrap();
        let expected = prefill(
            &model,
            &weights,
            &mut cache,
            &registry,
            &tokens[..prefix],
            BUDGET,
        )
        .unwrap()
        .unwrap();
        for (value, expected) in batched[row * width..(row + 1) * width]
            .iter()
            .zip(&expected)
        {
            assert!(
                (value - expected).abs() <= 1e-4 * (1. + expected.abs()),
                "{value} != {expected}"
            );
        }
    }

    let execution_cache = KvCache::new(batch.cache_config().unwrap(), BUDGET).unwrap();
    let mut cache = execution_cache;
    assert!(
        prefill_batch(&batch, &weights, &mut cache, &registry, &[], BUDGET)
            .unwrap()
            .is_none()
    );
    assert_eq!(cache.position(), 0);
}

fn scheduler_fixture() -> (rci_model::LlamaSpec, rci_gguf::GgufInfo, Vec<u8>) {
    let (info, storage) = fixture_types(true, TensorType::Q4_0, TensorType::F32);
    let spec = LlamaSpec::from_gguf(&info).unwrap();
    (spec, info, storage)
}

#[test]
fn scheduler_matches_independent_greedy_runs_and_interleaves_rows() {
    let (spec, info, storage) = scheduler_fixture();
    let weights = spec.load_packed(&info, &storage, BUDGET).unwrap();
    let model = spec
        .model_plan(
            spec.rope_config().unwrap(),
            1. / (spec.metadata().head_dimension() as f32).sqrt(),
            PlanLimits::default(),
        )
        .unwrap();
    let registry = KernelRegistry::new();
    let mut scheduler =
        MultiSequenceScheduler::new(&model, &weights, &registry, BUDGET, 1).unwrap();
    assert!(scheduler.is_empty());
    let cases = [(vec![3u32, 4], 3usize), (vec![5], 2), (vec![6, 7, 8], 1)];
    for (prompt, max_steps) in &cases {
        scheduler
            .add_sequence(
                prompt,
                SequenceOptions {
                    max_steps: *max_steps,
                    stop: None,
                    stop_sequences: Vec::new(),
                },
            )
            .unwrap();
    }
    assert_eq!(scheduler.len(), cases.len());
    assert_eq!(scheduler.active_sequences(), cases.len());
    assert!(!scheduler.is_finished());

    assert_eq!(scheduler.step().unwrap(), 1);
    let positions: Vec<usize> = (0..scheduler.len())
        .map(|sequence| scheduler.position(sequence).unwrap())
        .collect();
    assert_eq!(positions.iter().sum::<usize>(), 1);
    assert_eq!(scheduler.row_budget(), 1);

    scheduler.set_row_budget(2).unwrap();
    let mut steps = Vec::new();
    while !scheduler.is_finished() {
        let rows = scheduler.step().unwrap();
        assert!(rows > 0 && rows <= 2, "unexpected rows: {rows}");
        steps.push(rows);
    }
    assert!(!steps.is_empty());
    assert_eq!(scheduler.step().unwrap(), 0);
    assert_eq!(scheduler.active_sequences(), 0);

    for (sequence, (prompt, max_steps)) in cases.iter().enumerate() {
        let options = GreedyOptions {
            max_steps: *max_steps,
            stop: None,
            stop_sequences: &[],
            max_bytes: BUDGET,
        };
        let mut cache = KvCache::new(model.cache_config().unwrap(), BUDGET).unwrap();
        let expected =
            greedy_generate(&model, &weights, &mut cache, &registry, prompt, options).unwrap();
        assert_eq!(scheduler.generated(sequence).unwrap(), expected);
        assert_eq!(
            scheduler.position(sequence).unwrap(),
            prompt.len() + max_steps
        );
        assert_eq!(scheduler.sequence_done(sequence), Some(true));
    }
    assert_eq!(scheduler.generated(cases.len()), None);
    assert_eq!(scheduler.position(cases.len()), None);
    assert_eq!(scheduler.sequence_done(cases.len()), None);
}

#[test]
fn scheduler_stop_conditions_match_greedy_generation() {
    let (spec, info, storage) = scheduler_fixture();
    let weights = spec.load_packed(&info, &storage, BUDGET).unwrap();
    let model = spec
        .model_plan(
            spec.rope_config().unwrap(),
            1. / (spec.metadata().head_dimension() as f32).sqrt(),
            PlanLimits::default(),
        )
        .unwrap();
    let registry = KernelRegistry::new();
    let prompt = [3u32];
    for options in [
        SequenceOptions {
            max_steps: 8,
            stop: Some(0),
            stop_sequences: Vec::new(),
        },
        SequenceOptions {
            max_steps: 8,
            stop: None,
            stop_sequences: vec![Vec::new(), vec![0]],
        },
    ] {
        let mut scheduler =
            MultiSequenceScheduler::new(&model, &weights, &registry, BUDGET, 2).unwrap();
        scheduler.add_sequence(&prompt, options.clone()).unwrap();
        let rows = scheduler.run().unwrap();
        assert!(rows >= prompt.len());
        assert_eq!(scheduler.generated(0).unwrap(), &[0]);
        assert_eq!(scheduler.position(0).unwrap(), prompt.len());

        let stop_sequences: Vec<&[u32]> =
            options.stop_sequences.iter().map(Vec::as_slice).collect();
        let greedy_options = GreedyOptions {
            max_steps: options.max_steps,
            stop: options.stop,
            stop_sequences: &stop_sequences,
            max_bytes: BUDGET,
        };
        let mut cache = KvCache::new(model.cache_config().unwrap(), BUDGET).unwrap();
        let expected = greedy_generate(
            &model,
            &weights,
            &mut cache,
            &registry,
            &prompt,
            greedy_options,
        )
        .unwrap();
        assert_eq!(scheduler.generated(0).unwrap(), expected);
    }

    let mut scheduler =
        MultiSequenceScheduler::new(&model, &weights, &registry, BUDGET, 1).unwrap();
    scheduler
        .add_sequence(
            &prompt,
            SequenceOptions {
                max_steps: 8,
                stop: None,
                stop_sequences: vec![vec![0]],
            },
        )
        .unwrap();
    scheduler.run().unwrap();
    assert_eq!(scheduler.generated(0).unwrap(), &[0]);
    assert_eq!(scheduler.position(0).unwrap(), prompt.len());
}

#[test]
fn scheduler_paged_cache_matches_flat_backend() {
    let (spec, info, storage) = scheduler_fixture();
    let weights = spec.load_packed(&info, &storage, BUDGET).unwrap();
    let model = spec
        .model_plan(
            spec.rope_config().unwrap(),
            1. / (spec.metadata().head_dimension() as f32).sqrt(),
            PlanLimits::default(),
        )
        .unwrap();
    let registry = KernelRegistry::new();
    let cases = [(vec![3u32, 4], 3usize), (vec![5, 6, 7], 2)];
    let mut observed = Vec::new();
    for kind in [
        SequenceCacheKind::Flat,
        SequenceCacheKind::Paged { block_size: 2 },
    ] {
        let mut scheduler = MultiSequenceScheduler::new_with_cache_kind(
            &model, &weights, &registry, BUDGET, 2, kind,
        )
        .unwrap();
        assert_eq!(scheduler.cache_kind(), kind);
        for (prompt, max_steps) in &cases {
            scheduler
                .add_sequence(
                    prompt,
                    SequenceOptions {
                        max_steps: *max_steps,
                        stop: None,
                        stop_sequences: Vec::new(),
                    },
                )
                .unwrap();
        }
        assert_eq!(scheduler.run().unwrap(), 10);
        for (sequence, (prompt, max_steps)) in cases.iter().enumerate() {
            let expected = greedy_generate(
                &model,
                &weights,
                &mut KvCache::new(model.cache_config().unwrap(), BUDGET).unwrap(),
                &registry,
                prompt,
                GreedyOptions {
                    max_steps: *max_steps,
                    stop: None,
                    stop_sequences: &[],
                    max_bytes: BUDGET,
                },
            )
            .unwrap();
            assert_eq!(scheduler.generated(sequence).unwrap(), expected);
            assert_eq!(
                scheduler.position(sequence).unwrap(),
                prompt.len() + max_steps
            );
        }
        observed.push((
            scheduler.generated(0).unwrap().to_vec(),
            scheduler.position(0).unwrap(),
            scheduler.generated(1).unwrap().to_vec(),
            scheduler.position(1).unwrap(),
        ));
    }
    assert_eq!(observed[0], observed[1]);

    let scheduler =
        MultiSequenceScheduler::new_paged(&model, &weights, &registry, BUDGET, 1, 2).unwrap();
    assert_eq!(
        scheduler.cache_kind(),
        SequenceCacheKind::Paged { block_size: 2 }
    );
}

#[test]
fn scheduler_forked_sequence_matches_full_prompt_for_both_backends() {
    let (spec, info, storage) = scheduler_fixture();
    let weights = spec.load_packed(&info, &storage, BUDGET).unwrap();
    let model = spec
        .model_plan(
            spec.rope_config().unwrap(),
            1. / (spec.metadata().head_dimension() as f32).sqrt(),
            PlanLimits::default(),
        )
        .unwrap();
    let registry = KernelRegistry::new();
    let prefix = [3u32, 4, 5];
    let suffix = [6u32];
    let full = [3u32, 4, 5, 6];
    let options = SequenceOptions {
        max_steps: 2,
        stop: None,
        stop_sequences: Vec::new(),
    };
    let expected = greedy_generate(
        &model,
        &weights,
        &mut KvCache::new(model.cache_config().unwrap(), BUDGET).unwrap(),
        &registry,
        &full,
        GreedyOptions {
            max_steps: options.max_steps,
            stop: options.stop,
            stop_sequences: &[],
            max_bytes: BUDGET,
        },
    )
    .unwrap();

    for kind in [
        SequenceCacheKind::Flat,
        SequenceCacheKind::Paged { block_size: 2 },
    ] {
        let mut scheduler = MultiSequenceScheduler::new_with_cache_kind(
            &model, &weights, &registry, BUDGET, 1, kind,
        )
        .unwrap();
        let source = scheduler
            .add_sequence(
                &prefix,
                SequenceOptions {
                    max_steps: 0,
                    stop: None,
                    stop_sequences: Vec::new(),
                },
            )
            .unwrap();
        assert_eq!(scheduler.run().unwrap(), prefix.len());
        assert_eq!(scheduler.position(source).unwrap(), prefix.len());
        assert!(scheduler.sequence_done(source).unwrap());

        let child = scheduler
            .fork_sequence(source, &suffix, options.clone())
            .unwrap();
        assert_eq!(scheduler.position(child).unwrap(), prefix.len());
        assert_eq!(scheduler.generated(child).unwrap(), &[]);
        scheduler.run().unwrap();
        assert_eq!(scheduler.generated(child).unwrap(), expected);
        assert_eq!(
            scheduler.position(child).unwrap(),
            prefix.len() + suffix.len() + options.max_steps
        );
        assert_eq!(scheduler.generated(source).unwrap(), &[]);
        assert_eq!(scheduler.position(source).unwrap(), prefix.len());
    }

    let mut scheduler =
        MultiSequenceScheduler::new(&model, &weights, &registry, BUDGET, 1).unwrap();
    let source = scheduler
        .add_sequence(&prefix, SequenceOptions::default())
        .unwrap();
    assert!(matches!(
        scheduler.fork_sequence(source, &[], options.clone()),
        Err(GenerationError::EmptyPrompt)
    ));
    assert!(matches!(
        scheduler.fork_sequence(source + 1, &suffix, options.clone()),
        Err(GenerationError::InvalidSchedule(_))
    ));
    let forked = scheduler.fork_sequence(source, &suffix, options).unwrap();
    assert_eq!(scheduler.position(forked).unwrap(), 0);
}

#[test]
fn zero_step_generation_does_not_advance_the_sampler() {
    let (spec, info, storage) = scheduler_fixture();
    let weights = spec.load_packed(&info, &storage, BUDGET).unwrap();
    let model = spec
        .model_plan(
            spec.rope_config().unwrap(),
            1. / (spec.metadata().head_dimension() as f32).sqrt(),
            PlanLimits::default(),
        )
        .unwrap();
    let registry = KernelRegistry::new();
    let sampling = SamplingOptions {
        temperature: 0.8,
        top_k: Some(5),
        top_p: None,
        seed: 123,
    };
    let prompt = [3u32, 4];
    let mut sampler = Sampler::new(sampling).unwrap();
    let empty = sample_generate(
        &model,
        &weights,
        &mut KvCache::new(model.cache_config().unwrap(), BUDGET).unwrap(),
        &registry,
        &prompt,
        GreedyOptions {
            max_steps: 0,
            stop: None,
            stop_sequences: &[],
            max_bytes: BUDGET,
        },
        &mut sampler,
    )
    .unwrap();
    assert!(empty.is_empty());
    let after_zero = sample_generate(
        &model,
        &weights,
        &mut KvCache::new(model.cache_config().unwrap(), BUDGET).unwrap(),
        &registry,
        &prompt,
        GreedyOptions {
            max_steps: 3,
            stop: None,
            stop_sequences: &[],
            max_bytes: BUDGET,
        },
        &mut sampler,
    )
    .unwrap();
    let mut fresh = Sampler::new(sampling).unwrap();
    let expected = sample_generate(
        &model,
        &weights,
        &mut KvCache::new(model.cache_config().unwrap(), BUDGET).unwrap(),
        &registry,
        &prompt,
        GreedyOptions {
            max_steps: 3,
            stop: None,
            stop_sequences: &[],
            max_bytes: BUDGET,
        },
        &mut fresh,
    )
    .unwrap();
    assert_eq!(after_zero, expected);
}

#[test]
fn sampled_scheduler_matches_independent_sample_generation() {
    let (spec, info, storage) = scheduler_fixture();
    let weights = spec.load_packed(&info, &storage, BUDGET).unwrap();
    let model = spec
        .model_plan(
            spec.rope_config().unwrap(),
            1. / (spec.metadata().head_dimension() as f32).sqrt(),
            PlanLimits::default(),
        )
        .unwrap();
    let registry = KernelRegistry::new();
    let penalties = PenaltyOptions {
        repetition: 1.2,
        frequency: 0.1,
        presence: 0.05,
    };
    let cases = [
        (
            vec![3u32, 4],
            3usize,
            SamplingOptions {
                temperature: 0.8,
                top_k: Some(7),
                top_p: Some(0.9),
                seed: 42,
            },
        ),
        (
            vec![5u32],
            2,
            SamplingOptions {
                temperature: 1.1,
                top_k: Some(5),
                top_p: None,
                seed: 7,
            },
        ),
    ];
    for kind in [
        SequenceCacheKind::Flat,
        SequenceCacheKind::Paged { block_size: 2 },
    ] {
        let mut scheduler = MultiSequenceScheduler::new_with_cache_kind(
            &model, &weights, &registry, BUDGET, 1, kind,
        )
        .unwrap();
        for (prompt, max_steps, sampling) in &cases {
            scheduler
                .add_sequence_with(
                    prompt,
                    SequenceOptions {
                        max_steps: *max_steps,
                        stop: None,
                        stop_sequences: Vec::new(),
                    },
                    SequenceSelection::Sampled {
                        sampling: *sampling,
                        penalties,
                    },
                )
                .unwrap();
        }
        scheduler.run().unwrap();
        for (sequence, (prompt, max_steps, sampling)) in cases.iter().enumerate() {
            let mut sampler = Sampler::new(*sampling).unwrap();
            sampler.set_penalties(penalties).unwrap();
            let expected = sample_generate(
                &model,
                &weights,
                &mut KvCache::new(model.cache_config().unwrap(), BUDGET).unwrap(),
                &registry,
                prompt,
                GreedyOptions {
                    max_steps: *max_steps,
                    stop: None,
                    stop_sequences: &[],
                    max_bytes: BUDGET,
                },
                &mut sampler,
            )
            .unwrap();
            assert_eq!(scheduler.generated(sequence).unwrap(), expected);
            assert_eq!(
                scheduler.position(sequence).unwrap(),
                prompt.len() + max_steps
            );
        }
    }
}

#[test]
fn sampled_fork_matches_full_prompt_without_penalties() {
    let (spec, info, storage) = scheduler_fixture();
    let weights = spec.load_packed(&info, &storage, BUDGET).unwrap();
    let model = spec
        .model_plan(
            spec.rope_config().unwrap(),
            1. / (spec.metadata().head_dimension() as f32).sqrt(),
            PlanLimits::default(),
        )
        .unwrap();
    let registry = KernelRegistry::new();
    let sampling = SamplingOptions {
        temperature: 0.9,
        top_k: Some(6),
        top_p: Some(0.85),
        seed: 99,
    };
    let penalties = PenaltyOptions::default();
    let selection = SequenceSelection::Sampled {
        sampling,
        penalties,
    };
    let prefix = [3u32, 4, 5];
    let suffix = [6u32];
    let full = [3u32, 4, 5, 6];
    let options = SequenceOptions {
        max_steps: 2,
        stop: None,
        stop_sequences: Vec::new(),
    };
    let mut reference_sampler = Sampler::new(sampling).unwrap();
    let expected = sample_generate(
        &model,
        &weights,
        &mut KvCache::new(model.cache_config().unwrap(), BUDGET).unwrap(),
        &registry,
        &full,
        GreedyOptions {
            max_steps: options.max_steps,
            stop: None,
            stop_sequences: &[],
            max_bytes: BUDGET,
        },
        &mut reference_sampler,
    )
    .unwrap();

    let mut scheduler =
        MultiSequenceScheduler::new(&model, &weights, &registry, BUDGET, 1).unwrap();
    let source = scheduler
        .add_sequence(
            &prefix,
            SequenceOptions {
                max_steps: 0,
                stop: None,
                stop_sequences: Vec::new(),
            },
        )
        .unwrap();
    scheduler.run().unwrap();
    let child = scheduler
        .fork_sequence_with(source, &suffix, options, selection)
        .unwrap();
    scheduler.run().unwrap();
    assert_eq!(scheduler.generated(child).unwrap(), expected);
    assert_eq!(scheduler.position(child).unwrap(), full.len() + 2);
}

#[test]
fn scheduler_rejects_empty_prompts_and_zero_budgets() {
    let (spec, info, storage) = scheduler_fixture();
    let weights = spec.load_packed(&info, &storage, BUDGET).unwrap();
    let model = spec
        .model_plan(
            spec.rope_config().unwrap(),
            1. / (spec.metadata().head_dimension() as f32).sqrt(),
            PlanLimits::default(),
        )
        .unwrap();
    let registry = KernelRegistry::new();
    assert!(matches!(
        MultiSequenceScheduler::new(&model, &weights, &registry, BUDGET, 0),
        Err(GenerationError::InvalidSchedule(_))
    ));
    let mut scheduler =
        MultiSequenceScheduler::new(&model, &weights, &registry, BUDGET, 1).unwrap();
    assert!(matches!(
        scheduler.add_sequence(&[], SequenceOptions::default()),
        Err(GenerationError::EmptyPrompt)
    ));
    assert!(matches!(
        scheduler.set_row_budget(0),
        Err(GenerationError::InvalidSchedule(_))
    ));
    assert!(matches!(
        MultiSequenceScheduler::new_paged(&model, &weights, &registry, BUDGET, 1, 0),
        Err(GenerationError::InvalidSchedule(_))
    ));
    assert!(matches!(
        scheduler.add_sequence_with(
            &[1],
            SequenceOptions::default(),
            SequenceSelection::Sampled {
                sampling: SamplingOptions {
                    temperature: 0.,
                    top_k: None,
                    top_p: None,
                    seed: 1,
                },
                penalties: PenaltyOptions::default(),
            }
        ),
        Err(GenerationError::InvalidSampling(_))
    ));
    assert!(scheduler.is_empty());
    assert_eq!(scheduler.row_budget(), 1);
    assert!(scheduler.is_empty());
    assert!(scheduler.is_finished());
    assert_eq!(scheduler.run().unwrap(), 0);
}
