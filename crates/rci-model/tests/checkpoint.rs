//! Qualification against real GGUF checkpoints.
//!
//! These tests are ignored by default because they need checkpoints outside the
//! repository. Set the environment variable named by each test (or place the
//! file at its default `/tmp` path) and run
//! `cargo test -p rci-model --test checkpoint -- --ignored --nocapture`.
//!
//! The pinned tokens were produced with llama.cpp build b13005 (Linux x64,
//! CPU-only, F32 KV cache, greedy temperature zero) and match exactly.

use std::io::BufReader;

use rci_gguf::{GgufInfo, MetadataValue, ParseLimits};
use rci_kernels::registry::KernelRegistry;
use rci_model::{
    GreedyOptions, LlamaSpec, TextOptions, generate_text, greedy_generate, greedy_generate_batched,
};
use rci_runtime::{KvCache, PlanLimits};
use rci_tokenizer::{DecodeOptions, EncodeOptions, Tokenizer};

const BUDGET: u64 = 512 * 1024 * 1024;

fn checkpoint_path(env: &str, default: &str) -> String {
    std::env::var(env).unwrap_or_else(|_| default.into())
}

fn token_texts(info: &GgufInfo) -> Vec<String> {
    let Some(MetadataValue::Array { values, .. }) = info.metadata.get("tokenizer.ggml.tokens")
    else {
        return Vec::new();
    };
    values
        .iter()
        .map(|value| match value {
            MetadataValue::String(text) => text.replace('\u{2581}', " "),
            _ => String::new(),
        })
        .collect()
}

fn render(tokens: &[u32], texts: &[String]) -> String {
    tokens
        .iter()
        .map(|&id| texts.get(id as usize).map(String::as_str).unwrap_or("<?>"))
        .collect()
}

fn run_cases(path: &str, block_count: usize, embedding: usize, cases: &[(&[u32], &[u32])]) {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("cannot read {path}: {e}"));
    let mut reader = BufReader::new(std::io::Cursor::new(&bytes));
    let info = GgufInfo::read(&mut reader, &ParseLimits::default()).unwrap();
    let spec = LlamaSpec::from_gguf(&info).unwrap();
    assert_eq!(spec.metadata().dimensions().block_count, block_count);
    assert_eq!(spec.metadata().dimensions().embedding_length, embedding);
    let weights = spec.load_packed(&info, &bytes, BUDGET).unwrap();
    let model = spec
        .model_plan(
            spec.rope_config().unwrap(),
            1. / (spec.metadata().head_dimension() as f32).sqrt(),
            PlanLimits::default(),
        )
        .unwrap();
    let registry = KernelRegistry::new();
    let texts = token_texts(&info);
    for (prompt, expected) in cases {
        let mut cache = KvCache::new(model.cache_config().unwrap(), BUDGET).unwrap();
        let generated = greedy_generate(
            &model,
            &weights,
            &mut cache,
            &registry,
            prompt,
            GreedyOptions {
                max_steps: 16,
                stop: None,
                stop_sequences: &[],
                max_bytes: BUDGET,
            },
        )
        .unwrap();
        println!(
            "prompt={prompt:?} generated={generated:?} text={:?}",
            render(&generated, &texts)
        );
        assert_eq!(generated, *expected);
        assert_eq!(cache.position(), prompt.len() + 16);
    }
}

const STORIES260K_CASES: [(&[u32], &[u32]); 3] = [
    (
        &[1],
        &[
            403, 407, 261, 378, 432, 383, 286, 261, 376, 298, 315, 421, 395, 317, 426, 338,
        ],
    ),
    (
        &[1, 403, 407],
        &[
            261, 378, 432, 383, 286, 261, 376, 298, 315, 421, 395, 317, 426, 338, 401, 396,
        ],
    ),
    (
        &[1, 261, 376, 298],
        &[
            315, 421, 395, 317, 263, 377, 267, 265, 282, 295, 433, 335, 311, 357, 426, 338,
        ],
    ),
];

#[test]
#[ignore = "requires RCI_CHECKPOINT or /tmp/stories260K.gguf"]
fn stories260k_f32_generates_deterministic_tokens() {
    let path = checkpoint_path("RCI_CHECKPOINT", "/tmp/stories260K.gguf");
    run_cases(&path, 5, 64, &STORIES260K_CASES);
}

#[test]
#[ignore = "requires RCI_CHECKPOINT_260K_F16 or /tmp/stories260K-f16.gguf"]
fn stories260k_f16_matches_reference() {
    let path = checkpoint_path("RCI_CHECKPOINT_260K_F16", "/tmp/stories260K-f16.gguf");
    run_cases(&path, 5, 64, &STORIES260K_CASES);
}

#[test]
#[ignore = "requires RCI_CHECKPOINT_260K_BF16 or /tmp/stories260K-bf16.gguf"]
fn stories260k_bf16_matches_reference() {
    let path = checkpoint_path("RCI_CHECKPOINT_260K_BF16", "/tmp/stories260K-bf16.gguf");
    run_cases(&path, 5, 64, &STORIES260K_CASES);
}

const STORIES15M_CASES: [(&[u32], &[u32]); 2] = [
    (
        &[1],
        &[
            9038, 2501, 263, 931, 29892, 727, 471, 263, 2217, 7826, 4257, 365, 2354, 29889, 2296,
            18012,
        ],
    ),
    (
        &[1, 403, 407],
        &[
            262, 471, 22049, 297, 278, 14089, 29889, 940, 4446, 263, 4802, 5447, 322, 540, 5131,
            304,
        ],
    ),
];

#[test]
#[ignore = "requires RCI_CHECKPOINT_15M or /tmp/stories15M.gguf"]
fn stories15m_f32_matches_reference() {
    let path = checkpoint_path("RCI_CHECKPOINT_15M", "/tmp/stories15M.gguf");
    run_cases(&path, 6, 288, &STORIES15M_CASES);
}

#[test]
#[ignore = "requires RCI_CHECKPOINT_15M_Q8_0 or /tmp/stories15M-q8_0.gguf"]
fn stories15m_q8_0_matches_reference() {
    let path = checkpoint_path("RCI_CHECKPOINT_15M_Q8_0", "/tmp/stories15M-q8_0.gguf");
    let cases: [(&[u32], &[u32]); 2] = [
        STORIES15M_CASES[0],
        (
            &[1, 403, 407],
            &[
                262, 471, 22049, 297, 278, 14089, 411, 670, 16823, 29889, 940, 4446, 263, 4802,
                5447, 411,
            ],
        ),
    ];
    run_cases(&path, 6, 288, &cases);
}

#[test]
#[ignore = "requires RCI_CHECKPOINT_15M_Q4_0 or /tmp/stories15M-q4_0.gguf"]
fn stories15m_q4_0_matches_reference() {
    let path = checkpoint_path("RCI_CHECKPOINT_15M_Q4_0", "/tmp/stories15M-q4_0.gguf");
    let cases: [(&[u32], &[u32]); 2] = [
        STORIES15M_CASES[0],
        (
            &[1, 403, 407],
            &[
                277, 471, 1407, 9796, 29889, 940, 750, 263, 716, 3271, 322, 540, 5131, 304, 748,
                727,
            ],
        ),
    ];
    run_cases(&path, 6, 288, &cases);
}

#[test]
#[ignore = "requires RCI_CHECKPOINT_15M_F16 or /tmp/stories15M-f16.gguf"]
fn stories15m_f16_matches_reference() {
    let path = checkpoint_path("RCI_CHECKPOINT_15M_F16", "/tmp/stories15M-f16.gguf");
    run_cases(&path, 6, 288, &STORIES15M_CASES);
}

#[test]
#[ignore = "requires RCI_CHECKPOINT_15M_BF16 or /tmp/stories15M-bf16.gguf"]
fn stories15m_bf16_matches_reference() {
    // The longer prompt has a near-tie that BF16 accumulation order can flip
    // relative to the reference, so only the stable BOS-only continuation is
    // pinned here. The same file's F16/Q8_0/Q4_0 variants pin both cases.
    let path = checkpoint_path("RCI_CHECKPOINT_15M_BF16", "/tmp/stories15M-bf16.gguf");
    run_cases(&path, 6, 288, &STORIES15M_CASES[..1]);
}

fn run_batched_case(
    path: &str,
    block_count: usize,
    embedding: usize,
    prompt: &[u32],
    expected: &[u32],
) {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("cannot read {path}: {e}"));
    let mut reader = BufReader::new(std::io::Cursor::new(&bytes));
    let info = GgufInfo::read(&mut reader, &ParseLimits::default()).unwrap();
    let spec = LlamaSpec::from_gguf(&info).unwrap();
    assert_eq!(spec.metadata().dimensions().block_count, block_count);
    assert_eq!(spec.metadata().dimensions().embedding_length, embedding);
    let weights = spec.load_packed(&info, &bytes, BUDGET).unwrap();
    let rope = spec.rope_config().unwrap();
    let scale = 1. / (spec.metadata().head_dimension() as f32).sqrt();
    let batch = spec
        .batch_plan(rope, scale, prompt.len(), PlanLimits::default())
        .unwrap();
    let registry = KernelRegistry::new();
    let mut cache = KvCache::new(batch.cache_config().unwrap(), BUDGET).unwrap();
    let generated = greedy_generate_batched(
        &batch,
        &weights,
        &mut cache,
        &registry,
        prompt,
        GreedyOptions {
            max_steps: 16,
            stop: None,
            stop_sequences: &[],
            max_bytes: BUDGET,
        },
    )
    .unwrap();
    let texts = token_texts(&info);
    println!(
        "prompt={prompt:?} generated={generated:?} text={:?}",
        render(&generated, &texts)
    );
    assert_eq!(generated, expected);
    assert_eq!(cache.position(), prompt.len() + 16);
}

const STORIES15M_LONG_PROMPT: [u32; 24] = [
    1, 9038, 2501, 263, 931, 29892, 727, 471, 263, 2217, 7826, 4257, 365, 2354, 29889, 2296, 18012,
    304, 1708, 411, 902, 304, 952, 29889,
];

#[test]
#[ignore = "requires RCI_CHECKPOINT_15M or /tmp/stories15M.gguf"]
fn stories15m_f32_batched_matches_reference() {
    let path = checkpoint_path("RCI_CHECKPOINT_15M", "/tmp/stories15M.gguf");
    let expected = [
        3118, 2462, 29892, 1183, 1476, 263, 4802, 3800, 297, 902, 5716, 29889, 2296, 471, 1407,
        9796,
    ];
    run_batched_case(&path, 6, 288, &STORIES15M_LONG_PROMPT, &expected);
}

#[test]
#[ignore = "requires RCI_CHECKPOINT_15M or /tmp/stories15M.gguf"]
fn stories15m_f32_text_matches_reference() {
    let path = checkpoint_path("RCI_CHECKPOINT_15M", "/tmp/stories15M.gguf");
    let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("cannot read {path}: {e}"));
    let mut reader = BufReader::new(std::io::Cursor::new(&bytes));
    let info = GgufInfo::read(&mut reader, &ParseLimits::default()).unwrap();
    let spec = LlamaSpec::from_gguf(&info).unwrap();
    let weights = spec.load_packed(&info, &bytes, BUDGET).unwrap();
    let model = spec
        .model_plan(
            spec.rope_config().unwrap(),
            1. / (spec.metadata().head_dimension() as f32).sqrt(),
            PlanLimits::default(),
        )
        .unwrap();
    let registry = KernelRegistry::new();
    let tokenizer = spec.sentence_piece_tokenizer().unwrap();
    let mut cache = KvCache::new(model.cache_config().unwrap(), BUDGET).unwrap();
    let generated = generate_text(
        &model,
        &weights,
        &mut cache,
        &registry,
        &tokenizer,
        "Once upon a time",
        TextOptions {
            encode: EncodeOptions {
                add_bos: true,
                ..EncodeOptions::default()
            },
            decode: DecodeOptions::default(),
            generation: GreedyOptions {
                max_steps: 16,
                stop: None,
                stop_sequences: &[],
                max_bytes: BUDGET,
            },
            sampling: None,
            penalties: Default::default(),
            stop_strings: &[],
        },
    )
    .unwrap();
    assert_eq!(
        generated.tokens,
        [
            29892, 727, 471, 263, 2217, 7826, 4257, 365, 2354, 29889, 2296, 18012, 304, 1708, 5377,
            297,
        ]
    );
    assert_eq!(
        generated.text,
        ", there was a little girl named Lily. She loved to play outside in"
    );
}

#[test]
#[ignore = "requires RCI_CHECKPOINT_15M or /tmp/stories15M.gguf"]
fn stories15m_f32_tokenizer_matches_reference() {
    let path = checkpoint_path("RCI_CHECKPOINT_15M", "/tmp/stories15M.gguf");
    let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("cannot read {path}: {e}"));
    let mut reader = BufReader::new(std::io::Cursor::new(&bytes));
    let info = GgufInfo::read(&mut reader, &ParseLimits::default()).unwrap();
    let spec = LlamaSpec::from_gguf(&info).unwrap();
    let tokenizer = spec.sentence_piece_tokenizer().unwrap();
    let cases: [(&str, &[u32]); 6] = [
        ("Once upon a time", &[9038, 2501, 263, 931]),
        (
            "Once upon a time, there was a little girl named Lily.",
            &[
                9038, 2501, 263, 931, 29892, 727, 471, 263, 2217, 7826, 4257, 365, 2354, 29889,
            ],
        ),
        ("Hello world", &[15043, 3186]),
        (
            " The quick brown fox",
            &[29871, 450, 4996, 17354, 1701, 29916],
        ),
        (
            "2 + 2 = 4",
            &[29871, 29906, 718, 29871, 29906, 353, 29871, 29946],
        ),
        ("  leading and trailing  ", &[259, 8236, 322, 25053, 259]),
    ];
    for (text, expected) in cases {
        let ids: Vec<u32> = tokenizer
            .encode(text, EncodeOptions::default())
            .unwrap()
            .into_iter()
            .map(|id| id.0)
            .collect();
        assert_eq!(ids, expected, "{text:?}");
        let with_bos: Vec<u32> = tokenizer
            .encode(
                text,
                EncodeOptions {
                    add_bos: true,
                    ..EncodeOptions::default()
                },
            )
            .unwrap()
            .into_iter()
            .map(|id| id.0)
            .collect();
        let mut expected_with_bos = vec![1];
        expected_with_bos.extend_from_slice(expected);
        assert_eq!(with_bos, expected_with_bos, "{text:?} with BOS");
    }
}
