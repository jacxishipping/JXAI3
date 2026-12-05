//! Qualification against a real GGUF checkpoint.
//!
//! These tests are ignored by default because they need a checkpoint outside the
//! repository. Set `RCI_CHECKPOINT` to an FP32 `stories260K.gguf` file and run
//! `cargo test -p rci-model --test checkpoint -- --ignored --nocapture`.
//!
//! The pinned tokens were produced with llama.cpp build b13005 (Linux x64,
//! CPU-only, F32 KV cache, greedy temperature zero) and match exactly.

use std::io::BufReader;

use rci_gguf::{GgufInfo, MetadataValue, ParseLimits};
use rci_kernels::registry::KernelRegistry;
use rci_model::{GreedyOptions, LlamaSpec, greedy_generate};
use rci_runtime::{KvCache, PlanLimits};

const BUDGET: u64 = 64 * 1024 * 1024;

fn checkpoint_path() -> String {
    std::env::var("RCI_CHECKPOINT").unwrap_or_else(|_| "/tmp/stories260K.gguf".into())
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

#[test]
#[ignore = "requires RCI_CHECKPOINT or /tmp/stories260K.gguf"]
fn stories260k_f32_generates_deterministic_tokens() {
    let path = checkpoint_path();
    let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("cannot read {path}: {e}"));
    let mut reader = BufReader::new(std::io::Cursor::new(&bytes));
    let info = GgufInfo::read(&mut reader, &ParseLimits::default()).unwrap();
    let spec = LlamaSpec::from_gguf(&info).unwrap();
    assert_eq!(spec.metadata().dimensions().block_count, 5);
    assert_eq!(spec.metadata().dimensions().embedding_length, 64);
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

    let cases: [(&[u32], &[u32]); 3] = [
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
        assert_eq!(generated, expected);
        assert!(cache.position() as usize == prompt.len() + 16);
    }
}
