//! Validated decoder metadata, bounded tensor decoding and checked Llama plans.
//! This is not an architecture compatibility claim; it can decode validated
//! GGUF tensor ranges, build per-layer and full-model plans over borrowed packed
//! projections, and run greedy single-token decode over a persistent KV cache.

#![deny(unsafe_code)]

mod generate;
mod llama;
mod plan;
mod schedule;
mod text;
mod weights;
pub use generate::{
    BatchPrefillError, BatchPrefillOptions, GenerationError, GreedyOptions, LlamaBatchPlanCache,
    LlamaDecoder, PenaltyOptions, Sampler, SamplingOptions, greedy_decode, greedy_generate,
    greedy_generate_batched, greedy_token, prefill, prefill_batch, sample_decode, sample_generate,
    sample_generate_batched, stop_reached,
};
pub use llama::{
    GgufTokenizerMetadata, LlamaError, LlamaLayerWeights, LlamaRopeScaling, LlamaRopeSpec,
    LlamaSpec, LlamaWeights, PackedLlamaLayer, PackedLlamaWeights,
};
pub use plan::{LlamaBatchPlan, LlamaFfnPlan, LlamaLayerError, LlamaLayerPlan, LlamaModelPlan};
pub use schedule::{MultiSequenceScheduler, SequenceCacheKind, SequenceOptions, SequenceSelection};
pub use text::{GeneratedText, TextGenerationError, TextOptions, generate_text};
pub use weights::{WeightError, decode_tensor, packed_matrix};

use rci_tokenizer::{TokenId, TokenizerError, Vocabulary};

/// Untrusted caller configuration; validate through ModelMetadata::new.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecoderDimensions {
    pub context_length: usize,
    pub embedding_length: usize,
    pub feed_forward_length: usize,
    pub block_count: usize,
    pub attention_heads: usize,
    pub kv_heads: usize,
}
#[derive(Debug, Clone)]
pub struct ModelMetadata {
    architecture: String,
    dimensions: DecoderDimensions,
    vocabulary: Vocabulary,
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelError {
    InvalidArchitecture,
    InvalidDimensions(&'static str),
    ArithmeticOverflow,
    Tokenizer(TokenizerError),
    UnsupportedArchitecture,
}
impl std::fmt::Display for ModelError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidArchitecture => write!(
                f,
                "architecture identifier must contain 1..=64 lowercase ASCII letters, digits or underscores"
            ),
            Self::InvalidDimensions(reason) => write!(f, "invalid decoder dimensions: {reason}"),
            Self::ArithmeticOverflow => write!(f, "decoder derived dimension overflow"),
            Self::Tokenizer(e) => write!(f, "model tokens: {e}"),
            Self::UnsupportedArchitecture => {
                write!(f, "no executable model architecture is implemented")
            }
        }
    }
}
impl std::error::Error for ModelError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        if let Self::Tokenizer(e) = self {
            Some(e)
        } else {
            None
        }
    }
}
impl ModelMetadata {
    /// Validates a conventional decoder dimension contract, not architecture
    /// compatibility. Architectures with different head layouts need adapters.
    pub fn new(
        architecture: &str,
        dimensions: DecoderDimensions,
        vocabulary: Vocabulary,
    ) -> Result<Self, ModelError> {
        if architecture.is_empty()
            || architecture.len() > 64
            || !architecture
                .bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
        {
            return Err(ModelError::InvalidArchitecture);
        }
        let d = dimensions;
        if [
            d.context_length,
            d.embedding_length,
            d.feed_forward_length,
            d.block_count,
            d.attention_heads,
            d.kv_heads,
        ]
        .contains(&0)
        {
            return Err(ModelError::InvalidDimensions("dimensions must be positive"));
        }
        if d.embedding_length % d.attention_heads != 0 {
            return Err(ModelError::InvalidDimensions(
                "embedding length must be divisible by attention heads",
            ));
        }
        if d.kv_heads > d.attention_heads || d.attention_heads % d.kv_heads != 0 {
            return Err(ModelError::InvalidDimensions(
                "KV heads must divide attention heads",
            ));
        }
        // Check basic embedding/projection and per-layer KV element counts.
        // These are representability checks, not a complete memory estimate.
        for (a, b) in [
            (d.embedding_length, vocabulary.size() as usize),
            (d.embedding_length, d.feed_forward_length),
            (d.embedding_length, d.embedding_length),
            (d.context_length, d.kv_heads),
        ] {
            a.checked_mul(b).ok_or(ModelError::ArithmeticOverflow)?;
        }
        d.context_length
            .checked_mul(d.kv_heads)
            .and_then(|n| n.checked_mul(d.embedding_length / d.attention_heads))
            .and_then(|n| n.checked_mul(2))
            .ok_or(ModelError::ArithmeticOverflow)?;
        Ok(Self {
            architecture: architecture.into(),
            dimensions,
            vocabulary,
        })
    }
    pub fn architecture(&self) -> &str {
        &self.architecture
    }
    pub fn dimensions(&self) -> DecoderDimensions {
        self.dimensions
    }
    pub fn vocabulary(&self) -> &Vocabulary {
        &self.vocabulary
    }
    pub fn head_dimension(&self) -> usize {
        self.dimensions.embedding_length / self.dimensions.attention_heads
    }
    pub fn kv_embedding_length(&self) -> usize {
        self.head_dimension() * self.dimensions.kv_heads
    }
    /// Input IDs must fit both the vocabulary and this model's context. Empty
    /// sequences are valid at this boundary; execution may impose further rules.
    pub fn validate_tokens(&self, tokens: &[TokenId]) -> Result<(), ModelError> {
        self.vocabulary
            .validate(tokens, self.dimensions.context_length)
            .map_err(ModelError::Tokenizer)
    }
}

/// Empty built-in execution registry. Valid metadata and recognized-looking
/// names do not enable inference. Future entries require a validated complete
/// tensor mapping and reference-tested execution implementation.
#[derive(Debug, Default)]
pub struct ArchitectureRegistry;
impl ArchitectureRegistry {
    pub fn supported_architectures(&self) -> &[&str] {
        &[]
    }
    pub fn require_execution_support(&self, _metadata: &ModelMetadata) -> Result<(), ModelError> {
        Err(ModelError::UnsupportedArchitecture)
    }
}
