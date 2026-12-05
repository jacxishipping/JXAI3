//! Caller-supplied tokenizer adapter around incremental generation.
//!
//! The model does not embed a BPE/SentencePiece implementation. This module
//! validates that the tokenizer's vocabulary size matches the plan, encodes the
//! prompt, runs greedy or sampled generation, and decodes only generated IDs.

use crate::{
    GenerationError, GreedyOptions, LlamaDecoder, LlamaModelPlan, PackedLlamaWeights,
    PenaltyOptions, Sampler, SamplingOptions, greedy_generate, greedy_token, sample_generate,
    stop_reached,
};
use rci_kernels::registry::KernelRegistry;
use rci_runtime::KvCacheAccess;
use rci_tokenizer::{DecodeOptions, EncodeOptions, TokenId, Tokenizer, TokenizerError};

/// Failure while adapting text to token IDs or back.
#[derive(Debug)]
pub enum TextGenerationError {
    Tokenizer(TokenizerError),
    Generation(GenerationError),
    VocabularyMismatch { model: usize, tokenizer: usize },
}
impl std::fmt::Display for TextGenerationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Tokenizer(e) => write!(f, "text tokenizer: {e}"),
            Self::Generation(e) => write!(f, "text generation: {e}"),
            Self::VocabularyMismatch { model, tokenizer } => write!(
                f,
                "tokenizer vocabulary size {tokenizer} does not match model vocabulary size {model}"
            ),
        }
    }
}
impl std::error::Error for TextGenerationError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Tokenizer(e) => Some(e),
            Self::Generation(e) => Some(e),
            Self::VocabularyMismatch { .. } => None,
        }
    }
}
impl From<TokenizerError> for TextGenerationError {
    fn from(e: TokenizerError) -> Self {
        Self::Tokenizer(e)
    }
}
impl From<GenerationError> for TextGenerationError {
    fn from(e: GenerationError) -> Self {
        Self::Generation(e)
    }
}

/// Encoding, decoding and generation bounds for text generation.
#[derive(Debug, Clone, Copy)]
pub struct TextOptions<'a> {
    pub encode: EncodeOptions,
    pub decode: DecodeOptions,
    pub generation: GreedyOptions<'a>,
    /// Sampled selection; `None` uses greedy argmax.
    pub sampling: Option<SamplingOptions>,
    /// Applied only when `sampling` is present.
    pub penalties: PenaltyOptions,
    /// Stop when decoded generated text contains any of these strings. Empty
    /// entries are ignored. Matching requires a successful incremental decode;
    /// the returned text is truncated before the marker but tokens are unchanged.
    pub stop_strings: &'a [&'a str],
}

/// Generated token IDs and their decoded text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GeneratedText {
    pub tokens: Vec<u32>,
    pub text: String,
}

/// Encode `prompt`, incrementally prefill it and generate text.
///
/// The tokenizer must report exactly the plan's vocabulary size; matching size
/// alone does not prove checkpoint or ID-mapping compatibility. The prompt is
/// appended at the current cache cursor. When [`GreedyOptions::stop`] is `None`,
/// the tokenizer's EOS ID, when available, is used as the stop token. Generated
/// IDs are decoded as returned, so callers normally enable
/// `skip_special_tokens` when EOS can appear in the output.
pub fn generate_text(
    model: &LlamaModelPlan,
    weights: &PackedLlamaWeights<'_>,
    cache: &mut dyn KvCacheAccess,
    registry: &KernelRegistry,
    tokenizer: &dyn Tokenizer,
    prompt: &str,
    options: TextOptions<'_>,
) -> Result<GeneratedText, TextGenerationError> {
    let tokenizer_size = tokenizer.vocabulary().size() as usize;
    if tokenizer_size != model.vocabulary_size() {
        return Err(TextGenerationError::VocabularyMismatch {
            model: model.vocabulary_size(),
            tokenizer: tokenizer_size,
        });
    }
    let prompt_ids = tokenizer.encode(prompt, options.encode)?;
    let prompt: Vec<u32> = prompt_ids.iter().map(|TokenId(id)| *id).collect();
    let mut generation = options.generation;
    if generation.stop.is_none() {
        generation.stop = tokenizer.vocabulary().specials().eos.map(|TokenId(id)| id);
    }
    let stop_strings: Vec<&str> = options
        .stop_strings
        .iter()
        .copied()
        .filter(|stop| !stop.is_empty())
        .collect();
    let mut sampler = match options.sampling {
        Some(sampling) => {
            let mut sampler = Sampler::new(sampling)?;
            sampler.set_penalties(options.penalties)?;
            Some(sampler)
        }
        None => None,
    };
    if stop_strings.is_empty() {
        let generated = if let Some(sampler) = sampler.as_mut() {
            sample_generate(
                model, weights, cache, registry, &prompt, generation, sampler,
            )?
        } else {
            greedy_generate(model, weights, cache, registry, &prompt, generation)?
        };
        let ids: Vec<TokenId> = generated.iter().copied().map(TokenId).collect();
        let text = tokenizer.decode(&ids, options.decode)?;
        return Ok(GeneratedText {
            tokens: generated,
            text,
        });
    }

    if let Some(sampler) = sampler.as_mut() {
        sampler.observe_all(&prompt);
    }
    let mut decoder = LlamaDecoder::new(model, weights, cache, registry, generation.max_bytes)?;
    let mut logits = decoder
        .prefill(&prompt)?
        .ok_or(GenerationError::EmptyPrompt)?;
    let mut generated = Vec::with_capacity(generation.max_steps.min(1024));
    let mut stopped_text = None;
    for _ in 0..generation.max_steps {
        let token = if let Some(sampler) = sampler.as_mut() {
            let token = sampler.sample(&logits)?;
            sampler.observe(token);
            token
        } else {
            greedy_token(&logits)?
        };
        generated.push(token);
        let ids: Vec<TokenId> = generated.iter().copied().map(TokenId).collect();
        match tokenizer.decode(&ids, options.decode) {
            Ok(decoded) => {
                if let Some(position) = stop_strings
                    .iter()
                    .filter_map(|stop| decoded.find(stop))
                    .min()
                {
                    stopped_text = Some(decoded[..position].to_owned());
                    break;
                }
            }
            Err(TokenizerError::InvalidUtf8) => {}
            Err(error) => return Err(error.into()),
        }
        if stop_reached(&generated, generation) {
            break;
        }
        logits = decoder.step(token)?;
    }
    let text = if let Some(text) = stopped_text {
        text
    } else {
        let ids: Vec<TokenId> = generated.iter().copied().map(TokenId).collect();
        tokenizer.decode(&ids, options.decode)?
    };
    Ok(GeneratedText {
        tokens: generated,
        text,
    })
}
