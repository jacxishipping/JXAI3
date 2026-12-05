//! Llama-family GGUF metadata and tensor-map validation.
//!
//! Validation proves that the required hyperparameters are present and the
//! complete expected tensor set has the documented GGUF dimensions and a
//! recognized storage type. Optional loading either decodes every validated range
//! into owning FP32 storage or borrows packed quantized matrices while decoding
//! only normalization vectors. Neither path builds a graph or enables inference.

use crate::weights::{WeightError, decode_tensor, packed_matrix};
use crate::{DecoderDimensions, ModelError, ModelMetadata};
use rci_gguf::{GgufInfo, MetadataValue, TensorInfo, TensorType};
use rci_quant::QuantizedMatrix;
use rci_runtime::{RopeConfig, RopeLayout};
use rci_tensor::OwnedTensor;
use rci_tokenizer::{
    ByteLevelPreTokenizer, Gpt2BpeTokenizer, SentencePieceTokenizer, SpecialTokens, TokenId,
    TokenizerError, Vocabulary,
};
use std::collections::BTreeMap;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LlamaError {
    MissingMetadata(&'static str),
    UnexpectedMetadataType {
        key: &'static str,
        found: &'static str,
    },
    UnsupportedArchitecture(String),
    InvalidEpsilon,
    InvalidRopeMetadata(&'static str),
    UnsupportedRopeScaling(String),
    NegativeMetadata(&'static str),
    ValueOutOfRange(&'static str),
    EmptyVocabulary,
    InvalidTokenElementType(u32),
    InvalidArrayElementType {
        key: &'static str,
        found: u32,
    },
    UnexpectedArrayElement {
        key: &'static str,
        found: &'static str,
    },
    TokenizerLengthMismatch {
        key: &'static str,
        expected: usize,
        actual: usize,
    },
    Model(ModelError),
    MissingTensor(String),
    UnexpectedTensor(String),
    DimensionMismatch {
        name: String,
        expected: Vec<u64>,
        actual: Vec<u64>,
    },
    UnsupportedTensorType {
        name: String,
        tensor_type: TensorType,
    },
    TensorCountOverflow,
}
impl std::fmt::Display for LlamaError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::MissingMetadata(key) => write!(f, "missing required GGUF metadata {key:?}"),
            Self::UnexpectedMetadataType { key, found } => {
                write!(f, "GGUF metadata {key:?} has unexpected type {found}")
            }
            Self::UnsupportedArchitecture(name) => {
                write!(f, "unsupported GGUF architecture {name:?}; expected llama")
            }
            Self::InvalidEpsilon => {
                write!(f, "RMSNorm epsilon must be finite and positive")
            }
            Self::InvalidRopeMetadata(reason) => {
                write!(f, "invalid Llama RoPE metadata: {reason}")
            }
            Self::UnsupportedRopeScaling(kind) => {
                write!(f, "unsupported Llama RoPE scaling type {kind:?}")
            }
            Self::NegativeMetadata(key) => write!(f, "GGUF metadata {key:?} must be nonnegative"),
            Self::ValueOutOfRange(key) => write!(f, "GGUF metadata {key:?} is out of range"),
            Self::EmptyVocabulary => write!(f, "tokenizer vocabulary must be nonempty"),
            Self::InvalidArrayElementType { key, found } => {
                write!(
                    f,
                    "GGUF metadata {key:?} has invalid array element type {found}"
                )
            }
            Self::UnexpectedArrayElement { key, found } => {
                write!(
                    f,
                    "GGUF metadata {key:?} has unexpected array element type {found}"
                )
            }
            Self::TokenizerLengthMismatch {
                key,
                expected,
                actual,
            } => write!(
                f,
                "GGUF metadata {key:?} has {actual} entries but the token vocabulary has {expected}"
            ),
            Self::InvalidTokenElementType(tag) => {
                write!(
                    f,
                    "tokenizer tokens array uses non-string element type {tag}"
                )
            }
            Self::Model(e) => write!(f, "llama metadata: {e}"),
            Self::MissingTensor(name) => write!(f, "missing required GGUF tensor {name:?}"),
            Self::UnexpectedTensor(name) => write!(
                f,
                "GGUF tensor {name:?} is not part of the validated llama mapping"
            ),
            Self::DimensionMismatch {
                name,
                expected,
                actual,
            } => write!(
                f,
                "GGUF tensor {name:?} has dimensions {actual:?}; expected {expected:?}"
            ),
            Self::UnsupportedTensorType { name, tensor_type } => write!(
                f,
                "GGUF tensor {name:?} type {tensor_type:?} is not supported"
            ),
            Self::TensorCountOverflow => write!(f, "tensor count exceeds u32"),
        }
    }
}
impl std::error::Error for LlamaError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Model(e) => Some(e),
            _ => None,
        }
    }
}
impl From<ModelError> for LlamaError {
    fn from(e: ModelError) -> Self {
        Self::Model(e)
    }
}

/// Optional rotary-position fields derived from `llama.rope.*` metadata.
///
/// Absent fields use the conventional Llama defaults: full head width, base
/// 10000 and unit position scale. Layout is not stored in GGUF here; the
/// metadata-derived configuration uses consecutive-pair (interleaved) pairing,
/// matching llama.cpp's `LLAMA_ROPE_TYPE_NORM` for GGUF Llama checkpoints.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LlamaRopeSpec {
    rotary_width: usize,
    base: f32,
    scaling: LlamaRopeScaling,
}
/// RoPE scaling represented by checkpoint metadata.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LlamaRopeScaling {
    /// No position scaling.
    None,
    /// Positions are divided by `factor`.
    Linear { factor: f32 },
    /// YaRN frequency interpolation with an optional attention amplitude.
    Yarn {
        original_context: u32,
        beta_fast: f32,
        beta_slow: f32,
        attention_factor: Option<f32>,
    },
    /// Dynamic-NTK base adjustment from the original context to the model
    /// context length.
    DynamicNtk { original_context: u32 },
}
impl LlamaRopeSpec {
    pub fn rotary_width(&self) -> usize {
        self.rotary_width
    }
    pub fn base(&self) -> f32 {
        self.base
    }
    /// Linear position divisor, or one when another scaling mode applies.
    pub fn position_scale(&self) -> f32 {
        match self.scaling {
            LlamaRopeScaling::Linear { factor } => factor,
            _ => 1.0,
        }
    }
    pub fn scaling(&self) -> LlamaRopeScaling {
        self.scaling
    }
}

/// Tokenizer arrays copied from GGUF metadata.
///
/// This is a data-preserving boundary, not a tokenizer: no normalization,
/// merge algorithm or byte fallback is implied. Optional arrays are `None` when
/// the corresponding metadata key is absent.
#[derive(Debug, Clone, PartialEq)]
pub struct GgufTokenizerMetadata {
    pub model: Option<String>,
    pub pre: Option<String>,
    pub tokens: Vec<String>,
    pub scores: Option<Vec<f32>>,
    pub token_types: Option<Vec<i32>>,
    pub merges: Option<Vec<String>>,
}

/// Fully validated Llama tensor map. Weight bytes are not decoded here.
#[derive(Debug, Clone)]
pub struct LlamaSpec {
    metadata: ModelMetadata,
    tokenizer: GgufTokenizerMetadata,
    rms_epsilon: f32,
    rope: LlamaRopeSpec,
    tied_output: bool,
}
impl LlamaSpec {
    /// Parse and validate metadata and the entire tensor directory. Unknown
    /// tensors (including optional bias variants) are rejected rather than
    /// silently ignored, because no execution adapter handles them yet.
    pub fn from_gguf(info: &GgufInfo) -> Result<Self, LlamaError> {
        let architecture = string_value(&info.metadata, "general.architecture")?;
        if architecture != "llama" {
            return Err(LlamaError::UnsupportedArchitecture(architecture));
        }
        let attention_heads = usize_value(&info.metadata, "llama.attention.head_count")?;
        // Older GGUF files omit head_count_kv for multi-head attention; the
        // GGUF convention is to default it to the query head count.
        let kv_heads = match optional_u64(&info.metadata, "llama.attention.head_count_kv")? {
            Some(value) => usize::try_from(value)
                .map_err(|_| LlamaError::ValueOutOfRange("llama.attention.head_count_kv"))?,
            None => attention_heads,
        };
        let dimensions = DecoderDimensions {
            context_length: usize_value(&info.metadata, "llama.context_length")?,
            embedding_length: usize_value(&info.metadata, "llama.embedding_length")?,
            feed_forward_length: usize_value(&info.metadata, "llama.feed_forward_length")?,
            block_count: usize_value(&info.metadata, "llama.block_count")?,
            attention_heads,
            kv_heads,
        };
        let vocabulary = vocabulary(&info.metadata)?;
        let metadata = ModelMetadata::new("llama", dimensions, vocabulary)?;
        let rms_epsilon = f32_value(&info.metadata, "llama.attention.layer_norm_rms_epsilon")?;
        if !rms_epsilon.is_finite() || rms_epsilon <= 0. {
            return Err(LlamaError::InvalidEpsilon);
        }
        let head_dimension = metadata.head_dimension();
        let rotary_width = match optional_u64(&info.metadata, "llama.rope.dimension_count")? {
            Some(value) => usize::try_from(value)
                .map_err(|_| LlamaError::ValueOutOfRange("llama.rope.dimension_count"))?,
            None => head_dimension,
        };
        if rotary_width == 0 || rotary_width % 2 != 0 || rotary_width > head_dimension {
            return Err(LlamaError::InvalidRopeMetadata(
                "rotary width must be positive, even and no larger than the head width",
            ));
        }
        let base = optional_f32(&info.metadata, "llama.rope.freq_base")?.unwrap_or(10_000.);
        if !base.is_finite() || base <= 1. {
            return Err(LlamaError::InvalidRopeMetadata(
                "frequency base must be finite and greater than one",
            ));
        }
        let scaling = match optional_string(&info.metadata, "llama.rope.scaling.type")? {
            None | Some("none") => LlamaRopeScaling::None,
            Some("linear") => {
                let factor = optional_f32(&info.metadata, "llama.rope.scaling.factor")?.ok_or(
                    LlamaError::InvalidRopeMetadata("linear rope scaling requires a factor"),
                )?;
                if !factor.is_finite() || factor <= 0. {
                    return Err(LlamaError::InvalidRopeMetadata(
                        "rope scaling factor must be finite and positive",
                    ));
                }
                LlamaRopeScaling::Linear { factor }
            }
            Some("yarn") => {
                let original =
                    optional_u64(&info.metadata, "llama.rope.scaling.original_context_length")?
                        .ok_or(LlamaError::InvalidRopeMetadata(
                            "YaRN rope scaling requires an original context length",
                        ))?;
                let original_context = u32::try_from(original).map_err(|_| {
                    LlamaError::ValueOutOfRange("llama.rope.scaling.original_context_length")
                })?;
                let beta_fast = optional_f32(&info.metadata, "llama.rope.scaling.yarn_beta_fast")?
                    .unwrap_or(32.0);
                let beta_slow = optional_f32(&info.metadata, "llama.rope.scaling.yarn_beta_slow")?
                    .unwrap_or(1.0);
                let attention_factor =
                    optional_f32(&info.metadata, "llama.rope.scaling.attn_factor")?;
                if original_context == 0
                    || !beta_fast.is_finite()
                    || !beta_slow.is_finite()
                    || beta_fast <= beta_slow
                    || beta_slow <= 0.0
                    || attention_factor.is_some_and(|factor| !factor.is_finite() || factor <= 0.0)
                {
                    return Err(LlamaError::InvalidRopeMetadata(
                        "invalid YaRN rope scaling parameters",
                    ));
                }
                LlamaRopeScaling::Yarn {
                    original_context,
                    beta_fast,
                    beta_slow,
                    attention_factor,
                }
            }
            Some("dynamic_ntk") => {
                let original =
                    optional_u64(&info.metadata, "llama.rope.scaling.original_context_length")?
                        .ok_or(LlamaError::InvalidRopeMetadata(
                            "dynamic-NTK rope scaling requires an original context length",
                        ))?;
                let original_context = u32::try_from(original).map_err(|_| {
                    LlamaError::ValueOutOfRange("llama.rope.scaling.original_context_length")
                })?;
                if original_context == 0 {
                    return Err(LlamaError::InvalidRopeMetadata(
                        "dynamic-NTK original context length must be positive",
                    ));
                }
                LlamaRopeScaling::DynamicNtk { original_context }
            }
            Some(other) => return Err(LlamaError::UnsupportedRopeScaling(other.into())),
        };
        let tokenizer = tokenizer_metadata(&info.metadata)?;
        let mut spec = Self {
            metadata,
            tokenizer,
            rms_epsilon,
            rope: LlamaRopeSpec {
                rotary_width,
                base,
                scaling,
            },
            tied_output: false,
        };
        spec.tied_output = spec.validate_tensors(&info.tensors)?;
        Ok(spec)
    }
    pub fn metadata(&self) -> &ModelMetadata {
        &self.metadata
    }
    /// Tokenizer arrays preserved from GGUF metadata.
    pub fn tokenizer_metadata(&self) -> &GgufTokenizerMetadata {
        &self.tokenizer
    }
    /// Build a SentencePiece-style BPE tokenizer from preserved GGUF arrays.
    ///
    /// Scores are required. `tokenizer.ggml.model`, when present, must be
    /// `"llama"` or `"spm"`. No normalization or model-family pre-tokenization
    /// regex is applied, and token types are used only to classify special and
    /// byte tokens. The dummy prefix is enabled.
    pub fn sentence_piece_tokenizer(&self) -> Result<SentencePieceTokenizer, TokenizerError> {
        self.sentence_piece_tokenizer_with_prefix(true)
    }
    /// Same as [`Self::sentence_piece_tokenizer`] with an explicit dummy prefix.
    pub fn sentence_piece_tokenizer_with_prefix(
        &self,
        add_dummy_prefix: bool,
    ) -> Result<SentencePieceTokenizer, TokenizerError> {
        if let Some(model) = self.tokenizer.model.as_deref() {
            if model != "llama" && model != "spm" {
                return Err(TokenizerError::UnsupportedModel(model.into()));
            }
        }
        let scores = self
            .tokenizer
            .scores
            .clone()
            .ok_or(TokenizerError::MissingScores)?;
        SentencePieceTokenizer::new(
            self.tokenizer.tokens.clone(),
            scores,
            self.tokenizer.token_types.clone(),
            self.metadata.vocabulary().specials(),
            add_dummy_prefix,
        )
    }
    /// Build a GPT-2-style byte-level BPE tokenizer from preserved GGUF arrays.
    ///
    /// Merges are required. `tokenizer.ggml.model`, when present, must be
    /// `"gpt2"`. Pre-tokenization chunking is explicit because GGUF does not
    /// carry a portable model-family regex key.
    pub fn gpt2_tokenizer(
        &self,
        pre_tokenizer: ByteLevelPreTokenizer,
    ) -> Result<Gpt2BpeTokenizer, TokenizerError> {
        if let Some(model) = self.tokenizer.model.as_deref() {
            if model != "gpt2" {
                return Err(TokenizerError::UnsupportedModel(model.into()));
            }
        }
        let merges = self
            .tokenizer
            .merges
            .clone()
            .ok_or(TokenizerError::MissingMerges)?;
        Gpt2BpeTokenizer::with_pre_tokenizer(
            self.tokenizer.tokens.clone(),
            merges,
            self.tokenizer.token_types.clone(),
            self.metadata.vocabulary().specials(),
            pre_tokenizer,
        )
    }
    pub fn rms_epsilon(&self) -> f32 {
        self.rms_epsilon
    }
    /// Rotary settings parsed from `llama.rope.*`, with conventional defaults.
    pub fn rope_spec(&self) -> LlamaRopeSpec {
        self.rope
    }
    /// Metadata-derived RoPE configuration using the GGUF Llama layout.
    ///
    /// `llama` GGUF files store Q/K with the permutation expected by
    /// consecutive-pair (interleaved) rotation, matching llama.cpp's
    /// `LLAMA_ROPE_TYPE_NORM`. Use [`Self::rope_config_with_layout`] for a
    /// checkpoint that stores unpermuted split-half weights; GGUF does not carry
    /// a portable layout key.
    pub fn rope_config(&self) -> Result<RopeConfig, LlamaError> {
        self.rope_config_with_layout(RopeLayout::Interleaved)
    }
    /// Metadata-derived RoPE configuration with an explicit channel layout.
    ///
    /// Layout is not inferred from checkpoint metadata. The resulting context
    /// length is the model context length and is validated against it.
    pub fn rope_config_with_layout(&self, layout: RopeLayout) -> Result<RopeConfig, LlamaError> {
        let context = u32::try_from(self.metadata.dimensions().context_length)
            .map_err(|_| LlamaError::ValueOutOfRange("llama.context_length"))?;
        let config = match self.rope.scaling {
            LlamaRopeScaling::None => {
                RopeConfig::new(self.rope.rotary_width, self.rope.base, 1.0, context, layout)
            }
            LlamaRopeScaling::Linear { factor } => RopeConfig::new(
                self.rope.rotary_width,
                self.rope.base,
                factor,
                context,
                layout,
            ),
            LlamaRopeScaling::Yarn {
                original_context,
                beta_fast,
                beta_slow,
                attention_factor,
            } => RopeConfig::yarn(
                self.rope.rotary_width,
                self.rope.base,
                original_context,
                context,
                beta_fast,
                beta_slow,
                layout,
            )
            .and_then(|config| match attention_factor {
                Some(amplitude) => RopeConfig::with_frequency_scales(
                    self.rope.rotary_width,
                    self.rope.base,
                    1.0,
                    context,
                    layout,
                    config.frequency_scales(),
                    amplitude,
                ),
                None => Ok(config),
            }),
            LlamaRopeScaling::DynamicNtk { original_context } => RopeConfig::dynamic_ntk(
                self.rope.rotary_width,
                self.rope.base,
                original_context,
                context,
                layout,
            ),
        };
        config.map_err(|_| LlamaError::InvalidRopeMetadata("rotary configuration is invalid"))
    }
    /// True when `output.weight` is absent and the token embedding supplies the
    /// untied output projection.
    pub fn tied_output(&self) -> bool {
        self.tied_output
    }
    /// Required tensor count for this layer/vocabulary configuration.
    pub fn required_tensor_count(&self) -> Result<usize, LlamaError> {
        required_tensor_count(self.metadata.dimensions().block_count, self.tied_output)
    }
    fn validate_tensors(&self, tensors: &[TensorInfo]) -> Result<bool, LlamaError> {
        let d = self.metadata.dimensions();
        let embedding = d.embedding_length as u64;
        let feed_forward = d.feed_forward_length as u64;
        let vocabulary = u64::from(self.metadata.vocabulary().size());
        let head_dimension = embedding / d.attention_heads as u64;
        let query_width = head_dimension * d.attention_heads as u64;
        let kv_width = head_dimension * d.kv_heads as u64;
        let mut expected: BTreeMap<String, Vec<u64>> = BTreeMap::new();
        expected.insert("token_embd.weight".into(), vec![embedding, vocabulary]);
        expected.insert("output_norm.weight".into(), vec![embedding]);
        for layer in 0..d.block_count {
            let prefix = format!("blk.{layer}.");
            expected.insert(format!("{prefix}attn_norm.weight"), vec![embedding]);
            expected.insert(
                format!("{prefix}attn_q.weight"),
                vec![embedding, query_width],
            );
            expected.insert(format!("{prefix}attn_k.weight"), vec![embedding, kv_width]);
            expected.insert(format!("{prefix}attn_v.weight"), vec![embedding, kv_width]);
            expected.insert(
                format!("{prefix}attn_output.weight"),
                vec![query_width, embedding],
            );
            expected.insert(format!("{prefix}ffn_norm.weight"), vec![embedding]);
            expected.insert(
                format!("{prefix}ffn_gate.weight"),
                vec![embedding, feed_forward],
            );
            expected.insert(
                format!("{prefix}ffn_up.weight"),
                vec![embedding, feed_forward],
            );
            expected.insert(
                format!("{prefix}ffn_down.weight"),
                vec![feed_forward, embedding],
            );
        }
        let tied_output = !tensors.iter().any(|t| t.name == "output.weight");
        if !tied_output {
            expected.insert("output.weight".into(), vec![embedding, vocabulary]);
        }
        let mut observed = BTreeMap::new();
        for tensor in tensors {
            if observed.insert(tensor.name.as_str(), tensor).is_some() {
                return Err(LlamaError::UnexpectedTensor(tensor.name.clone()));
            }
        }
        for (name, dimensions) in &expected {
            let tensor = observed
                .get(name.as_str())
                .ok_or_else(|| LlamaError::MissingTensor(name.clone()))?;
            if tensor.dimensions != *dimensions {
                return Err(LlamaError::DimensionMismatch {
                    name: name.clone(),
                    expected: dimensions.clone(),
                    actual: tensor.dimensions.clone(),
                });
            }
            if !supported_type(tensor.tensor_type) {
                return Err(LlamaError::UnsupportedTensorType {
                    name: name.clone(),
                    tensor_type: tensor.tensor_type,
                });
            }
        }
        for name in observed.keys() {
            if !expected.contains_key(*name) {
                return Err(LlamaError::UnexpectedTensor((*name).into()));
            }
        }
        if expected.len() != required_tensor_count(d.block_count, tied_output)? {
            return Err(LlamaError::TensorCountOverflow);
        }
        Ok(tied_output)
    }
}

fn required_tensor_count(block_count: usize, tied_output: bool) -> Result<usize, LlamaError> {
    block_count
        .checked_mul(9)
        .and_then(|n| n.checked_add(2))
        .and_then(|n| n.checked_add(usize::from(!tied_output)))
        .ok_or(LlamaError::TensorCountOverflow)
}

fn supported_type(tensor_type: TensorType) -> bool {
    matches!(
        tensor_type,
        TensorType::F32
            | TensorType::F16
            | TensorType::BF16
            | TensorType::Q4_0
            | TensorType::Q4_1
            | TensorType::Q5_0
            | TensorType::Q5_1
            | TensorType::Q8_0
    )
}

fn tag_name(value: &MetadataValue) -> &'static str {
    match value {
        MetadataValue::U8(_) => "uint8",
        MetadataValue::I8(_) => "int8",
        MetadataValue::U16(_) => "uint16",
        MetadataValue::I16(_) => "int16",
        MetadataValue::U32(_) => "uint32",
        MetadataValue::I32(_) => "int32",
        MetadataValue::F32Bits(_) => "float32",
        MetadataValue::Bool(_) => "bool",
        MetadataValue::String(_) => "string",
        MetadataValue::Array { .. } => "array",
        MetadataValue::U64(_) => "uint64",
        MetadataValue::I64(_) => "int64",
        MetadataValue::F64Bits(_) => "float64",
    }
}
fn string_value(
    metadata: &BTreeMap<String, MetadataValue>,
    key: &'static str,
) -> Result<String, LlamaError> {
    match metadata.get(key) {
        Some(MetadataValue::String(value)) => Ok(value.clone()),
        Some(other) => Err(LlamaError::UnexpectedMetadataType {
            key,
            found: tag_name(other),
        }),
        None => Err(LlamaError::MissingMetadata(key)),
    }
}
fn u64_value(
    metadata: &BTreeMap<String, MetadataValue>,
    key: &'static str,
) -> Result<u64, LlamaError> {
    let value = match metadata.get(key) {
        Some(MetadataValue::U32(n)) => u64::from(*n),
        Some(MetadataValue::U64(n)) => *n,
        Some(MetadataValue::I32(n)) => {
            u64::try_from(*n).map_err(|_| LlamaError::NegativeMetadata(key))?
        }
        Some(MetadataValue::I64(n)) => {
            u64::try_from(*n).map_err(|_| LlamaError::NegativeMetadata(key))?
        }
        Some(other) => {
            return Err(LlamaError::UnexpectedMetadataType {
                key,
                found: tag_name(other),
            });
        }
        None => return Err(LlamaError::MissingMetadata(key)),
    };
    Ok(value)
}
fn usize_value(
    metadata: &BTreeMap<String, MetadataValue>,
    key: &'static str,
) -> Result<usize, LlamaError> {
    usize::try_from(u64_value(metadata, key)?).map_err(|_| LlamaError::ValueOutOfRange(key))
}
fn f32_value(
    metadata: &BTreeMap<String, MetadataValue>,
    key: &'static str,
) -> Result<f32, LlamaError> {
    match metadata.get(key) {
        Some(MetadataValue::F32Bits(bits)) => Ok(f32::from_bits(*bits)),
        Some(MetadataValue::F64Bits(bits)) => Ok(f64::from_bits(*bits) as f32),
        Some(other) => Err(LlamaError::UnexpectedMetadataType {
            key,
            found: tag_name(other),
        }),
        None => Err(LlamaError::MissingMetadata(key)),
    }
}
fn optional_u64(
    metadata: &BTreeMap<String, MetadataValue>,
    key: &'static str,
) -> Result<Option<u64>, LlamaError> {
    match metadata.get(key) {
        None => Ok(None),
        Some(MetadataValue::U32(n)) => Ok(Some(u64::from(*n))),
        Some(MetadataValue::U64(n)) => Ok(Some(*n)),
        Some(MetadataValue::I32(n)) => u64::try_from(*n)
            .map(Some)
            .map_err(|_| LlamaError::NegativeMetadata(key)),
        Some(MetadataValue::I64(n)) => u64::try_from(*n)
            .map(Some)
            .map_err(|_| LlamaError::NegativeMetadata(key)),
        Some(other) => Err(LlamaError::UnexpectedMetadataType {
            key,
            found: tag_name(other),
        }),
    }
}
fn tokenizer_metadata(
    metadata: &BTreeMap<String, MetadataValue>,
) -> Result<GgufTokenizerMetadata, LlamaError> {
    let model = optional_string(metadata, "tokenizer.ggml.model")?.map(str::to_owned);
    let pre = optional_string(metadata, "tokenizer.ggml.pre")?.map(str::to_owned);
    let tokens = string_array(metadata, "tokenizer.ggml.tokens")?;
    let scores = optional_f32_array(metadata, "tokenizer.ggml.scores")?;
    let token_types = optional_i32_array(metadata, "tokenizer.ggml.token_type")?;
    let merges = optional_string_array(metadata, "tokenizer.ggml.merges")?;
    if let Some(scores) = &scores {
        if scores.len() != tokens.len() {
            return Err(LlamaError::TokenizerLengthMismatch {
                key: "tokenizer.ggml.scores",
                expected: tokens.len(),
                actual: scores.len(),
            });
        }
    }
    if let Some(token_types) = &token_types {
        if token_types.len() != tokens.len() {
            return Err(LlamaError::TokenizerLengthMismatch {
                key: "tokenizer.ggml.token_type",
                expected: tokens.len(),
                actual: token_types.len(),
            });
        }
    }
    Ok(GgufTokenizerMetadata {
        model,
        pre,
        tokens,
        scores,
        token_types,
        merges,
    })
}

fn string_array(
    metadata: &BTreeMap<String, MetadataValue>,
    key: &'static str,
) -> Result<Vec<String>, LlamaError> {
    let values = match metadata.get(key) {
        None => return Err(LlamaError::MissingMetadata(key)),
        Some(MetadataValue::Array {
            element_type,
            values,
        }) => {
            if *element_type != 8 {
                return Err(LlamaError::InvalidArrayElementType {
                    key,
                    found: *element_type,
                });
            }
            values
        }
        Some(other) => {
            return Err(LlamaError::UnexpectedMetadataType {
                key,
                found: tag_name(other),
            });
        }
    };
    let mut out = Vec::new();
    out.try_reserve_exact(values.len())
        .map_err(|_| LlamaError::ValueOutOfRange(key))?;
    for value in values {
        match value {
            MetadataValue::String(value) => out.push(value.clone()),
            other => {
                return Err(LlamaError::UnexpectedArrayElement {
                    key,
                    found: tag_name(other),
                });
            }
        }
    }
    Ok(out)
}
fn optional_string_array(
    metadata: &BTreeMap<String, MetadataValue>,
    key: &'static str,
) -> Result<Option<Vec<String>>, LlamaError> {
    if metadata.contains_key(key) {
        string_array(metadata, key).map(Some)
    } else {
        Ok(None)
    }
}
fn optional_f32_array(
    metadata: &BTreeMap<String, MetadataValue>,
    key: &'static str,
) -> Result<Option<Vec<f32>>, LlamaError> {
    let values = match metadata.get(key) {
        None => return Ok(None),
        Some(MetadataValue::Array {
            element_type,
            values,
        }) => {
            if *element_type != 6 {
                return Err(LlamaError::InvalidArrayElementType {
                    key,
                    found: *element_type,
                });
            }
            values
        }
        Some(other) => {
            return Err(LlamaError::UnexpectedMetadataType {
                key,
                found: tag_name(other),
            });
        }
    };
    let mut out = Vec::new();
    out.try_reserve_exact(values.len())
        .map_err(|_| LlamaError::ValueOutOfRange(key))?;
    for value in values {
        match value {
            MetadataValue::F32Bits(bits) => out.push(f32::from_bits(*bits)),
            other => {
                return Err(LlamaError::UnexpectedArrayElement {
                    key,
                    found: tag_name(other),
                });
            }
        }
    }
    Ok(Some(out))
}
fn optional_i32_array(
    metadata: &BTreeMap<String, MetadataValue>,
    key: &'static str,
) -> Result<Option<Vec<i32>>, LlamaError> {
    let values = match metadata.get(key) {
        None => return Ok(None),
        Some(MetadataValue::Array {
            element_type,
            values,
        }) => {
            if *element_type != 5 {
                return Err(LlamaError::InvalidArrayElementType {
                    key,
                    found: *element_type,
                });
            }
            values
        }
        Some(other) => {
            return Err(LlamaError::UnexpectedMetadataType {
                key,
                found: tag_name(other),
            });
        }
    };
    let mut out = Vec::new();
    out.try_reserve_exact(values.len())
        .map_err(|_| LlamaError::ValueOutOfRange(key))?;
    for value in values {
        match value {
            MetadataValue::I32(value) => out.push(*value),
            other => {
                return Err(LlamaError::UnexpectedArrayElement {
                    key,
                    found: tag_name(other),
                });
            }
        }
    }
    Ok(Some(out))
}

fn optional_f32(
    metadata: &BTreeMap<String, MetadataValue>,
    key: &'static str,
) -> Result<Option<f32>, LlamaError> {
    match metadata.get(key) {
        None => Ok(None),
        Some(MetadataValue::F32Bits(bits)) => Ok(Some(f32::from_bits(*bits))),
        Some(MetadataValue::F64Bits(bits)) => Ok(Some(f64::from_bits(*bits) as f32)),
        Some(other) => Err(LlamaError::UnexpectedMetadataType {
            key,
            found: tag_name(other),
        }),
    }
}
fn optional_string<'a>(
    metadata: &'a BTreeMap<String, MetadataValue>,
    key: &'static str,
) -> Result<Option<&'a str>, LlamaError> {
    match metadata.get(key) {
        None => Ok(None),
        Some(MetadataValue::String(value)) => Ok(Some(value.as_str())),
        Some(other) => Err(LlamaError::UnexpectedMetadataType {
            key,
            found: tag_name(other),
        }),
    }
}
fn vocabulary(metadata: &BTreeMap<String, MetadataValue>) -> Result<Vocabulary, LlamaError> {
    let tokens = match metadata.get("tokenizer.ggml.tokens") {
        Some(MetadataValue::Array {
            element_type,
            values,
        }) => {
            if *element_type != 8 {
                return Err(LlamaError::InvalidTokenElementType(*element_type));
            }
            values
        }
        Some(other) => {
            return Err(LlamaError::UnexpectedMetadataType {
                key: "tokenizer.ggml.tokens",
                found: tag_name(other),
            });
        }
        None => return Err(LlamaError::MissingMetadata("tokenizer.ggml.tokens")),
    };
    if tokens.is_empty() {
        return Err(LlamaError::EmptyVocabulary);
    }
    let size = u32::try_from(tokens.len()).map_err(|_| LlamaError::TensorCountOverflow)?;
    let bos = optional_token(metadata, "tokenizer.ggml.bos_token_id")?;
    let eos = optional_token(metadata, "tokenizer.ggml.eos_token_id")?;
    let unknown = optional_token(metadata, "tokenizer.ggml.unknown_token_id")?;
    Vocabulary::new(size, SpecialTokens { bos, eos, unknown })
        .map_err(|e| LlamaError::Model(ModelError::Tokenizer(e)))
}
fn optional_token(
    metadata: &BTreeMap<String, MetadataValue>,
    key: &'static str,
) -> Result<Option<TokenId>, LlamaError> {
    match metadata.get(key) {
        None => Ok(None),
        Some(MetadataValue::U32(id)) => Ok(Some(TokenId(*id))),
        Some(other) => Err(LlamaError::UnexpectedMetadataType {
            key,
            found: tag_name(other),
        }),
    }
}

/// Owning FP32 weights for one validated Llama layer.
#[derive(Debug)]
pub struct LlamaLayerWeights {
    attn_norm: OwnedTensor<f32>,
    attn_q: OwnedTensor<f32>,
    attn_k: OwnedTensor<f32>,
    attn_v: OwnedTensor<f32>,
    attn_output: OwnedTensor<f32>,
    ffn_norm: OwnedTensor<f32>,
    ffn_gate: OwnedTensor<f32>,
    ffn_up: OwnedTensor<f32>,
    ffn_down: OwnedTensor<f32>,
}
impl LlamaLayerWeights {
    pub fn attn_norm(&self) -> &OwnedTensor<f32> {
        &self.attn_norm
    }
    pub fn attn_q(&self) -> &OwnedTensor<f32> {
        &self.attn_q
    }
    pub fn attn_k(&self) -> &OwnedTensor<f32> {
        &self.attn_k
    }
    pub fn attn_v(&self) -> &OwnedTensor<f32> {
        &self.attn_v
    }
    pub fn attn_output(&self) -> &OwnedTensor<f32> {
        &self.attn_output
    }
    pub fn ffn_norm(&self) -> &OwnedTensor<f32> {
        &self.ffn_norm
    }
    pub fn ffn_gate(&self) -> &OwnedTensor<f32> {
        &self.ffn_gate
    }
    pub fn ffn_up(&self) -> &OwnedTensor<f32> {
        &self.ffn_up
    }
    pub fn ffn_down(&self) -> &OwnedTensor<f32> {
        &self.ffn_down
    }
}

/// Owning FP32 weights decoded from a validated Llama tensor map. This is a
/// loading result, not an execution session.
#[derive(Debug)]
pub struct LlamaWeights {
    token_embedding: OwnedTensor<f32>,
    output_norm: OwnedTensor<f32>,
    output: Option<OwnedTensor<f32>>,
    layers: Vec<LlamaLayerWeights>,
    retained_bytes: u64,
}
impl LlamaWeights {
    /// Token matrix in row-major `[vocabulary, embedding]` order.
    pub fn token_embedding(&self) -> &OwnedTensor<f32> {
        &self.token_embedding
    }
    pub fn output_norm(&self) -> &OwnedTensor<f32> {
        &self.output_norm
    }
    /// Untied `output.weight`, absent when the output projection is tied.
    pub fn output_weight(&self) -> Option<&OwnedTensor<f32>> {
        self.output.as_ref()
    }
    /// Explicit output projection when untied, otherwise the token matrix.
    pub fn output_projection(&self) -> &OwnedTensor<f32> {
        self.output.as_ref().unwrap_or(&self.token_embedding)
    }
    pub fn layers(&self) -> &[LlamaLayerWeights] {
        &self.layers
    }
    pub fn layer(&self, index: usize) -> Option<&LlamaLayerWeights> {
        self.layers.get(index)
    }
    /// Sum of retained tensor capacities, including allocator slack.
    pub fn retained_bytes(&self) -> u64 {
        self.retained_bytes
    }
}
impl LlamaSpec {
    /// Decode every tensor in this validated map from `storage` (file bytes from
    /// offset zero) into owning row-major FP32 weights. The aggregate retained
    /// capacity never exceeds `max_bytes`.
    pub fn load_weights(
        &self,
        info: &GgufInfo,
        storage: &[u8],
        max_bytes: u64,
    ) -> Result<LlamaWeights, WeightError> {
        let mut retained = 0u64;
        let token_embedding =
            load_one(info, storage, "token_embd.weight", max_bytes, &mut retained)?;
        let output_norm = load_one(
            info,
            storage,
            "output_norm.weight",
            max_bytes,
            &mut retained,
        )?;
        let output = match self.tied_output {
            true => None,
            false => Some(load_one(
                info,
                storage,
                "output.weight",
                max_bytes,
                &mut retained,
            )?),
        };
        let mut layers = Vec::new();
        layers
            .try_reserve_exact(self.metadata.dimensions().block_count)
            .map_err(|_| WeightError::AllocationFailed)?;
        for index in 0..self.metadata.dimensions().block_count {
            let prefix = format!("blk.{index}.");
            layers.push(LlamaLayerWeights {
                attn_norm: load_one(
                    info,
                    storage,
                    &format!("{prefix}attn_norm.weight"),
                    max_bytes,
                    &mut retained,
                )?,
                attn_q: load_one(
                    info,
                    storage,
                    &format!("{prefix}attn_q.weight"),
                    max_bytes,
                    &mut retained,
                )?,
                attn_k: load_one(
                    info,
                    storage,
                    &format!("{prefix}attn_k.weight"),
                    max_bytes,
                    &mut retained,
                )?,
                attn_v: load_one(
                    info,
                    storage,
                    &format!("{prefix}attn_v.weight"),
                    max_bytes,
                    &mut retained,
                )?,
                attn_output: load_one(
                    info,
                    storage,
                    &format!("{prefix}attn_output.weight"),
                    max_bytes,
                    &mut retained,
                )?,
                ffn_norm: load_one(
                    info,
                    storage,
                    &format!("{prefix}ffn_norm.weight"),
                    max_bytes,
                    &mut retained,
                )?,
                ffn_gate: load_one(
                    info,
                    storage,
                    &format!("{prefix}ffn_gate.weight"),
                    max_bytes,
                    &mut retained,
                )?,
                ffn_up: load_one(
                    info,
                    storage,
                    &format!("{prefix}ffn_up.weight"),
                    max_bytes,
                    &mut retained,
                )?,
                ffn_down: load_one(
                    info,
                    storage,
                    &format!("{prefix}ffn_down.weight"),
                    max_bytes,
                    &mut retained,
                )?,
            });
        }
        Ok(LlamaWeights {
            token_embedding,
            output_norm,
            output,
            layers,
            retained_bytes: retained,
        })
    }
}

fn load_one(
    info: &GgufInfo,
    storage: &[u8],
    name: &str,
    max_bytes: u64,
    retained: &mut u64,
) -> Result<OwnedTensor<f32>, WeightError> {
    let remaining = max_bytes.saturating_sub(*retained);
    let tensor = decode_tensor(info, storage, name, remaining)?;
    *retained = retained
        .checked_add(tensor.allocation_bytes())
        .ok_or(WeightError::ArithmeticOverflow)?;
    Ok(tensor)
}

/// Borrowed packed weights for one validated Llama layer. Projection matrices
/// stay in their Q4_0/Q4_1/Q5_0/Q5_1/Q8_0 encoding; only normalization vectors are decoded.
#[derive(Debug)]
pub struct PackedLlamaLayer<'a> {
    attn_norm: OwnedTensor<f32>,
    attn_q: QuantizedMatrix<'a>,
    attn_k: QuantizedMatrix<'a>,
    attn_v: QuantizedMatrix<'a>,
    attn_output: QuantizedMatrix<'a>,
    ffn_norm: OwnedTensor<f32>,
    ffn_gate: QuantizedMatrix<'a>,
    ffn_up: QuantizedMatrix<'a>,
    ffn_down: QuantizedMatrix<'a>,
}
impl<'a> PackedLlamaLayer<'a> {
    pub fn attn_norm(&self) -> &OwnedTensor<f32> {
        &self.attn_norm
    }
    pub fn attn_q(&self) -> &QuantizedMatrix<'a> {
        &self.attn_q
    }
    pub fn attn_k(&self) -> &QuantizedMatrix<'a> {
        &self.attn_k
    }
    pub fn attn_v(&self) -> &QuantizedMatrix<'a> {
        &self.attn_v
    }
    pub fn attn_output(&self) -> &QuantizedMatrix<'a> {
        &self.attn_output
    }
    pub fn ffn_norm(&self) -> &OwnedTensor<f32> {
        &self.ffn_norm
    }
    pub fn ffn_gate(&self) -> &QuantizedMatrix<'a> {
        &self.ffn_gate
    }
    pub fn ffn_up(&self) -> &QuantizedMatrix<'a> {
        &self.ffn_up
    }
    pub fn ffn_down(&self) -> &QuantizedMatrix<'a> {
        &self.ffn_down
    }
    /// Sum of borrowed packed byte ranges for this layer.
    pub fn packed_bytes(&self) -> u64 {
        [
            &self.attn_q,
            &self.attn_k,
            &self.attn_v,
            &self.attn_output,
            &self.ffn_gate,
            &self.ffn_up,
            &self.ffn_down,
        ]
        .into_iter()
        .map(|matrix| matrix.bytes().len() as u64)
        .sum()
    }
}

/// Borrowed packed Llama weights. Matrices remain encoded and reference the
/// supplied storage; only norm vectors allocate FP32 storage.
#[derive(Debug)]
pub struct PackedLlamaWeights<'a> {
    token_embedding: QuantizedMatrix<'a>,
    output_norm: OwnedTensor<f32>,
    output: Option<QuantizedMatrix<'a>>,
    layers: Vec<PackedLlamaLayer<'a>>,
    retained_bytes: u64,
    packed_bytes: u64,
}
impl<'a> PackedLlamaWeights<'a> {
    /// Token matrix with `rows = vocabulary`, `cols = embedding`.
    pub fn token_embedding(&self) -> &QuantizedMatrix<'a> {
        &self.token_embedding
    }
    pub fn output_norm(&self) -> &OwnedTensor<f32> {
        &self.output_norm
    }
    pub fn output_weight(&self) -> Option<QuantizedMatrix<'a>> {
        self.output
    }
    /// Explicit packed output projection when untied, otherwise the token matrix.
    pub fn output_projection(&self) -> QuantizedMatrix<'a> {
        self.output.unwrap_or(self.token_embedding)
    }
    pub fn layers(&self) -> &[PackedLlamaLayer<'a>] {
        &self.layers
    }
    pub fn layer(&self, index: usize) -> Option<&PackedLlamaLayer<'a>> {
        self.layers.get(index)
    }
    /// FP32 bytes retained for decoded normalization vectors.
    pub fn retained_bytes(&self) -> u64 {
        self.retained_bytes
    }
    /// Encoded matrix bytes borrowed from the caller's storage.
    pub fn packed_bytes(&self) -> u64 {
        self.packed_bytes
    }
}
impl LlamaSpec {
    /// Borrow every quantized projection from `storage` and decode only the
    /// rank-one normalization vectors. `max_scalar_bytes` bounds retained FP32
    /// numerator storage; packed matrices add no allocation. Matrices may be
    /// F32, F16 or BF16 (accepted as unquantized fallbacks, including
    /// non-block-aligned row widths) or Q4_0/Q4_1/Q5_0/Q5_1/Q8_0.
    pub fn load_packed<'a>(
        &self,
        info: &GgufInfo,
        storage: &'a [u8],
        max_scalar_bytes: u64,
    ) -> Result<PackedLlamaWeights<'a>, WeightError> {
        let mut retained = 0u64;
        let token_embedding = packed_matrix(info, storage, "token_embd.weight")?;
        let output_norm = load_one(
            info,
            storage,
            "output_norm.weight",
            max_scalar_bytes,
            &mut retained,
        )?;
        let output = match self.tied_output {
            true => None,
            false => Some(packed_matrix(info, storage, "output.weight")?),
        };
        let mut layers = Vec::new();
        layers
            .try_reserve_exact(self.metadata.dimensions().block_count)
            .map_err(|_| WeightError::AllocationFailed)?;
        for index in 0..self.metadata.dimensions().block_count {
            let prefix = format!("blk.{index}.");
            let attn_norm = load_one(
                info,
                storage,
                &format!("{prefix}attn_norm.weight"),
                max_scalar_bytes,
                &mut retained,
            )?;
            let attn_q = packed_matrix(info, storage, &format!("{prefix}attn_q.weight"))?;
            let attn_k = packed_matrix(info, storage, &format!("{prefix}attn_k.weight"))?;
            let attn_v = packed_matrix(info, storage, &format!("{prefix}attn_v.weight"))?;
            let attn_output = packed_matrix(info, storage, &format!("{prefix}attn_output.weight"))?;
            let ffn_norm = load_one(
                info,
                storage,
                &format!("{prefix}ffn_norm.weight"),
                max_scalar_bytes,
                &mut retained,
            )?;
            let ffn_gate = packed_matrix(info, storage, &format!("{prefix}ffn_gate.weight"))?;
            let ffn_up = packed_matrix(info, storage, &format!("{prefix}ffn_up.weight"))?;
            let ffn_down = packed_matrix(info, storage, &format!("{prefix}ffn_down.weight"))?;
            layers.push(PackedLlamaLayer {
                attn_norm,
                attn_q,
                attn_k,
                attn_v,
                attn_output,
                ffn_norm,
                ffn_gate,
                ffn_up,
                ffn_down,
            });
        }
        let packed_bytes = token_embedding.bytes().len() as u64
            + output
                .as_ref()
                .map_or(0, |matrix| matrix.bytes().len() as u64)
            + layers
                .iter()
                .map(PackedLlamaLayer::packed_bytes)
                .sum::<u64>();
        Ok(PackedLlamaWeights {
            token_embedding,
            output_norm,
            output,
            layers,
            retained_bytes: retained,
            packed_bytes,
        })
    }
}
