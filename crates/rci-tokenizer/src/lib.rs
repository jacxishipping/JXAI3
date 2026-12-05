//! Token-ID validation, tokenizer contracts, a synthetic UTF-8 byte fixture, a
//! reference SentencePiece-style BPE and a GPT-2-style byte-level BPE over
//! caller-supplied pieces. The byte fixture is not a checkpoint tokenizer; the
//! real BPE types do not normalize text. The GPT-2 BPE can optionally apply
//! reference-like GPT-2 or Llama-3 chunk boundaries before merging.

#![deny(unsafe_code)]

mod bpe;
mod spm;
pub use bpe::{ByteLevelPreTokenizer, Gpt2BpeTokenizer};
pub use spm::SentencePieceTokenizer;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TokenId(pub u32);

/// Explicit special IDs; None means unavailable. IDs need not be distinct.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SpecialTokens {
    pub bos: Option<TokenId>,
    pub eos: Option<TokenId>,
    pub unknown: Option<TokenId>,
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Vocabulary {
    size: u32,
    specials: SpecialTokens,
}
impl Vocabulary {
    pub fn new(size: u32, specials: SpecialTokens) -> Result<Self, TokenizerError> {
        if size == 0 {
            return Err(TokenizerError::EmptyVocabulary);
        }
        for id in [specials.bos, specials.eos, specials.unknown]
            .into_iter()
            .flatten()
        {
            if id.0 >= size {
                return Err(TokenizerError::InvalidToken { index: None, id });
            }
        }
        Ok(Self { size, specials })
    }
    pub fn size(&self) -> u32 {
        self.size
    }
    pub fn specials(&self) -> SpecialTokens {
        self.specials
    }
    /// Validation occurs before a backend uses IDs for embedding lookup.
    pub fn validate(&self, tokens: &[TokenId], max_tokens: usize) -> Result<(), TokenizerError> {
        if tokens.len() > max_tokens {
            return Err(TokenizerError::TokenLimit {
                required: tokens.len(),
                limit: max_tokens,
            });
        }
        for (index, &id) in tokens.iter().enumerate() {
            if id.0 >= self.size {
                return Err(TokenizerError::InvalidToken {
                    index: Some(index),
                    id,
                });
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy)]
pub struct EncodeOptions {
    pub add_bos: bool,
    pub add_eos: bool,
    pub max_tokens: usize,
}
impl Default for EncodeOptions {
    fn default() -> Self {
        Self {
            add_bos: false,
            add_eos: false,
            max_tokens: 4096,
        }
    }
}
#[derive(Debug, Clone, Copy)]
pub struct DecodeOptions {
    pub skip_special_tokens: bool,
    pub max_tokens: usize,
    pub max_bytes: usize,
}
impl Default for DecodeOptions {
    fn default() -> Self {
        Self {
            skip_special_tokens: false,
            max_tokens: 4096,
            max_bytes: 1024 * 1024,
        }
    }
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TokenizerError {
    EmptyVocabulary,
    InvalidToken { index: Option<usize>, id: TokenId },
    MissingSpecial(&'static str),
    TokenLimit { required: usize, limit: usize },
    ByteLimit { required: usize, limit: usize },
    SpecialNotDecodable(TokenId),
    InvalidUtf8,
    ArithmeticOverflow,
    AllocationFailed,
    MissingScores,
    MissingMerges,
    UnsupportedModel(String),
    DuplicateToken(String),
    ScoreLengthMismatch { expected: usize, actual: usize },
    TokenTypeLengthMismatch { expected: usize, actual: usize },
    NonFiniteScore(usize),
    InvalidTokenType { index: usize, kind: i32 },
    InvalidByteToken(usize),
    EmptyToken(usize),
    UnencodableCharacter(char),
    InvalidMerge(usize),
    DuplicateMerge(usize),
    MergePieceMissing { index: usize, piece: String },
    MissingPiece(String),
    UnmappedPiece { index: usize, character: char },
}
impl std::fmt::Display for TokenizerError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::EmptyVocabulary => write!(f, "vocabulary must be nonempty"),
            Self::InvalidToken { index, id } => {
                write!(f, "token {} at {index:?} is outside vocabulary", id.0)
            }
            Self::MissingSpecial(name) => write!(f, "requested {name} token is unavailable"),
            Self::TokenLimit { required, limit } => {
                write!(f, "{required} tokens exceed limit {limit}")
            }
            Self::ByteLimit { required, limit } => {
                write!(f, "{required} decoded bytes exceed limit {limit}")
            }
            Self::SpecialNotDecodable(id) => {
                write!(f, "special token {} has no text representation", id.0)
            }
            Self::InvalidUtf8 => write!(f, "decoded token bytes are not UTF-8"),
            Self::ArithmeticOverflow => write!(f, "tokenizer size overflow"),
            Self::AllocationFailed => write!(f, "cannot allocate tokenizer output"),
            Self::MissingScores => write!(f, "tokenizer scores are required"),
            Self::MissingMerges => write!(f, "tokenizer merges are required"),
            Self::UnsupportedModel(model) => {
                write!(f, "unsupported tokenizer model {model:?}")
            }
            Self::DuplicateToken(piece) => write!(f, "duplicate token piece {piece:?}"),
            Self::ScoreLengthMismatch { expected, actual } => {
                write!(f, "tokenizer has {actual} scores but {expected} pieces")
            }
            Self::TokenTypeLengthMismatch { expected, actual } => write!(
                f,
                "tokenizer has {actual} token types but {expected} pieces"
            ),
            Self::NonFiniteScore(index) => {
                write!(f, "tokenizer score at index {index} is not finite")
            }
            Self::InvalidTokenType { index, kind } => {
                write!(f, "tokenizer type {kind} at index {index} is invalid")
            }
            Self::InvalidByteToken(index) => {
                write!(f, "byte token at index {index} has no <0xXX> form")
            }
            Self::EmptyToken(index) => write!(f, "token piece at index {index} is empty"),
            Self::UnencodableCharacter(ch) => {
                write!(f, "character {ch:?} has no token or byte fallback")
            }
            Self::InvalidMerge(index) => {
                write!(f, "merge at index {index} is not a `<left> <right>` pair")
            }
            Self::DuplicateMerge(index) => {
                write!(f, "merge at index {index} duplicates an earlier pair")
            }
            Self::MergePieceMissing { index, piece } => {
                write!(
                    f,
                    "merge at index {index} references missing piece {piece:?}"
                )
            }
            Self::MissingPiece(piece) => write!(f, "text produced missing piece {piece:?}"),
            Self::UnmappedPiece { index, character } => write!(
                f,
                "token {index} contains byte-mapping character {character:?} outside the map"
            ),
        }
    }
}
impl std::error::Error for TokenizerError {}

/// Tokenizers declare immutable vocabulary/special IDs and explicit insertion,
/// skipping and output limits. Implementations must reject invalid IDs and
/// over-budget outputs, and document normalization and tokenizer provenance.
/// A backend's own internal allocations are not bounded by this interface alone.
pub trait Tokenizer: Send + Sync {
    fn vocabulary(&self) -> &Vocabulary;
    fn encode(&self, text: &str, options: EncodeOptions) -> Result<Vec<TokenId>, TokenizerError>;
    fn decode(&self, tokens: &[TokenId], options: DecodeOptions) -> Result<String, TokenizerError>;
}

/// Synthetic, normalization-free UTF-8 byte vocabulary: IDs 0..=255 are bytes,
/// 256 is BOS and 257 is EOS. These IDs have no model/checkpoint compatibility.
///
/// ```
/// use rci_tokenizer::{ByteTokenizer, Tokenizer, EncodeOptions, DecodeOptions};
/// let tokenizer = ByteTokenizer::default();
/// let ids = tokenizer.encode("hello 🌍", EncodeOptions::default())?;
/// assert_eq!(tokenizer.decode(&ids, DecodeOptions::default())?, "hello 🌍");
/// # Ok::<(), rci_tokenizer::TokenizerError>(())
/// ```
#[derive(Debug, Clone)]
pub struct ByteTokenizer {
    vocabulary: Vocabulary,
}
impl Default for ByteTokenizer {
    fn default() -> Self {
        Self {
            vocabulary: Vocabulary::new(
                258,
                SpecialTokens {
                    bos: Some(TokenId(256)),
                    eos: Some(TokenId(257)),
                    unknown: None,
                },
            )
            .expect("byte vocabulary"),
        }
    }
}
impl Tokenizer for ByteTokenizer {
    fn vocabulary(&self) -> &Vocabulary {
        &self.vocabulary
    }
    fn encode(&self, text: &str, options: EncodeOptions) -> Result<Vec<TokenId>, TokenizerError> {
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
        ids.try_reserve_exact(count)
            .map_err(|_| TokenizerError::AllocationFailed)?;
        if options.add_bos {
            ids.push(
                self.vocabulary
                    .specials
                    .bos
                    .ok_or(TokenizerError::MissingSpecial("BOS"))?,
            );
        }
        ids.extend(text.bytes().map(|b| TokenId(u32::from(b))));
        if options.add_eos {
            ids.push(
                self.vocabulary
                    .specials
                    .eos
                    .ok_or(TokenizerError::MissingSpecial("EOS"))?,
            );
        }
        Ok(ids)
    }
    fn decode(&self, tokens: &[TokenId], options: DecodeOptions) -> Result<String, TokenizerError> {
        self.vocabulary.validate(tokens, options.max_tokens)?;
        let mut count = 0usize;
        for &id in tokens {
            if id.0 >= 256 {
                if !options.skip_special_tokens {
                    return Err(TokenizerError::SpecialNotDecodable(id));
                }
            } else {
                count = count
                    .checked_add(1)
                    .ok_or(TokenizerError::ArithmeticOverflow)?;
            }
        }
        if count > options.max_bytes {
            return Err(TokenizerError::ByteLimit {
                required: count,
                limit: options.max_bytes,
            });
        }
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(count)
            .map_err(|_| TokenizerError::AllocationFailed)?;
        bytes.extend(tokens.iter().filter(|id| id.0 < 256).map(|id| id.0 as u8));
        String::from_utf8(bytes).map_err(|_| TokenizerError::InvalidUtf8)
    }
}
