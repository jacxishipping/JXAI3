//! Reference SentencePiece-style BPE over caller-supplied pieces and scores.
//!
//! This implements the score-ranked adjacent-merge algorithm with optional
//! dummy-prefix whitespace handling and `<0xXX>` byte fallback. It does not
//! normalize text or apply model-family pre-tokenization regexes. Callers must
//! supply a vocabulary whose pieces and scores match the checkpoint.

use crate::{
    DecodeOptions, EncodeOptions, SpecialTokens, TokenId, Tokenizer, TokenizerError, Vocabulary,
};
use std::collections::HashMap;

const SPACE: char = '\u{2581}';
const CONTROL: i32 = 3;
const USER_DEFINED: i32 = 4;
const UNUSED: i32 = 5;
const BYTE: i32 = 6;

#[derive(Debug, Clone)]
struct Symbol {
    text: String,
    id: TokenId,
    mergeable: bool,
}

/// SentencePiece-style BPE tokenizer with explicit pieces, scores and specials.
///
/// Scores rank candidate merges: the adjacent pair whose concatenation has the
/// highest finite score is merged first. Ties choose the leftmost pair. Byte
/// fallback uses tokens named exactly `<0xXX>`, marked type 6 when token types
/// are supplied. Decoding turns one leading dummy space back into nothing.
#[derive(Debug, Clone)]
pub struct SentencePieceTokenizer {
    vocabulary: Vocabulary,
    pieces: Vec<String>,
    scores: Vec<f32>,
    token_types: Option<Vec<i32>>,
    token_to_id: HashMap<String, TokenId>,
    byte_for_byte: [Option<TokenId>; 256],
    byte_values: Vec<Option<u8>>,
    add_dummy_prefix: bool,
}
impl SentencePieceTokenizer {
    /// Build a tokenizer from pieces, matching scores and optional token types.
    ///
    /// Piece order defines IDs. Duplicate pieces, score/type length mismatches,
    /// non-finite scores and invalid type values fail explicitly.
    pub fn new(
        pieces: Vec<String>,
        scores: Vec<f32>,
        token_types: Option<Vec<i32>>,
        specials: SpecialTokens,
        add_dummy_prefix: bool,
    ) -> Result<Self, TokenizerError> {
        if pieces.is_empty() {
            return Err(TokenizerError::EmptyVocabulary);
        }
        let size = u32::try_from(pieces.len()).map_err(|_| TokenizerError::ArithmeticOverflow)?;
        if scores.len() != pieces.len() {
            return Err(TokenizerError::ScoreLengthMismatch {
                expected: pieces.len(),
                actual: scores.len(),
            });
        }
        for (index, score) in scores.iter().enumerate() {
            if !score.is_finite() {
                return Err(TokenizerError::NonFiniteScore(index));
            }
        }
        if let Some(types) = &token_types {
            if types.len() != pieces.len() {
                return Err(TokenizerError::TokenTypeLengthMismatch {
                    expected: pieces.len(),
                    actual: types.len(),
                });
            }
            for (index, kind) in types.iter().enumerate() {
                if !(0..=BYTE).contains(kind) {
                    return Err(TokenizerError::InvalidTokenType { index, kind: *kind });
                }
            }
        }
        let vocabulary = Vocabulary::new(size, specials)?;
        let mut token_to_id = HashMap::new();
        token_to_id
            .try_reserve(pieces.len())
            .map_err(|_| TokenizerError::AllocationFailed)?;
        for (index, piece) in pieces.iter().enumerate() {
            if piece.is_empty() {
                return Err(TokenizerError::EmptyToken(index));
            }
            let id = TokenId(index as u32);
            if token_to_id.insert(piece.clone(), id).is_some() {
                return Err(TokenizerError::DuplicateToken(piece.clone()));
            }
        }
        let mut byte_for_byte = [None; 256];
        let mut byte_values = vec![None; pieces.len()];
        for (index, piece) in pieces.iter().enumerate() {
            match parse_byte_piece(piece) {
                Some(byte) => {
                    let declared_byte = token_types
                        .as_ref()
                        .is_some_and(|types| types[index] == BYTE);
                    if token_types.is_none() || declared_byte {
                        byte_for_byte[usize::from(byte)].get_or_insert(TokenId(index as u32));
                        byte_values[index] = Some(byte);
                    }
                }
                None => {
                    if token_types
                        .as_ref()
                        .is_some_and(|types| types[index] == BYTE)
                    {
                        return Err(TokenizerError::InvalidByteToken(index));
                    }
                }
            }
        }
        Ok(Self {
            vocabulary,
            pieces,
            scores,
            token_types,
            token_to_id,
            byte_for_byte,
            byte_values,
            add_dummy_prefix,
        })
    }
    pub fn add_dummy_prefix(&self) -> bool {
        self.add_dummy_prefix
    }
    fn is_special(&self, id: TokenId) -> bool {
        if let Some(types) = &self.token_types {
            return matches!(types[id.0 as usize], CONTROL | USER_DEFINED | UNUSED | 2);
        }
        let specials = self.vocabulary.specials();
        specials.bos == Some(id) || specials.eos == Some(id) || specials.unknown == Some(id)
    }
    fn is_mergeable(&self, id: TokenId) -> bool {
        if let Some(types) = &self.token_types {
            return types[id.0 as usize] == 1;
        }
        self.byte_values[id.0 as usize].is_none() && !self.is_special(id)
    }
    fn fallback(&self, character: char) -> Result<Vec<Symbol>, TokenizerError> {
        let bytes = character.to_string().into_bytes();
        let mut symbols = Vec::new();
        symbols
            .try_reserve_exact(bytes.len())
            .map_err(|_| TokenizerError::AllocationFailed)?;
        let mut all_available = true;
        for byte in &bytes {
            match self.byte_for_byte[usize::from(*byte)] {
                Some(id) => symbols.push(Symbol {
                    text: String::new(),
                    id,
                    mergeable: false,
                }),
                None => all_available = false,
            }
        }
        if all_available {
            return Ok(symbols);
        }
        if let Some(unknown) = self.vocabulary.specials().unknown {
            return Ok(vec![Symbol {
                text: String::new(),
                id: unknown,
                mergeable: false,
            }]);
        }
        Err(TokenizerError::UnencodableCharacter(character))
    }
    fn encode_symbols(&self, text: &str) -> Result<Vec<Symbol>, TokenizerError> {
        let mut normalized = String::new();
        normalized
            .try_reserve(text.len() + 4)
            .map_err(|_| TokenizerError::AllocationFailed)?;
        if self.add_dummy_prefix {
            normalized.push(SPACE);
        }
        for character in text.chars() {
            if character == ' ' {
                normalized.push(SPACE);
            } else {
                normalized.push(character);
            }
        }
        let mut symbols = Vec::new();
        symbols
            .try_reserve(normalized.chars().count())
            .map_err(|_| TokenizerError::AllocationFailed)?;
        for character in normalized.chars() {
            let piece = character.to_string();
            match self.token_to_id.get(&piece) {
                Some(&id) => {
                    let mergeable = self.is_mergeable(id);
                    symbols.push(Symbol {
                        text: piece,
                        id,
                        mergeable,
                    });
                }
                None => symbols.extend(self.fallback(character)?),
            }
        }
        loop {
            let mut best: Option<(usize, f32, TokenId, String)> = None;
            for index in 0..symbols.len().saturating_sub(1) {
                if !symbols[index].mergeable || !symbols[index + 1].mergeable {
                    continue;
                }
                let mut merged = String::new();
                merged
                    .try_reserve(symbols[index].text.len() + symbols[index + 1].text.len())
                    .map_err(|_| TokenizerError::AllocationFailed)?;
                merged.push_str(&symbols[index].text);
                merged.push_str(&symbols[index + 1].text);
                let Some(&id) = self.token_to_id.get(&merged) else {
                    continue;
                };
                if !self.is_mergeable(id) {
                    continue;
                }
                let score = self.scores[id.0 as usize];
                let replace = best.as_ref().is_none_or(|(best_index, best_score, _, _)| {
                    score > *best_score || (score == *best_score && index < *best_index)
                });
                if replace {
                    best = Some((index, score, id, merged));
                }
            }
            let Some((index, _, id, merged)) = best else {
                break;
            };
            symbols[index].text = merged;
            symbols[index].id = id;
            symbols.remove(index + 1);
        }
        Ok(symbols)
    }
}
impl Tokenizer for SentencePieceTokenizer {
    fn vocabulary(&self) -> &Vocabulary {
        &self.vocabulary
    }
    fn encode(&self, text: &str, options: EncodeOptions) -> Result<Vec<TokenId>, TokenizerError> {
        let symbols = self.encode_symbols(text)?;
        let bos = if options.add_bos {
            Some(
                self.vocabulary
                    .specials()
                    .bos
                    .ok_or(TokenizerError::MissingSpecial("BOS"))?,
            )
        } else {
            None
        };
        let eos = if options.add_eos {
            Some(
                self.vocabulary
                    .specials()
                    .eos
                    .ok_or(TokenizerError::MissingSpecial("EOS"))?,
            )
        } else {
            None
        };
        let count = symbols
            .len()
            .checked_add(usize::from(bos.is_some()))
            .and_then(|count| count.checked_add(usize::from(eos.is_some())))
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
        ids.extend(bos);
        ids.extend(symbols.into_iter().map(|symbol| symbol.id));
        ids.extend(eos);
        Ok(ids)
    }
    fn decode(&self, tokens: &[TokenId], options: DecodeOptions) -> Result<String, TokenizerError> {
        self.vocabulary.validate(tokens, options.max_tokens)?;
        let mut bytes = Vec::new();
        for &id in tokens {
            if self.is_special(id) {
                if options.skip_special_tokens {
                    continue;
                }
                return Err(TokenizerError::SpecialNotDecodable(id));
            }
            if let Some(byte) = self.byte_values[id.0 as usize] {
                let required = bytes
                    .len()
                    .checked_add(1)
                    .ok_or(TokenizerError::ArithmeticOverflow)?;
                if required > options.max_bytes {
                    return Err(TokenizerError::ByteLimit {
                        required,
                        limit: options.max_bytes,
                    });
                }
                bytes.push(byte);
                continue;
            }
            let piece = &self.pieces[id.0 as usize];
            let mut additional = 0usize;
            for character in piece.chars() {
                additional = additional
                    .checked_add(if character == SPACE {
                        1
                    } else {
                        character.len_utf8()
                    })
                    .ok_or(TokenizerError::ArithmeticOverflow)?;
            }
            let required = bytes
                .len()
                .checked_add(additional)
                .ok_or(TokenizerError::ArithmeticOverflow)?;
            if required > options.max_bytes {
                return Err(TokenizerError::ByteLimit {
                    required,
                    limit: options.max_bytes,
                });
            }
            for character in piece.chars() {
                if character == SPACE {
                    bytes.push(b' ');
                } else {
                    let mut encoded = [0u8; 4];
                    bytes.extend_from_slice(character.encode_utf8(&mut encoded).as_bytes());
                }
            }
        }
        let mut text = String::from_utf8(bytes).map_err(|_| TokenizerError::InvalidUtf8)?;
        if self.add_dummy_prefix && text.starts_with(' ') {
            text.remove(0);
        }
        Ok(text)
    }
}

fn parse_byte_piece(piece: &str) -> Option<u8> {
    let bytes = piece.as_bytes();
    if bytes.len() != 6 || !piece.starts_with("<0x") || !piece.ends_with('>') {
        return None;
    }
    let high = hex_value(bytes[3])?;
    let low = hex_value(bytes[4])?;
    Some((high << 4) | low)
}
fn hex_value(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}
