//! Reference GPT-2-style byte-level BPE over caller-supplied pieces and merges.
//!
//! Input bytes are mapped to printable Unicode code points using the GPT-2
//! mapping. Merges are applied by ascending merge rank. Optional GPT-2 or
//! Llama-3-style pre-tokenization limits merges to reference-like chunks; no
//! Unicode normalization or special-token string matching is applied.

use crate::{
    DecodeOptions, EncodeOptions, SpecialTokens, TokenId, Tokenizer, TokenizerError, Vocabulary,
};
use std::collections::HashMap;

const CONTROL: i32 = 2;
const SPECIAL_END: i32 = 5;

/// Reference-style chunk boundaries applied before byte-level BPE.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ByteLevelPreTokenizer {
    /// Encode the whole input as one byte-level chunk, as earlier releases did.
    None,
    /// GPT-2 regex boundaries: contractions, optional space before letters or
    /// numbers, number runs and punctuation runs.
    Gpt2,
    /// Llama-3 regex boundaries: like GPT-2 but with digit groups of up to
    /// three and an optional non-newline punctuation prefix before letters.
    Llama3,
}

/// GPT-2 byte-level BPE tokenizer with explicit pieces and merge ranks.
///
/// `pieces` use the standard GPT-2 byte-to-Unicode representation. Each merge
/// is a `"<left> <right>"` string; its index is its rank. Encoding repeatedly
/// merges the adjacent pair with the lowest rank. Special-token strings in the
/// input are not recognized specially. The default constructor uses no
/// pre-tokenizer; use [`Self::with_pre_tokenizer`] for reference-like chunking.
#[derive(Debug, Clone)]
pub struct Gpt2BpeTokenizer {
    vocabulary: Vocabulary,
    pieces: Vec<String>,
    token_types: Option<Vec<i32>>,
    token_to_id: HashMap<String, TokenId>,
    merge_ranks: HashMap<String, usize>,
    byte_to_char: [char; 256],
    char_to_byte: HashMap<char, u8>,
    pre_tokenizer: ByteLevelPreTokenizer,
}
impl Gpt2BpeTokenizer {
    pub fn new(
        pieces: Vec<String>,
        merges: Vec<String>,
        token_types: Option<Vec<i32>>,
        specials: SpecialTokens,
    ) -> Result<Self, TokenizerError> {
        Self::with_pre_tokenizer(
            pieces,
            merges,
            token_types,
            specials,
            ByteLevelPreTokenizer::None,
        )
    }
    /// Build a tokenizer with explicit pre-tokenization chunk boundaries.
    pub fn with_pre_tokenizer(
        pieces: Vec<String>,
        merges: Vec<String>,
        token_types: Option<Vec<i32>>,
        specials: SpecialTokens,
        pre_tokenizer: ByteLevelPreTokenizer,
    ) -> Result<Self, TokenizerError> {
        if pieces.is_empty() {
            return Err(TokenizerError::EmptyVocabulary);
        }
        let size = u32::try_from(pieces.len()).map_err(|_| TokenizerError::ArithmeticOverflow)?;
        if let Some(types) = &token_types {
            if types.len() != pieces.len() {
                return Err(TokenizerError::TokenTypeLengthMismatch {
                    expected: pieces.len(),
                    actual: types.len(),
                });
            }
            for (index, kind) in types.iter().enumerate() {
                if !(0..=6).contains(kind) {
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
            if token_to_id
                .insert(piece.clone(), TokenId(index as u32))
                .is_some()
            {
                return Err(TokenizerError::DuplicateToken(piece.clone()));
            }
        }
        let mut merge_ranks = HashMap::new();
        merge_ranks
            .try_reserve(merges.len())
            .map_err(|_| TokenizerError::AllocationFailed)?;
        for (index, merge) in merges.iter().enumerate() {
            let Some((left, right)) = merge.split_once(' ') else {
                return Err(TokenizerError::InvalidMerge(index));
            };
            if left.is_empty() || right.is_empty() {
                return Err(TokenizerError::InvalidMerge(index));
            }
            if !token_to_id.contains_key(left) {
                return Err(TokenizerError::MergePieceMissing {
                    index,
                    piece: left.into(),
                });
            }
            if !token_to_id.contains_key(right) {
                return Err(TokenizerError::MergePieceMissing {
                    index,
                    piece: right.into(),
                });
            }
            let merged = format!("{left}{right}");
            if !token_to_id.contains_key(&merged) {
                return Err(TokenizerError::MergePieceMissing {
                    index,
                    piece: merged,
                });
            }
            if merge_ranks.insert(pair_key(left, right), index).is_some() {
                return Err(TokenizerError::DuplicateMerge(index));
            }
        }
        let (byte_to_char, char_to_byte) = byte_maps();
        Ok(Self {
            vocabulary,
            pieces,
            token_types,
            token_to_id,
            merge_ranks,
            byte_to_char,
            char_to_byte,
            pre_tokenizer,
        })
    }
    pub fn pre_tokenizer(&self) -> ByteLevelPreTokenizer {
        self.pre_tokenizer
    }
    fn encode_chunk(&self, chunk: &str, ids: &mut Vec<TokenId>) -> Result<(), TokenizerError> {
        let mut symbols = Vec::new();
        symbols
            .try_reserve(chunk.len())
            .map_err(|_| TokenizerError::AllocationFailed)?;
        for byte in chunk.as_bytes() {
            symbols.push(self.byte_to_char[usize::from(*byte)].to_string());
        }
        loop {
            let mut best: Option<(usize, usize)> = None;
            for index in 0..symbols.len().saturating_sub(1) {
                let key = pair_key(&symbols[index], &symbols[index + 1]);
                let Some(&rank) = self.merge_ranks.get(&key) else {
                    continue;
                };
                if best.is_none_or(|(_, best_rank)| rank < best_rank) {
                    best = Some((index, rank));
                }
            }
            let Some((index, _)) = best else {
                break;
            };
            let right = symbols.remove(index + 1);
            symbols[index].push_str(&right);
        }
        ids.try_reserve(symbols.len())
            .map_err(|_| TokenizerError::AllocationFailed)?;
        for symbol in &symbols {
            ids.push(
                *self
                    .token_to_id
                    .get(symbol)
                    .ok_or_else(|| TokenizerError::MissingPiece(symbol.clone()))?,
            );
        }
        Ok(())
    }
    fn is_special(&self, id: TokenId) -> bool {
        if let Some(types) = &self.token_types {
            return (CONTROL..=SPECIAL_END).contains(&types[id.0 as usize]);
        }
        let specials = self.vocabulary.specials();
        specials.bos == Some(id) || specials.eos == Some(id) || specials.unknown == Some(id)
    }
}
impl Tokenizer for Gpt2BpeTokenizer {
    fn vocabulary(&self) -> &Vocabulary {
        &self.vocabulary
    }
    fn encode(&self, text: &str, options: EncodeOptions) -> Result<Vec<TokenId>, TokenizerError> {
        let mut ids = Vec::new();
        for (start, end) in pre_tokenize(self.pre_tokenizer, text) {
            self.encode_chunk(&text[start..end], &mut ids)?;
        }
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
        let count = ids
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
        let mut with_specials = Vec::new();
        with_specials
            .try_reserve_exact(count)
            .map_err(|_| TokenizerError::AllocationFailed)?;
        with_specials.extend(bos);
        with_specials.extend(ids);
        with_specials.extend(eos);
        Ok(with_specials)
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
            let piece = &self.pieces[id.0 as usize];
            let required = bytes
                .len()
                .checked_add(piece.chars().count())
                .ok_or(TokenizerError::ArithmeticOverflow)?;
            if required > options.max_bytes {
                return Err(TokenizerError::ByteLimit {
                    required,
                    limit: options.max_bytes,
                });
            }
            for character in piece.chars() {
                let byte =
                    self.char_to_byte
                        .get(&character)
                        .ok_or(TokenizerError::UnmappedPiece {
                            index: id.0 as usize,
                            character,
                        })?;
                bytes.push(*byte);
            }
        }
        String::from_utf8(bytes).map_err(|_| TokenizerError::InvalidUtf8)
    }
}

fn next_char(text: &str, position: usize) -> Option<(usize, char)> {
    let character = text[position..].chars().next()?;
    Some((position + character.len_utf8(), character))
}

fn contraction_end(text: &str, position: usize) -> Option<usize> {
    if text.as_bytes()[position] != b'\'' {
        return None;
    }
    let rest = text.as_bytes().get(position + 1..)?;
    for suffix in [b"s".as_slice(), b"t", b"re", b"ve", b"m", b"ll", b"d"] {
        if rest.len() >= suffix.len() && rest[..suffix.len()].eq_ignore_ascii_case(suffix) {
            return Some(position + 1 + suffix.len());
        }
    }
    None
}

fn run_end(text: &str, start: usize, predicate: impl Fn(char) -> bool) -> usize {
    let mut end = start;
    while let Some((next, character)) = next_char(text, end) {
        if !predicate(character) {
            break;
        }
        end = next;
    }
    end
}

fn punctuation_end(text: &str, start: usize) -> usize {
    run_end(text, start, |character| {
        !character.is_whitespace() && !character.is_alphabetic() && !character.is_numeric()
    })
}

fn pre_tokenize(mode: ByteLevelPreTokenizer, text: &str) -> Vec<(usize, usize)> {
    if mode == ByteLevelPreTokenizer::None {
        return vec![(0, text.len())];
    }
    let mut ranges = Vec::new();
    let mut position = 0;
    while position < text.len() {
        if let Some(end) = contraction_end(text, position) {
            ranges.push((position, end));
            position = end;
            continue;
        }
        let (next, character) = next_char(text, position).expect("character at position");
        let end = match mode {
            ByteLevelPreTokenizer::None => unreachable!(),
            ByteLevelPreTokenizer::Gpt2 => {
                if character.is_alphabetic() {
                    run_end(text, next, char::is_alphabetic)
                } else if character.is_numeric() {
                    run_end(text, next, char::is_numeric)
                } else if character == ' ' {
                    if let Some((after, following)) = next_char(text, next) {
                        if following.is_alphabetic() {
                            run_end(text, after, char::is_alphabetic)
                        } else if following.is_numeric() {
                            run_end(text, after, char::is_numeric)
                        } else if !following.is_whitespace() {
                            punctuation_end(text, after)
                        } else {
                            run_end(text, next, char::is_whitespace)
                        }
                    } else {
                        next
                    }
                } else if character.is_whitespace() {
                    run_end(text, next, char::is_whitespace)
                } else {
                    punctuation_end(text, next)
                }
            }
            ByteLevelPreTokenizer::Llama3 => {
                if character.is_alphabetic() {
                    run_end(text, next, char::is_alphabetic)
                } else if character.is_numeric() {
                    let mut end = next;
                    for _ in 0..2 {
                        if let Some((after, following)) = next_char(text, end) {
                            if following.is_numeric() {
                                end = after;
                            } else {
                                break;
                            }
                        }
                    }
                    end
                } else if character == ' ' {
                    if let Some((after, following)) = next_char(text, next) {
                        if following.is_alphabetic() {
                            run_end(text, after, char::is_alphabetic)
                        } else if !following.is_whitespace()
                            && !following.is_numeric()
                            && !following.is_alphabetic()
                        {
                            let mut end = punctuation_end(text, after);
                            while let Some((after, following)) = next_char(text, end) {
                                if following == '\r' || following == '\n' {
                                    end = after;
                                } else {
                                    break;
                                }
                            }
                            end
                        } else {
                            run_end(text, next, char::is_whitespace)
                        }
                    } else {
                        next
                    }
                } else if character.is_whitespace() {
                    run_end(text, next, char::is_whitespace)
                } else if let Some((after, following)) = next_char(text, next) {
                    if following.is_alphabetic() {
                        run_end(text, after, char::is_alphabetic)
                    } else {
                        let mut end = punctuation_end(text, next);
                        while let Some((after, following)) = next_char(text, end) {
                            if following == '\r' || following == '\n' {
                                end = after;
                            } else {
                                break;
                            }
                        }
                        end
                    }
                } else {
                    next
                }
            }
        };
        ranges.push((position, end));
        position = end;
    }
    ranges
}

fn pair_key(left: &str, right: &str) -> String {
    let mut key = String::with_capacity(left.len() + right.len() + 1);
    key.push_str(left);
    key.push('\0');
    key.push_str(right);
    key
}

fn byte_maps() -> ([char; 256], HashMap<char, u8>) {
    let mut bytes = Vec::new();
    bytes.extend(b'!'..=b'~');
    bytes.extend(0xA1u8..=0xAC);
    bytes.extend(0xAEu8..=0xFF);
    let mut code_points: Vec<u32> = bytes.iter().map(|byte| u32::from(*byte)).collect();
    let mut next = 0u32;
    for byte in 0u16..256 {
        if !bytes.contains(&(byte as u8)) {
            bytes.push(byte as u8);
            code_points.push(256 + next);
            next += 1;
        }
    }
    let mut to_char = ['\0'; 256];
    let mut to_byte = HashMap::new();
    for (&byte, code_point) in bytes.iter().zip(code_points) {
        let character = char::from_u32(code_point).expect("byte mapping code point");
        to_char[usize::from(byte)] = character;
        to_byte.insert(character, byte);
    }
    (to_char, to_byte)
}
