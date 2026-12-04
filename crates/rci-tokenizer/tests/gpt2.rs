use rci_tokenizer::{
    DecodeOptions, EncodeOptions, Gpt2BpeTokenizer, SpecialTokens, TokenId, Tokenizer,
    TokenizerError,
};

fn pieces() -> Vec<String> {
    [
        "h",
        "e",
        "l",
        "o",
        "he",
        "hel",
        "hell",
        "hello",
        "\u{0120}",
        "\u{0120}hello",
        "<|endoftext|>",
        "\u{00c3}",
        "\u{00a9}",
    ]
    .into_iter()
    .map(str::to_owned)
    .collect()
}

fn merges() -> Vec<String> {
    ["h e", "he l", "hel l", "hell o", "\u{0120} hello"]
        .into_iter()
        .map(str::to_owned)
        .collect()
}

fn types() -> Vec<i32> {
    let mut types = vec![1; 13];
    types[10] = 3;
    types
}

fn specials() -> SpecialTokens {
    SpecialTokens {
        bos: None,
        eos: Some(TokenId(10)),
        unknown: None,
    }
}

fn make() -> Gpt2BpeTokenizer {
    Gpt2BpeTokenizer::new(pieces(), merges(), Some(types()), specials()).unwrap()
}

#[test]
fn byte_level_merges_round_trip_ascii_and_unicode() {
    let tokenizer = make();
    let ids = tokenizer.encode("hello", EncodeOptions::default()).unwrap();
    assert_eq!(ids, [TokenId(7)]);
    assert_eq!(
        tokenizer.decode(&ids, DecodeOptions::default()).unwrap(),
        "hello"
    );

    let ids = tokenizer
        .encode("hello hello", EncodeOptions::default())
        .unwrap();
    assert_eq!(ids, [TokenId(7), TokenId(9)]);
    assert_eq!(
        tokenizer.decode(&ids, DecodeOptions::default()).unwrap(),
        "hello hello"
    );

    let ids = tokenizer
        .encode("\u{e9}", EncodeOptions::default())
        .unwrap();
    assert_eq!(ids, [TokenId(11), TokenId(12)]);
    assert_eq!(
        tokenizer.decode(&ids, DecodeOptions::default()).unwrap(),
        "\u{e9}"
    );

    assert!(
        tokenizer
            .encode("", EncodeOptions::default())
            .unwrap()
            .is_empty()
    );
}

#[test]
fn specials_limits_and_missing_pieces_are_explicit() {
    let tokenizer = make();
    let ids = tokenizer
        .encode(
            "hello",
            EncodeOptions {
                add_bos: false,
                add_eos: true,
                max_tokens: 2,
            },
        )
        .unwrap();
    assert_eq!(ids, [TokenId(7), TokenId(10)]);
    assert!(matches!(
        tokenizer.decode(&ids, DecodeOptions::default()),
        Err(TokenizerError::SpecialNotDecodable(TokenId(10)))
    ));
    assert_eq!(
        tokenizer
            .decode(
                &ids,
                DecodeOptions {
                    skip_special_tokens: true,
                    ..DecodeOptions::default()
                }
            )
            .unwrap(),
        "hello"
    );
    assert!(matches!(
        tokenizer.encode(
            "hello hello",
            EncodeOptions {
                max_tokens: 1,
                ..EncodeOptions::default()
            }
        ),
        Err(TokenizerError::TokenLimit {
            required: 2,
            limit: 1
        })
    ));
    assert!(matches!(
        tokenizer.decode(
            &[TokenId(7)],
            DecodeOptions {
                max_bytes: 4,
                ..DecodeOptions::default()
            }
        ),
        Err(TokenizerError::ByteLimit {
            required: 5,
            limit: 4
        })
    ));
    assert!(matches!(
        tokenizer.encode("x", EncodeOptions::default()),
        Err(TokenizerError::MissingPiece(piece)) if piece == "x"
    ));
    assert!(matches!(
        tokenizer.decode(&[TokenId(11)], DecodeOptions::default()),
        Err(TokenizerError::InvalidUtf8)
    ));
}

#[test]
fn malformed_vocabularies_and_merges_fail_before_use() {
    assert!(matches!(
        Gpt2BpeTokenizer::new(
            vec!["a".into(), "a".into()],
            vec![],
            None,
            SpecialTokens::default()
        ),
        Err(TokenizerError::DuplicateToken(piece)) if piece == "a"
    ));
    assert!(matches!(
        Gpt2BpeTokenizer::new(
            vec!["a".into()],
            vec![],
            Some(vec![]),
            SpecialTokens::default()
        ),
        Err(TokenizerError::TokenTypeLengthMismatch {
            expected: 1,
            actual: 0
        })
    ));
    assert!(matches!(
        Gpt2BpeTokenizer::new(
            vec!["a".into()],
            vec![],
            Some(vec![9]),
            SpecialTokens::default()
        ),
        Err(TokenizerError::InvalidTokenType { index: 0, kind: 9 })
    ));
    assert!(matches!(
        Gpt2BpeTokenizer::new(
            vec!["a".into(), "b".into()],
            vec!["ab".into()],
            None,
            SpecialTokens::default()
        ),
        Err(TokenizerError::InvalidMerge(0))
    ));
    assert!(matches!(
        Gpt2BpeTokenizer::new(
            vec!["a".into(), "b".into()],
            vec!["a x".into()],
            None,
            SpecialTokens::default()
        ),
        Err(TokenizerError::MergePieceMissing { index: 0, piece }) if piece == "x"
    ));
    assert!(matches!(
        Gpt2BpeTokenizer::new(
            vec!["a".into(), "b".into()],
            vec!["a b".into()],
            None,
            SpecialTokens::default()
        ),
        Err(TokenizerError::MergePieceMissing { index: 0, piece }) if piece == "ab"
    ));
    assert!(matches!(
        Gpt2BpeTokenizer::new(
            vec!["a".into(), "b".into(), "ab".into()],
            vec!["a b".into(), "a b".into()],
            None,
            SpecialTokens::default()
        ),
        Err(TokenizerError::DuplicateMerge(1))
    ));
    assert!(matches!(
        Gpt2BpeTokenizer::new(vec![String::new()], vec![], None, SpecialTokens::default()),
        Err(TokenizerError::EmptyToken(0))
    ));
}

#[test]
fn decoding_rejects_characters_outside_the_byte_map() {
    let tokenizer = Gpt2BpeTokenizer::new(
        vec!["\u{2603}".into()],
        vec![],
        None,
        SpecialTokens::default(),
    )
    .unwrap();
    assert!(matches!(
        tokenizer.decode(&[TokenId(0)], DecodeOptions::default()),
        Err(TokenizerError::UnmappedPiece {
            index: 0,
            character: '\u{2603}'
        })
    ));
}
