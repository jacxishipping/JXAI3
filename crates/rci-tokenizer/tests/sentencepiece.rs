use rci_tokenizer::{
    DecodeOptions, EncodeOptions, SentencePieceTokenizer, SpecialTokens, TokenId, Tokenizer,
    TokenizerError,
};

fn pieces() -> Vec<String> {
    [
        "<unk>",
        "<s>",
        "</s>",
        "\u{2581}",
        "h",
        "e",
        "l",
        "o",
        "he",
        "hel",
        "hell",
        "hello",
        "\u{2581}h",
        "\u{2581}hello",
        "<0xC3>",
        "<0xA9>",
    ]
    .into_iter()
    .map(str::to_owned)
    .collect()
}

fn types() -> Vec<i32> {
    let mut types = vec![1; 16];
    types[0] = 2;
    types[1] = 3;
    types[2] = 3;
    types[14] = 6;
    types[15] = 6;
    types
}

fn scores() -> Vec<f32> {
    let mut scores = vec![0.; 16];
    scores[8] = 10.;
    scores[9] = 11.;
    scores[10] = 12.;
    scores[11] = 13.;
    scores[12] = 1.;
    scores[13] = 20.;
    scores
}

fn specials() -> SpecialTokens {
    SpecialTokens {
        bos: Some(TokenId(1)),
        eos: Some(TokenId(2)),
        unknown: Some(TokenId(0)),
    }
}

fn make(add_dummy_prefix: bool) -> SentencePieceTokenizer {
    SentencePieceTokenizer::new(
        pieces(),
        scores(),
        Some(types()),
        specials(),
        add_dummy_prefix,
    )
    .unwrap()
}

#[test]
fn score_ranked_merges_and_dummy_prefix_round_trip() {
    let tokenizer = make(true);
    let ids = tokenizer.encode("hello", EncodeOptions::default()).unwrap();
    assert_eq!(ids, [TokenId(13)]);
    assert_eq!(
        tokenizer.decode(&ids, DecodeOptions::default()).unwrap(),
        "hello"
    );

    let ids = tokenizer
        .encode("hello hello", EncodeOptions::default())
        .unwrap();
    assert_eq!(ids, [TokenId(13), TokenId(13)]);
    assert_eq!(
        tokenizer.decode(&ids, DecodeOptions::default()).unwrap(),
        "hello hello"
    );

    let no_prefix = make(false);
    let ids = no_prefix.encode("hello", EncodeOptions::default()).unwrap();
    assert_eq!(ids, [TokenId(11)]);
    assert_eq!(
        no_prefix.decode(&ids, DecodeOptions::default()).unwrap(),
        "hello"
    );
}

#[test]
fn byte_fallback_and_unknown_handling_are_explicit() {
    let tokenizer = make(true);
    let ids = tokenizer
        .encode("\u{e9}", EncodeOptions::default())
        .unwrap();
    assert_eq!(ids, [TokenId(3), TokenId(14), TokenId(15)]);
    assert_eq!(
        tokenizer.decode(&ids, DecodeOptions::default()).unwrap(),
        "\u{e9}"
    );

    let ids = tokenizer
        .encode("\u{2603}", EncodeOptions::default())
        .unwrap();
    assert_eq!(ids, [TokenId(3), TokenId(0)]);

    let no_unknown = SentencePieceTokenizer::new(
        pieces(),
        scores(),
        Some(types()),
        SpecialTokens {
            unknown: None,
            ..specials()
        },
        true,
    )
    .unwrap();
    assert!(matches!(
        no_unknown.encode("\u{2603}", EncodeOptions::default()),
        Err(TokenizerError::UnencodableCharacter('\u{2603}'))
    ));

    assert!(matches!(
        tokenizer.decode(&[TokenId(14)], DecodeOptions::default()),
        Err(TokenizerError::InvalidUtf8)
    ));
}

#[test]
fn specials_budgets_and_limits_are_enforced() {
    let tokenizer = make(true);
    let encode = EncodeOptions {
        add_bos: true,
        add_eos: true,
        max_tokens: 3,
    };
    let ids = tokenizer.encode("hello", encode).unwrap();
    assert_eq!(ids, [TokenId(1), TokenId(13), TokenId(2)]);
    assert!(matches!(
        tokenizer.encode(
            "hello",
            EncodeOptions {
                max_tokens: 0,
                ..encode
            }
        ),
        Err(TokenizerError::TokenLimit {
            required: 3,
            limit: 0
        })
    ));
    assert!(matches!(
        tokenizer.decode(&ids, DecodeOptions::default()),
        Err(TokenizerError::SpecialNotDecodable(TokenId(1)))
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
        tokenizer.decode(
            &[TokenId(13)],
            DecodeOptions {
                max_bytes: 4,
                ..DecodeOptions::default()
            }
        ),
        Err(TokenizerError::ByteLimit {
            required: 6,
            limit: 4
        })
    ));
}

#[test]
fn malformed_configurations_fail_before_use() {
    assert!(matches!(
        SentencePieceTokenizer::new(
            vec!["a".into(), "a".into()],
            vec![0., 0.],
            None,
            SpecialTokens::default(),
            true
        ),
        Err(TokenizerError::DuplicateToken(piece)) if piece == "a"
    ));
    assert!(matches!(
        SentencePieceTokenizer::new(
            vec!["a".into()],
            vec![0., 0.],
            None,
            SpecialTokens::default(),
            true
        ),
        Err(TokenizerError::ScoreLengthMismatch {
            expected: 1,
            actual: 2
        })
    ));
    assert!(matches!(
        SentencePieceTokenizer::new(
            vec!["a".into()],
            vec![f32::NAN],
            None,
            SpecialTokens::default(),
            true
        ),
        Err(TokenizerError::NonFiniteScore(0))
    ));
    assert!(matches!(
        SentencePieceTokenizer::new(
            vec!["a".into()],
            vec![0.],
            Some(vec![]),
            SpecialTokens::default(),
            true
        ),
        Err(TokenizerError::TokenTypeLengthMismatch {
            expected: 1,
            actual: 0
        })
    ));
    assert!(matches!(
        SentencePieceTokenizer::new(
            vec!["a".into()],
            vec![0.],
            Some(vec![9]),
            SpecialTokens::default(),
            true
        ),
        Err(TokenizerError::InvalidTokenType { index: 0, kind: 9 })
    ));
    assert!(matches!(
        SentencePieceTokenizer::new(
            vec!["<0xZZ>".into()],
            vec![0.],
            Some(vec![6]),
            SpecialTokens::default(),
            true
        ),
        Err(TokenizerError::InvalidByteToken(0))
    ));
    assert!(matches!(
        SentencePieceTokenizer::new(
            vec![String::new()],
            vec![0.],
            None,
            SpecialTokens::default(),
            true
        ),
        Err(TokenizerError::EmptyToken(0))
    ));
}
