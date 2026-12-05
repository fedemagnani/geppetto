use std::path::{Path, PathBuf};
use std::sync::LazyLock;

use crate::gguf::GgufFile;
use crate::tokenizer::vocab::ByteCharBmap;
use crate::tokenizer::{Pretokenizer, Tokenizer};

static TOKENIZER: LazyLock<Tokenizer> = LazyLock::new(|| {
    let file = GgufFile::open(models_path("ggml-vocab-gpt-2.gguf")).expect("vocab fixture parses");
    Tokenizer::from_gguf(&file).expect("vocab fixture is a gpt2 vocab")
});

#[test]
fn full_reference_suite_matches_the_cpp_tokenizer() {
    let inp = std::fs::read_to_string(models_path("ggml-vocab-gpt-2.gguf.inp")).unwrap();
    let out = std::fs::read_to_string(models_path("ggml-vocab-gpt-2.gguf.out")).unwrap();

    let cases: Vec<&str> = {
        let mut cases: Vec<&str> = inp.split("\n__ggml_vocab_test__\n").collect();
        assert_eq!(cases.pop(), Some(""), ".inp must end with a case marker");
        cases
    };
    let expected: Vec<Vec<u32>> = out
        .lines()
        .map(|line| {
            line.split_whitespace()
                .map(|id| id.parse().unwrap())
                .collect()
        })
        .collect();
    assert_eq!(
        cases.len(),
        expected.len(),
        "every .inp case must have one .out line"
    );
    assert!(
        cases.len() >= 40,
        "the reference suite must not be silently truncated"
    );

    for (text, ids) in cases.iter().zip(&expected) {
        assert_eq!(
            &TOKENIZER.encode(text).unwrap(),
            ids,
            "encode({text:?}) must match the llama.cpp reference ids"
        );
    }
}

#[test]
fn encode_decode_round_trips_arbitrary_text() {
    let inp = std::fs::read_to_string(models_path("ggml-vocab-gpt-2.gguf.inp")).unwrap();
    let extra = [
        "no special handling of <|endoftext|> either",
        "mixed \u{0000} control \u{0007} bytes",
        "combining a\u{0301}ccents and ﬁ ligatures",
        "🇮🇹 flags and 🏳️‍🌈 zwj sequences",
    ];
    for text in inp
        .split("\n__ggml_vocab_test__\n")
        .chain(extra.iter().copied())
    {
        let ids = TOKENIZER.encode(text).unwrap();
        assert_eq!(
            TOKENIZER.decode(&ids).unwrap(),
            text.as_bytes(),
            "decode(encode(text)) must return the text bytes, failed for {text:?}"
        );
    }
}

#[test]
fn into_variants_append_without_clearing() {
    let mut ids = vec![42];
    TOKENIZER.encode_into("Hello world", &mut ids).unwrap();
    assert_eq!(
        ids,
        [42, 15496, 995],
        "encode_into must append after existing ids"
    );

    let mut bytes = b"x".to_vec();
    TOKENIZER.decode_into(&[15496, 995], &mut bytes).unwrap();
    assert_eq!(
        bytes, b"xHello world",
        "decode_into must append after existing bytes"
    );
}

#[test]
fn every_vocab_token_decodes_to_bytes() {
    let n_tokens = TOKENIZER.vocab().n_tokens() as u32;
    for id in 0..n_tokens {
        TOKENIZER
            .decode(&[id])
            .unwrap_or_else(|e| panic!("every vocab token must decode, token {id} failed: {e}"));
    }
}

#[test]
fn pretokenizer_splits_match_gpt2_semantics() {
    let pretokenizer = Pretokenizer::gpt2().unwrap();
    let split = |text| {
        pretokenizer
            .split_iter(text)
            .collect::<Result<Vec<_>, _>>()
            .unwrap()
    };
    let gpt2_splits: &[(&str, &[&str])] = &[
        ("don't", &["don", "'t"]),
        ("I've 'RE", &["I", "'ve", " '", "RE"]),
        ("  Hello", &[" ", " Hello"]),
        ("ab   ", &["ab", "   "]),
        ("x1y2", &["x", "1", "y", "2"]),
        ("3.3", &["3", ".", "3"]),
        ("a\n\nb", &["a", "\n", "\n", "b"]),
        (" (normal)", &[" (", "normal", ")"]),
    ];
    for (text, expected_pieces) in gpt2_splits {
        assert_eq!(
            split(text),
            *expected_pieces,
            "{text:?} must split like GPT-2's pretokenizer regex"
        );
    }

    let lossless_text = "empty gaps never drop text 🚀\u{200d}ok";
    let rejoined = split(lossless_text).concat();
    assert_eq!(
        rejoined, lossless_text,
        "split pieces must concatenate back to the input"
    );
}

#[test]
fn byte_map_is_a_bijection() {
    let map = ByteCharBmap::new();
    let mut seen = std::collections::HashSet::new();
    for b in 0..=255u8 {
        let c = map.byte_to_char(b);
        assert!(
            seen.insert(c),
            "byte map must be injective: {c:?} mapped twice"
        );
        assert_eq!(
            map.char_to_byte(c),
            Some(b),
            "char_to_byte must invert byte_to_char"
        );
    }
}

fn models_path(file: &str) -> PathBuf {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../models");
    assert!(
        path.is_dir(),
        "these tests need the llama.cpp models directory next to geppetto \
         (fixtures: ggml-vocab-gpt-2.gguf and its .inp/.out files)"
    );
    path.join(file)
}
