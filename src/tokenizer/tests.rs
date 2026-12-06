use std::path::{Path, PathBuf};
use std::sync::LazyLock;

use crate::gguf::GgufFile;
use crate::tokenizer::vocab::ByteCharBmap;
use crate::tokenizer::{Pretokenizer, Tokenizer};

static TOKENIZER: LazyLock<Tokenizer> = LazyLock::new(|| {
    let vocab_path = models_path("ggml-vocab-gpt-2.gguf");
    let file = GgufFile::open(vocab_path).expect("vocab fixture parses");
    Tokenizer::from_gguf(&file).expect("vocab fixture is a gpt2 vocab")
});

#[test]
fn full_reference_suite_matches_the_cpp_tokenizer() {
    let inp_path = models_path("ggml-vocab-gpt-2.gguf.inp");
    let out_path = models_path("ggml-vocab-gpt-2.gguf.out");
    let inp = std::fs::read_to_string(inp_path).unwrap();
    let out = std::fs::read_to_string(out_path).unwrap();

    let cases: Vec<&str> = {
        let mut cases: Vec<&str> = inp.split("\n__ggml_vocab_test__\n").collect();
        let trailing_case = cases.pop();
        assert_eq!(trailing_case, Some(""), ".inp must end with a case marker");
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
    let n_cases = cases.len();
    let n_expected = expected.len();
    assert_eq!(
        n_cases, n_expected,
        "every .inp case must have one .out line"
    );
    assert!(
        n_cases >= 40,
        "the reference suite must not be silently truncated"
    );

    for (text, ids) in cases.iter().zip(&expected) {
        let encoded = TOKENIZER.encode(text).unwrap();
        assert_eq!(
            &encoded, ids,
            "encode({text:?}) must match the llama.cpp reference ids"
        );
    }
}

#[test]
fn encode_decode_round_trips_arbitrary_text() {
    let inp_path = models_path("ggml-vocab-gpt-2.gguf.inp");
    let inp = std::fs::read_to_string(inp_path).unwrap();
    let extra = [
        "no special handling of <|endoftext|> either",
        "mixed \u{0000} control \u{0007} bytes",
        "combining a\u{0301}ccents and ﬁ ligatures",
        "🇮🇹 flags and 🏳️‍🌈 zwj sequences",
    ];
    let extra_texts = extra.iter().copied();
    let texts = inp.split("\n__ggml_vocab_test__\n").chain(extra_texts);
    for text in texts {
        let ids = TOKENIZER.encode(text).unwrap();
        let decoded = TOKENIZER.decode(&ids).unwrap();
        assert_eq!(
            decoded,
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
        TOKENIZER.decode(&[id]).unwrap_or_else(|err| {
            panic!("every vocab token must decode, token {id} failed: {err}")
        });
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
        let pieces = split(text);
        assert_eq!(
            pieces, *expected_pieces,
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
    for byte in 0..=255u8 {
        let mapped_char = map.byte_to_char(byte);
        let is_first_seen = seen.insert(mapped_char);
        assert!(
            is_first_seen,
            "byte map must be injective: {mapped_char:?} mapped twice"
        );
        let inverted = map.char_to_byte(mapped_char);
        assert_eq!(
            inverted,
            Some(byte),
            "char_to_byte must invert byte_to_char"
        );
    }
}

fn models_path(file: &str) -> PathBuf {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../models");
    let is_models_dir = path.is_dir();
    assert!(
        is_models_dir,
        "these tests need the llama.cpp models directory next to geppetto \
         (fixtures: ggml-vocab-gpt-2.gguf and its .inp/.out files)"
    );
    path.join(file)
}
