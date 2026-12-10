use super::tiny::{TinyConfig, TinyModelData, load_tiny_model, tiny_gguf_file};
use crate::gguf::test::fixtures::FixtureBuilder;
use crate::gguf::{GgufError, GgufFile, Value};
use crate::gpt2::{CpuNaive, CpuPacked, Gpt2Model, ModelError};
use crate::tensor::test::assert_close;

#[test]
fn forwarding_over_a_cached_prefix_matches_a_fresh_full_forward() {
    // chunk 1 decodes, larger chunks prefill on top of n_past; fresh prefix passes also check causality
    let model = load_tiny_model(true);
    let tokens = [7, 2, 10, 0, 5, 3];
    for chunk_len in [1, 2, 4] {
        let mut sequence = model.new_sequence();
        let mut n_fed = 0;
        for chunk in tokens.chunks(chunk_len) {
            let cached_logits = model.forward(&mut sequence, chunk).unwrap().to_vec();
            n_fed += chunk.len();
            let fresh_logits = logits_of_a_fresh_full_forward(&model, &tokens[..n_fed]);
            for (cached, fresh) in cached_logits.iter().zip(&fresh_logits) {
                assert!(
                    (cached - fresh).abs() <= 1e-4,
                    "the KV cache must reproduce a full forward: {cached} vs {fresh} after {n_fed} tokens in chunks of {chunk_len}"
                );
            }
        }
        assert_eq!(
            sequence.n_past(),
            tokens.len(),
            "every fed token must occupy one cache position"
        );
    }
}

#[test]
fn production_operators_reproduce_the_naive_reference_logits() {
    // one weight file, two operator sets: a prefill then a decode step compares both the m > 1 and the m = 1 paths
    let file = tiny_gguf_file(true);
    let production_model = Gpt2Model::<CpuPacked>::from_gguf(&file).expect("tiny gguf loads");
    let reference_model = Gpt2Model::<CpuNaive>::from_gguf(&file).expect("tiny gguf loads");
    let mut production_sequence = production_model.new_sequence();
    let mut reference_sequence = reference_model.new_sequence();
    let prompt = [7, 2, 10, 0];
    let decode_step = [5];
    for chunk in [&prompt[..], &decode_step[..]] {
        let production_logits = production_model
            .forward(&mut production_sequence, chunk)
            .unwrap();
        let reference_logits = reference_model
            .forward(&mut reference_sequence, chunk)
            .unwrap();
        let reassociation_rounding_tolerance = 1e-4;
        assert_close(
            production_logits,
            reference_logits,
            reassociation_rounding_tolerance,
            format_args!("CpuPacked must reproduce CpuNaive logits after feeding {chunk:?}"),
        );
    }
}

#[test]
fn clear_resets_the_sequence_for_reuse() {
    let model = load_tiny_model(true);
    let mut sequence = model.new_sequence();
    let first_run_logits = model.forward(&mut sequence, &[1, 2, 3]).unwrap().to_vec();
    sequence.clear();
    let reused_sequence_logits = model.forward(&mut sequence, &[1, 2, 3]).unwrap().to_vec();
    assert_eq!(
        first_run_logits, reused_sequence_logits,
        "after clear no stale KV position may leak into the new sequence"
    );
}

#[test]
fn tied_output_matches_explicit_output_weight() {
    let tokens = [1, 5, 2, 8];
    let tied_model = load_tiny_model(false);
    let explicit_model = load_tiny_model(true);
    let tied_logits = logits_of_a_fresh_full_forward(&tied_model, &tokens);
    let explicit_logits = logits_of_a_fresh_full_forward(&explicit_model, &tokens);
    assert_eq!(
        tied_logits, explicit_logits,
        "a missing output.weight must fall back to token_embd"
    );
}

#[test]
fn missing_tensor_is_a_typed_error() {
    let config = TinyConfig::small();
    let data = TinyModelData::generate(config, 0xC0FFEE).without_blocks();
    let bytes = data.to_gguf(false);
    let file = GgufFile::from_bytes(bytes).unwrap();
    let loaded: Result<Gpt2Model, ModelError> = Gpt2Model::from_gguf(&file);
    let Err(error) = loaded else {
        panic!("a file without blocks must not load");
    };
    let is_first_absent_tensor_named = matches!(&error, ModelError::Gguf(GgufError::TensorNotFound(name)) if name == "blk.0.attn_norm.weight");
    assert!(
        is_first_absent_tensor_named,
        "the first absent tensor must be named in the error, got {error:?}"
    );
}

#[test]
fn wrong_architecture_is_rejected() {
    let bytes = FixtureBuilder::new()
        .kv("general.architecture", Value::String("llama".into()))
        .build();
    let file = GgufFile::from_bytes(bytes).unwrap();
    let loaded: Result<Gpt2Model, ModelError> = Gpt2Model::from_gguf(&file);
    let Err(error) = loaded else {
        panic!("a llama file must not load as gpt2");
    };
    let is_arch_rejected_by_name =
        matches!(&error, ModelError::UnsupportedArch(arch) if arch == "llama");
    assert!(
        is_arch_rejected_by_name,
        "a non-gpt2 architecture must be rejected by name, got {error:?}"
    );
}

#[test]
fn token_out_of_range_is_a_typed_error() {
    let model = load_tiny_model(true);
    let mut sequence = model.new_sequence();
    let error = model.forward(&mut sequence, &[999]).unwrap_err();
    let is_token_rejected = matches!(
        error,
        ModelError::TokenOutOfRange {
            token: 999,
            n_vocab: 11
        }
    );
    assert!(
        is_token_rejected,
        "a token beyond the vocab must be rejected before any lookup, got {error:?}"
    );
}

fn logits_of_a_fresh_full_forward(model: &Gpt2Model, tokens: &[u32]) -> Vec<f32> {
    let mut sequence = model.new_sequence();
    let logits = model.forward(&mut sequence, tokens).expect("forward");
    logits.to_vec()
}
