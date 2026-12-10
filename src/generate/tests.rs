use crate::generate::{GenerateError, GenerationConfig, Generator, StopReason};
use crate::gpt2::test::tiny::load_tiny_model;
use crate::sampling::{Greedy, Sampler};
use crate::tokenizer::TokenId;

#[test]
fn the_first_token_is_sampled_from_the_last_prompt_position() {
    let model = load_tiny_model(true);
    let prompt = [3, 1, 4];

    let config = GenerationConfig::new(1);
    let mut generator = Generator::new(&model, Greedy, config, &prompt).unwrap();
    let generated_token = generator.next().transpose().unwrap();

    let mut sequence = model.new_sequence();
    let last_position_logits = model.forward(&mut sequence, &prompt).unwrap();
    let expected_token = Greedy.sample(last_position_logits).unwrap();
    assert_eq!(
        generated_token,
        Some(expected_token),
        "the prefill must sample from the logits of the prompt's last position"
    );
}

#[test]
fn generates_exactly_max_new_tokens() {
    let model = load_tiny_model(true);
    for max_new_tokens in [0, 1, 5] {
        let config = GenerationConfig::new(max_new_tokens);
        let mut generator = Generator::new(&model, Greedy, config, &[1, 2, 3]).unwrap();
        let tokens = generator.by_ref().collect::<Result<Vec<_>, _>>().unwrap();
        assert_eq!(
            tokens.len(),
            max_new_tokens,
            "without eos the run must emit exactly max_new_tokens"
        );
        assert_eq!(
            generator.stop_reason(),
            Some(StopReason::MaxTokens),
            "a run that hits max_new_tokens must say so"
        );
    }
}

#[test]
fn sampling_the_eos_token_stops_generation() {
    let model = load_tiny_model(true);
    // whatever greedy picks first becomes the stop token
    let probe_config = GenerationConfig::new(1);
    let mut probe = Generator::new(&model, Greedy, probe_config, &[1]).unwrap();
    let first_token = probe.next().expect("one token is allowed").unwrap();

    let eos_config = GenerationConfig::new(16).with_eos(first_token);
    let mut generator = Generator::new(&model, Greedy, eos_config, &[1]).unwrap();
    let tokens = generator.by_ref().collect::<Result<Vec<_>, _>>().unwrap();

    assert!(
        tokens.is_empty(),
        "the eos token must be consumed, not emitted"
    );
    assert_eq!(
        generator.stop_reason(),
        Some(StopReason::Eos),
        "a run ended by eos must say so"
    );
    assert_eq!(
        generator.n_generated(),
        1,
        "eos must count against max_new_tokens as a sampled token"
    );
}

#[test]
fn generation_stops_when_the_context_fills_up() {
    let model = load_tiny_model(true);
    let n_ctx = model.hparams().n_ctx;
    let prompt: Vec<TokenId> = (0..n_ctx as TokenId - 2)
        .map(|position| position % 11)
        .collect();

    let config = GenerationConfig::new(100);
    let mut generator = Generator::new(&model, Greedy, config, &prompt).unwrap();
    let tokens = generator.by_ref().collect::<Result<Vec<_>, _>>().unwrap();

    assert_eq!(
        tokens.len(),
        n_ctx - prompt.len() + 1,
        "every forward predicts a token, including the one filling the last slot"
    );
    assert_eq!(
        generator.stop_reason(),
        Some(StopReason::ContextFull),
        "a run that fills the window must say so"
    );
    assert_eq!(
        generator.sequence().n_past(),
        n_ctx,
        "decoding must feed one token per step until the window is full"
    );
}

#[test]
fn prompts_that_cannot_be_forwarded_are_rejected() {
    let model = load_tiny_model(true);
    let config = GenerationConfig::new(1);
    let empty_prompt_result = Generator::new(&model, Greedy, config, &[]);
    let is_empty_prompt_rejected = matches!(empty_prompt_result, Err(GenerateError::EmptyPrompt));
    assert!(
        is_empty_prompt_rejected,
        "an empty prompt has no last position to sample from"
    );

    let n_ctx = model.hparams().n_ctx;
    let overlong_prompt = vec![1; n_ctx + 1];
    let overlong_prompt_result = Generator::new(&model, Greedy, config, &overlong_prompt);
    let is_overlong_prompt_rejected = matches!(
        overlong_prompt_result,
        Err(GenerateError::PromptTooLong { .. })
    );
    assert!(
        is_overlong_prompt_rejected,
        "a prompt longer than n_ctx cannot fit in the cache"
    );
}
