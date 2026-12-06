use std::io::Write;
use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use clap::Parser;
use geppetto::generate::{GenerationConfig, Generator, StopReason, Utf8Stream};
use geppetto::gguf::GgufFile;
use geppetto::gpt2::Gpt2Model;
use geppetto::sampling::{Greedy, Sampler, Stochastic, StochasticConfig};
use geppetto::tokenizer::{TokenId, Tokenizer};

/// Generate text with a GPT-2 GGUF model.
#[derive(Parser)]
struct Cli {
    /// Path to the GGUF model.
    model: PathBuf,
    /// Prompt to continue. Empty starts from the end-of-text token.
    #[arg(short, long, default_value = "")]
    prompt: String,
    /// Maximum number of tokens to generate.
    #[arg(short = 'n', long, default_value_t = 64)]
    max_tokens: usize,
    /// Sampling temperature; 0 is greedy.
    #[arg(long, default_value_t = 0.8)]
    temp: f32,
    /// Keep only the k most likely tokens; 0 disables.
    #[arg(long, default_value_t = 40)]
    top_k: usize,
    /// Keep the most likely tokens up to a cumulative probability of p.
    #[arg(long, default_value_t = 0.95)]
    top_p: f32,
    /// Seed for the sampler.
    #[arg(long, default_value_t = 42)]
    seed: u64,
    /// Keep generating past the end-of-text token.
    #[arg(long)]
    ignore_eos: bool,
}

#[hotpath::main]
fn main() -> ExitCode {
    let args = Cli::parse();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("generate: {}: {error}", args.model.display());
            ExitCode::FAILURE
        }
    }
}

fn run(args: &Cli) -> Result<(), Box<dyn std::error::Error>> {
    let file = GgufFile::open(&args.model)?;
    let model = Gpt2Model::from_gguf(&file)?;
    let tokenizer = Tokenizer::from_gguf(&file)?;
    let eos = tokenizer.vocab().eos();

    let mut prompt_tokens = tokenizer.encode(&args.prompt)?;
    let is_prompt_empty = prompt_tokens.is_empty();
    if is_prompt_empty {
        prompt_tokens.push(eos);
    }

    let is_eos_honored = !args.ignore_eos;
    let stop_token = is_eos_honored.then_some(eos);
    let config = GenerationConfig {
        max_new_tokens: args.max_tokens,
        eos: stop_token,
    };
    let is_greedy = args.temp <= 0.0;
    if is_greedy {
        return stream_generation(args, &model, &tokenizer, &prompt_tokens, config, Greedy);
    }
    let stochastic_config = args.stochastic_config();
    let sampler = Stochastic::new(stochastic_config)?;
    stream_generation(args, &model, &tokenizer, &prompt_tokens, config, sampler)
}

/// Streams generated text to stdout as it is sampled, then reports throughput on stderr.
fn stream_generation<S: Sampler>(
    args: &Cli,
    model: &Gpt2Model,
    tokenizer: &Tokenizer,
    prompt_tokens: &[TokenId],
    config: GenerationConfig,
    sampler: S,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut generator = Generator::new(model, sampler, config, prompt_tokens)?;

    let hparams = model.hparams();
    let n_vocab = model.weights().vocabulary_size();
    eprintln!(
        "model: {} layers, n_embd {}, n_ctx {}, vocab {n_vocab}",
        hparams.n_layer, hparams.n_embd, hparams.n_ctx,
    );
    let n_prompt = prompt_tokens.len();
    eprintln!("prompt: {n_prompt} tokens\n");

    let mut stdout = std::io::stdout();
    write!(stdout, "{}", args.prompt)?;
    stdout.flush()?;

    let mut stream = Utf8Stream::new();
    let mut complete_text = String::new();
    let mut token_bytes = Vec::new();
    let mut n_generated = 0usize;
    let started = Instant::now();

    while let Some(token) = generator.next_token()? {
        token_bytes.clear();
        tokenizer.decode_into(&[token], &mut token_bytes)?;
        complete_text.clear();
        stream.push(&token_bytes, &mut complete_text);

        write!(stdout, "{complete_text}")?;
        stdout.flush()?;
        n_generated += 1;
    }
    complete_text.clear();
    stream.finish(&mut complete_text);
    write!(stdout, "{complete_text}")?;
    writeln!(stdout)?;
    stdout.flush()?;

    let elapsed_secs = started.elapsed().as_secs_f64();
    let stop_reason_label = match generator.stop_reason() {
        Some(StopReason::Eos) => "end of text",
        Some(StopReason::MaxTokens) => "token limit",
        Some(StopReason::ContextFull) => "context full",
        None => "unfinished",
    };
    let per_second = n_generated as f64 / elapsed_secs.max(f64::EPSILON);
    eprintln!(
        "\n{n_generated} tokens in {elapsed_secs:.2}s ({per_second:.1} tok/s), stopped: {stop_reason_label}"
    );
    Ok(())
}

impl Cli {
    fn stochastic_config(&self) -> StochasticConfig {
        StochasticConfig {
            temperature: self.temp,
            top_k: self.top_k,
            top_p: self.top_p,
            min_keep: NonZeroUsize::MIN,
            seed: self.seed,
        }
    }
}
