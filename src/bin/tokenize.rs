use std::path::PathBuf;
use std::process::ExitCode;

use clap::Parser;
use geppetto::gguf::GgufFile;
use geppetto::tokenizer::Tokenizer;

/// Encode text with a GGUF vocab and print the token ids.
#[derive(Parser)]
struct Cli {
    /// Path to a GGUF file with a gpt2 tokenizer.
    model: PathBuf,
    /// Text to encode.
    text: String,
}

fn main() -> ExitCode {
    let args = Cli::parse();
    match print_token_ids(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            let model_path = args.model.display();
            eprintln!("tokenize: {model_path}: {err}");
            ExitCode::FAILURE
        }
    }
}

fn print_token_ids(args: &Cli) -> Result<(), Box<dyn std::error::Error>> {
    let file = GgufFile::open(&args.model)?;
    let tokenizer = Tokenizer::from_gguf(&file)?;

    let ids = tokenizer.encode(&args.text)?;
    let n_tokens = ids.len();
    println!("{n_tokens} tokens");
    for &id in &ids {
        let token_text = tokenizer.decode_lossy(&[id])?;
        println!("  {id:>6} -> {token_text:?}");
    }
    let round_trip = tokenizer.decode_lossy(&ids)?;
    println!("round trip: {round_trip:?}");
    Ok(())
}
