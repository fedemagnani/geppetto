check:
    cargo fmt --check
    cargo clippy -- -D warnings
    cargo test

# Model used by `run`, overridable per-invocation: `just model=path/to.gguf run ...`.
model := "models/gpt2/weights/gpt2-f16.gguf"

# Generate text, forwarding every argument: `just run -p "Once upon a time" -n 40`.
[positional-arguments]
run *args:
    cargo run --release --bin generate --features hotpath,hotpath-alloc -- {{model}} "$@"

# Profile per-function timing and allocations; never record these as KPIs.
bench:
    cargo run --release --features hotpath,hotpath-alloc --bin bench -- {{model}}
