//! Builds a tiny GPT-2 with seeded random weights and serializes it to GGUF bytes.

use crate::gguf::test::fixtures::FixtureBuilder;
use crate::gguf::{GgufFile, Value};
use crate::gpt2::Gpt2Model;
use crate::tensor::test::Rng;

const F32_TYPE_ID: u32 = 0;

/// Loads the small tiny model through the full GGUF path, with the default operators.
pub fn load_tiny_model(include_output: bool) -> Gpt2Model {
    let file = tiny_gguf_file(include_output);
    Gpt2Model::from_gguf(&file).expect("tiny gguf loads")
}

/// Generates the small tiny model's seeded weights and parses them back as a GGUF file, so any operator set can load the same weights.
pub fn tiny_gguf_file(include_output: bool) -> GgufFile {
    let config = TinyConfig::small();
    let data = TinyModelData::generate(config, 0xC0FFEE);
    let bytes = data.to_gguf(include_output);
    GgufFile::from_bytes(bytes).expect("tiny gguf parses")
}

/// Sizes the tiny model: GPT-2's hyperparameters plus the vocab length.
#[derive(Clone, Copy)]
pub struct TinyConfig {
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_head: usize,
    pub n_ff: usize,
    pub n_ctx: usize,
    pub n_vocab: usize,
    pub eps: f32,
}

impl TinyConfig {
    pub fn small() -> TinyConfig {
        TinyConfig {
            n_layer: 2,
            n_embd: 8,
            n_head: 2,
            n_ff: 16,
            n_ctx: 16,
            n_vocab: 11,
            eps: 1e-5,
        }
    }
}

/// Holds one tiny transformer block's raw weight values.
struct LayerData {
    attn_norm_w: Vec<f32>,
    attn_norm_b: Vec<f32>,
    attn_qkv_w: Vec<f32>,
    attn_qkv_b: Vec<f32>,
    attn_out_w: Vec<f32>,
    attn_out_b: Vec<f32>,
    ffn_norm_w: Vec<f32>,
    ffn_norm_b: Vec<f32>,
    ffn_up_w: Vec<f32>,
    ffn_up_b: Vec<f32>,
    ffn_down_w: Vec<f32>,
    ffn_down_b: Vec<f32>,
}

/// Holds all tiny tensor data, generated once so `output.weight` can reuse `token_embd`.
pub struct TinyModelData {
    pub config: TinyConfig,
    token_embd: Vec<f32>,
    pos_embd: Vec<f32>,
    output_norm_w: Vec<f32>,
    output_norm_b: Vec<f32>,
    layers: Vec<LayerData>,
}

impl TinyModelData {
    pub fn generate(config: TinyConfig, seed: u64) -> TinyModelData {
        let mut rng = Rng::new(seed);
        let mut random_values = |len: usize| {
            (0..len)
                .map(|_value_index| rng.next_f32(0.2))
                .collect::<Vec<f32>>()
        };
        let (n_embd, n_ff) = (config.n_embd, config.n_ff);

        let token_embd = random_values(config.n_vocab * n_embd);
        let pos_embd = random_values(config.n_ctx * n_embd);
        let output_norm_w = random_values(n_embd);
        let output_norm_b = random_values(n_embd);
        let layers = (0..config.n_layer)
            .map(|_layer_index| {
                let attn_norm_w = random_values(n_embd);
                let attn_norm_b = random_values(n_embd);
                let attn_qkv_w = random_values(3 * n_embd * n_embd);
                let attn_qkv_b = random_values(3 * n_embd);
                let attn_out_w = random_values(n_embd * n_embd);
                let attn_out_b = random_values(n_embd);
                let ffn_norm_w = random_values(n_embd);
                let ffn_norm_b = random_values(n_embd);
                let ffn_up_w = random_values(n_ff * n_embd);
                let ffn_up_b = random_values(n_ff);
                let ffn_down_w = random_values(n_embd * n_ff);
                let ffn_down_b = random_values(n_embd);
                LayerData {
                    attn_norm_w,
                    attn_norm_b,
                    attn_qkv_w,
                    attn_qkv_b,
                    attn_out_w,
                    attn_out_b,
                    ffn_norm_w,
                    ffn_norm_b,
                    ffn_up_w,
                    ffn_up_b,
                    ffn_down_w,
                    ffn_down_b,
                }
            })
            .collect();

        TinyModelData {
            config,
            token_embd,
            pos_embd,
            output_norm_w,
            output_norm_b,
            layers,
        }
    }

    /// Drops every transformer block, keeping the metadata that still declares them.
    pub fn without_blocks(mut self) -> TinyModelData {
        self.layers.clear();
        self
    }

    /// Serializes to GGUF bytes, adding an explicit `output.weight` copy of `token_embd` when `include_output`.
    pub fn to_gguf(&self, include_output: bool) -> Vec<u8> {
        let config = self.config;
        let (n_embd, n_ff) = (config.n_embd, config.n_ff);
        let mut builder = FixtureBuilder::new()
            .kv("general.architecture", Value::String("gpt2".into()))
            .kv("gpt2.block_count", Value::U32(config.n_layer as u32))
            .kv("gpt2.context_length", Value::U32(config.n_ctx as u32))
            .kv("gpt2.embedding_length", Value::U32(n_embd as u32))
            .kv("gpt2.feed_forward_length", Value::U32(n_ff as u32))
            .kv(
                "gpt2.attention.head_count",
                Value::U32(config.n_head as u32),
            )
            .kv("gpt2.attention.layer_norm_epsilon", Value::F32(config.eps));

        let n_vocab = config.n_vocab;
        builder = add_weight(
            builder,
            "token_embd.weight",
            n_vocab,
            n_embd,
            &self.token_embd,
        );
        builder = add_weight(
            builder,
            "position_embd.weight",
            config.n_ctx,
            n_embd,
            &self.pos_embd,
        );
        builder = add_weight(
            builder,
            "output_norm.weight",
            1,
            n_embd,
            &self.output_norm_w,
        );
        builder = add_weight(builder, "output_norm.bias", 1, n_embd, &self.output_norm_b);
        if include_output {
            builder = add_weight(builder, "output.weight", n_vocab, n_embd, &self.token_embd);
        }
        for (layer_index, layer) in self.layers.iter().enumerate() {
            let add_block_weight =
                |builder: FixtureBuilder, suffix: &str, rows: usize, cols: usize, data: &[f32]| {
                    let name = format!("blk.{layer_index}.{suffix}");
                    add_weight(builder, &name, rows, cols, data)
                };
            builder = add_block_weight(builder, "attn_norm.weight", 1, n_embd, &layer.attn_norm_w);
            builder = add_block_weight(builder, "attn_norm.bias", 1, n_embd, &layer.attn_norm_b);
            builder = add_block_weight(
                builder,
                "attn_qkv.weight",
                3 * n_embd,
                n_embd,
                &layer.attn_qkv_w,
            );
            builder = add_block_weight(builder, "attn_qkv.bias", 1, 3 * n_embd, &layer.attn_qkv_b);
            builder = add_block_weight(
                builder,
                "attn_output.weight",
                n_embd,
                n_embd,
                &layer.attn_out_w,
            );
            builder = add_block_weight(builder, "attn_output.bias", 1, n_embd, &layer.attn_out_b);
            builder = add_block_weight(builder, "ffn_norm.weight", 1, n_embd, &layer.ffn_norm_w);
            builder = add_block_weight(builder, "ffn_norm.bias", 1, n_embd, &layer.ffn_norm_b);
            builder = add_block_weight(builder, "ffn_up.weight", n_ff, n_embd, &layer.ffn_up_w);
            builder = add_block_weight(builder, "ffn_up.bias", 1, n_ff, &layer.ffn_up_b);
            builder = add_block_weight(builder, "ffn_down.weight", n_embd, n_ff, &layer.ffn_down_w);
            builder = add_block_weight(builder, "ffn_down.bias", 1, n_embd, &layer.ffn_down_b);
        }
        builder.build()
    }
}

/// Adds an F32 weight tensor with GGUF dims `[cols, rows]`, or `[cols]` for a single row.
fn add_weight(
    builder: FixtureBuilder,
    name: &str,
    rows: usize,
    cols: usize,
    data: &[f32],
) -> FixtureBuilder {
    assert_eq!(data.len(), rows * cols, "tiny weight {name} size");
    let dims = if rows == 1 {
        vec![cols as u64]
    } else {
        vec![cols as u64, rows as u64]
    };
    let bytes = data.iter().flat_map(|value| value.to_le_bytes()).collect();
    builder.tensor(name, &dims, F32_TYPE_ID, bytes)
}
