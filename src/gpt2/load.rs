//! Loads a GPT-2 model from GGUF: tensor names, shape checks, the tied unembedding, and binding weights into operators.

use crate::gguf::{GgufError, GgufFile};
use crate::gpt2::{Gpt2Model, Gpt2Operators, Gpt2TransformerBlock, HParams, ModelError};
use crate::tensor::causal_attention::Attention;
use crate::tensor::ffn::Ffn;
use crate::tensor::linear::Linear;
use crate::tensor::{Shape, WeightTensor};

const TOKEN_EMBD: &str = "token_embd.weight";

impl<O: Gpt2Operators> Gpt2Model<O> {
    /// Loads the model from a GGUF file: reads the hyperparameters, then binds every projection, attention and feed-forward block into the operators of `O`.
    #[hotpath::measure]
    pub fn from_gguf(file: &GgufFile) -> Result<Gpt2Model<O>, ModelError> {
        let hparams = HParams::from_gguf(file)?;
        let n_embd = hparams.n_embd;
        let n_ff = hparams.n_ff;

        let token_embd_info = file
            .tensor(TOKEN_EMBD)
            .ok_or_else(|| GgufError::TensorNotFound(TOKEN_EMBD.into()))?;
        let n_vocab = token_embd_info.dims_to_shape().rows();
        let token_embd = load_weight(file, TOKEN_EMBD, n_vocab, n_embd)?;

        let pos_embd = load_weight(file, "position_embd.weight", hparams.n_ctx, n_embd)?;
        let output_norm_w = load_weight(file, "output_norm.weight", 1, n_embd)?;
        let output_norm_b = load_weight(file, "output_norm.bias", 1, n_embd)?;
        let output_info = file.tensor("output.weight");
        let unembed_weight = match output_info {
            Some(_output_info) => load_weight(file, "output.weight", n_vocab, n_embd)?,
            None => token_embd.clone(),
        };
        let unembed = O::Linear::bind(unembed_weight, None);

        let mut blocks = Vec::with_capacity(hparams.n_layer);
        for layer_index in 0..hparams.n_layer {
            let load_block_weight = |suffix: &str, rows: usize, cols: usize| {
                let name = format!("blk.{layer_index}.{suffix}");
                load_weight(file, &name, rows, cols)
            };
            let attn_norm_w = load_block_weight("attn_norm.weight", 1, n_embd)?;
            let attn_norm_b = load_block_weight("attn_norm.bias", 1, n_embd)?;
            let attn_qkv_w = load_block_weight("attn_qkv.weight", 3 * n_embd, n_embd)?;
            let attn_qkv_b = load_block_weight("attn_qkv.bias", 1, 3 * n_embd)?;
            let attn_out_w = load_block_weight("attn_output.weight", n_embd, n_embd)?;
            let attn_out_b = load_block_weight("attn_output.bias", 1, n_embd)?;
            let ffn_norm_w = load_block_weight("ffn_norm.weight", 1, n_embd)?;
            let ffn_norm_b = load_block_weight("ffn_norm.bias", 1, n_embd)?;
            let ffn_up_w = load_block_weight("ffn_up.weight", n_ff, n_embd)?;
            let ffn_up_b = load_block_weight("ffn_up.bias", 1, n_ff)?;
            let ffn_down_w = load_block_weight("ffn_down.weight", n_embd, n_ff)?;
            let ffn_down_b = load_block_weight("ffn_down.bias", 1, n_embd)?;
            let attn_qkv = O::Linear::bind(attn_qkv_w, Some(attn_qkv_b));
            let attention = O::Attention::new(hparams.n_head);
            let attn_out = O::Linear::bind(attn_out_w, Some(attn_out_b));
            let ffn = O::Ffn::bind(ffn_up_w, ffn_up_b, ffn_down_w, ffn_down_b);
            let block = Gpt2TransformerBlock {
                attn_norm_w,
                attn_norm_b,
                attn_qkv,
                attention,
                attn_out,
                ffn_norm_w,
                ffn_norm_b,
                ffn,
            };
            blocks.push(block);
        }

        Ok(Gpt2Model {
            hparams,
            token_embd,
            pos_embd,
            output_norm_w,
            output_norm_b,
            unembed,
            blocks,
        })
    }
}

/// Loads the GGUF tensor `name` as a [`WeightTensor`], rejecting any shape but `[want_rows, want_cols]`.
fn load_weight(
    file: &GgufFile,
    name: &str,
    want_rows: usize,
    want_cols: usize,
) -> Result<WeightTensor, ModelError> {
    let weight = file.weight_tensor(name)?;
    let got = weight.shape();
    let want = Shape::new(want_rows, want_cols);
    let is_diff_shape = got != want;
    if is_diff_shape {
        return Err(ModelError::ShapeMismatch {
            name: name.into(),
            got,
            want,
        });
    }
    Ok(weight)
}
