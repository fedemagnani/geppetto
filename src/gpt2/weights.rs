use crate::gguf::{GgufError, GgufFile};
use crate::gpt2::{Gpt2Operators, HParams, ModelError};
use crate::tensor::attention::Attention;
use crate::tensor::ffn::Ffn;
use crate::tensor::linear::Linear;
use crate::tensor::{Shape, WeightTensor};

/// Holds one transformer block: its norm weights and its operators of `O`, the projections and feed-forward block bound to their weights.
pub struct Gpt2TransformerWeights<O: Gpt2Operators> {
    pub attn_norm_w: WeightTensor,
    pub attn_norm_b: WeightTensor,
    pub attn_qkv: O::Linear,
    pub attention: O::Attention,
    pub attn_out: O::Linear,
    pub ffn_norm_w: WeightTensor,
    pub ffn_norm_b: WeightTensor,
    pub ffn: O::Ffn,
}

/// Holds all GPT-2 weights, every non-norm, non-embedding one bound into the operators of `O`.
pub struct Gpt2Weights<O: Gpt2Operators> {
    /// Token embeddings `[n_vocab, n_embd]`, kept raw for the row lookup.
    pub token_embd: WeightTensor,
    /// Positional embeddings `[n_ctx, n_embd]`, added to the token embeddings.
    pub pos_embd: WeightTensor,
    pub output_norm_w: WeightTensor,
    pub output_norm_b: WeightTensor,
    /// Bias-free unembedding `[n_vocab, n_embd]`, tied to `token_embd` when the file omits `output.weight`.
    pub output: O::Linear,
    /// Transformer blocks, in evaluation order.
    pub layers: Vec<Gpt2TransformerWeights<O>>,
}

const TOKEN_EMBD: &str = "token_embd.weight";

impl<O: Gpt2Operators> Gpt2Weights<O> {
    /// Loads all weights from a GGUF file, binding the projections and feed-forward blocks into the operators of `O`.
    #[hotpath::measure]
    pub fn from_gguf(file: &GgufFile, hparams: &HParams) -> Result<Gpt2Weights<O>, ModelError> {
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
        let output = match output_info {
            Some(_output_info) => load_weight(file, "output.weight", n_vocab, n_embd)?,
            None => token_embd.clone(),
        };
        let output = O::Linear::bind(output, None);

        let mut layers = Vec::with_capacity(hparams.n_layer);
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
            let layer = Gpt2TransformerWeights {
                attn_norm_w,
                attn_norm_b,
                attn_qkv,
                attention,
                attn_out,
                ffn_norm_w,
                ffn_norm_b,
                ffn,
            };
            layers.push(layer);
        }

        Ok(Gpt2Weights {
            token_embd,
            pos_embd,
            output_norm_w,
            output_norm_b,
            output,
            layers,
        })
    }

    /// Returns the most scratch any operator asks for: `n_ctx` rows (and positions, for attention) per block operator, one row for the last-position unembed.
    pub fn max_operator_scratch_len(&self, n_ctx: usize) -> usize {
        let unembed_scratch_len = self.output.scratch_len(1);
        let block_scratch_lens = self.layers.iter().flat_map(|layer| {
            [
                layer.attn_qkv.scratch_len(n_ctx),
                layer.attention.scratch_len(n_ctx, n_ctx),
                layer.attn_out.scratch_len(n_ctx),
                layer.ffn.scratch_len(n_ctx),
            ]
        });
        block_scratch_lens.fold(unembed_scratch_len, usize::max)
    }

    /// Returns the vocabulary size, the token embedding's row count.
    pub fn n_vocab(&self) -> usize {
        self.token_embd.rows()
    }
}

/// Loads the GGUF tensor `name` as a [`WeightTensor`], rejecting any shape but `[want_rows, want_cols]`.
fn load_weight(
    file: &GgufFile,
    name: &str,
    want_rows: usize,
    want_cols: usize,
) -> Result<WeightTensor, ModelError> {
    let info = file
        .tensor(name)
        .ok_or_else(|| GgufError::TensorNotFound(name.into()))?;
    let dtype = info
        .dtype()
        .ok_or_else(|| GgufError::UnsupportedTensorType {
            name: name.into(),
            type_id: info.type_id(),
        })?;
    let got = info.dims_to_shape();
    let want = Shape::new(want_rows, want_cols);
    let is_diff_shape = got != want;
    if is_diff_shape {
        return Err(ModelError::ShapeMismatch {
            name: name.into(),
            got,
            want,
        });
    }
    let bytes = file.tensor_data(name)?;
    let weight = WeightTensor::from_gguf_bytes(dtype, got, bytes)?;
    Ok(weight)
}
