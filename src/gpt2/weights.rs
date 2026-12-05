use crate::gguf::{GgufError, GgufFile};
use crate::gpt2::{HParams, ModelError};
use crate::tensor::{MatmulNtKernel, WeightTensor};

/// The weights of one transformer block, with the four linear weights held in
/// the kernel's packed format ([`MatmulNtKernel::Weights`], produced once at
/// load). Raw linear weights are `[n_out, n_in]` (the ggml convention
/// [`crate::tensor::matmul_nt`] expects); norm weights and biases stay
/// [`WeightTensor`] single rows. F32 tensors borrow the file mapping, F16
/// ones are widened at load -- see [`WeightTensor`].
pub struct Gpt2TransformerWeights<K: MatmulNtKernel> {
    pub attn_norm_w: WeightTensor,
    pub attn_norm_b: WeightTensor,
    pub attn_qkv_w: K::Weights,
    pub attn_qkv_b: WeightTensor,
    pub attn_out_w: K::Weights,
    pub attn_out_b: WeightTensor,
    pub ffn_norm_w: WeightTensor,
    pub ffn_norm_b: WeightTensor,
    pub ffn_up_w: K::Weights,
    pub ffn_up_b: WeightTensor,
    pub ffn_down_w: K::Weights,
    pub ffn_down_b: WeightTensor,
}

/// All model weights. `output` is the unembedding; when the file omits
/// `output.weight` it is tied to `token_embd` (GPT-2 shares them, and the
/// clone shares storage rather than copying -- though a kernel whose pack is
/// not the identity then holds its own packed copy). `token_embd` stays raw:
/// the embedding lookup reads its rows directly, only the five matmul
/// weights go through [`MatmulNtKernel::pack`].
pub struct Gpt2Weights<K: MatmulNtKernel> {
    /// A matrix [vocabulary_size, embedding_dimension]: each row represents a vector embedding
    /// associated with a specific token.
    pub token_embd: WeightTensor,
    /// A matrix [context_length, embedding_dimension]: positional embeddings added to the \
    /// initial input embedding vectors.
    pub pos_embd: WeightTensor,
    pub output_norm_w: WeightTensor,
    pub output_norm_b: WeightTensor,
    /// A matrix [vocabulary_size, embedding_dimension]: this is needed to map each embedding vector
    /// into a vector having the same length of vocabulary size, so that it can be later turned into
    /// a discrete probability distribution to pick the next predicted token
    pub output: K::Weights,
    /// The transformer blocks used to transform embedding vectors
    pub layers: Vec<Gpt2TransformerWeights<K>>,
    /// Worst-case kernel scratch floats over the packed weights at a full-context prefill.
    pub kernel_scratch_len: usize,
}

const TOKEN_EMBD: &str = "token_embd.weight";

impl<K: MatmulNtKernel> Gpt2Weights<K> {
    #[hotpath::measure]
    pub fn from_gguf(
        file: &GgufFile,
        hp: &HParams,
        kernel: &K,
    ) -> Result<Gpt2Weights<K>, ModelError> {
        let e = hp.n_embd;
        let ff = hp.n_ff;
        let mut kernel_scratch_len = 0;
        let mut pack = |weight: WeightTensor| {
            let weight_scratch_len = kernel.scratch_len(hp.n_ctx, weight.cols(), weight.rows());
            kernel_scratch_len = kernel_scratch_len.max(weight_scratch_len);
            kernel.pack(weight)
        };

        // n_vocab is whatever row count the file gives the token embedding
        let token_embd_info = file
            .tensor(TOKEN_EMBD)
            .ok_or_else(|| GgufError::TensorNotFound(TOKEN_EMBD.into()))?;
        let n_vocab = token_embd_info.dims_to_shape().rows();
        let token_embd = load_weight(file, TOKEN_EMBD, n_vocab, e)?;

        let pos_embd = load_weight(file, "position_embd.weight", hp.n_ctx, e)?;
        let output_norm_w = load_weight(file, "output_norm.weight", 1, e)?;
        let output_norm_b = load_weight(file, "output_norm.bias", 1, e)?;
        let output = match file.tensor("output.weight") {
            Some(_output_info) => load_weight(file, "output.weight", n_vocab, e)?,
            None => token_embd.clone(), // tied unembedding
        };
        let output = pack(output);

        let mut layers = Vec::with_capacity(hp.n_layer);
        for il in 0..hp.n_layer {
            let name = |suffix: &str| format!("blk.{il}.{suffix}");
            let attn_norm_w = load_weight(file, &name("attn_norm.weight"), 1, e)?;
            let attn_norm_b = load_weight(file, &name("attn_norm.bias"), 1, e)?;
            // the query, key, value weight matrices are stacked one above the other
            let attn_qkv_w = load_weight(file, &name("attn_qkv.weight"), 3 * e, e)?;
            let attn_qkv_b = load_weight(file, &name("attn_qkv.bias"), 1, 3 * e)?;
            let attn_out_w = load_weight(file, &name("attn_output.weight"), e, e)?;
            let attn_out_b = load_weight(file, &name("attn_output.bias"), 1, e)?;
            let ffn_norm_w = load_weight(file, &name("ffn_norm.weight"), 1, e)?;
            let ffn_norm_b = load_weight(file, &name("ffn_norm.bias"), 1, e)?;
            let ffn_up_w = load_weight(file, &name("ffn_up.weight"), ff, e)?;
            let ffn_up_b = load_weight(file, &name("ffn_up.bias"), 1, ff)?;
            let ffn_down_w = load_weight(file, &name("ffn_down.weight"), e, ff)?;
            let ffn_down_b = load_weight(file, &name("ffn_down.bias"), 1, e)?;
            let attn_qkv_w = pack(attn_qkv_w);
            let attn_out_w = pack(attn_out_w);
            let ffn_up_w = pack(ffn_up_w);
            let ffn_down_w = pack(ffn_down_w);
            layers.push(Gpt2TransformerWeights {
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
            });
        }

        Ok(Gpt2Weights {
            token_embd,
            pos_embd,
            output_norm_w,
            output_norm_b,
            output,
            layers,
            kernel_scratch_len,
        })
    }

    pub fn vocabulary_size(&self) -> usize {
        self.token_embd.rows()
    }
}

/// Binds the GGUF tensor `name` as a [`WeightTensor`], rejecting any shape but `[want_rows, want_cols]`.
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
            type_id: info.type_id,
        })?;
    let shape = info.dims_to_shape();
    let is_diff_rows = shape.rows() != want_rows;
    let is_diff_cols = shape.cols() != want_cols;
    if is_diff_rows || is_diff_cols {
        return Err(ModelError::ShapeMismatch {
            name: name.into(),
            got_rows: shape.rows(),
            got_cols: shape.cols(),
            want_rows,
            want_cols,
        });
    }
    let bytes = file.tensor_data(name)?;
    let weight = WeightTensor::from_gguf_bytes(dtype, shape, bytes)?;
    Ok(weight)
}
