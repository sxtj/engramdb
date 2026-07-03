//! Transformer-based sentence embeddings via [candle](https://github.com/huggingface/candle).
//!
//! Loads a BERT-family sentence-transformer (default:
//! `sentence-transformers/all-MiniLM-L6-v2`, 384-dim) and produces semantic
//! embeddings: model weights, config and tokenizer are fetched from the Hugging
//! Face Hub on first use and cached locally. Embeddings use masked mean pooling
//! over token states followed by L2 normalisation — the standard
//! sentence-transformers recipe.
//!
//! Enable with the `candle` cargo feature. Runs on CPU by default.

use super::Embedder;
use crate::error::{Result, VdbError};

use candle_core::{Device, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::bert::{BertModel, Config, DTYPE};
use hf_hub::{api::sync::Api, Repo, RepoType};
use tokenizers::{PaddingParams, PaddingStrategy, Tokenizer};

fn model_err<E: std::fmt::Display>(e: E) -> VdbError {
    VdbError::Model(e.to_string())
}

pub struct SentenceTransformer {
    model: BertModel,
    tokenizer: Tokenizer,
    device: Device,
    dim: usize,
    /// Truncate inputs to this many tokens (model's max position embeddings).
    max_len: usize,
}

impl SentenceTransformer {
    /// Load `sentence-transformers/all-MiniLM-L6-v2` on CPU. Downloads and
    /// caches the model on first call.
    pub fn new() -> Result<Self> {
        Self::from_hub("sentence-transformers/all-MiniLM-L6-v2", None, Device::Cpu)
    }

    /// Load any BERT-family sentence-transformer from the Hugging Face Hub.
    ///
    /// * `model_id` — e.g. `"sentence-transformers/all-MiniLM-L6-v2"`.
    /// * `revision` — git ref/branch/tag, or `None` for `main`.
    /// * `device`  — `Device::Cpu` or a CUDA/Metal device.
    pub fn from_hub(model_id: &str, revision: Option<&str>, device: Device) -> Result<Self> {
        let api = Api::new().map_err(model_err)?;
        let repo = Repo::with_revision(
            model_id.to_string(),
            RepoType::Model,
            revision.unwrap_or("main").to_string(),
        );
        let api = api.repo(repo);

        let config_path = api.get("config.json").map_err(model_err)?;
        let tokenizer_path = api.get("tokenizer.json").map_err(model_err)?;
        // Prefer safetensors; fall back to the PyTorch checkpoint.
        let (weights_path, is_pth) = match api.get("model.safetensors") {
            Ok(p) => (p, false),
            Err(_) => (api.get("pytorch_model.bin").map_err(model_err)?, true),
        };

        let config: Config = serde_json::from_slice(
            &std::fs::read(config_path)?,
        )
        .map_err(model_err)?;

        let mut tokenizer = Tokenizer::from_file(tokenizer_path).map_err(model_err)?;
        tokenizer.with_padding(Some(PaddingParams {
            strategy: PaddingStrategy::BatchLongest,
            ..Default::default()
        }));

        let vb = if is_pth {
            VarBuilder::from_pth(&weights_path, DTYPE, &device).map_err(model_err)?
        } else {
            // Safety: the file is a trusted, memory-mapped safetensors archive.
            unsafe {
                VarBuilder::from_mmaped_safetensors(&[weights_path], DTYPE, &device)
                    .map_err(model_err)?
            }
        };

        let dim = config.hidden_size;
        let max_len = config.max_position_embeddings;
        let model = BertModel::load(vb, &config).map_err(model_err)?;

        Ok(SentenceTransformer {
            model,
            tokenizer,
            device,
            dim,
            max_len,
        })
    }

    /// Run the model over a batch and return masked-mean-pooled, L2-normalised
    /// embeddings as rows.
    fn forward(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        let encodings = self
            .tokenizer
            .encode_batch(texts.to_vec(), true)
            .map_err(model_err)?;

        // Build (batch, seq_len) tensors for ids and attention mask, truncating
        // to the model's maximum sequence length.
        let mut id_rows = Vec::with_capacity(encodings.len());
        let mut mask_rows = Vec::with_capacity(encodings.len());
        for enc in &encodings {
            let ids = enc.get_ids();
            let mask = enc.get_attention_mask();
            let take = ids.len().min(self.max_len);
            id_rows.push(Tensor::new(&ids[..take], &self.device).map_err(model_err)?);
            mask_rows.push(Tensor::new(&mask[..take], &self.device).map_err(model_err)?);
        }

        let token_ids = Tensor::stack(&id_rows, 0).map_err(model_err)?;
        let attention_mask = Tensor::stack(&mask_rows, 0).map_err(model_err)?;
        let token_type_ids = token_ids.zeros_like().map_err(model_err)?;

        // (batch, seq_len, hidden)
        let hidden = self
            .model
            .forward(&token_ids, &token_type_ids, Some(&attention_mask))
            .map_err(model_err)?;

        // Masked mean pooling: sum token states weighted by the mask, divide by
        // the number of real (non-padding) tokens.
        let mask_f = attention_mask
            .to_dtype(DTYPE)
            .map_err(model_err)?
            .unsqueeze(2)
            .map_err(model_err)?; // (batch, seq_len, 1)
        let summed = hidden
            .broadcast_mul(&mask_f)
            .map_err(model_err)?
            .sum(1)
            .map_err(model_err)?; // (batch, hidden)
        let counts = mask_f.sum(1).map_err(model_err)?; // (batch, 1)
        let mean = summed.broadcast_div(&counts).map_err(model_err)?;

        // L2 normalise each row.
        let norm = mean
            .sqr()
            .map_err(model_err)?
            .sum_keepdim(1)
            .map_err(model_err)?
            .sqrt()
            .map_err(model_err)?;
        let normalized = mean.broadcast_div(&norm).map_err(model_err)?;

        normalized.to_vec2::<f32>().map_err(model_err)
    }
}

impl Embedder for SentenceTransformer {
    fn dim(&self) -> usize {
        self.dim
    }

    fn embed(&self, text: &str) -> Result<Vec<f32>> {
        if text.trim().is_empty() {
            return Err(VdbError::EmptyInput);
        }
        let mut rows = self.forward(&[text])?;
        Ok(rows.pop().unwrap_or_default())
    }

    /// True batched inference: one forward pass over the whole batch (padded to
    /// the longest sequence), which is far more efficient than per-item calls.
    fn embed_batch(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        self.forward(texts)
    }
}
