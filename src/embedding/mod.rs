//! Embeddings.
//!
//! [`Embedder`] is the plug point: bring your own model (ONNX, candle, a remote
//! API, …) by implementing this trait. The library ships [`HashingEmbedder`], a
//! fast, deterministic, dependency-free embedder so the database is usable
//! out of the box and in tests without downloading a model.

mod hashing;
pub use hashing::HashingEmbedder;

#[cfg(feature = "candle")]
mod sentence_transformer;
#[cfg(feature = "candle")]
pub use sentence_transformer::SentenceTransformer;

use crate::error::Result;

/// Turns text into fixed-length vectors.
pub trait Embedder: Send + Sync {
    /// Dimensionality of the produced vectors.
    fn dim(&self) -> usize;

    /// Embed a single string.
    fn embed(&self, text: &str) -> Result<Vec<f32>>;

    /// Embed a batch. Takes borrowed `&str`s so callers needn't copy their
    /// corpus. The default implementation embeds in parallel; real model
    /// backends should override this to use true batched inference.
    fn embed_batch(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        use rayon::prelude::*;
        texts.par_iter().map(|&t| self.embed(t)).collect()
    }
}
