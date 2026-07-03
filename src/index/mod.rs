//! Vector indexes.
//!
//! Two implementations are provided behind the [`VectorIndex`] trait:
//!
//! * [`FlatIndex`] — exact brute-force search, parallelised with rayon. Best
//!   for up to ~100k vectors or when perfect recall is required.
//! * [`HnswIndex`] — approximate nearest-neighbour search via HNSW graphs.
//!   Sub-linear query time; scales to millions of vectors.
//!
//! Both store vectors in a shared [`VectorStore`](crate::store::VectorStore),
//! so both support stable ids, deletion/tombstoning, and optional int8
//! quantization.

mod bm25;
mod flat;
mod hnsw;

pub use bm25::Bm25Index;
pub use flat::FlatIndex;
pub use hnsw::{HnswConfig, HnswIndex};

use crate::distance::Metric;
use crate::error::Result;
use serde::{Deserialize, Serialize};

/// A search hit: the stored vector's id and its similarity score (larger =
/// closer, regardless of metric).
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct Neighbor {
    pub id: u64,
    pub score: f32,
}

/// Common interface over the index implementations.
pub trait VectorIndex {
    /// Vector dimensionality this index was built for.
    fn dim(&self) -> usize;

    /// Distance metric in use.
    fn metric(&self) -> Metric;

    /// Number of live vectors currently stored.
    fn len(&self) -> usize;

    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Whether `id` is present (and live).
    fn contains(&self, id: u64) -> bool;

    /// Insert a vector under `id`. The vector length must equal [`dim`].
    /// For cosine metric the vector is normalised internally. Errors if `id`
    /// already exists.
    fn add(&mut self, id: u64, vector: Vec<f32>) -> Result<()>;

    /// Remove the vector with `id`. Returns whether it existed.
    fn remove(&mut self, id: u64) -> Result<bool>;

    /// Reclaim space from tombstoned entries, rebuilding internal structures.
    fn compact(&mut self);

    /// Return the `k` nearest *live* neighbours to `query`, best first.
    fn search(&self, query: &[f32], k: usize) -> Result<Vec<Neighbor>>;

    /// Similarity between two stored vectors, by external id (larger = more
    /// similar). `None` if either id is absent. Used by vector-space reranking
    /// (e.g. MMR) so it needn't re-embed.
    fn similarity(&self, a: u64, b: u64) -> Option<f32>;
}
