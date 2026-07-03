//! # engramdb
//!
//! An efficient, embedded vector database in pure Rust with built-in document
//! chunking for many file formats.
//!
//! ## Pipeline
//!
//! ```text
//!   document ──▶ chunker ──▶ embedder ──▶ index ──▶ search
//!   (any type)   (smart      (pluggable)   (flat or
//!                 splitting)               HNSW)
//! ```
//!
//! ## Quick start
//!
//! ```no_run
//! use engramdb::{VectorDb, IndexKind, Metric, HashingEmbedder};
//!
//! // 384-dim deterministic embedder (swap for a real model in production).
//! let embedder = HashingEmbedder::new(384);
//! let mut db = VectorDb::new(embedder, Metric::Cosine, IndexKind::Hnsw);
//!
//! db.add_file("README.md").unwrap();
//! db.add_text("Rust makes systems programming safe and fast.", "note").unwrap();
//!
//! for hit in db.search("memory safety in systems languages", 5).unwrap() {
//!     println!("{:.3}  {}  {}", hit.score, hit.chunk.source, hit.chunk.text);
//! }
//! ```
//!
//! ## Supported document types
//!
//! Plain text, Markdown, HTML, CSV/TSV, JSON, source code, and PDF (the last
//! few behind cargo features — see `Cargo.toml`). Unknown extensions fall back
//! to plain-text splitting.
//!
//! ## Bring your own embedder
//!
//! Implement [`Embedder`] over any model (candle, ONNX, a remote API). The
//! shipped [`HashingEmbedder`] needs no download and is deterministic, making
//! it ideal for tests and lexical search.

pub mod chunk;
pub mod db;
pub mod distance;
pub mod embedding;
pub mod error;
pub mod index;
pub mod retrieval;
pub mod store;

// Convenient flat re-exports.
pub use chunk::{chunk_document, Chunk, ChunkConfig, DocType, RecursiveSplitter, SplitConfig};
pub use db::{ArmHit, DbOptions, HybridExplain, HybridHit, IndexKind, SearchHit, VectorDb};
pub use retrieval::{
    Candidate, FusionMethod, HybridParams, RerankDoc, RerankMethod, Reranker,
};
pub use distance::Metric;
pub use embedding::{Embedder, HashingEmbedder};
#[cfg(feature = "candle")]
pub use embedding::SentenceTransformer;
pub use error::{Result, VdbError};
pub use index::{FlatIndex, HnswConfig, HnswIndex, Neighbor, VectorIndex};
pub use store::Quantization;
