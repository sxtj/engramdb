//! High-level vector database.
//!
//! [`VectorDb`] ties everything together: it owns an [`Embedder`], a vector
//! index, and the chunk payloads, and exposes a simple ingest → search API plus
//! deletes and updates.
//!
//! ## Concurrency
//!
//! The mutable state lives behind a `RwLock`, so a `VectorDb` is `Sync` and can
//! be shared across threads via `Arc`. Searches take a read lock and run
//! concurrently; inserts/deletes take a write lock. Embedding (the expensive
//! part) happens *outside* the lock, so concurrent searches don't serialise on
//! each other's model inference.

use crate::chunk::{chunk_document, Chunk, ChunkConfig, DocType};
use crate::distance::Metric;
use crate::embedding::Embedder;
use crate::error::{Result, VdbError};
use crate::index::{Bm25Index, FlatIndex, HnswConfig, HnswIndex, Neighbor, VectorIndex};
use crate::retrieval::{self, Candidate, HybridParams, RerankDoc, RerankMethod, Reranker};
use crate::store::Quantization;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::BufWriter;
use std::path::Path;
use std::sync::RwLock;

/// Which index implementation backs the database.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IndexKind {
    /// Exact brute-force search. Perfect recall.
    Flat,
    /// Approximate HNSW search. Sub-linear queries at scale.
    Hnsw,
}

/// Construction options for a [`VectorDb`].
#[derive(Clone, Debug)]
pub struct DbOptions {
    pub metric: Metric,
    pub index: IndexKind,
    pub quantization: Quantization,
    pub hnsw: HnswConfig,
}

impl Default for DbOptions {
    fn default() -> Self {
        DbOptions {
            metric: Metric::Cosine,
            index: IndexKind::Hnsw,
            quantization: Quantization::None,
            hnsw: HnswConfig::default(),
        }
    }
}

/// Serializable index backend. Kept as an enum (rather than `dyn`) so the whole
/// database can be (de)serialised straightforwardly.
#[derive(Serialize, Deserialize)]
enum Backend {
    Flat(FlatIndex),
    Hnsw(HnswIndex),
}

impl Backend {
    fn idx(&self) -> &dyn VectorIndex {
        match self {
            Backend::Flat(i) => i,
            Backend::Hnsw(i) => i,
        }
    }
    fn idx_mut(&mut self) -> &mut dyn VectorIndex {
        match self {
            Backend::Flat(i) => i,
            Backend::Hnsw(i) => i,
        }
    }
}

/// A search result: the matched chunk and its similarity score.
#[derive(Clone, Debug)]
pub struct SearchHit {
    pub id: u64,
    pub score: f32,
    pub chunk: Chunk,
}

/// Mutable, lock-protected state.
#[derive(Serialize, Deserialize)]
struct Inner {
    backend: Backend,
    /// Chunk payloads keyed by stable external id.
    chunks: HashMap<u64, Chunk>,
    next_id: u64,
    /// Lexical (BM25) index for hybrid search. `#[serde(default)]` so databases
    /// saved before hybrid search load with an empty index; it is rebuilt
    /// lazily from `chunks` on the first hybrid query.
    #[serde(default)]
    lexical: Bm25Index,
}

pub struct VectorDb<E: Embedder> {
    embedder: E,
    dim: usize,
    metric: Metric,
    inner: RwLock<Inner>,
    chunk_cfg: ChunkConfig,
}

impl<E: Embedder> VectorDb<E> {
    /// Create a database with default options for the given index kind.
    pub fn new(embedder: E, metric: Metric, kind: IndexKind) -> Self {
        Self::with_options(
            embedder,
            DbOptions {
                metric,
                index: kind,
                ..Default::default()
            },
        )
    }

    /// Create a database from explicit [`DbOptions`] (metric, index, int8
    /// quantization, HNSW tuning).
    pub fn with_options(embedder: E, opts: DbOptions) -> Self {
        let dim = embedder.dim();
        let backend = match opts.index {
            IndexKind::Flat => {
                Backend::Flat(FlatIndex::with_quantization(dim, opts.metric, opts.quantization))
            }
            IndexKind::Hnsw => Backend::Hnsw(HnswIndex::with_quantization(
                dim,
                opts.metric,
                opts.hnsw,
                opts.quantization,
            )),
        };
        VectorDb {
            embedder,
            dim,
            metric: opts.metric,
            inner: RwLock::new(Inner {
                backend,
                chunks: HashMap::new(),
                next_id: 0,
                lexical: Bm25Index::default(),
            }),
            chunk_cfg: ChunkConfig::default(),
        }
    }

    /// Override the chunking configuration (call before sharing across threads).
    pub fn with_chunk_config(mut self, cfg: ChunkConfig) -> Self {
        self.chunk_cfg = cfg;
        self
    }

    pub fn len(&self) -> usize {
        self.inner.read().unwrap().chunks.len()
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    pub fn dim(&self) -> usize {
        self.dim
    }
    pub fn metric(&self) -> Metric {
        self.metric
    }
    pub fn contains(&self, id: u64) -> bool {
        self.inner.read().unwrap().backend.idx().contains(id)
    }

    /// List distinct document sources with their chunk counts, sorted by source.
    /// Useful for a library/collection view.
    pub fn sources(&self) -> Vec<(String, usize)> {
        let inner = self.inner.read().unwrap();
        let mut counts: BTreeMap<String, usize> = BTreeMap::new();
        for c in inner.chunks.values() {
            *counts.entry(c.source.clone()).or_default() += 1;
        }
        counts.into_iter().collect()
    }

    /// Ingest already-formed chunks: embed and index them. Returns the stable
    /// ids assigned to each chunk (use them with [`remove`]/[`update_text`]).
    pub fn add_chunks(&self, chunks: Vec<Chunk>) -> Result<Vec<u64>> {
        if chunks.is_empty() {
            return Ok(Vec::new());
        }
        // Embed outside the lock — this is the expensive part. Borrow the chunk
        // texts rather than cloning the whole batch.
        let texts: Vec<&str> = chunks.iter().map(|c| c.text.as_str()).collect();
        let vectors = self.embedder.embed_batch(&texts)?;

        let mut inner = self.inner.write().unwrap();
        let mut ids = Vec::with_capacity(chunks.len());
        for (chunk, vector) in chunks.into_iter().zip(vectors) {
            let id = inner.next_id;
            inner.next_id += 1;
            inner.backend.idx_mut().add(id, vector)?;
            inner.lexical.add(id, &chunk.text);
            inner.chunks.insert(id, chunk);
            ids.push(id);
        }
        Ok(ids)
    }

    /// Chunk + ingest a raw document of a known type. Returns the chunk ids.
    pub fn add_document(&self, raw: &[u8], source: &str, doc_type: DocType) -> Result<Vec<u64>> {
        let chunks = chunk_document(raw, source, doc_type, &self.chunk_cfg)?;
        self.add_chunks(chunks)
    }

    /// Chunk + ingest a string as plain text.
    pub fn add_text(&self, text: &str, source: &str) -> Result<Vec<u64>> {
        self.add_document(text.as_bytes(), source, DocType::PlainText)
    }

    /// Read a file, infer its type from the extension, chunk and ingest it.
    ///
    /// This is additive: ingesting the same path twice produces duplicate
    /// chunks. Use [`replace_file`](Self::replace_file) when re-ingesting a
    /// document that may already be in the database.
    pub fn add_file(&self, path: impl AsRef<Path>) -> Result<Vec<u64>> {
        let path = path.as_ref();
        let raw = std::fs::read(path)?;
        let doc_type = DocType::from_path(path);
        let source = path.to_string_lossy().to_string();
        self.add_document(&raw, &source, doc_type)
    }

    /// Re-ingest a file, replacing any chunks previously ingested from the same
    /// path. Equivalent to [`remove_source`](Self::remove_source) followed by
    /// [`add_file`](Self::add_file), so a document is updated in place rather
    /// than duplicated. Returns the ids of the newly added chunks.
    ///
    /// Note: the remove and add take the write lock separately, so this is not
    /// atomic against a concurrent ingest of the *same* path — callers that
    /// ingest serially (the usual case) need not worry.
    pub fn replace_file(&self, path: impl AsRef<Path>) -> Result<Vec<u64>> {
        let path = path.as_ref();
        let source = path.to_string_lossy().to_string();
        self.remove_source(&source)?;
        self.add_file(path)
    }

    /// Remove a single chunk by id. Returns whether it existed.
    pub fn remove(&self, id: u64) -> Result<bool> {
        let mut inner = self.inner.write().unwrap();
        let existed = inner.backend.idx_mut().remove(id)?;
        inner.lexical.remove(id);
        inner.chunks.remove(&id);
        Ok(existed)
    }

    /// Remove every chunk whose `source` matches. Returns the count removed.
    /// Handy for deleting a whole document by its path/id.
    pub fn remove_source(&self, source: &str) -> Result<usize> {
        let mut inner = self.inner.write().unwrap();
        let ids: Vec<u64> = inner
            .chunks
            .iter()
            .filter(|(_, c)| c.source == source)
            .map(|(&id, _)| id)
            .collect();
        for id in &ids {
            inner.backend.idx_mut().remove(*id)?;
            inner.lexical.remove(*id);
            inner.chunks.remove(id);
        }
        Ok(ids.len())
    }

    /// Replace the text of an existing chunk: re-embed and re-index in place
    /// (the id is preserved). Returns whether the id existed.
    ///
    /// On the HNSW backend an update is a remove + add, and the old slot stays
    /// tombstoned in the graph until [`compact`](Self::compact). Call `compact`
    /// periodically if you update many chunks, to keep the graph from bloating.
    pub fn update_text(&self, id: u64, new_text: &str) -> Result<bool> {
        let vector = self.embedder.embed(new_text)?;
        let mut inner = self.inner.write().unwrap();
        if !inner.backend.idx().contains(id) {
            return Ok(false);
        }
        inner.backend.idx_mut().remove(id)?;
        inner.backend.idx_mut().add(id, vector)?;
        inner.lexical.add(id, new_text); // add() replaces an existing id
        if let Some(c) = inner.chunks.get_mut(&id) {
            c.text = new_text.to_string();
        }
        Ok(true)
    }

    /// Reclaim memory from tombstoned entries (rebuilds the index for HNSW).
    /// Worth calling after deleting a large fraction of the data.
    pub fn compact(&self) {
        self.inner.write().unwrap().backend.idx_mut().compact();
    }

    /// Embed `query` and return the top-`k` matching chunks.
    pub fn search(&self, query: &str, k: usize) -> Result<Vec<SearchHit>> {
        let q = self.embedder.embed(query)?;
        self.search_vector(&q, k)
    }

    /// Search using a pre-computed query vector (bypasses the embedder).
    pub fn search_vector(&self, query: &[f32], k: usize) -> Result<Vec<SearchHit>> {
        if query.len() != self.dim {
            return Err(VdbError::DimensionMismatch {
                expected: self.dim,
                got: query.len(),
            });
        }
        let inner = self.inner.read().unwrap();
        let neighbors = inner.backend.idx().search(query, k)?;
        Ok(hydrate(&inner.chunks, neighbors))
    }

    /// Hybrid retrieval: fuse dense (vector) and sparse (BM25) rankings and
    /// return the top-`k` chunks.
    ///
    /// Dense search captures semantic similarity; BM25 recovers exact-term
    /// matches (identifiers, rare tokens) that dense embeddings often miss.
    /// Hits below the per-arm relevance floors (`params.min_dense_score` /
    /// `params.min_sparse_score`) are dropped before fusion, so setting them to
    /// the caller's relevance floors preserves "nothing relevant" behaviour: a
    /// query with no semantic *and* no genuine lexical match fuses to an empty
    /// result rather than surfacing tangential chunks. Fusion and reranking are
    /// controlled by [`HybridParams`].
    pub fn search_hybrid(
        &self,
        query: &str,
        k: usize,
        params: &HybridParams,
    ) -> Result<Vec<SearchHit>> {
        Ok(self
            .search_hybrid_detailed(query, k, params)?
            .into_iter()
            .map(|h| h.hit)
            .collect())
    }

    /// Like [`search_hybrid`](Self::search_hybrid) but returns each result with
    /// its retrieval provenance (which arm found it, at what rank, fused score).
    pub fn search_hybrid_detailed(
        &self,
        query: &str,
        k: usize,
        params: &HybridParams,
    ) -> Result<Vec<HybridHit>> {
        let q = self.embedder.embed(query)?;
        self.ensure_lexical();

        let inner = self.inner.read().unwrap();
        let mut dense = inner.backend.idx().search(&q, params.k_dense)?;
        dense.retain(|n| n.score >= params.min_dense_score);
        let mut sparse = inner.lexical.search(query, params.k_sparse);
        sparse.retain(|n| n.score >= params.min_sparse_score);

        let fused = retrieval::fuse(&dense, &sparse, params);
        let ranked = match params.rerank {
            RerankMethod::None => fused.into_iter().take(k).collect::<Vec<_>>(),
            RerankMethod::Mmr { lambda } => {
                let idx = inner.backend.idx();
                retrieval::mmr(&fused, lambda, k, |a, b| idx.similarity(a, b))
            }
        };
        Ok(hydrate_candidates(&inner.chunks, ranked))
    }

    /// Like [`search_hybrid_detailed`](Self::search_hybrid_detailed) but returns
    /// a full trace: every candidate each arm produced (before its floor, each
    /// flagged `kept`/dropped) alongside the final fused result. This is a
    /// diagnostic path — it hydrates and scores more than a plain search — so
    /// prefer the other methods for serving; use this to answer "why did this
    /// query retrieve (nothing / that)?".
    pub fn explain_hybrid(
        &self,
        query: &str,
        k: usize,
        params: &HybridParams,
    ) -> Result<HybridExplain> {
        const SNIPPET_CHARS: usize = 80;
        let q = self.embedder.embed(query)?;
        self.ensure_lexical();

        let inner = self.inner.read().unwrap();
        let dense_raw = inner.backend.idx().search(&q, params.k_dense)?;
        let sparse_raw = inner.lexical.search(query, params.k_sparse);

        // Annotate each raw arm hit with its chunk and whether it clears the floor.
        let annotate = |neighbors: &[Neighbor], floor: f32| -> Vec<ArmHit> {
            neighbors
                .iter()
                .map(|n| {
                    let (source, snippet) = inner
                        .chunks
                        .get(&n.id)
                        .map(|c| (c.source.clone(), snippet(&c.text, SNIPPET_CHARS)))
                        .unwrap_or_default();
                    ArmHit { id: n.id, score: n.score, kept: n.score >= floor, source, snippet }
                })
                .collect()
        };
        let dense = annotate(&dense_raw, params.min_dense_score);
        let sparse = annotate(&sparse_raw, params.min_sparse_score);

        // Reproduce the real retrieval on the kept subsets so `fused` matches
        // exactly what serving would return for these params.
        let dense_kept: Vec<Neighbor> =
            dense_raw.into_iter().filter(|n| n.score >= params.min_dense_score).collect();
        let sparse_kept: Vec<Neighbor> =
            sparse_raw.into_iter().filter(|n| n.score >= params.min_sparse_score).collect();
        let candidates = retrieval::fuse(&dense_kept, &sparse_kept, params);
        let ranked = match params.rerank {
            RerankMethod::None => candidates.into_iter().take(k).collect::<Vec<_>>(),
            RerankMethod::Mmr { lambda } => {
                let idx = inner.backend.idx();
                retrieval::mmr(&candidates, lambda, k, |a, b| idx.similarity(a, b))
            }
        };
        let fused = hydrate_candidates(&inner.chunks, ranked);
        Ok(HybridExplain { dense, sparse, fused })
    }

    /// Hybrid retrieval followed by an external [`Reranker`] (e.g. an LLM
    /// cross-encoder). Fuses a candidate pool, hands the candidates' text to the
    /// reranker, re-sorts by the returned scores, and keeps the top `k`. On
    /// reranker error the fused order is returned unchanged.
    pub fn search_hybrid_reranked(
        &self,
        query: &str,
        k: usize,
        params: &HybridParams,
        reranker: &dyn Reranker,
    ) -> Result<Vec<SearchHit>> {
        let q = self.embedder.embed(query)?;
        self.ensure_lexical();

        let inner = self.inner.read().unwrap();
        let mut dense = inner.backend.idx().search(&q, params.k_dense)?;
        dense.retain(|n| n.score >= params.min_dense_score);
        let mut sparse = inner.lexical.search(query, params.k_sparse);
        sparse.retain(|n| n.score >= params.min_sparse_score);
        let fused = retrieval::fuse(&dense, &sparse, params);

        // Build the candidate doc set (bounded by the fusion pool).
        let docs: Vec<RerankDoc> = fused
            .iter()
            .filter_map(|c| inner.chunks.get(&c.id).map(|ch| RerankDoc { id: c.id, text: &ch.text }))
            .collect();
        let mut candidates = fused;
        if let Ok(scores) = reranker.rerank(query, &docs) {
            if scores.len() == docs.len() {
                // Re-key scores by id, then re-sort the candidates.
                let by_id: HashMap<u64, f32> =
                    docs.iter().zip(scores).map(|(d, s)| (d.id, s)).collect();
                for c in &mut candidates {
                    if let Some(&s) = by_id.get(&c.id) {
                        c.fused_score = s;
                    }
                }
                candidates.sort_by(|a, b| {
                    b.fused_score
                        .partial_cmp(&a.fused_score)
                        .unwrap_or(std::cmp::Ordering::Equal)
                });
            }
        }
        candidates.truncate(k);
        Ok(hydrate_candidates(&inner.chunks, candidates)
            .into_iter()
            .map(|h| h.hit)
            .collect())
    }

    /// Build the lexical index from existing chunk text if it is empty (e.g. a
    /// database loaded from a pre-hybrid save). Idempotent and cheap once built.
    fn ensure_lexical(&self) {
        {
            let inner = self.inner.read().unwrap();
            if !inner.lexical.is_empty() || inner.chunks.is_empty() {
                return;
            }
        }
        let mut inner = self.inner.write().unwrap();
        // Re-check under the write lock — another thread may have built it.
        if inner.lexical.is_empty() && !inner.chunks.is_empty() {
            let mut lex = Bm25Index::default();
            for (id, c) in &inner.chunks {
                lex.add(*id, &c.text);
            }
            inner.lexical = lex;
        }
    }

    /// Persist the database (index + chunks) to `path`. The embedder is not
    /// saved; supply it again on load.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        let inner = self.inner.read().unwrap();
        let persisted = PersistedRef {
            dim: self.dim,
            metric: self.metric,
            inner: &inner,
        };
        let file = File::create(path)?;
        let mut writer = BufWriter::new(file);
        bincode::serialize_into(&mut writer, &persisted)?;
        Ok(())
    }

    /// Load a database previously written with [`save`], pairing it with the
    /// given embedder (whose dimensionality must match the saved data).
    ///
    /// Databases saved before the lexical (BM25) index existed are still
    /// loadable: bincode is not self-describing, so a missing trailing field is
    /// detected as a deserialize failure and we retry against the legacy layout,
    /// then rebuild the lexical index lazily on the first hybrid query.
    pub fn load(embedder: E, path: impl AsRef<Path>) -> Result<Self> {
        let bytes = std::fs::read(path)?;
        let (dim, metric, inner) = match bincode::deserialize::<Persisted>(&bytes) {
            Ok(p) => (p.dim, p.metric, p.inner),
            Err(_) => {
                // Retry as the pre-hybrid format (Inner without `lexical`).
                let p: LegacyPersisted = bincode::deserialize(&bytes)?;
                let inner = Inner {
                    backend: p.inner.backend,
                    chunks: p.inner.chunks,
                    next_id: p.inner.next_id,
                    lexical: Bm25Index::default(),
                };
                (p.dim, p.metric, inner)
            }
        };
        if dim != embedder.dim() {
            return Err(VdbError::DimensionMismatch {
                expected: dim,
                got: embedder.dim(),
            });
        }
        Ok(VectorDb {
            embedder,
            dim,
            metric,
            inner: RwLock::new(inner),
            chunk_cfg: ChunkConfig::default(),
        })
    }
}

/// A hybrid search result with its retrieval provenance.
#[derive(Clone, Debug)]
pub struct HybridHit {
    /// The matched chunk and its fused score (in [`SearchHit::score`]).
    pub hit: SearchHit,
    /// 0-based rank in the dense ranking, if dense found it.
    pub dense_rank: Option<usize>,
    /// 0-based rank in the sparse (BM25) ranking, if sparse found it.
    pub sparse_rank: Option<usize>,
}

/// One arm's hit in an [`explain_hybrid`](VectorDb::explain_hybrid) trace: the
/// chunk, its raw per-arm score, and whether it cleared the arm's relevance
/// floor (and so reached fusion).
#[derive(Clone, Debug)]
pub struct ArmHit {
    pub id: u64,
    /// Raw score in this arm: cosine similarity (dense) or BM25 (sparse).
    pub score: f32,
    /// Whether the hit cleared the arm's floor and reached fusion.
    pub kept: bool,
    /// Source document of the chunk (empty if the chunk was missing).
    pub source: String,
    /// A short, whitespace-collapsed prefix of the chunk text, for readable
    /// traces.
    pub snippet: String,
}

/// A full retrieval trace: what each arm found (pre-floor, each flagged
/// `kept`/dropped) and the final fused, reranked, top-`k` result. Powers
/// headless diagnostics — "why did this query retrieve nothing?" — by exposing
/// the raw per-arm scores that [`HybridHit`] alone doesn't carry.
#[derive(Clone, Debug)]
pub struct HybridExplain {
    /// Dense (vector) arm, best first, before the floor is applied.
    pub dense: Vec<ArmHit>,
    /// Sparse (BM25) arm, best first, before the floor is applied.
    pub sparse: Vec<ArmHit>,
    /// The final result after flooring, fusion, reranking, and truncation to `k`.
    pub fused: Vec<HybridHit>,
}

/// Whitespace-collapsed prefix of `text` (≤ `max` chars) for readable traces.
fn snippet(text: &str, max: usize) -> String {
    let collapsed: String = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.chars().count() > max {
        let head: String = collapsed.chars().take(max).collect();
        format!("{head}…")
    } else {
        collapsed
    }
}

/// Turn ranked [`Candidate`]s into [`HybridHit`]s, dropping any whose chunk is
/// missing (shouldn't happen, but keeps hydration total).
fn hydrate_candidates(chunks: &HashMap<u64, Chunk>, ranked: Vec<Candidate>) -> Vec<HybridHit> {
    ranked
        .into_iter()
        .filter_map(|c| {
            chunks.get(&c.id).map(|chunk| HybridHit {
                hit: SearchHit {
                    id: c.id,
                    score: c.fused_score,
                    chunk: chunk.clone(),
                },
                dense_rank: c.dense_rank,
                sparse_rank: c.sparse_rank,
            })
        })
        .collect()
}

fn hydrate(chunks: &HashMap<u64, Chunk>, neighbors: Vec<Neighbor>) -> Vec<SearchHit> {
    neighbors
        .into_iter()
        .filter_map(|n| {
            chunks.get(&n.id).map(|c| SearchHit {
                id: n.id,
                score: n.score,
                chunk: c.clone(),
            })
        })
        .collect()
}

#[derive(Serialize, Deserialize)]
struct Persisted {
    dim: usize,
    metric: Metric,
    inner: Inner,
}

/// Borrowing mirror of [`Persisted`] so [`save`] needn't clone the index.
#[derive(Serialize)]
struct PersistedRef<'a> {
    dim: usize,
    metric: Metric,
    inner: &'a Inner,
}

/// Pre-hybrid on-disk layout (no `lexical` field). Used only as a fallback in
/// [`VectorDb::load`] to read databases saved before BM25 hybrid search.
#[derive(Serialize, Deserialize)]
struct LegacyInner {
    backend: Backend,
    chunks: HashMap<u64, Chunk>,
    next_id: u64,
}

#[derive(Serialize, Deserialize)]
struct LegacyPersisted {
    dim: usize,
    metric: Metric,
    inner: LegacyInner,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embedding::HashingEmbedder;

    fn db(kind: IndexKind) -> VectorDb<HashingEmbedder> {
        VectorDb::new(HashingEmbedder::new(256), Metric::Cosine, kind)
    }

    #[test]
    fn ingest_and_search_flat() {
        let db = db(IndexKind::Flat);
        db.add_text("cats are small furry animals that purr", "a").unwrap();
        db.add_text("the stock market fell sharply today", "b").unwrap();
        db.add_text("kittens are baby cats and very furry", "c").unwrap();

        let hits = db.search("furry cat", 2).unwrap();
        assert_eq!(hits.len(), 2);
        assert!(hits.iter().all(|h| h.chunk.source != "b"));
    }

    #[test]
    fn delete_and_update() {
        let db = db(IndexKind::Hnsw);
        let ids_a = db.add_text("the quick brown fox", "a").unwrap();
        db.add_text("lazy dogs sleep all day", "b").unwrap();
        assert_eq!(db.len(), 2);

        // Delete by id.
        assert!(db.remove(ids_a[0]).unwrap());
        assert_eq!(db.len(), 1);
        assert!(db.search("quick brown fox", 5).unwrap().iter().all(|h| h.id != ids_a[0]));

        // Delete by source.
        assert_eq!(db.remove_source("b").unwrap(), 1);
        assert_eq!(db.len(), 0);
    }

    #[test]
    fn update_changes_results() {
        let db = db(IndexKind::Flat);
        let ids = db.add_text("apples and oranges", "fruit").unwrap();
        let id = ids[0];
        assert!(db.update_text(id, "quantum mechanics and relativity").unwrap());
        let hits = db.search("physics theories", 1).unwrap();
        assert_eq!(hits[0].id, id);
        assert_eq!(hits[0].chunk.text, "quantum mechanics and relativity");
    }

    #[test]
    fn quantized_db() {
        let db = VectorDb::with_options(
            HashingEmbedder::new(256),
            DbOptions {
                metric: Metric::Cosine,
                index: IndexKind::Hnsw,
                quantization: Quantization::Int8,
                hnsw: HnswConfig::default(),
            },
        );
        db.add_text("the central limit theorem in statistics", "x").unwrap();
        db.add_text("baking sourdough bread at home", "y").unwrap();
        let hits = db.search("statistics and probability", 1).unwrap();
        assert_eq!(hits[0].chunk.source, "x");
    }

    #[test]
    fn concurrent_search() {
        use std::sync::Arc;
        let db = Arc::new(db(IndexKind::Flat));
        for i in 0..50 {
            db.add_text(&format!("document number {i} about topic {}", i % 5), "s").unwrap();
        }
        let mut handles = Vec::new();
        for t in 0..8 {
            let db = Arc::clone(&db);
            handles.push(std::thread::spawn(move || {
                for _ in 0..20 {
                    let hits = db.search(&format!("topic {}", t % 5), 3).unwrap();
                    assert!(!hits.is_empty());
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
    }

    #[test]
    fn replace_file_dedupes_by_source() {
        let dir = std::env::temp_dir();
        let path = dir.join(format!("vdb_replace_{}.txt", std::process::id()));
        std::fs::write(&path, "the quick brown fox jumps over the lazy dog").unwrap();

        let db = db(IndexKind::Flat);
        let first = db.replace_file(&path).unwrap();
        let n = db.len();
        assert_eq!(n, first.len());

        // Re-ingesting the same path replaces rather than duplicates.
        db.replace_file(&path).unwrap();
        assert_eq!(db.len(), n, "re-ingest must not duplicate chunks");

        // Updated content is reflected, old content gone.
        std::fs::write(&path, "completely different text about astronomy").unwrap();
        db.replace_file(&path).unwrap();
        let hits = db.search("astronomy", 1).unwrap();
        assert_eq!(hits[0].chunk.source, path.to_string_lossy());
        assert!(hits[0].chunk.text.contains("astronomy"));

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn hybrid_search_finds_exact_term() {
        let db = db(IndexKind::Flat);
        db.add_text("the central limit theorem in statistics", "stats").unwrap();
        db.add_text("baking sourdough bread at home", "bread").unwrap();
        db.add_text("configuring the ENGRAM_PDFIUM_PATH environment variable", "cfg").unwrap();

        // A rare exact token should surface its document via the BM25 arm.
        let hits = db.search_hybrid("ENGRAM_PDFIUM_PATH", 1, &HybridParams::default()).unwrap();
        assert_eq!(hits[0].chunk.source, "cfg");
    }

    #[test]
    fn hybrid_min_dense_floor_gates_unrelated() {
        let db = db(IndexKind::Flat);
        db.add_text("photosynthesis converts sunlight into chemical energy", "bio").unwrap();
        // Query shares no terms and is semantically unrelated; with a high dense
        // floor and no lexical overlap, nothing should come back.
        let params = HybridParams { min_dense_score: 0.99, ..Default::default() };
        let hits = db.search_hybrid("zzzqqq nonexistent token", 5, &params).unwrap();
        assert!(hits.is_empty());
    }

    #[test]
    fn hybrid_min_sparse_floor_drops_weak_lexical_hits() {
        let db = db(IndexKind::Flat);
        db.add_text("the quick brown fox jumps over the lazy dog", "common").unwrap();
        db.add_text("configuring the ENGRAM_PDFIUM_PATH environment variable", "rare").unwrap();

        // Floor out the dense arm so only lexical matches can surface, isolating
        // the sparse floor's effect.
        let base = HybridParams { min_dense_score: 1.1, ..Default::default() };

        // A single common word shared with a document is a weak BM25 match; with
        // the sparse floor raised it must not count as relevant context.
        let floored = HybridParams { min_sparse_score: 1.0, ..base };
        assert!(db.search_hybrid("quick", 5, &floored).unwrap().is_empty());

        // A rare exact token is a strong BM25 match and clears the same floor.
        let hits = db.search_hybrid("ENGRAM_PDFIUM_PATH", 1, &floored).unwrap();
        assert_eq!(hits[0].chunk.source, "rare");

        // Without the floor, the weak match leaks through (the old behaviour).
        assert!(!db.search_hybrid("quick", 5, &base).unwrap().is_empty());
    }

    #[test]
    fn explain_reports_arm_scores_and_kept_flags() {
        let db = db(IndexKind::Flat);
        db.add_text("the quick brown fox", "common").unwrap();
        db.add_text("ENGRAM_PDFIUM_PATH configuration variable", "rare").unwrap();

        // Floor out the dense arm entirely; set a sparse floor a rare-term match
        // clears but a single common word does not.
        let params =
            HybridParams { min_dense_score: 1.1, min_sparse_score: 1.0, ..Default::default() };
        let ex = db.explain_hybrid("ENGRAM_PDFIUM_PATH quick", 5, &params).unwrap();

        // Dense arm is reported but fully floored out.
        assert!(ex.dense.iter().all(|h| !h.kept), "high dense floor drops everything");

        // Sparse arm shows the rare doc clearing the floor and (if present) the
        // common-word doc dropped — with the raw scores that explain the outcome.
        let rare = ex.sparse.iter().find(|h| h.source == "rare").expect("rare doc in sparse arm");
        assert!(rare.kept && rare.score >= 1.0);
        assert!(!rare.snippet.is_empty(), "snippet populated for readable traces");
        if let Some(common) = ex.sparse.iter().find(|h| h.source == "common") {
            assert!(!common.kept, "single common-word match is below the floor");
        }

        // The final fused result reflects the floors: rare in, common out.
        assert!(ex.fused.iter().any(|h| h.hit.chunk.source == "rare"));
        assert!(ex.fused.iter().all(|h| h.hit.chunk.source != "common"));
    }

    #[test]
    fn legacy_db_without_lexical_loads_and_rebuilds() {
        let dir = std::env::temp_dir();
        let path = dir.join(format!("vdb_legacy_{}.bin", std::process::id()));

        // Build a database, then write it in the *pre-hybrid* on-disk layout
        // (Inner without the `lexical` field) to simulate an old save.
        let db = db(IndexKind::Flat);
        db.add_text("ownership and borrowing in the rustonomicon", "doc").unwrap();
        let (dim, metric) = (db.dim, db.metric);
        let inner = db.inner.into_inner().unwrap();
        let legacy = LegacyPersisted {
            dim,
            metric,
            inner: LegacyInner {
                backend: inner.backend,
                chunks: inner.chunks,
                next_id: inner.next_id,
            },
        };
        let bytes = bincode::serialize(&legacy).unwrap();
        std::fs::write(&path, &bytes).unwrap();

        // Loading must succeed via the legacy fallback, and hybrid search must
        // lazily rebuild the lexical index and find the exact term.
        let loaded = VectorDb::load(HashingEmbedder::new(256), &path).unwrap();
        let hits = loaded
            .search_hybrid("rustonomicon", 1, &HybridParams::default())
            .unwrap();
        assert_eq!(hits[0].chunk.source, "doc");

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn save_and_load_roundtrip() {
        let dir = std::env::temp_dir();
        let path = dir.join(format!("vdb_test_{}.bin", std::process::id()));

        let db = db(IndexKind::Hnsw);
        db.add_text("hello world from the vector database", "doc1").unwrap();
        db.save(&path).unwrap();

        let loaded = VectorDb::load(HashingEmbedder::new(256), &path).unwrap();
        assert_eq!(loaded.len(), db.len());
        let hits = loaded.search("vector database", 1).unwrap();
        assert_eq!(hits.len(), 1);

        let _ = std::fs::remove_file(&path);
    }
}
