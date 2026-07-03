# Comprehensive Hybrid Search — design & build plan

> **Status: Phases 1–5 implemented and tested; Phase 6 implemented, validated
> manually (needs live Ollama).** As-built notes are at the bottom.

## Where we are (baseline, already shipped)
- `Bm25Index` lexical index kept in sync with the vector index.
- `VectorDb::search_hybrid` = dense + BM25 fused with reciprocal-rank fusion
  (RRF), dense gated by `min_dense_score`. Backward-compatible persistence,
  lazy lexical rebuild. Tested.

The baseline does candidate generation + one fusion strategy. This plan turns it
into a full retrieval pipeline:

```
query
  ├── dense  (vector ANN)         ─┐
  ├── sparse (BM25)               ─┤── fuse (RRF | weighted-sum) ── rerank (MMR | LLM) ── top-k
  └── [optional] query expansion ─┘
```

## Goals
1. **Fusion choices** — RRF *or* normalized weighted-sum, both tunable.
2. **Reranking** — (a) MMR for diversity (library, deterministic, default on);
   (b) optional LLM cross-encoder rerank via Ollama (TUI, off by default).
3. **Observability** — per-result provenance (dense rank, sparse rank, fused
   score) surfaced in the API and the Sources panel.
4. **Evaluation** — an offline harness measuring recall@k / MRR so changes are
   data-driven, not vibes.
5. **Tuning** — all knobs in `HybridParams`, sane defaults, TUI-adjustable.

Non-goals (explicitly deferred): learned sparse (SPLADE), external rerank
services, ANN over the sparse index.

---

## Phase 1 — Fusion methods & normalization  *(library, fully testable)*
New `src/retrieval.rs`:
- `enum FusionMethod { Rrf, WeightedSum }`.
- `struct Candidate { id, dense_rank: Option<usize>, sparse_rank: Option<usize>,
  dense_score: Option<f32>, sparse_score: Option<f32>, fused_score: f32 }`
  — provenance travels with each candidate.
- `fn fuse(dense, sparse, &HybridParams) -> Vec<Candidate>`:
  - **RRF**: `Σ weight / (rrf_k + rank)` (current behavior, now provenance-aware).
  - **WeightedSum**: min-max normalize each arm's scores to [0,1], then
    `w_dense·nd + w_sparse·ns`. Robust to the two arms' incomparable scales.
- Move `HybridParams` here; add `fusion: FusionMethod` and `rerank: RerankMethod`.
- Tests: RRF vs weighted-sum ordering on a crafted case; normalization edge
  cases (single candidate, all-equal scores).

## Phase 2 — Vector access for reranking  *(store + index)*
- `VectorStore::slot_of(id)`, `VectorStore::score_ids(a, b)` (doc–doc similarity
  from stored vectors — no re-embedding).
- `VectorIndex::similarity(a, b) -> Option<f32>`, implemented by Flat and Hnsw by
  delegating to their store. Enables MMR and any vector-space rerank.

## Phase 3 — MMR reranking  *(library, deterministic, default on)*
- `enum RerankMethod { None, Mmr { lambda: f32 } }` in `retrieval.rs`.
- Maximal Marginal Relevance: greedily pick the candidate maximizing
  `lambda·rel(d) − (1−lambda)·max_{s∈selected} sim(d, s)`, where `rel` is the
  fused score (normalized) and `sim` is `index.similarity`. Reduces near-duplicate
  chunks (common when one document dominates retrieval) while preserving
  relevance. `lambda=1.0` ≡ no diversification.
- Integrated in `search_hybrid` after fusion, before truncation to `k`.
- Tests: a corpus with three near-duplicate relevant chunks + one different-but-
  relevant chunk; assert MMR surfaces the diverse chunk into top-k where plain
  fusion would return three near-dupes.

## Phase 4 — Observability API  *(library + TUI)*
- `struct HybridHit { hit: SearchHit, dense_rank: Option<usize>,
  sparse_rank: Option<usize>, fused_score: f32 }`.
- `VectorDb::search_hybrid_detailed(...) -> Vec<HybridHit>`; `search_hybrid`
  stays a thin wrapper returning just the `SearchHit`s.
- TUI Sources panel: show `d#/s#` provenance (which arm found it, at what rank)
  and a normalized score, so the fusion is legible (current RRF score ≈0.016 is
  opaque). Inline-citation highlighting already implemented stays as-is.

## Phase 5 — Evaluation harness  *(example + test)*
- `examples/eval_retrieval.rs`: small labeled corpus (query → relevant source
  ids), computes **recall@k** and **MRR** for: dense-only, hybrid (RRF), hybrid
  (weighted-sum), hybrid+MMR. Prints a comparison table. Uses `HashingEmbedder`
  so it runs with no model/network.
- Unit test: assert hybrid recall ≥ dense recall on an exact-term query set
  (locks in the core value proposition), plus the MMR diversity assertion.

## Phase 6 — LLM cross-encoder rerank  *(TUI, optional, off by default)*
- `Reranker` trait in `retrieval.rs`:
  `fn rerank(&self, query: &str, docs: &[RerankDoc]) -> Result<Vec<f32>>`
  (returns a relevance score per doc; orchestrator re-sorts).
- `VectorDb::search_hybrid_reranked(query, k, params, &dyn Reranker)`.
- TUI `OllamaReranker`: prompt the chat model to score each candidate's
  relevance 0–10; map to scores. Behind a toggle key, off by default (adds a
  model round-trip per query). Graceful fallback to fused order on error.

## Defaults after this work
`HybridParams::default()` = RRF fusion, `min_dense_score = 0`, MMR `lambda 0.7`,
`k_dense = k_sparse = 20`. TUI sets `min_dense_score` to its relevance floor and
keeps MMR on; LLM rerank opt-in.

## Sequencing & verifiability
Phases 1–5 are library/offline and fully unit-testable (HashingEmbedder, no
network) — built and verified this session. Phase 6 needs a live Ollama, so it's
structured cleanly with deterministic fallback but validated manually.

---

## As built

- **Phase 1 — fusion**: `retrieval::FusionMethod::{Rrf, WeightedSum}`, `fuse()`
  produces `Candidate`s with provenance (dense/sparse rank + score). Weighted-sum
  uses min-max normalization. Tests in `retrieval::tests`.
- **Phase 2 — vector access**: `VectorStore::{slot_of, score_ids}`,
  `VectorIndex::similarity` (Flat + Hnsw). Enables vector-space reranking with no
  re-embedding.
- **Phase 3 — MMR**: `retrieval::mmr()`, `RerankMethod::Mmr { lambda }`, default
  on at `lambda = 0.7`. Integrated in `search_hybrid_detailed`.
- **Phase 4 — observability**: `HybridHit { hit, dense_rank, sparse_rank }`,
  `VectorDb::search_hybrid_detailed`. TUI Sources panel shows `d#·s#` provenance
  and the fused score.
- **Phase 5 — eval**: `examples/eval_retrieval.rs` (recall@k / MRR across
  dense / RRF / weighted / RRF+MMR). Note: `HashingEmbedder` is itself lexical,
  so the variants tie there; the harness is built for a real embedder.
- **Phase 6 — LLM rerank**: `retrieval::Reranker` trait,
  `VectorDb::search_hybrid_reranked`, and `tui/rerank.rs::OllamaReranker`
  (blocking client, lenient score parsing, fused-order fallback). Opt-in via
  `ENGRAM_LLM_RERANK=1`. Parser unit-tested; live path validated manually.

### Defaults
`HybridParams::default()` = RRF fusion, MMR `lambda 0.7`, `k_dense = k_sparse =
20`, `rrf_k = 60`, `min_dense_score = 0`. The TUI sets `min_dense_score` to its
relevance floor; LLM rerank stays opt-in.

### Deferred (future work)
Learned sparse (SPLADE); per-collection persisted tuning; surfacing fusion/rerank
toggles as TUI keybindings (currently `HybridParams` defaults + one env var).
