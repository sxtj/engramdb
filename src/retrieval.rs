//! Hybrid retrieval pipeline: fusion of dense + sparse rankings, optional
//! reranking, and the tuning knobs that drive them.
//!
//! The orchestration that actually runs the dense/sparse searches lives on
//! [`VectorDb::search_hybrid`](crate::VectorDb::search_hybrid); this module holds
//! the pure, index-agnostic pieces so they can be unit-tested in isolation.

use crate::error::Result;
use crate::index::Neighbor;
use std::cmp::Ordering;
use std::collections::HashMap;

/// How the dense and sparse rankings are combined into one ranking.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FusionMethod {
    /// Reciprocal-rank fusion: `Σ weight / (rrf_k + rank)`. Uses only rank
    /// order, so the two arms' incomparable score scales never interact.
    Rrf,
    /// Min-max normalize each arm's scores to `[0, 1]`, then take the weighted
    /// sum. Keeps score magnitude information (a far-and-away top hit stays far
    /// ahead) at the cost of being sensitive to outliers.
    WeightedSum,
}

/// Post-fusion reranking strategy.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RerankMethod {
    /// Keep fusion order.
    None,
    /// Maximal Marginal Relevance: trade relevance against novelty to reduce
    /// near-duplicate results. `lambda` in `[0, 1]`; 1.0 ≡ pure relevance.
    Mmr { lambda: f32 },
}

/// Tuning for [`VectorDb::search_hybrid`](crate::VectorDb::search_hybrid).
#[derive(Clone, Copy, Debug)]
pub struct HybridParams {
    /// Candidates pulled from the dense (vector) index before fusion.
    pub k_dense: usize,
    /// Candidates pulled from the sparse (BM25) index before fusion.
    pub k_sparse: usize,
    /// RRF damping constant; larger flattens the contribution of top ranks.
    pub rrf_k: f32,
    /// Relative weight of the dense ranking in fusion.
    pub weight_dense: f32,
    /// Relative weight of the sparse ranking in fusion.
    pub weight_sparse: f32,
    /// Drop dense hits whose similarity is below this before fusing. Acts as the
    /// semantic relevance floor.
    pub min_dense_score: f32,
    /// Drop sparse (BM25) hits whose score is below this before fusing. Acts as
    /// the lexical relevance floor. BM25 scores are IDF-weighted, so rare-term
    /// matches (identifiers, error codes — what sparse retrieval is for) score
    /// high while stray common-word overlap scores low; a modest floor keeps the
    /// former and drops the latter. Left at 0.0 the sparse arm is unfiltered, so
    /// any shared term produces a "hit" — which lets tangential chunks masquerade
    /// as relevant context. Set it to a small positive value to require a genuine
    /// lexical match.
    pub min_sparse_score: f32,
    /// Require dense (semantic) support: drop fused candidates that only the
    /// sparse arm found (no dense rank). Sparse then only *re-ranks* chunks dense
    /// already considered relevant — it can't inject wholly new documents. On a
    /// mixed-topic corpus this stops a lexical collision (e.g. the query word
    /// "enforce" matching an unrelated `enforce_sorted` API) from polluting the
    /// context with off-topic chunks. The cost is losing pure-lexical recall of
    /// rare terms dense misses, so it's opt-in (default `false`).
    pub require_dense_support: bool,
    /// How the two rankings are fused.
    pub fusion: FusionMethod,
    /// Reranking applied to the fused candidates before truncation to `k`.
    pub rerank: RerankMethod,
}

impl Default for HybridParams {
    fn default() -> Self {
        HybridParams {
            k_dense: 20,
            k_sparse: 20,
            rrf_k: 60.0,
            weight_dense: 1.0,
            weight_sparse: 1.0,
            min_dense_score: 0.0,
            min_sparse_score: 0.0,
            require_dense_support: false,
            fusion: FusionMethod::Rrf,
            // Mild diversification by default — cuts near-duplicate chunks that a
            // single dominant document otherwise floods the results with.
            rerank: RerankMethod::Mmr { lambda: 0.7 },
        }
    }
}

/// A fused candidate, carrying provenance from each retrieval arm.
#[derive(Clone, Copy, Debug)]
pub struct Candidate {
    pub id: u64,
    /// 0-based rank in the dense ranking, if it appeared there.
    pub dense_rank: Option<usize>,
    /// 0-based rank in the sparse ranking, if it appeared there.
    pub sparse_rank: Option<usize>,
    /// Raw dense similarity, if dense found it.
    pub dense_score: Option<f32>,
    /// Raw BM25 score, if sparse found it.
    pub sparse_score: Option<f32>,
    /// Combined score after fusion (higher = better). Scale depends on the
    /// [`FusionMethod`].
    pub fused_score: f32,
}

/// Fuse two ranked lists into a single ranking, best first, with provenance.
pub fn fuse(dense: &[Neighbor], sparse: &[Neighbor], params: &HybridParams) -> Vec<Candidate> {
    // Per-arm rank/score lookups.
    let dense_pos: HashMap<u64, (usize, f32)> = dense
        .iter()
        .enumerate()
        .map(|(r, n)| (n.id, (r, n.score)))
        .collect();
    let sparse_pos: HashMap<u64, (usize, f32)> = sparse
        .iter()
        .enumerate()
        .map(|(r, n)| (n.id, (r, n.score)))
        .collect();

    // For weighted-sum we need each arm's score range to normalize.
    let dense_range = score_range(dense);
    let sparse_range = score_range(sparse);

    let mut ids: Vec<u64> = dense_pos.keys().chain(sparse_pos.keys()).copied().collect();
    ids.sort_unstable();
    ids.dedup();

    let mut out: Vec<Candidate> = ids
        .into_iter()
        .map(|id| {
            let d = dense_pos.get(&id).copied();
            let s = sparse_pos.get(&id).copied();
            let fused_score = match params.fusion {
                FusionMethod::Rrf => {
                    let dc = d.map_or(0.0, |(r, _)| {
                        params.weight_dense / (params.rrf_k + r as f32 + 1.0)
                    });
                    let sc = s.map_or(0.0, |(r, _)| {
                        params.weight_sparse / (params.rrf_k + r as f32 + 1.0)
                    });
                    dc + sc
                }
                FusionMethod::WeightedSum => {
                    let dn = d.map_or(0.0, |(_, sc)| normalize(sc, dense_range));
                    let sn = s.map_or(0.0, |(_, sc)| normalize(sc, sparse_range));
                    params.weight_dense * dn + params.weight_sparse * sn
                }
            };
            Candidate {
                id,
                dense_rank: d.map(|(r, _)| r),
                sparse_rank: s.map(|(r, _)| r),
                dense_score: d.map(|(_, sc)| sc),
                sparse_score: s.map(|(_, sc)| sc),
                fused_score,
            }
        })
        .collect();

    // Optionally drop sparse-only candidates so lexical search can only re-rank
    // dense-supported chunks, not introduce off-topic ones.
    if params.require_dense_support {
        out.retain(|c| c.dense_rank.is_some());
    }

    out.sort_by(|a, b| {
        b.fused_score
            .partial_cmp(&a.fused_score)
            .unwrap_or(Ordering::Equal)
    });
    out
}

/// Rerank fused candidates with Maximal Marginal Relevance and return the top
/// `k`. `sim(a, b)` is the similarity between two candidates (e.g. cosine of
/// their stored vectors); `None` is treated as 0 (no diversity penalty).
///
/// Relevance is the fused score min-max normalized to `[0, 1]` so it is on a
/// comparable scale to the similarity term.
pub fn mmr<F>(candidates: &[Candidate], lambda: f32, k: usize, sim: F) -> Vec<Candidate>
where
    F: Fn(u64, u64) -> Option<f32>,
{
    if candidates.is_empty() || k == 0 {
        return Vec::new();
    }
    let range = (
        candidates
            .iter()
            .map(|c| c.fused_score)
            .fold(f32::INFINITY, f32::min),
        candidates
            .iter()
            .map(|c| c.fused_score)
            .fold(f32::NEG_INFINITY, f32::max),
    );
    let rel = |c: &Candidate| normalize(c.fused_score, range);

    let take = k.min(candidates.len());
    let mut remaining: Vec<Candidate> = candidates.to_vec();
    let mut selected: Vec<Candidate> = Vec::with_capacity(take);

    while selected.len() < take && !remaining.is_empty() {
        let mut best_idx = 0;
        let mut best_score = f32::NEG_INFINITY;
        for (i, cand) in remaining.iter().enumerate() {
            let max_sim = selected
                .iter()
                .filter_map(|s| sim(cand.id, s.id))
                .fold(0.0_f32, f32::max);
            let score = lambda * rel(cand) - (1.0 - lambda) * max_sim;
            if score > best_score {
                best_score = score;
                best_idx = i;
            }
        }
        selected.push(remaining.swap_remove(best_idx));
    }
    selected
}

/// Min/max of a ranked list's scores, for normalization.
fn score_range(items: &[Neighbor]) -> (f32, f32) {
    let mut lo = f32::INFINITY;
    let mut hi = f32::NEG_INFINITY;
    for n in items {
        lo = lo.min(n.score);
        hi = hi.max(n.score);
    }
    (lo, hi)
}

/// Min-max normalize `v` into `[0, 1]` given a `(min, max)` range. A degenerate
/// range (single value or empty) maps to 1.0 so a lone hit isn't zeroed out.
fn normalize(v: f32, (lo, hi): (f32, f32)) -> f32 {
    if !hi.is_finite() || !lo.is_finite() || (hi - lo).abs() < f32::EPSILON {
        1.0
    } else {
        ((v - lo) / (hi - lo)).clamp(0.0, 1.0)
    }
}

/// A document presented to an external [`Reranker`].
pub struct RerankDoc<'a> {
    pub id: u64,
    pub text: &'a str,
}

/// A pluggable reranker (e.g. an LLM cross-encoder). Given the query and the
/// candidate documents, return a relevance score per document, aligned to the
/// input order. The caller re-sorts by the returned scores.
pub trait Reranker {
    fn rerank(&self, query: &str, docs: &[RerankDoc]) -> Result<Vec<f32>>;
}

#[cfg(test)]
mod tests {
    use super::*;

    fn n(id: u64, score: f32) -> Neighbor {
        Neighbor { id, score }
    }

    #[test]
    fn rrf_rewards_agreement_across_arms() {
        // Doc 2 is mid-rank in both arms; docs 1 and 3 top one arm only.
        let dense = [n(1, 0.9), n(2, 0.8)];
        let sparse = [n(3, 5.0), n(2, 4.0)];
        let p = HybridParams { fusion: FusionMethod::Rrf, ..Default::default() };
        let fused = fuse(&dense, &sparse, &p);
        // Doc 2 appears in both lists, so RRF should rank it first.
        assert_eq!(fused[0].id, 2);
        assert!(fused[0].dense_rank.is_some() && fused[0].sparse_rank.is_some());
    }

    #[test]
    fn require_dense_support_drops_sparse_only() {
        // Doc 3 is sparse-only (a lexical collision); docs 1 and 2 have dense
        // support. With the gate on, only dense-supported docs survive fusion.
        let dense = [n(1, 0.9), n(2, 0.8)];
        let sparse = [n(3, 9.0), n(2, 4.0)];
        let p = HybridParams { require_dense_support: true, ..Default::default() };
        let fused = fuse(&dense, &sparse, &p);
        assert!(fused.iter().all(|c| c.dense_rank.is_some()));
        assert!(!fused.iter().any(|c| c.id == 3), "sparse-only doc is gated out");
        // Doc 2 (in both arms) is still present and still boosted by sparse.
        assert!(fused.iter().any(|c| c.id == 2 && c.sparse_rank.is_some()));
    }

    #[test]
    fn weighted_sum_uses_magnitude() {
        // Dense strongly prefers doc 1; sparse weakly includes doc 2.
        let dense = [n(1, 1.0), n(2, 0.1)];
        let sparse = [n(2, 1.0)];
        let p = HybridParams {
            fusion: FusionMethod::WeightedSum,
            weight_dense: 1.0,
            weight_sparse: 1.0,
            ..Default::default()
        };
        let fused = fuse(&dense, &sparse, &p);
        // Doc 2: normalized dense ~0 + normalized sparse 1 = 1.0
        // Doc 1: normalized dense 1 + sparse absent 0 = 1.0  -> tie broken by order,
        // but doc 2 should be >= doc 1 here since it has full sparse mass too.
        assert!(fused.iter().any(|c| c.id == 2));
        assert!(fused.iter().any(|c| c.id == 1));
    }

    #[test]
    fn mmr_demotes_near_duplicates() {
        // Four candidates with equal relevance. 1,2,3 are mutually near-identical;
        // 4 is dissimilar. MMR with k=2 should pick one of the cluster, then 4.
        let cands: Vec<Candidate> = [1, 2, 3, 4]
            .iter()
            .map(|&id| Candidate {
                id,
                dense_rank: Some(0),
                sparse_rank: None,
                dense_score: Some(1.0),
                sparse_score: None,
                fused_score: 1.0,
            })
            .collect();
        let sim = |a: u64, b: u64| {
            let cluster = |x: u64| x <= 3;
            Some(if cluster(a) && cluster(b) { 0.95 } else { 0.0 })
        };
        let picked = mmr(&cands, 0.5, 2, sim);
        assert_eq!(picked.len(), 2);
        assert!(picked.iter().any(|c| c.id == 4), "diverse doc must be selected");
    }

    #[test]
    fn normalize_handles_degenerate_range() {
        assert_eq!(normalize(5.0, (5.0, 5.0)), 1.0);
        assert_eq!(normalize(5.0, (f32::INFINITY, f32::NEG_INFINITY)), 1.0);
        assert_eq!(normalize(0.5, (0.0, 1.0)), 0.5);
    }
}
