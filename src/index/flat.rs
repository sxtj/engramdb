//! Exact brute-force index.
//!
//! Backed by a [`VectorStore`] with slot reuse enabled, so deletes recycle
//! storage immediately. Queries scan every live slot in parallel with rayon and
//! keep the top-k via a partial sort. Recall is perfect; cost is O(n·dim).

use super::{Neighbor, VectorIndex};
use crate::distance::Metric;
use crate::error::Result;
use crate::store::{Quantization, VectorStore};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;

#[derive(Serialize, Deserialize)]
pub struct FlatIndex {
    store: VectorStore,
}

impl FlatIndex {
    pub fn new(dim: usize, metric: Metric) -> Self {
        Self::with_quantization(dim, metric, Quantization::None)
    }

    pub fn with_quantization(dim: usize, metric: Metric, quant: Quantization) -> Self {
        FlatIndex {
            // reuse_slots = true: no graph, so freed slots are safe to recycle.
            store: VectorStore::new(dim, metric, quant, true),
        }
    }
}

impl VectorIndex for FlatIndex {
    fn dim(&self) -> usize {
        self.store.dim()
    }
    fn metric(&self) -> Metric {
        self.store.metric()
    }
    fn len(&self) -> usize {
        self.store.len()
    }
    fn contains(&self, id: u64) -> bool {
        self.store.contains(id)
    }

    fn add(&mut self, id: u64, vector: Vec<f32>) -> Result<()> {
        self.store.insert(id, vector)?;
        Ok(())
    }

    fn remove(&mut self, id: u64) -> Result<bool> {
        Ok(self.store.remove(id).is_some())
    }

    fn compact(&mut self) {
        // Flat reuses slots already; nothing to reclaim.
    }

    fn similarity(&self, a: u64, b: u64) -> Option<f32> {
        self.store.score_ids(a, b)
    }

    fn search(&self, query: &[f32], k: usize) -> Result<Vec<Neighbor>> {
        if query.len() != self.dim() {
            return Err(crate::error::VdbError::DimensionMismatch {
                expected: self.dim(),
                got: query.len(),
            });
        }
        if self.store.is_empty() || k == 0 {
            return Ok(Vec::new());
        }

        let mut q = query.to_vec();
        self.store.prepare_query(&mut q);

        // Score every live slot in parallel, but keep only a per-thread bounded
        // top-k (a min-heap of size k) instead of materialising every neighbor.
        // When k ≪ n this avoids an O(n) scratch Vec and the final full sort.
        let heap = (0..self.store.capacity() as u32)
            .into_par_iter()
            .filter(|&slot| self.store.is_live(slot))
            .fold(BinaryHeap::new, |mut heap, slot| {
                push_bounded(
                    &mut heap,
                    Scored {
                        id: self.store.id_of(slot),
                        score: self.store.score(&q, slot),
                    },
                    k,
                );
                heap
            })
            .reduce(BinaryHeap::new, |mut a, b| {
                for Reverse(s) in b {
                    push_bounded(&mut a, s, k);
                }
                a
            });

        let mut out: Vec<Neighbor> = heap
            .into_iter()
            .map(|Reverse(s)| Neighbor { id: s.id, score: s.score })
            .collect();
        out.sort_unstable_by(|a, b| {
            b.score.partial_cmp(&a.score).unwrap_or(Ordering::Equal)
        });
        Ok(out)
    }
}

/// A scored id ordered by score (`total_cmp`, so NaN is handled). Used as the
/// element of a min-heap (`BinaryHeap<Reverse<Scored>>`) so the *smallest* score
/// sits at the root and is evicted first.
#[derive(Clone, Copy)]
struct Scored {
    id: u64,
    score: f32,
}

impl PartialEq for Scored {
    fn eq(&self, other: &Self) -> bool {
        self.score == other.score
    }
}
impl Eq for Scored {}
impl PartialOrd for Scored {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Scored {
    fn cmp(&self, other: &Self) -> Ordering {
        self.score.total_cmp(&other.score)
    }
}

/// Push `s` into a bounded min-heap, keeping at most the `k` highest scores.
#[inline]
fn push_bounded(heap: &mut BinaryHeap<Reverse<Scored>>, s: Scored, k: usize) {
    if heap.len() < k {
        heap.push(Reverse(s));
    } else if let Some(Reverse(min)) = heap.peek() {
        if s.score > min.score {
            heap.pop();
            heap.push(Reverse(s));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_nearest() {
        let mut idx = FlatIndex::new(3, Metric::L2);
        idx.add(1, vec![0.0, 0.0, 0.0]).unwrap();
        idx.add(2, vec![1.0, 0.0, 0.0]).unwrap();
        idx.add(3, vec![10.0, 10.0, 10.0]).unwrap();
        let res = idx.search(&[0.1, 0.0, 0.0], 2).unwrap();
        assert_eq!(res[0].id, 1);
        assert_eq!(res[1].id, 2);
    }

    #[test]
    fn delete_excludes_from_results() {
        let mut idx = FlatIndex::new(3, Metric::L2);
        idx.add(1, vec![0.0, 0.0, 0.0]).unwrap();
        idx.add(2, vec![1.0, 0.0, 0.0]).unwrap();
        assert!(idx.remove(1).unwrap());
        assert!(!idx.contains(1));
        let res = idx.search(&[0.1, 0.0, 0.0], 5).unwrap();
        assert_eq!(res.len(), 1);
        assert_eq!(res[0].id, 2);
    }

    #[test]
    fn int8_quantized_search() {
        let mut idx = FlatIndex::with_quantization(4, Metric::Cosine, Quantization::Int8);
        idx.add(1, vec![1.0, 0.0, 0.0, 0.0]).unwrap();
        idx.add(2, vec![0.0, 1.0, 0.0, 0.0]).unwrap();
        let res = idx.search(&[0.9, 0.1, 0.0, 0.0], 1).unwrap();
        assert_eq!(res[0].id, 1);
    }
}
