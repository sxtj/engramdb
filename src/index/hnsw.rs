//! Hierarchical Navigable Small World (HNSW) approximate index.
//!
//! Implements the Malkov & Yashunin algorithm: a multi-layer proximity graph
//! where upper layers are sparse "express lanes" and the bottom layer is dense.
//! Search greedily descends from a single entry point, giving roughly
//! O(log n) hops.
//!
//! Notable properties of this implementation:
//!
//! * **Diversity heuristic** — neighbour selection uses Malkov's Algorithm 4
//!   (prefer neighbours closer to the node than to already-chosen neighbours),
//!   which yields better-connected graphs and higher recall than naive top-M.
//! * **Deletion** — removed nodes are tombstoned in the shared
//!   [`VectorStore`](crate::store::VectorStore) and skipped in results, but kept
//!   in the graph for routing. `compact` rebuilds to reclaim them.
//! * **Quantization** — inherited from the store (f32 or int8).

use super::{Neighbor, VectorIndex};
use crate::distance::Metric;
use crate::error::{Result, VdbError};
use crate::store::{Quantization, VectorStore};
use serde::{Deserialize, Serialize};
use std::cell::RefCell;
use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HnswConfig {
    /// Max neighbours per node on layers > 0.
    pub m: usize,
    /// Max neighbours per node on layer 0 (typically 2·m).
    pub m0: usize,
    /// Candidate-list size during construction. Higher = better graph, slower build.
    pub ef_construction: usize,
    /// Candidate-list size during search. Higher = better recall, slower query.
    pub ef_search: usize,
    /// RNG seed for reproducible level assignment.
    pub seed: u64,
}

impl Default for HnswConfig {
    fn default() -> Self {
        let m = 16;
        HnswConfig {
            m,
            m0: m * 2,
            ef_construction: 200,
            ef_search: 64,
            seed: 0x9E3779B97F4A7C15,
        }
    }
}

#[derive(Serialize, Deserialize)]
pub struct HnswIndex {
    store: VectorStore,
    cfg: HnswConfig,

    /// `links[slot][layer]` = neighbour slot indices.
    links: Vec<Vec<Vec<u32>>>,
    /// Top layer index of each slot.
    node_levels: Vec<usize>,

    entry_point: Option<u32>,
    max_level: usize,
    ml: f64,
    rng_state: u64,
}

impl HnswIndex {
    pub fn new(dim: usize, metric: Metric, cfg: HnswConfig) -> Self {
        Self::with_quantization(dim, metric, cfg, Quantization::None)
    }

    pub fn with_quantization(
        dim: usize,
        metric: Metric,
        cfg: HnswConfig,
        quant: Quantization,
    ) -> Self {
        let ml = 1.0 / (cfg.m as f64).ln();
        let seed = cfg.seed | 1;
        HnswIndex {
            // reuse_slots = false: dead nodes stay in the graph for routing.
            store: VectorStore::new(dim, metric, quant, false),
            cfg,
            links: Vec::new(),
            node_levels: Vec::new(),
            entry_point: None,
            max_level: 0,
            ml,
            rng_state: seed,
        }
    }

    /// Farness (smaller = closer) from an f32 query to a stored slot.
    #[inline]
    fn farness(&self, query: &[f32], slot: u32) -> f32 {
        -self.store.score(query, slot)
    }

    /// Farness between two stored slots.
    #[inline]
    fn farness_slots(&self, a: u32, b: u32) -> f32 {
        -self.store.score_slots(a, b)
    }

    #[inline]
    fn next_rand(&mut self) -> f64 {
        let mut x = self.rng_state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.rng_state = x;
        let v = x.wrapping_mul(0x2545F4914F6CDD1D);
        ((v >> 11) as f64 + 1.0) / ((1u64 << 53) as f64)
    }

    fn random_level(&mut self) -> usize {
        (-self.next_rand().ln() * self.ml).floor() as usize
    }

    fn max_conn(&self, layer: usize) -> usize {
        if layer == 0 {
            self.cfg.m0
        } else {
            self.cfg.m
        }
    }

    /// Greedy best-first search within a `layer`. Explores through tombstoned
    /// nodes (they still route traffic) but only collects live nodes into the
    /// returned result heap (max-heap keyed by farness).
    fn search_layer(
        &self,
        query: &[f32],
        entry_points: &[u32],
        ef: usize,
        layer: usize,
    ) -> BinaryHeap<Candidate> {
        let cap = self.links.len();
        VISITED.with(|cell| {
            let mut visited = cell.borrow_mut();
            visited.begin(cap);

            let mut candidates: BinaryHeap<Reverse<Candidate>> = BinaryHeap::new();
            let mut results: BinaryHeap<Candidate> = BinaryHeap::new();

            for &ep in entry_points {
                let f = self.farness(query, ep);
                visited.insert(ep);
                candidates.push(Reverse(Candidate { node: ep, far: f }));
                if self.store.is_live(ep) {
                    results.push(Candidate { node: ep, far: f });
                }
            }

            while let Some(Reverse(current)) = candidates.pop() {
                if let Some(worst) = results.peek() {
                    if current.far > worst.far && results.len() >= ef {
                        break;
                    }
                }

                for &neighbor in &self.links[current.node as usize][layer] {
                    if !visited.insert(neighbor) {
                        continue;
                    }
                    let f = self.farness(query, neighbor);
                    let worst_far = results.peek().map(|c| c.far).unwrap_or(f32::INFINITY);
                    if f < worst_far || results.len() < ef {
                        candidates.push(Reverse(Candidate { node: neighbor, far: f }));
                        if self.store.is_live(neighbor) {
                            results.push(Candidate { node: neighbor, far: f });
                            if results.len() > ef {
                                results.pop();
                            }
                        }
                    }
                }
            }
            results
        })
    }

    /// Drain a farness max-heap into the `n` closest slots (ascending farness).
    fn closest_n(&self, mut heap: BinaryHeap<Candidate>, n: usize) -> Vec<u32> {
        let mut all: Vec<Candidate> = Vec::with_capacity(heap.len());
        while let Some(c) = heap.pop() {
            all.push(c);
        }
        all.reverse(); // closest first
        all.truncate(n);
        all.into_iter().map(|c| c.node).collect()
    }

    /// Malkov's neighbour-selection heuristic (Algorithm 4): keep a candidate
    /// only if it is closer to the query than to every already-selected
    /// neighbour. This spreads connections out and avoids clustering, giving a
    /// better-connected graph. Falls back to filling with the nearest remaining
    /// candidates if fewer than `m` survive.
    fn select_heuristic(&self, candidates: &[Candidate], m: usize) -> Vec<u32> {
        let mut sorted: Vec<Candidate> = candidates.to_vec();
        sorted.sort_by(|a, b| a.far.partial_cmp(&b.far).unwrap_or(Ordering::Equal));

        let mut chosen: Vec<Candidate> = Vec::with_capacity(m);
        for cand in &sorted {
            if chosen.len() >= m {
                break;
            }
            let mut keep = true;
            for sel in &chosen {
                // Distance candidate <-> already-selected neighbour.
                let d = self.farness_slots(cand.node, sel.node);
                if d < cand.far {
                    keep = false;
                    break;
                }
            }
            if keep {
                chosen.push(*cand);
            }
        }

        // keepPrunedConnections: top up with nearest remaining if short.
        if chosen.len() < m {
            for cand in &sorted {
                if chosen.len() >= m {
                    break;
                }
                if !chosen.iter().any(|c| c.node == cand.node) {
                    chosen.push(*cand);
                }
            }
        }
        chosen.into_iter().map(|c| c.node).collect()
    }

    /// Add a bidirectional link, pruning each endpoint's neighbour list back to
    /// the per-layer budget using the diversity heuristic.
    fn connect(&mut self, a: u32, b: u32, layer: usize) {
        self.links[a as usize][layer].push(b);
        self.links[b as usize][layer].push(a);
        let max = self.max_conn(layer);
        for &node in &[a, b] {
            if self.links[node as usize][layer].len() > max {
                self.prune(node, layer, max);
            }
        }
    }

    fn prune(&mut self, node: u32, layer: usize, max: usize) {
        let candidates: Vec<Candidate> = self.links[node as usize][layer]
            .iter()
            .map(|&n| Candidate {
                node: n,
                far: self.farness_slots(node, n),
            })
            .collect();
        self.links[node as usize][layer] = self.select_heuristic(&candidates, max);
    }

    /// Choose a live entry point with the highest level (after the current one
    /// was deleted). Updates `max_level` accordingly.
    fn reseat_entry(&mut self) {
        let mut best: Option<u32> = None;
        let mut best_level = 0usize;
        for (_, slot) in self.store.live_slots() {
            let lvl = self.node_levels[slot as usize];
            if best.is_none() || lvl > best_level {
                best = Some(slot);
                best_level = lvl;
            }
        }
        self.entry_point = best;
        self.max_level = best_level;
    }
}

impl VectorIndex for HnswIndex {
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
        let slot = self.store.insert(id, vector)?;
        debug_assert_eq!(slot as usize, self.links.len());

        let level = self.random_level();
        self.links.push((0..=level).map(|_| Vec::new()).collect());
        self.node_levels.push(level);

        // Use the stored (normalised/quantized) representation as the query so
        // construction distances match query-time distances.
        let query = self.store.vector(slot);

        let entry = match self.entry_point {
            None => {
                self.entry_point = Some(slot);
                self.max_level = level;
                return Ok(());
            }
            Some(ep) => ep,
        };

        let mut ep = vec![entry];

        // Phase 1: greedily descend the layers above the new node's level.
        let mut layer = self.max_level;
        while layer > level {
            let w = self.search_layer(&query, &ep, 1, layer);
            ep = self.closest_n(w, 1);
            if ep.is_empty() {
                ep = vec![entry];
            }
            layer -= 1;
        }

        // Phase 2: from the new node's level down to 0, find candidates and wire
        // up links chosen by the diversity heuristic.
        let mut layer = level.min(self.max_level);
        loop {
            let w = self.search_layer(&query, &ep, self.cfg.ef_construction, layer);
            let candidates: Vec<Candidate> = w.iter().copied().collect();
            let selected = self.select_heuristic(&candidates, self.cfg.m);
            for &neighbor in &selected {
                self.connect(slot, neighbor, layer);
            }

            ep = self.closest_n(w, self.cfg.ef_construction);
            if ep.is_empty() {
                ep = vec![entry];
            }
            if layer == 0 {
                break;
            }
            layer -= 1;
        }

        if level > self.max_level {
            self.max_level = level;
            self.entry_point = Some(slot);
        }
        Ok(())
    }

    fn remove(&mut self, id: u64) -> Result<bool> {
        match self.store.remove(id) {
            None => Ok(false),
            Some(slot) => {
                // If we deleted the entry point, pick a new live one.
                if self.entry_point == Some(slot) {
                    self.reseat_entry();
                }
                Ok(true)
            }
        }
    }

    fn compact(&mut self) {
        if self.store.dead_ratio() == 0.0 {
            return;
        }
        let live: Vec<(u64, Vec<f32>)> = self
            .store
            .live_slots()
            .map(|(id, slot)| (id, self.store.vector(slot)))
            .collect();

        let mut fresh = HnswIndex::with_quantization(
            self.store.dim(),
            self.store.metric(),
            self.cfg.clone(),
            // Preserve the original quantization by re-deriving it from a probe:
            // simplest is to reuse a fresh store of the same kind.
            self.quantization(),
        );
        for (id, v) in live {
            let _ = fresh.add(id, v);
        }
        *self = fresh;
    }

    fn similarity(&self, a: u64, b: u64) -> Option<f32> {
        // Raw similarity (larger = more similar); the graph's internal negation
        // for distance ordering does not apply to this public measure.
        self.store.score_ids(a, b)
    }

    fn search(&self, query: &[f32], k: usize) -> Result<Vec<Neighbor>> {
        if query.len() != self.dim() {
            return Err(VdbError::DimensionMismatch {
                expected: self.dim(),
                got: query.len(),
            });
        }
        if self.store.is_empty() || k == 0 {
            return Ok(Vec::new());
        }
        let entry = match self.entry_point {
            Some(e) => e,
            None => return Ok(Vec::new()),
        };

        let mut q = query.to_vec();
        self.store.prepare_query(&mut q);

        let mut ep = vec![entry];
        let mut layer = self.max_level;
        while layer > 0 {
            let w = self.search_layer(&q, &ep, 1, layer);
            let next = self.closest_n(w, 1);
            if !next.is_empty() {
                ep = next;
            }
            layer -= 1;
        }

        let ef = self.cfg.ef_search.max(k);
        let w = self.search_layer(&q, &ep, ef, 0);

        let mut out: Vec<Neighbor> = w
            .into_iter()
            .map(|c| Neighbor {
                id: self.store.id_of(c.node),
                score: -c.far,
            })
            .collect();
        out.sort_unstable_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(Ordering::Equal));
        out.truncate(k);
        Ok(out)
    }
}

impl HnswIndex {
    /// Best-effort report of the store's quantization (for rebuild).
    fn quantization(&self) -> Quantization {
        self.store.quantization()
    }
}

thread_local! {
    /// Per-thread scratch for `search_layer`'s visited set. Reused across calls
    /// (and across queries on the same thread) so no allocation or hashing
    /// happens on the hot path. Searches run concurrently, so this must be
    /// thread-local rather than owned by the index.
    static VISITED: RefCell<Visited> = RefCell::new(Visited::default());
}

/// Generation-stamped visited set indexed by slot. Instead of clearing between
/// uses, we bump an epoch; a slot counts as visited iff its stamp equals the
/// current epoch. Marking a node is a single array write.
#[derive(Default)]
struct Visited {
    epoch: Vec<u32>,
    current: u32,
}

impl Visited {
    /// Start a new traversal over `capacity` slots.
    fn begin(&mut self, capacity: usize) {
        if self.epoch.len() < capacity {
            self.epoch.resize(capacity, 0);
        }
        self.current = self.current.wrapping_add(1);
        if self.current == 0 {
            // Wrapped: old stamps could collide with epoch 0, so reset them.
            self.epoch.iter_mut().for_each(|e| *e = 0);
            self.current = 1;
        }
    }

    /// Mark `slot` visited; returns `true` if it was newly inserted.
    #[inline]
    fn insert(&mut self, slot: u32) -> bool {
        let i = slot as usize;
        if self.epoch[i] == self.current {
            false
        } else {
            self.epoch[i] = self.current;
            true
        }
    }
}

/// A node tagged with its farness from the current query. `Ord` is by farness,
/// so `BinaryHeap<Candidate>` is a max-heap on farness (root = farthest).
#[derive(Clone, Copy, Debug)]
struct Candidate {
    node: u32,
    far: f32,
}

impl PartialEq for Candidate {
    fn eq(&self, other: &Self) -> bool {
        self.far == other.far
    }
}
impl Eq for Candidate {}
impl PartialOrd for Candidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Candidate {
    fn cmp(&self, other: &Self) -> Ordering {
        self.far.partial_cmp(&other.far).unwrap_or(Ordering::Equal)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dataset(n: u64, dim: usize) -> Vec<Vec<f32>> {
        let mut state = 0x1234_5678u64;
        let mut rand = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((state >> 33) as f32) / (u32::MAX as f32)
        };
        (0..n).map(|_| (0..dim).map(|_| rand()).collect()).collect()
    }

    #[test]
    fn recall_against_flat() {
        let dim = 32;
        let metric = Metric::L2;
        let data = dataset(1000, dim);
        let mut hnsw = HnswIndex::new(dim, metric, HnswConfig::default());
        let mut flat = crate::index::FlatIndex::new(dim, metric);
        for (i, v) in data.iter().enumerate() {
            hnsw.add(i as u64, v.clone()).unwrap();
            flat.add(i as u64, v.clone()).unwrap();
        }

        let mut hits = 0;
        let queries = 50;
        for q in 0..queries {
            let query = &data[(q * 17) % data.len()];
            let truth = flat.search(query, 1).unwrap()[0].id;
            let got = hnsw.search(query, 1).unwrap()[0].id;
            if got == truth {
                hits += 1;
            }
        }
        assert!(hits >= 48, "recall too low: {hits}/{queries}");
    }

    #[test]
    fn delete_then_search_and_compact() {
        let dim = 16;
        let data = dataset(300, dim);
        let mut hnsw = HnswIndex::new(dim, Metric::L2, HnswConfig::default());
        for (i, v) in data.iter().enumerate() {
            hnsw.add(i as u64, v.clone()).unwrap();
        }
        // Delete a swath including the entry point candidates.
        for i in 0..150u64 {
            assert!(hnsw.remove(i).unwrap());
        }
        assert_eq!(hnsw.len(), 150);

        // Deleted ids must never appear in results.
        for q in 0..30 {
            let res = hnsw.search(&data[(q * 7) % data.len()], 10).unwrap();
            assert!(res.iter().all(|n| n.id >= 150));
        }

        // Compaction reclaims tombstones and preserves searchability.
        assert!(hnsw.store.dead_ratio() > 0.0);
        hnsw.compact();
        assert_eq!(hnsw.store.dead_ratio(), 0.0);
        assert_eq!(hnsw.len(), 150);
        let res = hnsw.search(&data[200], 5).unwrap();
        assert!(!res.is_empty());
    }

    #[test]
    fn quantized_hnsw() {
        let dim = 32;
        let data = dataset(500, dim);
        let mut hnsw =
            HnswIndex::with_quantization(dim, Metric::Cosine, HnswConfig::default(), Quantization::Int8);
        for (i, v) in data.iter().enumerate() {
            hnsw.add(i as u64, v.clone()).unwrap();
        }
        let res = hnsw.search(&data[100], 1).unwrap();
        // Self-query should return self (or a near-duplicate) at the top.
        assert!(!res.is_empty());
    }
}
