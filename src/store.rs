//! Vector storage with optional quantization, stable ids, and tombstones.
//!
//! A [`VectorStore`] owns the raw vectors and the bookkeeping shared by every
//! index implementation:
//!
//! * **Stable external ids** (`u64`) decoupled from internal `slot` indices, so
//!   deletes/updates don't shift other entries.
//! * **Tombstones** — removed slots are marked dead and skipped by search.
//! * **Quantization** — store as full `f32`, or int8 scalar quantization for a
//!   ~4× memory reduction with negligible recall loss.
//! * **Slot reuse** — flat indexes recycle freed slots (`reuse_slots = true`);
//!   graph indexes (HNSW) keep dead slots in place for routing and reclaim them
//!   only on `compact`.

use crate::distance::{
    dot, dot_i8, dot_i8_i8, l2_squared, l2sq_i8, l2sq_i8_i8, normalize, Metric,
};
use crate::error::{Result, VdbError};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::hash::{BuildHasher, Hasher};

/// FxHash-style hasher for plain integer keys. The default `HashMap` uses
/// SipHash (DoS-resistant but slow); our ids are trusted `u64`s, so a cheap
/// multiply-rotate hash is a broad win on insert/remove/lookup.
const FX_SEED: u64 = 0x51_7c_c1_b7_27_22_0a_95;

#[derive(Default)]
pub struct FxU64Hasher {
    hash: u64,
}

impl Hasher for FxU64Hasher {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(b as u64);
        }
    }
    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.hash = (self.hash.rotate_left(5) ^ i).wrapping_mul(FX_SEED);
    }
    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.write_u64(i as u64);
    }
    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.write_u64(i as u64);
    }
    #[inline]
    fn finish(&self) -> u64 {
        self.hash
    }
}

#[derive(Default, Clone)]
pub struct FxBuild;

impl BuildHasher for FxBuild {
    type Hasher = FxU64Hasher;
    #[inline]
    fn build_hasher(&self) -> FxU64Hasher {
        FxU64Hasher::default()
    }
}

/// `id -> slot` map keyed by the fast integer hasher.
type IdMap = HashMap<u64, u32, FxBuild>;

/// How stored vectors are encoded.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Quantization {
    /// Full 32-bit floats. Exact, 4 bytes/dim.
    None,
    /// 8-bit scalar quantization with a per-vector scale. ~1 byte/dim.
    Int8,
}

#[derive(Serialize, Deserialize)]
enum Storage {
    F32(Vec<f32>),
    Int8 { codes: Vec<i8>, scales: Vec<f32> },
}

#[derive(Serialize, Deserialize)]
pub struct VectorStore {
    dim: usize,
    metric: Metric,
    quant: Quantization,
    reuse_slots: bool,

    storage: Storage,
    /// `slot -> external id`. Entry is meaningless when the slot is dead.
    slot_to_id: Vec<u64>,
    id_to_slot: IdMap,
    /// Liveness flag per slot.
    live: Vec<bool>,
    /// Recyclable dead slots (only populated when `reuse_slots`).
    free: Vec<u32>,
    live_count: usize,
}

impl VectorStore {
    pub fn new(dim: usize, metric: Metric, quant: Quantization, reuse_slots: bool) -> Self {
        let storage = match quant {
            Quantization::None => Storage::F32(Vec::new()),
            Quantization::Int8 => Storage::Int8 {
                codes: Vec::new(),
                scales: Vec::new(),
            },
        };
        VectorStore {
            dim,
            metric,
            quant,
            reuse_slots,
            storage,
            slot_to_id: Vec::new(),
            id_to_slot: IdMap::default(),
            live: Vec::new(),
            free: Vec::new(),
            live_count: 0,
        }
    }

    pub fn dim(&self) -> usize {
        self.dim
    }
    pub fn metric(&self) -> Metric {
        self.metric
    }
    pub fn quantization(&self) -> Quantization {
        self.quant
    }
    /// Number of live vectors.
    pub fn len(&self) -> usize {
        self.live_count
    }
    pub fn is_empty(&self) -> bool {
        self.live_count == 0
    }
    /// Total slots, including tombstoned ones.
    pub fn capacity(&self) -> usize {
        self.live.len()
    }
    pub fn contains(&self, id: u64) -> bool {
        self.id_to_slot.contains_key(&id)
    }
    pub fn is_live(&self, slot: u32) -> bool {
        self.live.get(slot as usize).copied().unwrap_or(false)
    }
    pub fn id_of(&self, slot: u32) -> u64 {
        self.slot_to_id[slot as usize]
    }

    /// Normalise a query vector in place if the metric requires it.
    pub fn prepare_query(&self, q: &mut [f32]) {
        if self.metric.wants_normalized() {
            normalize(q);
        }
    }

    /// Insert a new vector under `id`. Errors if `id` already exists (callers
    /// implement update as remove + insert). Returns the assigned slot.
    pub fn insert(&mut self, id: u64, mut vector: Vec<f32>) -> Result<u32> {
        if vector.len() != self.dim {
            return Err(VdbError::DimensionMismatch {
                expected: self.dim,
                got: vector.len(),
            });
        }
        if self.id_to_slot.contains_key(&id) {
            return Err(VdbError::Parse(format!("id {id} already exists")));
        }
        if self.metric.wants_normalized() {
            normalize(&mut vector);
        }

        let slot = match self.reuse_slots {
            true => self.free.pop(),
            false => None,
        };

        let slot = match slot {
            Some(s) => {
                self.write_at(s as usize, &vector);
                self.slot_to_id[s as usize] = id;
                self.live[s as usize] = true;
                s
            }
            None => {
                let s = self.live.len() as u32;
                self.append(&vector);
                self.slot_to_id.push(id);
                self.live.push(true);
                s
            }
        };

        self.id_to_slot.insert(id, slot);
        self.live_count += 1;
        Ok(slot)
    }

    /// Tombstone the vector with `id`. Returns the freed slot, or `None` if the
    /// id was unknown.
    pub fn remove(&mut self, id: u64) -> Option<u32> {
        let slot = self.id_to_slot.remove(&id)?;
        self.live[slot as usize] = false;
        self.live_count -= 1;
        if self.reuse_slots {
            self.free.push(slot);
        }
        Some(slot)
    }

    fn append(&mut self, vector: &[f32]) {
        match &mut self.storage {
            Storage::F32(d) => d.extend_from_slice(vector),
            Storage::Int8 { codes, scales } => {
                let (q, scale) = quantize_i8(vector);
                codes.extend_from_slice(&q);
                scales.push(scale);
            }
        }
    }

    fn write_at(&mut self, slot: usize, vector: &[f32]) {
        let dim = self.dim;
        match &mut self.storage {
            Storage::F32(d) => d[slot * dim..(slot + 1) * dim].copy_from_slice(vector),
            Storage::Int8 { codes, scales } => {
                let (q, scale) = quantize_i8(vector);
                codes[slot * dim..(slot + 1) * dim].copy_from_slice(&q);
                scales[slot] = scale;
            }
        }
    }

    /// Similarity score (larger = closer) between an f32 query and slot.
    #[inline]
    pub fn score(&self, query: &[f32], slot: u32) -> f32 {
        let s = slot as usize;
        let dim = self.dim;
        match &self.storage {
            Storage::F32(d) => {
                // Cosine vectors are L2-normalised at insert and the query is
                // normalised in `prepare_query`, so cosine == dot here — and
                // `dot` is the unrolled, auto-vectorised kernel.
                let v = &d[s * dim..(s + 1) * dim];
                match self.metric {
                    Metric::Cosine | Metric::Dot => dot(query, v),
                    Metric::L2 => -l2_squared(query, v),
                }
            }
            Storage::Int8 { codes, scales } => {
                let c = &codes[s * dim..(s + 1) * dim];
                let scale = scales[s];
                match self.metric {
                    Metric::Cosine | Metric::Dot => dot_i8(query, c, scale),
                    Metric::L2 => -l2sq_i8(query, c, scale),
                }
            }
        }
    }

    /// Similarity score (larger = closer) between two stored slots. Used by the
    /// HNSW neighbour-selection heuristic.
    #[inline]
    pub fn score_slots(&self, a: u32, b: u32) -> f32 {
        let (a, b) = (a as usize, b as usize);
        let dim = self.dim;
        match &self.storage {
            Storage::F32(d) => {
                let va = &d[a * dim..(a + 1) * dim];
                let vb = &d[b * dim..(b + 1) * dim];
                match self.metric {
                    // Stored vectors are already normalised for cosine.
                    Metric::Cosine | Metric::Dot => dot(va, vb),
                    Metric::L2 => -l2_squared(va, vb),
                }
            }
            Storage::Int8 { codes, scales } => {
                let ca = &codes[a * dim..(a + 1) * dim];
                let cb = &codes[b * dim..(b + 1) * dim];
                let (sa, sb) = (scales[a], scales[b]);
                match self.metric {
                    Metric::Cosine | Metric::Dot => dot_i8_i8(ca, cb, sa, sb),
                    Metric::L2 => -l2sq_i8_i8(ca, cb, sa, sb),
                }
            }
        }
    }

    /// Reconstruct a stored vector (dequantized) — used when rebuilding.
    pub fn vector(&self, slot: u32) -> Vec<f32> {
        let s = slot as usize;
        let dim = self.dim;
        match &self.storage {
            Storage::F32(d) => d[s * dim..(s + 1) * dim].to_vec(),
            Storage::Int8 { codes, scales } => {
                let scale = scales[s];
                codes[s * dim..(s + 1) * dim]
                    .iter()
                    .map(|&c| c as f32 * scale)
                    .collect()
            }
        }
    }

    /// Live slot backing `id`, if present. (Dead/absent ids return `None`.)
    pub fn slot_of(&self, id: u64) -> Option<u32> {
        self.id_to_slot.get(&id).copied()
    }

    /// Similarity between the two stored vectors identified by external id.
    /// `None` if either id is absent. Larger = more similar (same convention as
    /// [`score`](Self::score)).
    pub fn score_ids(&self, a: u64, b: u64) -> Option<f32> {
        let (sa, sb) = (self.slot_of(a)?, self.slot_of(b)?);
        Some(self.score_slots(sa, sb))
    }

    /// Iterate live `(id, slot)` pairs.
    pub fn live_slots(&self) -> impl Iterator<Item = (u64, u32)> + '_ {
        (0..self.live.len() as u32)
            .filter(move |&s| self.live[s as usize])
            .map(move |s| (self.slot_to_id[s as usize], s))
    }

    /// Fraction of slots that are tombstoned (0.0..=1.0).
    pub fn dead_ratio(&self) -> f32 {
        if self.live.is_empty() {
            return 0.0;
        }
        let dead = self.live.len() - self.live_count;
        dead as f32 / self.live.len() as f32
    }
}

/// Quantize a vector to int8 with a per-vector scale = max|x| / 127.
fn quantize_i8(v: &[f32]) -> (Vec<i8>, f32) {
    let max_abs = v.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
    let scale = if max_abs > 0.0 { max_abs / 127.0 } else { 1.0 };
    let inv = 1.0 / scale;
    let codes = v
        .iter()
        .map(|&x| (x * inv).round().clamp(-127.0, 127.0) as i8)
        .collect();
    (codes, scale)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn insert_remove_reuse() {
        let mut s = VectorStore::new(3, Metric::L2, Quantization::None, true);
        s.insert(10, vec![1.0, 0.0, 0.0]).unwrap();
        s.insert(20, vec![0.0, 1.0, 0.0]).unwrap();
        assert_eq!(s.len(), 2);

        let slot = s.remove(10).unwrap();
        assert_eq!(s.len(), 1);
        assert!(!s.is_live(slot));

        // Reused slot for the next insert.
        let new_slot = s.insert(30, vec![0.0, 0.0, 1.0]).unwrap();
        assert_eq!(new_slot, slot);
        assert_eq!(s.len(), 2);
    }

    #[test]
    fn duplicate_id_errors() {
        let mut s = VectorStore::new(2, Metric::Dot, Quantization::None, false);
        s.insert(1, vec![1.0, 1.0]).unwrap();
        assert!(s.insert(1, vec![2.0, 2.0]).is_err());
    }

    #[test]
    fn int8_preserves_ranking() {
        let mut s = VectorStore::new(8, Metric::Cosine, Quantization::Int8, false);
        let a: Vec<f32> = vec![1.0, 0.9, 0.1, 0.0, -0.2, 0.5, 0.3, 0.8];
        let b: Vec<f32> = vec![0.9, 1.0, 0.0, 0.1, -0.1, 0.4, 0.2, 0.7]; // similar to a
        let c: Vec<f32> = vec![-1.0, 0.2, -0.9, 0.8, 0.1, -0.5, 0.9, -0.3]; // different
        s.insert(1, b).unwrap();
        s.insert(2, c).unwrap();
        let mut q = a;
        s.prepare_query(&mut q);
        // b (slot 0) should score higher than c (slot 1).
        assert!(s.score(&q, 0) > s.score(&q, 1));
    }
}
