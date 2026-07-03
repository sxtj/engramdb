//! Distance / similarity kernels.
//!
//! Vectors are plain `&[f32]` slices. The hot loops are written so that the
//! compiler auto-vectorises them (unrolled by 8, no early exits, fused
//! multiply-adds), which gives most of the benefit of hand-written SIMD while
//! staying on stable Rust and portable across architectures.

use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Metric {
    /// Cosine similarity. Higher is more similar. Assumes normalised vectors
    /// for the fast path; falls back to full cosine otherwise.
    Cosine,
    /// Inner (dot) product. Higher is more similar.
    Dot,
    /// Squared Euclidean (L2) distance. Lower is more similar.
    L2,
}

impl Metric {
    /// Returns a *score* where, for every metric, **larger means closer**.
    /// This lets the index treat all metrics uniformly (max-heap of scores).
    #[inline]
    pub fn score(self, a: &[f32], b: &[f32]) -> f32 {
        match self {
            Metric::Cosine => cosine(a, b),
            Metric::Dot => dot(a, b),
            Metric::L2 => -l2_squared(a, b),
        }
    }

    /// Whether vectors should be L2-normalised at insert time for this metric.
    #[inline]
    pub fn wants_normalized(self) -> bool {
        matches!(self, Metric::Cosine)
    }
}

/// Dot product, unrolled by 8 to encourage SIMD codegen.
#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let n = a.len();
    let mut acc = [0.0f32; 8];
    let chunks = n / 8;

    for c in 0..chunks {
        let base = c * 8;
        // Bounds checks hoisted out by the slicing below.
        let ax = &a[base..base + 8];
        let bx = &b[base..base + 8];
        for i in 0..8 {
            acc[i] += ax[i] * bx[i];
        }
    }

    let mut sum = ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
    for i in (chunks * 8)..n {
        sum += a[i] * b[i];
    }
    sum
}

/// Squared L2 distance, unrolled by 8.
#[inline]
pub fn l2_squared(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let n = a.len();
    let mut acc = [0.0f32; 8];
    let chunks = n / 8;

    for c in 0..chunks {
        let base = c * 8;
        let ax = &a[base..base + 8];
        let bx = &b[base..base + 8];
        for i in 0..8 {
            let d = ax[i] - bx[i];
            acc[i] += d * d;
        }
    }

    let mut sum = ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
    for i in (chunks * 8)..n {
        let d = a[i] - b[i];
        sum += d * d;
    }
    sum
}

/// Full cosine similarity. If both vectors are already unit-length this equals
/// their dot product, but we compute the safe version to avoid surprises.
#[inline]
pub fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let mut d = 0.0f32;
    let mut na = 0.0f32;
    let mut nb = 0.0f32;
    for i in 0..a.len() {
        d += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    let denom = (na.sqrt() * nb.sqrt()).max(f32::MIN_POSITIVE);
    d / denom
}

/// L2-normalise a vector in place. No-op for the zero vector.
#[inline]
pub fn normalize(v: &mut [f32]) {
    let mut norm = 0.0f32;
    for &x in v.iter() {
        norm += x * x;
    }
    norm = norm.sqrt();
    if norm > f32::MIN_POSITIVE {
        let inv = 1.0 / norm;
        for x in v.iter_mut() {
            *x *= inv;
        }
    }
}

// ---------------------------------------------------------------------------
// Quantized (int8 scalar) kernels.
//
// Stored vectors are quantized to `i8` with a per-vector `scale` such that the
// real value is `code * scale`. These kernels fuse dequantisation into the
// distance computation so no scratch buffers are allocated.
// ---------------------------------------------------------------------------

/// Dot product of an f32 query with an int8-quantized stored vector.
#[inline]
pub fn dot_i8(q: &[f32], codes: &[i8], scale: f32) -> f32 {
    debug_assert_eq!(q.len(), codes.len());
    let mut acc = 0.0f32;
    for i in 0..q.len() {
        acc += q[i] * codes[i] as f32;
    }
    acc * scale
}

/// Squared L2 distance between an f32 query and an int8-quantized vector.
#[inline]
pub fn l2sq_i8(q: &[f32], codes: &[i8], scale: f32) -> f32 {
    debug_assert_eq!(q.len(), codes.len());
    let mut acc = 0.0f32;
    for i in 0..q.len() {
        let d = q[i] - codes[i] as f32 * scale;
        acc += d * d;
    }
    acc
}

/// Dot product of two int8-quantized vectors (integer accumulation, then scaled).
#[inline]
pub fn dot_i8_i8(a: &[i8], b: &[i8], sa: f32, sb: f32) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc: i32 = 0;
    for i in 0..a.len() {
        acc += a[i] as i32 * b[i] as i32;
    }
    acc as f32 * sa * sb
}

/// Squared L2 distance between two int8-quantized vectors.
#[inline]
pub fn l2sq_i8_i8(a: &[i8], b: &[i8], sa: f32, sb: f32) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc = 0.0f32;
    for i in 0..a.len() {
        let d = a[i] as f32 * sa - b[i] as f32 * sb;
        acc += d * d;
    }
    acc
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dot_matches_naive() {
        let a: Vec<f32> = (0..37).map(|i| i as f32 * 0.5).collect();
        let b: Vec<f32> = (0..37).map(|i| (i as f32).sin()).collect();
        let naive: f32 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
        assert!((dot(&a, &b) - naive).abs() < 1e-3);
    }

    #[test]
    fn normalized_cosine_is_dot() {
        let mut a: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0];
        let mut b: Vec<f32> = vec![4.0, 3.0, 2.0, 1.0];
        normalize(&mut a);
        normalize(&mut b);
        assert!((cosine(&a, &b) - dot(&a, &b)).abs() < 1e-5);
    }
}
