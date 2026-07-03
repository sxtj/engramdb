//! A deterministic feature-hashing embedder.
//!
//! This is the "hashing trick": tokens (words and character n-grams) are hashed
//! into a fixed-dimensional space with signed counts, then the vector is
//! L2-normalised. It captures lexical / sub-word overlap, needs no model
//! download, and is fully deterministic — ideal as a default and for tests.
//! For semantic search, swap in a transformer-based [`super::Embedder`].

use super::Embedder;
use crate::distance::normalize;
use crate::error::{Result, VdbError};

pub struct HashingEmbedder {
    dim: usize,
    /// Size of character n-grams to include alongside whole words (0 disables).
    char_ngram: usize,
}

impl HashingEmbedder {
    pub fn new(dim: usize) -> Self {
        assert!(dim > 0, "embedding dim must be > 0");
        HashingEmbedder { dim, char_ngram: 3 }
    }

    /// Disable character n-grams (word-only features).
    pub fn words_only(mut self) -> Self {
        self.char_ngram = 0;
        self
    }

    #[inline]
    fn add_feature(&self, vec: &mut [f32], token: &str) {
        let h = fnv1a(token.as_bytes());
        let idx = (h % self.dim as u64) as usize;
        // A second hash bit decides the sign, reducing collision bias.
        let sign = if (h >> 32) & 1 == 0 { 1.0 } else { -1.0 };
        vec[idx] += sign;
    }
}

impl Default for HashingEmbedder {
    fn default() -> Self {
        HashingEmbedder::new(384)
    }
}

impl Embedder for HashingEmbedder {
    fn dim(&self) -> usize {
        self.dim
    }

    fn embed(&self, text: &str) -> Result<Vec<f32>> {
        if text.trim().is_empty() {
            return Err(VdbError::EmptyInput);
        }
        let mut v = vec![0.0f32; self.dim];
        let lower = text.to_lowercase();

        // One reusable buffer of char-start byte offsets, so n-grams are hashed
        // as borrowed `&str` slices — no per-word `Vec<char>` and no per-gram
        // `String` allocation.
        let mut bounds: Vec<usize> = Vec::new();

        for word in lower.split(|c: char| !c.is_alphanumeric()) {
            if word.is_empty() {
                continue;
            }
            self.add_feature(&mut v, word);

            if self.char_ngram > 0 {
                bounds.clear();
                bounds.extend(word.char_indices().map(|(i, _)| i));
                bounds.push(word.len());
                let nchars = bounds.len() - 1;
                if nchars >= self.char_ngram {
                    for s in 0..=(nchars - self.char_ngram) {
                        let gram = &word[bounds[s]..bounds[s + self.char_ngram]];
                        self.add_feature(&mut v, gram);
                    }
                }
            }
        }

        normalize(&mut v);
        Ok(v)
    }
}

/// FNV-1a 64-bit hash — small, fast, good enough for feature hashing.
#[inline]
fn fnv1a(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::distance::cosine;

    #[test]
    fn similar_text_scores_higher() {
        let e = HashingEmbedder::new(256);
        let a = e.embed("the quick brown fox jumps").unwrap();
        let b = e.embed("a quick brown fox leaps").unwrap();
        let c = e.embed("entirely unrelated financial report").unwrap();
        assert!(cosine(&a, &b) > cosine(&a, &c));
    }

    #[test]
    fn deterministic() {
        let e = HashingEmbedder::new(128);
        assert_eq!(e.embed("hello world").unwrap(), e.embed("hello world").unwrap());
    }
}
