//! BM25 lexical index for hybrid (sparse + dense) retrieval.
//!
//! Dense vector search captures semantic similarity but misses exact-term
//! matches — identifiers, error codes, rare proper nouns. This is a classic
//! BM25 inverted index over chunk text; its ranked output is fused with the
//! dense ranking (see [`VectorDb::search_hybrid`](crate::VectorDb::search_hybrid))
//! via reciprocal-rank fusion.
//!
//! It is intentionally dependency-free: a simple lowercase/alphanumeric
//! tokenizer with a small stopword list. Good enough to recover the exact-term
//! recall that dense search lacks.

use crate::index::Neighbor;
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::collections::HashMap;

/// BM25 term-frequency saturation.
const K1: f32 = 1.2;
/// BM25 length-normalisation strength.
const B: f32 = 0.75;

/// An inverted index supporting BM25 scoring, with add/remove of documents by
/// the same stable ids used by the vector index.
#[derive(Default, Serialize, Deserialize)]
pub struct Bm25Index {
    /// term -> (doc id -> term frequency in that doc).
    postings: HashMap<String, HashMap<u64, u32>>,
    /// doc id -> the distinct terms it contains (forward index, so removal is
    /// cheap: we know exactly which postings to touch).
    doc_terms: HashMap<u64, Vec<String>>,
    /// doc id -> token count (document length, for length normalisation).
    doc_len: HashMap<u64, u32>,
    /// Running sum of all document lengths, for the average-length term.
    total_len: u64,
}

impl Bm25Index {
    pub fn len(&self) -> usize {
        self.doc_len.len()
    }

    pub fn is_empty(&self) -> bool {
        self.doc_len.is_empty()
    }

    /// Index `text` under `id`. Re-adding an existing id replaces it.
    pub fn add(&mut self, id: u64, text: &str) {
        if self.doc_terms.contains_key(&id) {
            self.remove(id);
        }
        let tokens = tokenize(text);
        let len = tokens.len() as u32;

        let mut tf: HashMap<String, u32> = HashMap::new();
        for t in tokens {
            *tf.entry(t).or_default() += 1;
        }
        let mut terms = Vec::with_capacity(tf.len());
        for (term, f) in tf {
            self.postings.entry(term.clone()).or_default().insert(id, f);
            terms.push(term);
        }
        self.doc_terms.insert(id, terms);
        self.doc_len.insert(id, len);
        self.total_len += len as u64;
    }

    /// Remove the document with `id`. Returns whether it existed.
    pub fn remove(&mut self, id: u64) -> bool {
        let Some(terms) = self.doc_terms.remove(&id) else {
            return false;
        };
        for term in terms {
            if let Some(p) = self.postings.get_mut(&term) {
                p.remove(&id);
                if p.is_empty() {
                    self.postings.remove(&term);
                }
            }
        }
        if let Some(len) = self.doc_len.remove(&id) {
            self.total_len -= len as u64;
        }
        true
    }

    /// Top-`k` documents for `query` by BM25 score, best first. Only documents
    /// sharing at least one query term can score, so results inherently imply
    /// lexical overlap.
    pub fn search(&self, query: &str, k: usize) -> Vec<Neighbor> {
        if k == 0 || self.doc_len.is_empty() {
            return Vec::new();
        }
        let n = self.doc_len.len() as f32;
        let avgdl = (self.total_len as f32 / n).max(1.0);

        let mut scores: HashMap<u64, f32> = HashMap::new();
        let mut seen = std::collections::HashSet::new();
        for term in tokenize(query) {
            // Score each distinct query term once.
            if !seen.insert(term.clone()) {
                continue;
            }
            let Some(postings) = self.postings.get(&term) else {
                continue;
            };
            let df = postings.len() as f32;
            // BM25 idf with the +1 inside the log to keep it non-negative.
            let idf = (1.0 + (n - df + 0.5) / (df + 0.5)).ln();
            for (&id, &freq) in postings {
                let f = freq as f32;
                let dl = self.doc_len[&id] as f32;
                let denom = f + K1 * (1.0 - B + B * dl / avgdl);
                *scores.entry(id).or_default() += idf * (f * (K1 + 1.0)) / denom;
            }
        }

        let mut hits: Vec<Neighbor> = scores
            .into_iter()
            .map(|(id, score)| Neighbor { id, score })
            .collect();
        hits.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(Ordering::Equal));
        hits.truncate(k);
        hits
    }
}

/// A small, common English stopword set — enough to keep the highest-frequency
/// function words from dominating short documents.
const STOPWORDS: &[&str] = &[
    "the", "a", "an", "and", "or", "but", "of", "to", "in", "on", "for", "is",
    "are", "was", "were", "be", "been", "it", "its", "this", "that", "these",
    "those", "as", "at", "by", "with", "from", "into", "if", "then", "than",
    "so", "such", "not", "no", "do", "does", "did", "has", "have", "had",
];

/// Lowercase, split on non-alphanumeric, drop 1-char tokens and stopwords.
fn tokenize(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|t| t.len() > 1)
        .map(|t| t.to_lowercase())
        .filter(|t| !STOPWORDS.contains(&t.as_str()))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_term_ranks_first() {
        let mut idx = Bm25Index::default();
        idx.add(1, "the cat sat on the mat");
        idx.add(2, "quantum chromodynamics and gauge theory");
        idx.add(3, "a dog ran across the field");

        let hits = idx.search("quantum gauge", 3);
        assert_eq!(hits[0].id, 2, "doc with the query terms must rank first");
    }

    #[test]
    fn stopwords_do_not_match() {
        let mut idx = Bm25Index::default();
        idx.add(1, "the and of to in"); // all stopwords -> empty doc
        let hits = idx.search("the of", 5);
        assert!(hits.is_empty(), "stopword-only query must not match");
    }

    #[test]
    fn remove_drops_postings() {
        let mut idx = Bm25Index::default();
        idx.add(1, "rustonomicon unsafe pointers");
        idx.add(2, "rustonomicon ownership");
        assert_eq!(idx.search("rustonomicon", 5).len(), 2);
        assert!(idx.remove(1));
        let hits = idx.search("rustonomicon", 5);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].id, 2);
    }

    #[test]
    fn re_add_replaces() {
        let mut idx = Bm25Index::default();
        idx.add(1, "alpha beta");
        idx.add(1, "gamma delta"); // replace
        assert!(idx.search("alpha", 5).is_empty());
        assert_eq!(idx.search("gamma", 5)[0].id, 1);
        assert_eq!(idx.len(), 1);
    }
}
