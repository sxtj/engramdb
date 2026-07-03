//! LLM cross-encoder reranking via Ollama.
//!
//! After hybrid fusion produces a candidate pool, this asks the chat model to
//! score each candidate's relevance to the query, and the database re-sorts by
//! those scores ([`VectorDb::search_hybrid_reranked`]). It is an opt-in quality
//! lever (`ENGRAM_LLM_RERANK=1`): a cross-encoder that reads query and passage
//! together is more discerning than the bi-encoder dense score, at the cost of
//! one extra model round-trip per query.
//!
//! Uses a **blocking** reqwest client because [`Reranker`] is synchronous and is
//! invoked from a `spawn_blocking` worker. Any failure (network, unparseable
//! output) returns an error, and the caller falls back to the fused order.

use std::time::Duration;
use engramdb::{RerankDoc, Reranker, Result, VdbError};

/// How much candidate text to show the judge per passage. Enough to judge
/// relevance without blowing the model's context on a long candidate list.
const SNIPPET_CHARS: usize = 500;

pub struct OllamaReranker {
    base: String,
    model: String,
    http: reqwest::blocking::Client,
}

impl OllamaReranker {
    pub fn new(base: impl Into<String>, model: impl Into<String>) -> Self {
        let http = reqwest::blocking::Client::builder()
            .timeout(Duration::from_secs(120))
            .build()
            .expect("build blocking reqwest client");
        OllamaReranker { base: base.into(), model: model.into(), http }
    }

    /// Whether LLM reranking is enabled via `ENGRAM_LLM_RERANK=1`.
    pub fn enabled() -> bool {
        std::env::var("ENGRAM_LLM_RERANK").map(|v| v == "1").unwrap_or(false)
    }
}

impl Reranker for OllamaReranker {
    fn rerank(&self, query: &str, docs: &[RerankDoc]) -> Result<Vec<f32>> {
        if docs.is_empty() {
            return Ok(Vec::new());
        }
        let mut prompt = format!(
            "You are a relevance judge. Query: \"{query}\"\n\
             Rate how well each numbered passage helps answer the query, from 0 \
             (irrelevant) to 10 (directly answers).\n\
             Respond with ONLY a JSON array of {} integers, one per passage, in \
             order. No prose.\n\nPassages:\n",
            docs.len()
        );
        for (i, d) in docs.iter().enumerate() {
            let snippet: String = d.text.chars().take(SNIPPET_CHARS).collect();
            let snippet = snippet.replace('\n', " ");
            prompt.push_str(&format!("[{i}] {snippet}\n"));
        }

        let body = serde_json::json!({
            "model": self.model,
            "stream": false,
            "messages": [{ "role": "user", "content": prompt }],
            "options": { "temperature": 0 },
        });
        let resp = self
            .http
            .post(format!("{}/api/chat", self.base))
            .json(&body)
            .send()
            .map_err(|e| VdbError::Model(format!("rerank request: {e}")))?
            .error_for_status()
            .map_err(|e| VdbError::Model(format!("rerank status: {e}")))?;
        let v: serde_json::Value = resp
            .json()
            .map_err(|e| VdbError::Model(format!("rerank decode: {e}")))?;
        let content = v["message"]["content"].as_str().unwrap_or("");

        let scores = parse_scores(content, docs.len())
            .ok_or_else(|| VdbError::Model("rerank: could not parse scores".into()))?;
        Ok(scores)
    }
}

/// Pull the first `n` numeric tokens out of free-form model output. Tolerant of
/// JSON arrays, comma/space/newline separation, and stray prose; returns `None`
/// if fewer than `n` numbers are present.
fn parse_scores(content: &str, n: usize) -> Option<Vec<f32>> {
    let mut nums = Vec::with_capacity(n);
    let mut cur = String::new();
    let flush = |cur: &mut String, nums: &mut Vec<f32>| {
        if !cur.is_empty() {
            if let Ok(x) = cur.parse::<f32>() {
                nums.push(x);
            }
            cur.clear();
        }
    };
    for ch in content.chars() {
        if ch.is_ascii_digit() || ch == '.' || (ch == '-' && cur.is_empty()) {
            cur.push(ch);
        } else {
            flush(&mut cur, &mut nums);
        }
    }
    flush(&mut cur, &mut nums);

    if nums.len() >= n {
        nums.truncate(n);
        Some(nums)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_json_array() {
        assert_eq!(parse_scores("[8, 2, 10]", 3), Some(vec![8.0, 2.0, 10.0]));
    }

    #[test]
    fn parses_prose_wrapped_numbers() {
        // Models sometimes add chatter despite instructions.
        assert_eq!(
            parse_scores("Sure! Here: 7, 0, 5 — hope that helps", 3),
            Some(vec![7.0, 0.0, 5.0])
        );
    }

    #[test]
    fn rejects_too_few() {
        assert_eq!(parse_scores("just 9", 3), None);
    }
}
