//! Source-code chunking.
//!
//! Code does not split nicely on prose separators, so we use a code-aware
//! separator hierarchy (blank lines between definitions, then single lines)
//! and a larger default chunk so functions tend to stay intact.

use super::text::{RecursiveSplitter, SplitConfig};
use super::Chunk;

pub fn chunk_code(text: &str, source: &str, base: &SplitConfig) -> Vec<Chunk> {
    let cfg = SplitConfig {
        // Codebases benefit from larger chunks: keep whole functions together.
        target_size: base.target_size.max(1500),
        overlap: base.overlap.min(100),
        min_size: 0,
        separators: vec![
            "\n\n\n".to_string(), // blocks of definitions
            "\n\n".to_string(),   // definitions / paragraphs
            "\n".to_string(),     // lines
            " ".to_string(),
            "".to_string(),
        ],
    };
    let mut chunks = RecursiveSplitter::new(cfg).split(text, source);
    for c in &mut chunks {
        c.metadata.insert("kind".into(), "code".into());
    }
    chunks
}
