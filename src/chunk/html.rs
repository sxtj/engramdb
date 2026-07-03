//! HTML chunking.
//!
//! HTML is rendered down to readable plain text (scripts/styles stripped,
//! block structure preserved as newlines) and then run through the shared
//! recursive splitter.

use super::text::{RecursiveSplitter, SplitConfig};
use super::Chunk;

pub fn chunk_html(raw: &[u8], source: &str, base: &SplitConfig) -> Vec<Chunk> {
    // Render to text at a wide width so wrapping doesn't insert spurious breaks.
    let text = html2text::from_read(raw, 200);
    let mut chunks = RecursiveSplitter::new(base.clone()).split(&text, source);
    for c in &mut chunks {
        c.metadata.insert("kind".into(), "html".into());
    }
    chunks
}
