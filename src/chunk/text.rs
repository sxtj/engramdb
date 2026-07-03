//! Recursive text splitter.
//!
//! Splits text by trying a hierarchy of separators (paragraph → line →
//! sentence → word → char) and greedily packs the pieces into chunks no larger
//! than `target_size`, with a configurable overlap carried between adjacent
//! chunks to preserve context across boundaries.
//!
//! Chunk size is measured in bytes (UTF-8 length); overlap is measured in
//! characters (snapped to a word boundary). A rough token estimate (chars / 4)
//! is exposed for callers that think in tokens.

use super::Chunk;

#[derive(Clone, Debug)]
pub struct SplitConfig {
    /// Target maximum chunk size, in bytes (UTF-8 length).
    pub target_size: usize,
    /// Number of characters of overlap carried from the end of one chunk into
    /// the start of the next.
    pub overlap: usize,
    /// Chunks shorter than this (after packing) are merged forward when
    /// possible, to avoid tiny fragments.
    pub min_size: usize,
    /// Separators tried in order, from coarsest to finest.
    pub separators: Vec<String>,
}

impl Default for SplitConfig {
    fn default() -> Self {
        SplitConfig {
            target_size: 1000,
            overlap: 150,
            min_size: 64,
            separators: vec![
                "\n\n".to_string(), // paragraphs
                "\n".to_string(),   // lines
                ". ".to_string(),   // sentences
                " ".to_string(),    // words
                "".to_string(),     // characters (last resort)
            ],
        }
    }
}

impl SplitConfig {
    /// Convenience constructor sizing chunks in approximate tokens.
    pub fn from_tokens(target_tokens: usize, overlap_tokens: usize) -> Self {
        SplitConfig {
            target_size: target_tokens * 4,
            overlap: overlap_tokens * 4,
            ..Default::default()
        }
    }
}

pub struct RecursiveSplitter {
    cfg: SplitConfig,
}

impl RecursiveSplitter {
    pub fn new(cfg: SplitConfig) -> Self {
        RecursiveSplitter { cfg }
    }

    /// Split `text`, attaching `source` provenance to each chunk.
    pub fn split(&self, text: &str, source: &str) -> Vec<Chunk> {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return Vec::new();
        }

        // 1. Recursively break the text into atomic pieces that each fit the
        //    target size.
        let mut pieces = Vec::new();
        self.recurse(trimmed, 0, &mut pieces);

        // 2. Greedily pack pieces into chunks, then add overlap.
        self.pack(pieces, source)
    }

    /// Break `text` into pieces no larger than `target_size` by descending the
    /// separator hierarchy. Pieces keep their original byte offsets relative to
    /// the full document for provenance.
    fn recurse(&self, text: &str, base_offset: usize, out: &mut Vec<(usize, String)>) {
        if text.len() <= self.cfg.target_size {
            if !text.trim().is_empty() {
                out.push((base_offset, text.to_string()));
            }
            return;
        }

        // Find the coarsest separator that actually appears in this text.
        let sep = self
            .cfg
            .separators
            .iter()
            .find(|s| !s.is_empty() && text.contains(s.as_str()));

        match sep {
            Some(sep) => {
                for (rel, piece) in split_keep_offsets(text, sep) {
                    self.recurse(piece, base_offset + rel, out);
                }
            }
            None => {
                // No separator left: hard-split on a char boundary near the limit.
                let mut start = 0;
                while start < text.len() {
                    let end = floor_char_boundary(text, (start + self.cfg.target_size).min(text.len()));
                    let slice = &text[start..end];
                    if !slice.trim().is_empty() {
                        out.push((base_offset + start, slice.to_string()));
                    }
                    start = end;
                }
            }
        }
    }

    /// Greedily concatenate pieces up to `target_size`, then thread `overlap`
    /// characters from the tail of each chunk onto the head of the next.
    fn pack(&self, pieces: Vec<(usize, String)>, source: &str) -> Vec<Chunk> {
        let mut chunks: Vec<Chunk> = Vec::new();
        let mut buf = String::new();
        let mut buf_start = 0usize;

        let flush = |buf: &mut String, buf_start: usize, chunks: &mut Vec<Chunk>| {
            let body = buf.trim();
            if !body.is_empty() {
                let idx = chunks.len();
                let mut c = Chunk::new(body.to_string(), source, idx);
                c.start = buf_start;
                c.end = buf_start + buf.len();
                chunks.push(c);
            }
            buf.clear();
        };

        for (offset, piece) in pieces {
            if buf.is_empty() {
                buf_start = offset;
            }
            // +1 accounts for the joining space we insert.
            if !buf.is_empty() && buf.len() + piece.len() + 1 > self.cfg.target_size {
                flush(&mut buf, buf_start, &mut chunks);
                buf_start = offset;
            }
            if !buf.is_empty() {
                buf.push(' ');
            }
            buf.push_str(&piece);
        }
        flush(&mut buf, buf_start, &mut chunks);

        // Merge any sub-`min_size` chunk into its predecessor.
        if self.cfg.min_size > 0 {
            chunks = merge_small(chunks, self.cfg.min_size, source);
        }

        // Apply overlap by prepending a suffix of the previous chunk's text.
        if self.cfg.overlap > 0 {
            self.apply_overlap(&mut chunks);
        }

        chunks
    }

    fn apply_overlap(&self, chunks: &mut [Chunk]) {
        for i in 1..chunks.len() {
            let prev_tail = tail_chars(&chunks[i - 1].text, self.cfg.overlap);
            if !prev_tail.is_empty() {
                let mut combined = String::with_capacity(prev_tail.len() + 1 + chunks[i].text.len());
                combined.push_str(&prev_tail);
                combined.push(' ');
                combined.push_str(&chunks[i].text);
                chunks[i].text = combined;
            }
        }
    }
}

/// Estimate token count from character length (~4 chars/token for English).
pub fn estimate_tokens(text: &str) -> usize {
    text.chars().count().div_ceil(4)
}

fn merge_small(chunks: Vec<Chunk>, min_size: usize, source: &str) -> Vec<Chunk> {
    let mut out: Vec<Chunk> = Vec::with_capacity(chunks.len());
    for c in chunks {
        if let Some(last) = out.last_mut() {
            if c.text.len() < min_size {
                last.text.push(' ');
                last.text.push_str(&c.text);
                last.end = c.end;
                continue;
            }
        }
        out.push(c);
    }
    // Re-index after merges.
    for (i, c) in out.iter_mut().enumerate() {
        c.index = i;
        c.source = source.to_string();
    }
    out
}

/// Split on a separator while reporting each piece's byte offset within `text`.
/// The separator is dropped from the pieces but offsets account for it.
fn split_keep_offsets<'a>(text: &'a str, sep: &str) -> Vec<(usize, &'a str)> {
    let mut out = Vec::new();
    let mut start = 0;
    let sep_len = sep.len();
    let bytes = text.as_bytes();
    let sep_bytes = sep.as_bytes();
    let mut i = 0;
    while i + sep_len <= bytes.len() {
        if &bytes[i..i + sep_len] == sep_bytes {
            out.push((start, &text[start..i]));
            i += sep_len;
            start = i;
        } else {
            i += 1;
        }
    }
    out.push((start, &text[start..]));
    out
}

/// Take roughly the last `n` characters of `text`, snapped to a word boundary
/// so overlap doesn't begin mid-word.
fn tail_chars(text: &str, n: usize) -> String {
    let char_count = text.chars().count();
    if char_count <= n {
        return text.to_string();
    }
    let skip = char_count - n;
    let mut start_byte = text
        .char_indices()
        .nth(skip)
        .map(|(b, _)| b)
        .unwrap_or(0);
    // Snap forward to the next whitespace so we begin on a word boundary.
    if let Some(ws) = text[start_byte..].find(char::is_whitespace) {
        start_byte += ws + 1;
    }
    text[start_byte..].to_string()
}

/// Largest char boundary `<= idx`. (Stable replacement for the nightly
/// `str::floor_char_boundary`.)
fn floor_char_boundary(s: &str, idx: usize) -> usize {
    if idx >= s.len() {
        return s.len();
    }
    let mut i = idx;
    while i > 0 && !s.is_char_boundary(i) {
        i -= 1;
    }
    i
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_long_text_into_bounded_chunks() {
        let para = "Lorem ipsum dolor sit amet. ".repeat(200);
        let cfg = SplitConfig {
            target_size: 200,
            overlap: 20,
            min_size: 0,
            ..Default::default()
        };
        let chunks = RecursiveSplitter::new(cfg).split(&para, "doc");
        assert!(chunks.len() > 1);
        // Each chunk should be near the target (allowing overlap + a word).
        for c in &chunks {
            assert!(c.text.len() <= 200 + 40, "chunk too big: {}", c.text.len());
        }
    }

    #[test]
    fn empty_input_yields_no_chunks() {
        let chunks = RecursiveSplitter::new(SplitConfig::default()).split("   \n  ", "doc");
        assert!(chunks.is_empty());
    }

    #[test]
    fn short_text_is_single_chunk() {
        let chunks = RecursiveSplitter::new(SplitConfig::default()).split("hello world", "doc");
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].text, "hello world");
    }
}
