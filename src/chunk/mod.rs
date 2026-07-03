//! Document chunking.
//!
//! A [`Chunker`] turns a raw document into a sequence of [`Chunk`]s ready to be
//! embedded. The right chunker is picked from the file extension (or an
//! explicit [`DocType`]); every format is normalised to text and then run
//! through the shared recursive splitter so chunk sizing behaves consistently
//! across formats.

mod text;
pub use text::{estimate_tokens, RecursiveSplitter, SplitConfig};

#[cfg(feature = "markdown")]
mod markdown;
#[cfg(feature = "html")]
mod html;
#[cfg(feature = "csv")]
mod csv;
#[cfg(feature = "pdf")]
mod pdf;
#[cfg(feature = "pdf")]
pub use pdf::panic_hook_suppressed;
#[cfg(feature = "ocr")]
mod ocr;
mod code;

use crate::error::Result;
#[cfg(not(feature = "pdf"))]
use crate::error::VdbError;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt::Write;
use std::path::Path;

/// A single chunk of a document, plus provenance metadata.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Chunk {
    /// The chunk text that will be embedded.
    pub text: String,
    /// Source identifier (e.g. file path or document id).
    pub source: String,
    /// 0-based position of this chunk within its source document.
    pub index: usize,
    /// Byte offset of the chunk within the *normalised* document text.
    pub start: usize,
    pub end: usize,
    /// Free-form metadata (heading path, page number, language, …).
    pub metadata: BTreeMap<String, String>,
}

impl Chunk {
    pub fn new(text: impl Into<String>, source: impl Into<String>, index: usize) -> Self {
        Chunk {
            text: text.into(),
            source: source.into(),
            index,
            start: 0,
            end: 0,
            metadata: BTreeMap::new(),
        }
    }

    pub fn with_meta(mut self, key: &str, value: impl Into<String>) -> Self {
        self.metadata.insert(key.to_string(), value.into());
        self
    }
}

/// Document formats the library knows how to normalise into text.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DocType {
    PlainText,
    Markdown,
    Html,
    Csv,
    Json,
    Pdf,
    /// Source code; chunked along syntactic-ish boundaries.
    Code,
}

impl DocType {
    /// Infer the document type from a path's extension. Unknown extensions are
    /// treated as plain text.
    pub fn from_path(path: impl AsRef<Path>) -> DocType {
        let ext = path
            .as_ref()
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        match ext.as_str() {
            "md" | "markdown" | "mdx" => DocType::Markdown,
            "html" | "htm" | "xhtml" => DocType::Html,
            "csv" | "tsv" => DocType::Csv,
            "json" | "jsonl" | "ndjson" => DocType::Json,
            "pdf" => DocType::Pdf,
            "rs" | "py" | "js" | "ts" | "tsx" | "jsx" | "go" | "java" | "c" | "h" | "cpp"
            | "hpp" | "cc" | "cs" | "rb" | "php" | "swift" | "kt" | "scala" | "sh" | "lua"
            | "sql" | "toml" | "yaml" | "yml" => DocType::Code,
            _ => DocType::PlainText,
        }
    }
}

/// Tunable parameters shared by all chunkers.
#[derive(Clone, Debug)]
#[derive(Default)]
pub struct ChunkConfig {
    pub split: SplitConfig,
}


/// Normalise + chunk a document given its type.
pub fn chunk_document(
    raw: &[u8],
    source: &str,
    doc_type: DocType,
    cfg: &ChunkConfig,
) -> Result<Vec<Chunk>> {
    // Each branch converts the raw bytes into normalised text (with optional
    // structural hints) and then runs the shared splitter.
    match doc_type {
        DocType::PlainText => {
            let text = String::from_utf8_lossy(raw);
            Ok(RecursiveSplitter::new(cfg.split.clone()).split(&text, source))
        }
        DocType::Json => {
            let text = String::from_utf8_lossy(raw);
            let normalised = json_to_text(&text)?;
            Ok(RecursiveSplitter::new(cfg.split.clone()).split(&normalised, source))
        }
        DocType::Code => {
            let text = String::from_utf8_lossy(raw);
            Ok(code::chunk_code(&text, source, &cfg.split))
        }
        #[cfg(feature = "markdown")]
        DocType::Markdown => Ok(markdown::chunk_markdown(
            &String::from_utf8_lossy(raw),
            source,
            &cfg.split,
        )),
        #[cfg(feature = "html")]
        DocType::Html => Ok(html::chunk_html(raw, source, &cfg.split)),
        #[cfg(feature = "csv")]
        DocType::Csv => csv::chunk_csv(raw, source, &cfg.split),
        #[cfg(feature = "pdf")]
        DocType::Pdf => pdf::chunk_pdf(raw, source, &cfg.split),

        // Feature not enabled: fall back to a plain-text best effort rather
        // than failing the whole ingest.
        #[cfg(not(feature = "markdown"))]
        DocType::Markdown => {
            let text = String::from_utf8_lossy(raw);
            Ok(RecursiveSplitter::new(cfg.split.clone()).split(&text, source))
        }
        #[cfg(not(feature = "html"))]
        DocType::Html => {
            let text = String::from_utf8_lossy(raw);
            Ok(RecursiveSplitter::new(cfg.split.clone()).split(&text, source))
        }
        #[cfg(not(feature = "csv"))]
        DocType::Csv => {
            let text = String::from_utf8_lossy(raw);
            Ok(RecursiveSplitter::new(cfg.split.clone()).split(&text, source))
        }
        #[cfg(not(feature = "pdf"))]
        DocType::Pdf => Err(VdbError::UnsupportedFormat(
            "pdf support not enabled (build with feature \"pdf\")".into(),
        )),
    }
}

/// Flatten arbitrary JSON into newline-separated `path: value` lines so that
/// structure is preserved as text the splitter can work with.
fn json_to_text(s: &str) -> Result<String> {
    let value: serde_json::Value = serde_json::from_str(s.trim())?;
    let mut out = String::new();
    flatten_json(&value, &mut String::new(), &mut out);
    Ok(out)
}

fn flatten_json(v: &serde_json::Value, path: &mut String, out: &mut String) {
    use serde_json::Value;
    match v {
        Value::Object(map) => {
            for (k, val) in map {
                let len = path.len();
                if !path.is_empty() {
                    path.push('.');
                }
                path.push_str(k);
                flatten_json(val, path, out);
                path.truncate(len);
            }
        }
        Value::Array(arr) => {
            for (i, val) in arr.iter().enumerate() {
                let len = path.len();
                let _ = write!(path, "[{i}]");
                flatten_json(val, path, out);
                path.truncate(len);
            }
        }
        other => {
            out.push_str(path);
            out.push_str(": ");
            // Write scalars straight into the buffer instead of allocating a
            // throwaway String per value.
            match other {
                Value::String(s) => out.push_str(s),
                _ => {
                    let _ = write!(out, "{other}");
                }
            }
            out.push('\n');
        }
    }
}
