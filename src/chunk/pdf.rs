//! PDF chunking.
//!
//! Text is extracted from the PDF (layout dropped) and run through the shared
//! recursive splitter. Two extraction backends, tried in order:
//!
//! 1. **pdfium** ([`pdfium-render`], wrapping Google's Pdfium) — robust, returns
//!    `Result`s rather than panicking, and exposes per-page rendering used by
//!    the optional OCR fallback (`ocr` feature).
//! 2. **pdf-extract** (pure Rust) — fallback used when the Pdfium native library
//!    isn't available at runtime. It can *panic* on some fonts (e.g. a glyph
//!    with no ToUnicode map and an unknown encoding), so it is isolated behind
//!    `catch_unwind`.
//!
//! Scanned/image-only PDFs yield no embedded text. With the `ocr` feature those
//! pages are rendered and run through Tesseract; otherwise they need OCR which
//! is out of scope and the document is reported as having no extractable text.

use super::text::{RecursiveSplitter, SplitConfig};
use super::Chunk;
use crate::error::{Result, VdbError};
use std::cell::Cell;

thread_local! {
    /// Set while we are inside a `catch_unwind` that is expected to swallow a
    /// `pdf_extract` panic. A process-wide panic hook can consult this (via
    /// [`panic_hook_suppressed`]) to skip its teardown/logging for a panic we
    /// are about to recover from. The hook runs on the panicking thread, which
    /// is the same thread that sets this flag, so it is race-free.
    static SUPPRESS_PANIC_HOOK: Cell<bool> = const { Cell::new(false) };
}

/// Whether the current thread is inside a recoverable `pdf_extract` extraction.
/// Intended for use from a custom panic hook so it can stay quiet for caught
/// PDF panics instead of, e.g., tearing down a TUI terminal.
pub fn panic_hook_suppressed() -> bool {
    SUPPRESS_PANIC_HOOK.with(Cell::get)
}

/// RAII guard that flips the thread-local suppression flag for its lifetime.
struct SuppressGuard;
impl SuppressGuard {
    fn new() -> Self {
        SUPPRESS_PANIC_HOOK.with(|c| c.set(true));
        SuppressGuard
    }
}
impl Drop for SuppressGuard {
    fn drop(&mut self) {
        SUPPRESS_PANIC_HOOK.with(|c| c.set(false));
    }
}

pub fn chunk_pdf(raw: &[u8], source: &str, base: &SplitConfig) -> Result<Vec<Chunk>> {
    // Prefer pdfium; fall back to pdf-extract if pdfium is unavailable or yields
    // nothing. Whichever produces text wins.
    let extracted = extract_pdfium(raw).unwrap_or_default();
    let Extracted { mut text, ocr_used } = extracted;
    if text.trim().is_empty() {
        text = extract_pdf_extract(raw)?;
    }
    if text.trim().is_empty() {
        return Err(VdbError::Parse(
            "no extractable text in PDF (scanned image? enable the `ocr` feature)".into(),
        ));
    }
    let mut chunks = RecursiveSplitter::new(base.clone()).split(&text, source);
    for c in &mut chunks {
        c.metadata.insert("kind".into(), "pdf".into());
        // Flag documents whose text came (at least partly) from OCR, so callers
        // can surface lower-confidence provenance.
        if ocr_used {
            c.metadata.insert("ocr".into(), "true".into());
        }
    }
    Ok(chunks)
}

/// Outcome of pdfium extraction: the joined page text and whether any of it came
/// from the OCR fallback.
#[derive(Default)]
struct Extracted {
    text: String,
    ocr_used: bool,
}

/// Extract text with the pure-Rust `pdf-extract`, isolating its potential panic.
fn extract_pdf_extract(raw: &[u8]) -> Result<String> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _guard = SuppressGuard::new();
        pdf_extract::extract_text_from_mem(raw)
    }))
    .map_err(|e| {
        let msg = e
            .downcast_ref::<&str>()
            .map(|s| s.to_string())
            .or_else(|| e.downcast_ref::<String>().cloned())
            .unwrap_or_else(|| "unknown panic".into());
        VdbError::Parse(format!("pdf extract panicked: {msg}"))
    })?
    .map_err(|e| VdbError::Parse(format!("pdf extract: {e}")))
}

// ---------------------------------------------------------------------------
// pdfium backend
// ---------------------------------------------------------------------------

use pdfium_render::prelude::*;

thread_local! {
    /// Per-thread Pdfium handle. `Pdfium` is not `Send`/`Sync` (it owns a boxed
    /// FFI binding), so it can't live in a global; a thread-local gives each
    /// `spawn_blocking` worker its own lazily-bound handle. `None` (cached) means
    /// no Pdfium library was found — callers then fall back to `pdf-extract`.
    static PDFIUM: Option<Pdfium> = bind_pdfium();
}

/// Bind the native Pdfium library. Resolution order: `$ENGRAM_PDFIUM_PATH`, a
/// `lib/` dir and the directory beside the running executable (so an installed
/// binary finds a co-located `libpdfium`), a bundled `./lib` for dev runs, then
/// the system library.
fn bind_pdfium() -> Option<Pdfium> {
    let from = |dir: &str| {
        Pdfium::bind_to_library(Pdfium::pdfium_platform_library_name_at_path(dir)).ok()
    };

    // Candidate directories, in priority order.
    let mut dirs: Vec<String> = Vec::new();
    if let Ok(p) = std::env::var("ENGRAM_PDFIUM_PATH") {
        dirs.push(p);
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            dirs.push(dir.to_string_lossy().into_owned());
            dirs.push(dir.join("lib").to_string_lossy().into_owned());
        }
    }
    dirs.push("./lib".to_string());

    let bindings = dirs
        .iter()
        .find_map(|d| from(d))
        .or_else(|| Pdfium::bind_to_system_library().ok())?;
    Some(Pdfium::new(bindings))
}

/// Extract text page-by-page via pdfium. Returns `Ok("")` (not an error) when
/// pdfium is unavailable, so the caller transparently falls back. With the
/// `ocr` feature, pages with no embedded text are rendered and OCR'd.
fn extract_pdfium(raw: &[u8]) -> Result<Extracted> {
    PDFIUM.with(|pdfium| {
        let Some(pdfium) = pdfium.as_ref() else {
            return Ok(Extracted::default());
        };
        let doc = pdfium
            .load_pdf_from_byte_slice(raw, None)
            .map_err(|e| VdbError::Parse(format!("pdfium load: {e}")))?;

        let mut out = String::new();
        let mut ocr_used = false;
        for page in doc.pages().iter() {
            let mut page_text = page.text().map(|t| t.all()).unwrap_or_default();
            if page_text.trim().is_empty() {
                if let Some(t) = ocr_page(&page) {
                    page_text = t;
                    ocr_used = true;
                }
            }
            if !page_text.trim().is_empty() {
                if !out.is_empty() {
                    out.push_str("\n\n");
                }
                out.push_str(&page_text);
            }
        }
        Ok(Extracted { text: out, ocr_used })
    })
}

/// OCR a single page that had no embedded text. `None` unless the `ocr` feature
/// is built and Tesseract is available.
#[cfg(feature = "ocr")]
fn ocr_page(page: &PdfPage) -> Option<String> {
    super::ocr::ocr_page(page)
}

#[cfg(not(feature = "ocr"))]
fn ocr_page(_page: &PdfPage) -> Option<String> {
    None
}
