//! OCR fallback for scanned / image-only PDF pages.
//!
//! When pdfium finds no embedded text on a page, the page is rendered to a
//! bitmap and run through the `tesseract` CLI. This shells out rather than
//! linking a native OCR library, so the only requirement is `tesseract` on
//! `PATH` — if it's missing, OCR silently degrades to "no text" and the caller
//! reports the document as having no extractable text.
//!
//! Tuning via env:
//! * `ENGRAM_OCR=0` disables OCR even when the feature is built.
//! * `ENGRAM_OCR_LANG` sets the Tesseract language (default `eng`).

use crate::error::{Result, VdbError};
use pdfium_render::prelude::*;
use std::io::Write;
use std::process::Command;
use std::sync::OnceLock;

/// Render width (px) for a page before OCR. ~300 DPI for an A4/Letter page,
/// which Tesseract handles well without being wastefully large.
const RENDER_WIDTH: i32 = 2480;
/// Cap render height so pathologically tall pages don't blow up memory.
const MAX_HEIGHT: i32 = 3508;

/// Whether OCR is usable: the `tesseract` binary is on `PATH` and the user
/// hasn't disabled it via `ENGRAM_OCR=0`. Cached after the first probe.
pub fn is_available() -> bool {
    static AVAILABLE: OnceLock<bool> = OnceLock::new();
    *AVAILABLE.get_or_init(|| {
        if std::env::var("ENGRAM_OCR").map(|v| v == "0").unwrap_or(false) {
            return false;
        }
        Command::new("tesseract")
            .arg("--version")
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false)
    })
}

fn lang() -> String {
    std::env::var("ENGRAM_OCR_LANG").unwrap_or_else(|_| "eng".to_string())
}

/// Render a page to PNG and OCR it. Returns `None` when OCR is unavailable or
/// the page produced no text — never errors out of the ingest path.
pub fn ocr_page(page: &PdfPage) -> Option<String> {
    if !is_available() {
        return None;
    }
    let png = render_png(page).ok()?;
    let text = ocr_image(&png).ok()?;
    if text.trim().is_empty() {
        None
    } else {
        Some(text)
    }
}

/// Render a single page to PNG bytes via pdfium.
fn render_png(page: &PdfPage) -> Result<Vec<u8>> {
    let cfg = PdfRenderConfig::new()
        .set_target_width(RENDER_WIDTH)
        .set_maximum_height(MAX_HEIGHT);
    let bitmap = page
        .render_with_config(&cfg)
        .map_err(|e| VdbError::Parse(format!("pdf render: {e}")))?;
    let image = bitmap.as_image();
    let mut png = Vec::new();
    image
        .write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)
        .map_err(|e| VdbError::Parse(format!("png encode: {e}")))?;
    Ok(png)
}

/// OCR a PNG image by shelling out to Tesseract (`tesseract <in> stdout`).
pub fn ocr_image(png: &[u8]) -> Result<String> {
    // Tesseract reads a file path, so stage the PNG in the scratchpad/temp dir.
    let path = std::env::temp_dir().join(format!(
        "engram-ocr-{}-{:p}.png",
        std::process::id(),
        png.as_ptr()
    ));
    {
        let mut f = std::fs::File::create(&path)?;
        f.write_all(png)?;
    }
    let out = Command::new("tesseract")
        .arg(&path)
        .arg("stdout")
        .arg("-l")
        .arg(lang())
        .output();
    let _ = std::fs::remove_file(&path);

    let out = out.map_err(|e| VdbError::Parse(format!("tesseract spawn: {e}")))?;
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr);
        return Err(VdbError::Parse(format!("tesseract failed: {}", err.trim())));
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}
