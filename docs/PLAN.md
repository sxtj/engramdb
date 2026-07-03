# Implementation Plan — hybrid search, OCR fallback, pdfium

> **Status: all three features below are now implemented and tested**, along
> with inline citations and the two correctness fixes. This document is kept as
> the design record; see the "Done" section at the bottom for the as-built
> summary. The numbered sections describe the intended design (largely matched
> by the implementation; deviations noted in Done).

Scope of this document: the three larger features. Inline citations and two
correctness fixes (Ollama `num_ctx`, re-ingest dedup via `replace_file`) are
**already implemented** — see the "Done" section at the bottom.

Guiding constraints:
- Keep the `engramdb` library buildable with no extra features (parsers stay
  feature-gated, as today). The TUI's `tui` feature pulls in `full`.
- Don't regress the panic-isolation work in `chunk/pdf.rs` — extraction can
  still fail per-document and must stay a recoverable `VdbError`, never a crash.
- Every new code path that can fail does so as `VdbError`, surfaced into the
  ingest `errors` vec (`app.rs` ingest loop) rather than aborting a batch.

---

## 1. Swap `pdf-extract` → `pdfium-render`

### Why
`pdf-extract` 0.7.12 panics on fonts with no ToUnicode map and an unknown
encoding (the original `pytorch.pdf` crash). It also drops layout and handles
many real PDFs poorly. `pdfium-render` wraps Google's Pdfium (the Chrome PDF
engine): far more robust text extraction, returns `Result`s instead of
panicking, and gives per-page access we need for the OCR fallback (§2).

### Cost / tradeoff
Pdfium is a native library. `pdfium-render` can either link a system Pdfium or
load one at runtime. To keep `cargo build` turnkey, bind the Pdfium binary at
runtime from a known path and degrade gracefully if it's absent.

### Steps
1. **Cargo.toml**
   - Replace `pdf-extract` dep with `pdfium-render = { version = "0.8", optional = true }`.
   - Keep the feature named `pdf` so `full`/`tui` are unchanged.
2. **`src/chunk/pdf.rs`** — rewrite `chunk_pdf`:
   - Load Pdfium once into a process-wide handle:
     `Pdfium::bind_to_library(Pdfium::pdfium_platform_library_name_at_path(&dir))`
     wrapped in `OnceLock`, falling back to `Pdfium::bind_to_system_library()`.
     Resolve `dir` from env `ENGRAM_PDFIUM_PATH`, else a bundled `./lib`, else
     system.
   - If binding fails, return `VdbError::Parse("pdfium unavailable: …")` — a
     clean per-document error, not a panic. (Optional: keep `pdf-extract` behind
     a `pdf-fallback` feature and fall back to it when Pdfium is missing.)
   - Extract text **per page** (`doc.pages().iter()` → `page.text()?.all()`),
     join with `\n\n`. Per-page access is what §2 needs.
   - Keep the existing empty-text guard, but route it to the OCR path (§2)
     instead of erroring immediately.
   - The `catch_unwind` guard can be removed once `pdf-extract` is gone, since
     Pdfium returns `Result`s. Keep the thread-local hook-suppression plumbing
     (`panic_hook_suppressed`) — it's cheap insurance and still wraps any FFI.
3. **Distribution**: document `ENGRAM_PDFIUM_PATH` in the README; add a small
   `scripts/fetch-pdfium.sh` that downloads the platform binary to `./lib`.
4. **Tests**: ingest `pytorch.pdf`, `rust_book.pdf`, `rustonomicon.pdf` from a
   fixtures dir; assert non-empty chunks for the text PDFs and a clean `Err`
   (not a panic) for a known image-only PDF. Reuse the throwaway harness shape
   from the original fix.

### Acceptance
- All three text PDFs ingest with more/cleaner text than `pdf-extract` produced.
- A scanned PDF yields empty text and flows into §2 (or a clean error if OCR off).
- No process crash on any input; failures are per-document `VdbError`s.

---

## 2. OCR fallback for scanned / image-only PDFs

### Why
Pdfium (and `pdf-extract`) return no text for scanned documents. Today those
hit the "no extractable text" error and are skipped. OCR lets them ingest.

### Approach
Feature-gate behind a new `ocr` feature so the default build stays light.
Two viable backends — pick based on appetite for native deps:
- **A (recommended): shell out to `tesseract`** if present on `PATH`. Zero Rust
  native-linking pain; detect with `which`, skip cleanly if missing.
- **B: `leptess`** crate (Rust bindings to Tesseract) — tighter integration,
  but adds a native build dependency.

Start with A; the trait boundary below lets B drop in later.

### Steps
1. **Cargo.toml**: `ocr = []` feature (backend A needs no crate); `pdf` feature
   unchanged. If choosing B, add `leptess` as optional under `ocr`.
2. **Rendering**: with Pdfium already in place, render each text-empty page to a
   bitmap (`page.render_with_config(...)` → PNG bytes).
3. **`src/chunk/ocr.rs`** (new, `#[cfg(feature = "ocr")]`):
   - `fn ocr_image(png: &[u8]) -> Result<String>`: write PNG to a temp file
     (use the project scratchpad pattern), run `tesseract <img> stdout -l eng`,
     capture stdout. Map non-zero exit / missing binary to `VdbError::Parse`.
   - A small `is_available() -> bool` probe (cached in `OnceLock`).
4. **Wire into `chunk_pdf`**: when a page's extracted text is empty/whitespace
   and `ocr` is enabled and available, render → `ocr_image` → use that text.
   Tag those chunks `metadata["ocr"] = "true"` so the UI can mark them.
5. **Config**: env `ENGRAM_OCR=0/1` (default on when feature built + binary found),
   `ENGRAM_OCR_LANG` (default `eng`). OCR is slow — log a per-page progress line
   through the existing log channel.
6. **Graceful degradation**: feature off, binary missing, or OCR yields nothing
   → fall back to today's "no extractable text (OCR not available)" error. Never
   block or crash.

### Tests
- A tiny synthetic image-only PDF fixture with known words; assert OCR text
  contains them. Gate the test on `tesseract` being present (skip otherwise) so
  CI without Tesseract still passes.

### Acceptance
- Scanned PDF with `ocr` on + Tesseract installed produces searchable chunks
  tagged `ocr=true`.
- Everything still builds and passes with `ocr` off and with Tesseract absent.

---

## 3. Hybrid search (dense + sparse) with fusion

### Why
Current retrieval is pure dense top-k with a fixed cosine cutoff
(`RELEVANCE_THRESHOLD = 0.4`, `app.rs`). Dense misses exact-term / rare-token
queries (identifiers, error codes, proper nouns). A sparse keyword signal
fused with dense markedly improves recall, and reciprocal-rank fusion (RRF)
sidesteps the brittle absolute-threshold problem.

### Design
Add a lexical index alongside the vector index and fuse the two ranked lists
with **Reciprocal Rank Fusion** (`score = Σ 1/(k + rank)`, `k≈60`). RRF needs
only rank order, so dense cosine and sparse BM25 scores never have to be put on
the same scale.

Keep it in the `engramdb` library so it's reusable and testable headless.

### Steps
1. **Sparse index — `src/index/bm25.rs`** (new):
   - Tokenize chunk text (lowercase, split on non-alphanumeric, drop stopwords;
     keep it simple and dependency-free first).
   - Maintain postings: `term -> Vec<(chunk_id, term_freq)>`, plus doc lengths
     and a `df` map. Standard BM25 (`k1=1.2`, `b=0.75`).
   - `add(id, text)`, `remove(id)`, `search(query, k) -> Vec<Neighbor>` mirroring
     the `VectorIndex` shape so it slots into `Inner` and `bincode` persistence.
   - Serialize with `serde` like the other indexes; bump the persisted format and
     handle old files (see §3.5).
2. **`db.rs` wiring**:
   - Add an optional `bm25: Option<Bm25Index>` to `Inner` (Option ⇒ backward
     compatible deserialization with `#[serde(default)]`).
   - `add_chunks` / `remove` / `remove_source` / `update_text` also update BM25
     using the chunk text already in hand (no extra embed cost).
   - New `search_hybrid(query, k, params) -> Vec<SearchHit>`:
     - dense: `embed(query)` → `idx.search(q, k_dense)`
     - sparse: `bm25.search(query, k_sparse)`
     - fuse via RRF, hydrate, return top-k.
   - Add `HybridParams { k_dense, k_sparse, rrf_k, weight_dense, weight_sparse }`
     with sensible defaults; keep `search()` as the dense-only path for callers
     that want it.
3. **Replace the fixed threshold**: in the TUI worker (`app.rs submit_query`),
   call `search_hybrid` and select context by *relative* score (e.g. keep hits
   within a ratio of the top fused score, or just top-k) instead of the absolute
   `0.4`. This also fixes the model-dependent-threshold issue noted in review.
4. **Optional reranking (stretch)**: behind the same call, add an Ollama-based
   reranker — prompt the chat model to score the fused top-N for relevance, or
   use an embedding cross-score. Gate it (slower); off by default.
5. **Persistence/migration**: with `bm25: Option<…> + #[serde(default)]`, old
   collections load with `None` and transparently run dense-only until rebuilt.
   Provide a `reindex_lexical()` that builds BM25 from existing chunk text so
   users don't have to re-embed. Trigger it lazily on first hybrid search if
   `bm25` is `None`.

### Tests
- BM25 unit tests: exact-term query ranks the matching doc first; stopwords
  ignored; `remove` drops postings.
- Hybrid test: a query where dense alone misses the exact term (e.g. an
  identifier) but hybrid surfaces it in the top-k — asserting the lift.
- Migration test: load a `bm25: None` collection, run `search_hybrid`, confirm
  it lazily builds the lexical index and returns results.

### Acceptance
- Identifier/rare-term queries that dense-only misses now return the right chunk.
- Old saved collections keep working; lexical index builds without re-embedding.
- Headless tests cover BM25 and fusion with the `HashingEmbedder`.

---

## Suggested order & rationale
1. **pdfium** first — it's the foundation OCR builds on (per-page render) and
   independently removes a whole class of extraction failures.
2. **OCR** second — depends on pdfium's page rendering.
3. **Hybrid search** last — orthogonal to the PDF work, largest surface area in
   the core library, and benefits from being done when ingestion is solid.

Each is independently shippable behind its own feature flag.

---

## Done — as built

**1. pdfium swap** (`chunk/pdf.rs`, `Cargo.toml`, `scripts/fetch-pdfium.sh`)
- `pdf` feature now pulls `pdfium-render` + keeps `pdf-extract` as fallback.
- Per-thread Pdfium handle (`thread_local!`) — `Pdfium` is `!Send`, so the
  planned global `OnceLock` wasn't possible; a thread-local per `spawn_blocking`
  worker is the equivalent.
- Resolution order: `$ENGRAM_PDFIUM_PATH` → beside the executable (+ its `lib/`) →
  `./lib` → system. Falls back to `pdf-extract` (panic-isolated) if unavailable.
- `scripts/fetch-pdfium.sh` downloads the prebuilt library. Verified:
  `pytorch.pdf` (the original crash) now extracts 886 chunks cleanly.

**2. OCR fallback** (`chunk/ocr.rs`, `ocr` feature)
- Pages with no embedded text are rendered via pdfium and OCR'd by shelling out
  to `tesseract` (backend A). Tagged `metadata["ocr"]="true"`; Sources panel
  shows an `ocr` badge. Env: `ENGRAM_OCR`, `ENGRAM_OCR_LANG`. Degrades to a clean
  "no extractable text" error when the feature/binary is absent.
- `ocr` is included in the `tui` feature so the shipped `engram` has it.
- Verified end-to-end on a synthesized image-only PDF.

**3. Hybrid search** (`index/bm25.rs`, `db.rs`)
- `Bm25Index` (inverted index, forward index for cheap removal, classic BM25).
- `VectorDb::search_hybrid` fuses dense + BM25 via RRF (`HybridParams`); dense
  hits gated by `min_dense_score` (the old `RELEVANCE_THRESHOLD`), so "not in
  your documents" still works while exact-term matches get through.
- Backward compatible: `Inner.lexical` is `#[serde(default)]`, and because
  bincode isn't self-describing, `load` falls back to a `LegacyPersisted` layout
  for pre-hybrid saves, then rebuilds the lexical index lazily (`ensure_lexical`)
  on first hybrid query — no re-embedding.
- TUI retrieval now calls `search_hybrid`; the post-hoc cosine filter is gone.
- Reranking (the stretch item) was **not** implemented — left as future work.

Tests added: BM25 (`index::bm25::tests`), hybrid + migration (`db::tests`:
`hybrid_search_finds_exact_term`, `hybrid_min_dense_floor_gates_unrelated`,
`legacy_db_without_lexical_loads_and_rebuilds`). Full suite green (38 tests).

## Done (earlier — correctness fixes & citations)
- **Inline citations**: `[n]` markers in answers are styled (`ui.rs`
  `push_with_citations` / `scan_citations`), and the Sources panel highlights
  the sources actually cited by the latest answer (`last_answer_citations`).
  Tests in `ui::tests`.
- **`num_ctx`**: `chat_stream` now sends `options.num_ctx`
  (`num_ctx_for_model`), so retrieved context is no longer silently truncated
  by Ollama's small default window.
- **Re-ingest dedup**: `VectorDb::replace_file` removes prior chunks for a path
  before adding; the TUI ingest path uses it, so re-ingesting updates a document
  in place instead of duplicating it. Test `replace_file_dedupes_by_source`.
- **PDF panic isolation** (earlier): `catch_unwind` + thread-local hook
  suppression so a bad PDF is a recoverable error, not a process crash.
