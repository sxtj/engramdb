# Improvements

Status ledger for the whole-project review (`src/`, `src/bin/tui/`, examples),
focused on efficiency, correctness, and design. Security is intentionally out
of scope (personal project).

---

## Done

### Hot path
- **Cosine routed through `dot()`** — cosine vectors are normalized at
  insert/query, so the search path uses the unrolled dot kernel
  (`store.rs::score` / `score_slots`).
- **Epoch-stamped visited buffer in HNSW** — per-thread `Visited` scratch
  replaces the per-call `HashSet` (`hnsw.rs::VISITED`).
- **Fast integer hasher for `id_to_slot`** — `FxU64Hasher` replaces SipHash
  (`store.rs`).
- **Bounded top-k in flat search** — rayon `fold`/`reduce` with per-thread
  min-heaps instead of materializing every neighbor (`flat.rs::search`).

### Embedding & chunking
- **`HashingEmbedder` hashes borrowed slices** — one reusable bounds buffer, no
  per-word/per-gram allocations (`hashing.rs::embed`).
- **`embed_batch(&[&str])`** — callers pass borrows; no corpus-sized copy per
  ingest (`embedding/mod.rs`, `db.rs::add_chunks`).
- **`flatten_json` writes into the existing buffer** (`chunk/mod.rs`).

### Correctness & docs
- **Splitter size documented as bytes**; dead `cursor` code removed
  (`text.rs`).
- **HNSW update tombstone growth documented** — `update_text` doc tells callers
  to `compact()` after many updates (`db.rs`).

### TUI
- **Settled-conversation layout cache** — the chat pane caches lines + wrapped
  row count for every message except the streaming last one, keyed by
  (message count, source count, width). Re-layout per frame is now O(last
  message), not O(transcript) (`ui.rs::ChatLayout`).
- **Conversation history capped to the model window** — oldest turns are
  dropped before Ollama can silently front-truncate the prompt (which would
  evict the RAG system context first) (`app.rs::trim_history`).
- **`logs` is a `VecDeque`** — O(1) eviction.
- **NDJSON parsed in place** — no per-line `Vec` in `chat_stream`
  (`ollama.rs`).
- **Ingest walk skips hidden files and symlinks** — no `.git`/`.DS_Store`
  ingestion, no symlink-cycle hangs (`app.rs::collect_files`).
- **Manifest saved via temp file + rename** — same crash-safety as the index
  file (`collection.rs::save`).
- **Env-knob parsing split into a pure function** — tests no longer mutate
  process-global env vars (`app.rs::parse_f32`).

---

## Open (deliberately deferred)

### 1. Full DB rewrite after every mutation — **Impact: Medium · Effort: High**
`spawn_save` serializes the entire index + chunks after any mutation.
Acceptable at current collection sizes; the real fix is an append-only log or
segmented store. A cheap mitigation is debouncing saves.

### 2. Serial per-file ingest — **Impact: Low · Effort: Medium**
Ingest embeds and indexes one file at a time. Pipelining (embed file n+1 while
indexing file n) would speed bulk ingest.

### 3. `select_heuristic` clones and does O(m²) dedup — **Impact: Low**
`hnsw.rs` copies candidates and linearly scans `chosen` in the top-up pass.
`m` is small, so absolute cost is low.

### 4. CSV builds one big in-memory string — **Impact: Low**
`csv.rs` accumulates all records before splitting; doubles peak memory on
large CSVs. Stream into the packer if big CSVs become a use case.

### 5. Sentence-transformer per-row tensor stacking — **Impact: Low**
`sentence_transformer.rs` builds a `Tensor` per row then `stack`s. Rows are
already padded to equal length, so a single `Tensor::from_vec` would do.

### 6. `delete_selected_source` blocks the render thread — **Impact: Low**
The one mutation not routed through a worker; takes the write lock in the key
handler. Fine at current scale.

### 7. Repository hygiene
Add CI (fmt + clippy + test). `lib/libpdfium.dylib` is gitignored; fetch it
via `scripts/fetch-pdfium.sh`. Not published to crates.io (GitHub only).
