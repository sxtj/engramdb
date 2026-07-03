//! Application state, event handling, and the worker actions that keep slow
//! work off the render thread.

use super::collection;
use super::ollama::{ChatTurn, OllamaClient, OllamaEmbedder};
use super::stats::Sampler;
use super::ui::ChatLayout;
use crossterm::event::{Event, KeyCode, KeyEvent, KeyModifiers, MouseEvent, MouseEventKind};
use std::cell::{Cell, RefCell};
use std::collections::VecDeque;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::mpsc::UnboundedSender;
use engramdb::{HybridHit, HybridParams, VectorDb};

/// Snapshot of resource/collection stats shown on the Stats tab. Recomputed
/// about once a second by [`App::tick`]; the renderer only reads it.
#[derive(Clone, Copy, Default)]
pub struct StatsView {
    pub cpu_pct: f32,
    pub cores: u32,
    pub mem_resident: u64,
    pub mem_footprint: u64,
    pub total_ram: u64,
    pub vectors: usize,
    pub documents: usize,
    pub db_bytes: u64,
    pub uptime_secs: u64,
    pub supported: bool,
}

/// Messages flowing into the single event loop from background workers.
pub enum Msg {
    Worker(WorkerMsg),
}

/// Results from background workers.
pub enum WorkerMsg {
    Models(Vec<String>),
    Retrieved(Vec<HybridHit>),
    Token(String),
    GenDone,
    IngestProgress { current: usize, total: usize, file: String },
    IngestDone { added: usize, errors: Vec<String> },
    Error(String),
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Screen {
    Chat,
    Library,
    Collections,
    Models,
    Stats,
    Logs,
}

impl Screen {
    pub fn title(self) -> &'static str {
        match self {
            Screen::Chat => "Chat",
            Screen::Library => "Library",
            Screen::Collections => "Collections",
            Screen::Models => "Models",
            Screen::Stats => "Stats",
            Screen::Logs => "Logs",
        }
    }
    fn next(self) -> Screen {
        match self {
            Screen::Chat => Screen::Library,
            Screen::Library => Screen::Collections,
            Screen::Collections => Screen::Models,
            Screen::Models => Screen::Stats,
            Screen::Stats => Screen::Logs,
            Screen::Logs => Screen::Chat,
        }
    }
    fn prev(self) -> Screen {
        match self {
            Screen::Chat => Screen::Logs,
            Screen::Library => Screen::Chat,
            Screen::Collections => Screen::Library,
            Screen::Models => Screen::Collections,
            Screen::Stats => Screen::Models,
            Screen::Logs => Screen::Stats,
        }
    }
    pub const ALL: [Screen; 6] = [
        Screen::Chat,
        Screen::Library,
        Screen::Collections,
        Screen::Models,
        Screen::Stats,
        Screen::Logs,
    ];
}

#[derive(Clone, PartialEq, Eq)]
pub enum InputMode {
    Normal,
    /// Text prompt for an ingest path (Library tab).
    PathPrompt,
    /// Text prompt for a new collection name (Collections tab).
    NewCollection,
}

#[derive(Clone, PartialEq)]
pub enum Status {
    Idle,
    Retrieving,
    Generating,
    Ingesting { current: usize, total: usize },
}

impl Status {
    pub fn label(&self) -> Option<String> {
        match self {
            Status::Idle => None,
            Status::Retrieving => Some("retrieving context".into()),
            Status::Generating => Some("thinking".into()),
            Status::Ingesting { current, total } => {
                Some(format!("ingesting {current}/{total}"))
            }
        }
    }
    pub fn is_busy(&self) -> bool {
        *self != Status::Idle
    }
}

pub struct App {
    pub vdb: Arc<VectorDb<OllamaEmbedder>>,
    pub ollama: OllamaClient,
    pub tx: UnboundedSender<Msg>,
    pub rt: tokio::runtime::Handle,

    pub embed_model: String,
    pub dim: usize,
    pub chat_model: String,
    pub collection: String,

    pub models: Vec<String>,
    pub model_sel: usize,

    pub screen: Screen,
    pub mode: InputMode,
    pub input: String,
    pub path_input: String,

    pub messages: Vec<ChatTurn>,
    pub retrieved: Vec<HybridHit>,
    pub library: Vec<(String, usize)>,
    pub lib_sel: usize,

    /// Collections ("folders") on disk for the current embedding model.
    pub collections: Vec<collection::CollectionInfo>,
    pub coll_sel: usize,

    pub status: Status,
    pub spinner: usize,
    pub logs: VecDeque<String>,
    pub chat_scroll: u16,
    pub log_scroll: u16,
    /// Max chat scroll-back, written by the renderer each frame so input
    /// handlers can clamp `chat_scroll` to the actual content height.
    pub max_scroll: Cell<u16>,
    /// Renderer-owned cache of the settled conversation layout (see
    /// [`ChatLayout`]); interior-mutable because rendering takes `&App`.
    pub chat_layout: RefCell<Option<ChatLayout>>,

    pub top_k: usize,
    /// Retrieval tuning (floors, sparse weight, dense-gating) resolved from the
    /// `ENGRAM_*` env knobs once at startup. `k` is applied per query separately.
    pub hybrid: HybridParams,
    pub current_task: Option<tokio::task::AbortHandle>,
    pub should_quit: bool,

    /// Resource-stats sampler and the latest computed view (Stats tab).
    sampler: Sampler,
    pub stats_view: StatsView,
    started_at: Instant,
    last_sample_at: Instant,
}

/// Braille spinner frames for the "thinking" animation.
pub const SPINNER: [&str; 10] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];

impl App {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        vdb: Arc<VectorDb<OllamaEmbedder>>,
        ollama: OllamaClient,
        tx: UnboundedSender<Msg>,
        rt: tokio::runtime::Handle,
        embed_model: String,
        dim: usize,
        chat_model: String,
        collection: String,
    ) -> Self {
        let top_k = top_k_for_model(&chat_model);
        let mut app = App {
            vdb,
            ollama,
            tx,
            rt,
            embed_model,
            dim,
            chat_model,
            collection,
            models: Vec::new(),
            model_sel: 0,
            screen: Screen::Chat,
            mode: InputMode::Normal,
            input: String::new(),
            path_input: String::new(),
            messages: Vec::new(),
            retrieved: Vec::new(),
            library: Vec::new(),
            lib_sel: 0,
            collections: Vec::new(),
            coll_sel: 0,
            status: Status::Idle,
            spinner: 0,
            logs: VecDeque::new(),
            chat_scroll: 0,
            log_scroll: 0,
            max_scroll: Cell::new(0),
            chat_layout: RefCell::new(None),
            top_k,
            hybrid: base_hybrid_params(),
            current_task: None,
            should_quit: false,
            sampler: Sampler::new(),
            stats_view: StatsView::default(),
            started_at: Instant::now(),
            last_sample_at: Instant::now(),
        };
        app.refresh_library();
        app.refresh_collections();
        app.sample_stats();
        app
    }

    /// Recompute the Stats view. Cheap (a couple of syscalls + a file stat); the
    /// caller throttles this to ~once per second.
    fn sample_stats(&mut self) {
        let snap = self.sampler.sample();
        let (vdb_path, _) = collection::paths(&self.collection, &self.embed_model);
        let db_bytes = std::fs::metadata(&vdb_path).map(|m| m.len()).unwrap_or(0);
        self.stats_view = StatsView {
            cpu_pct: snap.cpu_pct,
            cores: self.sampler.cores(),
            mem_resident: snap.resident,
            mem_footprint: snap.footprint,
            total_ram: self.sampler.total_ram(),
            vectors: self.vdb.len(),
            documents: self.library.len(),
            db_bytes,
            uptime_secs: self.started_at.elapsed().as_secs(),
            supported: snap.supported,
        };
        self.last_sample_at = Instant::now();
    }

    pub fn log(&mut self, msg: impl Into<String>) {
        self.logs.push_back(msg.into());
        // O(1) eviction of the oldest entries (a Vec would shift the whole buffer).
        while self.logs.len() > 500 {
            self.logs.pop_front();
        }
    }

    pub fn tick(&mut self) {
        if self.status.is_busy() {
            self.spinner = (self.spinner + 1) % SPINNER.len();
        }
        // Refresh resource stats about once a second (the tick itself fires
        // every ~120ms). Cheap enough to run regardless of the active tab so the
        // Stats view is current the instant you switch to it.
        if self.last_sample_at.elapsed() >= Duration::from_secs(1) {
            self.sample_stats();
        }
    }

    pub fn refresh_library(&mut self) {
        self.library = self.vdb.sources();
        if self.lib_sel >= self.library.len() {
            self.lib_sel = self.library.len().saturating_sub(1);
        }
    }

    /// Rescan the collections on disk and keep the selection on the active one.
    pub fn refresh_collections(&mut self) {
        self.collections = collection::list(&self.embed_model);
        let active = collection::canonical_name(&self.collection);
        if let Some(i) = self.collections.iter().position(|c| c.name == active) {
            self.coll_sel = i;
        } else if self.coll_sel >= self.collections.len() {
            self.coll_sel = self.collections.len().saturating_sub(1);
        }
    }

    /// Switch the active collection ("folder"). Saves the current one first, then
    /// loads (or creates) the target and rebinds all state to it. Refuses while a
    /// background task is running — in-flight work holds the old collection.
    fn switch_collection(&mut self, name: String) {
        let name = collection::canonical_name(&name);
        if name.is_empty() || name == collection::canonical_name(&self.collection) {
            return;
        }
        if self.status.is_busy() {
            self.log("busy — finish the current operation before switching collections");
            return;
        }
        // Persist the collection we're leaving.
        self.save_blocking();

        // Build a fresh embedder (locked model) and load/create the target. This
        // is a brief blocking load; acceptable for an explicit user action.
        let base = self.ollama.base().to_string();
        let loaded = OllamaEmbedder::new(base, self.embed_model.clone())
            .and_then(|e| collection::load_or_new(e, &name));
        match loaded {
            Ok((db, _)) => {
                self.vdb = Arc::new(db);
                self.collection = name.clone();
                // The retrieved context and conversation belonged to the old
                // collection — clear them so nothing stale carries over.
                self.messages.clear();
                self.retrieved.clear();
                self.chat_scroll = 0;
                self.lib_sel = 0;
                self.refresh_library();
                self.refresh_collections();
                self.log(format!("switched to collection '{name}' ({} chunks)", self.vdb.len()));
            }
            Err(e) => self.log(format!("switch failed: {e}")),
        }
    }

    /// Create a new (empty) collection and make it active. Persists it so it
    /// shows up in the list even before anything is ingested.
    fn create_collection(&mut self, name: String) {
        let name = collection::canonical_name(&name);
        if name.is_empty() {
            return;
        }
        if self.collections.iter().any(|c| c.name == name)
            || name == collection::canonical_name(&self.collection)
        {
            self.log(format!("collection '{name}' already exists"));
            return;
        }
        self.switch_collection(name);
        // switch_collection created an empty db in memory; save so it persists.
        self.save_blocking();
        self.refresh_collections();
    }

    /// Delete the selected collection's files. Won't delete the active one.
    fn delete_selected_collection(&mut self) {
        let Some(info) = self.collections.get(self.coll_sel).cloned() else {
            return;
        };
        if info.name == collection::canonical_name(&self.collection) {
            self.log("can't delete the active collection — switch away first");
            return;
        }
        if collection::delete(&info.name, &self.embed_model) {
            self.log(format!("deleted collection '{}'", info.name));
        } else {
            self.log(format!("nothing to delete for '{}'", info.name));
        }
        self.refresh_collections();
    }

    // --- async actions -----------------------------------------------------

    pub fn refresh_models(&self) {
        let ollama = self.ollama.clone();
        let tx = self.tx.clone();
        self.rt.spawn(async move {
            match ollama.list_models().await {
                Ok(m) => {
                    let _ = tx.send(Msg::Worker(WorkerMsg::Models(m)));
                }
                Err(e) => {
                    let _ = tx.send(Msg::Worker(WorkerMsg::Error(format!("list models: {e}"))));
                }
            }
        });
    }

    fn submit_query(&mut self) {
        let query = self.input.trim().to_string();
        if query.is_empty() || self.status.is_busy() {
            return;
        }
        self.input.clear();
        self.messages.push(ChatTurn::user(&query));
        self.messages.push(ChatTurn::assistant("")); // filled by streamed tokens
        self.retrieved.clear();
        self.status = Status::Retrieving;
        self.chat_scroll = 0;

        let vdb = Arc::clone(&self.vdb);
        let ollama = self.ollama.clone();
        let tx = self.tx.clone();
        let model = self.chat_model.clone();
        let num_ctx = num_ctx_for_model(&model);
        let history = self.history_for_model();
        let k = self.top_k;
        let params = self.hybrid;
        // Optional LLM cross-encoder rerank (ENGRAM_LLM_RERANK=1).
        let llm_rerank = crate::rerank::OllamaReranker::enabled();
        let rerank_base = self.ollama.base().to_string();
        let rerank_model = self.chat_model.clone();

        let handle = self.rt.spawn(async move {
            // Retrieval (embedding + index search) is blocking/CPU — offload it.
            // Hybrid (dense + BM25) search: the dense relevance floor is applied
            // inside via `min_dense_score`, and BM25 only matches on shared
            // terms, so the returned set is already the relevant context — no
            // post-filter needed (the fused score is an RRF score, not cosine).
            let q = query.clone();
            let relevant = match tokio::task::spawn_blocking(move || {
                if llm_rerank {
                    // Reranked path loses per-arm provenance, so mark ranks None.
                    let reranker = crate::rerank::OllamaReranker::new(rerank_base, rerank_model);
                    vdb.search_hybrid_reranked(&q, k, &params, &reranker).map(|hits| {
                        hits.into_iter()
                            .map(|hit| HybridHit { hit, dense_rank: None, sparse_rank: None })
                            .collect::<Vec<_>>()
                    })
                } else {
                    vdb.search_hybrid_detailed(&q, k, &params)
                }
            })
            .await
            {
                Ok(Ok(h)) => h,
                Ok(Err(e)) => {
                    let _ = tx.send(Msg::Worker(WorkerMsg::Error(format!("search: {e}"))));
                    let _ = tx.send(Msg::Worker(WorkerMsg::GenDone));
                    return;
                }
                Err(e) => {
                    let _ = tx.send(Msg::Worker(WorkerMsg::Error(format!("search task: {e}"))));
                    let _ = tx.send(Msg::Worker(WorkerMsg::GenDone));
                    return;
                }
            };
            let _ = tx.send(Msg::Worker(WorkerMsg::Retrieved(relevant.clone())));

            let system = if relevant.is_empty() {
                no_context_prompt()
            } else {
                build_context(&relevant)
            };
            let mut msgs = vec![ChatTurn::system(system)];
            msgs.extend(history);

            let tok_tx = tx.clone();
            let res = ollama
                .chat_stream(&model, &msgs, num_ctx, |t| {
                    let _ = tok_tx.send(Msg::Worker(WorkerMsg::Token(t)));
                })
                .await;
            if let Err(e) = res {
                let _ = tx.send(Msg::Worker(WorkerMsg::Error(format!("generate: {e}"))));
            }
            let _ = tx.send(Msg::Worker(WorkerMsg::GenDone));
        });
        self.current_task = Some(handle.abort_handle());
    }

    /// Conversation history sent to the model (system context is added per call).
    fn history_for_model(&self) -> Vec<ChatTurn> {
        // Drop the trailing empty assistant placeholder.
        let mut h = self.messages.clone();
        if h.last().map(|m| m.role == "assistant" && m.content.is_empty()).unwrap_or(false) {
            h.pop();
        }
        // Cap the history to the model's window. Ollama truncates an over-long
        // prompt silently and from the *front* — which evicts the system message
        // carrying the RAG context first, exactly the part we can't lose. Better
        // to drop the oldest turns ourselves.
        trim_history(&mut h, history_budget_chars(num_ctx_for_model(&self.chat_model)));
        h
    }

    fn cancel_generation(&mut self) {
        if let Some(handle) = self.current_task.take() {
            handle.abort();
            self.status = Status::Idle;
            self.log("generation cancelled");
            if let Some(last) = self.messages.last_mut() {
                if last.role == "assistant" && last.content.is_empty() {
                    last.content.push_str("[cancelled]");
                }
            }
        }
    }

    fn ingest_path(&mut self, path: String) {
        let path = path.trim().to_string();
        if path.is_empty() {
            return;
        }
        let files = collect_files(std::path::Path::new(&path));
        if files.is_empty() {
            self.log(format!("no files found at '{path}'"));
            return;
        }
        let total = files.len();
        self.status = Status::Ingesting { current: 0, total };

        let vdb = Arc::clone(&self.vdb);
        let tx = self.tx.clone();
        let collection = self.collection.clone();
        let embed_model = self.embed_model.clone();

        self.rt.spawn(async move {
            let mut added = 0usize;
            let mut errors = Vec::new();
            for (i, file) in files.into_iter().enumerate() {
                let name = file.display().to_string();
                let _ = tx.send(Msg::Worker(WorkerMsg::IngestProgress {
                    current: i + 1,
                    total,
                    file: name.clone(),
                }));
                let v = Arc::clone(&vdb);
                let f = file.clone();
                // replace_file (not add_file) so re-ingesting a document
                // updates it in place instead of duplicating its chunks.
                match tokio::task::spawn_blocking(move || v.replace_file(f)).await {
                    Ok(Ok(ids)) => added += ids.len(),
                    Ok(Err(e)) => errors.push(format!("{name}: {e}")),
                    Err(e) => errors.push(format!("{name}: task panic: {e}")),
                }
            }
            // Persist after ingest.
            let v = Arc::clone(&vdb);
            let _ = tokio::task::spawn_blocking(move || {
                collection::save(&v, &collection, &embed_model)
            })
            .await;
            let _ = tx.send(Msg::Worker(WorkerMsg::IngestDone { added, errors }));
        });
    }

    fn delete_selected_source(&mut self) {
        if self.library.is_empty() {
            return;
        }
        let source = self.library[self.lib_sel].0.clone();
        match self.vdb.remove_source(&source) {
            Ok(n) => self.log(format!("removed {n} chunks from '{source}'")),
            Err(e) => self.log(format!("delete error: {e}")),
        }
        self.refresh_library();
        self.spawn_save();
    }

    pub fn spawn_save(&self) {
        let vdb = Arc::clone(&self.vdb);
        let tx = self.tx.clone();
        let collection = self.collection.clone();
        let embed_model = self.embed_model.clone();
        self.rt.spawn(async move {
            let r = tokio::task::spawn_blocking(move || {
                collection::save(&vdb, &collection, &embed_model)
            })
            .await;
            match r {
                Ok(Ok(())) => {}
                Ok(Err(e)) => {
                    let _ = tx.send(Msg::Worker(WorkerMsg::Error(format!("save: {e}"))));
                }
                Err(e) => {
                    let _ = tx.send(Msg::Worker(WorkerMsg::Error(format!("save task: {e}"))));
                }
            }
        });
    }

    /// Synchronously save on exit (best effort).
    pub fn save_blocking(&self) {
        let _ = collection::save(&self.vdb, &self.collection, &self.embed_model);
    }

    // --- event handling ----------------------------------------------------

    pub fn handle_worker(&mut self, msg: WorkerMsg) {
        match msg {
            WorkerMsg::Models(m) => {
                // If the configured chat model isn't present, fall back to the
                // first available one so the UI is usable out of the box.
                if !m.contains(&self.chat_model) {
                    if let Some(first) = m.first() {
                        self.log(format!(
                            "chat model '{}' not found; using '{first}'",
                            self.chat_model
                        ));
                        self.chat_model = first.clone();
                        self.top_k = top_k_for_model(first);
                    }
                }
                self.model_sel = m.iter().position(|x| *x == self.chat_model).unwrap_or(0);
                self.models = m;
            }
            WorkerMsg::Retrieved(hits) => {
                self.status = Status::Generating;
                self.retrieved = hits;
            }
            WorkerMsg::Token(t) => {
                if let Some(last) = self.messages.last_mut() {
                    if last.role == "assistant" {
                        last.content.push_str(&t);
                    }
                }
            }
            WorkerMsg::GenDone => {
                self.status = Status::Idle;
                self.current_task = None;
            }
            WorkerMsg::IngestProgress { current, total, file } => {
                self.status = Status::Ingesting { current, total };
                self.log(format!("ingest {current}/{total}: {file}"));
            }
            WorkerMsg::IngestDone { added, errors } => {
                self.status = Status::Idle;
                self.log(format!("ingested {added} chunks ({} errors)", errors.len()));
                for e in errors {
                    self.log(format!("  ! {e}"));
                }
                self.refresh_library();
                self.refresh_collections();
            }
            WorkerMsg::Error(e) => {
                self.log(format!("ERROR: {e}"));
            }
        }
    }

    pub fn handle_input(&mut self, ev: Event) {
        match ev {
            Event::Key(key) => {
                if key.kind == crossterm::event::KeyEventKind::Press {
                    self.handle_key(key);
                }
            }
            Event::Mouse(me) => self.handle_mouse(me),
            _ => {}
        }
    }

    fn handle_mouse(&mut self, me: MouseEvent) {
        match me.kind {
            MouseEventKind::ScrollUp => self.scroll_up(),
            MouseEventKind::ScrollDown => self.scroll_down(),
            _ => {}
        }
    }

    fn scroll_up(&mut self) {
        match self.screen {
            Screen::Chat => {
                self.chat_scroll = (self.chat_scroll + 3).min(self.max_scroll.get());
            }
            Screen::Logs => self.log_scroll = self.log_scroll.saturating_add(1),
            _ => {}
        }
    }

    fn scroll_down(&mut self) {
        match self.screen {
            Screen::Chat => self.chat_scroll = self.chat_scroll.saturating_sub(3),
            Screen::Logs => self.log_scroll = self.log_scroll.saturating_sub(1),
            _ => {}
        }
    }

    fn handle_key(&mut self, key: KeyEvent) {
        // Global quit.
        if key.modifiers.contains(KeyModifiers::CONTROL)
            && matches!(key.code, KeyCode::Char('q') | KeyCode::Char('c'))
        {
            self.should_quit = true;
            return;
        }

        // Text-prompt modals (ingest path / new collection) take precedence.
        if matches!(self.mode, InputMode::PathPrompt | InputMode::NewCollection) {
            match key.code {
                KeyCode::Enter => {
                    let text = std::mem::take(&mut self.path_input);
                    let mode = std::mem::replace(&mut self.mode, InputMode::Normal);
                    match mode {
                        InputMode::PathPrompt => self.ingest_path(text),
                        InputMode::NewCollection => self.create_collection(text),
                        InputMode::Normal => {}
                    }
                }
                KeyCode::Esc => {
                    self.mode = InputMode::Normal;
                    self.path_input.clear();
                }
                KeyCode::Char(c) => self.path_input.push(c),
                KeyCode::Backspace => {
                    self.path_input.pop();
                }
                _ => {}
            }
            return;
        }

        // Screen switching.
        match key.code {
            KeyCode::Tab => {
                self.screen = self.screen.next();
                return;
            }
            KeyCode::BackTab => {
                self.screen = self.screen.prev();
                return;
            }
            _ => {}
        }

        match self.screen {
            Screen::Chat => self.handle_chat_key(key),
            Screen::Library => self.handle_library_key(key),
            Screen::Collections => self.handle_collections_key(key),
            Screen::Models => self.handle_models_key(key),
            Screen::Stats => {} // read-only view; Tab/Shift+Tab to leave
            Screen::Logs => self.handle_logs_key(key),
        }
    }

    fn handle_chat_key(&mut self, key: KeyEvent) {
        match key.code {
            KeyCode::Esc => self.cancel_generation(),
            KeyCode::Enter => self.submit_query(),
            KeyCode::Backspace => {
                self.input.pop();
            }
            KeyCode::PageUp => self.scroll_up(),
            KeyCode::PageDown => self.scroll_down(),
            KeyCode::Up => {
                self.chat_scroll = (self.chat_scroll + 1).min(self.max_scroll.get());
            }
            KeyCode::Down => self.chat_scroll = self.chat_scroll.saturating_sub(1),
            KeyCode::Char(c) => self.input.push(c),
            _ => {}
        }
    }

    fn handle_library_key(&mut self, key: KeyEvent) {
        match key.code {
            KeyCode::Up => self.lib_sel = self.lib_sel.saturating_sub(1),
            KeyCode::Down => {
                if self.lib_sel + 1 < self.library.len() {
                    self.lib_sel += 1;
                }
            }
            KeyCode::Char('i') => {
                self.mode = InputMode::PathPrompt;
                self.path_input.clear();
            }
            KeyCode::Char('d') => self.delete_selected_source(),
            _ => {}
        }
    }

    fn handle_collections_key(&mut self, key: KeyEvent) {
        match key.code {
            KeyCode::Up => self.coll_sel = self.coll_sel.saturating_sub(1),
            KeyCode::Down => {
                if self.coll_sel + 1 < self.collections.len() {
                    self.coll_sel += 1;
                }
            }
            KeyCode::Char('n') => {
                self.mode = InputMode::NewCollection;
                self.path_input.clear();
            }
            KeyCode::Char('r') => self.refresh_collections(),
            KeyCode::Char('d') => self.delete_selected_collection(),
            KeyCode::Enter => {
                if let Some(info) = self.collections.get(self.coll_sel) {
                    self.switch_collection(info.name.clone());
                }
            }
            _ => {}
        }
    }

    fn handle_models_key(&mut self, key: KeyEvent) {
        match key.code {
            KeyCode::Up => self.model_sel = self.model_sel.saturating_sub(1),
            KeyCode::Down => {
                if self.model_sel + 1 < self.models.len() {
                    self.model_sel += 1;
                }
            }
            KeyCode::Char('r') => self.refresh_models(),
            KeyCode::Enter => {
                if let Some(m) = self.models.get(self.model_sel) {
                    self.chat_model = m.clone();
                    self.top_k = top_k_for_model(m);
                    self.log(format!("chat model -> {m} (top_k={})", self.top_k));
                }
            }
            _ => {}
        }
    }

    fn handle_logs_key(&mut self, key: KeyEvent) {
        match key.code {
            KeyCode::Up => self.log_scroll = self.log_scroll.saturating_add(1),
            KeyCode::Down => self.log_scroll = self.log_scroll.saturating_sub(1),
            _ => {}
        }
    }
}

/// Default minimum cosine similarity for a retrieved chunk to count as relevant.
/// Below this, chunks are dropped rather than fed as "context". Overridable per
/// corpus via `ENGRAM_DENSE_FLOOR`.
pub(crate) const DEFAULT_DENSE_FLOOR: f32 = 0.4;

/// Default minimum BM25 score for a sparse (lexical) hit to count as relevant.
/// BM25 scores are IDF-weighted, so a rare-term match (an identifier, an error
/// code) scores well above this while a single common word shared with the query
/// (e.g. "rust", "trait") scores below it. Without this floor the sparse arm
/// treats any shared token as a hit, so an off-topic question still retrieves
/// tangential chunks — which then trip the "not in your documents" refusal even
/// though nothing relevant was actually found. Overridable via `ENGRAM_SPARSE_FLOOR`
/// (e.g. lower it on a very small corpus, where IDF — and thus every score — is
/// compressed).
pub(crate) const DEFAULT_SPARSE_FLOOR: f32 = 1.0;

/// Read an `f32` tuning knob from environment variable `key`, falling back to
/// `default` when the variable is unset, empty, or not a valid float.
pub(crate) fn env_f32(key: &str, default: f32) -> f32 {
    parse_f32(std::env::var(key).ok().as_deref(), default)
}

/// Pure parsing half of [`env_f32`], split out so tests needn't mutate
/// process-global environment variables (racy under the parallel test runner).
fn parse_f32(raw: Option<&str>, default: f32) -> f32 {
    raw.and_then(|s| s.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite())
        .unwrap_or(default)
}

/// Read a boolean tuning knob (`1/0`, `true/false`, `yes/no`, `on/off`) from
/// environment variable `key`, falling back to `default` when unset or empty.
fn env_flag(key: &str, default: bool) -> bool {
    match std::env::var(key).ok().as_deref().map(str::trim) {
        Some("1") | Some("true") | Some("yes") | Some("on") => true,
        Some("0") | Some("false") | Some("no") | Some("off") => false,
        _ => default,
    }
}

/// Resolve the retrieval tuning shared by the Chat tab and `engram query` from the
/// `ENGRAM_*` env knobs, so both paths retrieve identically. `k` (chunk count) is
/// model-dependent and applied per query, not here.
///
/// - `ENGRAM_DENSE_FLOOR` / `ENGRAM_SPARSE_FLOOR` — per-arm relevance floors.
/// - `ENGRAM_SPARSE_WEIGHT` (default `1.0`) — down-weight the lexical arm in
///   fusion; lower it when BM25 is noisy relative to dense.
/// - `ENGRAM_HYBRID_GATE` (default **on**) — require dense support, so lexical
///   search only re-ranks semantically-relevant chunks instead of injecting
///   off-topic ones (see [`HybridParams::require_dense_support`]).
pub(crate) fn base_hybrid_params() -> HybridParams {
    HybridParams {
        min_dense_score: env_f32("ENGRAM_DENSE_FLOOR", DEFAULT_DENSE_FLOOR),
        min_sparse_score: env_f32("ENGRAM_SPARSE_FLOOR", DEFAULT_SPARSE_FLOOR),
        weight_sparse: env_f32("ENGRAM_SPARSE_WEIGHT", 1.0).max(0.0),
        require_dense_support: env_flag("ENGRAM_HYBRID_GATE", true),
        ..Default::default()
    }
}

/// How many chunks to retrieve for a given chat model.
///
/// The large model handles deep doc reasoning that benefits from more context,
/// so it gets 8. Smaller/simpler models answer syntax questions that usually
/// live in a single doc, so they only need 3. The small model is matched by
/// fallthrough rather than by tag, so any model other than the known large one
/// gets the lean retrieval — no edit needed when the small model's exact tag is
/// settled.
pub(crate) fn top_k_for_model(model: &str) -> usize {
    match model {
        m if m.starts_with("qwen3:14b") => 8,
        _ => 3,
    }
}

/// Context window (tokens) requested from Ollama for a given chat model.
///
/// Must comfortably hold the RAG system context (`build_context`, ~6k chars ≈
/// 1.5k tokens) plus the conversation history. The large model retrieves more
/// chunks (see [`top_k_for_model`]) and reasons over longer context, so it gets
/// a bigger window; smaller models get a leaner one. Kept well under each
/// model's trained maximum so it doesn't blow VRAM. Without this, Ollama's
/// default window silently truncates the retrieved context.
pub(crate) fn num_ctx_for_model(model: &str) -> u32 {
    match model {
        m if m.starts_with("qwen3:14b") => 8192,
        _ => 4096,
    }
}

/// Character budget for the conversation history given the model's context
/// window: half the window, at ~4 chars/token. The other half is left for the
/// RAG system context (`build_context`, ≤6k chars) and the streamed response.
pub(crate) fn history_budget_chars(num_ctx: u32) -> usize {
    num_ctx as usize * 2
}

/// Drop the oldest turns until the history fits `budget_chars`. The most recent
/// turn (the question being asked) is always kept, even if it alone exceeds the
/// budget — the model must at least see what it is answering.
pub(crate) fn trim_history(h: &mut Vec<ChatTurn>, budget_chars: usize) {
    let mut used = 0usize;
    let mut keep_from = h.len();
    for (i, turn) in h.iter().enumerate().rev() {
        used += turn.content.len();
        if used > budget_chars && i + 1 < h.len() {
            break;
        }
        keep_from = i;
    }
    h.drain(..keep_from);
}

/// Build the RAG system prompt from retrieved chunks, with a character budget
/// so we never blow the model's context window.
pub(crate) fn build_context(hits: &[HybridHit]) -> String {
    const BUDGET: usize = 6000;
    let mut s = String::from(
        "You answer the user's questions, preferring the numbered context below when it is \
         relevant.\n\
         Rules:\n\
         - When the context answers the question, base your answer on it and cite a passage \
         as [n] ONLY when you actually used it.\n\
         - If the context does not contain the answer, say it isn't covered by their \
         documents, then answer from general knowledge if you can — but make clear that part \
         is NOT from their documents, and do not cite anything for it.\n\
         - Do not invent citations or facts.\n\n\
         Context:\n",
    );
    let mut used = s.len();
    for (i, h) in hits.iter().enumerate() {
        let entry = format!("[{}] ({}) {}\n", i + 1, h.hit.chunk.source, h.hit.chunk.text);
        if used + entry.len() > BUDGET {
            break;
        }
        used += entry.len();
        s.push_str(&entry);
    }
    s
}

/// System prompt used when nothing relevant was retrieved.
pub(crate) fn no_context_prompt() -> String {
    "Your search of the user's documents found nothing relevant to this question. \
     Tell the user it isn't covered by their documents. You may then answer from general \
     knowledge if appropriate, but make clear it is NOT from their documents, and do not \
     cite any sources."
        .to_string()
}

/// Collect files under `path` (recursing into directories). The user-supplied
/// root is always honored — even a symlink or dotfile, since naming it was
/// explicit — but during recursion hidden entries (`.git`, `.DS_Store`, …) are
/// skipped and symlinks are not followed (a link cycle would hang the walk).
fn collect_files(path: &std::path::Path) -> Vec<std::path::PathBuf> {
    fn walk(path: &std::path::Path, is_root: bool, out: &mut Vec<std::path::PathBuf>) {
        if !is_root {
            let hidden = path
                .file_name()
                .and_then(|n| n.to_str())
                .map(|n| n.starts_with('.'))
                .unwrap_or(false);
            let is_symlink = path
                .symlink_metadata()
                .map(|m| m.file_type().is_symlink())
                .unwrap_or(false);
            if hidden || is_symlink {
                return;
            }
        }
        if path.is_file() {
            out.push(path.to_path_buf());
        } else if path.is_dir() {
            if let Ok(entries) = std::fs::read_dir(path) {
                for e in entries.flatten() {
                    walk(&e.path(), false, out);
                }
            }
        }
    }
    let mut out = Vec::new();
    walk(path, true, &mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use engramdb::{Chunk, SearchHit};

    fn hit(source: &str, text: &str, index: usize) -> HybridHit {
        HybridHit {
            hit: SearchHit {
                id: index as u64,
                score: 1.0,
                chunk: Chunk::new(text, source, index),
            },
            dense_rank: Some(0),
            sparse_rank: None,
        }
    }

    #[test]
    fn build_context_numbers_and_labels_sources() {
        let hits = vec![
            hit("guide.md", "borrow checker enforces aliasing rules", 0),
            hit("faq.md", "lifetimes annotate reference validity", 1),
        ];
        let ctx = build_context(&hits);
        // Each chunk is numbered from 1 and labelled with its source, so the
        // model's `[n]` citations line up with the Sources panel.
        assert!(ctx.contains("[1] (guide.md) borrow checker enforces aliasing rules"));
        assert!(ctx.contains("[2] (faq.md) lifetimes annotate reference validity"));
        // The grounding instructions and the general-knowledge escape are present.
        assert!(ctx.contains("NOT from their documents"));
    }

    #[test]
    fn build_context_respects_budget() {
        // Far more text than the character budget: later chunks must be dropped
        // rather than blowing the model's context window.
        let big = "x".repeat(500);
        let hits: Vec<HybridHit> = (0..50).map(|i| hit("big.md", &big, i)).collect();
        let ctx = build_context(&hits);
        assert!(ctx.len() < 6500, "context stays within budget: {}", ctx.len());
        assert!(ctx.contains("[1] (big.md)"), "at least the top hit is kept");
        assert!(!ctx.contains("[50] (big.md)"), "the tail is dropped under budget");
    }

    #[test]
    fn no_context_prompt_allows_general_knowledge_fallback() {
        // When nothing is retrieved the model may still answer, but must flag it
        // as not coming from the user's documents.
        let p = no_context_prompt();
        assert!(p.contains("NOT from their documents"));
        assert!(p.contains("nothing relevant"));
    }

    #[test]
    fn env_f32_parses_and_falls_back() {
        assert_eq!(parse_f32(Some("0.55"), 0.4), 0.55);
        assert_eq!(parse_f32(Some(" 0.55 "), 0.4), 0.55);

        // Unparseable, empty, NaN, and unset all fall back to the default.
        assert_eq!(parse_f32(Some("not-a-number"), 0.4), 0.4);
        assert_eq!(parse_f32(Some(""), 0.4), 0.4);
        assert_eq!(parse_f32(Some("NaN"), 0.4), 0.4);
        assert_eq!(parse_f32(None, 0.4), 0.4);
    }

    #[test]
    fn trim_history_keeps_recent_turns_within_budget() {
        let mut h = vec![
            ChatTurn::user("a".repeat(100)),
            ChatTurn::assistant("b".repeat(100)),
            ChatTurn::user("c".repeat(100)),
        ];
        // Budget fits the last two turns only: the oldest is dropped.
        trim_history(&mut h, 250);
        assert_eq!(h.len(), 2);
        assert!(h[0].content.starts_with('b'));
    }

    #[test]
    fn trim_history_always_keeps_the_latest_turn() {
        let mut h = vec![
            ChatTurn::user("old question"),
            ChatTurn::user("x".repeat(500)),
        ];
        // Even when the newest turn alone busts the budget, it must survive —
        // the model has to see the question it is answering.
        trim_history(&mut h, 10);
        assert_eq!(h.len(), 1);
        assert!(h[0].content.starts_with('x'));
    }

    #[test]
    fn trim_history_noop_under_budget() {
        let mut h = vec![ChatTurn::user("hi"), ChatTurn::assistant("hello")];
        trim_history(&mut h, 10_000);
        assert_eq!(h.len(), 2);
    }
}
