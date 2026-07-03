//! engram — a terminal UI for retrieval-augmented chat over a local
//! `engramdb` collection and an Ollama model.
//!
//! Layout: tabbed (Chat / Library / Models / Stats / Logs) with a status bar. All slow
//! work (embedding, indexing, LLM streaming) runs on background tasks; the
//! render thread never blocks.

mod app;
mod collection;
mod explain;
mod ollama;
mod rerank;
mod stats;
mod ui;

use app::{App, Msg};
use crossterm::event::{DisableMouseCapture, EnableMouseCapture, EventStream};
use crossterm::terminal::{disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen};
use crossterm::execute;
use futures_util::StreamExt;
use ollama::{OllamaClient, OllamaEmbedder};
use ratatui::backend::CrosstermBackend;
use ratatui::Terminal;
use std::error::Error;
use std::io;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::mpsc;
use engramdb::Embedder;

pub(crate) const COLLECTION: &str = "default";

fn env_or(key: &str, default: &str) -> String {
    std::env::var(key).ok().filter(|s| !s.is_empty()).unwrap_or_else(|| default.into())
}

#[tokio::main(flavor = "multi_thread")]
async fn main() -> Result<(), Box<dyn Error>> {
    let base = ollama::default_base();
    // Embedding model is LOCKED for the lifetime of an index.
    let embed_model = env_or("ENGRAM_EMBED_MODEL", "nomic-embed-text");
    let chat_model = env_or("ENGRAM_CHAT_MODEL", "qwen3:14b");
    // Which collection to open. Separate collections keep unrelated corpora
    // (e.g. Rust docs vs PyTorch docs) apart so lexical search can't collide
    // across topics. The on-disk file is further namespaced by embedding model.
    let collection = env_or("ENGRAM_COLLECTION", COLLECTION);

    // Headless diagnostics: `engram query "<text>"` prints a retrieval trace and
    // exits, without touching the terminal/TUI. Owns its own server lifecycle.
    if let Some(args) = explain::parse() {
        return explain::run(base, embed_model, chat_model, collection, args).await;
    }

    // Make sure a server is up before anything depends on it; start one if not.
    // The guard stays alive for the whole session and stops the server on exit
    // (only if we were the ones who started it).
    let server = {
        let probe = base.clone();
        match tokio::task::spawn_blocking(move || ollama::ensure_serving(&probe)).await? {
            Ok((ollama::ServerStatus::AlreadyRunning, guard)) => {
                println!("using Ollama already running at {base}");
                guard
            }
            Ok((ollama::ServerStatus::Started, guard)) => {
                println!("started `ollama serve` at {base}");
                guard
            }
            Err(e) => {
                eprintln!("\n{e}");
                return Ok(());
            }
        }
    };

    // Build the embedder + load the collection on a blocking thread (the
    // embedder uses a blocking HTTP client and probes the model's dimension).
    println!("connecting to Ollama at {base} (embedding model: {embed_model})…");
    let init = {
        let base = base.clone();
        let embed_model = embed_model.clone();
        let collection = collection.clone();
        tokio::task::spawn_blocking(move || -> Result<_, engramdb::VdbError> {
            let embedder = OllamaEmbedder::new(base, embed_model)?;
            let dim = embedder.dim();
            let (db, loaded) = collection::load_or_new(embedder, &collection)?;
            Ok((Arc::new(db), loaded, dim))
        })
        .await?
    };

    let (vdb, loaded, dim) = match init {
        Ok(v) => v,
        Err(e) => {
            eprintln!("\nstartup failed: {e}");
            eprintln!("• is `ollama serve` running at {base}?");
            eprintln!("• is the embedding model pulled?  (ollama pull {embed_model})");
            return Ok(());
        }
    };

    let ollama = OllamaClient::new(base);
    let (tx, mut rx) = mpsc::unbounded_channel::<Msg>();

    let mut app = App::new(
        vdb,
        ollama,
        tx,
        tokio::runtime::Handle::current(),
        embed_model,
        dim,
        chat_model,
        collection.clone(),
    );
    app.log(if loaded {
        format!("loaded collection '{collection}' ({} chunks)", app.vdb.len())
    } else {
        format!("new collection '{collection}'")
    });
    app.refresh_models();

    // --- terminal setup with panic-safe restore ---------------------------
    let orig_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        // Some panics are caught and recovered (e.g. pdf_extract choking on a
        // font with no unicode map). Don't tear down the terminal or spew the
        // panic message for those — the ingest worker turns them into errors.
        if engramdb::chunk::panic_hook_suppressed() {
            return;
        }
        let _ = disable_raw_mode();
        let _ = execute!(io::stdout(), DisableMouseCapture, LeaveAlternateScreen);
        orig_hook(info);
    }));

    enable_raw_mode()?;
    let mut stdout = io::stdout();
    // Alternate screen gives a clean, self-contained window; mouse capture means
    // the wheel scrolls the chat (and the host terminal's scrollback is locked).
    execute!(stdout, EnterAlternateScreen, EnableMouseCapture)?;
    let mut terminal = Terminal::new(CrosstermBackend::new(stdout))?;

    let res = run(&mut terminal, &mut app, &mut rx).await;

    // Restore the terminal no matter what, then persist.
    disable_raw_mode()?;
    execute!(terminal.backend_mut(), DisableMouseCapture, LeaveAlternateScreen)?;
    terminal.show_cursor()?;

    print!("saving collection… ");
    app.save_blocking();
    println!("done.");

    // Clean shutdown: unload the models from the server's memory (frees GPU/RAM)
    // while the server is still up, then stop the server itself if we started it.
    print!("stopping models… ");
    ollama::stop_model(&app.chat_model);
    if app.embed_model != app.chat_model {
        ollama::stop_model(&app.embed_model);
    }
    println!("done.");

    if server.owns() {
        print!("stopping ollama… ");
        drop(server); // ServerGuard::drop kills the `ollama serve` we spawned
        println!("done.");
    } else {
        println!("leaving ollama running (it was already up before engram started)");
    }

    res
}

async fn run<B: ratatui::backend::Backend>(
    terminal: &mut Terminal<B>,
    app: &mut App,
    rx: &mut mpsc::UnboundedReceiver<Msg>,
) -> Result<(), Box<dyn Error>> {
    let mut events = EventStream::new();
    let mut tick = tokio::time::interval(Duration::from_millis(120));

    loop {
        terminal.draw(|f| ui::render(f, app))?;
        if app.should_quit {
            break;
        }

        tokio::select! {
            maybe_event = events.next() => {
                if let Some(Ok(ev)) = maybe_event {
                    app.handle_input(ev);
                }
            }
            msg = rx.recv() => {
                match msg {
                    Some(Msg::Worker(w)) => app.handle_worker(w),
                    None => break,
                }
            }
            _ = tick.tick() => app.tick(),
        }
    }
    Ok(())
}
