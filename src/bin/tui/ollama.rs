//! Ollama integration: a streaming chat client (async) and an [`Embedder`]
//! (blocking) that plugs directly into [`engramdb::VectorDb`].
//!
//! Two HTTP clients on purpose:
//! * `reqwest::Client` (async) for chat streaming, driven from tokio tasks.
//! * `reqwest::blocking::Client` for embeddings, because [`Embedder::embed`] is
//!   synchronous. It is only ever called from `spawn_blocking` worker threads,
//!   never on the async runtime.

use serde::{Deserialize, Serialize};
use std::process::{Child, Command, Stdio};
use std::time::Duration;
use engramdb::{Embedder, Result as VdbResult, VdbError};

/// One message in a chat conversation.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ChatTurn {
    pub role: String, // "system" | "user" | "assistant"
    pub content: String,
}

impl ChatTurn {
    pub fn system(c: impl Into<String>) -> Self {
        ChatTurn { role: "system".into(), content: c.into() }
    }
    pub fn user(c: impl Into<String>) -> Self {
        ChatTurn { role: "user".into(), content: c.into() }
    }
    pub fn assistant(c: impl Into<String>) -> Self {
        ChatTurn { role: "assistant".into(), content: c.into() }
    }
}

fn err<E: std::fmt::Display>(e: E) -> VdbError {
    VdbError::Model(e.to_string())
}

/// The default base URL, overridable via `OLLAMA_HOST`.
pub fn default_base() -> String {
    std::env::var("OLLAMA_HOST")
        .ok()
        .filter(|s| !s.is_empty())
        .map(|s| {
            if s.starts_with("http") {
                s
            } else {
                format!("http://{s}")
            }
        })
        .unwrap_or_else(|| "http://localhost:11434".to_string())
}

// ---------------------------------------------------------------------------
// Server lifecycle: reuse a running Ollama, or start one ourselves
// ---------------------------------------------------------------------------

/// A handle to an `ollama serve` process we started, so we can stop it on exit.
/// If Ollama was already running, we never own it and never stop it.
pub struct ServerGuard(Option<Child>);

impl ServerGuard {
    /// Whether *we* started the server (and so will stop it on drop).
    pub fn owns(&self) -> bool {
        self.0.is_some()
    }
}

impl Drop for ServerGuard {
    fn drop(&mut self) {
        if let Some(mut child) = self.0.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

/// Unload a model from the server's memory (`ollama stop <model>`), freeing the
/// GPU/RAM it was holding. Best-effort and quick; failures are ignored (e.g. an
/// older CLI without `stop`, or a model that was never loaded).
pub fn stop_model(model: &str) {
    let _ = Command::new("ollama")
        .arg("stop")
        .arg(model)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
}

/// Probe whether an Ollama server is already answering at `base`.
/// Blocking; call only from a blocking context (not on the async runtime).
fn is_up(base: &str) -> bool {
    reqwest::blocking::Client::builder()
        .timeout(Duration::from_millis(800))
        .build()
        .ok()
        .and_then(|c| c.get(format!("{base}/api/tags")).send().ok())
        .map(|r| r.status().is_success())
        .unwrap_or(false)
}

/// Whether `base` points at this machine. We only ever start a server locally —
/// a remote `OLLAMA_HOST` is the user's to manage.
fn is_local(base: &str) -> bool {
    base.contains("localhost") || base.contains("127.0.0.1") || base.contains("[::1]")
}

/// What [`ensure_serving`] did, for a friendly startup message.
pub enum ServerStatus {
    /// A server was already running; we left it alone.
    AlreadyRunning,
    /// We launched `ollama serve` and waited for it to come up.
    Started,
}

/// Ensure an Ollama server is reachable at `base`, starting one if needed.
///
/// * If a server already answers, returns `(AlreadyRunning, guard)` with an
///   empty guard — we won't touch a server we didn't start.
/// * Otherwise, for a local host, spawns `ollama serve` (with its noisy logs
///   sent to /dev/null so they can't corrupt the TUI) and polls until it is
///   ready. The returned guard stops that process when dropped.
///
/// Blocking; run inside `spawn_blocking`, never on the async runtime (the
/// blocking HTTP probe would otherwise panic).
pub fn ensure_serving(base: &str) -> Result<(ServerStatus, ServerGuard), String> {
    if is_up(base) {
        return Ok((ServerStatus::AlreadyRunning, ServerGuard(None)));
    }
    if !is_local(base) {
        return Err(format!(
            "no Ollama server reachable at {base}, and it is not local — start it there first"
        ));
    }

    let mut child = Command::new("ollama")
        .arg("serve")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| {
            if e.kind() == std::io::ErrorKind::NotFound {
                "`ollama` is not installed or not on your PATH — install it from \
                 https://ollama.com/download"
                    .to_string()
            } else {
                format!("failed to start `ollama serve`: {e}")
            }
        })?;

    // Wait up to ~15s for the socket to start accepting requests.
    for _ in 0..60 {
        if is_up(base) {
            return Ok((ServerStatus::Started, ServerGuard(Some(child))));
        }
        // If the process already died (e.g. port held by something else), report it.
        if let Ok(Some(status)) = child.try_wait() {
            return Err(format!("`ollama serve` exited early ({status})"));
        }
        std::thread::sleep(Duration::from_millis(250));
    }
    let _ = child.kill();
    let _ = child.wait();
    Err("started `ollama serve` but it did not become ready in time".to_string())
}

// ---------------------------------------------------------------------------
// Async chat client
// ---------------------------------------------------------------------------

#[derive(Clone)]
pub struct OllamaClient {
    base: String,
    http: reqwest::Client,
}

#[derive(Deserialize)]
struct TagsResponse {
    models: Vec<TagModel>,
}
#[derive(Deserialize)]
struct TagModel {
    name: String,
}

#[derive(Deserialize)]
struct ChatChunk {
    #[serde(default)]
    message: Option<ChatMessage>,
    #[serde(default)]
    done: bool,
}
#[derive(Deserialize)]
struct ChatMessage {
    #[serde(default)]
    content: String,
}

impl OllamaClient {
    pub fn new(base: impl Into<String>) -> Self {
        let http = reqwest::Client::builder()
            .timeout(Duration::from_secs(300))
            .build()
            .expect("build reqwest client");
        OllamaClient { base: base.into(), http }
    }

    /// The server base URL (e.g. `http://localhost:11434`).
    pub fn base(&self) -> &str {
        &self.base
    }

    /// List locally available models (`GET /api/tags`).
    pub async fn list_models(&self) -> VdbResult<Vec<String>> {
        let url = format!("{}/api/tags", self.base);
        let resp = self.http.get(&url).send().await.map_err(err)?;
        let resp = resp.error_for_status().map_err(err)?;
        let tags: TagsResponse = resp.json().await.map_err(err)?;
        let mut names: Vec<String> = tags.models.into_iter().map(|m| m.name).collect();
        names.sort();
        Ok(names)
    }

    /// Stream a chat completion. Each content delta is delivered via `on_token`.
    /// Returns when the model signals `done`.
    ///
    /// `num_ctx` sets the model's context window for this request. Ollama
    /// otherwise defaults to a small window (~2–4k tokens) and *silently*
    /// truncates anything beyond it — which would quietly drop the retrieved
    /// RAG context. Pass a window large enough for the system context plus the
    /// conversation history.
    pub async fn chat_stream<F>(
        &self,
        model: &str,
        messages: &[ChatTurn],
        num_ctx: u32,
        mut on_token: F,
    ) -> VdbResult<()>
    where
        F: FnMut(String),
    {
        use futures_util::StreamExt;

        let url = format!("{}/api/chat", self.base);
        let body = serde_json::json!({
            "model": model,
            "messages": messages,
            "stream": true,
            "options": { "num_ctx": num_ctx },
        });
        let resp = self
            .http
            .post(&url)
            .json(&body)
            .send()
            .await
            .map_err(err)?
            .error_for_status()
            .map_err(err)?;

        // Ollama streams newline-delimited JSON objects.
        let mut stream = resp.bytes_stream();
        let mut buf: Vec<u8> = Vec::new();
        while let Some(chunk) = stream.next().await {
            let chunk = chunk.map_err(err)?;
            buf.extend_from_slice(&chunk);
            while let Some(pos) = buf.iter().position(|&b| b == b'\n') {
                // Parse the line in place (excluding the newline) — `from_slice`
                // produces an owned value, so no per-line `Vec` is allocated.
                if pos > 0 {
                    if let Ok(parsed) = serde_json::from_slice::<ChatChunk>(&buf[..pos]) {
                        if let Some(m) = parsed.message {
                            if !m.content.is_empty() {
                                on_token(m.content);
                            }
                        }
                        if parsed.done {
                            return Ok(());
                        }
                    }
                }
                buf.drain(..=pos);
            }
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Blocking embedder
// ---------------------------------------------------------------------------

/// Embeds text via Ollama's batch `/api/embed`. Implements [`Embedder`] so it
/// drops straight into `VectorDb`. The embedding model is **fixed** for the
/// lifetime of an index (see the dimension guard in `collection.rs`).
///
/// Two refinements that matter for retrieval quality and speed:
///
/// * **Batch endpoint** — a whole batch is embedded in one HTTP request rather
///   than one request per chunk, which is much faster and dramatically reduces
///   Ollama's request logging.
/// * **Task prefixes** — `nomic-embed-text` is trained with instruction
///   prefixes (`search_query:` for queries, `search_document:` for documents).
///   Using them noticeably improves recall. `VectorDb` calls `embed` for the
///   query and `embed_batch` for documents, so we apply the right prefix to
///   each. Models without this convention get no prefix.
pub struct OllamaEmbedder {
    base: String,
    model: String,
    dim: usize,
    query_prefix: String,
    doc_prefix: String,
    http: reqwest::blocking::Client,
}

#[derive(Deserialize)]
struct EmbedResponse {
    embeddings: Vec<Vec<f32>>,
}

impl OllamaEmbedder {
    /// Build the embedder and probe the model's output dimensionality with a
    /// throwaway request. MUST be called from a blocking context (e.g. inside
    /// `spawn_blocking`), never on the async runtime.
    pub fn new(base: impl Into<String>, model: impl Into<String>) -> VdbResult<Self> {
        let http = reqwest::blocking::Client::builder()
            .timeout(Duration::from_secs(300))
            .build()
            .map_err(err)?;
        let base = base.into();
        let model = model.into();
        let (query_prefix, doc_prefix) = if model.contains("nomic") {
            ("search_query: ".to_string(), "search_document: ".to_string())
        } else {
            (String::new(), String::new())
        };
        let mut e = OllamaEmbedder { base, model, dim: 0, query_prefix, doc_prefix, http };
        e.dim = e
            .embed_raw(&["dimension probe".to_string()])?
            .into_iter()
            .next()
            .map(|v| v.len())
            .unwrap_or(0);
        if e.dim == 0 {
            return Err(VdbError::Model("embedding model returned 0 dimensions".into()));
        }
        Ok(e)
    }

    pub fn model(&self) -> &str {
        &self.model
    }

    /// One request, many inputs.
    fn embed_raw(&self, inputs: &[String]) -> VdbResult<Vec<Vec<f32>>> {
        let url = format!("{}/api/embed", self.base);
        let body = serde_json::json!({ "model": self.model, "input": inputs });
        let resp = self
            .http
            .post(&url)
            .json(&body)
            .send()
            .map_err(err)?
            .error_for_status()
            .map_err(err)?;
        let parsed: EmbedResponse = resp.json().map_err(err)?;
        Ok(parsed.embeddings)
    }
}

impl Embedder for OllamaEmbedder {
    fn dim(&self) -> usize {
        self.dim
    }

    fn embed(&self, text: &str) -> VdbResult<Vec<f32>> {
        if text.trim().is_empty() {
            return Err(VdbError::EmptyInput);
        }
        let input = format!("{}{}", self.query_prefix, text);
        self.embed_raw(&[input])?
            .into_iter()
            .next()
            .ok_or_else(|| VdbError::Model("no embedding returned".into()))
    }

    /// Batched document embedding: one HTTP request for the whole batch.
    fn embed_batch(&self, texts: &[&str]) -> VdbResult<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let inputs: Vec<String> =
            texts.iter().map(|t| format!("{}{}", self.doc_prefix, t)).collect();
        let out = self.embed_raw(&inputs)?;
        if out.len() != texts.len() {
            return Err(VdbError::Model(format!(
                "expected {} embeddings, got {}",
                texts.len(),
                out.len()
            )));
        }
        Ok(out)
    }
}
