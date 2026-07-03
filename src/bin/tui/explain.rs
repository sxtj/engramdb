//! Headless retrieval diagnostics: `engram query "<text>"`.
//!
//! Runs the *exact* retrieval path the Chat tab uses — same embedder, same
//! collection, same relevance floors — and prints a trace of what each arm
//! (dense/BM25) found, which candidates cleared their floor, and what finally
//! reached the model. It answers the recurring "why did this query retrieve
//! nothing?" question without opening the TUI, and doubles as a scriptable /
//! CI-snapshot-able probe (`--json`). Only `--answer` needs a chat model; the
//! trace itself needs just the embedding model.

use crate::app;
use crate::collection;
use crate::ollama::{self, ChatTurn, OllamaClient, OllamaEmbedder};
use std::error::Error;
use engramdb::{Embedder, HybridExplain, HybridParams};

/// Parsed `engram query …` invocation.
pub struct Args {
    pub query: String,
    pub json: bool,
    pub answer: bool,
    pub k: Option<usize>,
}

/// Parse argv into [`Args`], or `None` when this isn't a headless invocation
/// (so `main` falls through to the TUI). Exits with a usage message if the
/// subcommand is present but the query is empty.
pub fn parse() -> Option<Args> {
    let mut it = std::env::args().skip(1);
    match it.next()?.as_str() {
        "query" | "explain" => {}
        _ => return None,
    }
    let (mut query_parts, mut json, mut answer, mut k) = (Vec::new(), false, false, None);
    while let Some(a) = it.next() {
        match a.as_str() {
            "--json" => json = true,
            "--answer" => answer = true,
            "-k" | "--top-k" => k = it.next().and_then(|v| v.parse().ok()),
            _ => query_parts.push(a),
        }
    }
    let query = query_parts.join(" ");
    if query.trim().is_empty() {
        eprintln!("usage: engram query \"<text>\" [--json] [--answer] [-k N]");
        std::process::exit(2);
    }
    Some(Args { query, json, answer, k })
}

/// Run the headless trace and exit. Owns its own Ollama server lifecycle so the
/// output on stdout stays clean (all status goes to stderr).
pub async fn run(
    base: String,
    embed_model: String,
    chat_model: String,
    collection: String,
    args: Args,
) -> Result<(), Box<dyn Error>> {
    // Bring up (or reuse) the server; status to stderr so stdout is just the trace.
    let (status, server) = {
        let probe = base.clone();
        tokio::task::spawn_blocking(move || ollama::ensure_serving(&probe))
            .await?
            .map_err(|e| -> Box<dyn Error> { e.into() })?
    };
    match status {
        ollama::ServerStatus::AlreadyRunning => eprintln!("using Ollama at {base}"),
        ollama::ServerStatus::Started => eprintln!("started `ollama serve` at {base}"),
    }

    // Build the embedder and load the collection (blocking HTTP + disk).
    let (vdb, dim) = {
        let (base, em, coll) = (base.clone(), embed_model.clone(), collection.clone());
        tokio::task::spawn_blocking(move || -> Result<_, engramdb::VdbError> {
            let embedder = OllamaEmbedder::new(base, em)?;
            let dim = embedder.dim();
            let (db, _loaded) = collection::load_or_new(embedder, &coll)?;
            Ok((db, dim))
        })
        .await??
    };
    eprintln!("collection '{collection}': {} chunks, embed dim {dim}", vdb.len());

    let params = app::base_hybrid_params();
    let k = args.k.unwrap_or_else(|| app::top_k_for_model(&chat_model));

    // Embedding + search is blocking; keep it off the async runtime.
    let ex = {
        let (vdb, query, params) = (vdb, args.query.clone(), params);
        tokio::task::spawn_blocking(move || vdb.explain_hybrid(&query, k, &params)).await??
    };

    // Which system prompt this query would produce, and how big it is.
    let (variant, system) = if ex.fused.is_empty() {
        ("no_context", app::no_context_prompt())
    } else {
        ("grounded", app::build_context(&ex.fused))
    };

    // Optionally ask the chat model, reusing the exact prompt the TUI would send.
    let answer = if args.answer {
        let ollama = OllamaClient::new(base.clone());
        let msgs = vec![ChatTurn::system(system.clone()), ChatTurn::user(args.query.clone())];
        let num_ctx = app::num_ctx_for_model(&chat_model);
        Some(generate(&ollama, &chat_model, &msgs, num_ctx, args.json).await)
    } else {
        None
    };

    if args.json {
        print_json(&args.query, &params, k, variant, &system, &ex, answer);
    } else {
        print_human(&args.query, &params, k, variant, &system, &ex);
        if let Some(res) = answer {
            match res {
                Ok(_) => println!(), // stream already printed to stdout
                Err(e) => eprintln!("\n--answer failed: {e} (is '{chat_model}' pulled?)"),
            }
        }
    }

    // Free the embedding model; the chat model too if we loaded it. Stop the
    // server only if we started it.
    ollama::stop_model(&embed_model);
    if args.answer && chat_model != embed_model {
        ollama::stop_model(&chat_model);
    }
    if server.owns() {
        drop(server);
    }
    Ok(())
}

/// Stream a completion. In JSON mode it's collected and returned; in human mode
/// it's streamed straight to stdout (and also returned).
async fn generate(
    ollama: &OllamaClient,
    model: &str,
    msgs: &[ChatTurn],
    num_ctx: u32,
    quiet: bool,
) -> Result<String, Box<dyn Error>> {
    if !quiet {
        println!("\nanswer:");
    }
    let mut out = String::new();
    ollama
        .chat_stream(model, msgs, num_ctx, |t| {
            if !quiet {
                print!("{t}");
                use std::io::Write;
                let _ = std::io::stdout().flush();
            }
            out.push_str(&t);
        })
        .await?;
    Ok(out)
}

fn mark(kept: bool) -> char {
    if kept {
        '✓'
    } else {
        '·'
    }
}

fn print_human(
    query: &str,
    params: &HybridParams,
    k: usize,
    variant: &str,
    system: &str,
    ex: &HybridExplain,
) {
    let gate = if params.require_dense_support { "on" } else { "off" };
    println!("query: {query:?}");
    println!(
        "floors: dense≥{}  sparse≥{}   sparse_weight={}  dense_gate={gate}   k={k}",
        params.min_dense_score, params.min_sparse_score, params.weight_sparse
    );

    // Mark by whether a candidate actually reached the model's context, not just
    // whether it cleared its floor — so dense-gating and top-k truncation show.
    let used: std::collections::HashSet<u64> = ex.fused.iter().map(|h| h.hit.id).collect();
    let arm = |name: &str, hits: &[engramdb::ArmHit]| {
        println!("\n{name} — {} candidate(s)  (✓ used · dropped):", hits.len());
        if hits.is_empty() {
            println!("  (none)");
        }
        for h in hits {
            println!(
                "  {} {:>8.3}  {:<16} {}",
                mark(used.contains(&h.id)),
                h.score,
                truncate(&h.source, 16),
                h.snippet
            );
        }
    };
    arm("dense (vector)", &ex.dense);
    arm("sparse (BM25) ", &ex.sparse);

    println!(
        "\nfused → {} chunk(s) · prompt: {variant} · context: {} chars",
        ex.fused.len(),
        system.len()
    );
    for (i, h) in ex.fused.iter().enumerate() {
        println!(
            "  [{}] {:>6.3} ({}) {}",
            i + 1,
            h.hit.score,
            h.hit.chunk.source,
            truncate(h.hit.chunk.text.trim(), 80)
        );
    }
    if ex.fused.is_empty() {
        println!("  (nothing cleared the floors — the model answers from general knowledge)");
    }
}

fn print_json(
    query: &str,
    params: &HybridParams,
    k: usize,
    variant: &str,
    system: &str,
    ex: &HybridExplain,
    answer: Option<Result<String, Box<dyn Error>>>,
) {
    let used: std::collections::HashSet<u64> = ex.fused.iter().map(|h| h.hit.id).collect();
    let arm = |hits: &[engramdb::ArmHit]| {
        hits.iter()
            .map(|h| {
                serde_json::json!({
                    "id": h.id,
                    "score": h.score,
                    "kept": h.kept,           // cleared this arm's floor
                    "used": used.contains(&h.id), // reached the model's context
                    "source": h.source,
                    "snippet": h.snippet,
                })
            })
            .collect::<Vec<_>>()
    };
    let fused = ex
        .fused
        .iter()
        .map(|h| {
            serde_json::json!({
                "source": h.hit.chunk.source,
                "fused_score": h.hit.score,
                "dense_rank": h.dense_rank,
                "sparse_rank": h.sparse_rank,
                "snippet": truncate(h.hit.chunk.text.trim(), 80),
            })
        })
        .collect::<Vec<_>>();
    let answer = answer.map(|r| match r {
        Ok(a) => serde_json::json!({ "ok": true, "text": a }),
        Err(e) => serde_json::json!({ "ok": false, "error": e.to_string() }),
    });
    let out = serde_json::json!({
        "query": query,
        "floors": { "dense": params.min_dense_score, "sparse": params.min_sparse_score },
        "sparse_weight": params.weight_sparse,
        "dense_gated": params.require_dense_support,
        "k": k,
        "dense": arm(&ex.dense),
        "sparse": arm(&ex.sparse),
        "fused": fused,
        "prompt_variant": variant,
        "context_chars": system.len(),
        "answer": answer,
    });
    println!("{}", serde_json::to_string_pretty(&out).unwrap_or_default());
}

/// Truncate to `max` chars (by character, not byte), appending `…` when cut.
fn truncate(s: &str, max: usize) -> String {
    if s.chars().count() > max {
        let head: String = s.chars().take(max).collect();
        format!("{head}…")
    } else {
        s.to_string()
    }
}
