//! Real semantic search with a transformer embedder.
//!
//! Downloads `sentence-transformers/all-MiniLM-L6-v2` (cached after first run),
//! embeds a few documents, and runs a query whose wording does NOT overlap the
//! documents lexically — so only a semantic model can rank them correctly.
//!
//! Run with:  cargo run --release --features candle --example semantic

#[cfg(not(feature = "candle"))]
fn main() {
    eprintln!("rebuild with `--features candle` to run this example");
}

#[cfg(feature = "candle")]
fn main() -> engramdb::Result<()> {
    use engramdb::{IndexKind, Metric, SentenceTransformer, VectorDb};

    println!("loading model (first run downloads ~90MB)…");
    let embedder = SentenceTransformer::new()?;
    let db = VectorDb::new(embedder, Metric::Cosine, IndexKind::Hnsw);

    db.add_text("A dog is chasing a ball across the park.", "doc1")?;
    db.add_text("The central bank raised interest rates again.", "doc2")?;
    db.add_text("She baked a loaf of sourdough bread this morning.", "doc3")?;

    // No shared keywords with doc1 — needs semantics to match.
    let query = "a puppy plays fetch outdoors";
    println!("\nquery: {query:?}");
    for hit in db.search(query, 3)? {
        println!("  {:.3}  [{}]  {}", hit.score, hit.chunk.source, hit.chunk.text);
    }
    Ok(())
}
