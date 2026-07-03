//! End-to-end demo: ingest a few documents, then run a query.
//!
//! Run with:  cargo run --example ingest

use engramdb::{HashingEmbedder, IndexKind, Metric, VectorDb};

fn main() -> engramdb::Result<()> {
    let embedder = HashingEmbedder::new(384);
    let db = VectorDb::new(embedder, Metric::Cosine, IndexKind::Hnsw);

    // Ingest some text documents (chunked + embedded automatically).
    db.add_text(
        "Rust is a systems programming language focused on safety, \
         speed, and concurrency. Its ownership model guarantees memory \
         safety without a garbage collector.",
        "rust.txt",
    )?;
    db.add_text(
        "Photosynthesis is the process by which green plants convert \
         sunlight into chemical energy stored in glucose.",
        "biology.txt",
    )?;
    db.add_text(
        "HNSW is a graph-based algorithm for approximate nearest \
         neighbour search that scales to millions of vectors.",
        "ann.txt",
    )?;

    println!("indexed {} chunks\n", db.len());

    for query in ["memory safety without garbage collection", "how plants make energy"] {
        println!("query: {query:?}");
        for hit in db.search(query, 2)? {
            println!("  {:.3}  [{}]  {}", hit.score, hit.chunk.source, hit.chunk.text);
        }
        println!();
    }

    Ok(())
}
