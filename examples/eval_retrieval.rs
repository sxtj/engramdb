//! Offline retrieval evaluation: compare dense-only vs hybrid fusion variants
//! on a small labeled corpus, reporting recall@k and MRR.
//!
//! Uses the deterministic `HashingEmbedder`, so it runs with no model or
//! network. Run with: `cargo run --example eval_retrieval`.
//!
//! This is a harness for tuning `HybridParams` — extend `CORPUS`/`QUERIES` with
//! your own documents and judgments to measure changes on data you care about.

use engramdb::retrieval::{FusionMethod, RerankMethod};
use engramdb::{HashingEmbedder, HybridParams, IndexKind, Metric, VectorDb};

/// (source id, text). Source id is what queries are judged against.
const CORPUS: &[(&str, &str)] = &[
    ("rust_ownership", "ownership and borrowing rules govern memory safety in rust"),
    ("rust_lifetimes", "lifetimes annotate how long references remain valid"),
    ("rust_traits", "traits define shared behavior implemented by many types"),
    ("pdfium_cfg", "set the ENGRAM_PDFIUM_PATH environment variable to locate libpdfium"),
    ("ocr_cfg", "ENGRAM_OCR controls the tesseract OCR fallback for scanned pdfs"),
    ("stats_clt", "the central limit theorem describes sampling distributions"),
    ("cooking", "knead the sourdough and let it proof overnight before baking"),
    ("async_rust", "futures are polled by an executor until they are ready"),
];

/// (query, relevant source ids).
const QUERIES: &[(&str, &[&str])] = &[
    ("how does memory safety work", &["rust_ownership", "rust_lifetimes"]),
    ("ENGRAM_PDFIUM_PATH", &["pdfium_cfg"]),
    ("tesseract scanned document", &["ocr_cfg"]),
    ("shared behavior across types", &["rust_traits"]),
    ("sampling distribution theorem", &["stats_clt"]),
    ("executor polling", &["async_rust"]),
];

const K: usize = 3;

fn build_db() -> VectorDb<HashingEmbedder> {
    let db = VectorDb::new(HashingEmbedder::new(512), Metric::Cosine, IndexKind::Flat);
    for (src, text) in CORPUS {
        db.add_text(text, src).unwrap();
    }
    db
}

/// recall@k and reciprocal rank for a single ranked result list.
fn score(results: &[String], relevant: &[&str]) -> (f32, f32) {
    let hit_positions: Vec<usize> = results
        .iter()
        .enumerate()
        .filter(|(_, s)| relevant.contains(&s.as_str()))
        .map(|(i, _)| i)
        .collect();
    let recall = hit_positions.len() as f32 / relevant.len() as f32;
    let rr = hit_positions.first().map_or(0.0, |&i| 1.0 / (i as f32 + 1.0));
    (recall, rr)
}

fn eval(name: &str, db: &VectorDb<HashingEmbedder>, run: impl Fn(&str) -> Vec<String>) {
    let (mut recall, mut mrr) = (0.0f32, 0.0f32);
    for (q, rel) in QUERIES {
        let results = run(q);
        let (r, rr) = score(&results, rel);
        recall += r;
        mrr += rr;
    }
    let n = QUERIES.len() as f32;
    println!("{name:<22}  recall@{K} = {:.3}   MRR = {:.3}", recall / n, mrr / n);
    let _ = db;
}

fn sources(hits: Vec<engramdb::SearchHit>) -> Vec<String> {
    hits.into_iter().map(|h| h.chunk.source).collect()
}

fn main() {
    let db = build_db();
    println!("corpus: {} docs, {} queries, k = {K}\n", CORPUS.len(), QUERIES.len());

    eval("dense-only", &db, |q| sources(db.search(q, K).unwrap()));

    let rrf = HybridParams {
        fusion: FusionMethod::Rrf,
        rerank: RerankMethod::None,
        ..Default::default()
    };
    eval("hybrid (rrf)", &db, |q| sources(db.search_hybrid(q, K, &rrf).unwrap()));

    let wsum = HybridParams {
        fusion: FusionMethod::WeightedSum,
        rerank: RerankMethod::None,
        ..Default::default()
    };
    eval("hybrid (weighted)", &db, |q| sources(db.search_hybrid(q, K, &wsum).unwrap()));

    let mmr = HybridParams {
        fusion: FusionMethod::Rrf,
        rerank: RerankMethod::Mmr { lambda: 0.7 },
        ..Default::default()
    };
    eval("hybrid (rrf+mmr)", &db, |q| sources(db.search_hybrid(q, K, &mmr).unwrap()));

    println!(
        "\nnote: HashingEmbedder is itself lexical, so dense already matches exact\n\
         terms here and the variants tie. Swap in a semantic embedder (the\n\
         `candle` SentenceTransformer or Ollama) to see hybrid/MMR pull ahead on\n\
         vocabulary-mismatch and rare-identifier queries."
    );
}
