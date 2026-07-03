//! CSV / TSV chunking.
//!
//! Each row is rendered as `header: value` pairs (one record per logical unit)
//! so that a retrieved chunk is a self-describing record rather than a bare
//! comma-separated line. Records are then packed into chunks.

use super::text::{RecursiveSplitter, SplitConfig};
use super::Chunk;
use crate::error::Result;

pub fn chunk_csv(raw: &[u8], source: &str, base: &SplitConfig) -> Result<Vec<Chunk>> {
    let mut rdr = csv::ReaderBuilder::new()
        .flexible(true)
        .has_headers(true)
        .from_reader(raw);

    let headers: Vec<String> = rdr
        .headers()
        .map(|h| h.iter().map(|s| s.to_string()).collect())
        .unwrap_or_default();

    let mut records_text = String::new();
    for record in rdr.records() {
        let record = match record {
            Ok(r) => r,
            Err(_) => continue,
        };
        for (i, field) in record.iter().enumerate() {
            let key = headers.get(i).map(|s| s.as_str()).unwrap_or("col");
            records_text.push_str(key);
            records_text.push_str(": ");
            records_text.push_str(field);
            records_text.push('\n');
        }
        // Blank line separates records -> the splitter treats each as a unit.
        records_text.push('\n');
    }

    let mut chunks = RecursiveSplitter::new(base.clone()).split(&records_text, source);
    for c in &mut chunks {
        c.metadata.insert("kind".into(), "csv".into());
    }
    Ok(chunks)
}
