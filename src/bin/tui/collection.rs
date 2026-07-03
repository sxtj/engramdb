//! Collection persistence.
//!
//! A collection is a `VectorDb` plus a manifest. The on-disk file name is
//! **namespaced by the embedding model**, so an index built with one embedder
//! can never be loaded against another (different vector space / dimensionality)
//! — the single biggest footgun with vector stores. The manifest additionally
//! records the model and dimension for a belt-and-braces check on load.
//!
//! Storage format: bincode for the index + chunks (one file), a small JSON
//! sidecar manifest. Loads the whole index into RAM (fine up to ~millions of
//! chunks; see the notes in the README for larger corpora).

use super::ollama::OllamaEmbedder;
use directories::ProjectDirs;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use engramdb::{
    DbOptions, Embedder, IndexKind, Metric, Quantization, Result as VdbResult, VdbError, VectorDb,
};

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Manifest {
    pub embed_model: String,
    pub dim: usize,
    pub chunks: usize,
    pub updated_unix: u64,
}

/// Directory where collections live (`~/.local/share/engram` or OS equivalent).
pub fn data_dir() -> PathBuf {
    ProjectDirs::from("dev", "engramdb", "engram")
        .map(|p| p.data_dir().to_path_buf())
        .unwrap_or_else(|| PathBuf::from(".engram"))
}

fn sanitize(s: &str) -> String {
    s.chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '.' { c } else { '_' })
        .collect()
}

/// Paths for a named collection under a given embedding model.
pub fn paths(name: &str, embed_model: &str) -> (PathBuf, PathBuf) {
    let dir = data_dir();
    let stem = format!("{}__{}", sanitize(name), sanitize(embed_model));
    (dir.join(format!("{stem}.vdb")), dir.join(format!("{stem}.json")))
}

/// Canonical (filesystem-safe) form of a collection name. Two names that
/// sanitize to the same string address the same collection on disk.
pub fn canonical_name(name: &str) -> String {
    sanitize(name)
}

/// A collection available on disk for the current embedding model.
#[derive(Clone, Debug)]
pub struct CollectionInfo {
    pub name: String,
    pub chunks: usize,
    pub updated_unix: u64,
}

/// List collections available for `embed_model`, most-recently-updated first.
/// Reads the JSON manifests in the data dir; files for other embedding models
/// are ignored (they can't be loaded against this one anyway).
pub fn list(embed_model: &str) -> Vec<CollectionInfo> {
    let suffix = format!("__{}.json", sanitize(embed_model));
    let mut out = Vec::new();
    if let Ok(entries) = std::fs::read_dir(data_dir()) {
        for e in entries.flatten() {
            let fname = e.file_name();
            let Some(fname) = fname.to_str() else { continue };
            let Some(name) = fname.strip_suffix(&suffix) else { continue };
            if let Ok(m) = read_manifest(&e.path()) {
                out.push(CollectionInfo {
                    name: name.to_string(),
                    chunks: m.chunks,
                    updated_unix: m.updated_unix,
                });
            }
        }
    }
    out.sort_by(|a, b| b.updated_unix.cmp(&a.updated_unix).then_with(|| a.name.cmp(&b.name)));
    out
}

/// Delete a collection's files (index + manifest). Returns whether anything was
/// removed.
pub fn delete(name: &str, embed_model: &str) -> bool {
    let (vdb_path, manifest_path) = paths(name, embed_model);
    let removed_index = std::fs::remove_file(&vdb_path).is_ok();
    let removed_manifest = std::fs::remove_file(&manifest_path).is_ok();
    removed_index || removed_manifest
}

/// Load an existing collection for this embedding model, or create an empty one.
/// Returns the db and whether it was loaded from disk.
pub fn load_or_new(
    embedder: OllamaEmbedder,
    name: &str,
) -> VdbResult<(VectorDb<OllamaEmbedder>, bool)> {
    let model = embedder.model().to_string();
    let (vdb_path, manifest_path) = paths(name, &model);

    if vdb_path.exists() {
        // Verify the manifest matches before trusting the index file.
        if let Ok(m) = read_manifest(&manifest_path) {
            if m.embed_model != model || m.dim != embedder.dim() {
                return Err(VdbError::Model(format!(
                    "collection '{name}' was built with model '{}' (dim {}), \
                     but current model is '{}' (dim {}) — refusing to load",
                    m.embed_model,
                    m.dim,
                    model,
                    embedder.dim()
                )));
            }
        }
        match VectorDb::load(embedder, &vdb_path) {
            Ok(db) => return Ok((db, true)),
            Err(e) => {
                // Re-create the embedder is impossible (moved); surface the error.
                return Err(VdbError::Model(format!(
                    "failed to load collection '{name}': {e} (starting fresh would overwrite it)"
                )));
            }
        }
    }

    // Fresh collection: HNSW + int8 quantization by default (memory-friendly).
    let db = VectorDb::with_options(
        embedder,
        DbOptions {
            metric: Metric::Cosine,
            index: IndexKind::Hnsw,
            quantization: Quantization::Int8,
            ..Default::default()
        },
    );
    Ok((db, false))
}

/// Persist the collection and write its manifest atomically-ish.
pub fn save(db: &VectorDb<OllamaEmbedder>, name: &str, embed_model: &str) -> VdbResult<()> {
    let (vdb_path, manifest_path) = paths(name, embed_model);
    if let Some(parent) = vdb_path.parent() {
        std::fs::create_dir_all(parent)?;
    }

    // Write to a temp file then rename, so a crash mid-write can't corrupt the
    // existing collection.
    let tmp = vdb_path.with_extension("vdb.tmp");
    db.save(&tmp)?;
    std::fs::rename(&tmp, &vdb_path)?;

    let manifest = Manifest {
        embed_model: embed_model.to_string(),
        dim: db.dim(),
        chunks: db.len(),
        updated_unix: std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0),
    };
    // Same temp-file + rename dance as the index: a torn manifest would fail to
    // parse, and `list()` silently hides collections whose manifest won't read.
    let json = serde_json::to_vec_pretty(&manifest)?;
    let tmp = manifest_path.with_extension("json.tmp");
    std::fs::write(&tmp, json)?;
    std::fs::rename(&tmp, &manifest_path)?;
    Ok(())
}

fn read_manifest(path: &Path) -> VdbResult<Manifest> {
    let bytes = std::fs::read(path)?;
    Ok(serde_json::from_slice(&bytes)?)
}
