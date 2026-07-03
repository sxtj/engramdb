use thiserror::Error;

#[derive(Error, Debug)]
pub enum VdbError {
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),

    #[error("serialization error: {0}")]
    Serialize(#[from] bincode::Error),

    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("dimension mismatch: expected {expected}, got {got}")]
    DimensionMismatch { expected: usize, got: usize },

    #[error("unsupported document type: {0}")]
    UnsupportedFormat(String),

    #[error("empty input")]
    EmptyInput,

    #[error("parse error: {0}")]
    Parse(String),

    #[error("embedding model error: {0}")]
    Model(String),
}

pub type Result<T> = std::result::Result<T, VdbError>;
