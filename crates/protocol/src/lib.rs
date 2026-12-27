//! Wire contract for whole-job inference. No engine or accelerator dependencies.

use serde::{Deserialize, Serialize};
use std::io::{self, BufReader, Read, Seek};
use uuid::Uuid;

pub const VERSION: &str = "1";
pub const VERSION_HEADER: &str = "x-mage-protocol-version";
pub const SHA256_HEADER: &str = "x-mage-sha256";
pub const PNG: &str = "image/png";
pub const MAX_PROMPT_BYTES: usize = 8 * 1024;
pub const MAX_PNG_BYTES: u64 = 16 * 1024 * 1024;
pub use uuid::Uuid as Id;

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Preset {
    Draft,
    Full,
}

impl Preset {
    pub const fn parameters(self, seed: u64) -> Parameters {
        let (side, steps) = match self {
            Self::Draft => (384, 4),
            Self::Full => (512, 12),
        };
        Parameters {
            width: side,
            height: side,
            steps,
            seed,
        }
    }
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct Parameters {
    pub width: u32,
    pub height: u32,
    pub steps: u32,
    pub seed: u64,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Submission {
    pub request_id: Uuid,
    pub model: String,
    pub prompt: String,
    pub seed: u64,
    pub preset: Preset,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Accepted {
    pub job_id: Uuid,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Capabilities {
    pub version: String,
    pub models: Vec<Model>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Model {
    pub id: String,
    pub worker_revision: String,
    pub weights_identity: String,
    pub presets: Vec<Preset>,
    pub ready: bool,
    pub not_ready: Option<String>,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum State {
    Queued,
    Running,
    Succeeded,
    Failed,
    Cancelled,
}

impl State {
    pub fn terminal(self) -> bool {
        matches!(self, Self::Succeeded | Self::Failed | Self::Cancelled)
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Job {
    pub job_id: Uuid,
    pub state: State,
    pub model: String,
    pub parameters: Parameters,
    pub worker_revision: Option<String>,
    pub weights_identity: Option<String>,
    pub vram_budget_gib: Option<u64>,
    pub progress: Option<Progress>,
    pub failure: Option<Failure>,
    pub result: Option<Asset>,
    pub cancel_requested: bool,
    pub timings: Timings,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct Timings {
    pub queue_ms: Option<u64>,
    pub worker_startup_ms: Option<u64>,
    pub worker_ms: Option<u64>,
    pub generation_ms: Option<u64>,
    /// Peak whole-device usage sampled by the server, not per-process attribution.
    pub peak_device_vram_bytes: Option<u64>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Progress {
    pub stage: String,
    pub done: u32,
    pub total: u32,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Asset {
    pub media_type: String,
    pub byte_length: u64,
    pub sha256: String,
    pub expires_unix_ms: u64,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Failure {
    pub code: String,
    pub message: String,
}

/// Fully decode a bounded, single-image PNG with the expected job dimensions.
pub fn validate_png(reader: impl io::BufRead + Seek, parameters: Parameters) -> io::Result<()> {
    let mut decoder = png::Decoder::new(reader);
    decoder.set_limits(png::Limits {
        bytes: MAX_PNG_BYTES as usize,
    });
    let mut reader = decoder.read_info().map_err(io::Error::other)?;
    let info = reader.info();
    if (info.width, info.height) != (parameters.width, parameters.height)
        || !matches!(info.width, 384 | 512)
        || info.height != info.width
        || info.animation_control.is_some()
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "unexpected PNG dimensions or animation",
        ));
    }
    let mut pixels = vec![
        0;
        reader
            .output_buffer_size()
            .ok_or_else(|| io::Error::other("PNG too large"))?
    ];
    reader.next_frame(&mut pixels).map_err(io::Error::other)?;
    reader.finish().map_err(io::Error::other)
}

pub fn inspect_png(
    mut file: impl Read + Seek,
    parameters: Parameters,
) -> io::Result<(u64, String)> {
    use sha2::{Digest, Sha256};
    let mut hash = Sha256::new();
    let bytes = io::copy(&mut (&mut file).take(MAX_PNG_BYTES + 1), &mut hash)?;
    if bytes == 0 || bytes > MAX_PNG_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid PNG size",
        ));
    }
    file.rewind()?;
    validate_png(BufReader::new(file), parameters)?;
    Ok((bytes, format!("{:x}", hash.finalize())))
}
