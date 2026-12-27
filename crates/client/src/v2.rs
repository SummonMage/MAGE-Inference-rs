//! Operation transport. Frames are a length-prefixed JSON manifest followed
//! by the corresponding raw file bodies, in manifest order.
use super::*;
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicBool, Ordering};

pub const VERSION: &str = "2";
pub const MEDIA: &str = "application/vnd.mage.files";
pub const MAX_FRAME: usize = 128 * 1024 * 1024;
const MAX_META: usize = 1024 * 1024;
const MAX_FILES: usize = 1024;

#[derive(Serialize, Deserialize)]
struct Manifest<T> {
    metadata: T,
    lengths: Vec<(String, usize)>,
}

pub fn encode<T: Serialize>(metadata: T, files: &Files) -> Result<Vec<u8>, String> {
    if files.len() > MAX_FILES {
        return Err("too many files".into());
    }
    let lengths = files.iter().map(|(k, v)| (k.clone(), v.len())).collect();
    let header = serde_json::to_vec(&Manifest { metadata, lengths }).map_err(|e| e.to_string())?;
    if header.len() > MAX_META {
        return Err("operation metadata too large".into());
    }
    let size = files
        .values()
        .try_fold(4 + header.len(), |n, v| n.checked_add(v.len()))
        .filter(|n| *n <= MAX_FRAME)
        .ok_or("operation frame too large")?;
    let mut out = Vec::with_capacity(size);
    out.extend_from_slice(&(header.len() as u32).to_be_bytes());
    out.extend_from_slice(&header);
    for data in files.values() {
        out.extend_from_slice(data);
    }
    Ok(out)
}

pub fn decode<T: DeserializeOwned>(frame: &[u8]) -> Result<(T, Files), String> {
    let invalid = "invalid operation frame";
    let (n, rest) = frame.split_first_chunk::<4>().ok_or(invalid)?;
    let n = u32::from_be_bytes(*n) as usize;
    if frame.len() > MAX_FRAME || n > MAX_META {
        return Err(invalid.into());
    }
    let (header, mut body) = rest.split_at_checked(n).ok_or(invalid)?;
    let manifest: Manifest<T> = serde_json::from_slice(header).map_err(|_| invalid)?;
    if manifest.lengths.len() > MAX_FILES {
        return Err(invalid.into());
    }
    let mut files = Files::new();
    for (name, len) in manifest.lengths {
        let (file, tail) = body.split_at_checked(len).ok_or(invalid)?;
        if files.insert(name, file.to_vec()).is_some() {
            return Err(invalid.into());
        }
        body = tail;
    }
    if !body.is_empty() {
        return Err(invalid.into());
    }
    Ok((manifest.metadata, files))
}

pub type Metadata = (Id, String, serde_json::Value);

#[derive(Serialize, Deserialize)]
pub struct Status {
    pub state: State,
    pub progress: Option<String>,
    pub failure: Option<Failure>,
    pub result: Option<Asset>,
}

async fn bounded(mut response: Response, limit: usize) -> Result<Vec<u8>, String> {
    if response.content_length().is_some_and(|n| n > limit as u64) {
        return Err("response too large".into());
    }
    let mut data = Vec::new();
    while let Some(chunk) = response.chunk().await.map_err(|e| e.to_string())? {
        if chunk.len() > limit - data.len() {
            return Err("response too large".into());
        }
        data.extend_from_slice(&chunk);
    }
    Ok(data)
}

async fn checked(request: reqwest::RequestBuilder) -> Result<Response, String> {
    let response = request.send().await.map_err(|e| e.to_string())?;
    if response
        .headers()
        .get(VERSION_HEADER)
        .is_none_or(|v| v != VERSION)
    {
        return Err("expected MAGE inference protocol v2".into());
    }
    let status = response.status();
    if !status.is_success() {
        let bytes = bounded(response, MAX_META).await?;
        return Err(serde_json::from_slice::<Failure>(&bytes)
            .map(|e| e.message)
            .unwrap_or_else(|_| status.to_string()));
    }
    Ok(response)
}

async fn json<T: DeserializeOwned>(request: reqwest::RequestBuilder) -> Result<T, String> {
    let data = bounded(checked(request).await?, MAX_META).await?;
    serde_json::from_slice(&data).map_err(|e| e.to_string())
}

impl Client {
    pub async fn operations(&self) -> Result<Vec<String>, String> {
        json(self.versioned(Method::GET, "v2/operations", VERSION)).await
    }

    pub async fn run_operation(
        &self,
        job: Job,
        cancel: &AtomicBool,
        status: &dyn Fn(String),
    ) -> Result<Files, String> {
        if cancel.load(Ordering::Relaxed) {
            return Err("cancelled".into());
        }
        let frame = encode((Id::new_v4(), job.operation, job.params), &job.inputs)?;
        drop(job.inputs);
        let accepted: Accepted = json(
            self.versioned(Method::POST, "v2/jobs", VERSION)
                .header(reqwest::header::CONTENT_TYPE, MEDIA)
                .body(frame),
        )
        .await?;
        let path = format!("v2/jobs/{}", accepted.job_id);
        let mut previous = None;
        let asset = loop {
            if cancel.load(Ordering::Relaxed) {
                checked(self.versioned(Method::POST, &format!("{path}/cancel"), VERSION)).await?;
                return Err("cancelled".into());
            }
            let current: Status = json(self.versioned(Method::GET, &path, VERSION)).await?;
            if let Some(message) = current.progress {
                if previous.as_ref() != Some(&message) {
                    status(message.clone());
                    previous = Some(message);
                }
            }
            match current.state {
                State::Succeeded => break current.result.ok_or("missing operation result")?,
                State::Failed => {
                    return Err(current
                        .failure
                        .map(|e| e.message)
                        .unwrap_or_else(|| "operation failed".into()));
                }
                State::Cancelled => return Err("cancelled".into()),
                _ => tokio::time::sleep(Duration::from_millis(150)).await,
            }
        };
        if asset.byte_length > MAX_FRAME as u64 || asset.media_type != MEDIA {
            return Err("invalid operation result metadata".into());
        }
        let response =
            checked(self.versioned(Method::GET, &format!("{path}/result"), VERSION)).await?;
        let data = bounded(response, asset.byte_length as usize).await?;
        if data.len() as u64 != asset.byte_length
            || format!("{:x}", Sha256::digest(&data)) != asset.sha256
        {
            return Err("wrong result length or checksum".into());
        }
        decode::<()>(&data).map(|(_, files)| files)
    }
}

#[test]
fn binary_frame_is_exact_and_bounded() {
    let files = Files::from([("raw".into(), vec![0, 255, 128]), ("empty".into(), vec![])]);
    let mut frame = encode((), &files).unwrap();
    assert_eq!(decode::<()>(&frame).unwrap().1, files);
    assert!(decode::<()>(&frame[..frame.len() - 1]).is_err());
    frame.push(42);
    assert!(decode::<()>(&frame).is_err());
    assert!(decode::<()>(&u32::MAX.to_be_bytes()).is_err());
}
