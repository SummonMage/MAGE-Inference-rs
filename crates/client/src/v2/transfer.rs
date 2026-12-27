use super::*;

#[derive(Deserialize)]
struct Upload {
    offset: usize,
}

const CHUNK: usize = 8 * 1024 * 1024;

impl Client {
    /// Reuse the request ID and identical inputs after an interrupted submission.
    pub async fn submit_operation(&self, job: &Job, request_id: Id) -> Result<Accepted, String> {
        let frame = encode((request_id, &job.operation, &job.params), &job.inputs)?;
        let digest = format!("{:x}", Sha256::digest(&frame));
        let request = if frame.len() <= CHUNK {
            self.versioned(Method::POST, "v2/jobs", VERSION)
                .header(reqwest::header::CONTENT_TYPE, MEDIA)
                .body(frame)
        } else {
            let path = format!("v2/uploads/{request_id}");
            // Replay the first chunk to probe the durable offset and bind
            // that offset to this exact frame after a lost response.
            let mut start = 0;
            while start < frame.len() {
                let end = (start + CHUNK).min(frame.len());
                let upload: Upload = json(self.versioned(Method::PUT, &path, VERSION)
                    .header(SHA256_HEADER, &digest)
                    .header(reqwest::header::CONTENT_RANGE,
                        format!("bytes {start}-{}/{}", end - 1, frame.len()))
                    .body(frame[start..end].to_vec())).await?;
                if !(end..=frame.len()).contains(&upload.offset) {
                    return Err("invalid upload offset".into());
                }
                start = upload.offset;
            }
            self.versioned(Method::POST, &format!("{path}/submit"), VERSION)
        };
        json(request.header("idempotency-key", request_id.to_string())
            .header(SHA256_HEADER, digest)).await
    }

    pub async fn operation_status(&self, id: Id) -> Result<Status, String> {
        let status: Status = json(self.versioned(Method::GET, &format!("v2/jobs/{id}"), VERSION)).await?;
        if status.job_id != id {
            return Err("mismatched operation job ID".into());
        }
        Ok(status)
    }

    pub async fn cancel_operation(&self, id: Id) -> Result<(), String> {
        checked(self.versioned(Method::POST, &format!("v2/jobs/{id}/cancel"), VERSION)).await?;
        Ok(())
    }

    pub async fn download_operation(&self, id: Id, asset: &Asset) -> Result<Files, String> {
        if asset.byte_length > MAX_FRAME as u64 || asset.media_type != MEDIA {
            return Err("invalid operation result metadata".into());
        }
        let path = format!("v2/jobs/{id}/result");
        let total = asset.byte_length as usize;
        let mut data = Vec::new();
        for attempt in 0..4 {
            let mut request = self.versioned(Method::GET, &path, VERSION);
            if !data.is_empty() {
                request = request.header(reqwest::header::RANGE, format!("bytes={}-", data.len()));
            }
            let mut response = match checked(request).await {
                Err(e) if retryable(&e) && attempt < 3 => {
                    tokio::time::sleep(Duration::from_millis(250 << attempt)).await;
                    continue;
                }
                result => result?,
            };
            if response.status() == StatusCode::PARTIAL_CONTENT {
                let range = format!("bytes {}-{}/{total}", data.len(), total.saturating_sub(1));
                if response.headers().get(reqwest::header::CONTENT_RANGE).and_then(|h| h.to_str().ok()) != Some(&range) {
                    return Err("invalid operation byte range".into());
                }
            } else {
                data.clear();
            }
            while let Ok(Some(chunk)) = response.chunk().await {
                if chunk.len() > total - data.len() {
                    return Err("oversized operation result".into());
                }
                data.extend_from_slice(&chunk);
            }
            if data.len() == total {
                if format!("{:x}", Sha256::digest(&data)) != asset.sha256 {
                    return Err("wrong result checksum".into());
                }
                return decode::<()>(&data).map(|(_, files)| files);
            }
        }
        Err("transient: incomplete operation result".into())
    }
}
