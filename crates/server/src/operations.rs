use super::*;
use mage_inference::runtime::{Host, Job as Operation};
use std::sync::atomic::{AtomicBool, Ordering};

pub(super) fn host(config: &Config) -> Option<Arc<Host>> {
    let gib = match std::env::var("MAGE_VRAM_GIB") {
        Ok(value) => value
            .parse()
            .map_err(|_| "invalid MAGE_VRAM_GIB".to_owned()),
        Err(std::env::VarError::NotPresent) => match &config.ideogram {
            Some(worker) => worker
                .budget()
                .map_err(str::to_owned)
                .and_then(|n| u32::try_from(n).map_err(|_| "invalid VRAM budget".into())),
            None => Ok(4),
        },
        Err(_) => Err("invalid MAGE_VRAM_GIB".to_owned()),
    };
    match gib.and_then(Host::from_env) {
        Ok(host) => Some(Arc::new(host)),
        Err(err) => {
            eprintln!("operation host unavailable: {err}");
            None
        }
    }
}

pub(super) async fn list(AppState(s): AppState<Arc<Service>>) -> Json<Vec<String>> {
    Json(s.host.as_ref().map(|h| h.operations()).unwrap_or_default())
}

pub(super) async fn submit(
    AppState(s): AppState<Arc<Service>>,
    Extension(owner): Extension<Owner>,
    headers: axum::http::HeaderMap,
    payload: Result<axum::body::Bytes, axum::extract::rejection::BytesRejection>,
) -> Result<(StatusCode, Json<Accepted>), ApiError> {
    if headers
        .get(header::CONTENT_TYPE)
        .is_none_or(|v| v != v2::MEDIA)
    {
        return Err(error(
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "invalid_media",
            "expected operation frame",
        ));
    }
    let body =
        payload.map_err(|e| error(e.status(), "invalid_submission", "invalid operation upload"))?;
    let wake = s.clone();
    let admitted =
        tokio::task::spawn_blocking(move || admit(&s, &owner, &headers, body.to_vec(), None))
            .await
            .map_err(internal)??;
    admission(&wake, admitted)
}

pub(super) fn admit(
    s: &Service,
    owner: &Owner,
    headers: &axum::http::HeaderMap,
    body: Vec<u8>,
    expected: Option<Id>,
) -> Result<Admission, ApiError> {
    let ((id, operation, _), _) = v2::decode::<v2::Metadata>(&body).map_err(|_| {
        error(
            StatusCode::BAD_REQUEST,
            "invalid_submission",
            "invalid operation frame",
        )
    })?;
    if expected.is_some_and(|key| id != key)
        || headers
            .get("Idempotency-Key")
            .is_some_and(|key| key != id.to_string().as_str())
    {
        return Err(error(
            StatusCode::BAD_REQUEST,
            "invalid_key",
            "request id mismatch",
        ));
    }
    if headers.contains_key(SHA256_HEADER)
        && uploads::digest(headers)? != format!("{:x}", Sha256::digest(&body))
    {
        return Err(error(
            StatusCode::BAD_REQUEST,
            "invalid_digest",
            "frame checksum mismatch",
        ));
    }
    let ready = s
        .host
        .as_ref()
        .is_some_and(|h| h.operations().contains(&operation));
    let store = s.store();
    let tx = store.db.unchecked_transaction().map_err(internal)?;
    if expected.is_some() {
        // Decoding runs outside the lock. Do not submit a discarded/replaced
        // upload, or lose an acknowledgement racing another finalizer.
        let sha = uploads::digest(headers)?;
        if let Some(previous) = store.previous(&owner.0, id, sha).map_err(internal)? {
            return Ok(previous);
        }
        uploads::complete(&store, &owner.0, id, sha)?;
    }
    let admitted = store
        .submit_operation(&owner.0, id, &operation, body, &s.config, ready)
        .map_err(internal)?;
    if matches!(admitted, Admission::Accepted(_)) {
        tx.execute(
            "DELETE FROM uploads WHERE owner=?1 AND request=?2",
            rusqlite::params![owner.0, id.to_string()],
        )
        .map_err(internal)?;
        tx.commit().map_err(internal)?;
    }
    if matches!(admitted, Admission::Unavailable) {
        return Err(error(
            StatusCode::NOT_FOUND,
            "not_installed",
            "operation unavailable",
        ));
    }
    Ok(admitted)
}

pub(super) async fn status(
    AppState(s): AppState<Arc<Service>>,
    Extension(owner): Extension<Owner>,
    Path(id): Path<String>,
) -> Result<Json<v2::Status>, ApiError> {
    let db = s.store();
    view(&db, owned(&db, &id, &owner)?)
}

pub(super) async fn cancel(
    AppState(s): AppState<Arc<Service>>,
    Extension(owner): Extension<Owner>,
    Path(id): Path<String>,
) -> Result<Json<v2::Status>, ApiError> {
    let Json(job) = super::cancel(AppState(s.clone()), Extension(owner), Path(id)).await?;
    view(&s.store(), job)
}

fn view(db: &Store, job: Job) -> Result<Json<v2::Status>, ApiError> {
    Ok(Json(v2::Status {
        trace: job.result.as_ref().and_then(|_| {
            let bytes = std::fs::read(db.directory(job.job_id).join("trace.json")).ok()?;
            serde_json::from_slice(&bytes).ok()
        }),
        job_id: job.job_id,
        request_id: db.request_id(job.job_id).map_err(internal)?,
        operation: job.model.trim_start_matches("v2:").to_owned(),
        state: job.state,
        progress: job.progress.map(|p| p.stage),
        result: job.result,
        failure: job.failure,
    }))
}

pub(super) async fn run(
    s: &Arc<Service>,
    stop: &tokio_util::sync::CancellationToken,
    frame: Vec<u8>,
    job: &mut Job,
) -> Result<Asset, Failure> {
    let cancelled = Arc::new(AtomicBool::new(false));
    let flag = cancelled.clone();
    let service = s.clone();
    let id = job.job_id;
    let started = std::time::Instant::now();
    let failed = || {
        failure(
            "operation_failed",
            "operation failed; check the server configuration and inputs",
        )
    };
    let mut work = tokio::task::spawn_blocking(move || -> anyhow::Result<Asset> {
        let host = service
            .host
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("missing host"))?;
        let ((_, operation, params), inputs) =
            v2::decode::<v2::Metadata>(&frame).map_err(anyhow::Error::msg)?;
        drop(frame);
        let running = format!("Running {operation}");
        let trace = std::sync::OnceLock::new();
        let outputs = host
            .run(
                Operation {
                    operation,
                    params,
                    inputs,
                },
                &flag,
                &|stage| {
                    if let Some(record) = stage.strip_prefix("MAGE_TRACE ") {
                        if let Ok(data) = serde_json::from_str::<serde_json::Value>(record) {
                            let mut public = serde_json::json!({});
                            if let Some(backend @ ("cpu" | "vulkan" | "cuda")) =
                                data["backend"].as_str()
                            {
                                public["backend"] = backend.into();
                            }
                            for field in ["elapsed_ms", "peak_ram_bytes", "peak_vram_bytes",
                                          "uploaded_bytes", "readback_bytes", "cpu_fallbacks", "budget_gib"] {
                                public[field] = data[field].as_u64().into();
                            }
                            let _ = trace.set(public);
                        }
                        return;
                    }
                    // Worker stderr may contain prompts, paths or secrets. Forward
                    // only device/launch messages generated by the runtime itself.
                    let progress = if stage == "Waiting for inference device" || stage == running {
                        Progress {
                            stage,
                            done: 0,
                            total: 100,
                        }
                    } else if let Some(done) = stage
                        .rsplit_once(" · ")
                        .and_then(|(_, n)| n.strip_suffix('%')?.parse::<u32>().ok())
                        .filter(|n| *n <= 100)
                    {
                        Progress {
                            stage: format!("{running} · {done}%"),
                            done,
                            total: 100,
                        }
                    } else {
                        return;
                    };
                    let _ = worker::save_progress(&service, id, progress);
                },
            )
            .map_err(anyhow::Error::msg)?;
        let result = v2::encode((), &outputs).map_err(anyhow::Error::msg)?;
        let dir = service.store().prepare_output(id)?;
        if let Some(trace) = trace.get() {
            std::fs::write(dir.join("trace.json"), serde_json::to_vec(trace)?)?;
        }
        let path = dir.join("result.bin");
        std::fs::write(&path, &result)?;
        std::fs::File::open(path)?.sync_all()?;
        std::fs::File::open(dir)?.sync_all()?;
        Ok(Asset {
            media_type: v2::MEDIA.into(),
            sha256: format!("{:x}", Sha256::digest(&result)),
            byte_length: result.len() as u64,
            expires_unix_ms: now() + service.config.result_ttl_seconds * 1000,
        })
    });
    let mut timer = tokio::time::interval(Duration::from_millis(100));
    let mut interrupted = None;
    loop {
        tokio::select! {
            outcome = &mut work => {
                job.timings.worker_ms = Some(started.elapsed().as_millis() as u64);
                if let Some(reason)=interrupted { return Err(reason); }
                return outcome.map_err(|_|failed())?.map_err(|_| failed());
            }
            _ = timer.tick() => {
                if stop.is_cancelled() {
                    interrupted.get_or_insert_with(||failure("interrupted","server shutting down"));
                } else if started.elapsed() >= Duration::from_secs(s.config.timeout_seconds) {
                    interrupted.get_or_insert_with(||failure("timeout","operation exceeded timeout"));
                }
                if interrupted.is_some() || s.store().load(id,None).ok().flatten().is_none_or(|j| j.cancel_requested) {
                    cancelled.store(true,Ordering::Relaxed);
                }
            }
        }
    }
}
