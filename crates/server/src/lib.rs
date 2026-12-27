//! Linux single-device durable image job service.

pub mod config;
mod operations;
mod uploads;
use mage_inference_client::v2;
mod store;
mod worker;

use axum::{
    Extension, Json, Router,
    body::Body,
    extract::{DefaultBodyLimit, Path, Request, State as AppState},
    http::{StatusCode, header},
    middleware::{self, Next},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use config::Config;
use mage_inference_protocol::*;
use sha2::{Digest, Sha256};
use std::{
    sync::{Arc, Mutex, MutexGuard},
    time::Duration,
};
use store::{Admission, Store, failure, now};
use subtle::ConstantTimeEq;
use tokio::{net::TcpListener, sync::Notify};

pub const IDEOGRAM: &str = "ideogram";

struct Service {
    host: Option<Arc<mage_inference::runtime::Host>>,
    ideogram: Option<Arc<mage_inference::runtime::ideogram::Adapter>>,
    owners: Vec<(String, [u8; 32])>,
    config: Config,
    database: Mutex<Store>,
    wake: Notify,
}

impl Service {
    fn store(&self) -> MutexGuard<'_, Store> {
        self.database.lock().expect("database lock")
    }
}

/// Serve an already-bound loopback socket. A controlled shutdown reaps the
/// active worker and leaves pending jobs durable for the next start.
pub async fn serve(
    mut config: Config,
    listener: TcpListener,
    shutdown: impl Future<Output = ()> + Send + 'static,
) -> anyhow::Result<()> {
    config.validate()?;
    anyhow::ensure!(
        listener.local_addr()?.ip().is_loopback(),
        "listener must be loopback"
    );
    let owners = std::mem::take(&mut config.tokens)
        .into_iter()
        .map(|(owner, token)| (owner, Sha256::digest(token.as_bytes()).into()))
        .collect();
    let host = operations::host(&config);
    let ideogram = worker::adapter(&config, host.clone()).map(Arc::new);
    let service = Arc::new(Service {
        host,
        ideogram,
        owners,
        database: Mutex::new(Store::open(&config.state_dir)?),
        config,
        wake: Notify::new(),
    });
    let app = Router::new()
        .route("/v1/capabilities", get(capabilities))
        .route("/v1/jobs", post(submit))
        .route("/v1/jobs/{id}", get(job))
        .route("/v1/jobs/{id}/cancel", post(cancel))
        .route("/v1/jobs/{id}/result", get(result))
        .layer(DefaultBodyLimit::max(64 * 1024))
        .route("/v2/operations", get(operations::list))
        .route(
            "/v2/jobs",
            post(operations::submit).layer(DefaultBodyLimit::max(v2::MAX_FRAME)),
        )
        .route("/v2/jobs/{id}", get(operations::status))
        .route("/v2/jobs/{id}/cancel", post(operations::cancel))
        .route(
            "/v2/uploads/{id}",
            get(uploads::status)
                .put(uploads::append)
                .delete(uploads::discard)
                .layer(DefaultBodyLimit::max(8 * 1024 * 1024)),
        )
        .route("/v2/uploads/{id}/submit", post(uploads::submit))
        .route("/v2/jobs/{id}/result", get(result))
        .layer(middleware::from_fn_with_state(
            service.clone(),
            authenticate,
        ))
        .with_state(service.clone());
    let stop = tokio_util::sync::CancellationToken::new();
    let stopping = stop.clone();
    let http = axum::serve(listener, app).with_graceful_shutdown(async move {
        tokio::select! {
            _ = shutdown => stopping.cancel(),
            _ = stopping.cancelled() => {},
        }
    });
    let dispatcher = async {
        let outcome = worker::dispatch(service.clone(), stop.clone()).await;
        stop.cancel();
        outcome
    };
    let reaper = async {
        loop {
            tokio::select! {
                _ = stop.cancelled() => break,
                _ = tokio::time::sleep(Duration::from_secs(1)) => {
                    if let Err(error) = service.store().reap_expired() {
                        stop.cancel();
                        return Err(error);
                    }
                }
            }
        }
        Ok(())
    };
    let (http, dispatcher, reaper) = tokio::join!(http.into_future(), dispatcher, reaper);
    dispatcher?;
    reaper?;
    Ok(http?)
}

#[derive(Clone)]
struct Owner(String, bool);

async fn authenticate(
    AppState(s): AppState<Arc<Service>>,
    mut req: Request,
    next: Next,
) -> Response {
    let is_operation = req.uri().path().starts_with("/v2/");
    let version = if is_operation { v2::VERSION } else { VERSION };
    let match_owner = req
        .headers()
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer "))
        .filter(|v| (32..=256).contains(&v.len()))
        .and_then(|v| {
            let digest = Sha256::digest(v.as_bytes());
            let mut found = None;
            for (owner, expected) in &s.owners {
                if bool::from(digest.as_slice().ct_eq(expected)) {
                    found = Some(owner.clone());
                }
            }
            found
        });
    let mut response = if let Some(owner) = match_owner {
        if req
            .headers()
            .get(VERSION_HEADER)
            .is_none_or(|v| v != version)
        {
            error(
                StatusCode::UPGRADE_REQUIRED,
                "version_mismatch",
                "send the protocol version corresponding to the endpoint",
            )
            .into_response()
        } else {
            req.extensions_mut().insert(Owner(owner, is_operation));
            next.run(req).await
        }
    } else {
        error(
            StatusCode::UNAUTHORIZED,
            "unauthorized",
            "valid bearer token required",
        )
        .into_response()
    };
    response
        .headers_mut()
        .insert(VERSION_HEADER, version.parse().unwrap());
    response
        .headers_mut()
        .insert(header::CACHE_CONTROL, "no-store".parse().unwrap());
    if response.status() == StatusCode::UNAUTHORIZED {
        response
            .headers_mut()
            .insert(header::WWW_AUTHENTICATE, "Bearer".parse().unwrap());
    }
    response
}

type ApiError = (StatusCode, Json<Failure>);

fn error(status: StatusCode, code: &str, message: &str) -> ApiError {
    (status, Json(failure(code, message)))
}

fn internal(_: impl std::fmt::Display) -> ApiError {
    eprintln!("inference service: state or result I/O failed");
    error(
        StatusCode::INTERNAL_SERVER_ERROR,
        "internal",
        "server state or result I/O failed",
    )
}

fn not_found() -> ApiError {
    error(StatusCode::NOT_FOUND, "not_found", "job not found")
}

async fn capabilities(AppState(s): AppState<Arc<Service>>) -> Json<Capabilities> {
    let Some(worker) = &s.config.ideogram else {
        return Json(Capabilities {
            version: VERSION.into(),
            models: vec![],
        });
    };
    let not_ready = if !s.ideogram.as_ref().is_some_and(|a| a.ready()) {
        Some("install the worker and local weights")
    } else {
        worker.budget().err()
    };
    Json(Capabilities {
        version: VERSION.into(),
        models: vec![Model {
            id: IDEOGRAM.into(),
            worker_revision: worker.worker_revision.clone(),
            weights_identity: worker.weights_identity.clone(),
            presets: vec![Preset::Draft, Preset::Full],
            ready: not_ready.is_none(),
            not_ready: not_ready.map(str::to_owned),
        }],
    })
}

async fn submit(
    AppState(s): AppState<Arc<Service>>,
    Extension(owner): Extension<Owner>,
    payload: Result<Json<Submission>, axum::extract::rejection::JsonRejection>,
) -> Result<(StatusCode, Json<Accepted>), ApiError> {
    let Json(request) = payload.map_err(|e| {
        error(
            e.status(),
            "invalid_submission",
            "expected bounded v1 submission JSON",
        )
    })?;
    if request.model != IDEOGRAM {
        return Err(error(
            StatusCode::BAD_REQUEST,
            "invalid_model",
            "only ideogram is supported in v1",
        ));
    }
    if request.prompt.len() > MAX_PROMPT_BYTES
        || request.prompt.trim().is_empty()
        || request.prompt.contains('\0')
    {
        return Err(error(
            StatusCode::BAD_REQUEST,
            "invalid_prompt",
            "provide a nonempty prompt of at most 8192 bytes without NUL characters",
        ));
    }
    // The owned store serializes admission and claiming. VRAM is checked at
    // launch (not admission), since our own running job may be using it.
    let admitted = s
        .store()
        .submit(
            &owner.0,
            &request,
            s.config.queue_capacity,
            s.ideogram.as_ref().is_some_and(|a| a.ready()),
        )
        .map_err(internal)?;
    admission(&s, admitted)
}

fn admission(s: &Service, admitted: Admission) -> Result<(StatusCode, Json<Accepted>), ApiError> {
    match admitted {
        Admission::Accepted(job_id) => {
            s.wake.notify_one();
            Ok((StatusCode::ACCEPTED, Json(Accepted { job_id })))
        }
        Admission::Conflict => Err(error(
            StatusCode::CONFLICT,
            "request_conflict",
            "request_id was already used with a different payload",
        )),
        Admission::Full => Err(error(
            StatusCode::TOO_MANY_REQUESTS,
            "queue_full",
            "queue is full; retry with the same request_id",
        )),
        Admission::Quota => Err(uploads::quota()),
        Admission::Unavailable => Err(error(
            StatusCode::SERVICE_UNAVAILABLE,
            "not_ready",
            "install the worker and local weights",
        )),
    }
}

fn owned(store: &Store, id: &str, owner: &Owner) -> Result<Job, ApiError> {
    let id = id.parse().map_err(|_| not_found())?;
    store
        .load(id, Some(&owner.0))
        .map_err(internal)?
        .filter(|job| job.model.starts_with("v2:") == owner.1)
        .ok_or_else(not_found)
}

async fn job(
    AppState(s): AppState<Arc<Service>>,
    Extension(owner): Extension<Owner>,
    Path(id): Path<String>,
) -> Result<Json<Job>, ApiError> {
    Ok(Json(owned(&s.store(), &id, &owner)?))
}

async fn cancel(
    AppState(s): AppState<Arc<Service>>,
    Extension(owner): Extension<Owner>,
    Path(id): Path<String>,
) -> Result<Json<Job>, ApiError> {
    let db = s.store();
    let mut job = owned(&db, &id, &owner)?;
    if !job.state.terminal() {
        job.cancel_requested = true;
        if job.state == State::Queued {
            job.state = State::Cancelled;
        }
        db.save(&job).map_err(internal)?;
    }
    Ok(Json(job))
}

async fn result(
    AppState(s): AppState<Arc<Service>>,
    Extension(owner): Extension<Owner>,
    Path(id): Path<String>,
    headers: axum::http::HeaderMap,
) -> Result<Response, ApiError> {
    let (asset, file) = {
        let db = s.store();
        let job = owned(&db, &id, &owner)?;
        let asset = job.result.ok_or_else(|| {
            error(
                StatusCode::CONFLICT,
                "no_result",
                "job has no successful result",
            )
        })?;
        if asset.expires_unix_ms <= now() {
            return Err(error(
                StatusCode::GONE,
                "result_expired",
                "result has expired",
            ));
        }
        // Open under the expiry lock; an already-open stream can finish after unlink.
        let filename = if owner.1 { "result.bin" } else { "result.png" };
        let file =
            std::fs::File::open(db.directory(job.job_id).join(filename)).map_err(internal)?;
        if file.metadata().map_err(internal)?.len() != asset.byte_length {
            return Err(internal("result length changed"));
        }
        (asset, file)
    };
    use tokio::io::{AsyncReadExt, AsyncSeekExt};
    let mut file = tokio::fs::File::from_std(file);
    let mut length = asset.byte_length;
    let mut response = Response::new(Body::empty());
    if owner.1 {
        response
            .headers_mut()
            .insert(header::ACCEPT_RANGES, "bytes".parse().unwrap());
        if let Some(range) = headers.get(header::RANGE) {
            let invalid = || {
                error(
                    StatusCode::RANGE_NOT_SATISFIABLE,
                    "invalid_range",
                    "invalid byte range",
                )
            };
            let (start, end) = range
                .to_str()
                .ok()
                .and_then(|s| s.strip_prefix("bytes="))
                .and_then(|s| s.split_once('-'))
                .ok_or_else(invalid)?;
            let start: u64 = start.parse().map_err(|_| invalid())?;
            let end = if end.is_empty() {
                length - 1
            } else {
                end.parse::<u64>().map_err(|_| invalid())?.min(length - 1)
            };
            if start > end {
                return Err(invalid());
            }
            file.seek(std::io::SeekFrom::Start(start))
                .await
                .map_err(internal)?;
            *response.status_mut() = StatusCode::PARTIAL_CONTENT;
            response.headers_mut().insert(
                header::CONTENT_RANGE,
                format!("bytes {start}-{end}/{length}")
                    .parse()
                    .map_err(internal)?,
            );
            length = end - start + 1;
        }
    }
    *response.body_mut() = Body::from_stream(tokio_util::io::ReaderStream::new(file.take(length)));
    response.headers_mut().insert(
        header::CONTENT_TYPE,
        asset.media_type.parse().map_err(internal)?,
    );
    response
        .headers_mut()
        .insert(header::CONTENT_LENGTH, length.into());
    response
        .headers_mut()
        .insert(SHA256_HEADER, asset.sha256.parse().map_err(internal)?);
    Ok(response)
}

const POLL: Duration = Duration::from_millis(100);
