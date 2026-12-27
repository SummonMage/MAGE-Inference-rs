use axum::{
    Json, Router,
    body::{Body, Bytes},
    extract::State as Context,
    http::{StatusCode, header},
    middleware::{self, Next},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use mage_inference_client::*;
use sha2::{Digest, Sha256};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

#[tokio::test]
async fn ambiguous_retry_interrupted_result_and_cancel_race() {
    let mut bytes = Vec::new();
    {
        let mut enc = png::Encoder::new(&mut bytes, 384, 384);
        enc.set_color(png::ColorType::Grayscale);
        enc.set_depth(png::BitDepth::Eight);
        enc.write_header()
            .unwrap()
            .write_image_data(&vec![192; 384 * 384])
            .unwrap();
    }
    let state = Arc::new(Fake {
        job: ImageJob {
            job_id: Id::new_v4(),
            state: State::Succeeded,
            model: "ideogram".into(),
            parameters: Preset::Draft.parameters(123),
            worker_revision: None,
            weights_identity: None,
            vram_budget_gib: None,
            progress: None,
            failure: None,
            cancel_requested: false,
            timings: Timings::default(),
            result: Some(Asset {
                media_type: PNG.into(),
                byte_length: bytes.len() as u64,
                sha256: format!("{:x}", Sha256::digest(&bytes)),
                expires_unix_ms: u64::MAX,
            }),
        },
        bytes,
        requests: Default::default(),
        capabilities: Default::default(),
        downloads: Default::default(),
    });
    let app = Router::new()
        .route(
            "/v1/capabilities",
            get(|Context(state): Context<Arc<Fake>>| async move {
                if state.capabilities.fetch_add(1, Ordering::Relaxed) == 0 {
                    StatusCode::BAD_GATEWAY
                } else {
                    StatusCode::UPGRADE_REQUIRED
                }
            }),
        )
        .route("/v1/jobs", post(submit))
        .route("/v1/jobs/{id}", get(completed))
        .route("/v1/jobs/{id}/cancel", post(completed))
        .route("/v1/jobs/{id}/result", get(download))
        .layer(middleware::from_fn(
            |req: axum::extract::Request, next: Next| async move {
                assert_eq!(req.headers()[VERSION_HEADER], VERSION);
                assert_eq!(req.headers()[header::AUTHORIZATION], "Bearer example");
                let mut response = next.run(req).await;
                response
                    .headers_mut()
                    .insert(VERSION_HEADER, VERSION.parse().unwrap());
                response
            },
        ))
        .with_state(state.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let client = Client::new(
        &format!("http://{}", listener.local_addr().unwrap()),
        "example",
    )
    .unwrap();
    let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    assert!(matches!(
        client.capabilities().await,
        Err(Error::Gateway(StatusCode::BAD_GATEWAY))
    ));
    assert!(matches!(client.capabilities().await, Err(Error::Version)));
    let request = Submission {
        request_id: Id::new_v4(),
        model: "ideogram".into(),
        prompt: "a test".into(),
        seed: 123,
        preset: Preset::Draft,
    };
    assert!(matches!(
        client.submit(&request).await,
        Err(Error::Transport(_))
    ));
    let id = client.submit(&request).await.unwrap().job_id;
    let cancelled = client.cancel(id).await.unwrap();
    assert_eq!(cancelled.state, State::Succeeded);
    let job = client.job(id).await.unwrap();
    assert_eq!(job.job_id, id);
    let dir = tempfile::tempdir().unwrap();
    for _ in 0..2 {
        assert!(client.download(&job, dir.path()).await.is_err());
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0);
    }
    let file = client.download(&job, dir.path()).await.unwrap();
    assert_eq!(std::fs::read(file.path()).unwrap(), state.bytes);
    assert!(Client::new("http://example.org", "example").is_err());
    assert!(Client::new("https://user@example.org", "example").is_err());
    server.abort();
}

struct Fake {
    job: ImageJob,
    bytes: Vec<u8>,
    requests: std::sync::Mutex<Option<Submission>>,
    capabilities: AtomicUsize,
    downloads: AtomicUsize,
}

async fn completed(Context(state): Context<Arc<Fake>>) -> Json<ImageJob> {
    Json(state.job.clone())
}

async fn submit(
    Context(state): Context<Arc<Fake>>,
    Json(submission): Json<Submission>,
) -> Response {
    let mut request = state.requests.lock().unwrap();
    if let Some(previous) = &*request {
        assert_eq!(previous, &submission);
        (
            StatusCode::ACCEPTED,
            Json(Accepted {
                job_id: state.job.job_id,
            }),
        )
            .into_response()
    } else {
        *request = Some(submission);
        // Commit the request, then break the response stream.
        Response::new(interrupt(b""))
    }
}

fn interrupt(prefix: &'static [u8]) -> Body {
    Body::from_stream(futures_util::stream::iter([
        Ok(Bytes::from_static(prefix)),
        Err(std::io::Error::other("connection lost")),
    ]))
}

async fn download(Context(state): Context<Arc<Fake>>) -> Response {
    let body = match state.downloads.fetch_add(1, Ordering::Relaxed) {
        0 => interrupt(b"\x89PNG"),
        1 => Body::from(vec![0; state.bytes.len()]),
        _ => Body::from(state.bytes.clone()),
    };
    let mut response = Response::new(body);
    let asset = state.job.result.as_ref().unwrap();
    response
        .headers_mut()
        .insert(header::CONTENT_TYPE, PNG.parse().unwrap());
    response
        .headers_mut()
        .insert(header::CONTENT_LENGTH, asset.byte_length.into());
    response
        .headers_mut()
        .insert(SHA256_HEADER, asset.sha256.parse().unwrap());
    response
}
