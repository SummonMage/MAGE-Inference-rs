use mage_inference_client::{Client, Error, Id, Preset, State, Submission};
use mage_inference_server::{
    config::{Backend, Config, Ideogram, WORKER_REVISION},
    serve,
};
use std::{
    fs,
    io::Write,
    os::unix::fs::PermissionsExt,
    path::{Path, PathBuf},
    time::Duration,
};
use tempfile::TempDir;
use tokio::{net::TcpListener, process::Command, sync::oneshot};

const A: &str = "tenant-a-aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
const B: &str = "tenant-b-bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";

#[tokio::test]
#[ignore = "requires installed MiniLM and U2Net packages with real weights"]
async fn real_local_remote_parity() {
    use mage_inference_client::{Files, Host, Job};
    use std::sync::atomic::AtomicBool;
    let host = Host::from_env(0).unwrap();
    let tmp = TempDir::new().unwrap();
    let bind = TcpListener::bind("127.0.0.1:0")
        .await
        .unwrap()
        .local_addr()
        .unwrap();
    let config = tmp.path().join("config.toml");
    fs::write(&config,format!(
        "bind = \"{bind}\"\nstate_dir = {:?}\nqueue_capacity = 4\ntimeout_seconds = 180\nresult_ttl_seconds = 300\n[tokens]\ntest = \"{A}\"\n",
        tmp.path().join("state")
    )).unwrap();
    let mut daemon = Command::new(env!("CARGO_BIN_EXE_mage-inference-server"))
        .arg(config)
        .env("MAGE_VRAM_GIB", "0")
        .kill_on_drop(true)
        .spawn()
        .unwrap();
    let client = Client::new(&format!("http://{bind}"), A).unwrap();
    tokio::time::timeout(Duration::from_secs(5), async {
        while client.operations().await.is_err() {
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    })
    .await
    .unwrap();
    let cancel = AtomicBool::new(false);
    for (operation, name, bytes, output) in [
        (
            "minilm.embed",
            "texts.json",
            br#"["red chair","blue chair"]"#.to_vec(),
            "embeddings.json",
        ),
        (
            "u2netp.segment",
            "image.png",
            fs::read(std::env::var_os("MAGE_TEST_IMAGE").unwrap()).unwrap(),
            "mask.png",
        ),
    ] {
        let job = Job {
            operation: operation.into(),
            params: serde_json::json!({}),
            inputs: Files::from([(name.into(), bytes)]),
        };
        let local = host.run(job.clone(), &cancel, &|_| {}).unwrap();
        let remote = client.run_operation(job, &cancel, &|_| {}).await.unwrap();
        assert_eq!(local[output], remote[output]);
        if output == "mask.png" {
            assert!(remote[output].starts_with(b"\x89PNG"));
        } else {
            let vectors: Vec<Vec<f32>> = serde_json::from_slice(&remote[output]).unwrap();
            assert_eq!(vectors.len(), 2);
            assert!(
                vectors
                    .iter()
                    .all(|v| v.len() == 384 && v.iter().all(|x| x.is_finite()))
            );
        }
        println!("{operation}: {} bytes identical", remote[output].len());
    }
    daemon.kill().await.unwrap();
}

struct Fixture {
    root: TempDir,
    worker: PathBuf,
    weights: PathBuf,
    drm: PathBuf,
}

impl Fixture {
    fn new() -> Self {
        let root = tempfile::tempdir().unwrap();
        let weights = root.path().join("weights");
        fs::create_dir(&weights).unwrap();
        fs::write(weights.join("model_index.json"), "{}").unwrap();
        for (name, side) in [("384", 384), ("512", 512)] {
            let mut enc =
                png::Encoder::new(fs::File::create(weights.join(name)).unwrap(), side, side);
            enc.set_color(png::ColorType::Rgb);
            enc.set_depth(png::BitDepth::Eight);
            enc.write_header()
                .unwrap()
                .write_image_data(&vec![35; (side * side * 3) as usize])
                .unwrap();
        }
        let drm = root.path().join("drm");
        fs::create_dir(&drm).unwrap();
        fs::write(drm.join("mem_info_vram_total"), (16u64 << 30).to_string()).unwrap();
        fs::write(drm.join("mem_info_vram_used"), (3u64 << 30).to_string()).unwrap();
        let worker = root.path().join("fake-worker");
        let mut file = fs::File::create(&worker).unwrap();
        writeln!(
            file,
            "#!{}",
            if Path::new("/bin/sh").exists() {
                "/bin/sh"
            } else {
                "/run/current-system/sw/bin/bash"
            }
        )
        .unwrap();
        writeln!(file, "PATH={}", std::env::var("PATH").unwrap()).unwrap();
        file.write_all(
            br#"
set -eu
while [ "$#" -gt 0 ]; do
    case "$1" in
        --prompt=*) mode=${1#--prompt=}; shift ;;
        --weights) weights=$2; shift 2 ;;
        --output) out=$2; shift 2 ;;
        --seed) seed=$2; shift 2 ;;
        --width) width=$2; shift 2 ;;
        --height) height=$2; shift 2 ;;
        --steps) steps=$2; shift 2 ;;
        *) exit 21 ;;
    esac
done
[ "$width" = "$height" ]
[ "$width:$steps" = 384:4 ] || [ "$width:$steps" = 512:12 ]
[ "$seed" = 18446744073709551615 ]
[ "$HF_HUB_OFFLINE:$ARCANA_VRAM_GIB:$MAGE_BACKEND:$ARCANA_GENERATOR_Q4" = 1:11:vulkan:0 ]
printf '%s\n' "$mode" >> "$weights/executions"
echo "ARCANA_PROGRESS|Denoise 1/$steps|1|4" >&2
case "$mode" in
    slow-crash) exec sleep 60 ;;
    slow*) sleep 60 ;;
    bad) printf 'not png' > "$out"; exit 0 ;;
    missing) exit 0 ;;
    oom) echo 'VK_ERROR_OUT_OF_DEVICE_MEMORY' >&2; exit 7 ;;
esac
cp "$weights/$width" "$out"
"#,
        )
        .unwrap();
        fs::set_permissions(&worker, fs::Permissions::from_mode(0o700)).unwrap();
        Self {
            root,
            worker,
            weights,
            drm,
        }
    }

    fn config(&self) -> Config {
        Config {
            bind: ([127, 0, 0, 1], 0).into(),
            state_dir: self.root.path().join("state"),
            queue_capacity: 1,
            operation_quota: Default::default(),
            timeout_seconds: 2,
            result_ttl_seconds: 2,
            tokens: [("alice".into(), A.into()), ("bob".into(), B.into())].into(),
            ideogram: Some(Ideogram {
                executable: self.worker.clone(),
                weights: self.weights.clone(),
                worker_revision: WORKER_REVISION.into(),
                weights_identity: "synthetic-fixture".into(),
                gpu_index: 0,
                backend: Backend::Auto,
                vram_cap_gib: 14,
                vram_reserve_gib: 2,
                fallback_budget_gib: None,
                drm_device: Some(self.drm.clone()),
            }),
        }
    }
}

struct Running {
    url: String,
    client: Client,
    stop: oneshot::Sender<()>,
    task: tokio::task::JoinHandle<anyhow::Result<()>>,
}

impl Running {
    async fn start(fixture: &Fixture) -> Self {
        let config = fixture.config();
        let listener = TcpListener::bind(config.bind).await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let (stop, recv) = oneshot::channel();
        let task = tokio::spawn(serve(config, listener, async {
            let _ = recv.await;
        }));
        let client = Client::new(&url, A).unwrap();
        client.capabilities().await.unwrap();
        Self {
            url,
            client,
            stop,
            task,
        }
    }
    async fn stop(self) {
        self.stop.send(()).unwrap();
        self.task.await.unwrap().unwrap();
    }
}

fn request(prompt: &str, preset: Preset) -> Submission {
    Submission {
        model: "ideogram".into(),
        prompt: prompt.into(),
        request_id: Id::new_v4(),
        seed: u64::MAX,
        preset,
    }
}

fn assert_status<T: std::fmt::Debug>(result: Result<T, Error>, expected: u16) {
    assert!(
        matches!(result, Err(Error::Server { status, .. }) if status.as_u16() == expected),
        "{result:?}"
    );
}

async fn wait(
    client: &Client,
    id: Id,
    predicate: impl Fn(State) -> bool,
) -> mage_inference_client::ImageJob {
    tokio::time::timeout(Duration::from_secs(6), async {
        loop {
            let job = client.job(id).await.unwrap();
            if predicate(job.state) {
                return job;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .expect("job state deadline")
}

#[tokio::test]
async fn admission_cancellation_ownership_expiry_and_restart() {
    let fixture = Fixture::new();
    let server = Running::start(&fixture).await;
    let alice = &server.client;
    let bob = Client::new(&server.url, B).unwrap();
    assert_status(
        Client::new(&server.url, "wrong")
            .unwrap()
            .capabilities()
            .await,
        401,
    );
    assert!(alice.capabilities().await.unwrap().models[0].ready);
    let running_request = request("slow-cancel", Preset::Draft);
    let running = alice.submit(&running_request).await.unwrap().job_id;
    wait(alice, running, |s| s == State::Running).await;
    let queued_request = request("queued-cancel", Preset::Full);
    let queued = alice.submit(&queued_request).await.unwrap().job_id;
    assert_eq!(alice.job(queued).await.unwrap().state, State::Queued);
    assert_eq!(alice.submit(&queued_request).await.unwrap().job_id, queued);
    let mut modified = queued_request.clone();
    modified.seed = 0;
    assert_status(alice.submit(&modified).await, 409);
    assert_status(bob.submit(&queued_request).await, 429);
    assert_status(bob.job(running).await, 404);
    assert_status(bob.cancel(queued).await, 404);
    assert_eq!(alice.cancel(queued).await.unwrap().state, State::Cancelled);
    let next_request = request("good", Preset::Full);
    let next = bob.submit(&next_request).await.unwrap().job_id;
    alice.cancel(running).await.unwrap();
    assert_eq!(
        wait(alice, running, State::terminal).await.state,
        State::Cancelled
    );
    let success = wait(&bob, next, State::terminal).await;
    assert_eq!(success.state, State::Succeeded);
    assert_eq!(success.parameters, Preset::Full.parameters(u64::MAX));
    assert_eq!(success.vram_budget_gib, Some(11));
    assert_eq!(success.progress.as_ref().unwrap().total, 4);
    assert!(success.timings.worker_startup_ms.is_some());
    let downloaded = bob.download(&success, fixture.root.path()).await.unwrap();
    let mut stolen = success.clone();
    stolen.result.as_mut().unwrap().expires_unix_ms = u64::MAX;
    assert_status(alice.download(&stolen, fixture.root.path()).await, 404);
    assert!(downloaded.path().is_file());
    server.stop().await;
    let server = Running::start(&fixture).await;
    let bob = Client::new(&server.url, B).unwrap();
    assert_eq!(bob.submit(&next_request).await.unwrap().job_id, next);
    bob.download(&success, fixture.root.path()).await.unwrap();
    let result_dir = fixture
        .config()
        .state_dir
        .join("jobs")
        .join(next.to_string());
    tokio::time::timeout(Duration::from_secs(4), async {
        while result_dir.exists() {
            tokio::time::sleep(Duration::from_millis(30)).await;
        }
    })
    .await
    .unwrap();
    assert_status(bob.download(&success, fixture.root.path()).await, 410);
    assert_eq!(bob.submit(&next_request).await.unwrap().job_id, next);
    let log = fs::read_to_string(fixture.weights.join("executions")).unwrap();
    assert_eq!(log.lines().filter(|line| *line == "good").count(), 1);
    assert!(!log.contains("queued-cancel"));
    server.stop().await;
}

#[tokio::test]
async fn actionable_failures_and_no_partial_assets() {
    let fixture = Fixture::new();
    let server = Running::start(&fixture).await;
    let client = &server.client;
    for (mode, code) in [
        ("bad", "invalid_output"),
        ("missing", "invalid_output"),
        ("oom", "out_of_memory"),
        ("slow-timeout", "timeout"),
    ] {
        let id = client
            .submit(&request(mode, Preset::Draft))
            .await
            .unwrap()
            .job_id;
        let job = wait(client, id, State::terminal).await;
        assert_eq!(job.state, State::Failed);
        assert_eq!(job.failure.unwrap().code, code);
        assert!(job.result.is_none());
        assert!(
            !fixture
                .config()
                .state_dir
                .join("jobs")
                .join(id.to_string())
                .exists()
        );
    }
    fs::write(
        fixture.drm.join("mem_info_vram_used"),
        (15u64 << 30).to_string(),
    )
    .unwrap();
    assert!(!client.capabilities().await.unwrap().models[0].ready);
    let id = client
        .submit(&request("no-vram", Preset::Draft))
        .await
        .unwrap()
        .job_id;
    assert_eq!(
        wait(client, id, State::terminal)
            .await
            .failure
            .unwrap()
            .code,
        "vram_unavailable"
    );
    let mut invalid = request("   ", Preset::Draft);
    assert_status(client.submit(&invalid).await, 400);
    invalid.prompt = "a".repeat(8193);
    assert_status(client.submit(&invalid).await, 400);
    fs::remove_file(fixture.weights.join("model_index.json")).unwrap();
    assert_status(client.submit(&request("valid", Preset::Draft)).await, 503);
    server.stop().await;
}

async fn daemon_config(f: &Fixture) -> (std::net::SocketAddr, PathBuf) {
    let bind = TcpListener::bind(f.config().bind)
        .await
        .unwrap()
        .local_addr()
        .unwrap();
    let config = f.root.path().join("server.toml");
    fs::write(
        &config,
        format!(
            r#"
bind = "{bind}"
state_dir = "{}"
queue_capacity = 1
timeout_seconds = 60
result_ttl_seconds = 60
[tokens]
alice = "{A}"
[ideogram]
executable = "{}"
weights = "{}"
worker_revision = "{WORKER_REVISION}"
weights_identity = "test"
backend = "vulkan"
gpu_index = 0
vram_cap_gib = 14
vram_reserve_gib = 2
drm_device = "{}"
"#,
            f.config().state_dir.display(),
            f.worker.display(),
            f.weights.display(),
            f.drm.display()
        ),
    )
    .unwrap();
    (bind, config)
}

async fn operation_fixture(f: &Fixture) -> (String, PathBuf) {
    let (bind, config) = daemon_config(f).await;
    let text = fs::read_to_string(&config).unwrap();
    fs::write(&config, text.split_once("[ideogram]").unwrap().0).unwrap();
    let pkg = f.root.path().join("packages/copy");
    fs::create_dir_all(pkg.join("bin")).unwrap();
    fs::write(
        pkg.join("mage-package.json"),
        r#"{
        "version":1,"executable":"worker","operations":{
            "copy":{"weights":false,"args":["@input","!output"]},
            "wait":{"weights":false,"args":["wait"]},
            "error":{"weights":false,"args":["error"]}
        }}"#,
    )
    .unwrap();
    let exe = pkg.join("bin/worker");
    fs::write(
        &exe,
        r#"#!/bin/sh
case "$1" in
    wait) exec sleep 30 ;;
    error) echo 'private/path' >&2; exit 1 ;;
    *) cp "$1" "$2" ;;
esac
"#,
    )
    .unwrap();
    fs::set_permissions(&exe, fs::Permissions::from_mode(0o755)).unwrap();
    (format!("http://{bind}"), config)
}

async fn start_operations(f: &Fixture, config: &Path, url: &str) -> tokio::process::Child {
    let child = Command::new(env!("CARGO_BIN_EXE_mage-inference-server"))
        .arg(config)
        .env("MAGE_PACKAGES", f.root.path().join("packages"))
        .kill_on_drop(true)
        .spawn()
        .unwrap();
    let client = Client::new(url, A).unwrap();
    tokio::time::timeout(Duration::from_secs(3), async {
        while client.capabilities().await.is_err() {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .unwrap();
    child
}

#[tokio::test]
async fn authenticated_operations_roundtrip_cancel_and_redact() {
    use mage_inference_client::{Files, Job};
    use std::sync::atomic::{AtomicBool, Ordering};
    let f = Fixture::new();
    let (url, config) = operation_fixture(&f).await;
    let mut child = start_operations(&f, &config, &url).await;
    let client = Client::new(&url, A).unwrap();
    assert!(Client::new(&url, B).unwrap().operations().await.is_err());
    assert!(client.capabilities().await.unwrap().models.is_empty());
    let http = reqwest::Client::new();
    let submit = http
        .post(format!("{url}/v2/jobs"))
        .bearer_auth(A)
        .header("X-MAGE-Protocol-Version", "2")
        .header("Content-Type", mage_inference_client::v2::MEDIA)
        .body(
            mage_inference_client::v2::encode(
                (Id::new_v4(), "error", serde_json::json!({})),
                &Files::new(),
            )
            .unwrap(),
        )
        .send()
        .await
        .unwrap();
    let id = submit
        .json::<mage_inference_client::Accepted>()
        .await
        .unwrap()
        .job_id;
    for (method, suffix) in [
        (reqwest::Method::GET, ""),
        (reqwest::Method::GET, "/result"),
        (reqwest::Method::POST, "/cancel"),
    ] {
        let response = http
            .request(method, format!("{url}/v1/jobs/{id}{suffix}"))
            .bearer_auth(A)
            .header("X-MAGE-Protocol-Version", "1")
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), reqwest::StatusCode::NOT_FOUND);
    }
    assert_eq!(
        client.operations().await.unwrap(),
        ["copy", "error", "wait"]
    );
    let job = |name: &str| Job {
        operation: name.to_string(),
        params: serde_json::json!({}),
        inputs: Files::new(),
    };
    let cancel = AtomicBool::new(false);
    let mut copy = job("copy");
    let bytes = vec![255; 100_000];
    copy.inputs.insert("input".into(), bytes.clone());
    assert_eq!(
        client.run_operation(copy, &cancel, &|_| {}).await.unwrap()["output"],
        bytes
    );
    let error = client
        .run_operation(job("error"), &cancel, &|_| {})
        .await
        .unwrap_err();
    assert!(!error.contains("private/path"));
    let result = tokio::time::timeout(
        Duration::from_secs(3),
        client.run_operation(job("wait"), &cancel, &|_| {
            cancel.store(true, Ordering::Relaxed)
        }),
    )
    .await
    .unwrap();
    assert_eq!(result.unwrap_err(), "cancelled");
    tokio::time::sleep(Duration::from_millis(200)).await;
    child.kill().await.unwrap();
}

#[tokio::test]
async fn durable_operations_replay_ranges_ownership_and_quota() {
    use mage_inference_client::{Files, v2};
    use mage_inference_protocol::{Accepted, SHA256_HEADER, VERSION_HEADER};
    use sha2::{Digest, Sha256};
    let f = Fixture::new();
    let (url, config) = operation_fixture(&f).await;
    let mut text = fs::read_to_string(&config).unwrap();
    text.push_str(&format!(
        "bob = \"{B}\"\n[operation_quota]\nactive_per_owner = 2\n"
    ));
    fs::write(&config, text).unwrap();
    let mut child = start_operations(&f, &config, &url).await;
    // Exercise the client upload path, including a lost submission response.
    let api = mage_inference_client::Client::new(&url, A).unwrap();
    let big = mage_inference_client::Job {
        operation: "copy".into(),
        params: serde_json::json!({}),
        inputs: Files::from([("input".into(), vec![91; 8 * 1024 * 1024 + 7])]),
    };
    let key = Id::new_v4();
    let first = api.submit_operation(&big, key).await.unwrap();
    let replay = api.submit_operation(&big, key).await.unwrap();
    assert_eq!(first.job_id, replay.job_id);
    let complete = tokio::time::timeout(Duration::from_secs(20), async {
        loop {
            let state = api.operation_status(first.job_id).await.unwrap();
            assert_eq!(state.request_id, key);
            assert!(state.failure.is_none());
            if let Some(asset) = state.result {
                break asset;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    }).await.unwrap();
    let result = api.download_operation(first.job_id, &complete).await.unwrap();
    assert!(result["output"] == big.inputs["input"]);
    let key = Id::new_v4();
    let payload = vec![42; 500];
    let frame = |id, op: &str| {
        let files = if op == "copy" {
            Files::from([("input".to_string(), payload.clone())])
        } else {
            Files::new()
        };
        v2::encode(
            &(id, op, serde_json::json!({})),
            &files,
        )
        .unwrap()
    };
    let bytes = frame(key, "copy");
    let digest = format!("{:x}", Sha256::digest(&bytes));
    // This test kills and rebinds the daemon twice at the same URL.
    let http = reqwest::Client::builder().pool_max_idle_per_host(0).build().unwrap();
    let upload = format!("{url}/v2/uploads/{key}");
    let auth =
        |r: reqwest::RequestBuilder, token: &str| r.bearer_auth(token).header(VERSION_HEADER, "2");
    let put = |start: usize, end: usize| {
        auth(http.put(&upload), A)
            .header(
                "Content-Range",
                format!("bytes {start}-{}/{}", end - 1, bytes.len()),
            )
            .header(SHA256_HEADER, &digest)
            .body(bytes[start..end].to_vec())
    };
    let finish = || auth(http.post(format!("{upload}/submit")), A).header(SHA256_HEADER, &digest);
    let submit = |id: Id, op: &str| {
        auth(http.post(format!("{url}/v2/jobs")), A)
            .header("Content-Type", v2::MEDIA)
            .header("Idempotency-Key", id.to_string())
            .body(frame(id, op))
    };
    let status = |id| auth(http.get(format!("{url}/v2/jobs/{id}")), A);
    let poll = |id, state: State| async move {
        tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                let job = status(id)
                    .send()
                    .await
                    .unwrap()
                    .json::<v2::Status>()
                    .await
                    .unwrap();
                if job.state == state {
                    break job;
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await
        .unwrap()
    };
    assert_eq!(put(0, 30).send().await.unwrap().status(), 200);
    assert_eq!(put(0, 30).send().await.unwrap().status(), 200);
    assert_eq!(put(31, 40).send().await.unwrap().status(), 409);
    assert_eq!(finish().send().await.unwrap().status(), 409);
    assert_eq!(
        auth(http.get(&upload), B).send().await.unwrap().status(),
        404
    );
    child.kill().await.unwrap();
    child = start_operations(&f, &config, &url).await;
    let cursor = auth(http.get(&upload), A)
        .send()
        .await
        .unwrap()
        .json::<serde_json::Value>()
        .await
        .unwrap();
    assert_eq!(cursor["offset"], 30);
    assert_eq!(put(30, bytes.len()).send().await.unwrap().status(), 200);
    let blocked = submit(Id::new_v4(), "wait")
        .send()
        .await
        .unwrap()
        .json::<Accepted>()
        .await
        .unwrap()
        .job_id;
    poll(blocked, State::Running).await;
    let queued = finish()
        .send()
        .await
        .unwrap()
        .json::<Accepted>()
        .await
        .unwrap()
        .job_id;
    assert_eq!(
        submit(Id::new_v4(), "copy").send().await.unwrap().status(),
        429
    );
    assert_eq!(submit(key, "error").send().await.unwrap().status(), 409);
    for r in [
        http.get(format!("{url}/v2/jobs/{queued}")),
        http.get(format!("{url}/v2/jobs/{queued}/result")),
        http.post(format!("{url}/v2/jobs/{queued}/cancel")),
    ] {
        assert_eq!(auth(r, B).send().await.unwrap().status(), 404);
    }
    child.kill().await.unwrap();
    child = start_operations(&f, &config, &url).await;
    assert_eq!(
        poll(blocked, State::Failed).await.failure.unwrap().code,
        "interrupted"
    );
    assert_eq!(poll(queued, State::Succeeded).await.request_id, key);
    for retry in [submit(key, "copy"), finish()] {
        assert_eq!(
            retry
                .send()
                .await
                .unwrap()
                .json::<Accepted>()
                .await
                .unwrap()
                .job_id,
            queued
        );
    }
    let result = || auth(http.get(format!("{url}/v2/jobs/{queued}/result")), A);
    let whole = result().send().await.unwrap().bytes().await.unwrap();
    let part = result().header("Range", "bytes=7-").send().await.unwrap();
    assert_eq!(part.status(), 206);
    assert_eq!(
        part.headers()[SHA256_HEADER],
        format!("{:x}", Sha256::digest(&whole))
    );
    assert_eq!(part.bytes().await.unwrap(), whole[7..]);
    assert_eq!(
        result()
            .header("Range", "bytes=99999-")
            .send()
            .await
            .unwrap()
            .status(),
        416
    );
    child.kill().await.unwrap();
}

#[tokio::test]
async fn abrupt_death_fences_worker_and_preserves_queued_requests() {
    let f = Fixture::new();
    let (bind, config) = daemon_config(&f).await;
    let child = || {
        Command::new(env!("CARGO_BIN_EXE_mage-inference-server"))
            .arg(&config)
            .kill_on_drop(true)
            .spawn()
            .unwrap()
    };
    let client = Client::new(&format!("http://{bind}"), A).unwrap();
    let ready = || async {
        tokio::time::timeout(Duration::from_secs(3), async {
            while client.capabilities().await.is_err() {
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await
        .unwrap();
    };
    let mut first = child();
    ready().await;
    let request1 = request("slow-crash", Preset::Draft);
    let interrupted = client.submit(&request1).await.unwrap().job_id;
    tokio::time::timeout(Duration::from_secs(3), async {
        while client.job(interrupted).await.unwrap().progress.is_none() {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .unwrap();
    let request2 = request("survivor", Preset::Draft);
    let queued = client.submit(&request2).await.unwrap().job_id;
    first.kill().await.unwrap();
    // The kernel delivers the parent's death signal. If the inherited lease
    // is still closing, a new instance must fail closed instead of overlapping.
    tokio::time::sleep(Duration::from_millis(200)).await;
    let mut second = child();
    ready().await;
    assert_eq!(client.submit(&request1).await.unwrap().job_id, interrupted);
    let failed = client.job(interrupted).await.unwrap();
    assert_eq!(failed.state, State::Failed);
    assert_eq!(failed.failure.unwrap().code, "interrupted");
    assert_eq!(client.submit(&request2).await.unwrap().job_id, queued);
    assert_eq!(
        wait(&client, queued, State::terminal).await.state,
        State::Succeeded
    );
    second.kill().await.unwrap();
}
