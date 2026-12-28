//! Local and daemon execution share the same package registry and device lease.
//! Only trusted, installed manifests define arguments, paths and executables.
use crate::memory::Budget;
#[cfg(target_os = "linux")]
pub mod ideogram;
pub mod trace;
use sha2::{Digest, Sha256};
use std::sync::Arc;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{
    collections::{BTreeMap, BTreeSet},
    env, fs,
    io::{BufRead, BufReader, Read},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::atomic::{AtomicBool, Ordering},
    thread,
    time::Duration,
};

pub type Files = BTreeMap<String, Vec<u8>>;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Job {
    pub operation: String,
    pub params: Value,
    pub inputs: Files,
}

#[derive(Clone)]
pub struct Session {
    gib: u32,
    backend: String,
    budget: Arc<Budget>,
}

impl Session {
    pub fn current_gib() -> Option<u32> {
        env::var("ARCANA_VRAM_GIB").ok()?.parse().ok()
    }

    fn capped(&self, gib: u32) -> Self {
        let gib = gib.min(self.gib);
        Self {
            gib,
            backend: if gib == 0 { "cpu".into() } else { self.backend.clone() },
            budget: Arc::clone(&self.budget),
        }
    }

    #[cfg(feature = "vulkan")]
    pub(crate) fn check_vulkan() -> std::io::Result<()> {
        if env::var_os("ARCANA_VRAM_GIB").is_some() || env::var_os("MAGE_BACKEND").is_some() {
            let session = Self::current().map_err(std::io::Error::other)?;
            if !matches!(session.backend(), "vulkan" | "auto") {
                return Err(std::io::Error::other("Vulkan not allowed by MAGE device lease"));
            }
        }
        Ok(())
    }

    /// Explicitly scoped workers share admission between device implementations.
    /// Standalone kernel tests without an engine lease use the device's own limits.
    #[cfg(feature = "vulkan")]
    pub(crate) fn scratch(bytes: u64) -> std::io::Result<Option<crate::memory::Reservation<'static>>> {
        if env::var_os("ARCANA_VRAM_GIB").is_none() {
            return Ok(None);
        }
        let session = Self::current().map_err(std::io::Error::other)?;
        session.budget().reserve(bytes).map(Some).map_err(std::io::Error::other)
    }

    pub fn enter() -> Result<Self, String> {
        Self::current().cloned()
    }

    /// One lease per worker process, shared by model code and backend threads.
    /// Host slots are independent and constructed explicitly via `new`.
    pub fn current() -> Result<&'static Self, String> {
        static SESSION: std::sync::OnceLock<Result<Session, String>> = std::sync::OnceLock::new();
        SESSION.get_or_init(Self::from_env).as_ref().map_err(Clone::clone)
    }

    fn from_env() -> Result<Self, String> {
        let gib = match env::var("ARCANA_VRAM_GIB") {
            Ok(v) => v.parse().map_err(|_| "Invalid VRAM budget")?,
            Err(env::VarError::NotPresent) => 0,
            Err(_) => return Err("Invalid VRAM budget".into()),
        };
        let backend = match env::var("MAGE_BACKEND") {
            Ok(backend) => backend,
            Err(env::VarError::NotPresent) => "auto".into(),
            Err(_) => return Err("Invalid backend".into()),
        };
        let mut session = Self::new(gib, backend.clone())?;
        if Self::current_gib().is_none() {
            session.backend = backend;
        }
        Ok(session)
    }

    fn new(gib: u32, backend: String) -> Result<Self, String> {
        if !matches!(
            backend.as_str(),
            "auto" | "cpu" | "cuda" | "vulkan"
        ) {
            return Err(format!("Unknown inference backend: {backend}"));
        }
        let gib = if backend == "cpu" { 0 } else { gib };
        Ok(Self {
            gib,
            backend: match (gib, backend.as_str()) {
                (0, _) => "cpu".into(),
                (_, "auto") => "vulkan".into(),
                _ => backend,
            },
            budget: Arc::new(Budget::new(u64::from(gib) << 30)),
        })
    }

    pub fn gib(&self) -> u32 {
        self.gib
    }
    pub fn budget(&self) -> &Budget {
        &self.budget
    }
    pub fn backend(&self) -> &str {
        &self.backend
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Package {
    version: u32,
    executable: String,
    operations: BTreeMap<String, Operation>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Operation {
    args: Vec<Arg>,
    #[serde(default)]
    params: BTreeMap<String, String>,
    weights: Option<bool>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Arg {
    Token(String),
    Group {
        #[serde(rename = "if")]
        when: Option<String>,
        unless: Option<String>,
        args: Vec<Arg>,
    },
}

struct Binding {
    exe: PathBuf,
    binary_sha256: Option<String>,
    weights: Option<PathBuf>,
    session: Session,
    op: Operation,
}

pub struct Host {
    root: PathBuf,
    registry: BTreeMap<String, Binding>,
}

fn simple(name: &str) -> bool {
    !name.is_empty()
        && !name.starts_with('.')
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"-_.".contains(&b))
}

fn error(e: impl std::fmt::Display) -> String {
    e.to_string()
}

#[derive(Deserialize)]
struct Provenance {
    version: u32,
    executable: String,
    binary_sha256: String,
    backend_sha256: String,
    manifest_sha256: String,
}

fn verify_file(path: &Path, expected: &str) -> Result<(), String> {
    let mut hash = Sha256::new();
    std::io::copy(&mut fs::File::open(path).map_err(error)?, &mut hash).map_err(error)?;
    if format!("{:x}", hash.finalize()) != expected {
        return Err(format!("MAGE package digest mismatch: {}", path.display()));
    }
    Ok(())
}

impl Host {
    pub fn from_env(gib: u32) -> Result<Self, String> {
        let root = env::var_os("MAGE_PACKAGES")
            .map(PathBuf::from)
            .or_else(|| {
                env::var_os("HOME")
                    .map(|p| PathBuf::from(p).join(".local/share/mage-inference/packages"))
            })
            .ok_or("Set MAGE_PACKAGES to the installed model package directory")?;
        Self::load(&root, gib)
    }

    pub fn load(root: &Path, gib: u32) -> Result<Self, String> {
        let root = root
            .canonicalize()
            .map_err(|e| format!("MAGE packages {}: {e}", root.display()))?;
        let mut registry = BTreeMap::new();
        for entry in fs::read_dir(&root).map_err(error)? {
            let dir = entry.map_err(error)?.path();
            let path = dir.join("mage-package.json");
            if !path.is_file() || dir.file_name().unwrap().to_string_lossy().starts_with('.') {
                continue;
            }
            let manifest = fs::read(&path).map_err(error)?;
            let pkg: Package = serde_json::from_slice(&manifest)
                .map_err(|e| format!("{}: {e}", path.display()))?;
            if pkg.version != 1 || !simple(&pkg.executable) {
                return Err(format!("Invalid package {}", path.display()));
            }
            let exe = dir.join("bin").join(&pkg.executable);
            if !exe.is_file() {
                continue;
            }
            let backend = match fs::read_to_string(dir.join("backend")) {
                Ok(v) => v,
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => "auto".to_owned(),
                Err(e) => return Err(error(e)),
            };
            let binary_sha256 = match fs::read(dir.join("provenance.json")) {
                Ok(bytes) => {
                    let record: Provenance = serde_json::from_slice(&bytes).map_err(error)?;
                    if record.version != 1 || record.executable != pkg.executable
                        || record.manifest_sha256 != format!("{:x}", Sha256::digest(&manifest))
                        || record.backend_sha256 != format!("{:x}", Sha256::digest(backend.as_bytes()))
                    {
                        return Err(format!("MAGE package metadata mismatch: {}", dir.display()));
                    }
                    Some(record.binary_sha256)
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound
                    && (cfg!(debug_assertions) || env::var_os("MAGE_ALLOW_UNPINNED").as_deref() == Some(std::ffi::OsStr::new("1"))) => None,
                Err(e) => return Err(format!("MAGE package provenance {}: {e}", dir.display())),
            };
            let backend = backend.trim().to_owned();
            for (name, op) in pkg.operations {
                let weights = op.weights.unwrap_or(true).then(|| dir.join("weights"));
                if weights.as_ref().is_some_and(|p| !p.exists()) {
                    continue;
                }
                let binding = Binding {
                    exe: exe.clone(),
                    binary_sha256: binary_sha256.clone(),
                    weights,
                    session: Session::new(gib, backend.clone())?,
                    op,
                };
                if !simple(&name) || registry.insert(name.clone(), binding).is_some() {
                    return Err(format!("Invalid or duplicate operation: {name}"));
                }
            }
        }
        Ok(Self { root, registry })
    }

    pub fn operations(&self) -> Vec<String> {
        self.registry.keys().cloned().collect()
    }

    pub fn run(
        &self,
        job: Job,
        cancel: &AtomicBool,
        status: &dyn Fn(String),
    ) -> Result<Files, String> {
        let binding = self.registry.get(&job.operation).ok_or_else(|| {
            format!(
                "{} is not installed or is missing its weights",
                job.operation
            )
        })?;
        self.execute(&job.operation, binding, &binding.session, cancel, status, None, |dir, cmd| {
            binding.op.prepare(&job, dir, cmd)
        })
    }

    fn execute(
        &self,
        operation: &str,
        binding: &Binding,
        session: &Session,
        cancel: &AtomicBool,
        status: &dyn Fn(String),
        stderr_line: Option<LineHandler>,
        prepare: impl FnOnce(&Path, &mut Command) -> Result<BTreeSet<String>, String>,
    ) -> Result<Files, String> {
        let tmp = tempfile::tempdir().map_err(error)?;
        let dir = tmp.path().canonicalize().map_err(error)?;
        if let Some(expected) = &binding.binary_sha256 {
            verify_file(&binding.exe, expected)?;
        }
        let mut cmd = Command::new(&binding.exe);
        cmd.current_dir(&dir)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        for (key, _) in env::vars_os() {
            let name = key.to_string_lossy().to_ascii_uppercase();
            if name.contains("TOKEN")
                || name.contains("SECRET")
                || name.contains("PASSWORD")
                || name.contains("API_KEY")
                || name.starts_with("MAGE_")
            {
                cmd.env_remove(key);
            }
        }
        cmd.env("ARCANA_VRAM_GIB", session.gib.to_string())
            .env("MAGE_BACKEND", &session.backend)
            .env(
                "ARCANA_GENERATOR_Q4",
                env::var("ARCANA_GENERATOR_Q4").unwrap_or_else(|_| "0".into()),
            )
            .env("HF_HUB_OFFLINE", "1");
        if let Some(weights) = &binding.weights {
            cmd.arg("--weights").arg(weights);
        }
        let outputs = prepare(&dir, &mut cmd)?;
        // A file lease covers multiple clients and local Studio instances as well
        // as the daemon. The worker inherits only its assigned budget.
        let lock = fs::OpenOptions::new()
            .read(true)
            .open(&self.root)
            .map_err(error)?;
        status("Waiting for inference device".into());
        loop {
            if cancel.load(Ordering::Relaxed) {
                return Err("Cancelled".into());
            }
            match fs2::FileExt::try_lock_exclusive(&lock) {
                Ok(()) => break,
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    thread::sleep(Duration::from_millis(50))
                }
                Err(e) => return Err(error(e)),
            }
        }
        let _lease = session
            .budget
            .reserve(u64::from(session.gib) << 30)
            .map_err(error)?;
        status(format!("Running {operation}"));
        if cancel.load(Ordering::Relaxed) {
            return Err("Cancelled".into());
        }
        let stdout = launch(cmd, cancel, status, session, stderr_line)?;
        let mut remaining = (512usize << 20) - stdout.len();
        let mut files = Files::from([("stdout".into(), stdout)]);
        for name in outputs {
            let path = dir.join(&name);
            let meta = path
                .symlink_metadata()
                .map_err(|e| format!("Missing {name}: {e}"))?;
            if !meta.is_file() || meta.len() == 0 || meta.len() > remaining as u64 {
                return Err(format!("Invalid output {name}"));
            }
            let bytes = fs::read(path).map_err(error)?;
            remaining -= bytes.len();
            files.insert(name, bytes);
        }
        Ok(files)
    }
}

impl Operation {
    fn prepare(
        &self,
        job: &Job,
        dir: &Path,
        cmd: &mut Command,
    ) -> Result<BTreeSet<String>, String> {
        let params = job.params.as_object().ok_or("Expected parameter object")?;
        if params.keys().any(|key| !self.params.contains_key(key)) {
            return Err("Unknown package parameter".into());
        }
        for (key, kind) in &self.params {
            if kind.ends_with('?') && !params.contains_key(key) {
                continue;
            }
            let v = params.get(key).ok_or_else(|| format!("Missing {key}"))?;
            let valid = match kind.strip_suffix('?').unwrap_or(kind) {
                "string" => v
                    .as_str()
                    .is_some_and(|s| s.len() <= 65536 && !s.contains('\0')),
                "u32" => v.as_u64().is_some_and(|n| n <= u32::MAX as u64),
                "u64" => v.is_u64(),
                "f32" => v.as_f64().is_some_and(|n| (n as f32).is_finite()),
                "bool" => v.is_boolean(),
                _ => false,
            };
            if !valid {
                return Err(format!("Invalid {key}: expected {kind}"));
            }
        }
        let mut outputs = BTreeSet::new();
        let mut inputs = BTreeSet::new();
        let mut stack: Vec<_> = self.args.iter().rev().collect();
        while let Some(arg) = stack.pop() {
            let token = match arg {
                Arg::Token(s) => s,
                Arg::Group { when, unless, args } => {
                    let key = when
                        .as_ref()
                        .or(unless.as_ref())
                        .ok_or("Missing condition")?;
                    let enabled = if self.params.contains_key(key) {
                        params.get(key).is_some_and(|v| v.as_bool().unwrap_or(true))
                    } else {
                        job.inputs.contains_key(key)
                    };
                    if enabled == when.is_some() {
                        stack.extend(args.iter().rev());
                    }
                    continue;
                }
            };
            if let Some(k) = token.strip_prefix('$') {
                let v = params.get(k).ok_or("Unknown package parameter")?;
                let text = v
                    .as_str()
                    .map(str::to_owned)
                    .unwrap_or_else(|| v.to_string());
                if text.starts_with('-') && v.is_string() {
                    return Err(format!("Option-like value for {k}"));
                }
                cmd.arg(text);
            } else if let Some(name) = token.strip_prefix(['@', '!']) {
                if !simple(name) || name == "stdout" {
                    return Err("Invalid artifact name".into());
                }
                if token.starts_with('@') {
                    if !job.inputs.contains_key(name) {
                        return Err(format!("Missing input {name}"));
                    }
                    inputs.insert(name.to_owned());
                } else {
                    outputs.insert(name.to_owned());
                }
                cmd.arg(dir.join(name));
            } else {
                cmd.arg(token);
            }
        }
        if inputs.len() != job.inputs.len() || !inputs.is_disjoint(&outputs) {
            return Err("Unexpected or conflicting inputs".into());
        }
        for (name, bytes) in &job.inputs {
            fs::write(dir.join(name), bytes).map_err(error)?;
        }
        Ok(outputs)
    }
}

type LineHandler = Box<dyn Fn(&str) + Send>;

fn launch(
    mut cmd: Command,
    cancel: &AtomicBool,
    status: &dyn Fn(String),
    session: &Session,
    stderr_line: Option<LineHandler>,
) -> Result<Vec<u8>, String> {
    #[cfg(unix)]
    std::os::unix::process::CommandExt::process_group(&mut cmd, 0);
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::process::CommandExt;
        let parent = std::process::id();
        // SAFETY: only async-signal-safe syscall wrappers between fork and exec.
        unsafe {
            cmd.pre_exec(move || {
                unsafe extern "C" {
                    fn prctl(option: i32, ...) -> i32;
                    fn getppid() -> i32;
                }
                // PR_SET_PDEATHSIG, SIGKILL. Also close the pre-prctl race.
                if prctl(1, 9usize, 0usize, 0usize, 0usize) != 0 {
                    return Err(std::io::Error::last_os_error());
                }
                if getppid() as u32 != parent {
                    return Err(std::io::Error::from_raw_os_error(3));
                }
                Ok(())
            });
        }
    }
    let tracing = env::var("MAGE_TRACE").as_deref() == Ok("1");
    if tracing {
        cmd.env("MAGE_TRACE", "1");
    }
    let mut child = cmd.spawn().map_err(error)?;
    let mut monitor = tracing.then(|| trace::Monitor::new(child.id()));
    let stdout = child.stdout.take().unwrap();
    let stderr = child.stderr.take().unwrap();
    let output = thread::spawn(move || {
        let mut buf = Vec::new();
        stdout
            .take((8 << 20) + 1)
            .read_to_end(&mut buf)
            .map(|_| buf)
    });
    let (tx, rx) = std::sync::mpsc::sync_channel(128);
    let logs = thread::spawn(move || {
        let mut tail = String::new();
        let mut counters = trace::Counters::default();
        for line in BufReader::new(stderr).lines().map_while(Result::ok) {
            if let Some(ref handle) = stderr_line {
                handle(&line);
            }
            if let Some(record) = line.strip_prefix("MAGE_TRANSFER ") {
                counters.record(record);
            } else if let Some(record) = line.strip_prefix("ARCANA_PROGRESS|") {
                let mut fields = record.split('|');
                if let (Some(stage), Some(done), Some(total)) = (
                    fields.next(),
                    fields.next().and_then(|s| s.parse::<u64>().ok()),
                    fields.next().and_then(|s| s.parse::<u64>().ok()),
                ) {
                    if total > 0 && done <= total {
                        let _ =
                            tx.try_send(format!("{stage} · {}%", done.saturating_mul(100) / total));
                    }
                }
            } else if !line.is_empty() {
                tail = line.chars().take(1024).collect();
            }
        }
        (tail, counters)
    });
    let exit = loop {
        if let Some(monitor) = &mut monitor {
            monitor.sample();
        }
        for message in rx.try_iter() {
            status(message);
        }
        if cancel.load(Ordering::Relaxed) {
            terminate(&mut child);
            return Err("Cancelled".into());
        }
        match child.try_wait() {
            Ok(Some(exit)) => break exit,
            Ok(None) => thread::sleep(Duration::from_millis(25)),
            Err(e) => {
                terminate(&mut child);
                return Err(error(e));
            }
        }
    };
    let (tail, counters) = logs.join().map_err(|_| "Worker log reader failed")?;
    for message in rx {
        status(message);
    }
    if let Some(monitor) = monitor {
        status(monitor.report(session, counters));
    }
    let bytes = output
        .join()
        .map_err(|_| "Worker output reader failed")?
        .map_err(error)?;
    if !exit.success() {
        return Err(format!("Worker failed ({exit}): {tail}"));
    }
    if bytes.len() > 8 << 20 {
        return Err("Worker stdout exceeded limit".into());
    }
    Ok(bytes)
}

fn terminate(child: &mut std::process::Child) {
    // Include child encoders such as ffmpeg. The group leader is still
    // unreaped, so its PID cannot have been reassigned to another process.
    #[cfg(unix)]
    {
        unsafe extern "C" {
            fn kill(pid: i32, signal: i32) -> i32;
        }
        // SAFETY: the child was launched in its own Unix process group.
        unsafe {
            kill(-(child.id() as i32), 9);
        }
    }
    let _ = child.kill();
    let _ = child.wait();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reject_invalid_jobs_before_staging_inputs() {
        let op: Operation = serde_json::from_str(
            r#"{"args":["@image.png","$prompt","!out.png"],"params":{"prompt":"string"}}"#,
        )
        .unwrap();
        let tmp = tempfile::tempdir().unwrap();
        let mut job = Job {
            operation: "example".into(),
            params: serde_json::json!({"prompt":"--weights"}),
            inputs: Files::from([("image.png".into(), vec![0])]),
        };
        let check = |job: &Job| op.prepare(job, tmp.path(), &mut Command::new("worker"));
        assert!(check(&job).is_err());
        job.params = serde_json::json!({"prompt":42});
        assert!(check(&job).is_err());
        job.params = serde_json::json!({"prompt":"hello"});
        job.inputs.insert("../escape".into(), vec![0]);
        assert!(check(&job).is_err());
        assert!(tmp.path().read_dir().unwrap().next().is_none());
        job.inputs.remove("../escape");
        assert!(check(&job).unwrap().contains("out.png"));
    }

    #[test]
    fn optional_seed_checks_type_and_presence_including_zero() {
        let op: Operation = serde_json::from_str(
            r#"{"args":[{"if":"seed","args":["--seed","$seed"]},"!result.json"],"params":{"seed":"u64?"}}"#,
        ).unwrap();
        let tmp = tempfile::tempdir().unwrap();
        let args = |params| {
            let job = Job { operation: "test.run".into(), params, inputs: Files::new() };
            let mut cmd = Command::new("worker");
            op.prepare(&job, tmp.path(), &mut cmd)?;
            Ok::<_, String>(cmd.get_args().map(|s| s.to_string_lossy().into_owned()).collect::<Vec<_>>())
        };
        assert_eq!(args(serde_json::json!({})).unwrap().len(), 1);
        assert_eq!(&args(serde_json::json!({"seed":0})).unwrap()[..2], ["--seed", "0"]);
        for bad in [serde_json::json!({"seed":null}), serde_json::json!({"seed":-1}), serde_json::json!({"other":42})] {
            assert!(args(bad).is_err());
        }
    }

    #[test]
    fn all_backend_threads_share_worker_lease() {
        let session = Session::enter().unwrap();
        std::thread::spawn(move || {
            assert!(std::ptr::eq(session.budget(), Session::current().unwrap().budget()));
        }).join().unwrap();
    }

    #[test]
    fn zero_budget_disables_acceleration() {
        let session = Session::new(0, "auto".into()).unwrap();
        assert_eq!(Session::new(16, "auto".into()).unwrap().backend(), "vulkan");
        assert_eq!(session.backend(), "cpu");
        assert!(session.budget().reserve(1).is_err());
        assert_eq!(Session::new(16, "cpu".into()).unwrap().gib(), 0);
    }

    #[test]
    fn package_integrity_is_checked_at_load_and_before_execution() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().join("test");
        fs::create_dir_all(dir.join("bin")).unwrap();
        let exe = dir.join("bin/test");
        let manifest = br#"{"version":1,"executable":"test","operations":{"test.run":{"args":[],"weights":false}}}"#;
        let digest = |bytes: &[u8]| format!("{:x}", Sha256::digest(bytes));
        fs::write(&exe, b"original").unwrap();
        fs::write(dir.join("mage-package.json"), manifest).unwrap();
        fs::write(dir.join("backend"), b"auto\n").unwrap();
        let provenance = serde_json::json!({
            "version": 1, "executable": "test",
            "backend_sha256": digest(b"auto\n"),
            "binary_sha256": digest(b"original"),
            "manifest_sha256": digest(manifest)
        });
        fs::write(dir.join("provenance.json"), provenance.to_string()).unwrap();
        let host = Host::load(tmp.path(), 0).unwrap();
        fs::write(&exe, b"altered").unwrap();
        let job = Job { operation: "test.run".into(), params: serde_json::json!({}), inputs: Files::new() };
        let err = host.run(job, &AtomicBool::new(false), &|_| {}).unwrap_err();
        assert!(err.contains("digest mismatch"), "{err}");
        fs::write(dir.join("backend"), b"cpu\n").unwrap();
        assert!(Host::load(tmp.path(), 0).is_err());
    }
}
