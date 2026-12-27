use crate::{
    POLL, Service,
    config::Backend,
    store::{Work, failure, now},
};
use mage_inference_protocol::{Asset, Failure, Job, PNG, Progress, State, Submission, inspect_png};
use std::{
    fs::{self, File},
    io,
    os::fd::AsRawFd,
    path::Path,
    process::Stdio,
    sync::Arc,
    time::{Duration, Instant},
};
use tokio::{io::AsyncReadExt, process::Command, sync::watch};
use tokio_util::sync::CancellationToken;

pub async fn dispatch(s: Arc<Service>, stop: CancellationToken) -> anyhow::Result<()> {
    while !stop.is_cancelled() {
        let next = {
            let db = s.store();
            let next = db.next()?;
            if let Some((request, mut job)) = next {
                job.state = State::Running;
                if let (Work::Image(_), Some(worker)) = (&request, &s.config.ideogram) {
                    job.worker_revision = Some(worker.worker_revision.clone());
                    job.weights_identity = Some(worker.weights_identity.clone());
                }
                db.save(&job)?;
                Some((request, job))
            } else {
                None
            }
        };
        if let Some((request, mut job)) = next {
            let outcome = match request {
                Work::Image(request) => run(&s, &stop, &request, &mut job).await,
                Work::Operation(frame) => crate::operations::run(&s, &stop, frame, &mut job).await,
            };
            s.store().finish(job, outcome)?;
        } else {
            tokio::select! {
                _ = s.wake.notified() => {},
                _ = stop.cancelled() => {},
                _ = tokio::time::sleep(Duration::from_secs(1)) => {},
            }
        }
    }
    Ok(())
}

fn millis(elapsed: Duration) -> u64 {
    elapsed.as_millis() as u64
}

fn parse(line: &[u8]) -> Option<Progress> {
    let mut fields = std::str::from_utf8(line)
        .ok()?
        .trim_end()
        .strip_prefix("ARCANA_PROGRESS|Denoise ")?
        .split('|');
    // Report only the pinned worker's numeric stages, not arbitrary stderr.
    let (step, steps) = fields.next()?.split_once('/')?;
    let (step, steps): (u32, u32) = (step.parse().ok()?, steps.parse().ok()?);
    let done = fields.next()?.parse().ok()?;
    let total = fields.next()?.parse().ok()?;
    (fields.next().is_none() && total > 0 && done <= total && (1..=steps).contains(&step)).then(
        || Progress {
            stage: format!("Denoise {step}/{steps}"),
            done,
            total,
        },
    )
}

#[derive(Default)]
struct Report {
    first_progress: Option<Instant>,
    progress: Option<Progress>,
    oom: bool,
}

async fn progress(mut stderr: tokio::process::ChildStderr, send: watch::Sender<Report>) {
    let mut block = [0; 4096];
    let mut line = Vec::new();
    let mut oversized = false;
    while let Ok(n @ 1..) = stderr.read(&mut block).await {
        for &byte in &block[..n] {
            if byte == b'\n' {
                if !oversized && let Some(event) = parse(&line) {
                    send.send_modify(|report| {
                        report.first_progress.get_or_insert_with(Instant::now);
                        report.progress = Some(event);
                    });
                }
                line.clear();
                oversized = false;
            } else if line.len() < 2048 {
                line.push(byte);
                if line.ends_with(b"out of memory")
                    || line.ends_with(b"Out of memory")
                    || line.ends_with(b"OUT_OF_DEVICE_MEMORY")
                    || line.ends_with(b"hipErrorOutOfMemory")
                    || line.ends_with(b"HSA_STATUS_ERROR_OUT_OF_RESOURCES")
                {
                    send.send_modify(|report| report.oom = true);
                }
            } else {
                oversized = true;
            }
        }
    }
}

fn output_error(_: impl std::fmt::Display) -> Failure {
    failure(
        "invalid_output",
        "worker did not produce a valid publishable PNG",
    )
}

async fn run(
    s: &Service,
    stop: &CancellationToken,
    request: &Submission,
    job: &mut Job,
) -> Result<Asset, Failure> {
    let worker = s
        .config
        .ideogram
        .as_ref()
        .ok_or_else(|| failure("not_ready", "v1 worker disabled"))?;
    if !worker.provisioned() {
        return Err(failure("not_ready", "install the worker and local weights"));
    }
    let budget = worker
        .budget()
        .map_err(|message| failure("vram_unavailable", message))?;
    job.vram_budget_gib = Some(budget);
    let (dir, lease_fd) = {
        let db = s.store();
        let current = db.load(job.job_id, None).map_err(output_error)?;
        if current.is_some_and(|j| j.cancel_requested) {
            return Err(failure("cancelled", "cancelled by owner"));
        }
        db.save(job).map_err(output_error)?;
        (
            db.prepare_output(job.job_id).map_err(output_error)?,
            db.lease.as_raw_fd(),
        )
    };
    let temp = dir.join("worker.png");
    let Params {
        width,
        height,
        steps,
        seed,
    } = job.parameters;
    let mut cmd = Command::new(&worker.executable);
    cmd.arg("--weights")
        .arg(&worker.weights)
        .arg(format!("--prompt={}", request.prompt))
        .arg("--seed")
        .arg(seed.to_string())
        .arg("--width")
        .arg(width.to_string())
        .arg("--height")
        .arg(height.to_string())
        .arg("--steps")
        .arg(steps.to_string())
        .arg("--output")
        .arg(&temp)
        .env_clear()
        .env("HF_HUB_OFFLINE", "1")
        .env("TRANSFORMERS_OFFLINE", "1")
        .env("ARCANA_GENERATOR_Q4", "1")
        .env("ARCANA_VRAM_GIB", budget.to_string())
        .env(
            "ARCANA_Q4_ROCM",
            if matches!(worker.backend, Backend::Rocm) {
                "1"
            } else {
                "0"
            },
        )
        .env(
            "ARCANA_Q4_VULKAN",
            if matches!(worker.backend, Backend::Vulkan) {
                "1"
            } else {
                "0"
            },
        )
        .current_dir(&dir)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .process_group(0)
        .kill_on_drop(true);
    if matches!(worker.backend, Backend::Rocm) {
        cmd.env("ROCR_VISIBLE_DEVICES", worker.gpu_index.to_string());
    }
    for key in [
        "LD_LIBRARY_PATH",
        "VK_DRIVER_FILES",
        "VK_ICD_FILENAMES",
        "MESA_VK_DEVICE_SELECT",
        "MESA_VK_DEVICE_SELECT_FORCE_DEFAULT_DEVICE",
        "XDG_RUNTIME_DIR",
    ] {
        if let Some(value) = std::env::var_os(key) {
            cmd.env(key, value);
        }
    }
    let parent = std::process::id() as libc::pid_t;
    // SAFETY: only async-signal-safe syscalls in the child. The held file
    // description fences a new server until this worker is actually gone,
    // even if the server was SIGKILLed.
    unsafe {
        cmd.pre_exec(move || {
            if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL) < 0
                || libc::fcntl(lease_fd, libc::F_SETFD, 0) < 0
            {
                return Err(io::Error::last_os_error());
            }
            if libc::getppid() != parent {
                return Err(io::Error::from_raw_os_error(libc::ESRCH));
            }
            Ok(())
        });
    }
    let started = Instant::now();
    let mut child = cmd
        .spawn()
        .map_err(|_| failure("worker_start", "cannot start the configured worker"))?;
    let pid = child.id().expect("new child") as libc::pid_t;
    let (send, mut latest) = watch::channel(Report::default());
    let mut reader = tokio::spawn(progress(child.stderr.take().expect("piped stderr"), send));
    let deadline = started + Duration::from_secs(s.config.timeout_seconds);
    let mut interval = tokio::time::interval(POLL);
    let outcome = loop {
        let cancelled = s
            .store()
            .load(job.job_id, None)
            .map(|row| row.is_some_and(|j| j.cancel_requested));
        let reason = if stop.is_cancelled() {
            Some(failure(
                "interrupted",
                "server stopped while the worker was running",
            ))
        } else if Instant::now() >= deadline {
            Some(failure("timeout", "worker exceeded its time limit"))
        } else {
            match cancelled {
                Ok(true) => Some(failure("cancelled", "cancelled by owner")),
                Ok(false) => None,
                Err(_) => Some(failure("internal", "could not read worker state")),
            }
        };
        if let Some(reason) = reason {
            terminate(pid, &mut child).await;
            break Err(reason);
        }
        let peak = worker.vram_used();
        job.timings.peak_device_vram_bytes = job.timings.peak_device_vram_bytes.max(peak);
        if latest.has_changed().unwrap_or(true) {
            let event = latest.borrow_and_update().progress.clone();
            if let Some(event) = event
                && save_progress(s, job.job_id, event).is_err()
            {
                terminate(pid, &mut child).await;
                break Err(failure("internal", "could not save worker progress"));
            }
        }
        match child.try_wait() {
            Ok(Some(exit)) if exit.success() => break Ok(()),
            Ok(Some(_)) => {
                break Err(failure(
                    "worker_failed",
                    "worker exited unsuccessfully; check local weights and accelerator configuration",
                ));
            }
            Ok(None) => {}
            Err(_) => {
                terminate(pid, &mut child).await;
                break Err(failure("worker_wait", "could not wait for the worker"));
            }
        }
        tokio::select! {
            _ = interval.tick() => {},
            _ = stop.cancelled() => {},
        }
    };
    let ended = Instant::now();
    if tokio::time::timeout(POLL, &mut reader).await.is_err() {
        reader.abort();
        let _ = reader.await;
    }
    let report = latest.borrow();
    if let Some(event) = report.progress.clone() {
        save_progress(s, job.job_id, event).map_err(output_error)?;
    }
    job.timings.worker_ms = Some(millis(ended - started));
    job.timings.worker_startup_ms = report.first_progress.map(|first| millis(first - started));
    job.timings.generation_ms = report
        .first_progress
        .map(|first| millis(ended.saturating_duration_since(first)));
    if outcome.as_ref().is_err_and(|f| f.code == "worker_failed") && report.oom {
        return Err(failure(
            "out_of_memory",
            "worker ran out of memory; review free VRAM, reserve and cap",
        ));
    }
    outcome?;
    publish(&dir, job, s.config.result_ttl_seconds).map_err(output_error)
}

use mage_inference_protocol::Parameters as Params;

pub(crate) fn save_progress(
    s: &Service,
    id: mage_inference_protocol::Id,
    event: Progress,
) -> anyhow::Result<()> {
    let db = s.store();
    if let Some(mut current) = db.load(id, None)? {
        current.progress = Some(event);
        db.save(&current)?;
    }
    Ok(())
}

async fn terminate(pid: libc::pid_t, child: &mut tokio::process::Child) {
    // SAFETY: the child is still ours and unreaped; negative PID targets its
    // private process group.
    unsafe {
        libc::kill(-pid, libc::SIGKILL);
    }
    let _ = child.start_kill();
    let _ = child.wait().await;
}

fn publish(dir: &Path, job: &Job, ttl: u64) -> anyhow::Result<Asset> {
    let temp = dir.join("worker.png");
    anyhow::ensure!(temp.symlink_metadata()?.is_file(), "not a regular file");
    let file = File::open(&temp)?;
    let (byte_length, sha256) = inspect_png(&file, job.parameters)?;
    file.sync_all()?;
    fs::rename(temp, dir.join("result.png"))?;
    File::open(dir)?.sync_all()?;
    Ok(Asset {
        media_type: PNG.into(),
        byte_length,
        sha256,
        expires_unix_ms: now() + ttl * 1000,
    })
}
