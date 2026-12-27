use crate::{
    POLL, Service,
    config::Backend,
    store::{Work, failure, now},
};
use mage_inference::runtime::{Host, ideogram::{Adapter, Request}};
use mage_inference_protocol::{Asset, Failure, Job, PNG, Progress, State, Submission, inspect_png};
use std::{
    fs::{self, File},
    path::Path,
    sync::{Arc, atomic::{AtomicBool, Ordering}},
    time::{Duration, Instant},
};
use tokio::sync::watch;
use tokio_util::sync::CancellationToken;

pub(super) fn adapter(config: &crate::Config, host: Option<Arc<Host>>) -> Option<Adapter> {
    let worker = config.ideogram.as_ref()?;
    // Never fall back to a separately configured binary on package errors.
    if std::env::var_os("MAGE_PACKAGES").is_some() {
        return host.map(Adapter::installed);
    }
    let backend = match worker.backend {
        Backend::Rocm => "rocm",
        Backend::Vulkan => "vulkan",
    };
    Adapter::legacy(config.state_dir.clone(), worker.executable.clone(), worker.weights.clone(),
        backend.into(), worker.vram_cap_gib as u32).ok()
}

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

fn progress(line: &str, send: &watch::Sender<Report>) {
    if line.len() <= 2048 && let Some(event) = parse(line.as_bytes()) {
        send.send_modify(|report| {
            report.first_progress.get_or_insert_with(Instant::now);
            report.progress = Some(event);
        });
    }
    if ["out of memory", "Out of memory", "OUT_OF_DEVICE_MEMORY",
        "hipErrorOutOfMemory", "HSA_STATUS_ERROR_OUT_OF_RESOURCES"]
        .iter().any(|marker| line.contains(marker)) {
        send.send_modify(|report| report.oom = true);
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
    let adapter = s.ideogram.clone().filter(|a| a.ready())
        .ok_or_else(|| failure("not_ready", "install the worker and local weights"))?;
    let budget = worker
        .budget()
        .map_err(|message| failure("vram_unavailable", message))?;
    job.vram_budget_gib = Some(budget);
    let (dir, lease) = {
        let db = s.store();
        let current = db.load(job.job_id, None).map_err(output_error)?;
        if current.is_some_and(|j| j.cancel_requested) {
            return Err(failure("cancelled", "cancelled by owner"));
        }
        db.save(job).map_err(output_error)?;
        (
            db.prepare_output(job.job_id).map_err(output_error)?,
            db.lease.try_clone().map_err(output_error)?,
        )
    };
    let temp = dir.join("worker.png");
    let Params {
        width,
        height,
        steps,
        seed,
    } = job.parameters;
    let request = Request {
        prompt: request.prompt.clone(), seed, width, height, steps,
        gib: budget as u32, gpu_index: worker.gpu_index, lease,
    };
    let started = Instant::now();
    let (send, mut latest) = watch::channel(Report::default());
    let cancel = Arc::new(AtomicBool::new(false));
    let signal = cancel.clone();
    let mut task = tokio::task::spawn_blocking(move || {
        adapter.generate(request, &signal, move |line| progress(line, &send))
    });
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
            cancel.store(true, Ordering::Release);
            let _ = task.await;
            break Err(reason);
        }
        let peak = worker.vram_used();
        job.timings.peak_device_vram_bytes = job.timings.peak_device_vram_bytes.max(peak);
        if latest.has_changed().unwrap_or(true) {
            let event = latest.borrow_and_update().progress.clone();
            if let Some(event) = event
                && save_progress(s, job.job_id, event).is_err()
            {
                cancel.store(true, Ordering::Release);
                let _ = task.await;
                break Err(failure("internal", "could not save worker progress"));
            }
        }
        tokio::select! {
            result = &mut task => break match result {
                Ok(Ok(bytes)) => fs::write(&temp, bytes).map_err(output_error),
                Ok(Err(e)) if e.contains("worker.png") => Err(output_error(e)),
                _ => Err(failure("worker_failed", "worker exited unsuccessfully; check local weights and accelerator configuration")),
            },
            _ = interval.tick() => {},
            _ = stop.cancelled() => {},
        }
    };
    let ended = Instant::now();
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
