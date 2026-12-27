use anyhow::{Context, Result, ensure};
use mage_inference_protocol::{Asset, Failure, Id, Job, Parameters, State, Submission, Timings};
use rusqlite::types::Value;
use rusqlite::{Connection, OptionalExtension, params};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File, OpenOptions},
    os::unix::fs::{DirBuilderExt, OpenOptionsExt, PermissionsExt},
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};

pub fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

pub struct Store {
    pub(super) db: Connection,
    root: PathBuf,
    // This file description is inherited by the worker. Never unlink it.
    pub lease: File,
}

pub enum Admission {
    Accepted(Id),
    Conflict,
    Full,
    Quota,
    Unavailable,
}

impl Store {
    pub fn open(root: &Path) -> Result<Self> {
        if !root.exists() {
            fs::DirBuilder::new()
                .mode(0o700)
                .create(root)
                .context("create state directory")?;
        }
        let meta = root.symlink_metadata()?;
        ensure!(
            meta.is_dir() && meta.permissions().mode() & 0o077 == 0,
            "state_dir must be a private directory (0700)"
        );
        let lease = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .mode(0o600)
            .open(root.join("worker.lock"))?;
        fs2::FileExt::try_lock_exclusive(&lease)
            .context("another service or orphan worker still holds the state lease")?;
        let jobs = root.join("jobs");
        if !jobs.exists() {
            fs::DirBuilder::new().mode(0o700).create(&jobs)?;
            File::open(root)?.sync_all()?;
        }
        let db = Connection::open(root.join("jobs.sqlite3"))?;
        db.execute_batch(
            "PRAGMA journal_mode = WAL;
             PRAGMA synchronous = FULL;
             PRAGMA foreign_keys = ON;
             CREATE TABLE IF NOT EXISTS uploads(
                owner TEXT, request TEXT, digest TEXT NOT NULL, total INTEGER NOT NULL,
                offset INTEGER NOT NULL, expires INTEGER NOT NULL, PRIMARY KEY(owner,request)
             );
             CREATE TABLE IF NOT EXISTS chunks(
                owner TEXT, request TEXT, start INTEGER, body BLOB NOT NULL,
                PRIMARY KEY(owner,request,start),
                FOREIGN KEY(owner,request) REFERENCES uploads(owner,request) ON DELETE CASCADE
             );
             CREATE TABLE IF NOT EXISTS jobs (
                 sequence INTEGER PRIMARY KEY,
                 id TEXT NOT NULL UNIQUE,
                 owner TEXT NOT NULL,
                 request_id TEXT NOT NULL,
                 digest TEXT NOT NULL,
                 submission TEXT,
                 job TEXT NOT NULL,
                 state TEXT NOT NULL,
                 created INTEGER NOT NULL,
                 expires INTEGER,
                 UNIQUE(owner, request_id)
             );
             CREATE INDEX IF NOT EXISTS jobs_queue ON jobs(state, sequence);
             CREATE INDEX IF NOT EXISTS jobs_expiry ON jobs(expires) WHERE expires IS NOT NULL;",
        )?;
        let mut store = Self {
            db,
            root: jobs,
            lease,
        };
        store.recover()?;
        Ok(store)
    }

    fn recover(&mut self) -> Result<()> {
        let interrupted = self.list("SELECT job FROM jobs WHERE state = 'running'", [])?;
        for mut job in interrupted {
            if job.cancel_requested {
                job.state = State::Cancelled;
            } else {
                job.state = State::Failed;
                job.failure = Some(failure(
                    "interrupted",
                    "server stopped while the worker was running",
                ));
            }
            self.save(&job)?;
        }
        for entry in fs::read_dir(&self.root)? {
            let entry = entry?;
            let Ok(id) = entry.file_name().to_string_lossy().parse::<Id>() else {
                continue;
            };
            if self
                .load(id, None)?
                .is_none_or(|job| job.state != State::Succeeded)
            {
                self.clear(id)?;
            }
        }
        self.reap_expired()
    }

    fn list(&self, sql: &str, bindings: impl rusqlite::Params) -> Result<Vec<Job>> {
        let mut query = self.db.prepare(sql)?;
        let rows = query.query_map(bindings, |r| r.get::<_, String>(0))?;
        rows.map(|r| Ok(serde_json::from_str(&r?)?)).collect()
    }

    pub fn directory(&self, id: Id) -> PathBuf {
        self.root.join(id.to_string())
    }

    pub fn clear(&self, id: Id) -> Result<()> {
        match fs::remove_dir_all(self.directory(id)) {
            Ok(()) => Ok(()),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(e) => Err(e.into()),
        }
    }

    pub fn prepare_output(&self, id: Id) -> Result<PathBuf> {
        let dir = self.directory(id);
        fs::DirBuilder::new().mode(0o700).create(&dir)?;
        File::open(&self.root)?.sync_all()?;
        Ok(dir)
    }

    pub fn reap_expired(&self) -> Result<()> {
        self.db
            .execute("DELETE FROM uploads WHERE expires<=?1", [now() as i64])?;
        let expired = self.list("SELECT job FROM jobs WHERE expires <= ?1", [now() as i64])?;
        for job in expired {
            self.clear(job.job_id)?;
            self.db.execute(
                "UPDATE jobs SET expires = NULL WHERE id = ?1",
                [job.job_id.to_string()],
            )?;
        }
        Ok(())
    }

    pub fn submit(
        &self,
        owner: &str,
        request: &Submission,
        capacity: u32,
        ready: bool,
    ) -> Result<Admission> {
        self.admit(
            owner,
            request.request_id,
            &request.model,
            request.preset.parameters(request.seed),
            Value::Text(serde_json::to_string(request)?),
            capacity,
            ready,
            None,
        )
    }

    pub fn submit_operation(
        &self,
        owner: &str,
        id: Id,
        operation: &str,
        frame: Vec<u8>,
        config: &crate::Config,
        ready: bool,
    ) -> Result<Admission> {
        // The existing status record requires image dimensions; these are
        // never sent on the v2 wire.
        self.admit(
            owner,
            id,
            &format!("v2:{operation}"),
            Parameters {
                width: 0,
                height: 0,
                steps: 0,
                seed: 0,
            },
            Value::Blob(frame),
            config.queue_capacity,
            ready,
            Some(config),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn admit(
        &self,
        owner: &str,
        request_id: Id,
        model: &str,
        parameters: Parameters,
        serialized: Value,
        capacity: u32,
        ready: bool,
        config: Option<&crate::Config>,
    ) -> Result<Admission> {
        let digest = format!(
            "{:x}",
            Sha256::digest(match &serialized {
                Value::Text(text) => text.as_bytes(),
                Value::Blob(bytes) => bytes.as_slice(),
                _ => unreachable!(),
            })
        );
        if let Some(previous) = self.previous(owner, request_id, &digest)? {
            return Ok(previous);
        }
        if !ready {
            return Ok(Admission::Unavailable);
        }
        if let (Some(config), Value::Blob(bytes)) = (config, &serialized) {
            if !self.has_room(config, owner, request_id, bytes.len() as u64, true)? {
                return Ok(Admission::Quota);
            }
        }
        let queued: u32 = self.db.query_row(
            "SELECT count(*) FROM jobs WHERE state = 'queued'",
            [],
            |r| r.get(0),
        )?;
        if queued >= capacity {
            return Ok(Admission::Full);
        }
        let job_id = Id::new_v4();
        let job = Job {
            job_id,
            state: State::Queued,
            model: model.into(),
            parameters,
            progress: None,
            failure: None,
            worker_revision: None,
            weights_identity: None,
            vram_budget_gib: None,
            result: None,
            cancel_requested: false,
            timings: Timings::default(),
        };
        self.db.execute(
            "INSERT INTO jobs(id, owner, request_id, digest, submission, job, state, created)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, 'queued', ?7)",
            params![
                job_id.to_string(),
                owner,
                request_id.to_string(),
                digest,
                serialized,
                serde_json::to_string(&job)?,
                now() as i64
            ],
        )?;
        Ok(Admission::Accepted(job_id))
    }

    pub fn previous(&self, owner: &str, request: Id, digest: &str) -> Result<Option<Admission>> {
        let previous: Option<(String, String)> = self
            .db
            .query_row(
                "SELECT id, digest FROM jobs WHERE owner = ?1 AND request_id = ?2",
                params![owner, request.to_string()],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()?;
        previous
            .map(|(id, old)| {
                Ok(if old == digest {
                    Admission::Accepted(id.parse()?)
                } else {
                    Admission::Conflict
                })
            })
            .transpose()
    }

    pub fn has_room(
        &self,
        config: &crate::Config,
        owner: &str,
        request: Id,
        bytes: u64,
        submitting: bool,
    ) -> Result<bool> {
        let quota = &config.operation_quota;
        let limit = quota.active_per_owner.unwrap_or(config.queue_capacity + 1);
        let (active, used): (u32, i64) = self.db.query_row(
            "SELECT count(submission), coalesce(sum(CASE WHEN submission IS NOT NULL
                THEN max(length(submission),?2) ELSE json_extract(job,'$.result.byte_length') END),0)
             FROM jobs WHERE owner=?1 AND (typeof(submission)='blob' OR
                (expires>?3 AND json_extract(job,'$.model') LIKE 'v2:%'))",
            params![owner, crate::v2::MAX_FRAME as i64, now() as i64], |r| Ok((r.get(0)?,r.get(1)?)))?;
        let (uploads, reserved): (u32, i64) = self.db.query_row(
            "SELECT count(*),coalesce(sum(total),0) FROM uploads
             WHERE owner=?1 AND request!=?2 AND expires>?3",
            params![owner, request.to_string(), now() as i64],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )?;
        // A terminal result replaces its input; reserve the largest possible frame.
        let required = if submitting {
            crate::v2::MAX_FRAME as u64
        } else {
            bytes
        };
        Ok((if submitting { active } else { uploads }) < limit
            && (used + reserved) as u64 + required <= quota.bytes_per_owner.unwrap_or(1 << 30))
    }

    pub fn request_id(&self, job: Id) -> Result<Id> {
        Ok(self
            .db
            .query_row(
                "SELECT request_id FROM jobs WHERE id=?1",
                [job.to_string()],
                |r| r.get::<_, String>(0),
            )?
            .parse()?)
    }

    pub fn load(&self, id: Id, owner: Option<&str>) -> Result<Option<Job>> {
        let raw: Option<String> = self
            .db
            .query_row(
                "SELECT job FROM jobs WHERE id = ?1 AND (?2 IS NULL OR owner = ?2)",
                params![id.to_string(), owner],
                |r| r.get(0),
            )
            .optional()?;
        raw.map(|raw| Ok(serde_json::from_str(&raw)?)).transpose()
    }

    pub fn save(&self, job: &Job) -> Result<()> {
        let state = match job.state {
            State::Queued => "queued",
            State::Running => "running",
            State::Succeeded => "succeeded",
            State::Failed => "failed",
            State::Cancelled => "cancelled",
        };
        self.db.execute(
            "UPDATE jobs SET job = ?2, state = ?3, expires = ?4,
                 submission = CASE WHEN ?5 THEN NULL ELSE submission END WHERE id = ?1",
            params![
                job.job_id.to_string(),
                serde_json::to_string(job)?,
                state,
                job.result.as_ref().map(|a| a.expires_unix_ms as i64),
                job.state.terminal()
            ],
        )?;
        Ok(())
    }

    pub fn next(&self) -> Result<Option<(Work, Job)>> {
        let raw: Option<(Value, String, i64)> = self.db.query_row(
            "SELECT submission, job, created FROM jobs WHERE state = 'queued' ORDER BY sequence LIMIT 1",
            [], |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
        ).optional()?;
        raw.map(|(request, status, created)| {
            let mut job: Job = serde_json::from_str(&status)?;
            job.timings.queue_ms = Some(now().saturating_sub(created as u64));
            let work = match request {
                Value::Text(text) => Work::Image(serde_json::from_str(&text)?),
                Value::Blob(bytes) => Work::Operation(bytes),
                _ => anyhow::bail!("invalid queued submission"),
            };
            Ok((work, job))
        })
        .transpose()
    }

    pub fn finish(&self, mut job: Job, outcome: Result<Asset, Failure>) -> Result<()> {
        let latest = self
            .load(job.job_id, None)?
            .context("missing running job")?;
        job.progress = latest.progress;
        job.cancel_requested = latest.cancel_requested;
        if job.cancel_requested {
            job.state = State::Cancelled;
        } else {
            match outcome {
                Ok(asset) => {
                    job.state = State::Succeeded;
                    job.result = Some(asset);
                }
                Err(failure) => {
                    job.state = State::Failed;
                    job.failure = Some(failure);
                }
            }
        }
        if job.state != State::Succeeded {
            self.clear(job.job_id)?;
        }
        self.save(&job)
    }
}

pub enum Work {
    Image(Submission),
    Operation(Vec<u8>),
}

pub fn failure(code: &str, message: &str) -> Failure {
    Failure {
        code: code.into(),
        message: message.into(),
    }
}
