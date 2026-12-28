use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::{
    collections::BTreeMap,
    fs,
    net::SocketAddr,
    path::{Path, PathBuf},
};

const GIB: u64 = 1 << 30;
pub const WORKER_REVISION: &str = "811e26ccc687ea60e1ff7a3c958f03e9438253bd";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    #[serde(default = "loopback")]
    pub bind: SocketAddr,
    pub state_dir: PathBuf,
    pub queue_capacity: u32,
    #[serde(default)]
    pub operation_quota: OperationQuota,
    pub timeout_seconds: u64,
    pub result_ttl_seconds: u64,
    /// Stable owner IDs mapped to operator-generated bearer tokens.
    pub tokens: BTreeMap<String, String>,
    pub ideogram: Option<Ideogram>,
}

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OperationQuota {
    pub active_per_owner: Option<u32>,
    pub bytes_per_owner: Option<u64>,
}

fn loopback() -> SocketAddr {
    ([127, 0, 0, 1], 8710).into()
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Ideogram {
    pub executable: PathBuf,
    pub weights: PathBuf,
    pub worker_revision: String,
    pub weights_identity: String,
    pub gpu_index: u32,
    pub backend: Backend,
    pub vram_cap_gib: u64,
    pub vram_reserve_gib: u64,
    pub fallback_budget_gib: Option<u64>,
    pub drm_device: Option<PathBuf>,
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Backend {
    Auto,
    Cpu,
    Vulkan,
}

impl Config {
    pub fn load(path: &Path) -> Result<Self> {
        let text = fs::read_to_string(path).context("read server configuration")?;
        // TOML diagnostics may contain bearer tokens from the source.
        let config: Self =
            toml::from_str(&text).map_err(|_| anyhow::anyhow!("invalid server configuration"))?;
        config.validate()?;
        Ok(config)
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.bind.ip().is_loopback(),
            "bind must be loopback; use a TLS reverse proxy for remote clients"
        );
        ensure!(self.state_dir.is_absolute(), "state_dir must be absolute");
        ensure!(
            (1..=1024).contains(&self.queue_capacity),
            "queue_capacity must be 1..=1024"
        );
        ensure!(
            self.operation_quota.active_per_owner != Some(0)
                && self.operation_quota.bytes_per_owner != Some(0),
            "operation quotas must be positive"
        );
        ensure!(
            (1..=86400).contains(&self.timeout_seconds),
            "invalid timeout_seconds"
        );
        ensure!(
            (1..=30 * 86400).contains(&self.result_ttl_seconds),
            "invalid result_ttl_seconds"
        );
        ensure!(
            !self.tokens.is_empty(),
            "configure at least one owner token"
        );
        let mut unique = std::collections::HashSet::new();
        for (owner, token) in &self.tokens {
            ensure!(
                !owner.is_empty() && owner.len() <= 128,
                "invalid owner identity"
            );
            ensure!(
                (32..=256).contains(&token.len())
                    && token
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b"-._~".contains(&b))
                    && unique.insert(token),
                "tokens must be unique and contain 32–256 bearer-safe characters"
            );
        }
        let Some(worker) = &self.ideogram else {
            return Ok(());
        };
        ensure!(
            worker.executable.is_absolute() && worker.weights.is_absolute(),
            "worker paths must be absolute"
        );
        ensure!(
            worker.worker_revision == WORKER_REVISION,
            "worker_revision does not match the v1 Ideogram pin ({WORKER_REVISION})"
        );
        ensure!(
            !worker.weights_identity.is_empty() && worker.weights_identity.len() <= 256,
            "record an exact weights_identity"
        );
        ensure!(
            (1..=1024).contains(&worker.vram_cap_gib)
                && (1..=1024).contains(&worker.vram_reserve_gib),
            "configure a positive VRAM cap and reserve"
        );
        ensure!(
            worker
                .fallback_budget_gib
                .is_none_or(|n| (1..=worker.vram_cap_gib).contains(&n)),
            "fallback budget must be positive and no greater than the cap"
        );
        ensure!(
            worker.drm_device.as_ref().is_none_or(|p| p.is_absolute()),
            "drm_device must be absolute"
        );
        if !matches!(worker.backend, Backend::Cpu) {
            ensure!(
                worker.gpu_index == 0,
                "pinned Vulkan worker picks device zero; expose only the chosen GPU via the Vulkan driver/service"
            );
        }
        Ok(())
    }
}

impl Ideogram {
    pub fn provisioned(&self) -> bool {
        use std::os::unix::fs::PermissionsExt;
        fs::metadata(&self.executable)
            .is_ok_and(|m| m.is_file() && m.permissions().mode() & 0o111 != 0)
            && self.weights.join("model_index.json").is_file()
    }

    pub fn vram_used(&self) -> Option<u64> {
        self.read_counter("mem_info_vram_used")
    }

    fn read_counter(&self, file: &str) -> Option<u64> {
        fs::read_to_string(self.drm_device.as_ref()?.join(file))
            .ok()?
            .trim()
            .parse()
            .ok()
    }

    pub fn budget(&self) -> Result<u64, &'static str> {
        if matches!(self.backend, Backend::Cpu) {
            return Ok(0);
        }
        match self
            .read_counter("mem_info_vram_total")
            .zip(self.vram_used())
        {
            Some((total, used)) if total > 0 && used <= total => {
                let available = (total - used).saturating_sub(self.vram_reserve_gib * GIB) / GIB;
                if available == 0 {
                    Err("not enough free device VRAM after the safety reserve")
                } else {
                    Ok(available.min(self.vram_cap_gib))
                }
            }
            _ => self
                .fallback_budget_gib
                .ok_or("VRAM detection unavailable; set an explicit safe fallback budget"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vram_budget_is_capped_reserved_and_fail_closed() {
        let counters = tempfile::tempdir().unwrap();
        let mut worker = Ideogram {
            executable: "/worker".into(),
            weights: "/weights".into(),
            worker_revision: WORKER_REVISION.into(),
            weights_identity: "test".into(),
            gpu_index: 0,
            backend: Backend::Vulkan,
            vram_cap_gib: 10,
            vram_reserve_gib: 2,
            fallback_budget_gib: None,
            drm_device: Some(counters.path().into()),
        };
        assert!(worker.budget().is_err());
        worker.fallback_budget_gib = Some(6);
        assert_eq!(worker.budget(), Ok(6));
        fs::write(
            counters.path().join("mem_info_vram_total"),
            (16 * GIB).to_string(),
        )
        .unwrap();
        for (used, expected) in [(0, Some(10)), (5 * GIB + 1, Some(8)), (14 * GIB, None)] {
            fs::write(counters.path().join("mem_info_vram_used"), used.to_string()).unwrap();
            assert_eq!(worker.budget().ok(), expected);
        }
        worker.backend = Backend::Cpu;
        assert_eq!(worker.budget(), Ok(0));
    }
}
