//! Opt-in host sampling and logical transfer counters. No model data or paths.
use super::Session;
use std::{collections::BTreeMap, fs, sync::OnceLock, time::Instant};

/// Count a completed copy or a CPU retry after rejecting a device path.
pub fn transfer(uploaded: u64, readback: u64, fallback: bool) {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    if *ENABLED.get_or_init(|| std::env::var("MAGE_TRACE").as_deref() == Ok("1")) {
        eprintln!("MAGE_TRANSFER {uploaded} {readback} {}", u8::from(fallback));
    }
}

#[derive(Default)]
pub(super) struct Counters {
    totals: Option<[u64; 3]>,
}

impl Counters {
    pub fn record(&mut self, line: &str) {
        let mut fields = line.split_whitespace().map(str::parse::<u64>);
        if let (Some(Ok(up)), Some(Ok(down)), Some(Ok(retry)), None) =
            (fields.next(), fields.next(), fields.next(), fields.next())
        {
            for (total, value) in self.totals.get_or_insert([0; 3]).iter_mut().zip([up, down, retry]) {
                *total = total.saturating_add(value);
            }
        }
    }
}

pub(super) struct Monitor {
    start: Instant,
    pid: u32,
    ram: Option<u64>,
    vram: Option<u64>,
}

fn field<'a>(text: &'a str, key: &str) -> Option<&'a str> {
    text.lines().find_map(|l| l.strip_prefix(key)).map(str::trim)
}

fn size(value: &str) -> Option<u64> {
    let mut parts = value.split_whitespace();
    parts.next()?.parse::<u64>().ok()?.checked_mul(match parts.next()? {
        "B" => 1,
        "KiB" | "kB" => 1024,
        "MiB" => 1024 * 1024,
        _ => return None,
    })
}

impl Monitor {
    pub fn new(pid: u32) -> Self {
        Self { start: Instant::now(), pid, ram: None, vram: None }
    }

    pub fn sample(&mut self) {
        let root = format!("/proc/{}", self.pid);
        if let Ok(text) = fs::read_to_string(format!("{root}/status")) {
            self.ram = self.ram.max(field(&text, "VmHWM:").and_then(size));
        }
        let Ok(entries) = fs::read_dir(format!("{root}/fdinfo")) else { return };
        let mut clients = BTreeMap::new();
        for entry in entries.flatten() {
            let Ok(text) = fs::read_to_string(entry.path()) else { continue };
            if let (Some(id), Some(bytes)) = (field(&text, "drm-client-id:"), field(&text, "drm-memory-vram:").and_then(size)) {
                // dup() may expose the same client through multiple FDs.
                let device = field(&text, "drm-pdev:").unwrap_or_default();
                clients.insert((device.to_owned(), id.to_owned()), bytes);
            }
        }
        if !clients.is_empty() {
            self.vram = self.vram.max(Some(clients.values().sum()));
        }
    }

    pub fn report(&self, session: &Session, counters: Counters) -> String {
        let values = counters.totals.or_else(|| (session.gib() == 0).then_some([0; 3]));
        let record = serde_json::json!({
            "elapsed_ms": self.start.elapsed().as_millis(),
            "backend": session.backend(), "budget_gib": session.gib(),
            "peak_ram_bytes": self.ram, "peak_vram_bytes": self.vram,
            "uploaded_bytes": values.map(|v| v[0]), "readback_bytes": values.map(|v| v[1]),
            "cpu_fallbacks": values.map(|v| v[2]),
        });
        format!("MAGE_TRACE {record}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counters_and_linux_memory_units() {
        assert_eq!(field("VmHWM:\t 2 kB\n", "VmHWM:").and_then(size), Some(2048));
        assert_eq!(size("4 KiB"), Some(4096));
        assert_eq!(size("4"), None);
        let mut c = Counters::default();
        c.record("1 2");
        assert!(c.totals.is_none());
        c.record("3 7 1");
        c.record("5 6 0");
        assert_eq!(c.totals, Some([8, 13, 1]));
    }
}
