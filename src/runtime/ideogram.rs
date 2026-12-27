//! Compatibility adapter for the original HTTP API's pinned CLI contract.
//! New operations use the manifest interpreter through `Host::run`.
use super::*;
use std::fs::File;

const OP: &str = "ideogram.generate";

pub struct Request {
    pub prompt: String,
    pub seed: u64,
    pub width: u32,
    pub height: u32,
    pub steps: u32,
    pub gpu_index: u32,
    pub gib: u32,
    pub lease: File,
}

pub struct Adapter {
    host: Arc<Host>,
}

impl Adapter {
    pub fn installed(host: Arc<Host>) -> Self {
        Self { host }
    }

    pub fn legacy(root: PathBuf, exe: PathBuf, weights: PathBuf, backend: String, gib: u32) -> Result<Self, String> {
        let binding = Binding {
            exe,
            weights: Some(weights),
            binary_sha256: None,
            session: Session::new(gib, backend)?,
            op: Operation { args: vec![], params: BTreeMap::new(), weights: Some(true) },
        };
        Ok(Self { host: Arc::new(Host { root, registry: BTreeMap::from([(OP.into(), binding)]) }) })
    }

    pub fn ready(&self) -> bool {
        use std::os::unix::fs::PermissionsExt;
        self.host.registry.get(OP).is_some_and(|binding| {
            fs::metadata(&binding.exe).is_ok_and(|m| m.is_file() && m.permissions().mode() & 0o111 != 0)
                && binding.weights.as_ref().is_some_and(|p| p.join("model_index.json").is_file())
        })
    }

    pub fn generate(&self, request: Request, cancel: &AtomicBool, report: impl Fn(&str) + Send + 'static) -> Result<Vec<u8>, String> {
        let binding = self.host.registry.get(OP).ok_or("Ideogram not installed")?;
        let mut files = self.host.execute(OP, binding, cancel, &|_| {}, Some(Box::new(report)), |dir, cmd| {
            // V1 uses u64 seeds and a single --prompt=value argument, including
            // when the prompt itself starts with an option.
            cmd.env_clear()
                .env("MAGE_BACKEND", binding.session.backend())
                .env("ARCANA_Q4_ROCM", if binding.session.backend() == "rocm" { "1" } else { "0" })
                .env("ARCANA_Q4_VULKAN", if binding.session.backend() == "vulkan" { "1" } else { "0" })
                .env("HF_HUB_OFFLINE", "1")
                .arg(format!("--prompt={}", request.prompt))
                .arg("--seed").arg(request.seed.to_string())
                .arg("--width").arg(request.width.to_string())
                .arg("--height").arg(request.height.to_string())
                .arg("--steps").arg(request.steps.to_string())
                .arg("--output").arg(dir.join("worker.png"))
                .env("ARCANA_GENERATOR_Q4", "1")
                .env("TRANSFORMERS_OFFLINE", "1")
                .env("ARCANA_VRAM_GIB", request.gib.min(binding.session.gib).to_string())
                // The CLI never consumes stdin. Inherit the empty worker.lock
                // description so the state stays fenced across daemon death.
                .stdin(request.lease);
            if binding.session.backend() == "rocm" {
                cmd.env("ROCR_VISIBLE_DEVICES", request.gpu_index.to_string());
            }
            for key in ["LD_LIBRARY_PATH", "VK_DRIVER_FILES", "VK_ICD_FILENAMES",
                "MESA_VK_DEVICE_SELECT", "MESA_VK_DEVICE_SELECT_FORCE_DEFAULT_DEVICE", "XDG_RUNTIME_DIR"] {
                if let Some(value) = env::var_os(key) {
                    cmd.env(key, value);
                }
            }
            Ok(BTreeSet::from(["worker.png".into()]))
        })?;
        files.remove("worker.png").ok_or_else(|| "Missing worker.png".into())
    }
}
