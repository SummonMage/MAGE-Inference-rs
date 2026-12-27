//! ONNX Runtime provider discovery and session setup under a worker lease.
use crate::{memory::Reservation, runtime::Session as Lease};
use anyhow::{Context, Result};
use ort::{
    environment::Environment,
    ep::{CUDA, ExecutionProvider, WebGPU},
    memory::DeviceType,
    session::Session,
};
use std::path::{Path, PathBuf};

fn environment() -> Result<Environment> {
    let runtime = std::env::var_os("ORT_DYLIB_PATH")
        .filter(|path| !path.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(format!(
                "{}onnxruntime{}",
                std::env::consts::DLL_PREFIX,
                std::env::consts::DLL_SUFFIX
            ))
        });
    ort::init_from(&runtime)
        .with_context(|| format!("loading ONNX Runtime from {}", runtime.display()))?
        .build()
        .context("initializing ONNX Runtime")
}

#[derive(Clone, Copy)]
enum Device {
    Cpu,
    Cuda(usize),
    WebGpuPlugin,
    WebGpuBuiltIn,
}

/// One reservation covers successive model stages and provider retries.
pub struct Runtime<'a> {
    env: Environment,
    devices: Vec<Device>,
    _reservation: Reservation<'a>,
}

impl<'a> Runtime<'a> {
    /// Force a CPU-only stage even when the worker also has a GPU lease.
    pub fn cpu(lease: &'a Lease) -> Result<Self> {
        Ok(Self {
            env: environment()?,
            devices: vec![Device::Cpu],
            _reservation: lease.budget().reserve(0)?,
        })
    }

    pub fn new(lease: &'a Lease) -> Result<Self> {
        let bytes = u64::from(lease.gib()) << 30;
        if bytes == 0 || lease.backend() == "cpu" {
            return Self::cpu(lease);
        }
        let reservation = lease.budget().reserve(bytes)?;
        let env = environment()?;
        let mut devices = Vec::new();
        if matches!(lease.backend(), "auto" | "cuda") && CUDA::is_available()? {
            devices.push(Device::Cuda(usize::try_from(bytes)?));
        }
        // WebGPU exposes no per-session memory limit; keep the entire lease
        // reserved while it runs and never probe it for a zero-byte lease.
        if matches!(lease.backend(), "auto" | "vulkan") {
            if let Some(path) =
                std::env::var_os("ARCANA_ORT_WEBGPU_LIBRARY").filter(|p| !p.is_empty())
            {
                match env.register_ep_library("ArcanaWebGPU", Path::new(&path)) {
                    Ok(()) => devices.push(Device::WebGpuPlugin),
                    Err(error) => eprintln!("WebGPU plugin: {error}"),
                }
            }
            if WebGPU::is_available()? {
                devices.push(Device::WebGpuBuiltIn);
            }
        }
        if lease.backend() == "auto" {
            devices.push(Device::Cpu);
        }
        anyhow::ensure!(
            !devices.is_empty(),
            "No available ONNX provider for {}",
            lease.backend()
        );
        Ok(Self {
            env,
            devices,
            _reservation: reservation,
        })
    }

    pub fn providers(&self) -> impl Iterator<Item = Provider<'_>> {
        self.devices.iter().map(|&device| Provider {
            env: &self.env,
            device,
        })
    }
}

pub struct Provider<'a> {
    env: &'a Environment,
    device: Device,
}

impl Provider<'_> {
    pub fn name(&self) -> &'static str {
        match self.device {
            Device::Cpu => "CPU",
            Device::Cuda(_) => "CUDA",
            Device::WebGpuPlugin => "WebGPU plugin",
            Device::WebGpuBuiltIn => "built-in WebGPU",
        }
    }

    pub fn session(&self, model: impl AsRef<Path>) -> Result<Session> {
        let builder = Session::builder(self.env)?
            .with_no_environment_execution_providers()
            .map_err(|error| anyhow::anyhow!("{error}"))?;
        let mut builder = match self.device {
            Device::Cpu => {
                let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(4));
                builder.with_intra_threads(threads)
            }
            Device::Cuda(limit) => builder.with_execution_providers([CUDA::default()
                .with_memory_limit(limit)
                .build()
                .error_on_failure()]),
            Device::WebGpuBuiltIn => {
                builder.with_execution_providers([WebGPU::default().build().error_on_failure()])
            }
            Device::WebGpuPlugin => {
                let device = self
                    .env
                    .devices()
                    .find(|device| {
                        device
                            .ep()
                            .is_ok_and(|name| name == "WebGpuExecutionProvider")
                            && device.hardware_device().ty() == DeviceType::GPU
                    })
                    .context("the ONNX Runtime WebGPU plugin exposed no GPU device")?;
                builder.with_devices([device], None)
            }
        }
        .map_err(|error| anyhow::anyhow!("{error}"))?;
        builder
            .commit_from_file(model.as_ref())
            .with_context(|| format!("loading {} on {}", model.as_ref().display(), self.name()))
    }
}
