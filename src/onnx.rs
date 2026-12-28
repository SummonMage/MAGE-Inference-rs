//! ONNX Runtime provider discovery and session setup under a worker lease.
use crate::{memory::Reservation, runtime::Session as Lease};
use anyhow::{Context, Result};
use ort::{
    AsPointer,
    environment::Environment,
    ep::{CUDA, ExecutionProvider, WebGPU, webgpu::DawnBackendType},
    memory::DeviceType,
    ortsys,
    session::{Session, SessionInputs, SessionOutputs},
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
        anyhow::ensure!(
            bytes != 0 || !matches!(lease.backend(), "vulkan" | "cuda"),
            "Explicit ONNX {} execution requires a nonzero VRAM lease",
            lease.backend()
        );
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
            let plugin = std::env::var_os("ARCANA_ORT_WEBGPU_LIBRARY")
                .filter(|p| !p.is_empty())
                .map(PathBuf::from)
                .or_else(|| {
                    let runtime = PathBuf::from(std::env::var_os("ORT_DYLIB_PATH")?);
                    let plugin = runtime.with_file_name(format!(
                        "{}onnxruntime_providers_webgpu{}",
                        std::env::consts::DLL_PREFIX,
                        std::env::consts::DLL_SUFFIX
                    ));
                    (plugin.is_absolute() && plugin.is_file()).then_some(plugin)
                });
            if let Some(path) = plugin {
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
    pub fn is_cpu(&self) -> bool {
        matches!(self.device, Device::Cpu)
    }

    pub fn name(&self) -> &'static str {
        match self.device {
            Device::Cpu => "CPU",
            Device::Cuda(_) => "CUDA",
            Device::WebGpuPlugin => "WebGPU plugin (Vulkan)",
            Device::WebGpuBuiltIn => "built-in WebGPU (Vulkan)",
        }
    }

    pub fn session(&self, model: impl AsRef<Path>) -> Result<ModelSession> {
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
            Device::WebGpuBuiltIn => builder.with_execution_providers([WebGPU::default()
                .with_dawn_backend_type(DawnBackendType::Vulkan)
                .build()
                .error_on_failure()]),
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
                let options = [(
                    "WebGpuExecutionProvider.dawnBackendType".into(),
                    "Vulkan".into(),
                )];
                builder.with_devices([device], Some(&options))
            }
        }
        .map_err(|error| anyhow::anyhow!("{error}"))?;
        let vulkan = matches!(self.device, Device::WebGpuPlugin | Device::WebGpuBuiltIn);
        if vulkan {
            builder = builder
                .with_config_entry("session.record_ep_graph_assignment_info", "1")
                .map_err(|error| anyhow::anyhow!("{error}"))?;
        }
        let session = builder
            .commit_from_file(model.as_ref())
            .with_context(|| format!("loading {} on {}", model.as_ref().display(), self.name()))?;
        let mixed = vulkan && verify_assignment(&session, model.as_ref())?;
        Ok(ModelSession {
            session,
            vulkan,
            mixed,
        })
    }
}

pub struct ModelSession {
    session: Session,
    vulkan: bool,
    mixed: bool,
}

impl ModelSession {
    /// Count logical host tensor I/O only, not ORT's internal partition copies.
    pub fn run<'s, 'i, 'v: 'i, const N: usize>(
        &'s mut self,
        inputs: impl Into<SessionInputs<'i, 'v, N>>,
    ) -> ort::Result<SessionOutputs<'s>> {
        let inputs = inputs.into();
        if !self.vulkan {
            return self.session.run(inputs);
        }
        let bytes = |v: &ort::value::Value| {
            let ty = v.dtype();
            ty.tensor_type()
                .zip(ty.tensor_shape())
                .and_then(|(kind, shape)| kind.byte_size(shape.num_elements()))
                .unwrap_or_default() as u64
        };
        let upload = match &inputs {
            SessionInputs::ValueMap(map) => map.iter().map(|(_, v)| bytes(v)).sum(),
            SessionInputs::ValueSlice(slice) => slice.iter().map(|v| bytes(v)).sum(),
            SessionInputs::ValueArray(array) => array.iter().map(|v| bytes(v)).sum(),
        };
        let outputs = self.session.run(inputs)?;
        let download = outputs.iter().map(|(_, v)| bytes(&v)).sum();
        crate::runtime::trace::transfer(upload, download, self.mixed);
        Ok(outputs)
    }
}

// Registration alone can succeed even when ORT partitions the entire graph
// onto CPU. Allow mixed graphs but flag them in strict transfer traces.
fn verify_assignment(session: &Session, model: &Path) -> Result<bool> {
    let mut graphs = std::ptr::null();
    let mut count = 0;
    let mut gpu = 0;
    let mut other = 0;
    // ORT 1.24 owns these arrays, subgraphs and C strings for the lifetime
    // of the borrowed session. Only read entries within the returned counts.
    ortsys![unsafe Session_GetEpGraphAssignmentInfo(session.ptr(), &mut graphs, &mut count)?];
    for i in 0..count {
        let graph = unsafe { *graphs.add(i) };
        let mut name = std::ptr::null();
        let mut nodes = std::ptr::null();
        let mut len = 0;
        ortsys![unsafe EpAssignedSubgraph_GetEpName(graph, &mut name)?];
        ortsys![unsafe EpAssignedSubgraph_GetNodes(graph, &mut nodes, &mut len)?];
        if unsafe { std::ffi::CStr::from_ptr(name) }.to_bytes() == b"WebGpuExecutionProvider" {
            gpu += len;
        } else {
            other += len;
        }
    }
    anyhow::ensure!(gpu > 0, "{} has no Vulkan WebGPU nodes", model.display());
    eprintln!(
        "ONNX {}: {gpu} Vulkan WebGPU nodes, {other} other nodes",
        model.display()
    );
    Ok(other != 0)
}
