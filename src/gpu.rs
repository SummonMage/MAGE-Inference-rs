//! Vulkan compute with core shaders.

use std::{borrow::Cow, io, sync::mpsc};

use wgpu::util::DeviceExt;

use crate::attention::{Attention, AttentionShape};
use crate::q4::{BLOCK_WIDTH, Matrix};

// Match the output tile of project_tiled in q4.wgsl.
const Q4_TILE_COLS: usize = 32;
const Q4_TILE_ROWS: usize = 16;
const Q4_TILED_MIN_BATCH: usize = 8;

fn instance() -> wgpu::Instance {
    wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN,
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    })
}

fn adapters() -> Vec<wgpu::Adapter> {
    let mut adapters = pollster::block_on(instance().enumerate_adapters(wgpu::Backends::VULKAN));
    adapters.sort_by_key(|adapter| {
        let info = adapter.get_info();
        let priority = match info.device_type {
            wgpu::DeviceType::DiscreteGpu => 0,
            wgpu::DeviceType::IntegratedGpu => 1,
            wgpu::DeviceType::VirtualGpu => 2,
            wgpu::DeviceType::Other => 3,
            wgpu::DeviceType::Cpu => 4,
        };
        (priority, info.vendor, info.device, info.name)
    });
    adapters
}

pub fn enumerate() -> Vec<wgpu::AdapterInfo> {
    adapters().iter().map(wgpu::Adapter::get_info).collect()
}

pub struct Vulkan {
    info: wgpu::AdapterInfo,
    device: wgpu::Device,
    queue: wgpu::Queue,
    q4: wgpu::ComputePipeline,
    q4_tiled: wgpu::ComputePipeline,
    attention: Attention,
    local_heap_bytes: u64,
    projection_budget: crate::memory::Budget,
}

impl Vulkan {
    /// When no index is specified, prefers a discrete GPU, then an integrated GPU.
    /// Software Vulkan must be explicitly enabled by the caller.
    pub fn open(index: Option<usize>, allow_software: bool) -> io::Result<Self> {
        Self::open_with_cooperative_matrix(index, allow_software, false)
    }

    /// Optionally request cooperative matrices on supported RADV devices.
    /// Falls back to core features if the driver rejects the request.
    pub fn open_with_cooperative_matrix(
        index: Option<usize>,
        allow_software: bool,
        enable_matrix: bool,
    ) -> io::Result<Self> {
        crate::runtime::Session::check_vulkan()?;
        let adapters = adapters();
        let adapter = index
            .map(|i| adapters.get(i))
            .unwrap_or_else(|| {
                adapters
                    .iter()
                    .find(|a| allow_software || a.get_info().device_type != wgpu::DeviceType::Cpu)
            })
            .ok_or_else(|| io::Error::other("no matching Vulkan GPU adapter"))?;
        let info = adapter.get_info();
        if !allow_software && info.device_type == wgpu::DeviceType::Cpu {
            return Err(io::Error::other("selected adapter is software Vulkan"));
        }
        // The borrowed HAL adapter keeps the Vulkan instance and physical device alive.
        let local_heap_bytes = unsafe {
            adapter.as_hal::<wgpu::hal::api::Vulkan>().map(|adapter| {
                let memory = adapter
                    .shared_instance()
                    .raw_instance()
                    .get_physical_device_memory_properties(adapter.raw_physical_device());
                memory.memory_heaps[..memory.memory_heap_count as usize]
                    .iter()
                    .filter(|heap| heap.flags.contains(ash::vk::MemoryHeapFlags::DEVICE_LOCAL))
                    .map(|heap| heap.size)
                    .max()
                    .unwrap_or(0)
            })
        }
        .unwrap_or(0);
        let matrix = wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX | wgpu::Features::SHADER_F16;
        let wide_matrix = enable_matrix
            && info.vendor == 0x1002
            && info.driver == "radv"
            && info.subgroup_max_size == 64
            && adapter.features().contains(matrix)
            && adapter.cooperative_matrix_properties().iter().any(|p| {
                use wgpu::CooperativeScalarType::{F16, F32};
                (
                    p.m_size,
                    p.n_size,
                    p.k_size,
                    p.ab_type,
                    p.cr_type,
                    p.saturating_accumulation,
                ) == (16, 16, 16, F16, F32, false)
            });
        let request = |enable| {
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                label: Some("MAGE Inference Vulkan"),
                required_limits: wgpu::Limits {
                    max_storage_buffer_binding_size: adapter
                        .limits()
                        .max_storage_buffer_binding_size
                        .min(1 << 30),
                    max_buffer_size: adapter.limits().max_buffer_size.min(1 << 30),
                    ..Default::default()
                },
                required_features: if enable {
                    matrix
                } else {
                    wgpu::Features::empty()
                },
                // SAFETY: only the tested RADV configuration is enabled. Each
                // workgroup is one wave and uses uniform matrix operations.
                experimental_features: if enable {
                    unsafe { wgpu::ExperimentalFeatures::enabled() }
                } else {
                    Default::default()
                },
                ..Default::default()
            }))
        };
        let (device, queue) = request(wide_matrix)
            .or_else(|err| {
                if wide_matrix {
                    request(false)
                } else {
                    Err(err)
                }
            })
            .map_err(io::Error::other)?;
        let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Q4_0 projection"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(include_str!("q4.wgsl"))),
        });
        let pipeline = |entry_point| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry_point),
                layout: None,
                module: &shader,
                entry_point: Some(entry_point),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let q4 = pipeline("project");
        let q4_tiled = pipeline("project_tiled");
        if let Some(err) = pollster::block_on(validation.pop()) {
            return Err(io::Error::other(err));
        }
        let attention = Attention::new(&device)?;
        Ok(Self {
            info,
            device,
            queue,
            q4,
            q4_tiled,
            attention,
            local_heap_bytes,
            projection_budget: crate::memory::Budget::new(
                crate::runtime::Session::current_gib()
                    .map(|gib| u64::from(gib) << 30)
                    .unwrap_or(u64::MAX),
            ),
        })
    }

    pub fn info(&self) -> &wgpu::AdapterInfo {
        &self.info
    }

    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }

    pub fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }

    /// Size of the largest device-local Vulkan memory heap, or zero if unavailable.
    pub fn local_heap_bytes(&self) -> u64 {
        self.local_heap_bytes
    }

    /// Limit the combined logical buffer sizes of concurrent `project` calls.
    /// This does not include driver overhead, attention, or custom allocations.
    pub fn with_projection_budget(mut self, bytes: u64) -> Self {
        let limit = crate::runtime::Session::current_gib()
            .map(|gib| bytes.min(u64::from(gib) << 30))
            .unwrap_or(bytes);
        self.projection_budget = crate::memory::Budget::new(limit);
        self
    }

    pub fn projection_memory(&self) -> crate::memory::Usage {
        self.projection_budget.usage()
    }

    pub fn attention(
        &self,
        shape: AttentionShape,
        q: &[f32],
        k: &[f32],
        v: &[f32],
    ) -> io::Result<Vec<f32>> {
        self.attention
            .run(&self.device, &self.queue, shape, q, k, v)
    }

    pub fn attention_causal(
        &self,
        shape: AttentionShape,
        q: &[f32],
        k: &[f32],
        v: &[f32],
    ) -> io::Result<Vec<f32>> {
        self.attention
            .run_causal(&self.device, &self.queue, shape, q, k, v)
    }

    /// Input and output are batch-major. Weights are uploaded packed and never
    /// expanded outside the workgroup.
    pub fn project(&self, matrix: &Matrix<'_>, x: &[f32]) -> io::Result<Vec<f32>> {
        let batch = matrix.batch_size(x)?;
        let limits = self.device.limits();
        let dispatch_limit = limits.max_compute_workgroups_per_dimension as usize;
        let (pipeline, cols, rows) =
            if batch >= Q4_TILED_MIN_BATCH || matrix.outputs() > dispatch_limit {
                (
                    &self.q4_tiled,
                    matrix.outputs().div_ceil(Q4_TILE_COLS),
                    batch.div_ceil(Q4_TILE_ROWS),
                )
            } else {
                (&self.q4, matrix.outputs(), batch)
            };
        if rows > dispatch_limit || cols > dispatch_limit {
            return Err(io::Error::other(
                "Q4_0 projection exceeds Vulkan dispatch limits",
            ));
        }
        let output_bytes = (batch as u64) * (matrix.outputs() as u64) * 4;
        let binding_limit = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size);
        for size in [
            matrix.bytes().len() as u64,
            (x.len() as u64).saturating_mul(4),
            output_bytes,
        ] {
            if size > binding_limit {
                return Err(io::Error::other(
                    "Q4_0 projection exceeds Vulkan storage buffer limits",
                ));
            }
        }
        // create_buffer_init pads uploads to COPY_BUFFER_ALIGNMENT.
        let upload = |bytes: u64| bytes.next_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT);
        let reserved_bytes = upload(matrix.bytes().len() as u64)
            + upload(size_of_val(x) as u64)
            + upload(size_of::<[u32; 3]>() as u64)
            + output_bytes * 2;
        let _lease = crate::runtime::Session::scratch(reserved_bytes)?;
        let _reservation = self
            .projection_budget
            .reserve(reserved_bytes)
            .map_err(io::Error::other)?;
        let storage = wgpu::BufferUsages::STORAGE;
        let input = |label, contents, usage| {
            self.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some(label),
                    contents,
                    usage,
                })
        };
        let oom = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let validation = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let weights = input("Q4_0 packed weights", matrix.bytes(), storage);
        let activations = input("projection input", bytemuck::cast_slice(x), storage);
        let shape = [
            (matrix.inputs() / BLOCK_WIDTH) as u32,
            matrix.outputs() as u32,
            batch as u32,
        ];
        let params = input(
            "projection shape",
            bytemuck::cast_slice(&shape),
            wgpu::BufferUsages::UNIFORM,
        );
        let buffer = |label, usage| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: output_bytes,
                usage,
                mapped_at_creation: false,
            })
        };
        let result = buffer("projection result", storage | wgpu::BufferUsages::COPY_SRC);
        let readback = buffer(
            "projection readback",
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        );
        let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("projection buffers"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[&weights, &activations, &result, &params].map_with_index(),
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(cols as u32, rows as u32, 1);
        }
        encoder.copy_buffer_to_buffer(&result, 0, &readback, 0, Some(output_bytes));
        let submission = self.queue.submit([encoder.finish()]);
        let validation = validation.pop();
        let oom = oom.pop();
        if let Some(err) = pollster::block_on(validation).or_else(|| pollster::block_on(oom)) {
            return Err(io::Error::other(err));
        }
        let slice = readback.slice(..);
        let (tx, rx) = mpsc::sync_channel(1);
        slice.map_async(wgpu::MapMode::Read, move |status| {
            let _ = tx.send(status);
        });
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: None,
            })
            .map_err(io::Error::other)?;
        rx.recv()
            .map_err(io::Error::other)?
            .map_err(io::Error::other)?;
        let mapped = slice.get_mapped_range().map_err(io::Error::other)?;
        crate::runtime::trace::transfer(reserved_bytes - output_bytes * 2, output_bytes, false);
        Ok(bytemuck::cast_slice(&mapped).to_vec())
    }
}

trait EnumerateBindings<'a, const N: usize> {
    fn map_with_index(self) -> [wgpu::BindGroupEntry<'a>; N];
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires a hardware Vulkan device"]
    fn projection_budget_on_gpu() -> io::Result<()> {
        let mut weights = [0x99; 18];
        weights[..2].copy_from_slice(&[0, 0x3c]);
        let matrix = Matrix::new(&weights, 32, 1)?;
        let input = [1.0; 32];
        // 20 bytes of padded weights, 128 activations, 12 params, 8 result/readback.
        let gpu = Vulkan::open(None, false)?.with_projection_budget(167);
        eprintln!("Vulkan adapter: {}", gpu.info().name);
        let error = gpu.project(&matrix, &input).unwrap_err();
        let exhausted = error
            .get_ref()
            .and_then(|err| err.downcast_ref::<crate::memory::Exhausted>())
            .expect("projection rejected by its allocation budget");
        assert_eq!((exhausted.requested, exhausted.available), (168, 167));
        assert_eq!(gpu.projection_memory(), crate::memory::Usage::default());

        let gpu = gpu.with_projection_budget(168);
        for _ in 0..2 {
            assert_eq!(gpu.project(&matrix, &input)?, matrix.project(&input)?);
            assert_eq!(
                gpu.projection_memory(),
                crate::memory::Usage { live: 0, peak: 168 }
            );
        }
        Ok(())
    }
}

impl<'a, const N: usize> EnumerateBindings<'a, N> for [&'a wgpu::Buffer; N] {
    fn map_with_index(self) -> [wgpu::BindGroupEntry<'a>; N] {
        std::array::from_fn(|i| wgpu::BindGroupEntry {
            binding: i as u32,
            resource: self[i].as_entire_binding(),
        })
    }
}
