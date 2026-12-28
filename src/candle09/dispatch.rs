//! Session-budgeted Vulkan command graphs.
use crate::{gpu, memory::Reservation, runtime::Session};
use std::{
    collections::HashMap,
    io::{Error, Result},
    sync::{Arc, Mutex},
};
use wgpu::{BufferUsages as Usage, util::DeviceExt};

type Pipelines = HashMap<(&'static str, &'static str), wgpu::ComputePipeline>;

pub struct Vulkan {
    gpu: gpu::Vulkan,
    session: &'static Session,
    pipelines: Mutex<Pipelines>,
}

impl Vulkan {
    pub fn shared() -> Result<Arc<Self>> {
        static GPU: std::sync::OnceLock<std::result::Result<Arc<Vulkan>, String>> =
            std::sync::OnceLock::new();
        GPU.get_or_init(|| Self::open().map(Arc::new).map_err(|e| e.to_string()))
            .clone()
            .map_err(Error::other)
    }

    pub fn open() -> Result<Self> {
        let session = Session::current().map_err(Error::other)?;
        if !matches!(session.backend(), "auto" | "vulkan") || session.gib() == 0 {
            return Err(Error::other(
                "Vulkan requires a positive ARCANA_VRAM_GIB and auto or vulkan backend",
            ));
        }
        Ok(Self {
            gpu: gpu::Vulkan::open(None, false)?,
            session,
            pipelines: Mutex::default(),
        })
    }

    pub fn info(&self) -> &wgpu::AdapterInfo {
        self.gpu.info()
    }
    pub fn limits(&self) -> wgpu::Limits {
        self.gpu.device().limits()
    }
    pub fn attention(
        &self,
        shape: crate::attention::AttentionShape,
        q: &[f32],
        k: &[f32],
        v: &[f32],
    ) -> Result<Vec<f32>> {
        self.gpu.attention(shape, q, k, v)
    }
    pub fn attention_causal(
        &self,
        shape: crate::attention::AttentionShape,
        q: &[f32],
        k: &[f32],
        v: &[f32],
    ) -> Result<Vec<f32>> {
        self.gpu.attention_causal(shape, q, k, v)
    }

    /// Row-major input [rows, inner] times transposed weights [cols, inner].
    pub fn project(&self, input: &[f32], weights: &[f32], inner: usize) -> Result<Vec<f32>> {
        if inner == 0 || weights.is_empty() || !weights.len().is_multiple_of(inner) {
            return Err(Error::other("invalid dense projection dimensions"));
        }
        self.tiles(
            input,
            inner,
            weights.len() / inner,
            inner * 4,
            |x, start, n| {
                let rows = x.len() / inner;
                let mut graph = Graph::new(self);
                let w = graph.upload(bytemuck::cast_slice(
                    &weights[start * inner..(start + n) * inner],
                ))?;
                let x = graph.upload(bytemuck::cast_slice(x))?;
                let y = graph.alloc(rows * n)?;
                let shape = graph.upload_with(
                    bytemuck::cast_slice(&[rows as u32, n as u32, inner as u32]),
                    Usage::UNIFORM,
                )?;
                graph.run(
                    include_str!("../resident/f32_projection.wgsl"),
                    "project",
                    &[&w, &x, &y, &shape],
                    [n.div_ceil(64) as u32, rows.div_ceil(64) as u32, 1],
                )?;
                graph.read(&y)
            },
        )
    }

    pub fn project_q4(
        &self,
        input: &[f32],
        weights: &[u8],
        inner: usize,
        cols: usize,
    ) -> Result<Vec<f32>> {
        use crate::q4::Matrix;
        let matrix = Matrix::new(weights, inner, cols)?;
        let stride = matrix.bytes().len() / cols;
        self.tiles(input, inner, cols, stride, |x, start, n| {
            let bytes = &weights[start * stride..(start + n) * stride];
            self.gpu.project(&Matrix::new(bytes, inner, n)?, x)
        })
    }

    // Keep input, weights, output and staging within both the storage binding
    // limit and the session lease. Split only independent rows/columns, never K.
    fn tiles(
        &self,
        input: &[f32],
        inner: usize,
        cols: usize,
        stride: usize,
        run: impl Fn(&[f32], usize, usize) -> Result<Vec<f32>>,
    ) -> Result<Vec<f32>> {
        if input.is_empty() || cols == 0 || !input.len().is_multiple_of(inner) {
            return Err(Error::other("invalid projection shape"));
        }
        let limits = self.limits();
        let bytes = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size)
            .min((u64::from(self.session.gib()) << 30) / 5) as usize;
        let groups = limits.max_compute_workgroups_per_dimension as usize;
        let width = cols.min(bytes / stride).min(groups * 32);
        if width == 0 || inner.max(width) > bytes / 4 {
            return Err(Error::other("projection row exceeds Vulkan binding limit"));
        }
        let height = (bytes / 4 / inner.max(width)).min(groups * 16);
        let rows = input.len() / inner;
        if width == cols && height >= rows {
            return run(input, 0, cols);
        }
        let len = rows
            .checked_mul(cols)
            .ok_or_else(|| Error::other("projection overflow"))?;
        let mut result = Vec::new();
        result.try_reserve_exact(len).map_err(Error::other)?;
        result.resize(len, 0.);
        for (x, out) in input
            .chunks(height * inner)
            .zip(result.chunks_mut(height * cols))
        {
            for start in (0..cols).step_by(width) {
                let n = width.min(cols - start);
                let tile = run(x, start, n)?;
                for (row, values) in out.chunks_exact_mut(cols).zip(tile.chunks_exact(n)) {
                    row[start..start + n].copy_from_slice(values);
                }
            }
        }
        Ok(result)
    }
    pub fn wait(&self) -> Result<()> {
        self.gpu
            .device()
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(Error::other)?;
        Ok(())
    }
}

#[derive(Clone)]
pub struct Buffer {
    raw: wgpu::Buffer,
    lease: Arc<Reservation<'static>>,
}
impl Buffer {
    pub fn size(&self) -> u64 {
        self.raw.size()
    }
}

pub struct Graph<'a> {
    gpu: &'a Vulkan,
    commands: wgpu::CommandEncoder,
    pending: Vec<Arc<Reservation<'static>>>,
}

impl<'a> Graph<'a> {
    pub fn new(gpu: &'a Vulkan) -> Self {
        Self {
            gpu,
            commands: gpu.gpu.device().create_command_encoder(&Default::default()),
            pending: Vec::new(),
        }
    }

    fn reserve(&self, size: u64) -> Result<Arc<Reservation<'static>>> {
        let limits = self.gpu.limits();
        if size == 0
            || size % 4 != 0
            || size
                > limits
                    .max_buffer_size
                    .min(limits.max_storage_buffer_binding_size as u64)
        {
            return Err(Error::other(format!("invalid storage buffer size: {size}")));
        }
        self.gpu
            .session
            .budget()
            .reserve(size)
            .map(Arc::new)
            .map_err(Error::other)
    }

    pub fn upload(&self, data: &[u8]) -> Result<Buffer> {
        self.upload_with(data, Usage::STORAGE | Usage::COPY_SRC)
    }

    fn upload_with(&self, data: &[u8], usage: Usage) -> Result<Buffer> {
        let lease = self.reserve(data.len() as u64)?;
        let raw = self
            .gpu
            .gpu
            .device()
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: data,
                usage,
            });
        crate::runtime::trace::transfer(data.len() as u64, 0, false);
        Ok(Buffer { raw, lease })
    }

    pub fn alloc(&self, elements: usize) -> Result<Buffer> {
        let size = (elements as u64)
            .checked_mul(4)
            .ok_or_else(|| Error::other("buffer size overflow"))?;
        let lease = self.reserve(size)?;
        let raw = self
            .gpu
            .gpu
            .device()
            .create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size,
                usage: Usage::STORAGE | Usage::COPY_SRC,
                mapped_at_creation: false,
            });
        Ok(Buffer { raw, lease })
    }

    pub fn flush(&mut self) {
        let next = self
            .gpu
            .gpu
            .device()
            .create_command_encoder(&Default::default());
        let queue = self.gpu.gpu.queue();
        queue.submit([std::mem::replace(&mut self.commands, next).finish()]);
        // Encoded work may still use scratch buffers after the model drops its handles.
        let leases = std::mem::take(&mut self.pending);
        queue.on_submitted_work_done(move || drop(leases));
    }

    pub fn read(&mut self, buf: &Buffer) -> Result<Vec<f32>> {
        let _lease = self.reserve(buf.size())?;
        let staging = self
            .gpu
            .gpu
            .device()
            .create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: buf.size(),
                usage: Usage::MAP_READ | Usage::COPY_DST,
                mapped_at_creation: false,
            });
        self.commands
            .copy_buffer_to_buffer(&buf.raw, 0, &staging, 0, Some(buf.size()));
        self.flush();
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        staging
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |status| {
                let _ = tx.send(status);
            });
        self.gpu.wait()?;
        rx.recv().map_err(Error::other)?.map_err(Error::other)?;
        let result =
            bytemuck::cast_slice(&staging.slice(..).get_mapped_range().map_err(Error::other)?)
                .to_vec();
        staging.unmap();
        crate::runtime::trace::transfer(0, buf.size(), false);
        Ok(result)
    }
    pub fn run(
        &mut self,
        shader: &'static str,
        entry: &'static str,
        buffers: &[&Buffer],
        groups: [u32; 3],
    ) -> Result<()> {
        let device = self.gpu.gpu.device();
        let mut pipelines = self
            .gpu
            .pipelines
            .lock()
            .map_err(|_| Error::other("pipeline lock poisoned"))?;
        if groups
            .iter()
            .any(|&g| g > device.limits().max_compute_workgroups_per_dimension)
        {
            return Err(Error::other("dispatch exceeds device limits"));
        }
        self.pending.extend(buffers.iter().map(|b| b.lease.clone()));
        let key = (shader, entry);
        if let std::collections::hash_map::Entry::Vacant(slot) = pipelines.entry(key) {
            let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(entry),
                source: wgpu::ShaderSource::Wgsl(shader.into()),
            });
            let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            });
            if let Some(error) = pollster::block_on(validation.pop()) {
                return Err(Error::other(format!("{entry}: {error}")));
            }
            slot.insert(pipeline);
        }
        let pipe = &pipelines[&key];
        let entries: Vec<_> = buffers
            .iter()
            .enumerate()
            .map(|(i, b)| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: b.raw.as_entire_binding(),
            })
            .collect();
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(entry),
            layout: &pipe.get_bind_group_layout(0),
            entries: &entries,
        });
        let mut pass = self.commands.begin_compute_pass(&Default::default());
        pass.set_pipeline(pipe);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(groups[0], groups[1], groups[2]);
        Ok(())
    }
}
