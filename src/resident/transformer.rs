//! Budgeted transformer dispatch with reusable scratch buffers and streamed weights.
use std::{collections::HashMap, rc::Rc, sync::mpsc};

use wgpu::{Buffer, BufferUsages as Usage, ComputePipeline};

use crate::gpu::Vulkan;

const MIB: u64 = 1 << 20;
const CHANNELS: usize = 128;
pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;
pub trait WeightSource {
    fn f32_shape(&self, name: &str) -> Result<&[usize]>;
    fn read_f32_bytes(&self, name: &str, dest: &mut [u8]) -> Result<&[usize]>;
    fn contains(&self, name: &str) -> bool;
}
pub type Data = Rc<Buffer>;
pub struct Resident<'a> {
    gpu: &'a Vulkan,
    weights: &'a dyn WeightSource,
    limit: u64,
    cache_limit: u64,
    cache_bytes: u64,
    allocated: u64,
    staging: u64,
    peak: u64,
    cache: HashMap<String, Data>,
    streamed: HashMap<String, Data>,
    scratch: Vec<Data>,
    upload_bytes: Vec<u8>,
    dummy: Data,
    commands: Option<wgpu::CommandEncoder>,
    matmul: ComputePipeline,
    matrix: Option<(ComputePipeline, ComputePipeline, ComputePipeline)>,
    attention: ComputePipeline,
    ops: ComputePipeline,
}

impl<'a> Resident<'a> {
    pub fn with_budget(
        gpu: &'a Vulkan,
        weights: &'a dyn WeightSource,
        limit: u64,
        reserve: u64,
        stage: &str,
        allow_matrix: bool,
    ) -> Result<Self> {
        let device = gpu.device();
        let cache_limit = limit.saturating_sub(reserve);
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let pipeline = |label, source: &'static str, entry_point| {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: None,
                module: &module,
                entry_point: Some(entry_point),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let matmul = pipeline(
            "resident F32 resident projection",
            include_str!("f32_projection.wgsl"),
            "project",
        );
        let attention = pipeline(
            "resident resident attention",
            include_str!("resident_attention.wgsl"),
            "attention",
        );
        let ops = pipeline(
            "resident resident tensor ops",
            include_str!("resident_ops.wgsl"),
            "element",
        );
        if let Some(error) = pollster::block_on(scope.pop()) {
            return Err(error.into());
        }
        let matrix = if device
            .features()
            .contains(wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX)
            && allow_matrix
        {
            let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
            let project = pipeline(
                "resident hardware matrix projection",
                include_str!("resident_matrix.wgsl"),
                "project",
            );
            let pack = pipeline(
                "resident matrix weight packing",
                include_str!("resident_matrix_pack.wgsl"),
                "pack",
            );
            let pack_input = pipeline(
                "resident hardware matrix activation packing",
                include_str!("resident_matrix_pack.wgsl"),
                "pack_input",
            );
            if let Some(error) = pollster::block_on(scope.pop()) {
                eprintln!("resident hardware matrix unavailable: {error}; using tiled Vulkan F32");
                None
            } else {
                Some((project, pack, pack_input))
            }
        } else {
            None
        };
        let dummy = Rc::new(buffer(device, 4, Usage::STORAGE, false));
        eprintln!(
            "resident Vulkan {stage} on {}: {}, {:.2} GiB buffer budget, up to {:.2} GiB cached weights",
            gpu.info().name,
            if matrix.is_some() {
                "F16 hardware matrix, F32 accumulation"
            } else {
                "tiled F32"
            },
            limit as f64 / (1024 * MIB) as f64,
            cache_limit as f64 / (1024 * MIB) as f64
        );
        Ok(Self {
            gpu,
            weights,
            limit,
            cache_limit,
            cache_bytes: 0,
            allocated: 4,
            staging: 0,
            peak: 4,
            cache: HashMap::new(),
            streamed: HashMap::new(),
            scratch: Vec::new(),
            upload_bytes: Vec::new(),
            dummy,
            commands: None,
            matmul,
            matrix,
            attention,
            ops,
        })
    }

    fn encoder(&mut self) -> &mut wgpu::CommandEncoder {
        self.commands.get_or_insert_with(|| {
            self.gpu
                .device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("resident transformer"),
                })
        })
    }

    pub fn submit(&mut self, finish: bool) -> Result<()> {
        if let Some(encoder) = self.commands.take() {
            let submission = self.gpu.queue().submit([encoder.finish()]);
            // Bound pending staging allocations. Once warm, a fully cached
            // model queues all blocks without any per-layer CPU/GPU sync.
            if finish || self.staging != 0 {
                self.gpu.device().poll(wgpu::PollType::Wait {
                    submission_index: Some(submission),
                    timeout: None,
                })?;
                self.staging = 0;
            }
        }
        Ok(())
    }

    fn charge(&mut self, size: u64) -> Result<()> {
        if self.allocated + self.staging + size > self.limit {
            self.submit(true)?;
            self.gpu
                .device()
                .poll(wgpu::PollType::wait_indefinitely())?;
            self.scratch.retain(|buf| {
                if Rc::strong_count(buf) == 1 {
                    self.allocated -= buf.size();
                    buf.destroy();
                    false
                } else {
                    true
                }
            });
            while self.allocated + size > self.limit {
                let Some(name) = self
                    .cache
                    .iter()
                    .filter(|(_, buf)| Rc::strong_count(buf) == 1)
                    .max_by_key(|(name, buf)| (buf.size(), *name))
                    .map(|(name, _)| name.clone())
                else {
                    break;
                };
                let buf = self.cache.remove(&name).expect("selected cached weight");
                self.allocated -= buf.size();
                self.cache_bytes -= buf.size();
                self.cache_limit = self.cache_bytes;
                buf.destroy();
            }
        }
        let total = self.allocated + self.staging + size;
        if total > self.limit {
            return Err(format!("resident Vulkan needs more working VRAM than the {:.2} GiB job budget (requested at least {:.2} GiB). Increase the budget or select CPU only.",
                self.limit as f64 / (1024 * MIB) as f64, total as f64 / (1024 * MIB) as f64).into());
        }
        self.peak = self.peak.max(total);
        Ok(())
    }

    fn alloc(&mut self, size: u64, usage: Usage) -> Result<Data> {
        self.charge(size)?;
        self.allocated += size;
        Ok(Rc::new(buffer(self.gpu.device(), size, usage, false)))
    }

    pub fn scratch(&mut self, size: u64) -> Result<Data> {
        // Round by MiB above one MiB so that a slightly wider intermediate
        // doesn't litter the arena with buffers that differ by just one row.
        let size = if size > MIB {
            size.next_multiple_of(MIB)
        } else {
            size
        };
        if let Some(buf) = self
            .scratch
            .iter()
            .filter(|b| Rc::strong_count(b) == 1 && b.size() >= size && b.size() <= 2 * size)
            .min_by_key(|b| b.size())
        {
            return Ok(buf.clone());
        }
        let buf = self.alloc(size, Usage::STORAGE | Usage::COPY_DST | Usage::COPY_SRC)?;
        self.scratch.push(buf.clone());
        Ok(buf)
    }

    pub fn upload(&mut self, dest: &Buffer, bytes: &[u8]) -> Result<()> {
        let size = bytes.len() as u64;
        if self.staging + size > 128 * MIB || self.allocated + self.staging + size > self.limit {
            self.submit(true)?;
        }
        self.charge(size)?;
        // Map the upload buffer itself. Without MAP_WRITE, wgpu maps a
        // second, internal staging buffer and copies it on unmap.
        let staging = buffer(
            self.gpu.device(),
            size,
            Usage::MAP_WRITE | Usage::COPY_SRC,
            true,
        );
        let mut mapped = staging.get_mapped_range_mut(..)?;
        mapped.copy_from_slice(bytes);
        drop(mapped);
        staging.unmap();
        self.encoder()
            .copy_buffer_to_buffer(&staging, 0, dest, 0, size);
        self.staging += size;
        Ok(())
    }

    pub fn data(&mut self, values: &[f32]) -> Result<Data> {
        let bytes = bytemuck::cast_slice(values);
        let out = self.scratch(bytes.len() as u64)?;
        self.upload(&out, bytes)?;
        Ok(out)
    }

    pub fn weight(&mut self, name: &str) -> Result<Data> {
        if let Some(buf) = self.cache.get(name).or_else(|| self.streamed.get(name)) {
            return Ok(buf.clone());
        }
        let shape = self.weights.f32_shape(name)?;
        let len = shape.iter().product::<usize>() as u64 * 4;
        let packing = match (shape, &self.matrix) {
            ([cols, inner], Some((_, pack, _))) if cols % 32 == 0 && inner % 32 == 0 => {
                Some((*cols, *inner, pack.clone()))
            }
            _ => None,
        };
        let stored = if packing.is_some() { len / 2 } else { len };
        // Image K/V matrices are used only on the first step. Reserve cache
        // space for weights the next timestep will actually need.
        let keep = !name.contains(".attn2.to_k.")
            && !name.contains(".attn2.to_v.")
            && self.cache_bytes + stored <= self.cache_limit;
        let out = if keep {
            self.alloc(stored, Usage::STORAGE | Usage::COPY_DST)?
        } else {
            self.scratch(stored)?
        };
        let mut bytes = std::mem::take(&mut self.upload_bytes);
        // Preserve the initialized tail between differently sized weights.
        // Otherwise streaming repeatedly zeroes it just before overwriting it.
        if bytes.len() < len as usize {
            bytes.resize(len as usize, 0);
        }
        let upload = &mut bytes[..len as usize];
        self.weights.read_f32_bytes(name, upload)?;
        if let Some((cols, inner, pack)) = packing {
            let raw = self.scratch(len)?;
            self.upload(&raw, upload)?;
            self.dispatch(
                &pack,
                &[&raw, &out],
                &[cols as u32, inner as u32],
                inner.div_ceil(16) as u32,
                cols.div_ceil(16) as u32,
            );
        } else {
            self.upload(&out, upload)?;
        }
        self.upload_bytes = bytes;
        if keep {
            self.cache_bytes += stored;
            self.cache.insert(name.to_owned(), out.clone());
        } else {
            self.streamed.insert(name.to_owned(), out.clone());
        }
        Ok(out)
    }

    fn dispatch(
        &mut self,
        pipeline: &ComputePipeline,
        args: &[&Buffer],
        params: &[u32],
        x: u32,
        y: u32,
    ) {
        use wgpu::util::DeviceExt;
        let device = self.gpu.device();
        let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("resident kernel parameters"),
            contents: bytemuck::cast_slice(params),
            usage: Usage::UNIFORM,
        });
        let mut bindings: Vec<_> = args
            .iter()
            .chain(std::iter::once(&&uniform))
            .enumerate()
            .map(|(binding, buf)| wgpu::BindGroupEntry {
                binding: binding as u32,
                resource: buf.as_entire_binding(),
            })
            .collect();
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &bindings,
        });
        bindings.clear();
        let mut pass = self
            .encoder()
            .begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(x, y, 1);
    }

    pub fn element(
        &mut self,
        op: Op,
        inputs: &[&Data],
        rows: usize,
        cols: usize,
        aux: usize,
        params: [f32; 2],
    ) -> Result<Data> {
        let out = self.scratch(rows_bytes(rows, cols))?;
        let dummy = self.dummy.clone();
        let mut args: [&Buffer; 5] = [&dummy, &dummy, &dummy, &dummy, &out];
        for (i, input) in inputs.iter().enumerate() {
            args[i] = input;
        }
        let groups = if matches!(op, Op::Norm | Op::Rms) {
            rows
        } else {
            (rows * cols).div_ceil(128)
        };
        let pipeline = self.ops.clone();
        // The largest flattened dispatch is 2049 * 8192 / 128, just
        // over Vulkan's minimum X limit. The shader flattens a 2D grid.
        let groups_x = groups.min(32768);
        self.dispatch(
            &pipeline,
            &args,
            &[
                op as u32,
                rows as u32,
                cols as u32,
                aux as u32,
                if matches!(op, Op::Unpack) {
                    params[0] as u32
                } else {
                    params[0].to_bits()
                },
                params[1].to_bits(),
                groups_x as u32,
                0,
            ],
            groups_x as u32,
            groups.div_ceil(groups_x) as u32,
        );
        Ok(out)
    }

    pub fn op(
        &mut self,
        op: Op,
        inputs: &[&Data],
        rows: usize,
        cols: usize,
        aux: usize,
    ) -> Result<Data> {
        self.element(op, inputs, rows, cols, aux, [0.; 2])
    }

    pub fn linear(&mut self, name: &str, x: &Data, rows: usize, inner: usize) -> Result<Data> {
        let key = format!("{name}.weight");
        let &[cols, inputs] = self.weights.f32_shape(&key)? else {
            return Err("invalid resident matrix shape".into());
        };
        if inner != inputs {
            return Err("invalid resident matrix input width".into());
        }
        let weight = self.weight(&key)?;
        let (pipeline, packed, padded_rows, tile) = match &self.matrix {
            Some((project, _, pack_input)) if cols % 32 == 0 && inner % 32 == 0 => {
                let (project, pack_input) = (project.clone(), pack_input.clone());
                let padded_rows = rows.next_multiple_of(16);
                let packed = self.scratch(rows_bytes(padded_rows, inner) / 2)?;
                self.dispatch(
                    &pack_input,
                    &[x, &packed],
                    &[rows as u32, inner as u32],
                    (inner / 16) as u32,
                    (padded_rows / 16) as u32,
                );
                (project, Some(packed), padded_rows, 16)
            }
            _ => (self.matmul.clone(), None, rows, 64),
        };
        let out = self.scratch(rows_bytes(padded_rows, cols))?;
        self.dispatch(
            &pipeline,
            &[&weight, packed.as_ref().unwrap_or(x), &out],
            &[rows as u32, cols as u32, inner as u32],
            cols.div_ceil(tile) as u32,
            padded_rows.div_ceil(tile) as u32,
        );
        let bias = format!("{name}.bias");
        if self.weights.contains(&bias) {
            let bias = self.weight(&bias)?;
            self.op(Op::Bias, &[&out, &bias], rows, cols, 0)
        } else {
            Ok(out)
        }
    }

    pub fn norm_width(
        &mut self,
        name: &str,
        x: &Data,
        rows: usize,
        width: usize,
        eps: f32,
    ) -> Result<Data> {
        let scale = self.weight(&format!("{name}.weight"))?;
        let bias = self.weight(&format!("{name}.bias"))?;
        self.element(Op::Norm, &[x, &scale, &bias], rows, width, 0, [eps, 0.])
    }

    pub fn unpack_width<const N: usize>(
        &mut self,
        inputs: [&Data; N],
        rows: usize,
        width: usize,
    ) -> Result<[Data; N]> {
        let result = (0..N)
            .map(|i| self.element(Op::Unpack, &inputs, rows, width, N, [i as f32, 0.]))
            .collect::<Result<Vec<_>>>()?;
        result.try_into().map_err(|_| "invalid QKV layout".into())
    }

    pub fn attention_heads(
        &mut self,
        q: &Data,
        k: &Data,
        v: &Data,
        [nq, nk]: [usize; 2],
        heads: usize,
    ) -> Result<Data> {
        let out = self.scratch(rows_bytes(nq, heads * CHANNELS))?;
        let pipeline = self.attention.clone();
        self.dispatch(
            &pipeline,
            &[q, k, v, &out],
            &[
                nq as u32,
                nk as u32,
                CHANNELS as u32,
                (1. / (CHANNELS as f32).sqrt()).to_bits(),
            ],
            nq as u32,
            heads as u32,
        );
        Ok(out)
    }

    pub fn clear_streamed(&mut self) {
        self.streamed.clear()
    }
    pub fn limit(&self) -> u64 {
        self.limit
    }
    pub fn allocated(&self) -> u64 {
        self.allocated
    }
    pub fn cache_bytes(&self) -> u64 {
        self.cache_bytes
    }
    pub fn peak(&self) -> u64 {
        self.peak
    }
    pub fn dummy(&self) -> Data {
        self.dummy.clone()
    }
}
#[derive(Clone, Copy)]
#[repr(u32)]
pub enum Op {
    Norm,
    Rms,
    Add,
    Bias,
    Gelu,
    Concat,
    Prepend,
    DropFirst,
    Step,
    Unpack,
}

pub fn rows_bytes(rows: usize, cols: usize) -> u64 {
    (rows * cols * size_of::<f32>()) as u64
}

fn buffer(device: &wgpu::Device, size: u64, usage: Usage, mapped_at_creation: bool) -> Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("resident resident buffer"),
        size,
        usage,
        mapped_at_creation,
    })
}

pub fn read_back(device: &mut Resident<'_>, data: &Data, len: usize) -> Result<Vec<f32>> {
    let size = rows_bytes(len, 1);
    device.charge(size)?;
    let gpu = device.gpu;
    let download = buffer(gpu.device(), size, Usage::MAP_READ | Usage::COPY_DST, false);
    let (tx, rx) = mpsc::sync_channel(1);
    let encoder = device.encoder();
    encoder.copy_buffer_to_buffer(data, 0, &download, 0, size);
    encoder.map_buffer_on_submit(&download, wgpu::MapMode::Read, .., move |result| {
        let _ = tx.send(result);
    });
    device.submit(false)?;
    gpu.device().poll(wgpu::PollType::wait_indefinitely())?;
    rx.recv()??;
    let mapped = download.get_mapped_range(..)?;
    let out = bytemuck::cast_slice::<u8, f32>(&mapped).to_vec();
    drop(mapped);
    download.unmap();
    Ok(out)
}

#[cfg(test)]
mod batch_tests {
    use super::*;

    #[test]
    fn mesh_batches_respect_working_memory_and_device_limits() {
        assert_eq!(mesh_tile_batch(1024 * MIB, 64 * MIB, 65535), 4096);
        assert_eq!(mesh_tile_batch(512 * MIB, 64 * MIB, 65535), 2048);
        assert_eq!(mesh_tile_batch(511 * MIB, 64 * MIB, 65535), 1024);
        assert_eq!(mesh_tile_batch(4096 * MIB, 32 * MIB, 65535), 2048);
        assert_eq!(mesh_tile_batch(4096 * MIB, 64 * MIB, 2048), 2048);
    }
}
