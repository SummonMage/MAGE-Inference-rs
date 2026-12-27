//! F32 attention for (tokens, heads, width) tensors. The two
//! rocBLAS products and row softmax share the projection handle's default
//! stream. Only Q/K/V and the result cross PCIe, not the quadratic scores.
use super::{
    Buffer, Context, Device, Error, Result, STATE, Tensor, check, hipMemcpy, rocblas_sgemm,
};
use candle_core_010 as candle_core;
use std::cell::RefCell;
use std::ffi::{c_char, c_void};
use std::ptr::{null, null_mut};

type Handle = *mut c_void;

// Loading BF16, quantizing it to Q4_K and immediately decoding to F32 was
// taking far longer than the GPU product. Stream the original checkpoint
// directly instead. Drop one-shot caches after each projection.
struct Matrix {
    buffer: Buffer,
    m: usize,
    k: usize,
}

/// Single-checkpoint weight cache. Drop between stages to release resident weights.
#[derive(Default)]
pub struct DenseCache {
    layers: std::collections::HashMap<String, Matrix>,
    bytes: usize,
    pending: Option<std::thread::JoinHandle<std::collections::HashMap<String, Tensor>>>,
    ready: std::collections::HashMap<String, Tensor>,
}

impl Matrix {
    fn load(
        vb: &candle_nn::VarBuilder<'_>,
        ctx: &mut Context,
        budget: usize,
        cache: &mut DenseCache,
        n: usize,
        packed: bool,
    ) -> Result<Option<Self>> {
        let dtype = if packed {
            candle_core::DType::BF16
        } else {
            candle_core::DType::F32
        };
        let w = match cache.ready.remove(&vb.prefix()) {
            Some(w) if w.dtype() == dtype => w,
            _ => vb.get_unchecked_dtype("weight", dtype)?,
        };
        let (m, k) = w.dims2()?;
        let bytes = w.elem_count() * dtype.size_in_bytes();
        let io = ctx.input.bytes.max(n * k * 4) + ctx.output.bytes.max(n * m * 4);
        let expand = if packed { m * k * 4 } else { 0 };
        if bytes + io + expand > budget {
            return Ok(None);
        }
        // New shapes (especially the large conditioning layer) can require
        // larger workspaces. Evict only as many matrices as necessary.
        if ctx.overflow.bytes + bytes + io > budget {
            ctx.overflow = Buffer::default();
        }
        let required = bytes + io + ctx.overflow.bytes.max(expand);
        cache.layers.retain(|_, w| {
            if cache.bytes + required > budget {
                cache.bytes -= w.buffer.bytes;
                false
            } else {
                true
            }
        });
        let mut buffer = Buffer::default();
        if packed {
            let (storage, layout) = w.storage_and_layout();
            let (candle_core::Storage::Cpu(candle_core::CpuStorage::BF16(src)), Some((start, end))) =
                (&*storage, layout.contiguous_offsets())
            else {
                return Err(Error::Msg("invalid BF16 checkpoint layout".into()));
            };
            let data = &src[start..end];
            buffer.reserve(bytes.div_ceil(4))?;
            // SAFETY: destination covers the contiguous BF16 slice. H2D is synchronous.
            check(
                unsafe { hipMemcpy(buffer.data, data.as_ptr().cast(), size_of_val(data), 1) },
                "BF16 upload",
            )?;
            ctx.overflow.reserve(m * k)?;
        } else {
            buffer.upload(&w)?;
        }
        Ok(Some(Self { buffer, m, k }))
    }
}

impl DenseCache {
    // Overlap the next block's page faults with this block's GPU work.
    // Keep at most two blocks of host buffers, never duplicate cached weights.
    /// Stage only weights missing from the resident cache, one block ahead.
    pub fn next_block(
        &mut self,
        next: Option<candle_nn::VarBuilder<'static>>,
        projections: &[&str],
    ) {
        self.ready = self
            .pending
            .take()
            .and_then(|reader| reader.join().ok())
            .unwrap_or_default();
        let Some(next) = next else { return };
        if !STATE.with(|state| state.borrow().is_some()) || !KERNEL.with(|k| k.borrow().is_some()) {
            return;
        }
        let missing: Vec<_> = projections
            .iter()
            .map(|&name| next.pp(name))
            .filter(|vb| !self.layers.contains_key(&vb.prefix()))
            .collect();
        if !missing.is_empty() {
            self.pending = std::thread::Builder::new()
                .spawn(move || {
                    missing
                        .into_iter()
                        .filter_map(|vb| {
                            let w = vb
                                .get_unchecked_dtype("weight", candle_core::DType::BF16)
                                .ok()?;
                            Some((vb.prefix(), w))
                        })
                        .collect()
                })
                .ok();
        }
    }

    pub fn linear(
        &mut self,
        vb: &candle_nn::VarBuilder<'_>,
        x: &Tensor,
        bias: bool,
    ) -> Result<Option<Tensor>> {
        let budget = super::projection_budget();
        if budget == 0
            || std::env::var_os("ARCANA_Q4_ROCM").as_deref() != Some("1".as_ref())
            || std::env::var_os("ARCANA_Q4_PACKED_ONLY").is_some()
        {
            return Ok(None);
        }
        let key = vb.prefix();
        let (n, width) = x.dims2()?;
        STATE.with(|state| {
            let mut state = state.borrow_mut();
            if state.is_none() {
                let mut ctx = Context::default();
                // SAFETY: this thread owns the handle until Context::drop.
                check(
                    unsafe { super::rocblas_create_handle(&mut ctx.handle) },
                    "init",
                )?;
                eprintln!(
                    "ROCm · native weights · {} MiB projection budget",
                    budget >> 20
                );
                *state = Some(ctx);
            }
            let ctx = state.as_mut().unwrap();
            let packed = KERNEL.with(|kernel| kernel.borrow().is_some());
            let streamed;
            let w = if let Some(w) = self.layers.get(&key) {
                w
            } else {
                let Some(w) = Matrix::load(vb, ctx, budget, self, n, packed)? else {
                    let w = vb.get_unchecked("weight")?;
                    let m = w.dim(0)?;
                    return candle_core::Module::forward(
                        &candle_nn::Linear::new(
                            w,
                            if bias { Some(vb.get(m, "bias")?) } else { None },
                        ),
                        x,
                    )
                    .map(Some);
                };
                if self.bytes
                    + w.buffer.bytes
                    + ctx.input.bytes
                    + ctx.output.bytes
                    + ctx.overflow.bytes
                    + (256 << 20)
                    <= budget
                {
                    self.bytes += w.buffer.bytes;
                    self.layers.entry(key).or_insert(w)
                } else {
                    streamed = w;
                    &streamed
                }
            };
            let (m, k) = (w.m, w.k);
            if width != k || [m, n, k].iter().any(|&v| v == 0 || v > i32::MAX as usize) {
                return Err(Error::Msg("invalid projection dimensions".into()));
            }
            let data = if packed {
                ctx.overflow.reserve(m * k)?;
                KERNEL.with(|kernel| {
                    kernel
                        .borrow()
                        .as_ref()
                        .unwrap()
                        .expand(&w.buffer, &ctx.overflow, m * k)
                })?;
                ctx.overflow.data
            } else {
                w.buffer.data
            };
            let y = ctx.multiply(data, x, m, n, k, m * n)?;
            Ok(Some(if bias {
                y.broadcast_add(&vb.get(m, "bias")?)?
            } else {
                y
            }))
        })
    }
}

#[link(name = "hiprtc")]
unsafe extern "C" {
    fn hiprtcCreateProgram(
        program: *mut Handle,
        source: *const c_char,
        name: *const c_char,
        count: i32,
        headers: *const *const c_char,
        names: *const *const c_char,
    ) -> i32;
    fn hiprtcCompileProgram(program: Handle, count: i32, options: *const *const c_char) -> i32;
    fn hiprtcGetCodeSize(program: Handle, size: *mut usize) -> i32;
    fn hiprtcGetCode(program: Handle, code: *mut u8) -> i32;
    fn hiprtcDestroyProgram(program: *mut Handle) -> i32;
}

unsafe extern "C" {
    fn hipModuleLoadData(module: *mut Handle, data: *const u8) -> i32;
    fn hipModuleUnload(module: Handle) -> i32;
    fn hipModuleGetFunction(func: *mut Handle, module: Handle, name: *const c_char) -> i32;
    fn hipModuleLaunchKernel(
        kernel: Handle,
        gx: u32,
        gy: u32,
        gz: u32,
        bx: u32,
        by: u32,
        bz: u32,
        shared: u32,
        stream: Handle,
        params: *mut Handle,
        extra: *mut Handle,
    ) -> i32;
}

// One workgroup per query. For causal GQA, `first` includes the tile's
// global query offset. Masked positions must be zero for the second GEMM.
const SOURCE: &std::ffi::CStr = c"
extern \"C\" __global__ void expand(const unsigned short *src, unsigned *dst, unsigned count) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) dst[i] = (unsigned)src[i] << 16;
}
extern \"C\" __global__ void im2col(const float *src, float *dst, int h, int w, int first, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int y = (i + first) / w + blockIdx.y / 3 % 3 - 1;
    int x = (i + first) % w + blockIdx.y % 3 - 1;
    dst[blockIdx.y * n + i] = (unsigned)y < h && (unsigned)x < w
        ? src[(blockIdx.y / 9 * h + y) * w + x] : 0.f;
}
extern \"C\" __global__ void softmax(float *scores, int n, int first) {
    __shared__ float scratch[256];
    int t = threadIdx.x;
    int row = blockIdx.x;
    float *p = scores + row * n;
    int end = first < 0 ? n : first + row + 1;
    float m = -__builtin_inff();
    for (int j = t; j < end; j += 256) m = fmaxf(m, p[j]);
    scratch[t] = m;
    __syncthreads();
    for (int stride = 128; stride; stride >>= 1) {
        if (t < stride) scratch[t] = fmaxf(scratch[t], scratch[t + stride]);
        __syncthreads();
    }
    m = scratch[0];
    __syncthreads();
    float sum = 0;
    for (int j = t; j < n; j += 256) {
        float x = j < end ? expf(p[j] - m) : 0;
        p[j] = x;
        sum += x;
    }
    scratch[t] = sum;
    __syncthreads();
    for (int stride = 128; stride; stride >>= 1) {
        if (t < stride) scratch[t] += scratch[t + stride];
        __syncthreads();
    }
    float r = 1.f / scratch[0];
    for (int j = t; j < end; j += 256) p[j] *= r;
}";

#[derive(Default)]
struct Kernel {
    module: Handle,
    function: Handle,
    expand: Handle,
    im2col: Handle,
}

impl Drop for Kernel {
    fn drop(&mut self) {
        if !self.module.is_null() {
            // SAFETY: uniquely owned module, resident through D2H.
            unsafe { hipModuleUnload(self.module) };
        }
    }
}

impl Kernel {
    fn compile() -> Result<Self> {
        let mut program = null_mut();
        let mut kernel = Self::default();
        let mut size = 0;
        // SAFETY: static NUL-terminated source and names, no extra headers.
        // Destroy the compiler program even when device libraries are absent.
        unsafe {
            check(
                hiprtcCreateProgram(
                    &mut program,
                    SOURCE.as_ptr(),
                    c"attention.hip".as_ptr(),
                    0,
                    null(),
                    null(),
                ),
                "create softmax",
            )?;
            let mut compile = || -> Result<Vec<u8>> {
                check(hiprtcCompileProgram(program, 0, null()), "compile softmax")?;
                check(hiprtcGetCodeSize(program, &mut size), "softmax size")?;
                let mut code = vec![0u8; size];
                check(hiprtcGetCode(program, code.as_mut_ptr()), "softmax code")?;
                Ok(code)
            };
            let code = compile();
            hiprtcDestroyProgram(&mut program);
            let code = code?;
            check(
                hipModuleLoadData(&mut kernel.module, code.as_ptr()),
                "load softmax",
            )?;
            check(
                hipModuleGetFunction(&mut kernel.function, kernel.module, c"softmax".as_ptr()),
                "resolve softmax",
            )?;
            check(
                hipModuleGetFunction(&mut kernel.expand, kernel.module, c"expand".as_ptr()),
                "resolve expand",
            )?;
            check(
                hipModuleGetFunction(&mut kernel.im2col, kernel.module, c"im2col".as_ptr()),
                "resolve im2col",
            )?;
        }
        eprintln!("ROCm tiled F32 attention enabled");
        Ok(kernel)
    }

    fn expand(&self, src: &Buffer, dst: &Buffer, len: usize) -> Result<()> {
        let mut src_ptr = src.data;
        let mut dst_ptr = dst.data;
        let mut count = u32::try_from(len).map_err(|_| Error::Msg("oversized weight".into()))?;
        let mut args = [
            (&mut src_ptr as *mut *mut f32).cast(),
            (&mut dst_ptr as *mut *mut f32).cast(),
            (&mut count as *mut u32).cast(),
        ];
        // SAFETY: both buffers cover count elements and the following GEMM
        // uses the same ordered default HIP stream. No activation rounding.
        check(
            unsafe {
                hipModuleLaunchKernel(
                    self.expand,
                    count.div_ceil(256),
                    1,
                    1,
                    256,
                    1,
                    1,
                    0,
                    null_mut(),
                    args.as_mut_ptr(),
                    null_mut(),
                )
            },
            "expand BF16",
        )
    }

    fn run(
        &self,
        ctx: &Context,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        causal: bool,
        rows: usize,
    ) -> Result<Tensor> {
        let (n, heads, d) = q.dims3()?;
        let kv = k.dim(1)?;
        let plane = n * d;
        let mut workspace = Buffer::default();
        workspace.reserve(2 * plane + rows * (n + 2 * d))?;
        let mut out = vec![0f32; heads * plane];
        let head_major = |x: &Tensor| x.transpose(0, 1)?.contiguous();
        let (q, k, v) = (head_major(q)?, head_major(k)?, head_major(v)?);
        let (qs, ql) = q.storage_and_layout();
        let (ks, kl) = k.storage_and_layout();
        let (vs, vl) = v.storage_and_layout();
        let data = [(&*qs, ql), (&*ks, kl), (&*vs, vl)].map(|(s, l)| {
            let candle_core::Storage::Cpu(cpu) = s else {
                return Err(Error::Msg("expected CPU attention input".into()));
            };
            let (a, b) = l.contiguous_offsets().unwrap();
            Ok(&cpu.as_slice::<f32>()?[a..b])
        });
        let [q, k, v] = data;
        let (q, k, v) = (q?, k?, v?);
        let scale = 1.0 / (d as f32).sqrt();
        let (width, tokens) = (d as i32, n as i32);
        // SAFETY: one contiguous F32 arena holds two whole KV planes, two
        // rows*d buffers and rows*n scores. Shapes are checked at dispatch.
        // Each row-major matrix is column-major transposed for rocBLAS.
        unsafe {
            let keys = workspace.data;
            let values = keys.add(plane);
            let queries = values.add(plane);
            let output = queries.add(rows * d);
            let mut scores = output.add(rows * d);
            for h in 0..heads {
                if h % (heads / kv) == 0 {
                    let off = (h / (heads / kv)) * plane;
                    check(
                        hipMemcpy(keys, k[off..].as_ptr(), plane * 4, 1),
                        "attention K",
                    )?;
                    check(
                        hipMemcpy(values, v[off..].as_ptr(), plane * 4, 1),
                        "attention V",
                    )?;
                }
                for start in (0..n).step_by(rows) {
                    let count = rows.min(n - start);
                    let off = h * plane + start * d;
                    let bytes = count * d * 4;
                    check(
                        hipMemcpy(queries, q[off..].as_ptr(), bytes, 1),
                        "attention Q",
                    )?;
                    check(
                        rocblas_sgemm(
                            ctx.handle,
                            112,
                            111,
                            tokens,
                            count as i32,
                            width,
                            &scale,
                            keys,
                            width,
                            queries,
                            width,
                            &0.,
                            scores,
                            tokens,
                        ),
                        "attention scores",
                    )?;
                    let mut first = if causal { start as i32 } else { -1 };
                    let mut len = tokens;
                    let mut params = [
                        (&raw mut scores).cast(),
                        (&raw mut len).cast(),
                        (&raw mut first).cast(),
                    ];
                    check(
                        hipModuleLaunchKernel(
                            self.function,
                            count as u32,
                            1,
                            1,
                            256,
                            1,
                            1,
                            0,
                            null_mut(),
                            params.as_mut_ptr(),
                            null_mut(),
                        ),
                        "attention softmax",
                    )?;
                    check(
                        rocblas_sgemm(
                            ctx.handle,
                            111,
                            111,
                            width,
                            count as i32,
                            tokens,
                            &1.,
                            values,
                            width,
                            scores,
                            tokens,
                            &0.,
                            output,
                            width,
                        ),
                        "attention values",
                    )?;
                    check(
                        hipMemcpy(out[off..].as_mut_ptr(), output, bytes, 2),
                        "attention D2H",
                    )?;
                }
            }
        }
        Tensor::from_vec(out, (heads, n, d), &Device::Cpu)?
            .transpose(0, 1)?
            .contiguous()?
            .flatten_from(1)
    }
}

thread_local! {
    static KERNEL: RefCell<Option<Kernel>> = RefCell::new(Kernel::compile().map_err(|e| {
        eprintln!("ROCm softmax unavailable, using CPU attention: {e}");
    }).ok());
}

// Use the same projection context as the preceding Q/K/V. Don't initialize
// a second rocBLAS handle or retain the arena during subsequent projections.
// Spatially tiled im2col keeps scratch bounded at the decoder's full resolution.
pub fn vae_conv(vb: &candle_nn::VarBuilder<'_>, x: &Tensor, k: usize) -> Result<Option<Tensor>> {
    let (batch, channels, h, w) = x.dims4()?;
    let budget = super::projection_budget();
    if k != 3
        || batch != 1
        || budget == 0
        || x.dtype() != candle_core::DType::F32
        || std::env::var_os("ARCANA_Q4_ROCM").as_deref() != Some("1".as_ref())
        || std::env::var_os("ARCANA_Q4_PACKED_ONLY").is_some()
    {
        return Ok(None);
    }
    let bias = vb.get_unchecked("bias")?;
    let out = bias.dims1()?;
    let pixels = h * w;
    let inner = channels * 9;
    let tile = pixels.min(8192);
    if tile == 0
        || out == 0
        || inner == 0
        || inner > 65535
        || pixels > i32::MAX as usize / channels.max(out)
        || (x.elem_count() + out * pixels + inner * (out + tile)) * 4 > budget
    {
        return Ok(None);
    }
    STATE.with(|state| {
        KERNEL.with(|kernel| {
            let mut state = state.borrow_mut();
            let kernel = kernel.borrow();
            let (Some(ctx), Some(kernel)) = (state.as_mut(), kernel.as_ref()) else {
                return Ok(None);
            };
            let mut weights = Buffer::default();
            weights.upload(&vb.get((out, channels, 3, 3), "weight")?)?;
            ctx.input.upload(x)?;
            ctx.output.reserve(out * pixels)?;
            ctx.overflow.reserve(inner * tile)?;
            for first in (0..pixels).step_by(tile) {
                let n = (pixels - first).min(tile);
                let mut src = ctx.input.data;
                let mut dst = ctx.overflow.data;
                let mut sizes = [h as i32, w as i32, first as i32, n as i32];
                let mut args = [
                    (&mut src as *mut *mut f32).cast(),
                    (&mut dst as *mut *mut f32).cast(),
                    (&mut sizes[0] as *mut i32).cast(),
                    (&mut sizes[1] as *mut i32).cast(),
                    (&mut sizes[2] as *mut i32).cast(),
                    (&mut sizes[3] as *mut i32).cast(),
                ];
                // SAFETY: one row per channel/kernel position, zero padded at
                // boundaries. Column-major C is a view of this tile in NCHW.
                unsafe {
                    check(
                        hipModuleLaunchKernel(
                            kernel.im2col,
                            n.div_ceil(256) as u32,
                            inner as u32,
                            1,
                            256,
                            1,
                            1,
                            0,
                            null_mut(),
                            args.as_mut_ptr(),
                            null_mut(),
                        ),
                        "VAE im2col",
                    )?;
                    check(
                        rocblas_sgemm(
                            ctx.handle,
                            111,
                            111,
                            n as i32,
                            out as i32,
                            inner as i32,
                            &1.,
                            dst,
                            n as i32,
                            weights.data,
                            inner as i32,
                            &0.,
                            ctx.output.data.add(first),
                            pixels as i32,
                        ),
                        "VAE convolution",
                    )?;
                }
            }
            let mut data = vec![0f32; out * pixels];
            // SAFETY: synchronous copy of the entire initialized output.
            check(
                unsafe { hipMemcpy(data.as_mut_ptr(), ctx.output.data, data.len() * 4, 2) },
                "VAE result",
            )?;
            let y = Tensor::from_vec(data, (1, out, h, w), &Device::Cpu)?;
            Ok(Some(y.broadcast_add(&bias.reshape((1, out, 1, 1))?)?))
        })
    })
}

pub fn attention(q: &Tensor, k: &Tensor, v: &Tensor, causal: bool) -> Result<Option<Tensor>> {
    if super::projection_budget() == 0
        || std::env::var_os("ARCANA_Q4_ROCM").as_deref() != Some("1".as_ref())
        || std::env::var_os("ARCANA_Q4_PACKED_ONLY").is_some()
    {
        return Ok(None);
    }
    let (n, heads, d) = q.dims3()?;
    let kv = k.dim(1)?;
    const LIMIT: usize = 128 * 1024 * 1024 / size_of::<f32>();
    if n == 0
        || d == 0
        || kv == 0
        || !heads.is_multiple_of(kv)
        || k.dims3()? != (n, kv, d)
        || v.dims() != k.dims()
        || [q, k, v]
            .iter()
            .any(|x| x.dtype() != candle_core::DType::F32 || !x.device().is_cpu())
        || heads == 0
        || n.saturating_mul(d) >= LIMIT / 2
        || n.saturating_mul(heads).saturating_mul(d) > i32::MAX as usize
    {
        return Ok(None);
    }
    let rows = n.min(2048).min((LIMIT - 2 * n * d) / (n + 2 * d));
    if rows == 0 {
        return Ok(None);
    }
    STATE.with(|state| {
        let state = state.borrow();
        let Some(ctx) = state.as_ref() else {
            return Ok(None);
        };
        KERNEL.with(|kernel| {
            kernel
                .borrow()
                .as_ref()
                .map(|kfn| kfn.run(ctx, q, k, v, causal, rows))
                .transpose()
        })
    })
}

#[test]
#[ignore = "requires a ROCm device"]
fn rocm_projection_and_tiled_convolution_match_cpu() -> Result<()> {
    use candle_core::Module;
    let tensor = |dims: &[usize]| {
        let data: Vec<_> = (0..dims.iter().product::<usize>())
            .map(|i| ((i % 17) as f32 - 8.) / 16.)
            .collect();
        Tensor::from_vec(data, dims, &Device::Cpu)
    };
    let weights = tensor(&[32, 64])?;
    let bias = tensor(&[32])?;
    let filters = tensor(&[8, 4, 3, 3])?;
    let offset = tensor(&[8])?;
    let vb = candle_nn::VarBuilder::from_tensors(
        [
            ("proj.weight".into(), weights.clone()),
            ("proj.bias".into(), bias.clone()),
            ("conv.weight".into(), filters.clone()),
            ("conv.bias".into(), offset.clone()),
        ]
        .into_iter()
        .collect(),
        candle_core::DType::F32,
        &Device::Cpu,
    );
    let expected = candle_nn::Linear::new(weights, Some(bias));
    let mut cache = DenseCache::default();
    for n in [3, 7] {
        let x = tensor(&[n, 64])?;
        let y = cache
            .linear(&vb.pp("proj"), &x, true)?
            .expect("enable ARCANA_Q4_ROCM=1");
        let diff = (y - expected.forward(&x)?)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert!(diff < 1e-5, "projection error {diff}");
    }
    drop(cache);
    let x = tensor(&[1, 4, 85, 97])?;
    let y = vae_conv(&vb.pp("conv"), &x, 3)?.expect("ROCm convolution unavailable");
    let reference = x
        .conv2d(&filters, 1, 1, 1, 1)?
        .broadcast_add(&offset.reshape((1, 8, 1, 1))?)?;
    let diff = (y - reference)?.abs()?.max_all()?.to_scalar::<f32>()?;
    assert!(diff < 1e-5, "convolution error {diff}");
    Ok(())
}

#[test]
#[ignore = "requires a ROCm device"]
fn rocm_attention_matches_grouped_causal_and_joint_across_tiles() -> Result<()> {
    let mut ctx = Context::default();
    check(
        unsafe { super::rocblas_create_handle(&mut ctx.handle) },
        "init",
    )?;
    let kernel = Kernel::compile()?;
    for (n, heads, kv, d, causal) in [(259, 4, 2, 128, true), (281, 2, 2, 256, false)] {
        let input = |h: usize, scale: f64| -> Result<Tensor> {
            (Tensor::arange(0f32, (n * h * d) as f32, &Device::Cpu)? * scale)?
                .sin()?
                .reshape((n, h, d))
        };
        let (q, k, v) = (input(heads, 0.11)?, input(kv, 0.17)?, input(kv, 0.019)?);
        let actual = kernel.run(&ctx, &q, &k, &v, causal, 128)?;
        let expand = |x: &Tensor| -> Result<Tensor> {
            x.transpose(0, 1)?
                .unsqueeze(1)?
                .broadcast_as((kv, heads / kv, n, d))?
                .contiguous()?
                .reshape((heads, n, d))
        };
        let mut scores =
            (q.transpose(0, 1)?.contiguous()?.matmul(&expand(&k)?.t()?)? / (d as f64).sqrt())?;
        if causal {
            let mask = (0..n * n)
                .map(|i| if i % n > i / n { f32::NEG_INFINITY } else { 0. })
                .collect::<Vec<_>>();
            scores = scores.broadcast_add(&Tensor::from_vec(mask, (n, n), &Device::Cpu)?)?;
        }
        let expected = candle_nn::ops::softmax_last_dim(&scores)?
            .matmul(&expand(&v)?)?
            .transpose(0, 1)?
            .reshape((n, heads * d))?;
        let err = (actual - expected)?.abs()?.max_all()?.to_scalar::<f32>()?;
        eprintln!("ROCm attention causal={causal}: maximum absolute error {err}");
        assert!(err < 0.0001);
    }
    Ok(())
}
