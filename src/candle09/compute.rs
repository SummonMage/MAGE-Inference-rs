use crate::{memory::Reservation, runtime::Session};
use candle_core::{D, Device, Error, Result, Tensor};
use std::sync::OnceLock;

fn session() -> Result<&'static Session> {
    Session::current().map_err(Error::Msg)
}

// A positive lease resolves auto to Vulkan even in CPU-only binaries.
pub(super) fn backend() -> Result<&'static str> {
    static BACKEND: OnceLock<std::result::Result<&'static str, String>> = OnceLock::new();
    BACKEND.get_or_init(|| {
        let session = Session::current()?;
        let explicit = std::env::var("MAGE_BACKEND").as_deref() == Ok("vulkan");
        if explicit && session.gib() == 0 {
            return Err("Vulkan requires a positive ARCANA_VRAM_GIB".into());
        }
        if !cfg!(feature = "vulkan") && session.backend() == "vulkan" && !explicit {
            return Ok("cpu");
        }
        Ok(session.backend())
    }).clone().map_err(Error::Msg)
}

pub fn device() -> Result<Device> {
    device_for("cpu")
}

/// A CLI preference only applies when the worker has not selected a backend.
pub fn device_for(preference: &str) -> Result<Device> {
    static CUDA: OnceLock<std::result::Result<Device, String>> = OnceLock::new();
    static METAL: OnceLock<std::result::Result<Device, String>> = OnceLock::new();
    let backend = match backend()? {
        "auto" => preference,
        other => other,
    };
    match backend {
        #[cfg(feature = "vulkan")]
        "vulkan" => {
            super::dispatch::Vulkan::shared().map_err(Error::wrap)?;
            Ok(Device::Cpu)
        }
        #[cfg(not(feature = "vulkan"))]
        "vulkan" => candle_core::bail!("Vulkan support is not compiled in"),
        "cuda" => CUDA.get_or_init(|| Device::new_cuda(0).map_err(|e| e.to_string())).clone().map_err(Error::Msg),
        "metal" => METAL.get_or_init(|| Device::new_metal(0).map_err(|e| e.to_string())).clone().map_err(Error::Msg),
        _ => Ok(Device::Cpu),
    }
}

fn workspace(x: &Tensor, elements: usize) -> Result<Option<Reservation<'static>>> {
    let session = session()?;
    if x.device().is_cpu() || session.gib() == 0 && session.backend() == "auto" {
        return Ok(None);
    }
    session
        .budget()
        .reserve(elements.saturating_mul(x.dtype().size_in_bytes()) as u64)
        .map(Some)
        .map_err(|e| Error::Msg(e.to_string()))
}

pub(super) fn projection(x: &Tensor, op: &super::Linear) -> Result<Option<Reservation<'static>>> {
    if x.device().is_cpu() {
        session()?;
        return Ok(None);
    }
    let rows = x.elem_count() / x.dim(D::Minus1)?.max(1);
    workspace(x, rows.saturating_mul(op.weight().dim(0)?))
}

pub fn matmul(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    #[cfg(feature = "vulkan")]
    if a.device().is_cpu() && b.device().is_cpu() && backend()? == "vulkan" {
        if let (Ok((rows, inner)), Ok((k, cols))) = (a.dims2(), b.dims2()) {
            if inner != k || a.dtype() != b.dtype() {
                candle_core::bail!("incompatible matrix operands")
            }
            let gpu = super::dispatch::Vulkan::shared().map_err(Error::wrap)?;
            let output = gpu
                .project(&pack(a)?, &pack(&b.t()?)?, inner)
                .map_err(Error::wrap)?;
            return Tensor::from_vec(output, (rows, cols), a.device())?.to_dtype(a.dtype());
        }
        crate::runtime::trace::transfer(0, 0, true);
    }
    let rows = a.elem_count() / a.dim(D::Minus1)?.max(1);
    let _lease = workspace(a, rows.saturating_mul(b.dim(D::Minus1)?))?;
    a.matmul(b)
}

#[cfg(feature = "vulkan")]
fn pack(t: &Tensor) -> Result<Vec<f32>> {
    t.to_dtype(candle_core::DType::F32)?
        .contiguous()?
        .flatten_all()?
        .to_vec1()
}

/// Scaled attention over [..., tokens, width]. Bias is additive, broadcastable
/// to [..., queries, keys]. Causal queries align to the end of the KV cache.
pub fn attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    scale: f64,
    bias: Option<&Tensor>,
    causal: bool,
) -> Result<Tensor> {
    let n = q.dim(D::Minus2)?;
    let m = k.dim(D::Minus2)?;
    if n == 0 || m == 0 || (causal && n > m) || v.dim(D::Minus2)? != m {
        candle_core::bail!("invalid attention sequence lengths")
    }
    let groups = q.elem_count() / n / q.dim(D::Minus1)?.max(1);
    #[cfg(feature = "vulkan")]
    if q.device().is_cpu() && backend()? == "vulkan" {
        let d = q.dim(D::Minus1)?;
        // A single cached query can see all keys. Multi-token cached
        // prefixes need a shifted mask, not the upper-left causal mask.
        let gpu = super::dispatch::Vulkan::shared().map_err(Error::wrap)?;
        let limit = gpu.limits().max_storage_buffer_binding_size as usize / 4;
        if bias.is_none()
            && (!causal || n == m || n == 1)
            && k.dims() == v.dims()
            && k.dim(D::Minus1)? == d
            && k.dims()[..k.rank() - 2] == q.dims()[..q.rank() - 2]
            && d <= 1024
            && n.max(m).max(groups) <= 65535
            && q.elem_count().max(k.elem_count()) <= limit
        {
            let shape = crate::attention::AttentionShape {
                heads: groups,
                query_tokens: n,
                key_tokens: m,
                channels: d,
            };
            let mut queries = pack(q)?;
            let factor = (scale * (d as f64).sqrt()) as f32;
            if factor != 1. {
                queries.iter_mut().for_each(|value| *value *= factor);
            }
            let (keys, values) = (pack(k)?, pack(v)?);
            let out = if causal && n == m {
                gpu.attention_causal(shape, &queries, &keys, &values)
            } else {
                gpu.attention(shape, &queries, &keys, &values)
            }
            .map_err(Error::wrap)?;
            return Tensor::from_vec(out, q.shape(), q.device())?.to_dtype(q.dtype());
        }
        crate::runtime::trace::transfer(0, 0, true);
    }
    let row = groups.saturating_mul(m).max(1);
    let tile = (8_388_608 / row).clamp(1, 256).min(n);
    let _lease = workspace(q, row.saturating_mul(tile * 3)
        .saturating_add(groups.saturating_mul(n).saturating_mul(v.dim(D::Minus1)?).saturating_mul(2)))?;
    let kt = k.contiguous()?.t()?;
    let v = v.contiguous()?;
    let mut parts = Vec::new();
    for start in (0..n).step_by(tile) {
        let len = tile.min(n - start);
        let mut scores = (q.narrow(D::Minus2, start, len)?.contiguous()?.matmul(&kt)? * scale)?;
        if let Some(b) = bias {
            let b = if b.rank() >= 2 && b.dim(D::Minus2)? == n {
                b.narrow(D::Minus2, start, len)?
            } else {
                b.clone()
            };
            scores = scores.broadcast_add(&b)?;
        }
        if causal {
            let mask: Vec<_> = (start..start + len)
                .flat_map(|i| (0..m).map(move |j| if j > i + (m - n) { f32::NEG_INFINITY } else { 0. }))
                .collect();
            let mask = Tensor::from_vec(mask, (len, m), q.device())?.to_dtype(q.dtype())?;
            scores = scores.broadcast_add(&mask)?;
        }
        parts.push(candle_nn_09::ops::softmax_last_dim(&scores)?.matmul(&v)?);
    }
    Tensor::cat(&parts, D::Minus2)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matrix_layout_and_cached_single_query() -> Result<()> {
        let a = Tensor::new(&[[1f32, 2., 3.], [0., 2., 1.]], &Device::Cpu)?;
        let out = matmul(&a, &a.t()?)?;
        assert_eq!(out.to_vec2::<f32>()?, [[14., 7.], [7., 5.]]);
        let q = Tensor::new(&[[1f32, 2., 3.]], &Device::Cpu)?;
        let k = Tensor::zeros_like(&a)?;
        let cached = attention(&q, &k, &a, 1., None, true)?;
        assert_eq!(cached.to_vec2::<f32>()?, [[0.5, 2., 2.]]);
        let prefill = attention(&a, &k, &a, 1., None, true)?;
        assert_eq!(prefill.to_vec2::<f32>()?, [[1., 2., 3.], [0.5, 2., 2.]]);
        Ok(())
    }

    #[test]
    fn tiled_bias_and_cached_causality() -> Result<()> {
        let dev = Device::Cpu;
        let q = Tensor::zeros((2, 257, 1), candle_core::DType::F32, &dev)?;
        let k = Tensor::zeros((2, 258, 1), q.dtype(), &dev)?;
        let v = Tensor::arange(0f32, 258., &dev)?.reshape((1, 258, 1))?.repeat((2, 1, 1))?;
        let bias = Tensor::zeros((257, 258), q.dtype(), &dev)?;
        let y = attention(&q, &k, &v, 1., Some(&bias), true)?.to_vec3::<f32>()?;
        assert_eq!(y[0][0][0], 0.5);
        assert!((y[1][256][0] - 128.5).abs() < 1e-3);
        Ok(())
    }
}
