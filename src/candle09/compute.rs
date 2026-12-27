use crate::{memory::Reservation, runtime::Session};
use candle_core::{D, Device, Error, Result, Tensor};
use std::sync::OnceLock;

fn session() -> Result<&'static Session> {
    Session::current().map_err(Error::Msg)
}

pub fn device() -> Result<Device> {
    device_for("cpu")
}

/// A CLI preference only applies when the worker has not selected a backend.
pub fn device_for(preference: &str) -> Result<Device> {
    static CUDA: OnceLock<std::result::Result<Device, String>> = OnceLock::new();
    static METAL: OnceLock<std::result::Result<Device, String>> = OnceLock::new();
    let backend = match session()?.backend() {
        "auto" => preference,
        other => other,
    };
    match backend {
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
    let rows = a.elem_count() / a.dim(D::Minus1)?.max(1);
    let _lease = workspace(a, rows.saturating_mul(b.dim(D::Minus1)?))?;
    a.matmul(b)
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
