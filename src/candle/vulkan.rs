//! Stage Candle 0.10 tensors through the same budgeted Vulkan device as 0.9.
use super::{DType, QMatMul, Result, Tensor};
use crate::{attention::AttentionShape, dispatch::Vulkan, runtime::Session};
use candle_core_010::Error;
use std::sync::Arc;

pub(super) fn gpu() -> Result<Option<Arc<Vulkan>>> {
    let session = Session::current().map_err(Error::Msg)?;
    match session.backend() {
        "cpu" => Ok(None),
        "auto" if session.gib() == 0 => Ok(None),
        "auto" | "vulkan" => Vulkan::shared().map(Some).map_err(Error::wrap),
        other => candle_core_010::bail!("unsupported Candle backend {other}"),
    }
}

fn flat(t: &Tensor) -> Result<Vec<f32>> {
    t.to_dtype(DType::F32)?
        .contiguous()?
        .flatten_all()?
        .to_vec1()
}

pub(super) fn project(
    gpu: &Vulkan,
    x: &Tensor,
    op: &QMatMul,
    bias: Option<&Tensor>,
    dtype: DType,
) -> Result<Tensor> {
    let (cols, inner) = match op {
        QMatMul::QTensor(w) => w.shape().dims2()?,
        QMatMul::Tensor(w) | QMatMul::TensorF16(w) => w.dims2()?,
    };
    let mut dims = x.dims().to_vec();
    if dims.last() != Some(&inner) {
        candle_core_010::bail!("projection expected {inner} input channels, got {dims:?}");
    }
    *dims.last_mut().unwrap() = cols;
    let input = flat(x)?;
    let values = match op {
        QMatMul::QTensor(w) => gpu.project_q4(&input, &w.data()?, inner, cols),
        QMatMul::Tensor(w) | QMatMul::TensorF16(w) => gpu.project(&input, &flat(w)?, inner),
    }
    .map_err(Error::wrap)?;
    let output = Tensor::from_vec(values, dims, x.device())?.to_dtype(dtype)?;
    match bias {
        Some(b) => output.broadcast_add(b),
        None => Ok(output),
    }
}

pub fn attention(q: &Tensor, k: &Tensor, v: &Tensor, causal: bool) -> Result<Option<Tensor>> {
    let Some(gpu) = gpu()? else { return Ok(None) };
    let (n, heads, d) = q.dims3()?;
    let kv = k.dim(1)?;
    if kv == 0 || !heads.is_multiple_of(kv) || k.dims3()? != (n, kv, d) || v.dims() != k.dims() {
        candle_core_010::bail!("invalid grouped-query dimensions");
    }
    let expand = |t: &Tensor| {
        flat(
            &t.transpose(0, 1)?
                .unsqueeze(1)?
                .expand((kv, heads / kv, n, d))?,
        )
    };
    let shape = AttentionShape {
        heads,
        query_tokens: n,
        key_tokens: n,
        channels: d,
    };
    let qh = flat(&q.transpose(0, 1)?)?;
    let (kh, vh) = (expand(k)?, expand(v)?);
    let output = if causal {
        gpu.attention_causal(shape, &qh, &kh, &vh)
    } else {
        gpu.attention(shape, &qh, &kh, &vh)
    }
    .map_err(Error::wrap)?;
    let result = Tensor::from_vec(output, (heads, n, d), q.device())?
        .transpose(0, 1)?
        .reshape((n, heads * d))?
        .to_dtype(q.dtype())?;
    Ok(Some(result))
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core_010::{Device, Module};
    use candle_nn::VarBuilder;

    fn data(shape: impl Into<candle_core_010::Shape>) -> Result<Tensor> {
        let shape = shape.into();
        let v = (0..shape.elem_count())
            .map(|i| ((i * 7 % 23) as f32 - 11.) / 17.)
            .collect::<Vec<_>>();
        Tensor::from_vec(v, shape, &Device::Cpu)
    }

    fn compare(a: Tensor, b: Tensor) -> Result<()> {
        assert_eq!(a.dims(), b.dims());
        for (x, y) in flat(&a)?.iter().zip(flat(&b)?) {
            assert!((x - y).abs() < 1e-4 * (1. + y.abs()), "{x} vs {y}");
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires MAGE_BACKEND=vulkan ARCANA_VRAM_GIB=2 and hardware Vulkan"]
    fn ideogram_operations_match_cpu() -> Result<()> {
        assert!(gpu()?.is_some());
        let weight = data((37, 19))?;
        let bias = data(37)?;
        let input = data((2, 3, 19))?;
        let dense = super::super::Linear::new(&weight, Some(bias.clone()))?;
        compare(
            dense.forward(&input)?,
            candle_nn::Linear::new(weight, Some(bias)).forward(&input)?,
        )?;
        let (q, k, v) = (data((7, 4, 13))?, data((7, 2, 13))?, data((7, 2, 13))?);
        for causal in [false, true] {
            compare(
                attention(&q, &k, &v, causal)?.unwrap(),
                super::super::ops::cpu_attention(q.clone(), k.clone(), v.clone(), causal)?,
            )?;
        }
        let image = data((2, 3, 7, 5))?;
        for k in [1, 3] {
            let weight = data((5, 3, k, k))?;
            let bias = data(5)?;
            let reference = image
                .conv2d(&weight, k / 2, 1, 1, 1)?
                .broadcast_add(&bias.reshape((1, 5, 1, 1))?)?;
            let vb = VarBuilder::from_tensors(
                [("weight".into(), weight), ("bias".into(), bias)].into(),
                DType::F32,
                &Device::Cpu,
            );
            compare(vae_conv(&vb, &image, k)?.unwrap(), reference)?;
        }
        Ok(())
    }
}

/// Same-padding NCHW convolution. Unfold is a view; materialize at most
/// one strip of patches at a time, even at the final decoder resolution.
pub fn vae_conv(vb: &candle_nn::VarBuilder<'_>, x: &Tensor, k: usize) -> Result<Option<Tensor>> {
    let Some(gpu) = gpu()? else { return Ok(None) };
    let (batch, channels, h, w) = x.dims4()?;
    let weight = vb.get_unchecked("weight")?;
    let out = weight.dim(0)?;
    if !matches!(k, 1 | 3) || weight.dims4()? != (out, channels, k, k) || w == 0 || h == 0 {
        candle_core_010::bail!("invalid decoder convolution shape");
    }
    let inner = channels * k * k;
    let weights = flat(&weight)?;
    let bias = vb.get(out, "bias")?.reshape((1, out, 1, 1))?;
    let patches = x
        .pad_with_zeros(2, k / 2, k / 2)?
        .pad_with_zeros(3, k / 2, k / 2)?
        .unfold(2, k, 1)?
        .unfold(3, k, 1)?
        .permute((0, 2, 3, 1, 4, 5))?;
    let rows = (4_194_304 / (w * inner).max(1)).max(1);
    let mut output = Vec::with_capacity(batch * h * w * out);
    for b in 0..batch {
        for y in (0..h).step_by(rows) {
            let strip = patches.narrow(0, b, 1)?.narrow(1, y, rows.min(h - y))?;
            output.extend(
                gpu.project(&flat(&strip)?, &weights, inner)
                    .map_err(Error::wrap)?,
            );
        }
    }
    let result = Tensor::from_vec(output, (batch, h, w, out), x.device())?
        .permute((0, 3, 1, 2))?
        .to_dtype(x.dtype())?
        .broadcast_add(&bias)?;
    Ok(Some(result))
}
