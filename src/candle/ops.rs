//! Shared high-level dispatch. Model code supplies checkpoint namespaces and shapes.
use super::{DType, Linear, Module, Result, Tensor, enabled, gemm};
use candle_nn::{Conv2dConfig, VarBuilder, conv2d, ops};
use std::collections::{HashMap, hash_map::Entry};

/// Retain one cache per checkpoint, with a consistent bias choice per prefix.
#[derive(Default)]
pub struct Projections {
    packed: HashMap<String, Linear>,
    dense: gemm::DenseCache,
}

impl Projections {
    pub fn next_block(&mut self, next: Option<VarBuilder<'static>>, names: &[&str]) {
        self.dense.next_block(next, names);
    }

    pub fn linear(&mut self, vb: VarBuilder, x: &Tensor, bias: bool) -> Result<Tensor> {
        if let Some(y) = self.dense.linear(&vb, x, bias)? {
            return Ok(y);
        }
        if !enabled() {
            return projection(vb, bias)?.forward(x);
        }
        let layer = match self.packed.entry(vb.prefix()) {
            Entry::Occupied(e) => e.into_mut(),
            Entry::Vacant(e) => {
                let layer = projection(vb, bias)?;
                if !layer.is_packed() {
                    return layer.forward(x);
                }
                e.insert(layer)
            }
        };
        layer.forward(x)
    }
}

fn projection(vb: VarBuilder, bias: bool) -> Result<Linear> {
    let weight = vb.get_unchecked("weight")?;
    let bias = if bias {
        Some(vb.get(weight.dim(0)?, "bias")?)
    } else {
        None
    };
    Linear::new(&weight, bias)
}

/// Single-use projection, without retaining checkpoint weights.
pub fn linear(vb: VarBuilder, x: &Tensor, bias: bool) -> Result<Tensor> {
    Projections::default().linear(vb, x, bias)
}

/// Upcast only the selected rows of a large embedding table in mixed mode.
pub fn embedding(vb: VarBuilder, ids: &Tensor) -> Result<Tensor> {
    let dtype = if enabled() { DType::BF16 } else { DType::F32 };
    vb.get_unchecked_dtype("weight", dtype)?
        .index_select(ids, 0)?
        .to_dtype(DType::F32)
}

pub fn vae_conv(vb: VarBuilder, x: &Tensor, k: usize) -> Result<Tensor> {
    if let Some(y) = gemm::vae_conv(&vb, x, k)? {
        return Ok(y);
    }
    let channels = vb.get_unchecked("bias")?.dim(0)?;
    let cfg = Conv2dConfig {
        padding: k / 2,
        ..Default::default()
    };
    conv2d(x.dim(1)?, channels, k, cfg, vb)?.forward(x)
}

/// Inputs have shape [tokens, heads, channels]; return [tokens, heads * channels].
pub fn attention(q: Tensor, k: Tensor, v: Tensor, causal: bool) -> Result<Tensor> {
    let (n, heads, d) = q.dims3()?;
    let kv = k.dim(1)?;
    if n == 0
        || d == 0
        || heads == 0
        || kv == 0
        || !heads.is_multiple_of(kv)
        || k.dims3()? != (n, kv, d)
        || v.dims() != k.dims()
    {
        candle_core_010::bail!("invalid grouped-query dimensions");
    }
    if let Some(y) = gemm::attention(&q, &k, &v, causal)? {
        return Ok(y);
    }
    let expand = |x: Tensor| -> Result<Tensor> {
        let x = x.transpose(0, 1)?;
        if kv == heads {
            x.contiguous()
        } else {
            x.unsqueeze(1)?
                .expand((kv, heads / kv, n, d))?
                .contiguous()?
                .reshape((heads, n, d))
        }
    };
    let k = expand(k)?.transpose(1, 2)?;
    let v = expand(v)?;
    let q = q.transpose(0, 1)?.contiguous()?;
    let mut chunks = Vec::new();
    let rows = (8_388_608 / (heads * n)).clamp(1, 256);
    for start in (0..n).step_by(rows) {
        let len = rows.min(n - start);
        let mut scores = (q.narrow(1, start, len)?.matmul(&k)? / (d as f64).sqrt())?;
        if causal {
            let mask: Vec<_> = (0..len * n)
                .map(|i| {
                    if i % n > start + i / n {
                        f32::NEG_INFINITY
                    } else {
                        0.
                    }
                })
                .collect();
            let mask = Tensor::from_vec(mask, (len, n), q.device())?.to_dtype(scores.dtype())?;
            scores = scores.broadcast_add(&mask)?;
        }
        chunks.push(ops::softmax_last_dim(&scores)?.matmul(&v)?);
    }
    Tensor::cat(&chunks, 1)?
        .transpose(0, 1)?
        .reshape((n, heads * d))
}
