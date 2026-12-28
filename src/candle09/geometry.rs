//! Shared token-major attention for 3D diffusion models.
use candle_core::{Result, Tensor};

/// [tokens, heads * width], including cross attention with different token counts.
pub fn attention(q: &Tensor, k: &Tensor, v: &Tensor, heads: usize) -> Result<Tensor> {
    let (n, c) = q.dims2()?;
    if heads == 0 || c == 0 || c % heads != 0 || k.dims() != v.dims() || k.dims2()?.1 != c {
        candle_core::bail!("invalid token attention geometry")
    }
    let d = c / heads;
    let split = |x: &Tensor| x.reshape(((), heads, d))?.transpose(0, 1)?.contiguous();
    head_attention(&split(q)?, &split(k)?, &split(v)?)?
        .transpose(0, 1)?
        .reshape((n, c))
}

/// [batch * heads, tokens, channels], with an unmasked full key sequence.
pub fn head_attention(q: &Tensor, k: &Tensor, v: &Tensor) -> Result<Tensor> {
    let (heads, rows, channels) = q.dims3()?;
    let (groups, keys, width) = k.dims3()?;
    if heads == 0
        || rows == 0
        || keys == 0
        || channels == 0
        || heads != groups
        || channels != width
        || k.dims() != v.dims()
    {
        candle_core::bail!("invalid head attention geometry")
    }
    super::attention(q, k, v, (channels as f64).sqrt().recip(), None, false)
}
