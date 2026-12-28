//! Decline accelerated operations in a CPU-only build.
use super::{Result, Tensor};

pub fn vae_conv(_: &candle_nn::VarBuilder<'_>, _: &Tensor, _: usize) -> Result<Option<Tensor>> {
    Ok(None)
}

pub fn attention(_: &Tensor, _: &Tensor, _: &Tensor, _: bool) -> Result<Option<Tensor>> {
    Ok(None)
}
