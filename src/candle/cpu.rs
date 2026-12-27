//! Decline accelerated operations without linking any ROCm libraries.
use super::{Result, Tensor};

#[derive(Default)]
pub struct DenseCache;

pub fn vae_conv(_: &candle_nn::VarBuilder<'_>, _: &Tensor, _: usize) -> Result<Option<Tensor>> {
    Ok(None)
}

impl DenseCache {
    pub fn next_block(&mut self, _: Option<candle_nn::VarBuilder<'static>>, _: &[&str]) {}

    pub fn linear(
        &mut self,
        _: &candle_nn::VarBuilder<'_>,
        _: &Tensor,
        _: bool,
    ) -> Result<Option<Tensor>> {
        Ok(None)
    }
}

pub fn attention(_: &Tensor, _: &Tensor, _: &Tensor, _: bool) -> Result<Option<Tensor>> {
    Ok(None)
}
