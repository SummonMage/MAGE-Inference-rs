//! Execution of frozen projections for packages using Candle 0.9.
//! Keep activations on their native device. Only large, aligned CPU weights
//! are eligible for optional packing; never keep a second dense copy.
use candle_core::{
    DType, Module, Result, Tensor,
    quantized::{GgmlDType, QMatMul, QTensor},
};
use candle_nn_09::{Linear as Dense, VarBuilder};
use std::sync::{Arc, OnceLock};

mod compute;
#[cfg(feature = "vulkan")]
pub use crate::dispatch;
pub mod geometry;
pub use compute::{attention, device, device_for, matmul};

pub fn enabled() -> bool {
    std::env::var_os("ARCANA_GENERATOR_Q4").as_deref() == Some("1".as_ref())
}

#[derive(Clone, Debug)]
pub struct Linear {
    dense: Arc<OnceLock<Tensor>>,
    bias: Option<Tensor>,
    packed: Option<QMatMul>,
    dtype: DType,
}

impl Linear {
    pub fn dense(weight: Tensor, bias: Option<Tensor>) -> Self {
        Self::build(weight, bias, false)
    }

    pub fn new(weight: Tensor, bias: Option<Tensor>) -> Self {
        Self::build(weight, bias, enabled())
    }

    fn build(weight: Tensor, bias: Option<Tensor>, pack: bool) -> Self {
        let dtype = weight.dtype();
        let packed = if pack
            && weight.device().is_cpu()
            && matches!(dtype, DType::F32 | DType::F16 | DType::BF16)
            && matches!(weight.dims(), [n,k] if *n >= 256 && *k >= 256 && k % 32 == 0)
        {
            weight
                .contiguous()
                .and_then(|w| QTensor::quantize(&w, GgmlDType::Q4_0))
                .map(|w| QMatMul::QTensor(Arc::new(w)))
                .ok()
        } else {
            None
        };
        let dense = if packed.is_none() {
            OnceLock::from(weight)
        } else {
            OnceLock::new()
        };
        Self {
            dense: Arc::new(dense),
            bias,
            packed,
            dtype,
        }
    }

    pub fn is_packed(&self) -> bool {
        self.packed.is_some()
    }

    pub fn weight(&self) -> &Tensor {
        self.dense.get_or_init(|| {
            let Some(QMatMul::QTensor(w)) = &self.packed else {
                unreachable!()
            };
            w.dequantize(&w.device())
                .and_then(|t| t.to_dtype(self.dtype))
                .expect("materializing a validated CPU projection")
        })
    }

    pub fn bias(&self) -> Option<&Tensor> {
        self.bias.as_ref()
    }

    #[cfg(feature = "vulkan")]
    fn vulkan(&self, x: &Tensor) -> Result<Tensor> {
        use candle_core::{Error, Storage};
        let gpu = dispatch::Vulkan::shared().map_err(Error::wrap)?;
        let mut dims = x.dims().to_vec();
        let width = dims
            .last_mut()
            .ok_or_else(|| Error::Msg("scalar input".into()))?;
        let input = x.flatten_all()?.to_dtype(DType::F32)?.to_vec1::<f32>()?;
        let values = if let Some(QMatMul::QTensor(w)) = &self.packed {
            let (cols, inner) = w.shape().dims2()?;
            if *width != inner {
                candle_core::bail!("invalid Q4 projection width")
            }
            *width = cols;
            gpu.project_q4(&input, &w.data()?, inner, cols)
        } else {
            let w = self.weight();
            let (cols, inner) = w.dims2()?;
            if *width != inner || w.dtype() != x.dtype() {
                candle_core::bail!("invalid dense projection width or dtype")
            }
            *width = cols;
            let w = w.contiguous()?.to_dtype(DType::F32)?;
            let (storage, layout) = w.storage_and_layout();
            let Storage::Cpu(data) = &*storage else {
                candle_core::bail!("expected CPU projection weights")
            };
            let (start, end) = layout.contiguous_offsets().unwrap();
            gpu.project(&input, &data.as_slice::<f32>()?[start..end], inner)
        }
        .map_err(Error::wrap)?;
        let y = Tensor::from_vec(values, dims, x.device())?.to_dtype(x.dtype())?;
        match self.bias() {
            Some(b) => y.broadcast_add(b),
            None => Ok(y),
        }
    }
}

impl From<Dense> for Linear {
    fn from(value: Dense) -> Self {
        Self::new(value.weight().clone(), value.bias().cloned())
    }
}

impl Module for Linear {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let _workspace = compute::projection(x, self)?;
        if x.device().is_cpu() {
            let backend = compute::backend()?;
            #[cfg(feature = "vulkan")]
            if backend == "vulkan" {
                return self.vulkan(x);
            }
            #[cfg(not(feature = "vulkan"))]
            if backend == "vulkan" {
                candle_core::bail!("Vulkan support is not compiled in")
            }
        }
        let Some(op) = self.packed.as_ref() else {
            return Dense::new(self.weight().clone(), self.bias.clone()).forward(x);
        };
        let mut dims = x.dims().to_vec();
        let width = dims
            .last_mut()
            .ok_or_else(|| candle_core::Error::Msg("scalar input".into()))?;
        let flat = x
            .contiguous()?
            .reshape(((), *width))?
            .to_dtype(DType::F32)?;
        let y = op.forward(&flat)?.to_dtype(x.dtype())?;
        *width = y.dim(1)?;
        let y = y.reshape(dims)?;
        match &self.bias {
            Some(b) => y.broadcast_add(b),
            None => Ok(y),
        }
    }
}

pub fn linear(i: usize, o: usize, vb: VarBuilder) -> Result<Linear> {
    candle_nn_09::linear(i, o, vb).map(Into::into)
}
pub fn dense(i: usize, o: usize, vb: VarBuilder) -> Result<Linear> {
    let op = candle_nn_09::linear(i, o, vb)?;
    Ok(Linear::dense(op.weight().clone(), op.bias().cloned()))
}

pub fn dense_no_bias(i: usize, o: usize, vb: VarBuilder) -> Result<Linear> {
    Ok(Linear::dense(vb.get((o, i), "weight")?, None))
}

pub fn linear_no_bias(i: usize, o: usize, vb: VarBuilder) -> Result<Linear> {
    candle_nn_09::linear_no_bias(i, o, vb).map(Into::into)
}
pub fn linear_b(i: usize, o: usize, bias: bool, vb: VarBuilder) -> Result<Linear> {
    candle_nn_09::linear_b(i, o, bias, vb).map(Into::into)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn dense_preserves_batches_and_bias_on_partial_tiles() -> Result<()> {
        let dev = device()?;
        let x = Tensor::arange(0f32, 2100., &dev)?.reshape((2, 35, 30))?;
        let w = Tensor::arange(0f32, 2010., &dev)?.reshape((30, 67))?.t()?;
        let bias = Tensor::arange(0f32, 67., &dev)?;
        let x = (x / 256.)?;
        let w = (w / 128.)?;
        let expected = x.reshape((70, 30))?.matmul(&w.t()?)?.broadcast_add(&bias)?;
        let actual = Linear::build(w, Some(bias), false).forward(&x)?;
        assert_eq!(actual.dims(), &[2, 35, 67]);
        let err = (actual.reshape((70, 67))? - expected)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert!(err < 0.001, "projection error: {err}");
        Ok(())
    }

    #[test]
    fn packed_preserves_shape_and_bias() -> Result<()> {
        let cpu = &candle_core::Device::Cpu;
        let x = Tensor::ones((1, 2, 256), DType::F32, cpu)?;
        for pack in [false, true] {
            let layer = Linear::build(
                Tensor::ones((256, 256), DType::F32, cpu)?,
                Some(Tensor::ones(256, DType::F32, cpu)?),
                pack,
            );
            assert_eq!(layer.is_packed(), pack);
            let y = layer.forward(&x)?;
            assert_eq!(y.dims(), &[1, 2, 256]);
            // Q4 dot products also quantize activations into Q8 blocks.
            let tolerance = if pack { 0.25 } else { 0.01 };
            assert!(
                y.flatten_all()?
                    .to_vec1::<f32>()?
                    .iter()
                    .all(|x| (*x - 257.).abs() < tolerance)
            );
        }
        Ok(())
    }
}

pub mod strict;
