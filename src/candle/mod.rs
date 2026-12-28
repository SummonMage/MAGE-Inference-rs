//! Candle 0.10 inference primitives. Keep a cache per checkpoint and drop it
//! at stage boundaries. CPU dispatch has no GPU runtime dependency.
use candle_core_010::{
    DType, Module, Result, Tensor,
    quantized::{GgmlDType, QMatMul, QTensor},
};

#[cfg(not(feature = "vulkan"))]
#[path = "cpu.rs"]
pub mod gemm;
#[cfg(feature = "vulkan")]
#[path = "vulkan.rs"]
pub mod gemm;

mod ops;
pub use ops::{Projections, attention, embedding, linear, vae_conv};

/// Validate the worker backend before loading weights.
pub fn init_worker() -> Result<()> {
    device()?;
    #[cfg(feature = "vulkan")]
    gemm::gpu()?;
    Ok(())
}

/// Candle tensors stay on the host; MAGE stages operations on Vulkan.
pub fn device() -> Result<candle_core_010::Device> {
    let session = crate::runtime::Session::current().map_err(candle_core_010::Error::Msg)?;
    match session.backend() {
        "cpu" | "auto" => Ok(candle_core_010::Device::Cpu),
        "vulkan" if cfg!(feature = "vulkan") => Ok(candle_core_010::Device::Cpu),
        backend => Err(candle_core_010::Error::Msg(format!(
            "Candle 0.10 worker does not support backend {backend}"
        ))),
    }
}

/// Whether the caller opted into mixed projection execution.
pub fn enabled() -> bool {
    std::env::var_os("ARCANA_GENERATOR_Q4").as_deref() == Some("1".as_ref())
}

/// Dense or packed projection. Small or unaligned layers retain their
/// original representation; biases are applied at the original dtype.
#[derive(Clone, Debug)]
pub struct Linear {
    op: QMatMul,
    bias: Option<Tensor>,
    dtype: DType,
}

impl Linear {
    pub fn new(weight: &Tensor, bias: Option<Tensor>) -> Result<Self> {
        Self::build(weight, bias, enabled())
    }

    fn build(weight: &Tensor, bias: Option<Tensor>, pack: bool) -> Result<Self> {
        let (rows, cols) = weight.dims2()?;
        let op = if pack && weight.device().is_cpu() && rows >= 32 && cols >= 32 && cols % 32 == 0 {
            // Q4K's min/scale fit collapses a constant positive block to zero.
            // Q4_0 preserves such blocks as well as signed projection weights.
            let format = GgmlDType::Q4_0;
            let w = weight.to_dtype(DType::F32)?.contiguous()?;
            QMatMul::QTensor(QTensor::quantize(&w, format)?.into())
        } else {
            QMatMul::Tensor(weight.clone())
        };
        Ok(Self {
            op,
            bias,
            dtype: weight.dtype(),
        })
    }

    pub fn is_packed(&self) -> bool {
        matches!(self.op, QMatMul::QTensor(_))
    }
}

impl Module for Linear {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        #[cfg(feature = "vulkan")]
        if let Some(gpu) = gemm::gpu()? {
            return gemm::project(&gpu, x, &self.op, self.bias.as_ref(), self.dtype);
        }
        let mut dims = x.dims().to_vec();
        let width = dims
            .last_mut()
            .ok_or_else(|| candle_core_010::Error::Msg("scalar input".into()))?;
        let flat = x.contiguous()?.reshape(((), *width))?;
        let y = match &self.op {
            QMatMul::QTensor(w) => {
                let input = flat.to_dtype(DType::F32)?;
                // Decode at most 64 MiB for a large CPU prefill.
                if flat.dim(0)? >= 64
                    && w.shape().elem_count() <= 16 * 1024 * 1024
                    && std::env::var_os("ARCANA_Q4_PACKED_ONLY").is_none()
                {
                    input.matmul(&w.dequantize(flat.device())?.t()?)?
                } else {
                    self.op.forward(&input)?
                }
            }
            _ => self.op.forward(&flat)?,
        };
        *width = y.dim(1)?;
        let y = y.to_dtype(self.dtype)?.reshape(dims)?;
        match &self.bias {
            Some(b) => y.broadcast_add(b),
            None => Ok(y),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core_010::Device;

    #[test]
    fn projection_preserves_leading_dimensions_and_bias() -> Result<()> {
        for width in [17usize, 32, 256] {
            let x = Tensor::ones((2, 3, width), DType::F32, &Device::Cpu)?;
            let w = Tensor::ones((32, width), DType::F32, &Device::Cpu)?;
            let b = Tensor::ones(32, DType::F32, &Device::Cpu)?;
            let layer = Linear::build(&w, Some(b), true)?;
            assert_eq!(layer.is_packed(), width != 17);
            let y = layer.forward(&x)?;
            assert_eq!(y.dims(), &[2, 3, 32]);
            let diff = (y - (width + 1) as f64)?
                .abs()?
                .max_all()?
                .to_scalar::<f32>()?;
            // Bound the relative error, including quantized scale rounding.
            assert!(diff < width as f32 * 0.01, "{width}: {diff}");
        }
        Ok(())
    }
}
