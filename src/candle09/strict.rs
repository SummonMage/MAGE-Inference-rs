//! Explicit Q4_K execution for workers whose CLI requires packed weights.
//! Unlike automatic packing, an unsupported shape must fail rather than run dense.
use candle_core::{
    Module, Result, Tensor,
    quantized::{GgmlDType, QMatMul, QTensor},
};
use candle_nn_09::Linear;

#[derive(Default)]
pub struct Q4K {
    pub layers: usize,
    pub weights: usize,
    pub bytes: usize,
}

impl Q4K {
    /// Stream one projection, dropping the dense weights before the matmul.
    pub fn apply(&mut self, x: &Tensor, layer: Linear) -> Result<Tensor> {
        let w = QTensor::quantize(&layer.weight().contiguous()?, GgmlDType::Q4K)?;
        let weights = w.shape().elem_count();
        let bytes = w.storage_size_in_bytes();
        let bias = layer.bias().cloned();
        drop(layer);
        // Force packed execution even when Candle's dequantization switches are set.
        let y = QMatMul::QTensor(w.into()).forward(&x.contiguous()?)?;
        let y = match bias {
            Some(b) => y.broadcast_add(&b)?,
            None => y,
        };
        self.layers += 1;
        self.weights += weights;
        self.bytes += bytes;
        Ok(y)
    }
}
