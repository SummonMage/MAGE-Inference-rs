//! CPU inference primitives for unpadded sequences on Burn Flex.
use burn::tensor::{Device, Int, TensorData, activation, module};
pub use burn::tensor::{Tensor, activation::gelu};
pub use mage_inference::runtime;

pub fn tensor<const D: usize>(values: Vec<f32>, shape: [usize; D]) -> Tensor<D> {
    Tensor::from_data(TensorData::new(values, shape), &Device::flex())
}

/// Look up one sequence, returning `[1, tokens, width]` or None for invalid IDs.
pub fn embedding(table: &Tensor<2>, ids: &[u32]) -> Option<Tensor<3>> {
    let rows = table.dims()[0];
    if ids.is_empty()
        || ids
            .iter()
            .any(|&id| id as usize >= rows || id > i32::MAX as u32)
    {
        return None;
    }
    let values: Vec<i32> = ids.iter().map(|&id| id as i32).collect();
    let indices =
        Tensor::<2, Int>::from_data(TensorData::new(values, [1, ids.len()]), &Device::flex());
    Some(module::embedding(table.clone(), indices))
}

pub struct Linear {
    weight: Tensor<2>,
    bias: Tensor<1>,
}

impl Linear {
    /// Accept `[output, input]` weights and convert once to Burn's layout.
    pub fn new(weight: Tensor<2>, bias: Tensor<1>) -> Self {
        Self {
            weight: weight.transpose(),
            bias,
        }
    }

    pub fn forward(&self, input: Tensor<3>) -> Tensor<3> {
        #[cfg(feature = "vulkan")]
        if mage_inference::runtime::Session::current().is_ok_and(|session| {
            session.gib() > 0 && matches!(session.backend(), "auto" | "vulkan")
        }) {
            match self.project(&input) {
                Ok(output) => return output,
                Err(_) => mage_inference::runtime::trace::transfer(0, 0, true),
            }
        }
        module::linear(input, self.weight.clone(), Some(self.bias.clone()))
    }

    #[cfg(feature = "vulkan")]
    fn project(&self, input: &Tensor<3>) -> std::io::Result<Tensor<3>> {
        let gpu = mage_inference::dispatch::Vulkan::shared()?;
        let [batch, tokens, inner] = input.dims();
        let [_, width] = self.weight.dims();
        let x = input.to_data();
        let w = self.weight.clone().transpose().into_data();
        let output = gpu.project(
            x.as_slice::<f32>().map_err(std::io::Error::other)?,
            w.as_slice::<f32>().map_err(std::io::Error::other)?,
            inner,
        )?;
        Ok(Tensor::<3>::from_data(
            TensorData::new(output, [batch, tokens, width]),
            &Device::flex(),
        ) + self.bias.clone().reshape([1, 1, width]))
    }
}

pub struct LayerNorm {
    weight: Tensor<1>,
    bias: Tensor<1>,
    eps: f64,
}

impl LayerNorm {
    pub fn new(weight: Tensor<1>, bias: Tensor<1>, eps: f64) -> Self {
        Self { weight, bias, eps }
    }

    pub fn forward(&self, input: Tensor<3>) -> Tensor<3> {
        module::layer_norm(
            input,
            self.weight.clone(),
            Some(self.bias.clone()),
            self.eps,
        )
    }
}

/// Unmasked scaled dot-product self-attention on `[batch, tokens, width]` projections.
pub fn self_attention(
    query: Tensor<3>,
    key: Tensor<3>,
    value: Tensor<3>,
    heads: usize,
) -> Tensor<3> {
    let [batch, len, width] = query.dims();
    assert_eq!(query.dims(), key.dims());
    assert_eq!(query.dims(), value.dims());
    assert!(heads > 0 && width % heads == 0);
    let head_width = width / heads;
    let split = |t: Tensor<3>| t.reshape([batch, len, heads, head_width]).swap_dims(1, 2);
    let scores = split(query).matmul(split(key).swap_dims(2, 3)) / (head_width as f32).sqrt();
    activation::softmax(scores, 3)
        .matmul(split(value))
        .swap_dims(1, 2)
        .reshape([batch, len, width])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uniform_attention_averages_tokens_per_head() {
        let table = tensor(vec![1., 10., 3., 20.], [2, 2]);
        assert!(embedding(&table, &[2]).is_none());
        let values = embedding(&table, &[0, 1]).unwrap();
        let zeros = tensor(vec![0.; 4], [1, 2, 2]);
        let out = self_attention(zeros.clone(), zeros, values, 2);
        assert_eq!(
            out.into_data().try_into_vec::<f32>().unwrap(),
            [2., 15., 2., 15.]
        );
    }
}
