//! Local, single-sequence multimodal inference on the CPU.
use std::path::Path;

use anyhow::{Context, Result, bail};
use mage_inference::runtime::Session;
use mistralrs::{
    ChatCompletionResponse, IsqType, Model, ModelDType, MultimodalModelBuilder, TokenSource,
};
pub use mistralrs::{
    Constraint, MultimodalLoaderType, RequestBuilder, RequestLike, TextMessageRole,
};

/// Keep the runtime session alive until the model has been dropped.
pub struct MultimodalSession {
    model: Model,
    _session: Session,
}

impl MultimodalSession {
    pub async fn load(weights: &Path, loader: MultimodalLoaderType) -> Result<Self> {
        let session = Session::enter().map_err(anyhow::Error::msg)?;
        let builder =
            MultimodalModelBuilder::new(weights.to_str().context("non-UTF-8 weights path")?)
                .with_loader_type(loader)
                .with_token_source(TokenSource::None);
        let builder = match session.backend() {
            "auto" | "cpu" => builder.with_force_cpu(),
            backend => bail!("multimodal inference does not support backend {backend}"),
        };
        let model = builder
            .with_dtype(ModelDType::F32)
            .with_isq(IsqType::Q4K)
            .with_max_num_seqs(1)
            .build()
            .await?;
        Ok(Self {
            model,
            _session: session,
        })
    }

    pub async fn execute(&self, request: impl RequestLike) -> Result<ChatCompletionResponse> {
        Ok(self.model.send_chat_request(request).await?)
    }
}
