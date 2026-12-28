//! Async CPU-only client. Persist a [`Submission`] before calling `submit`;
//! reuse it unchanged after an ambiguous response.

#[cfg(feature = "local")]
pub use mage_inference::runtime::{Files, Host, Job};
#[cfg(not(feature = "local"))]
pub type Files = std::collections::BTreeMap<String, Vec<u8>>;
#[cfg(not(feature = "local"))]
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Job {
    pub operation: String,
    pub params: serde_json::Value,
    pub inputs: Files,
}
pub use mage_inference_protocol::Job as ImageJob;
pub use mage_inference_protocol::*;
pub mod v2;
use reqwest::{Method, Response, StatusCode, Url};
use serde::de::DeserializeOwned;
use sha2::{Digest, Sha256};
use std::{io, net::IpAddr, path::Path, time::Duration};
use tokio::io::AsyncWriteExt;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("use an HTTPS server URL (HTTP is allowed only for loopback IP literals)")]
    Url,
    #[error("server does not speak MAGE inference protocol v{VERSION}")]
    Version,
    #[error("inference server returned {status}: {}", failure.message)]
    Server {
        status: StatusCode,
        failure: Failure,
    },
    #[error("inference connection or response interrupted")]
    Transport(#[source] reqwest::Error),
    #[error("inference server is temporarily unreachable ({0})")]
    Gateway(StatusCode),
    #[error("invalid result: {0}")]
    Result(&'static str),
    #[error("result I/O: {0}")]
    Io(#[from] io::Error),
}

#[derive(Clone)]
pub struct Client {
    base: Url,
    token: String,
    http: reqwest::Client,
}

impl Client {
    pub fn new(server: &str, token: impl Into<String>) -> Result<Self, Error> {
        let base = Url::parse(server).map_err(|_| Error::Url)?;
        let loopback = base
            .host_str()
            .and_then(|host| host.trim_matches(['[', ']']).parse::<IpAddr>().ok())
            .is_some_and(|ip| ip.is_loopback());
        if !(base.scheme() == "https" && base.host().is_some()
            || base.scheme() == "http" && loopback)
            || !base.username().is_empty()
            || base.password().is_some()
            || base.query().is_some()
            || base.fragment().is_some()
            || base.path() != "/"
        {
            return Err(Error::Url);
        }
        let http = reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .no_proxy()
            .connect_timeout(Duration::from_secs(5))
            .timeout(Duration::from_secs(60))
            .build()
            .map_err(Error::Transport)?;
        Ok(Self {
            base,
            token: token.into(),
            http,
        })
    }

    pub fn server(&self) -> &str {
        self.base.as_str()
    }

    fn request(&self, method: Method, path: &str) -> reqwest::RequestBuilder {
        self.versioned(method, path, VERSION)
    }

    fn versioned(
        &self,
        method: Method,
        path: &str,
        version: &'static str,
    ) -> reqwest::RequestBuilder {
        self.http
            .request(method, self.base.join(path).expect("fixed API path"))
            .header(VERSION_HEADER, version)
            .bearer_auth(&self.token)
    }

    async fn checked(request: reqwest::RequestBuilder) -> Result<Response, Error> {
        let response = request.send().await.map_err(Error::Transport)?;
        let status = response.status();
        if matches!(
            status,
            StatusCode::BAD_GATEWAY | StatusCode::GATEWAY_TIMEOUT
        ) || status == StatusCode::SERVICE_UNAVAILABLE
            && !response.headers().contains_key(VERSION_HEADER)
        {
            return Err(Error::Gateway(status));
        }
        if status == StatusCode::UPGRADE_REQUIRED
            || response
                .headers()
                .get(VERSION_HEADER)
                .is_none_or(|v| v != VERSION)
        {
            return Err(Error::Version);
        }
        if !status.is_success() {
            let failure = response.json().await.unwrap_or_else(|_| Failure {
                code: "http_error".into(),
                message: status.canonical_reason().unwrap_or("HTTP error").into(),
            });
            return Err(Error::Server { status, failure });
        }
        Ok(response)
    }

    async fn json<T: DeserializeOwned>(request: reqwest::RequestBuilder) -> Result<T, Error> {
        Self::checked(request)
            .await?
            .json()
            .await
            .map_err(Error::Transport)
    }

    pub async fn capabilities(&self) -> Result<Capabilities, Error> {
        let capabilities: Capabilities =
            Self::json(self.request(Method::GET, "v1/capabilities")).await?;
        if capabilities.version != VERSION {
            return Err(Error::Version);
        }
        Ok(capabilities)
    }

    pub async fn submit(&self, submission: &Submission) -> Result<Accepted, Error> {
        Self::json(self.request(Method::POST, "v1/jobs").json(submission)).await
    }

    pub async fn job(&self, id: Id) -> Result<ImageJob, Error> {
        Self::json(self.request(Method::GET, &format!("v1/jobs/{id}"))).await
    }

    pub async fn cancel(&self, id: Id) -> Result<ImageJob, Error> {
        Self::json(self.request(Method::POST, &format!("v1/jobs/{id}/cancel"))).await
    }

    /// Download, verify and sync a private temporary file in `directory`.
    /// The caller decides how to publish it (e.g. `persist_noclobber`).
    pub async fn download(
        &self,
        job: &ImageJob,
        directory: &Path,
    ) -> Result<tempfile::NamedTempFile, Error> {
        let asset = job
            .result
            .as_ref()
            .filter(|a| {
                job.state == State::Succeeded
                    && a.media_type == PNG
                    && (1..=MAX_PNG_BYTES).contains(&a.byte_length)
            })
            .ok_or(Error::Result("missing or invalid result metadata"))?;
        let mut response =
            Self::checked(self.request(Method::GET, &format!("v1/jobs/{}/result", job.job_id)))
                .await?;
        if response
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .is_none_or(|v| v != PNG)
            || response.content_length() != Some(asset.byte_length)
            || response
                .headers()
                .get(SHA256_HEADER)
                .and_then(|v| v.to_str().ok())
                != Some(&asset.sha256)
        {
            return Err(Error::Result("response headers do not match job metadata"));
        }
        let temp = tempfile::Builder::new()
            .prefix(".mage-download-")
            .tempfile_in(directory)?;
        let mut out = tokio::fs::File::from_std(temp.reopen()?);
        let mut hash = Sha256::new();
        let mut bytes = 0u64;
        while let Some(chunk) = response.chunk().await.map_err(Error::Transport)? {
            bytes += chunk.len() as u64;
            if bytes > asset.byte_length {
                return Err(Error::Result("result exceeds declared length"));
            }
            hash.update(&chunk);
            out.write_all(&chunk).await?;
        }
        if bytes != asset.byte_length || format!("{:x}", hash.finalize()) != asset.sha256 {
            return Err(Error::Result("wrong result length or checksum"));
        }
        out.sync_all().await?;
        drop(out);
        let params = job.parameters;
        tokio::task::spawn_blocking(move || {
            validate_png(io::BufReader::new(temp.reopen()?), params)?;
            Ok(temp)
        })
        .await
        .map_err(io::Error::other)?
    }
}
