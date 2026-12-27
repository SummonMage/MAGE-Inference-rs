use anyhow::{Context, Result};
use mage_inference_server::{config::Config, serve};
use std::path::Path;

#[tokio::main]
async fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let path = args
        .next()
        .filter(|_| args.next().is_none())
        .context("usage: mage-inference-server /absolute/path/to/server.toml")?;
    let config = Config::load(Path::new(&path))?;
    let socket = tokio::net::TcpListener::bind(config.bind).await?;
    eprintln!("MAGE inference bound to {}", socket.local_addr()?);
    let mut term = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())?;
    serve(config, socket, async move {
        tokio::select! {
            _ = term.recv() => {},
            _ = tokio::signal::ctrl_c() => {},
        }
    })
    .await
}
