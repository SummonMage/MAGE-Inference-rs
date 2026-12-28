//! Run on a workstation without worker packages, runtime, weights or GPU libraries.
use mage_inference_client::{Client, Files, Job};
use serde_json::{Value, json};
use std::{env, fs, path::PathBuf, sync::atomic::AtomicBool, time::Instant};

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let root = PathBuf::from(env::var_os("MAGE_CASE").ok_or("missing MAGE_CASE")?);
    let request: Value = serde_json::from_slice(&fs::read(root.join("request.json"))?)?;
    let client = Client::new(&env::var("MAGE_MATRIX_URL")?, env::var("MAGE_MATRIX_TOKEN")?)?;
    let operations = client.operations().await?;
    let operation = request["operation"].as_str().ok_or("missing operation")?;
    if !operations.iter().any(|op| op == operation) {
        return Err("operation not advertised".into());
    }
    fs::write(
        root.join("capabilities.json"),
        serde_json::to_vec(&json!({"remote": operations}))?,
    )?;
    let mut inputs = Files::new();
    for entry in fs::read_dir(root.join("inputs"))? {
        let entry = entry?;
        inputs.insert(
            entry.file_name().into_string().map_err(|_| "input name")?,
            fs::read(entry.path())?,
        );
    }
    let job = Job {
        operation: operation.into(),
        params: request["params"].clone(),
        inputs,
    };
    for n in 0..request["runs"].as_u64().ok_or("missing runs")? {
        let dir = root.join(format!("remote-{n}"));
        fs::create_dir(&dir)?;
        let start = Instant::now();
        let result = client
            .run_operation(job.clone(), &AtomicBool::new(false), &|message| {
                if let Some(trace) = message.strip_prefix("MAGE_TRACE ") {
                    fs::write(dir.with_extension("trace.json"), trace).expect("save trace");
                }
            })
            .await?;
        fs::write(dir.with_extension("seconds"), start.elapsed().as_secs_f64().to_string())?;
        for (name, bytes) in result {
            if std::path::Path::new(&name).file_name() != Some(name.as_ref()) {
                return Err("unsafe output name".into());
            }
            fs::write(dir.join(name), bytes)?;
        }
    }
    Ok(())
}
