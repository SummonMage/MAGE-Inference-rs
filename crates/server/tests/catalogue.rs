use mage_inference_client::{Client, Files, Host, Job};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap, fs, os::unix::fs::PermissionsExt, path::Path, sync::atomic::AtomicBool,
    time::Duration,
};
use tokio::{net::TcpListener, process::Command};

// Echo the expanded argv without ephemeral paths. Check staged inputs and create outputs.
const WORKER: &str = r#"#!/bin/sh
set -eu
for arg do
    case "$arg" in
        "$PWD"/*)
            name=${arg##*/}
            if test -f "$arg"; then
                test "$(cat "$arg")" = "$name"
            else
                printf '%s' "$name" > "$arg"
            fi
            arg=$name ;;
        */weights) test -d "$arg"; arg=weights ;;
    esac
    printf '%s\n' "$arg"
done
"#;

fn case(operation: &str, descriptor: &Value, enabled: bool) -> (Job, Files) {
    let mut job = Job {
        operation: operation.into(),
        params: json!({}),
        inputs: Files::new(),
    };
    if let Some(params) = descriptor["params"].as_object() {
        for (name, kind) in params {
            job.params[name] = match kind.as_str().unwrap() {
                "string" => json!(format!("test {name}")),
                "u32" => json!(42),
                "u64" => json!(4294967296_u64),
                "f32" => json!(1.25),
                "bool" => json!(enabled),
                _ => panic!("{operation}: unexpected parameter type {kind}"),
            };
        }
    }
    let mut expected = Files::new();
    let mut argv = String::new();
    if descriptor["weights"] != false {
        argv.push_str("--weights\nweights\n");
    }
    let args = descriptor["args"].as_array().unwrap();
    for arg in args.iter().flat_map(|arg| {
        if arg.is_string() {
            std::slice::from_ref(arg)
        } else if arg.get("if").is_some() == enabled {
            arg["args"].as_array().unwrap().as_slice()
        } else {
            &[]
        }
    }) {
        let token = arg.as_str().unwrap();
        if let Some(key) = token.strip_prefix('$') {
            let value = &job.params[key];
            argv.push_str(value.as_str().unwrap_or(&value.to_string()));
        } else if let Some(name) = token.strip_prefix(['@', '!']) {
            let files = if token.starts_with('@') {
                &mut job.inputs
            } else {
                &mut expected
            };
            files.insert(name.into(), name.as_bytes().to_vec());
            argv.push_str(name);
        } else {
            argv.push_str(token);
        }
        argv.push('\n');
    }
    expected.insert("stdout".into(), argv.into_bytes());
    (job, expected)
}

#[tokio::test]
#[ignore = "requires sibling source checkouts for every worker in deploy/install-packages.sh"]
async fn sibling_catalogue_local_and_authenticated_v2() {
    let tmp = tempfile::tempdir().unwrap();
    let packages = tmp.path().join("packages");
    let siblings = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
    let workers = include_str!("../../../deploy/install-packages.sh")
        .split_once("<<'WORKERS'\n")
        .unwrap()
        .1
        .split_once("\nWORKERS\n")
        .unwrap()
        .0;
    let mut catalogue = BTreeMap::new();
    for line in workers.lines() {
        let mut fields = line.split_whitespace();
        let exe = fields.next().unwrap();
        let source = siblings
            .join(fields.next().unwrap())
            .join(fields.next().unwrap_or("mage-package.json"));
        let bytes = fs::read(&source).unwrap_or_else(|e| panic!("{}: {e}", source.display()));
        let manifest: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(manifest["executable"], exe);
        let pkg = packages.join(exe);
        fs::create_dir_all(pkg.join("bin")).unwrap();
        fs::create_dir(pkg.join("weights")).unwrap();
        fs::write(pkg.join("mage-package.json"), bytes).unwrap();
        fs::write(pkg.join("backend"), "cpu").unwrap();
        let worker = pkg.join("bin").join(exe);
        fs::write(&worker, WORKER).unwrap();
        fs::set_permissions(worker, fs::Permissions::from_mode(0o755)).unwrap();
        for (name, op) in manifest["operations"].as_object().unwrap() {
            assert!(
                catalogue.insert(name.clone(), op.clone()).is_none(),
                "{name}"
            );
        }
    }
    let host = Host::load(&packages, 0).unwrap();
    let names = catalogue.keys().cloned().collect::<Vec<_>>();
    assert!(!names.is_empty());
    assert_eq!(host.operations(), names);

    let bind = TcpListener::bind("127.0.0.1:0")
        .await
        .unwrap()
        .local_addr()
        .unwrap();
    let config = tmp.path().join("config.toml");
    let token = "catalogue-aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    fs::write(&config, format!(
        "bind = \"{bind}\"\nstate_dir = {:?}\nqueue_capacity = 4\ntimeout_seconds = 30\nresult_ttl_seconds = 300\n[tokens]\ntest = \"{token}\"\n",
        tmp.path().join("state")
    )).unwrap();
    let mut daemon = Command::new(env!("CARGO_BIN_EXE_mage-inference-server"))
        .arg(config)
        .env("MAGE_PACKAGES", packages)
        .env("MAGE_VRAM_GIB", "0")
        .kill_on_drop(true)
        .spawn()
        .unwrap();
    let url = format!("http://{bind}");
    let client = Client::new(&url, token).unwrap();
    tokio::time::timeout(Duration::from_secs(5), async {
        while client.operations().await.is_err() {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .unwrap();
    assert!(
        Client::new(&url, "wrong")
            .unwrap()
            .operations()
            .await
            .is_err()
    );
    assert_eq!(client.operations().await.unwrap(), names);

    let cancel = AtomicBool::new(false);
    for (name, op) in catalogue {
        for enabled in [false, true] {
            let (job, expected) = case(&name, &op, enabled);
            let local = host.run(job.clone(), &cancel, &|_| {}).unwrap();
            assert_eq!(local, expected, "{name}, options={enabled}");
            let remote = client.run_operation(job, &cancel, &|_| {}).await.unwrap();
            assert_eq!(remote, expected, "{name}, options={enabled}");
            if !op["args"].as_array().unwrap().iter().any(Value::is_object) {
                break;
            }
        }
        println!("{name}: local and authenticated v2 passed");
    }
    daemon.kill().await.unwrap();
}
