use mage_inference::runtime::{
    Host,
    ideogram::{Adapter, Request},
};
use std::{
    fs,
    os::unix::fs::PermissionsExt,
    sync::{Arc, atomic::AtomicBool},
};

#[test]
fn installed_v1_uses_package_weights_budget_and_safe_prompt() {
    let root = tempfile::tempdir().unwrap();
    let pkg = root.path().join("ideogram");
    fs::create_dir_all(pkg.join("bin")).unwrap();
    fs::create_dir(pkg.join("weights")).unwrap();
    fs::write(pkg.join("weights/model_index.json"), "{}").unwrap();
    fs::write(pkg.join("backend"), "rocm").unwrap();
    fs::write(
        pkg.join("mage-package.json"),
        r#"{"version":1,"executable":"fixture","operations":{"ideogram.generate":{"args":[]}}}"#,
    )
    .unwrap();
    let exe = pkg.join("bin/fixture");
    fs::write(
        &exe,
        r#"#!/bin/sh
set -eu
test "$1" = --weights
test -f "$2/model_index.json"
test "$3" = '--prompt=--output /unexpected'
test "$5" = 18446744073709551615
test "$ARCANA_VRAM_GIB:$ROCR_VISIBLE_DEVICES:$ARCANA_Q4_ROCM" = 6:7:1
test "${12}" = --output
printf result > "${13}"
"#,
    )
    .unwrap();
    fs::set_permissions(&exe, fs::Permissions::from_mode(0o700)).unwrap();
    let adapter = Adapter::installed(Arc::new(Host::load(root.path(), 6).unwrap()));
    assert!(adapter.ready());
    let request = Request {
        prompt: "--output /unexpected".into(),
        seed: u64::MAX,
        width: 384,
        height: 384,
        steps: 4,
        gpu_index: 7,
        gib: 10,
        lease: tempfile::tempfile().unwrap(),
    };
    let result = adapter
        .generate(request, &AtomicBool::new(false), |_| {})
        .unwrap();
    assert_eq!(result, b"result");
}
