# Install local model packages

Run from `MAGE-Inference-rs` on the inference host with Bash 5, GNU coreutils, Git,
tar, `jq`, Cargo and a provisioned offline dependency cache. Keep the engine and trusted
model repositories under one parent, or pass `--sources DIR` to select that parent.
The installer exports committed trees selected by `deploy/packages.lock` (override
with `--pins FILE`), checks manifest and Cargo.lock SHA-256 values and builds with
`cargo build --release --locked --offline` in a fresh directory. Local edits and
branch changes are ignored. No Arcana patches, repository fetches or model downloads.

Use `--studio-cache` instead of `--weights DIR` for Studio's local cache layout.
This permits installing workers before downloading weights. Missing weight
directories keep the corresponding operations out of the registry.

```sh
export MAGE_PACKAGES="$HOME/.local/share/mage-inference/packages"  # Studio default
deploy/install-packages.sh --weights /srv/models --dry-run ideogram trellis-mesh
deploy/install-packages.sh --weights /srv/models ideogram trellis-mesh
deploy/install-packages.sh --verify ideogram trellis-mesh
```

Omit executable names to install all workers. A dry run checks source descriptors and
prints the build plan without requiring weights or writing files. For installation,
provide one directory per executable, e.g. `/srv/models/trellis-mesh`. Weights are
never uploaded, downloaded or copied.

Package parameter types may end in `?` for optional values. Guard their
arguments with `{"if":"seed","args":["--seed","$seed"]}`. For example,
`hunyuan3d.mesh` accepts `seed: u64?` for repeatable validation. Omitting it
preserves random sampling; zero is a valid explicit seed.

For `minilm.embed`, install `minilm` from `MiniLM-rs`. Place the all-MiniLM-L6-v2
`config.json`, `tokenizer.json` and `model.safetensors` in `/srv/models/minilm`
on the inference host when using `--weights /srv/models`.

Each `$MAGE_PACKAGES/<exe>/` contains `bin/<exe>`, `mage-package.json` (from
`mage-mesh.json` for the three geometry workers `trellis-mesh`, `triposg-mesh` and
`direct3d-refine`), `backend`, `provenance.json` and a `weights` symlink. Set `MAGE_BACKEND` before
installation to record `cpu`, `vulkan` or `auto` (default). Auto and Vulkan enable the
`vulkan` feature on workers that expose it, including Ideogram. Workers that link
Vulkan unconditionally need no feature flag. Use `cpu` for CPU-only execution.
Refresh pre-Vulkan worker and engine pins before a GPU build. Restart the host
with the same `MAGE_PACKAGES` and read access to the linked directories.

For Vulkan U²-Net and Hunyuan3D, set `ORT_DYLIB_PATH` to ONNX Runtime 1.24
with the WebGPU provider built in or installed alongside it. MAGE selects
Dawn's Vulkan backend and checks graph placement. Graphs with no WebGPU nodes
fail; mixed graphs report CPU participation in strict traces.

## Verify and upgrade

`--verify` needs only the installed packages and the release lock. It checks engine
and worker commits, worker lockfile identity, manifest, binary and backend digests.
The version-1 provenance record also lists requested Cargo features. Release hosts
require provenance (missing records are allowed only for debug builds or explicitly
with `MAGE_ALLOW_UNPINNED=1`). Present records are checked even in development.
Digests detect corruption, not malicious replacement of both files and records:
distribute the lock through a trusted release channel, keep packages read-only to
the service account and provision and verify the external weights separately.

Each package is staged, verified and published by rename. Existing destinations are
never overwritten. For upgrades build the whole selection into a fresh `MAGE_PACKAGES`,
verify it, then switch the service to that directory and restart. Retain the previous
directory and lock for rollback. A failed batch can leave earlier packages installed
in the new directory; do not switch to an incomplete release.

## Cut release pins

Commit the engine first, then update and commit each worker's Cargo.lock and descriptors
against that engine. Check out those reviewed commits together. From the engine root:

```sh
deploy/refresh-pins.sh
git diff -- deploy/packages.lock
deploy/install-packages.sh --dry-run --studio-cache
deploy/test-pins.sh
```

Refresh reads committed HEADs only, validates a full candidate before replacing the
lock, and accepts `--sources DIR`. The engine pin intentionally precedes the commit
publishing the lock. The dry run checks objects and digests, not compilation. The
offline test uses disposable repositories and a tiny Rust binary. Build and verify
the real catalogue and run target acceptance before publishing the reviewed lock.
