# Install local model packages

Run from `MAGE-Inference-rs` on the inference host with Bash, GNU coreutils, `jq` and
Cargo. Keep trusted model repositories alongside this checkout, or pass `--sources DIR`
to point at their parent. The installer builds the current working trees, including
uncommitted edits, using `cargo build --release --locked`. It does not apply Arcana
patches or fetch model repositories.

Use `--studio-cache` instead of `--weights DIR` for Studio's local cache layout.
This permits installing workers before downloading weights. Missing weight
directories keep the corresponding operations out of the registry.

```sh
export MAGE_PACKAGES="$HOME/.local/share/mage-inference/packages"  # Studio default
deploy/install-packages.sh --weights /srv/models --dry-run ideogram trellis-mesh
deploy/install-packages.sh --weights /srv/models ideogram trellis-mesh
```

Omit executable names to install all workers. A dry run checks source descriptors and
prints the build plan without requiring weights or writing files. For installation,
provide one directory per executable, e.g. `/srv/models/trellis-mesh`. Weights are
never uploaded, downloaded or copied.

For `minilm.embed`, install `minilm` from `MiniLM-rs`. Place the all-MiniLM-L6-v2
`config.json`, `tokenizer.json` and `model.safetensors` in `/srv/models/minilm`
on the inference host when using `--weights /srv/models`.

Each `$MAGE_PACKAGES/<exe>/` contains `bin/<exe>`, `mage-package.json` (from
`mage-mesh.json` for the three geometry workers `trellis-mesh`, `triposg-mesh` and
`direct3d-refine`), `backend` and a `weights` symlink. Set `MAGE_BACKEND` before
installation to record `cpu`, `rocm`, `vulkan` or `auto` (default). Auto enables
Ideogram's ROCm feature when `/dev/kfd` is readable and writable, and Vulkan for
TripoSG and Direct3D-V3. Backend support depends on the worker. Restart the host
with the same `MAGE_PACKAGES` and read access to the linked directories.
