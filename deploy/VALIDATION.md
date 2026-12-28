# Standalone inference validation

## Shared-runtime alignment

Run `python3 -B deploy/matrix.py --fixtures PATH --packages PATH --out NEW_DIR`
to exercise every operation against installed weights. Each `PATH/<operation>/`
fixture holds `request.json` (`operation` and `params`) and an `inputs/` directory
keyed by the operation's input filenames. Use `--operation minilm.embed` for a
smoke test. The default runs both local and authenticated loopback execution.
For a separate daemon set `MAGE_MATRIX_URL` and `MAGE_MATRIX_TOKEN`. With
`--mode remote`, the client needs neither a package root nor local weights.

Run `--release --mode local` offline and `--release --mode remote` on a separate
client with no installed workers. Supply an explicit `--backend` and the actual
`--vram-gib` ceiling for each run. Remote mode builds only the client with its
local feature disabled. A loopback smoke test is not release evidence.

Each release run requires all operations, at least four runs and a `golden.json`
per fixture mapping output filenames (including `stdout`) to independently
verified SHA-256 hashes. Store approved baseline ceilings in `limits.json`, keyed
by backend then mode. Each entry must specify `first_ms`, `repeat_median_ms`,
`peak_ram_bytes`, `peak_vram_bytes`, `uploaded_bytes` and `readback_bytes`.
Keep these independent of the candidate being measured. A failed limit leaves
the per-operation `measurements.json` in the private report directory.
Reports include first-run and repeat medians, asset checks and available telemetry.
Keep fixture and output directories private. Set `MAGE_TRACE=1` on the daemon
to collect remote counters. `--strict-trace` (mandatory for release) rejects
missing counters, unexpected CPU fallbacks and over-budget runs. CPU-only
workers need not have a DRM sample. For GPU workers a missing sample fails:
Linux DRM sampling cannot attribute VRAM for every driver or short-lived job.
The manual CI workflow needs a separate `mage-inference-client` runner with
the fixture set and authenticated endpoint, and an offline runner with the sibling repositories,
Rust toolchains and model fixtures already installed. It never provisions a server.

Run `cargo test --workspace --features candle09` for the shared runtime and daemon.
For real CPU parity, install `minilm` and `trellis-mesh` with their weights, supply
`ORT_DYLIB_PATH` and `MAGE_TEST_IMAGE` (a PNG), then run
`cargo test -p mage-inference-server --test jobs real_local_remote_parity -- --ignored`.
This exercises both local execution and an authenticated loopback daemon. It does
not certify other checkpoints or accelerator paths. The remaining v1-specific
instructions below are for the [Ideogram pilot](../IDEOGRAM_V1.md).

- `python3 deploy/check_operations.py ../arcana` checks the initial
  [operation inventory](operations.toml) against the Studio installer, `Port` variants and
  executable mappings (including TripoSR bake), and anchors for known direct paths and
  MAGE Agent routes. Use `--agent PATH` if the agent checkout is not beside Arcana. This is
  a source audit, not proof that there are no unknown bypasses or that any listed operation
  has migrated. Per-operation checkpoint identity, typed schemas, fixtures and results
  still need to be filled in.
- Shared Vulkan Q4 projection now supports admission limits and live/peak accounting for
  its logical buffers. Tests cover rejection before allocation, release and repeat
  admission, and parity with CPU on the RX 7900 XT. This is not whole-session VRAM
  accounting: it does not cover model weights, other kernels, or driver allocations.
- `cargo test -p mage-inference-server --test catalogue sibling_catalogue -- --ignored` uses sibling
  descriptors and fixture executables to check every operation through both the
  local host and authenticated daemon. This tests wiring, not model output.
  Two-machine GPU parity and viewport benchmarks remain unverified.

## Historical standalone Ideogram v1 validation (not Vulkan evidence)

The real worker was run under an ordinary user on one Linux AMD GPU (PCI `1002:744c`,
19.98 GiB visible VRAM), using the retired GPU backend and a debug build of `ideogram` from
`811e26ccc687ea60e1ff7a3c958f03e9438253bd`. The server ran independently of Studio.
The direct and HTTP runs used the same local `Ideogram-4.6-dev` snapshot
(`3293483fef40536b15b2edbb9696ecb870432493`), Q4 path, 14 GiB worker budget, prompt
(`A red ceramic lighthouse beside a calm sea, watercolor`), and seed (`2026`).

| Preset | Effective settings | Direct worker | HTTP worker | HTTP queue | Result transfer | PNG bytes |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Draft | 384×384, 4 steps | 157.448 s | 149.206 s | 33 ms | 7.217 ms | 217,711 |
| Full | 512×512, 12 steps | 716.318 s | 508.310 s | 6 ms | 7.965 ms | 416,952 |

| Preset | HTTP start to first denoise | HTTP first denoise to exit | Direct peak device VRAM | HTTP peak device VRAM |
| --- | ---: | ---: | ---: | ---: |
| Draft | 23.478 s | 125.728 s | 16.091 GiB | 16.023 GiB |
| Full | 23.835 s | 484.475 s | 16.453 GiB | 16.086 GiB |

The direct measurement reported its first *any-stage* progress at 2.410 s (Draft) and
3.025 s (Full); those are not directly comparable to first-denoise timing. VRAM is sampled
whole-device usage, not per-process usage. The transfer column is the measured loopback
download on replay. A trusted local HTTPS reverse proxy also streamed the Full PNG
byte-for-byte. These are single runs with different host load, not a speedup claim.

Both HTTP PNGs were byte-identical to the directly generated PNGs. Studio's headless
project-reopen test replayed each original submission without a saved job ID and verified
that the matching PNG was published to the project gallery. With the service stopped,
Studio's existing local worker test also published a real 248,993-byte PNG using the same
pinned binary with the Draft preset. The final local log records
`windowed::generation_ports::tests::installed_media_workers ... ok` and the test summary
`1 passed; 0 failed`.

| Preset | SHA-256 |
| --- | --- |
| Draft | `c713b8b8d47013be06265926b7b129a853251baa495deb3068e266d9bf886a9b` |
| Full | `b5e059cc9940016590d3e911dbc42fe34f607ebc9954e723636640500e0d8bb9` |

The automated HTTP tests additionally cover tenant isolation, invalid submissions and
protocol versions, queue saturation, duplicate submits, reconnect and truncated results,
checksum failure, queued/running cancellation, timeout, OOM, corrupt output, process
death/restart, and result expiry.

## Workstation exit checks

The windowed check ran on the RX 7900 XT with a private GPU-backed Wayland compositor.
Studio opened a window and captured a rendered frame before starting the test. The
inference service was a separate process on the same host and GPU.

- **Mid-job close/reopen:** Draft and Full passed. Studio closed while the server still reported
  `running` with no cancellation. A fresh Studio process opened the saved project before
  the worker finished, attached to the same request and job, and published exactly one
  PNG with the service's byte length and SHA-256 (200,786 bytes for Draft, 399,177 for Full).
- **Project switch:** Draft and Full passed. The real project-menu actions switched A → B → A
  while inference ran. B never attached to A's job and received no output. Returning to
  A restored the original job and request. The test did not involve manual mouse input
  or a human visual check.
- **Off-host viewport improvement:** Not verified. Studio and inference shared a GPU,
  so whole-device VRAM includes both. A second GPU workstation, and measurements with
  a representative scene and matching seeds on that setup, are still needed.

The harness sampled Studio frame intervals for 15 seconds in a small test project.
The VRAM column is the sampled peak within that window, not generation-wide peak.

| Same-host run | Frames | p50 | p95 | p99 | Max | Whole-device VRAM (bytes) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Idle | 589 | 25.26 ms | 28.49 ms | 30.52 ms | 30.90 ms | 2,907,623,424 |
| Remote Draft | 454 | 32.10 ms | 41.73 ms | 52.90 ms | 64.26 ms | 12,339,777,536 |
| Remote Full | 448 | 32.57 ms | 43.12 ms | 61.18 ms | 75.05 ms | 10,590,568,448 |
| Local Draft | 489 | 30.10 ms | 37.13 ms | 44.75 ms | 52.58 ms | 12,870,074,368 |

Local and remote Draft used the same prompt, seed, preset, pinned worker, and weights;
their PNGs matched byte-for-byte. Remote Draft had worse p95 frame time on this
shared GPU. The whole-device snapshots vary by when allocations land; they are not
evidence of workstation VRAM savings. No local Full viewport sample was taken.

## Reproducing the windowed checks

Run the Arcana Studio `windowed_ideogram_acceptance` ignored test on a Vulkan-capable
display in a disposable environment. Give `ARCANA_TEST_WINDOWED_DIR` a fresh, existing
absolute directory per preset, and set `ARCANA_TEST_WINDOWED_PRESET` to `draft` or `full`.
Use an isolated `XDG_CONFIG_HOME` with remote generation disabled for the `idle` and
`local` phases; point `ARCANA_GENERATORS` at the pinned local worker, with the same model
and acceleration settings as the server. To match the seed, replay the server's
recorded seed in a local worker wrapper that replaces the existing `--seed` argument.
For `close` and `reopen`, use an isolated
Studio config with remote generation enabled and a live server. Run `reopen` immediately
after `close`, in a new process with the same project directory and config.
The preset must leave enough time to sample 15 seconds of denoising and reopen
before the worker finishes; reopening a completed job does not pass this check.

```sh
# From Arcana, with the phase's environment already set. Run once per phase.
ARCANA_TEST_WINDOWED_PHASE=close nix-shell --run \
  'cargo test --offline --locked -p arcana-studio --bin arcana-studio windowed_ideogram_acceptance -- --ignored --nocapture'
```

The test uses Studio's render loop and sends the same project-menu and window-close
messages as the UI; it does not script mouse clicks. `idle` measures a baseline, `close`
samples the viewport during remote denoising and tests switching A → B → A and closing,
`reopen` attaches to the still-running job and checks the published PNG, and `local`
samples the viewport during local denoising. The reported intervals are between Studio
updates with a live renderer, not monitor presentation or input-to-photon latency.
Optionally set `ARCANA_TEST_WINDOWED_VRAM` to the workstation GPU's
`mem_info_vram_used` sysfs file to report a whole-device peak sampled every 250 ms.
