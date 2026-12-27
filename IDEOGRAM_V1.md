# Standalone inference: Ideogram v1

This guide covers the implemented pilot only. The full delivery plan and its completion
criteria are in [STANDALONE_INFERENCE.md](STANDALONE_INFERENCE.md).

MAGE can run Ideogram outside Arcana Studio on a headless Linux host. The service launches an
installed Ideogram CLI; it does not run the model through a shared MAGE execution host. Studio can
send Ideogram jobs to this service or use its existing local generator. Other generators stay local.

## What's available

- **Engine (`mage-inference`):** The existing Rust inference library remains the default Cargo
  package. The Vulkan projection path has a memory-budget check; this is not allocator enforcement
  for an entire model or external worker process.
- **HTTP service (`mage-inference-server`):** A bearer-authenticated, Ideogram-only API with a
  bounded FIFO queue, one running worker per instance, durable job metadata, cancellation, polling,
  and streamed PNG results. Draft is 384 × 384 at 4 steps; Full is 512 × 512 at 12 steps.
- **Protocol and client (`mage-inference-protocol`, `mage-inference-client`):** Typed job messages
  and an HTTP client that can be built without the engine, GPU libraries, or model weights.
- **Studio:** Remote selection applies to Ideogram in the Image workspace. The workstation does
  not need the Ideogram executable or weights for remote generation. Each project saves its
  pending request so it can attach to the same job on reopen. Transport errors never fall back to
  local generation.

## Build and provision a Linux host

Use Rust 1.88 or newer (the engine's declared minimum). From this checkout:

```sh
cargo build --release --locked -p mage-inference-server
```

The binary is `target/release/mage-inference-server` with the default Cargo target directory.
Build the worker separately. For the validated GPU setup, use a ROCm-capable AMD GPU and a
working ROCm build and runtime environment. In an Ideogram-rs checkout at the revision pinned
in [deploy/server.toml](deploy/server.toml):

```sh
git rev-parse HEAD  # Must match worker_revision in deploy/server.toml.
cargo build --release --locked --features rocm --bin ideogram
```

Install the worker binary and a complete local Diffusers snapshot for the checkpoint listed in
`weights_identity`. The service does not build the CLI, fetch weights, or verify the binary and
checkpoint against their declared revisions. The operator must pin both. The ROCm recipe is
the validated Ideogram GPU path; Vulkan projection tests in the engine are not evidence of
Ideogram worker support on another GPU.

Copy [deploy/server.toml](deploy/server.toml) outside the checkout, restrict it to mode `0600`,
and configure it as follows:

1. Set absolute paths for the worker, weights, and state directory. Run under an unprivileged
   service account with access to those files and the GPU. The state directory must be private
   (`0700`); the server can create it if the parent exists and is writable.
2. Add a token under `[tokens]` for each owner, for example from `openssl rand -hex 32`. Keep
   tokens and the state directory private: job data can include prompts.
3. Match `gpu_index` and `drm_device` to the same physical device. Set the VRAM cap and reserve
   for that GPU. The server caps the observed free VRAM after subtracting the reserve and passes
   the budget to the worker as a hint, not as an OS memory limit. Configure a conservative
   `fallback_budget_gib` only if telemetry is unavailable.

Start the service under that account:

```sh
target/release/mage-inference-server /absolute/path/to/server.toml
```

Keep the listener on loopback (the example is `127.0.0.1:8710`). For another machine, put a
trusted HTTPS reverse proxy in front of it with a valid TLS certificate. Do not expose the raw
HTTP listener, cache results, or log credentials or request bodies. Preserve the protocol and
result headers and allow streaming. Studio accepts plain HTTP only on loopback IP literals.
See the [deployment notes](deploy/README.md) for proxy, systemd, and storage details.

## Submit and retrieve jobs

**From Arcana Studio:** Keep `arcana` and `MAGE-Inference-rs` as sibling checkouts. Build
and launch with `cargo run --locked -p arcana-studio` from `arcana`; on NixOS, run it
inside `nix-shell` for Studio's native dependencies.

Go to **Settings → Generation**, set the endpoint and bearer token, click **Test connection**,
then select **Use remote**. Submit Draft or Full from the Image workspace. **Use local** restores
local submission; existing pending jobs still refer to their original endpoint. The token is
stored in user settings, not in the project. The project journal contains the prompt and job
details; keep the original server and owner accessible until the verified PNG is imported
into `generated/images`.

**From HTTP:** Set `MAGE_TOKEN` in your environment to the configured token. Check the local
listener with:

```sh
curl --fail --silent --show-error \
  -H "Authorization: Bearer $MAGE_TOKEN" \
  -H 'X-MAGE-Protocol-Version: 1' \
  http://127.0.0.1:8710/v1/capabilities
```

Send both headers on every request. Use HTTPS from another machine. To submit, post JSON with
`request_id`, `model` (`ideogram`), `prompt`, `seed`, and `preset` (`draft` or `full`):

```sh
curl --fail --silent --show-error \
  -H "Authorization: Bearer $MAGE_TOKEN" \
  -H 'X-MAGE-Protocol-Version: 1' \
  -H 'Content-Type: application/json' \
  --data '{
    "request_id": "bdf9cb4b-9811-4d16-bba8-1f832f88e484",
    "model": "ideogram",
    "prompt": "A red ceramic lighthouse beside a calm sea",
    "seed": 2026,
    "preset": "draft"
  }' \
  http://127.0.0.1:8710/v1/jobs
```

Use the returned `job_id` for status and result calls.

| Route | Purpose |
| --- | --- |
| `GET /v1/capabilities` | Check the model, presets, worker revision, and readiness. |
| `POST /v1/jobs` | Submit a job and get its job ID. |
| `GET /v1/jobs/{id}` | Poll state, progress, effective parameters, and result metadata. |
| `POST /v1/jobs/{id}/cancel` | Request cancellation; completion may already have won the race. |
| `GET /v1/jobs/{id}/result` | Stream the completed PNG and check its byte length and SHA-256. |

If a submission response is lost, retry with the same owner, request ID, and payload. Give a
new request a new ID; reusing an ID with a different payload is rejected. Queued work survives
a server restart, but interrupted running jobs are not automatically retried. Studio closing
does not cancel a server job. Download before the result TTL expires; metadata and request
fingerprints outlive the files. The [deployment notes](deploy/README.md#http-and-storage)
list the HTTP status codes and result headers.

## Validation

From this checkout, run:

```sh
cargo test --locked --workspace
git diff --check
```

Workspace service tests use a deterministic fake worker and do not need a GPU or model
weights. Use `--offline` for Cargo commands only when dependencies are already cached.

For an actual worker smoke test, set `MAGE_TOKEN` as above and run against a provisioned
deployment, with a new evidence directory:

```sh
python3 deploy/acceptance.py https://inference.example.com /path/to/new-evidence-dir
```

The smoke test submits Draft and Full, checks idempotent retries and PNG integrity, and writes
checksums, effective parameters, timings, and available VRAM telemetry. For Studio reopen
and windowed test commands, environment setup, and benchmark details, see
[deploy/VALIDATION.md](deploy/VALIDATION.md) and the
[headless Studio check](deploy/README.md#http-and-storage).

For the engine's separate projection-budget and CPU/GPU parity check, use a working
hardware Vulkan adapter:

```sh
cargo test --locked -p mage-inference --features vulkan projection_budget_on_gpu -- --ignored --nocapture
```

**Recorded results:** Real Draft and Full jobs ran on an RX 7900 XT. In the windowed checks
Studio switched projects A → B → A, closed while inference was still running, and reattached
from a fresh process. A imported exactly one checksum-verified PNG per job; B received none.
Matched-seed local and HTTP Draft PNGs were byte-identical. The service and Studio used the
**same host and GPU**. In that comparison, Draft p95 frame time was 41.73 ms via HTTP and
37.13 ms locally. These are not measurements of offloading to a different GPU.

**Not verified:** End-to-end acceptance on a separate GPU workstation, viewport frame-time
and VRAM savings in a representative scene, and manual visual verification. No local Full
viewport sample was taken. The windowed harness exercised Studio's menu actions, not manual
input. See the [workstation exit checks](deploy/VALIDATION.md#workstation-exit-checks).
