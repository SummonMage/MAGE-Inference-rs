# Headless inference

For all models, use the [package installer](PACKAGES.md) and the
[v2 server guide](../crates/server/README.md). The legacy configuration below
is only required for v1 clients.

## Standalone Ideogram v1

For Studio and HTTP usage, see the [Ideogram v1 guide](../IDEOGRAM_V1.md). This deployment
is a pilot, not the completed [full-catalogue inference plan](../STANDALONE_INFERENCE.md).

Build with `cargo build --release --locked -p mage-inference-server`. The default Cargo package
is still the existing `mage-inference` engine library. The protocol and HTTP client can be built
without the engine, GPU libraries, a desktop, or model weights. Arcana Studio uses a path dependency
on the client: keep `arcana` and `MAGE-Inference-rs` as sibling checkouts when building Studio.

## Provision a Linux host

1. Pin a Vulkan-capable `ideogram` revision in `server.toml` and the server's `WORKER_REVISION`.
   Build that CLI with `--features vulkan` for `auto` or `vulkan`; omit the flag for `cpu`.
   Install that executable and a complete local Diffusers snapshot at the configured paths. Pin the
   weights to the snapshot revision recorded in `weights_identity` (or record a different exact local
   checkpoint identity when intentionally changing weights). Values are operator attestations: v1
   does not build workers, download weights, or hash the model directory on startup.
2. Create an unprivileged system account `mage-inference` with read access to the executable and
   weights and device access to the selected GPU. Install the binary, configuration and unit at
   their example paths. Edit the GPU mapping and token list; make the configuration private. On Nix
   or a host with a nonstandard Vulkan install, install the corresponding runtime driver and
   configure its library/ICD paths in the service environment.
3. Use a dedicated GPU or account for competing workloads. The configured sysfs path must refer
   to the same device selected for the worker. For Vulkan expose only the intended GPU and use
   device index zero. The service subtracts the reserve from observed free VRAM and caps that
   value before each job. A fallback must be explicit and applies only if detection fails; the
   budget is a worker hint, not a process limit.
4. Start with systemd or run `mage-inference-server /path/to/server.toml` under the service user.
   The state directory must be private (0700); the service creates it if its parent is writable and
   already exists. Use one service/state directory per GPU. Within this state directory an
   inherited lease prevents another instance from overlapping a worker during crash recovery.
5. For another machine, terminate HTTPS at a trusted reverse proxy forwarding to the loopback
   listener. Do not expose the plain HTTP listener or log authorization headers/bodies at the
   proxy. Preserve the version, content-length and checksum headers and allow the proxy to stream
   the body. Do not cache requests or results. Use valid TLS certificates. Studio allows plain
   HTTP only to loopback IP literals.

## Studio

Open **Settings → Generation**, enter the endpoint and bearer token, test the connection, and
select **Use remote**. Remote applies only to Ideogram in the Image workspace. Draft and Full
keep their existing meanings; other generators, and Ideogram with **Use local** selected, use the
existing local paths. Credentials are in a user-only `arcana/remote-inference.json` under the user
configuration directory. They are never written into project state.

The project journal records the endpoint, prompt, preset, seed, idempotency key and, after it is
known, the server job ID. Closing and reopening the project resumes with the original endpoint
and payload, even if the create response was lost. Use the same credentials/owner or rotate the
token for that owner on the server. Treat the project as containing the prompt while a job is
pending. To abandon an inaccessible job, first stop the Studio session and cancel the job on the
original server if possible, then remove `generated/.remote-ideogram.json`. There is no fallback
to local generation. Images appear in `generated/images` only after successful verification.

## HTTP and storage

Send `Authorization: Bearer …` and `X-MAGE-Protocol-Version: 1` to every endpoint. `POST /v1/jobs`
also needs `Content-Type: application/json`. Example request:

```json
{
  "request_id": "bdf9cb4b-9811-4d16-bba8-1f832f88e484",
  "model": "ideogram",
  "prompt": "A red ceramic lighthouse beside a calm sea, watercolor",
  "seed": 2026,
  "preset": "draft"
}
```

New and repeat submissions return `202`. Changed payloads for the same request ID and owner
return `409`; a full queue returns `429` and clients can retry unchanged. Status, cancel, and
result lookups for a different owner return `404`. Results carry `Content-Type: image/png`,
`Content-Length` and `X-MAGE-SHA256`; the same metadata is available on the job. Cancellation
can race with success: it returns the current job, and terminal states never change.

The pending FIFO capacity excludes the single running job. Queued work survives restart. An
interrupted running job is not retried automatically. The service retains job metadata and
request fingerprints indefinitely for idempotency. Result files are capped at 16 MiB, are
available for `result_ttl_seconds`, and are removed by the expiry collector; downloads started
before expiry can finish. Expired result URLs return `410`. Plan capacity for the rate of
completed jobs, their retention period and persistent metadata. Back up the private SQLite
state if durable replay matters, and only archive/reset it while the service is stopped;
resetting it also forgets request IDs. Never treat the database or its journals as sanitized.

Run `cargo test --workspace --locked` for the CPU-only protocol and service checks. The service
tests use a deterministic fake CLI and do not require a GPU or download anything.

For a real deployment smoke test, set `MAGE_TOKEN` in the environment and run
`python3 deploy/acceptance.py https://inference.example.com /path/to/new-evidence-dir`. This
submits one Draft and one Full job, retries each create with the same ID, checks the results, and
records image checksums, effective parameters, queue and worker timing, VRAM, and transfer time.
Use `--requests-from /path/to/earlier-evidence-dir` with a new output directory to replay those
same jobs without spending GPU time again while their results are retained.

To exercise Studio's project-reopen path headlessly, enable the same endpoint and owner in
Studio's user settings. In the Arcana checkout, set `ARCANA_TEST_REMOTE_PRESET`,
`ARCANA_TEST_REMOTE_REQUEST`, `ARCANA_TEST_REMOTE_JOB`, and `ARCANA_TEST_REMOTE_PNG_SHA256` from
one of the harness's evidence files, then run:

```sh
cargo test --locked -p arcana-studio --bin arcana-studio \
  remote_ideogram_reopens_and_publishes_real_image -- --ignored --nocapture
```

The test simulates losing the original submit response, reopens project state, and checks that
exactly the intended image is published through the normal Studio gallery completion path.

See [validation results](VALIDATION.md) for the matched direct/HTTP benchmark and real
Studio gallery-import checks.
