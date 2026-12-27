# One MAGE inference engine for every Arcana model

**Status: migration in progress.** The local runtime and authenticated v2 server now
share a package registry and executor. [Install workers](deploy/PACKAGES.md) on the
execution machine and [configure the daemon](crates/server/README.md) for remote use.
Package registration alone does not establish model quality or kernel migration.

See [alignment progress](deploy/VALIDATION.md#shared-runtime-alignment) for what has been
checked against this plan, or the [Ideogram v1 guide](IDEOGRAM_V1.md) to run the available
service. The Ideogram v1 tests do not close these exit criteria.

Every model must run through `mage-inference` both locally and in the standalone headless
application shipped by `MAGE-Inference-rs`. The user chooses the machine, not the engine.
Local remains the offline default and needs no daemon. Remote requires no local model
packages, weights, inference GPU libraries or shared filesystem. Neither mode may silently
fall back to the other. These rules apply to current and future models, including non-generators.

## Ownership and execution

```text
Arcana Studio -> one typed job API
                  Local  -> embedded MAGE host ──────┐
                  Remote -> authenticated server ────┴-> same MAGE host and scheduler
                                                         -> registered model package
                                                         -> MAGE execution session
```

- **MAGE-Inference-rs** owns the Rust runtime, package contract, registry, client, protocol,
  standalone executable and service packaging. It selects devices, admits jobs, manages
  allocations, residency, offload and cleanup, and implements shared tensor operations,
  kernels, precision and quantization policies. A model declares its needs; the engine
  grants a session or returns an actionable error.
- **Each upstream model repo** owns its graph, checkpoint mapping, tokenizer, sampling,
  model-specific operators, preprocessing, decoding, presets, schemas and reference tests.
  Publish a versioned package targeting the MAGE SDK. Submit operations through the session;
  even custom operators use its device, allocator and cancellation context. No model forks
  in Studio, model-specific launch branches in the server or engine-to-model dependency cycle.
- **Arcana** owns target selection, credentials, UI, project state, asset import and display.
  It maps user actions to operations, not CLI flags, GPU settings or checkpoint paths.
  Route automated jobs and review steps through the same API as interactive generation.

Process isolation is allowed. An isolated package runs the MAGE runtime under a host-issued
device lease, reports usage and releases the lease on exit. Wrapping an independent CLI,
opening a private inference session or importing only MAGE noise helpers does not qualify.

## Required coverage

Track one row **per operation** in a machine-readable catalogue in this repo. Start with
the groups below. Record package owner, revision, weights identity, supported hardware,
input/output schemas, parity fixture and separate runtime, local and remote test results.
Unverified entries stay open. A missing package must be reported, not omitted from coverage.

| Area | Required packages and paths |
| --- | --- |
| Image | `ideogram`, `openmoss`, `z-image` |
| Video | `wan22`, `ltx-video` |
| Audio | `moss-soundeffect`, `dasheng-audiogen` |
| Geometry | `triposr`, `triposf`, `partcrafter`, `direct3d-s2`, TRELLIS.2 mesh, TripoSG |
| Texture | `trellis-texture`, `direct3d-v3-texture`, `triposr` bake as a separate operation |
| Review | `qwen3-vl`, including structured results and any automatic review calls |
| Other inference | Hunyuan3D authoring, U2NetP background removal and embedded model stages |

Reconcile against `arcana/apps/studio/generators.lock`, Studio's `Port` variants, in-process
calls, authoring tools and inference providers. Inventory chat, evaluation and auxiliary
models even when absent from the installer. Give models without an upstream home their own
repos. Include every still-exposed legacy path; deprecation alone is not a migration.

## Implementation sequence

1. **Freeze the baseline.** Capture representative inputs, outputs, seeds, model revisions,
   peak memory and timings before replacing each path. Define tolerances per operation.
   Add a coverage check that lists missing operations and fails on new unregistered paths.
2. **Build the shared runtime and SDK.** Extract the host, scheduler and job lifecycle from
   the server for local reuse. Implement session-backed loading, compute and memory accounting
   on supported backends, including low-VRAM AMD hardware. Move reusable operators upstream
   into MAGE as gaps appear. Test budget exhaustion, cancellation, device loss and cleanup.
   Port Ideogram and a dissimilar operation such as mesh generation to prove the contract
   handles more than prompt-to-PNG. Both must run offline through the local host.
3. **Generalize the standalone application.** Load trusted, pinned packages from an
   operator-managed registry. Provide commands to install, list, verify and serve the full
   catalogue without Arcana or a display. Report per-operation readiness, missing weights,
   backend requirements and incompatible versions. Support offline operation once provisioned.
   Catalogued models need not all be resident simultaneously.
4. **Replace the Ideogram-only protocol.** Add versioned capabilities and jobs carrying
   operation ID, schema version, validated parameters, seed where applicable and typed input
   handles. Return structured data or a manifest of named artifacts. Support authenticated,
   owner-scoped, resumable transfers with quotas, checksums, expiry and cancellation. Keep
   intermediate assets on the executing host. Preserve durable IDs, progress, retry safety
   and restart behavior. Map existing v1 jobs through compatibility code until drained.
5. **Switch Studio to one client.** Select the host before any installation or device check.
   Replace Ideogram-only settings, journal and PNG handling with capability discovery,
   project-scoped recovery and validated import for each result type. Build a remote-only
   client without model dependencies. Test both initial packages on a separate headless host.
6. **Migrate every catalogue entry.** Complete image, video and audio, then all geometry,
   texture, review, authoring and auxiliary operations. For each, change its upstream repo,
   replace private execution (including direct ONNX Runtime and mistralrs paths) with MAGE
   session operations, publish compatible revisions and update pins. Test both targets before
   removing the old route. No group is optional. A missing kernel is an engine task, not a
   reason to retain a second runtime.
7. **Enforce the boundary.** Remove direct launches, inference dependencies and model setup
   logic from Studio that bypass the client. Remove server model allowlists hardcoded in
   source. Ship a full-catalogue installation manifest, service unit, upgrade instructions
   and a standalone smoke-test client. Require the same checks for every new model.

## Completion criteria

- CI compares Arcana's exposed operations with the package catalogue and both hosts'
  capabilities on a fully provisioned installation. Fail for missing operations, missing
  fixtures or bypasses. Test that adding a conforming package needs no server code change.
- For **each operation**, trace real computation and allocations through MAGE. Compare local
  and remote results with the pre-migration fixture using matched hardware and settings.
  Validate decoded media, mesh topology/materials or structured output as appropriate.
  A dependency declaration, mock worker or successful HTTP response is not evidence.
- Run the full matrix from a clean workstation against a separate headless machine with no
  Studio installation. Verify no local inference allocation, model download or executable
  lookup. Repeat locally with networking disabled. Record revisions, hardware, peak VRAM,
  timings and pass/fail evidence. Skipped hardware tests remain outstanding.
- Exercise cancellation, reconnect, server restart, corrupt transfers, unauthorized access,
  missing weights, unsupported hardware, queue contention and OOM. Verify resource release,
  no silent fallback and exactly-once publication to the originating project.

**Done means every operation passes all gates.** Warm workers and multi-GPU scheduling can
follow independently; they are not prerequisites for catalogue coverage.

---

## Historical appendix: Ideogram v1 only

The notes below document the original pilot and its regression checks, not the target
architecture. The plan above supersedes its local-only exceptions and ownership decisions.
See [deployment](deploy/README.md) and [validation](deploy/VALIDATION.md).

### First release

Generate an Ideogram PNG on a second, headless machine and see it selected in the current
Studio project's gallery. The workstation needs no Ideogram executable, weights, download
credentials or inference GPU runtime. The server needs neither Studio nor access to the project.

Send a whole generation job, not tensors. The workstation keeps rendering the editor while the
server runs the model. The server can budget more VRAM for inference without competing with
the desktop, but must leave room for drivers, runtime allocations and temporary buffers.
Measure the benefit rather than assuming that a remote job will finish faster.

### Pilot repository boundaries

| Repository | Responsibility |
| --- | --- |
| `MAGE-Inference-rs` | Versioned job protocol, Rust client, headless server, queue, worker lifecycle and GPU admission. |
| `arcana` | Local/remote selection, connection settings, project-to-job mapping, progress, cancellation, asset import and gallery. |
| `Ideogram-rs` and other model repos | Model code, checkpoint layout, sampling, hardware-specific tuning and any new worker interfaces. |

Add a Cargo workspace around the existing root package. Put `protocol`, `client` and `server`
under `crates/`. Keep scheduling inside the server until another consumer needs it. Both the
client and server depend on the protocol. Neither the protocol nor the client needs Candle,
ROCm, Vulkan or Bevy. The server launches installed workers; do not link Studio into the
service or introduce a dependency from the engine library back to a model repository.

### Pilot delivery sequence

### 1. Define and test the job contract — MAGE-Inference-rs

Start with versioned HTTP endpoints, JSON for control messages and streamed bytes for assets.
Use polling for progress in v1 so reconnecting requires only the job ID.

| Operation | Contract |
| --- | --- |
| `GET /v1/capabilities` | Protocol version, available models, worker revisions, supported presets and readiness. |
| `POST /v1/jobs` | Accept a request ID, model, prompt, seed and preset. Return the durable job ID. |
| `GET /v1/jobs/{id}` | State, latest progress, effective parameters, failure details or result metadata. |
| `POST /v1/jobs/{id}/cancel` | Request cancellation. Repeated calls return the current state. |
| `GET /v1/jobs/{id}/result` | Stream the completed PNG with its media type, byte length and checksum. |

- Generate the seed and request ID once before submission. Persist the request before
  acknowledging it. Retrying the same request ID for the same caller and payload returns the
  same job; a changed payload is a conflict. Reject unsupported versions and models explicitly.
- Use `queued → running → succeeded | failed | cancelled`. Queued jobs can also be cancelled.
  Publish success only after validating and storing the output. Terminal states are final.
- Test the Rust client against a fake server, including a lost submission response, a dropped
  download, a version mismatch and cancellation racing with completion.

**Exit check:** a CPU-only client can submit, monitor, cancel and retrieve a test job. Existing
library consumers still build without opting into the server.

### 2. Run one isolated worker on one GPU — MAGE-Inference-rs

1. Ship a headless binary with a sample configuration and Linux service unit. Start with an
   operator-installed Ideogram binary and weights. Record the exact revision and model identity.
   Match Arcana's `apps/studio/generators.lock` for the first comparison. The server must work
   offline once provisioned.
2. Bind to loopback by default. Require authentication and encrypted transport for remote use
   (for example, a TLS reverse proxy). Restrict jobs and results to their owner. Run as an
   unprivileged user. Never accept client-supplied commands, paths, environment variables or
   download URLs. Keep tokens and prompts out of service logs.
3. Persist a bounded FIFO queue and job metadata in SQLite. Store outputs in private job
   directories with size limits and a documented expiry. After a restart, resume queued work,
   retain completed results and mark interrupted jobs failed rather than silently rerunning
   them. Ensure orphan workers are stopped before admitting more work.
4. Allow one active job on the configured GPU. Resolve the VRAM budget on that machine from
   available memory, a safety reserve and an operator cap. Require an explicit safe budget if
   detection fails. Pass the budget to Ideogram via `ARCANA_VRAM_GIB`. Treat it as a worker
   hint, not a hard allocation limit. Report out-of-memory failures without automatic retries.
5. Map Draft to 384 × 384 at 4 steps and Full to 512 × 512 at 12 steps. Launch the existing
   CLI with explicit parameters. Forward progress, enforce a timeout, and stop and reap the
   worker on cancellation. Clean up partial files before releasing the GPU slot.

**Exit check:** submit two jobs without a display or Studio. Verify serialization, cancellation,
worker failure, restart recovery and result expiry with a fake worker. Then run both presets on
real hardware and compare decoded pixels against the same CLI, weights, seed and GPU.

### 3. Connect Studio — arcana

- Pin the shared client revision. Add **Local** (default) and **Remote** under Settings →
  Generation, with a server URL, connection test and model availability. Store credentials
  outside projects. Make the execution target visible before submission. Never silently switch
  machines or upload a prompt when Local is selected.
- Route Ideogram **before** `ensure_model` in `apps/studio/src/windowed/trellis_generate.rs`.
  Remote jobs must bypass local weight downloads, executable checks and workstation VRAM
  selection. Keep `generation_ports.rs` as the local execution path. Leave other generators
  explicitly local until supported.
- Save the server identity, request ID and job ID against the originating project. Closing
  Studio or losing the connection does not cancel the job. Reconnect on reopening the project;
  distinguish unreachable, failed, expired and cancelled jobs. Only explicit cancellation
  sends a cancel request.
- Download into a temporary file in the destination directory. Check size, checksum and PNG
  decoding. Reuse the local validation and publication logic in `generation_ports.rs` so a
  retry cannot overwrite an asset or create duplicate gallery entries. Publish to the original
  project's `generated/images` and select it only if that project is active.

**Exit check:** on a workstation without Ideogram installed, generate a remote Draft, close
Studio mid-job, reopen it and import exactly one PNG. Repeat with Full. Test a project switch,
an interrupted download, invalid credentials and an unavailable server. Disconnect the server
and verify that a configured local installation still works unchanged.

### 4. Measure before expanding

Record queue wait, worker startup, generation time, transfer time, peak server VRAM and
workstation VRAM and viewport frame times. Compare local and remote runs with the same prompt,
seed, revision and preset. Separate hardware differences from network and scheduling overhead.

See [validation results](deploy/VALIDATION.md) for the workstation exit checks. A same-host
windowed run can verify reattachment and project isolation, but cannot establish the viewport
improvement or VRAM savings of offloading the worker to a separate machine.
