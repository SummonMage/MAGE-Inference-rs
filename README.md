# MAGE-Inference-rs

Shared local and headless inference runtime for Arcana. Install model
[packages](deploy/PACKAGES.md) on the execution machine. The same registry,
device lease, argument validation and isolated worker runner serve local
callers and the [authenticated v2 server](crates/server/README.md).
Model architectures and package descriptors live in the model repositories.

```toml
[dependencies]
mage-inference = { path = "../MAGE-Inference-rs", features = ["vision", "vulkan"] }
```

The default build provides lazy GGUF reads, Q4_0 matrices and seeded latent
noise. Enable only the features your model needs:

- `vision`: alpha-based cropping and planar image normalization with Candle.
- `candle`: Candle 0.10 dense and packed linear projections. Add `vulkan` for GPU
  execution. For Ideogram use `MAGE_BACKEND=vulkan ARCANA_VRAM_GIB=12`
  or select `MAGE_BACKEND=cpu`.
- `candle09`: Candle 0.9 linear layers use the same GPU dispatch with `vulkan`.
- `vulkan`: wgpu device selection, dense and Q4_0 projection, causal and unmasked F32 attention
  for packed `[head, token, channel]` tensors. `Vulkan::open` uses core features;
  `Vulkan::open_with_cooperative_matrix` allows an opt-in driver feature request.

The engines own model-specific weights, sampling, residency policies, and
geometry export. Sharing the crate does not share a device or VRAM budget
between independently opened sessions.

```sh
cargo test --locked
cargo test --locked --all-features
# Hardware Vulkan parity check
cargo test --locked --all-features vulkan_matches_reference -- --ignored
```

For the current headless Ideogram service and Arcana Studio setup, see the
[Ideogram v1 guide](IDEOGRAM_V1.md). For the shared runtime and full-catalogue rollout,
see the [standalone inference plan](STANDALONE_INFERENCE.md).
