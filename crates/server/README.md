# Serve installed operations (v2)

Install the [trusted worker packages](../../deploy/PACKAGES.md) on the inference host.
Build from the repository root and copy the [v2-only example](v2.toml) to a private file:

```sh
cargo build --release --locked -p mage-inference-server
install -m 600 crates/server/v2.toml "$HOME/mage-server.toml"
openssl rand -hex 32
```

Replace `REPLACE_ME` with the generated secret, and set `state_dir` to a private absolute
path writable by the server account. Allow space for queued inputs and results. Run as
that account with read access to installed packages and their linked weights:

```sh
export MAGE_PACKAGES="$HOME/.local/share/mage-inference/packages"
export MAGE_BACKEND=auto MAGE_VRAM_GIB=4
target/release/mage-inference-server "$HOME/mage-server.toml"
```

Set the VRAM budget to the GiB available to a worker after reserving device headroom.
Zero requests CPU. Without `MAGE_VRAM_GIB`, the server uses the configured v1 worker's
startup budget, or 4 GiB on v2-only hosts. Restart after installing packages or changing
environment variables. Add `[ideogram]` from the [v1 example](../../deploy/server.toml)
only to serve v1 image submissions as well. Both protocols share a queue and owner tokens.

Keep the listener on loopback. For remote access, use a TLS reverse proxy that forwards
the authorization and protocol headers, allows 128 MiB request bodies, and preserves
the `/v2/` path. Verify discovery with the same token configured for the client:

```sh
curl -fsS -H "Authorization: Bearer $MAGE_TOKEN" -H 'X-MAGE-Protocol-Version: 2' \
  http://127.0.0.1:9080/v2/operations
```

An empty list means no operations are available. Check the server log, package manifests
and permissions. Use `Client::run_operation` for binary upload, polling and result checks.
