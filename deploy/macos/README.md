# macOS Production Deployment (`qwen4-engine`)

Self-contained, R&D-isolated, **`launchd` socket-activated** macOS installation for `Qwen4-35B-A3B-Cyber` + `DFlash2` (`1M Q8_0` context, Patch `0072` Metal residency yield).

## Architecture

- **0 processes at boot / while idle:** `~/Library/LaunchAgents/com.qwen4.engine.plist` uses `RunAtLoad=false`, `KeepAlive=false`, and `Sockets` on `127.0.0.1:18440` (kernel holds the port).
- **On-demand activation (`qwen4-proxy`):** First inference request (OpenCode, `curl`, or any agent) triggers `launchd` -> spawns `qwen4-proxy` -> starts `llama-server` (`qwen4-serve`) on internal loopback `127.0.0.1:18441` -> splices raw HTTP/SSE transparently. Passive `GET /health` and `GET /v1/models` reply immediately without waking the 31 GB model.
- **Memory citizenship:**
  - After `20s` idle (or immediately on macOS VM pressure), Patch `0072` releases Metal `MTLResidencySet` wired pages while keeping the `1M` KV cache warm.
  - After `IDLE_SHUTDOWN_S=1800` (`30 min`) idle, `qwen4-proxy` cleanly `SIGTERM`s `llama-server` back to `0 B` RAM/GPU, then exits after `60s` so `launchd` re-arms `:18440` (`0` processes).
- **R&D isolation:**
  - Versioned binaries & `.dylib`s live in `~/.local/share/qwen4-engine/releases/<tag>/{bin,lib}` (`~30 MB`) with all build RPATHs rewritten to `@loader_path/../lib` and `@loader_path`.
  - GGUFs are isolated via APFS copy-on-write clones (`cp -c`, `0 B` extra disk on the same APFS volume) linked at `~/.local/share/qwen4-engine/models`.

## Fresh Install

From the `qwen4-hyperopt` repo root (after building `llama.cpp/build/bin/llama-server`):

```bash
./deploy/macos/install.sh --wire-opencode
```

Useful flags:
- `--models-dir <dir>` — choose where isolated GGUF clones live (auto-detects external APFS volume sibling `../qwen4-prod/models` to keep `31 GiB` off internal SSD).
- `--port <p>` / `--backend-port <p>` — customize public / internal loopback ports (default `18440` / `18441`).
- `--tag <name>` — explicit release tag (default `<YYYYMMDD>-<git_sha>`).

## Upgrading

After pulling new patches and rebuilding `llama.cpp`:

```bash
# Full upgrade (new binaries + updated proxy/serve/ctl/plist; preserves config.env!)
qwen4-ctl upgrade

# Or scripts-only upgrade (updates proxy/serve/ctl/plist without touching binaries)
qwen4-ctl upgrade --scripts-only

# Or refresh newly merged GGUF weights too
qwen4-ctl upgrade --sync-models

# Fast binary-only snapshot + atomic symlink flip (or instant rollback)
qwen4-ctl deploy
qwen4-ctl rollback
```

## Day-to-Day CLI (`qwen4-ctl`)

```bash
qwen4-ctl status                # inspect state without waking a cold engine
qwen4-ctl wake                  # pre-warm llama-server immediately
qwen4-ctl sleep                 # stop llama-server (0 B RAM/GPU), keep :18440 armed
qwen4-ctl logs -f               # tail ~/Library/Logs/qwen4-engine/server.log
qwen4-ctl logs --proxy -f       # tail ~/Library/Logs/qwen4-engine/proxy.log
qwen4-ctl restart [--wake]      # reset proxy/engine cleanly
qwen4-ctl disable | enable      # unload or re-arm the LaunchAgent
```

## Uninstall

```bash
./deploy/macos/uninstall.sh                # removes LaunchAgent, runtime, CLI (preserves models & logs)
./deploy/macos/uninstall.sh --purge-models --purge-logs
```
