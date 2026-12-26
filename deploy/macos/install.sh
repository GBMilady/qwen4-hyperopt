#!/usr/bin/env bash
set -euo pipefail

# Idempotent macOS production installer & in-place upgrader for qwen4-engine.
#
# Installs a completely R&D-isolated, launchd socket-activated Qwen4 runtime:
#   - ~/.local/share/qwen4-engine/releases/<tag>/{bin,lib,VERSION.json} (~30 MB, clean @loader_path RPATHs)
#   - Isolated APFS copy-on-write model clones (0 B extra disk on same APFS volume)
#   - ~/.local/share/qwen4-engine/{config.env,bin/qwen4-serve,bin/qwen4-proxy}
#   - ~/.local/bin/qwen4-ctl
#   - ~/Library/LaunchAgents/com.qwen4.engine.plist (RunAtLoad=false, Sockets on 127.0.0.1:18440)
#
# Safe to re-run for upgrades: preserves user edits to config.env and skips
# already-cloned models unless --reset-config or --sync-models is passed.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

ENGINE_HOME="${QWEN4_ENGINE_HOME:-$HOME/.local/share/qwen4-engine}"
BIN_INSTALL_DIR="${QWEN4_BIN_DIR:-$HOME/.local/bin}"
LOG_DIR="$HOME/Library/Logs/qwen4-engine"
LABEL="com.qwen4.engine"
PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"
UID_NUM="$(id -u)"

RD_LLAMA_DIR="$REPO_ROOT/llama.cpp"
MODELS_SRC="$REPO_ROOT"
MODELS_DEST=""
RELEASE_TAG=""
HOST_OVERRIDE=""
PORT_OVERRIDE=""
BACKEND_PORT_OVERRIDE=""
SYNC_MODELS=0
SKIP_BINARIES=0
RESET_CONFIG=0
WIRE_OPENCODE=0
FORCE=0

usage() {
    cat <<EOF
Usage: $(basename "$0") [options]

Options:
  --rd-dir <path>         Path to built llama.cpp checkout (default: <repo>/llama.cpp)
  --models-src <path>     Source directory containing GGUFs (default: <repo>)
  --models-dir <path>     Isolated production model directory (default: existing target,
                          sibling ../qwen4-prod/models on external volumes, or \$ENGINE_HOME/models-store)
  --tag <name>            Release directory tag (default: <YYYYMMDD>-<git_sha>)
  --host <addr>           Override HOST in config.env & LaunchAgent plist
  --port <p>              Override public socket-activated PORT (default in template: 18440)
  --backend-port <p>      Override internal llama-server BACKEND_PORT (default in template: 18441)
  --sync-models           Re-clone/refresh GGUFs into --models-dir even if files already exist
  --scripts-only          Upgrade scripts/proxy/CLI/plist only; keep current binary release untouched
  --reset-config          Overwrite config.env with fresh config.env.template
  --wire-opencode         Update ~/.config/opencode/opencode.jsonc qwen4 baseURL to match HOST:PORT
  --force                 Proceed with LaunchAgent reload even if a slot is currently processing
  -h, --help              Show this help
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --rd-dir)        RD_LLAMA_DIR="$2"; shift 2 ;;
        --models-src)    MODELS_SRC="$2"; shift 2 ;;
        --models-dir)    MODELS_DEST="$2"; shift 2 ;;
        --tag)           RELEASE_TAG="$2"; shift 2 ;;
        --host)          HOST_OVERRIDE="$2"; shift 2 ;;
        --port)          PORT_OVERRIDE="$2"; shift 2 ;;
        --backend-port)  BACKEND_PORT_OVERRIDE="$2"; shift 2 ;;
        --sync-models)   SYNC_MODELS=1; shift ;;
        --scripts-only)  SKIP_BINARIES=1; shift ;;
        --reset-config)  RESET_CONFIG=1; shift ;;
        --wire-opencode) WIRE_OPENCODE=1; shift ;;
        --force)         FORCE=1; shift ;;
        -h|--help)       usage; exit 0 ;;
        *)               echo "Unknown option: $1" >&2; usage; exit 1 ;;
    esac
done

fix_rpath() {
    local f="$1" want="$2"
    [[ -f "$f" && ! -L "$f" ]] || return 0
    while IFS= read -r rp; do
        [[ -n "$rp" ]] || continue
        install_name_tool -delete_rpath "$rp" "$f" 2>/dev/null || true
    done < <(otool -l "$f" | awk '/cmd LC_RPATH/{f=1; next} f && /path /{sub(/^[[:space:]]*path /, ""); sub(/ \(offset [0-9]+\)$/, ""); print; f=0}')
    install_name_tool -add_rpath "$want" "$f"
    codesign -f -s - "$f" >/dev/null 2>&1
}

clone_file() {
    local src="$1" dst="$2"
    if [[ -f "$dst" && "$SYNC_MODELS" != "1" ]]; then
        echo "  [keep]  $(basename "$dst")"
        return 0
    fi
    rm -f "$dst"
    if cp -c "$src" "$dst" 2>/dev/null; then
        echo "  [clone] $(basename "$dst") (APFS zero-copy)"
    else
        cp -p "$src" "$dst"
        echo "  [copy]  $(basename "$dst")"
    fi
}

mkdir -p "$ENGINE_HOME/bin" "$ENGINE_HOME/releases" "$ENGINE_HOME/run" "$BIN_INSTALL_DIR" "$LOG_DIR" "$HOME/Library/LaunchAgents"

# 1. Resolve & populate isolated models directory
if [[ -z "$MODELS_DEST" ]]; then
    if [[ -L "$ENGINE_HOME/models" ]]; then
        MODELS_DEST="$(readlink "$ENGINE_HOME/models")"
    elif [[ -d "$ENGINE_HOME/models" ]]; then
        MODELS_DEST="$ENGINE_HOME/models"
    else
        home_dev="$(stat -f '%d' "$HOME")"
        src_dev="$(stat -f '%d' "$MODELS_SRC")"
        if [[ "$home_dev" != "$src_dev" ]]; then
            MODELS_DEST="$(cd "$MODELS_SRC/.." && pwd)/qwen4-prod/models"
        else
            MODELS_DEST="$ENGINE_HOME/models-store"
        fi
    fi
fi

mkdir -p "$MODELS_DEST"
echo "==> Ensuring isolated models in: $MODELS_DEST"
for gguf in \
    "Qwen4-35B-A3B-Cyber-Q4_K_M.gguf" \
    "Qwen4-35B-A3B-DFlash2-RetunedB12-Q4_K_M.gguf" \
    "dflash2_retuned_b12_lora.gguf" \
    "mmproj-Qwen4-35B-A3B-BF16.gguf"; do
    if [[ -f "$MODELS_SRC/$gguf" ]]; then
        clone_file "$MODELS_SRC/$gguf" "$MODELS_DEST/$gguf"
    fi
done
if [[ "$MODELS_DEST" != "$ENGINE_HOME/models" ]]; then
    ln -sfn "$MODELS_DEST" "$ENGINE_HOME/models"
fi

# 1b. Preserve existing state/cold symlinks (e.g., External NVMe while models live on internal SSD),
# otherwise prefer sibling ../qwen4-prod/{state,cold} on an external volume when available
# so write-heavy KV checkpoints never burn internal SSD TBW.
EXT_PROD_DIR="$(cd "$MODELS_SRC/.." && pwd)/qwen4-prod"
if [[ -L "$ENGINE_HOME/state" ]]; then
    STATE_DEST="$(readlink "$ENGINE_HOME/state")"
elif [[ -d "$EXT_PROD_DIR/state" && ! -d "$ENGINE_HOME/state" ]]; then
    STATE_DEST="$EXT_PROD_DIR/state"
else
    STATE_DEST="$(cd "$MODELS_DEST/.." && pwd)/state"
fi
mkdir -p "$STATE_DEST"
if [[ "$STATE_DEST" != "$ENGINE_HOME/state" ]]; then
    ln -sfn "$STATE_DEST" "$ENGINE_HOME/state"
fi
if [[ -L "$ENGINE_HOME/cold" ]]; then
    COLD_DEST="$(readlink "$ENGINE_HOME/cold")"
elif [[ -d "$EXT_PROD_DIR/cold" && ! -d "$ENGINE_HOME/cold" ]]; then
    COLD_DEST="$EXT_PROD_DIR/cold"
else
    COLD_DEST="$(cd "$MODELS_DEST/.." && pwd)/cold"
fi
mkdir -p "$COLD_DEST"
if [[ "$COLD_DEST" != "$ENGINE_HOME/cold" ]]; then
    ln -sfn "$COLD_DEST" "$ENGINE_HOME/cold"
fi

# 2. Snapshot & isolate binaries (unless --scripts-only)
if [[ "$SKIP_BINARIES" != "1" ]]; then
    SRC_BIN="$RD_LLAMA_DIR/build/bin"
    if [[ ! -x "$SRC_BIN/llama-server" ]]; then
        echo "ERROR: Built llama-server not found at $SRC_BIN/llama-server" >&2
        echo "       Build llama.cpp first or pass --scripts-only / --rd-dir <path>." >&2
        exit 1
    fi
    SHA="$(git -C "$RD_LLAMA_DIR" rev-parse --short HEAD 2>/dev/null || date +%Y%m%d%H%M%S)"
    if [[ -z "$RELEASE_TAG" ]]; then
        RELEASE_TAG="$(date +%Y%m%d)-$SHA"
    fi
    REL_DIR="$ENGINE_HOME/releases/$RELEASE_TAG"
    echo "==> Installing isolated binary release: $RELEASE_TAG"
    rm -rf "$REL_DIR"
    mkdir -p "$REL_DIR/bin" "$REL_DIR/lib"
    for b in llama-server llama-cli llama-export-lora llama-quantize; do
        [[ -x "$SRC_BIN/$b" ]] && cp -p "$SRC_BIN/$b" "$REL_DIR/bin/"
    done
    cp -a "$SRC_BIN"/lib*.dylib "$REL_DIR/lib/"
    for ml in default.metallib ggml-tensor.metallib; do
        if [[ -f "$SRC_BIN/$ml" ]]; then
            cp -a "$SRC_BIN/$ml" "$REL_DIR/bin/"
        fi
    done
    for b in "$REL_DIR"/bin/*; do
        [[ "$b" == *.metallib ]] && continue
        fix_rpath "$b" "@loader_path/../lib"
    done
    for l in "$REL_DIR"/lib/*.dylib; do
        fix_rpath "$l" "@loader_path"
    done

    # Assert zero RPATH leaks pointing back to build directory
    LEAKS=0
    for f in "$REL_DIR"/bin/* "$REL_DIR"/lib/*.dylib; do
        [[ -f "$f" && ! -L "$f" && "$f" != *.metallib ]] || continue
        if otool -l "$f" | awk '/cmd LC_RPATH/{f=1; next} f && /path /{print; f=0}' | grep -vq "@loader_path"; then
            echo "ERROR: Non-relocatable RPATH left in $f" >&2
            LEAKS=1
        fi
    done
    [[ "$LEAKS" == "0" ]] || exit 1

    python3 -c '
import json, sys, time
json.dump({
    "release": sys.argv[1],
    "source_llama_cpp": sys.argv[2],
    "source_repo": sys.argv[3],
    "git_sha": sys.argv[4],
    "installed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
}, open(sys.argv[5], "w"), indent=2)
' "$RELEASE_TAG" "$RD_LLAMA_DIR" "$REPO_ROOT" "$SHA" "$REL_DIR/VERSION.json"

    if [[ -L "$ENGINE_HOME/current" ]]; then
        OLD_REL="$(readlink "$ENGINE_HOME/current")"
        if [[ "$OLD_REL" != "releases/$RELEASE_TAG" ]]; then
            ln -sfn "$OLD_REL" "$ENGINE_HOME/previous"
        fi
    fi
    ln -sfn "releases/$RELEASE_TAG" "$ENGINE_HOME/current"
fi

# 3. Install canonical scripts & record SOURCE_REPO for `qwen4-ctl upgrade`
echo "==> Installing qwen4-serve, qwen4-proxy, and qwen4-ctl"
cp -p "$SCRIPT_DIR/qwen4-serve" "$ENGINE_HOME/bin/qwen4-serve"
cp -p "$SCRIPT_DIR/qwen4-proxy" "$ENGINE_HOME/bin/qwen4-proxy"
cp -p "$SCRIPT_DIR/qwen4-ctl" "$BIN_INSTALL_DIR/qwen4-ctl"
chmod +x "$ENGINE_HOME/bin/qwen4-serve" "$ENGINE_HOME/bin/qwen4-proxy" "$BIN_INSTALL_DIR/qwen4-ctl"
/usr/bin/python3 -m py_compile "$ENGINE_HOME/bin/qwen4-proxy"
bash -n "$ENGINE_HOME/bin/qwen4-serve"
bash -n "$BIN_INSTALL_DIR/qwen4-ctl"
printf '%s\n' "$REPO_ROOT" > "$ENGINE_HOME/SOURCE_REPO"

# 4. Install or preserve config.env
cp -p "$SCRIPT_DIR/config.env.template" "$ENGINE_HOME/config.env.default"
if [[ ! -f "$ENGINE_HOME/config.env" || "$RESET_CONFIG" == "1" ]]; then
    cp -p "$SCRIPT_DIR/config.env.template" "$ENGINE_HOME/config.env"
    echo "==> Wrote $ENGINE_HOME/config.env"
else
    echo "==> Preserved existing $ENGINE_HOME/config.env (latest defaults saved to config.env.default)"
fi

# Apply explicit CLI host/port overrides to config.env if requested
set_env_kv() {
    local key="$1" val="$2" file="$3"
    python3 -c '
import re, sys
p, k, v = sys.argv[1], sys.argv[2], sys.argv[3]
txt = open(p).read()
pat = re.compile(rf"^{re.escape(k)}=.*$", re.M)
rep = f"{k}=\"{v}\""
txt = pat.sub(rep, txt, count=1) if pat.search(txt) else (txt.rstrip("\n") + "\n" + rep + "\n")
open(p, "w").write(txt)
' "$file" "$key" "$val"
}
[[ -n "$HOST_OVERRIDE" ]] && set_env_kv "HOST" "$HOST_OVERRIDE" "$ENGINE_HOME/config.env"
[[ -n "$PORT_OVERRIDE" ]] && set_env_kv "PORT" "$PORT_OVERRIDE" "$ENGINE_HOME/config.env"
[[ -n "$BACKEND_PORT_OVERRIDE" ]] && set_env_kv "BACKEND_PORT" "$BACKEND_PORT_OVERRIDE" "$ENGINE_HOME/config.env"

# Load effective config for plist rendering & OpenCode wiring
# shellcheck source=/dev/null
source "$ENGINE_HOME/config.env"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-18440}"
BACKEND_PORT="${BACKEND_PORT:-18441}"

# 5. Render LaunchAgent plist from portable template
echo "==> Rendering $PLIST (socket-activated on $HOST:$PORT)"
python3 -c '
import sys
tmpl = open(sys.argv[1]).read()
out = (tmpl
    .replace("__HOME__", sys.argv[2])
    .replace("__ENGINE_HOME__", sys.argv[3])
    .replace("__LOG_DIR__", sys.argv[4])
    .replace("__HOST__", sys.argv[5])
    .replace("__PORT__", sys.argv[6]))
open(sys.argv[7], "w").write(out)
' "$SCRIPT_DIR/com.qwen4.engine.plist.template" "$HOME" "$ENGINE_HOME" "$LOG_DIR" "$HOST" "$PORT" "$PLIST"
plutil -lint "$PLIST"

# Backwards-compat log symlink
touch "$LOG_DIR/server.log" "$LOG_DIR/proxy.log"
ln -sfn "$LOG_DIR/server.log" /tmp/qwen4_daemon.log

# 6. Safely reload launchd (abort if active slot is mid-turn unless --force)
if [[ "$FORCE" != "1" ]] && curl -sf --max-time 1 "http://127.0.0.1:$BACKEND_PORT/slots" 2>/dev/null | python3 -c 'import sys,json; sys.exit(0 if any(s.get("is_processing") for s in json.load(sys.stdin)) else 1)' 2>/dev/null; then
    echo "ERROR: llama-server slot is currently processing! Re-run when idle or pass --force." >&2
    exit 2
fi

launchctl bootout "gui/$UID_NUM/$LABEL" 2>/dev/null || true
for _ in $(seq 1 300); do
    launchctl print "gui/$UID_NUM/$LABEL" >/dev/null 2>&1 || break
    sleep 0.2
done
launchctl bootstrap "gui/$UID_NUM" "$PLIST"

# 7. Optional OpenCode baseURL wiring
if [[ "$WIRE_OPENCODE" == "1" ]]; then
    OC_CFG="$HOME/.config/opencode/opencode.jsonc"
    if [[ -f "$OC_CFG" ]]; then
        python3 -c '
import re, sys
p, url = sys.argv[1], sys.argv[2]
txt = open(p).read()
# Update baseURL strictly inside the "qwen4": { ... } provider block
m = re.search(r"(\"qwen4\"\s*:\s*\{.*?\"baseURL\"\s*:\s*\")([^\"]+)(\")", txt, re.S)
if not m:
    print("WARN: qwen4 provider block not found in", p)
    sys.exit(0)
new_txt = txt[:m.start(2)] + url + txt[m.end(2):]
open(p, "w").write(new_txt)
print(f"==> Updated {p} qwen4 baseURL -> {url}")
' "$OC_CFG" "http://$HOST:$PORT/v1"
    else
        echo "WARN: $OC_CFG not found; skipping --wire-opencode"
    fi
fi

echo "==> Done! Current status:"
"$BIN_INSTALL_DIR/qwen4-ctl" status
