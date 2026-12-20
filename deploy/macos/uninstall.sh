#!/usr/bin/env bash
set -euo pipefail

# Clean uninstaller for qwen4-engine macOS production deployment.
# Keeps isolated model clones intact unless --purge-models is explicitly passed.

ENGINE_HOME="${QWEN4_ENGINE_HOME:-$HOME/.local/share/qwen4-engine}"
BIN_INSTALL_DIR="${QWEN4_BIN_DIR:-$HOME/.local/bin}"
LOG_DIR="$HOME/Library/Logs/qwen4-engine"
LABEL="com.qwen4.engine"
PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"
UID_NUM="$(id -u)"

PURGE_MODELS=0
PURGE_LOGS=0

for arg in "$@"; do
    case "$arg" in
        --purge-models) PURGE_MODELS=1 ;;
        --purge-logs)   PURGE_LOGS=1 ;;
        -h|--help)
            echo "Usage: $(basename "$0") [--purge-models] [--purge-logs]"
            exit 0
            ;;
        *)
            echo "Unknown option: $arg" >&2
            exit 1
            ;;
    esac
done

echo "==> Unloading LaunchAgent $LABEL"
launchctl bootout "gui/$UID_NUM/$LABEL" 2>/dev/null || true
rm -f "$PLIST"

MODELS_TARGET=""
if [[ -L "$ENGINE_HOME/models" ]]; then
    MODELS_TARGET="$(readlink "$ENGINE_HOME/models")"
fi

echo "==> Removing runtime and CLI"
rm -f "$BIN_INSTALL_DIR/qwen4-ctl" /tmp/qwen4_daemon.log
rm -rf "$ENGINE_HOME"

if [[ "$PURGE_MODELS" == "1" && -n "$MODELS_TARGET" && -d "$MODELS_TARGET" ]]; then
    echo "==> Purging isolated models at $MODELS_TARGET"
    rm -rf "$MODELS_TARGET"
elif [[ -n "$MODELS_TARGET" ]]; then
    echo "==> Preserved isolated models at $MODELS_TARGET (pass --purge-models to remove)"
fi

if [[ "$PURGE_LOGS" == "1" ]]; then
    echo "==> Removing logs at $LOG_DIR"
    rm -rf "$LOG_DIR"
else
    echo "==> Preserved logs at $LOG_DIR (pass --purge-logs to remove)"
fi

echo "==> Uninstall complete."
