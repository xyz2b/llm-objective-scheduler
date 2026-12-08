#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
EXTRAS=""
USE_VENV=1
BUILD_GO=1
VENV_DIR="$ROOT_DIR/.venv"

usage() {
  cat <<'EOF'
Usage: ./scripts/install.sh [options]

One-command installer for LLM Objective Scheduler:
  1. Creates (or reuses) .venv and installs the Python package + `llm-obj-ctl` CLI
  2. Builds `epp_plugins/bin/epp-objective` (when Go is available)
  3. Runs `llm-obj-ctl doctor` to verify the installation

Options:
  --all          Install optional Python extras (aiohttp, PyYAML, matplotlib)
  --no-venv      Install into the currently active Python environment instead of .venv
  --skip-go      Skip building the Go `epp-objective` gateway binary
  -h, --help     Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --all) EXTRAS="[all]"; shift ;;
    --no-venv) USE_VENV=0; shift ;;
    --skip-go) BUILD_GO=0; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage; exit 2 ;;
  esac
done

echo "==> Checking Python >= 3.12..."
PYTHON_BIN="${PYTHON_BIN:-$(command -v python3 || true)}"
if [[ -z "$PYTHON_BIN" ]]; then
  echo "[ERROR] python3 not found in PATH. Install Python >= 3.12 first." >&2
  exit 1
fi
"$PYTHON_BIN" -c 'import sys; assert sys.version_info >= (3, 12), f"Python >= 3.12 required, found {sys.version.split()[0]}"'

if [[ "$USE_VENV" -eq 1 ]]; then
  if [[ ! -x "$VENV_DIR/bin/python" ]]; then
    echo "==> Creating virtual environment at $VENV_DIR..."
    "$PYTHON_BIN" -m venv "$VENV_DIR"
  fi
  TARGET_PY="$VENV_DIR/bin/python"
  TARGET_CTL="$VENV_DIR/bin/llm-obj-ctl"
else
  TARGET_PY="$PYTHON_BIN"
  TARGET_CTL="llm-obj-ctl"
fi

echo "==> Installing llm-objective-scheduler${EXTRAS} using $TARGET_PY..."
"$TARGET_PY" -m pip install -e "${ROOT_DIR}${EXTRAS}"

if [[ "$BUILD_GO" -eq 1 ]]; then
  if command -v go >/dev/null 2>&1; then
    echo "==> Building epp-objective Go gateway binary..."
    mkdir -p "$ROOT_DIR/epp_plugins/bin"
    (cd "$ROOT_DIR/epp_plugins" && go build -o bin/epp-objective ./cmd/epp-objective)
    echo "    Built: $ROOT_DIR/epp_plugins/bin/epp-objective"
  else
    echo "==> Go compiler not found; skipping epp-objective build."
    echo "    Tip: Download the prebuilt Linux/amd64 tarball from GitHub Releases or install Go 1.24+."
  fi
fi

echo ""
"$TARGET_CTL" doctor

cat <<EOF

====================================================================
Installation complete!
EOF
if [[ "$USE_VENV" -eq 1 ]]; then
  echo "Activate the environment in new shells with:"
  echo "  source $VENV_DIR/bin/activate"
fi
cat <<'EOF'

Quick next steps:
  - List built-in calibrated GPU/model profiles:
      llm-obj-ctl profiles
  - Scenario A (Brand-new cluster):
      llm-obj-ctl init --mode greenfield --dir ./my-deploy \
        --profile cost_model/profiles/env_qwen3_32b_rtx_pro_6000.json --replicas 4
  - Scenario B (Already-running cluster, zero downtime):
      llm-obj-ctl init --mode brownfield --dir ./my-deploy \
        --replicas 4 --scope epp_routing_only
====================================================================
EOF
