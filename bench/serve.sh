#!/usr/bin/env bash
set -euo pipefail
lab=${LLM_LAB_DIR:-${VLLM_LAB:-/opt/vllm-lab}}
case "${1:-}" in
  qwen3.5-4b) weights=${QWEN35_PATH:-$lab/models/Qwen3.5-4B}; parser=qwen3_coder ;;
  qwen3-32b) weights=${QWEN3_PATH:-$lab/models/Qwen3-32B}; parser=hermes ;;
  *) echo '用法：serve.sh qwen3.5-4b|qwen3-32b' >&2; exit 2 ;;
esac
export HF_HUB_OFFLINE=1 VLLM_CACHE_ROOT="$lab/cache/vllm" TRITON_CACHE_DIR="$lab/cache/triton"
export XDG_CACHE_HOME="$lab/cache" FLASHINFER_WORKSPACE_BASE="$lab/cache"
export PATH="$lab/.venv/bin:$PATH"
exec "$lab/.venv/bin/vllm" serve "$weights" --host 127.0.0.1 --port "${VLLM_PORT:-8000}" \
  --served-model-name "$1" --max-model-len 32768 --enable-auto-tool-choice --tool-call-parser "$parser" \
  --reasoning-parser qwen3 --default-chat-template-kwargs '{"enable_thinking":false}'
