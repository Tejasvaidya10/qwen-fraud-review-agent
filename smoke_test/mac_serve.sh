#!/bin/bash
# Serve a converted model with vLLM on this Mac only.
#   ./mac_serve.sh models/smoke-1-8bit
set -euo pipefail

MODEL_DIR=${1:?usage: mac_serve.sh MODEL_DIR [extra vllm options]}
shift

# "hermes" reads the <tool_call> format that Qwen3 writes.
# Whitespace is disabled in structured output because greedy decoding can
# otherwise loop on spaces (vllm-metal issue 494).
# 2 GiB of KV cache holds one full 8192-token case and leaves room for the
# model and other apps in 16 GB.
exec env HF_HUB_OFFLINE=1 vllm serve "$MODEL_DIR" \
  --served-model-name fraud-agent \
  --host 127.0.0.1 --port "${PORT:-8000}" \
  --max-model-len 8192 \
  --max-num-seqs 1 \
  --kv-cache-memory-bytes 2147483648 \
  --generation-config vllm \
  --enable-auto-tool-choice --tool-call-parser hermes \
  --structured-outputs-config '{"backend": "xgrammar", "disable_any_whitespace": true}' \
  "$@"
