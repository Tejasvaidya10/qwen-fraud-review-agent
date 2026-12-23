#!/bin/bash
# Serve a converted model with vLLM on this Mac only.
#   ./mac_serve.sh models/smoke-1-8bit
set -euo pipefail

MODEL_DIR=${1:?usage: mac_serve.sh MODEL_DIR [extra vllm options]}
shift

# "hermes" reads the <tool_call> format that Qwen3 writes.
# Whitespace is disabled in structured output because greedy decoding can
# otherwise loop on spaces (vllm-metal issue 494).
# Memory is tight on 16 GB: vllm-metal refused to start with a 2 GiB cache.
# 5,120 tokens fit the longest trace (4,096) plus a 512-token reply, and need
# 720 MiB of cache. Small prefill chunks keep prompt-logprob arrays small.
exec env HF_HUB_OFFLINE=1 vllm serve "$MODEL_DIR" \
  --served-model-name fraud-agent \
  --host 127.0.0.1 --port "${PORT:-8000}" \
  --max-model-len 5120 \
  --max-num-seqs 1 \
  --max-num-batched-tokens 512 \
  --kv-cache-memory-bytes 805306368 \
  --generation-config vllm \
  --enable-auto-tool-choice --tool-call-parser hermes \
  --structured-outputs-config '{"backend": "xgrammar", "disable_any_whitespace": true}' \
  "$@"
