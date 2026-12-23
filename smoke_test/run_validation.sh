#!/bin/bash
# Run the validation cases through the fine-tuned model and the plain one on this Mac.
#   bash smoke_test/run_validation.sh [run name, default main-1]
# Run it again after an interruption. Finished steps and cases are skipped.
set -euo pipefail

cd "$(dirname "$0")"
ROOT=$(cd .. && pwd)
export DOWNLOADS=${DOWNLOADS:-$HOME/Downloads}
export VENV=${VENV:-$HOME/.venv-vllm-metal}
export PORT=${PORT:-8000}
NAME=${1:-main-1}
RUN=models/$NAME
LOG=models/server.log
OUT=$ROOT/runs/validation-$NAME
CASES=$OUT/validation.jsonl
CASES_SHA=${CASES_SHA:-d9133bbba0a21f758380013fd067963882bd1d92d0eed2796d80eba81daddb4a}
DATASET=20261223
command -v caffeinate >/dev/null && caffeinate -i -w $$ & # keeps the Mac awake until this ends
mkdir -p models "$OUT"
sha() { shasum -a 256 "$1" | cut -d' ' -f1; }

echo "1/5 Finding the validation cases"
if [ ! -e "$CASES" ]; then
  for file in "$DOWNLOADS"/validation*.jsonl; do
    if [ -e "$file" ] && [ "$(sha "$file")" = "$CASES_SHA" ]; then
      cp "$file" "$CASES"
      break
    fi
  done
fi
if [ ! -e "$CASES" ] || [ "$(sha "$CASES")" != "$CASES_SHA" ]; then
  echo "STOPPED. The right validation.jsonl is not in $DOWNLOADS. Download it again."
  exit 1
fi

echo "2/5 Preparing the fine-tuned model"
if [ -e "$RUN-checked" ]; then
  echo "  already converted and checked"
else
  bash run_mac.sh "$NAME" # stops here if the converted model differs from the one on Colab
  touch "$RUN-checked"
fi

source "$VENV/bin/activate"
echo "3/5 Preparing the plain model"
if [ ! -e models/base-8bit/conversion.json ]; then
  read -r MODEL_ID COMMIT < <(python -c '
import json, sys
m = json.load(open(sys.argv[1]))
print(m["fingerprint"]["model_id"], m["model_commit"])' "$RUN/manifest.json")
  echo "  downloading $MODEL_ID, about 8 GB, at the version the fine-tuned model started from"
  hf download "$MODEL_ID" --revision "$COMMIT" --local-dir models/base
  rm -rf models/base-8bit # left by an interrupted conversion
  python mac_convert.py models/base models/base-8bit --bits 8 --base
fi

echo "4/5 Reviewing the cases"
AGENT=$ROOT/.venv-agent
[ -e "$AGENT/ready" ] || {
  rm -rf "$AGENT"
  python -m venv "$AGENT"
  "$AGENT/bin/python" -m pip install -q -r "$ROOT/agent/requirements.txt"
  touch "$AGENT/ready"
}
source ./serve_lib.sh

review() { # model folder, results folder, model version
  local folder=$OUT/$2 total count=0 batch status=0
  total=$(wc -l <"$CASES" | tr -d ' ')
  if [ -e "$folder/summary.json" ]; then
    echo "  $2: already done"
    return
  fi
  echo "  $2: starting the server (this can take a few minutes)"
  start_server "$1"
  mkdir -p "$folder"
  python "$ROOT/gate/measure_memory.py" "$server" --out "$folder/memory-$(date +%s).json" >/dev/null 2>&1 &
  (cd "$ROOT" && exec "$AGENT/bin/python" -m agent.batch "$CASES" "$folder" --model-version "$3" \
    --dataset-version "$DATASET" --server "http://127.0.0.1:$PORT") \
    >"$folder/summary.tmp" 2>>"$folder/log.jsonl" &
  batch=$!
  while kill -0 $batch 2>/dev/null; do
    [ ! -e "$folder/reviews.jsonl" ] || count=$(wc -l <"$folder/reviews.jsonl" | tr -d ' ')
    printf '\r  %s: %s of %s cases ' "$2" "$count" "$total"
    sleep "${POLL:-10}"
  done
  wait $batch || status=$?
  echo
  stop_server
  if [ "$status" != 0 ]; then
    tail -1 "$folder/log.jsonl"
    echo "STOPPED. Run the same command again to continue from the last finished case."
    exit 1
  fi
  mv "$folder/summary.tmp" "$folder/summary.json"
  cat "$folder/summary.json"
}
review "$RUN-8bit" tuned "$NAME-8bit"
review models/base-8bit prompted base-8bit

echo "5/5 Packing the results"
sleep 2 # the memory reading is saved just after the server stops
cp "$RUN/manifest.json" "$OUT/training_manifest.json"
cp models/check_results.json "$OUT/" 2>/dev/null || true
ZIP=$DOWNLOADS/validation-$NAME-results.zip
rm -f "$ZIP"
(cd "$OUT/.." && zip -qr "$ZIP" "validation-$NAME")
echo "DONE. The results are in $ZIP"
