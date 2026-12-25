#!/bin/bash
# Run the validation cases through the fine-tuned model and the plain one on this Mac.
#   bash smoke_test/run_validation.sh [run name, default main-1] [label]
# After a change to the service or its settings, add a label to keep the earlier results.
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
TEST=validation-$NAME${2:+-$2}
OUT=$ROOT/runs/$TEST
CASES=$OUT/validation.jsonl
CASES_SHA=${CASES_SHA:-d9133bbba0a21f758380013fd067963882bd1d92d0eed2796d80eba81daddb4a}
DATASET=20261223
command -v caffeinate >/dev/null && caffeinate -i -w $$ & # keeps the Mac awake until this ends
mkdir -p models "$OUT"
source ./serve_lib.sh

echo "1/5 Finding the validation cases"
find_cases "$CASES" "$CASES_SHA"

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
prepare_agent
review "$RUN-8bit" tuned "$NAME-8bit" "$CASES"
review models/base-8bit prompted base-8bit "$CASES"

echo "5/5 Packing the results"
sleep 2 # the memory reading is saved just after the server stops
cp "$RUN/manifest.json" "$OUT/training_manifest.json"
cp models/check_results.json "$OUT/" 2>/dev/null || true
ZIP=$DOWNLOADS/$TEST-results.zip
rm -f "$ZIP"
(cd "$OUT/.." && zip -qr "$ZIP" "$TEST")
echo "DONE. The results are in $ZIP"
