#!/bin/bash
# Run the validation cases through the fine-tuned model and the plain one on this Mac.
#   bash smoke_test/run_validation.sh [run name, default main-1] [label]
# After a change to the service or its settings, add a label to keep the earlier results.
# Put TUNED_ONLY=1 in front to skip the plain model, which halves the time.
# Put WITHOUT_FACTS=1 in front to also run the plain model without the facts from code.
# Put LOOKUPS="fill_gaps account_first" in front, with a label, to test the service fetching
# records the model did not ask for. This is a diagnostic, and the service does not do it.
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
CASES_SHA=${CASES_SHA:-9dabf53952b4d7c5079005a44f43554fb6d9b23a9ee2ef9c9840e845f9e1a2c7}
DATASET=20261226
command -v caffeinate >/dev/null && caffeinate -i -w $$ & # keeps the Mac awake until this ends
mkdir -p models "$OUT"
source ./serve_lib.sh
ZIP=$DOWNLOADS/$TEST-results.zip
pack() {
  cp "$RUN/manifest.json" "$OUT/training_manifest.json"
  cp models/check_results.json "$OUT/" 2>/dev/null || true
  rm -f "$ZIP"
  (cd "$OUT/.." && zip -qr "$ZIP" "$TEST")
}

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
# What is run, so that the results can be reproduced. A change on the way stops the run.
commit=$(git -C "$ROOT" rev-parse HEAD 2>/dev/null || echo unknown)
[ -z "$(git -C "$ROOT" status --porcelain --untracked-files=no 2>/dev/null)" ] || {
  echo "STOPPED. Some project files were changed on this Mac. See them with: git status"
  exit 1
}
[ -e "$OUT/code_commit" ] || echo "$commit" >"$OUT/code_commit"
[ "$(cat "$OUT/code_commit")" = "$commit" ] || {
  echo "STOPPED. This run began with commit $(cat "$OUT/code_commit"), but the code is now at $commit."
  exit 1
}
python describe_model.py "$RUN-8bit" models/base-8bit --out "$OUT/models.json" || {
  echo "STOPPED. A model differs from the one this run began with."
  exit 1
}
prepare_agent
"$AGENT/bin/python" -m pip freeze >"$OUT/agent_packages.txt" 2>/dev/null || true
BATCH_OPTIONS=--all-notes
if [ -n "${LOOKUPS:-}" ]; then
  # Diagnostic only. Both models, each with the service fetching records in the ways listed.
  for way in $LOOKUPS; do
    BATCH_OPTIONS="--all-notes --lookups $way"
    review "$RUN-8bit" "tuned-$way" "$NAME-8bit" "$CASES"
  done
  sleep 2
  pack
  echo "  The fine-tuned model's results are ready in $ZIP. The plain model is next."
  for way in $LOOKUPS; do
    BATCH_OPTIONS="--all-notes --lookups $way"
    review models/base-8bit "prompted-$way" base-8bit "$CASES"
  done
else
  review "$RUN-8bit" tuned "$NAME-8bit" "$CASES"
  [ -n "${TUNED_ONLY:-}" ] || review models/base-8bit prompted base-8bit "$CASES"
  if [ -n "${WITHOUT_FACTS:-}" ]; then
    # The same model and service without the facts from code, which shows what those facts add.
    BATCH_OPTIONS="--all-notes --without-record-facts"
    review models/base-8bit prompted-without-facts base-8bit "$CASES"
  fi
fi

echo "5/5 Packing the results"
sleep 2 # the memory reading is saved just after the server stops
pack
echo "DONE. The results are in $ZIP"
