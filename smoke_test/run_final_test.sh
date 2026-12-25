#!/bin/bash
# Run the final test once, with the frozen model and the plain one, on this Mac.
#   bash smoke_test/run_final_test.sh RUN_NAME
# Needs holdout.jsonl and challenge.jsonl in Downloads, and a finished run_validation.sh.
# Run it again after an interruption. Finished cases are never run a second time.
set -euo pipefail

cd "$(dirname "$0")"
ROOT=$(cd .. && pwd)
export DOWNLOADS=${DOWNLOADS:-$HOME/Downloads}
export VENV=${VENV:-$HOME/.venv-vllm-metal}
export PORT=${PORT:-8000}
NAME=${1:?usage: run_final_test.sh RUN_NAME}
RUN=models/$NAME
LOG=models/server.log
OUT=$ROOT/runs/final-$NAME
HOLDOUT_SHA=${HOLDOUT_SHA:-df29016c42766585561afd091196331bf9ae4f2eaec29e907a138908024e6422}
CHALLENGE_SHA=${CHALLENGE_SHA:-81e08b212d5d4df87971c231e640bdb615621ed29ec342900a87685ba7fa1196}
DATASET=20261223
command -v caffeinate >/dev/null && caffeinate -i -w $$ & # keeps the Mac awake until this ends
source ./serve_lib.sh

echo "1/4 Checking that everything is frozen"
stop() {
  echo "STOPPED. $1"
  exit 1
}
grep -Eq '"thresholds_status": *"final"' "$ROOT/gate/config.json" ||
  stop "The release limits in gate/config.json are not final. Set them before the final test."
[ -z "$(git -C "$ROOT" status --porcelain --untracked-files=no)" ] ||
  stop "Some project files were changed on this Mac. See them with: git status"
[ -e "$RUN-checked" ] && [ -e "$RUN-8bit/conversion.json" ] && [ -e models/base-8bit/conversion.json ] ||
  stop "Run this first: bash smoke_test/run_validation.sh $NAME"
commit=$(git -C "$ROOT" rev-parse HEAD)
mkdir -p "$OUT"
[ -e "$OUT/code_commit" ] || echo "$commit" >"$OUT/code_commit"
[ "$(cat "$OUT/code_commit")" = "$commit" ] ||
  stop "The code changed since this test began. Go back with: git checkout $(cat "$OUT/code_commit")"
find_cases "$OUT/holdout.jsonl" "$HOLDOUT_SHA"
find_cases "$OUT/challenge.jsonl" "$CHALLENGE_SHA"

source "$VENV/bin/activate"
echo "2/4 Recording which models are tested"
python describe_model.py "$RUN-8bit" models/base-8bit --out "$OUT/models.json" ||
  stop "A model differs from the one this test began with."

echo "3/4 Reviewing the cases"
prepare_agent
review "$RUN-8bit" tuned-holdout "$NAME-8bit" "$OUT/holdout.jsonl"
review "$RUN-8bit" tuned-challenge "$NAME-8bit" "$OUT/challenge.jsonl"
review models/base-8bit prompted-holdout base-8bit "$OUT/holdout.jsonl"
review models/base-8bit prompted-challenge base-8bit "$OUT/challenge.jsonl"

echo "4/4 Packing the results"
sleep 2 # the memory reading is saved just after the server stops
cp "$RUN/manifest.json" "$OUT/training_manifest.json"
ZIP=$DOWNLOADS/final-$NAME-results.zip
rm -f "$ZIP"
(cd "$OUT/.." && zip -qr "$ZIP" "final-$NAME")
echo "DONE. The results are in $ZIP"
