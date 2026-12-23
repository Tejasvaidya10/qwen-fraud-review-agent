#!/bin/bash
# Collect a run from Downloads, convert it, serve it and compare it with Colab.
#   bash smoke_test/run_mac.sh [run name, default smoke-1]
set -euo pipefail

cd "$(dirname "$0")"
DOWNLOADS=${DOWNLOADS:-$HOME/Downloads}
RUN=models/${1:-smoke-1}
MLX=$RUN-8bit
LOG=models/server.log
export PORT=${PORT:-8000}
source "${VENV:-$HOME/.venv-vllm-metal}/bin/activate"
mkdir -p "$RUN/merged"
exec > >(tee models/run.log) 2>&1

echo "1/4 Collecting the download"
if [ ! -e "$RUN/merged/MERGE_COMPLETE" ]; then
  find "$DOWNLOADS" -maxdepth 1 -name '*.zip' -mmin -2880 -print0 | while IFS= read -r -d '' zip; do
    names=$(unzip -Z1 "$zip" 2>/dev/null || true)
    if grep -qE '(^|/)(reference\.jsonl|MERGE_COMPLETE|tokenizer\.json|tokenizer_config\.json|chat_template\.jinja|model\.safetensors)$' <<<"$names"; then
      echo "  using $(basename "$zip")"
      unzip -qo "$zip" -d models/unzipped
    fi
  done
  if [ -d models/unzipped ]; then
    for name in reference.jsonl contract.json manifest.json; do
      find models/unzipped -name "$name" -exec mv -f {} "$RUN/" \;
    done
    for name in config.json generation_config.json chat_template.jinja tokenizer.json \
      tokenizer_config.json model.safetensors; do
      find models/unzipped -name "$name" -not -path '*/adapter/*' \
        -not -path '*/checkpoints/*' -exec mv -f {} "$RUN/merged/" \;
    done
    rm -rf models/unzipped
  fi
  # Some browsers unzip downloads, so also look for loose files and folders.
  take() { # name, target folder
    [ -e "$2/$1" ] && return 0
    local found
    found=$(find "$DOWNLOADS" -maxdepth 5 -type f -path "$3" -mmin -2880 2>/dev/null | head -1)
    [ -z "$found" ] && return 0
    echo "  using ${found#"$DOWNLOADS"/}"
    mv "$found" "$2/$1"
  }
  # Only look where Drive puts things, so unrelated files with common names stay put.
  for name in reference.jsonl contract.json manifest.json; do
    take "$name" "$RUN" "$DOWNLOADS/$name"
    take "$name" "$RUN" "*/$(basename "$RUN")*/$name"
    take "$name" "$RUN" "*/drive-download*/$name"
  done
  for name in config.json generation_config.json chat_template.jinja tokenizer.json \
    tokenizer_config.json; do
    take "$name" "$RUN/merged" "*/merged*/$name"
    take "$name" "$RUN/merged" "$DOWNLOADS/$name"
  done
  take model.safetensors "$RUN/merged" "*/model*.safetensors"
fi
missing=""
for file in reference.jsonl contract.json manifest.json merged/config.json merged/tokenizer.json \
  merged/tokenizer_config.json merged/chat_template.jinja \
  merged/model.safetensors; do
  [ -e "$RUN/$file" ] || missing="$missing $file"
done
if [ -n "$missing" ]; then
  echo "Newest items in $DOWNLOADS:"
  ls -lhtT "$DOWNLOADS" 2>/dev/null | head -12 || true
  if find "$DOWNLOADS" -maxdepth 3 \( -name '*.crdownload' -o -name '*.download' -o -name '*.part' \) | grep -q .; then
    echo "A download is still running. Wait for it to finish, then run this again."
  fi
  echo "STOPPED. Not found:$missing"
  exit 1
fi
# Every run's files have the same names, so an older download could be picked up instead.
python - "$RUN" <<'PY'
import json, os, sys
folder = sys.argv[1]
wanted = os.path.basename(folder)
with open(os.path.join(folder, "manifest.json")) as f:
    found = json.load(f).get("fingerprint", {}).get("run_name")
if found != wanted:
    sys.exit(f"STOPPED. These files are from run {found}, not {wanted}. Delete smoke_test/{folder}, "
             "move the other run's downloads out of Downloads, and run this again.")
PY
python - "$RUN/merged/model.safetensors" <<'PY'
import json, os, struct, sys
path = sys.argv[1]
with open(path, "rb") as f:
    size = struct.unpack("<Q", f.read(8))[0]
    header = json.loads(f.read(size))
end = max(v["data_offsets"][1] for k, v in header.items() if k != "__metadata__")
if os.path.getsize(path) != 8 + size + end:
    sys.exit("STOPPED. model.safetensors is incomplete. Download it again.")
print("  model file is complete")
PY

# The size check above proves the merge finished, and Drive can skip empty files.
touch "$RUN/merged/MERGE_COMPLETE"

echo "2/4 Converting to MLX"
if [ ! -e "$MLX/conversion.json" ]; then
  rm -rf "$MLX" # left by an interrupted conversion
  python mac_convert.py "$RUN/merged" "$MLX" --bits 8
fi

echo "3/4 Starting the server (this can take a few minutes)"
if curl -s -o /dev/null "http://127.0.0.1:$PORT/health"; then
  echo "STOPPED. Something is already using port $PORT."
  exit 1
fi
server=""
trap 'kill $server 2>/dev/null || true' EXIT
start_server() {
  ./mac_serve.sh "$MLX" >"$LOG" 2>&1 &
  server=$!
  for _ in $(seq 150); do
    curl -sf -o /dev/null "http://127.0.0.1:$PORT/health" && return 0
    kill -0 $server 2>/dev/null || return 1
    sleep 4
  done
  return 1
}
free_gb() {
  python -c 'import psutil; print(round(psutil.virtual_memory().available / 1e9, 1))' 2>/dev/null || echo "?"
}
echo "  free memory before starting: $(free_gb) GB"
if ! start_server; then
  # vllm-metal refuses to start if macOS moves any memory aside during its
  # startup test, even when the cache fits. Its documented switch skips the test.
  if grep -q "KV commit probe: the machine paged" "$LOG"; then
    echo "  memory is tight, so starting once more without the startup memory test"
    cp "$LOG" models/server-first-try.log
    kill $server 2>/dev/null || true
    wait $server 2>/dev/null || true
    export VLLM_METAL_KV_COMMIT_PROBE=0
    started=0
    start_server && started=1
  else
    started=0
  fi
  if [ "$started" = 0 ]; then
    grep -E "Error: |Error\b.*:" "$LOG" | tail -3 | cut -c1-400 || true
    echo "Apps using the most memory:"
    ps -axo rss=,comm= 2>/dev/null | sort -rn | head -6 | awk '{m=$1; $1=""; printf "  %.1f GB %s\n", m/1048576, $0}' || true
    echo "STOPPED. The server did not start. Full log: smoke_test/$LOG"
    exit 1
  fi
fi
echo "  free memory with the model loaded: $(free_gb) GB"
grep -m1 "Metal memory" "$LOG" || echo "WARNING: the log does not mention Metal"

echo "4/4 Checking against Colab"
python mac_check.py "$RUN/reference.jsonl" "$RUN/contract.json" \
  --server "http://127.0.0.1:$PORT" --output models/check_results.json
