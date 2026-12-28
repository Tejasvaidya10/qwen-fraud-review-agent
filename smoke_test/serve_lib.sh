# Start the model server and wait for it, and review case files with it. Sourced by the
# run_ scripts from inside smoke_test/. Sets $server to the process ID and writes to $LOG.
server=""
trap 'kill $server 2>/dev/null || true' EXIT

try_server() {
  ./mac_serve.sh "$1" >"$LOG" 2>&1 &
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
stop_server() {
  kill $server 2>/dev/null || true
  wait $server 2>/dev/null || true
  server=""
}
start_server() { # model folder
  if curl -s -o /dev/null "http://127.0.0.1:$PORT/health"; then
    echo "STOPPED. Something is already using port $PORT."
    exit 1
  fi
  echo "  free memory before starting: $(free_gb) GB"
  if ! try_server "$1"; then
    local started=0
    # vllm-metal refuses to start if macOS moves any memory aside during its
    # startup test, even when the cache fits. Its documented switch skips the test.
    if grep -aq "KV commit probe: the machine paged" "$LOG"; then
      echo "  memory is tight, so starting once more without the startup memory test"
      cp "$LOG" models/server-first-try.log
      stop_server
      export VLLM_METAL_KV_COMMIT_PROBE=0
      try_server "$1" && started=1
    fi
    if [ "$started" = 0 ]; then
      grep -aE "Error: |Error\b.*:" "$LOG" | tail -3 | cut -c1-400 || true
      echo "Apps using the most memory:"
      ps -axo rss=,comm= 2>/dev/null | sort -rn | head -6 | awk '{m=$1; $1=""; printf "  %.1f GB %s\n", m/1048576, $0}' || true
      echo "STOPPED. The server did not start. Full log: smoke_test/$LOG"
      exit 1
    fi
  fi
  echo "  free memory with the model loaded: $(free_gb) GB"
  grep -a -m1 "Metal memory" "$LOG" || echo "WARNING: the log does not mention Metal"
}

sha() { shasum -a 256 "$1" | cut -d' ' -f1; }
find_cases() { # where the case file should be, its SHA-256. Copies it from Downloads.
  local name file
  name=$(basename "$1" .jsonl)
  if [ ! -e "$1" ]; then
    for file in "$DOWNLOADS/$name"*.jsonl; do
      if [ -e "$file" ] && [ "$(sha "$file")" = "$2" ]; then
        cp "$file" "$1"
        break
      fi
    done
  fi
  if [ ! -e "$1" ] || [ "$(sha "$1")" != "$2" ]; then
    echo "STOPPED. The right $name.jsonl is not in $DOWNLOADS. Download it again."
    exit 1
  fi
}

prepare_agent() {
  AGENT=$ROOT/.venv-agent
  [ -e "$AGENT/ready" ] || {
    rm -rf "$AGENT"
    python -m venv "$AGENT"
    "$AGENT/bin/python" -m pip install -q -r "$ROOT/agent/requirements.txt"
    touch "$AGENT/ready"
  }
}
review() { # model folder, results folder, model version, case file
  local folder=$OUT/$2 total count=0 batch status=0
  total=$(wc -l <"$4" | tr -d ' ')
  if [ -e "$folder/summary.json" ]; then
    echo "  $2: already done"
    return
  fi
  echo "  $2: starting the server (this can take a few minutes)"
  start_server "$1"
  mkdir -p "$folder"
  python "$ROOT/gate/measure_memory.py" "$server" --out "$folder/memory-$(date +%s).json" >/dev/null 2>&1 &
  (cd "$ROOT" && exec "$AGENT/bin/python" -m agent.batch "$4" "$folder" --model-version "$3" \
    --dataset-version "$DATASET" --server "http://127.0.0.1:$PORT" ${BATCH_OPTIONS:-}) \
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
