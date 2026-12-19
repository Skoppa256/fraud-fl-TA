#!/usr/bin/env bash
# RQ3 background-redraw null (experiments/rq3_bg_null.py), unattended, on the VM:
#   systemd-run --user --scope -q -p OOMPolicy=continue \
#     tmux new-session -d -s TA_Deo 'bash experiments/run_rq3_bg_null.sh'
# (OOMPolicy=continue: if the kernel kills the Python process, the watcher survives.)
# Resumable: every finished draw is a file, so the same command continues a stopped run.
# The watcher below restarts a run that crashed, or whose log has been silent for 3 h, up
# to 8 times, and waits while the machine has less than 5 GB of free memory (it is shared).
# State for a human: results/rq3_bg_null/STATUS.txt; log: results/rq3_bg_null/run.log.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-$HOME/miniconda3/envs/fraud-fl-TA/bin/python}
OUT=${OUT:-$PWD/results/rq3_bg_null}
ARGS=(--out "$OUT" ${CELLS:+--cells "$CELLS"})
export PYTHONPATH="${VENDOR:-$HOME/rq3_vendor}" OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
export MKL_NUM_THREADS=$OMP_NUM_THREADS OPENBLAS_NUM_THREADS=$OMP_NUM_THREADS  # as the earlier RQ3 runs
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
mkdir -p "$OUT"; LOG=$OUT/run.log; SILENT_MAX=10800

say() { echo "[watch] $(date '+%F %T') $*" | tee -a "$LOG"; }
status() {
  { echo "$1"; date '+%F %T'; echo "draws done: $(find "$OUT/parts" -mindepth 2 -name '*.json' 2>/dev/null | wc -l)"
    grep -h 'KERNEL PLAN' "$LOG" | tail -1; uptime; free -g | sed -n 2p
    echo "--- last log lines"; tail -5 "$LOG"; } > "$OUT/STATUS.txt.tmp"
  mv "$OUT/STATUS.txt.tmp" "$OUT/STATUS.txt"
}
die() { say "FAILED: $*"; status "FAILED: $*"; exit 1; }

exec 9> "$OUT/.lock"; flock -n 9 || { echo "already running on $OUT"; exit 1; }
"$PY" -c 'import pyarrow' || die "pyarrow missing: pip install --no-deps --target ~/rq3_vendor pyarrow"
nvidia-smi >> "$LOG" 2>&1 || /usr/lib/wsl/lib/nvidia-smi >> "$LOG" 2>&1 || say "no nvidia-smi"
free -g >> "$LOG"
[ -f "$OUT/sha256_before.json" ] || "$PY" experiments/rq3_bg_null.py hash-before "${ARGS[@]}" >> "$LOG" 2>&1 \
  || die "hash-before"

rc=1
for attempt in 1 2 3 4 5 6 7 8; do
  while [ "$(free -m | awk '/^Mem/{print $7}')" -lt 5000 ]; do status "WAITING for memory"; sleep 300; done
  say "attempt $attempt"
  nice -n 5 "$PY" experiments/rq3_bg_null.py run "${ARGS[@]}" >> "$LOG" 2>&1 9>&- &
  pid=$!
  while kill -0 $pid 2>/dev/null; do
    status "RUNNING (attempt $attempt, pid $pid)"
    if [ $(( $(date +%s) - $(stat -c %Y "$LOG") )) -gt $SILENT_MAX ]; then
      say "log silent for ${SILENT_MAX}s: killing $pid"; kill $pid; sleep 20; kill -9 $pid 2>/dev/null
    fi
    for _ in $(seq 12); do kill -0 $pid 2>/dev/null || break; sleep 5; done
  done
  wait $pid; rc=$?
  say "run exited with $rc"
  # 0 = all cells measured, 3 = some cells dropped by the gate (reported, not retried)
  { [ $rc -eq 0 ] || [ $rc -eq 3 ]; } && break
  sleep 60
done
{ [ $rc -eq 0 ] || [ $rc -eq 3 ]; } || die "run still exits with $rc after 8 attempts"
status "WRITING REPORT"
"$PY" experiments/rq3_bg_null.py report "${ARGS[@]}" >> "$LOG" 2>&1 || die "report"
"$PY" experiments/rq3_bg_null.py hash-after "${ARGS[@]}" >> "$LOG" 2>&1 || die "freeze check: files changed"
say "DONE (run exit code $rc; 3 = cells dropped by the gate)"
status "DONE (run exit code $rc; 3 = cells dropped by the gate)"
