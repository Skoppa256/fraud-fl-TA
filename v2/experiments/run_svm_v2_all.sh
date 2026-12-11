#!/usr/bin/env bash
# FedAvg-SVM v2, every stage in order (v2/PLAN-svm.md, "Launch conditions").
#
#   bash v2/experiments/run_svm_v2_all.sh full          # seeds 42, 123, 2024, 1-6
#   bash v2/experiments/run_svm_v2_all.sh add-seed 7    # later, once seed 7's cache is in place
#
# Preflight (refuses to start otherwise):
#   * v2/ and .gitignore are exactly the committed ones (git status clean);
#   * no Ray job (raylet) is running on the machine;
#   * experiments.verify_hashes prints 96 passed / 0 failures.
# Then it starts the orphaned-Ray-agent reaper (see start_reaper) for the whole run.
# Each run is killed after --run-timeout (runner default 1800 s) and recorded fail_timeout.
# Each stage logs to v2/results/svm/logs/<timestamp>_<stage>.log; the first stage
# that fails stops the script with its exit code. After the verify stage,
# verify_hashes must print 96 / 0 again. The diagnostics are NOT run here: they
# run once all 10 seeds are complete.
set -uo pipefail

cd "$(dirname "$0")/../.." || exit 2
PY="${PY:-$HOME/miniconda3/envs/fraud-fl-TA/bin/python}"
LOGDIR=v2/results/svm/logs
REF=(--v1-logs-root v2/results/svm/v1_ref --resume)
TS=$(date +%Y%m%d-%H%M%S)
mkdir -p "$LOGDIR"

die() { echo "ABORT: $*" >&2; exit 1; }

check_verify_hashes() {  # $1 = label
    local log="$LOGDIR/${TS}_verify_hashes_$1.log"
    "$PY" -W ignore -m experiments.verify_hashes >"$log" 2>&1
    local rc=$?
    tail -5 "$log"
    grep -qE 'child==cache checks passed : 96$' "$log" \
        && grep -qE 'failures +: 0$' "$log" \
        && grep -q '=== OK ===' "$log" && [ $rc -eq 0 ] \
        || die "verify_hashes ($1) did not print 96 passed / 0 failures — see $log"
}

preflight() {
    echo "=== preflight $(date '+%F %T') ==="
    [ -x "$PY" ] || die "python not found: $PY"
    local dirty
    dirty=$(git status --porcelain -- v2 .gitignore)
    [ -z "$dirty" ] || die "v2/ or .gitignore differs from HEAD:"$'\n'"$dirty"
    echo "HEAD $(git rev-parse HEAD) (v2/ clean)"
    if pgrep -x raylet >/dev/null || pgrep -x gcs_server >/dev/null; then
        die "a Ray job is running on this machine (raylet/gcs_server); none may run beside this"
    fi
    echo "no Ray job running"
    check_verify_hashes pre
    start_reaper
}

# The runner sets RAY_DASHBOARD_AGENT_CHECK_PARENT_INTERVAL_S=86400 (VM clock drift,
# see ~/launch_sweep_vm.sh). That leaves each run's dashboard agent behind when the
# run ends; 169 of them filled the VM's 20 GB memory cap on 2026-12-11 and made runs
# fail or hang. This is ~/launch_sweep_vm.sh's reaper: every 30 s it kills agents
# whose parent is gone (ppid 1), and once more when the wrapper exits.
REAPER=""
start_reaper() {
    (
        while true; do
            for p in $(pgrep -u "$USER" -f "ray/dashboard/agent.py"); do
                if [ "$(ps -o ppid= -p "$p" 2>/dev/null | tr -d " ")" = 1 ]; then
                    kill "$p" 2>/dev/null && echo "[reaper] $(date '+%F %T') killed orphaned Ray agent $p"
                fi
            done
            sleep 30
        done
    ) >> "$LOGDIR/${TS}_reaper.log" 2>&1 &
    REAPER=$!
    echo "reaper pid $REAPER (log $LOGDIR/${TS}_reaper.log)"
}
reap_now() {
    [ -n "$REAPER" ] && kill "$REAPER" 2>/dev/null
    sleep 5
    for p in $(pgrep -u "$USER" -f "ray/dashboard/agent.py"); do
        [ "$(ps -o ppid= -p "$p" 2>/dev/null | tr -d " ")" = 1 ] && kill "$p" 2>/dev/null
    done
}
trap reap_now EXIT

stage() {  # $1 = log name, rest = runner args
    local name=$1; shift
    local log="$LOGDIR/${TS}_${name}.log"
    echo ">>> $name  ($(date '+%F %T'))  log: $log"
    "$PY" -u -W ignore -m v2.experiments.run_svm_v2 "$@" "${REF[@]}" >"$log" 2>&1
    local rc=$?
    grep -E '^=== |^\[select\]|^\[repeat\]|^--- |passed|failures' "$log" | tail -25
    [ $rc -eq 0 ] || { echo "STAGE $name FAILED (exit $rc) — see $log" >&2; exit $rc; }
}

print_selection() {
    echo "=== selected (eta0, decay) per cell ==="
    column -s, -t < v2/results/svm/svm_v2_selection.csv
}

case "${1:-}" in
    full)
        preflight
        stage a        --stage a        --seeds 42,123,2024,1,2,3,4,5,6
        stage grid     --stage grid
        stage extend   --stage extend
        stage select   --stage select
        print_selection
        stage main     --stage main     --seeds 123,2024,1,2,3,4,5,6
        stage ablation --stage ablation
        stage repeat   --stage repeat
        stage verify   --stage verify
        check_verify_hashes post
        ;;
    add-seed)
        seed="${2:?usage: add-seed <seed>}"
        [ "$seed" != 42 ] || die "seed 42 is the tuning seed; it runs in 'full'"
        [ -f v2/results/svm/svm_v2_selection.csv ] || die "no selection yet; run 'full' first"
        preflight
        stage "a_seed$seed"    --stage a    --seeds "$seed"
        stage "main_seed$seed" --stage main --seeds "$seed"
        stage verify           --stage verify
        check_verify_hashes post
        ;;
    *)
        echo "usage: $0 full | add-seed <seed>" >&2; exit 2 ;;
esac
echo "=== done $(date '+%F %T') ==="
