"""Thin runner for the v2 FedAvg-SVM re-runs (v2/PLAN-svm.md, Option B).

Every run is one subprocess of ``v2.models.fedavg_svm_v2.run``, with the same
argv and environment ``experiments/run_sweep.py`` gives a v1 SVM cell, plus the
v2 flags. Outputs go only to ``v2/results/svm/<mode-dir>/seed<N>/``; the runner
asserts that before launching, and the child asserts it again.

Stages (``--stage``)
--------------------
probe     PaySim IID no-SMOTE, seed 42: one A-mode run and one Option-B run
          (eta0 1e-2, decay 0.1), for the averaged-SGD overhead.
a         optimizer v1 (unchanged v1 training), every FL cell. These are the
          "old" side of every comparison, with weight traces, and each is checked
          bit for bit against the v1 record (``--v1-logs-root``).
grid      seed 42 only: the 12-point grid, eta0 in {1e-4,1e-3,1e-2,1e-1} x
          decay in {0,0.1,0.5}, every FL cell.
extend    seed 42 only: for a cell whose winner sits on a grid edge, one more step
          in that direction (eta0 x10 or /10; decay 0.5 -> 2.5; decay 0 is a
          boundary and is not extended). Once only: a winner on an edge of the
          extended grid is used as found and flagged by ``select``.
select    seed 42 only: writes the chosen (eta0, decay) per cell to
          ``v2/results/svm/svm_v2_selection.csv``. Winner = highest last-round val
          AUPRC; ties -> smaller eta0, then smaller decay. Refuses while any grid
          or due extension point is missing or failed.
main      seeds other than 42: the selected point per cell.
ablation  seed 42: modes b and bc per cell (bcd = the selected grid run).
repeat    seed 42: PaySim IID no-SMOTE and BAF Non-IID SMOTE again at the selected
          point; their traces must equal the grid runs' byte for byte.
verify    ``experiments.verify_hashes.verify`` over every v2 seed tree present.

Every run is checked after it ends:
* sidecar present (it is written last, so it marks completion);
* data_hash / partition_hash == the v1 summary row of the same cell and seed;
* mode A only: the v1-schema summary (minus name/time columns) and every
  per-round CSV row equal v1's exactly.
A failed check marks the run failed in the master CSV and the runner exits
non-zero at the end. Nothing is retried or skipped silently.

Example (VM, repo root)::

    $PY -m v2.experiments.run_svm_v2 --stage probe --v1-logs-root v2/results/svm/v1_ref
"""

from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from evaluation.results_paths import RESULTS_ROOT_ENV  # noqa: E402
from evaluation.results_writer import build_run_name  # noqa: E402
from experiments import resources  # noqa: E402
from v2.experiments.v2_paths import (  # noqa: E402
    REPO_ROOT, SVM_RESULTS, assert_under_v2, require_cache,
)

VERSION = "v2"
DATASETS = ("paysim", "creditcard", "baf")
CONDITIONS = ("iid", "noniid")
ARMS = ("smote", "no-smote")
ALPHA = 0.5
NUM_CLIENTS = 5
SAMPLING_STRATEGY = 0.01  # = experiments/run_sweep.py SAMPLING_STRATEGY
ALL_SEEDS = (42, 123, 2024, 1, 2, 3, 4, 5, 6, 7)
TUNING_SEED = 42

ETA0_GRID = (1e-4, 1e-3, 1e-2, 1e-1)
DECAY_GRID = (0.0, 0.1, 0.5)
ETA0_EXT = {1e-4: 1e-5, 1e-1: 1.0}   # one step beyond each eta0 edge (x10 spacing)
DECAY_EXT = {0.5: 2.5}               # one step beyond the upper decay edge (x5 spacing)
PROBE_POINT = (1e-2, 0.1)
REPEAT_CELLS = (("paysim", "iid", "no-smote"), ("baf", "noniid", "smote"))

MASTER = SVM_RESULTS / "svm_v2_master.csv"
SELECTION = SVM_RESULTS / "svm_v2_selection.csv"
MASTER_COLUMNS = (
    "version", "stage", "mode_dir", "optimizer", "eta0", "decay", "dataset",
    "condition", "arm", "seed", "status", "exit_code", "wall_seconds",
    "mean_client_fit_seconds", "hash_ok", "identity_ok", "best_round",
    "val_auprc_last", "test_auprc_last", "val_auprc_best", "test_auprc_best",
    "data_hash", "partition_hash", "git_head", "v2_code_clean", "note", "log",
)
# v1-schema columns that legitimately differ between v1 and an A-mode v2 run.
_IDENTITY_SKIP = {"model", "timestamp", "duration_seconds", "run_name"}


def _g(x: float) -> str:
    return f"{x:g}"


@dataclass
class Run:
    stage: str
    mode_dir: str
    dataset: str
    condition: str
    arm: str
    seed: int
    optimizer: str
    eta0: Optional[float] = None
    decay: Optional[float] = None
    notes: List[str] = field(default_factory=list)

    @property
    def scheme(self) -> str:
        return "iid" if self.condition == "iid" else "dirichlet"

    @property
    def alpha(self) -> Optional[float]:
        return ALPHA if self.condition == "noniid" else None

    @property
    def oversampling(self) -> str:
        return "smote" if self.arm == "smote" else "none"

    @property
    def root(self) -> Path:
        return SVM_RESULTS / self.mode_dir / f"seed{self.seed}"

    @property
    def run_name(self) -> str:
        return build_run_name("svm_v2", self.scheme, self.alpha, self.oversampling, self.seed)

    @property
    def sidecar(self) -> Path:
        return self.root / "v2" / self.dataset / f"{self.run_name}_v2.csv"

    @property
    def trace(self) -> Path:
        return self.root / "v2" / self.dataset / f"{self.run_name}_trace.csv"

    @property
    def summary(self) -> Path:
        return self.root / "logs" / self.dataset / "svm_v2" / f"{self.run_name}.csv"

    @property
    def rounds(self) -> Path:
        return self.summary.with_name(f"{self.run_name}_rounds.csv")

    @property
    def log(self) -> Path:
        # Per dataset: run_name carries no dataset, so a flat run_logs/ let PaySim,
        # ULB and BAF runs of one grid point and seed overwrite each other's log
        # (found 2026-12-11; results were never affected, they sit per dataset).
        return self.root / "run_logs" / self.dataset / f"{self.run_name}.log"

    @property
    def cell(self) -> Tuple[str, str, str]:
        return (self.dataset, self.condition, self.arm)

    def label(self) -> str:
        pt = f" eta0={_g(self.eta0)} decay={_g(self.decay)}" if self.optimizer == "bcd" else ""
        return f"[{self.stage}] {self.dataset}/{self.condition}/{self.arm} s{self.seed} {self.optimizer}{pt}"


# --------------------------------------------------------------------------- #
# Cells
# --------------------------------------------------------------------------- #
def fl_cells(seed: int, datasets: Sequence[str]) -> List[Tuple[str, str, str]]:
    """The FL SVM cells of one seed, minus SMOTE no-ops (run_sweep's own rule)."""
    from experiments.run_sweep import RunSpec, smote_status

    out = []
    for ds in datasets:
        for cond in CONDITIONS:
            require_cache(ds, seed, cond, ALPHA if cond == "noniid" else None, NUM_CLIENTS)
            for arm in ARMS:
                if arm == "smote":
                    inop, _ = smote_status(RunSpec(ds, "svm", "smote", cond, seed,
                                                   ALPHA if cond == "noniid" else None))
                    if inop:
                        continue
                out.append((ds, cond, arm))
    return out


def grid_dir(eta0: float, decay: float) -> str:
    return f"B_grid/eta{_g(eta0)}_decay{_g(decay)}"


# --------------------------------------------------------------------------- #
# CSV helpers
# --------------------------------------------------------------------------- #
def read_rows(path: Path) -> List[Dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"expected CSV not found: {path}")
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def read_one(path: Path) -> Dict[str, str]:
    rows = read_rows(path)
    if len(rows) != 1:
        raise ValueError(f"{path}: expected exactly one row, found {len(rows)}")
    return rows[0]


def append_master(row: Dict[str, object]) -> None:
    assert_under_v2(MASTER)
    MASTER.parent.mkdir(parents=True, exist_ok=True)
    new = not MASTER.is_file()
    with open(MASTER, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(MASTER_COLUMNS))
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in MASTER_COLUMNS})
        f.flush()
        os.fsync(f.fileno())


# --------------------------------------------------------------------------- #
# v1 reference
# --------------------------------------------------------------------------- #
def v1_paths(v1_root: Path, run: Run) -> Tuple[Path, Path]:
    name = build_run_name("svm", run.scheme, run.alpha, run.oversampling, run.seed)
    d = v1_root / f"seed{run.seed}" / "logs" / run.dataset / "svm"
    return d / f"{name}.csv", d / f"{name}_rounds.csv"


def check_v1_ref(v1_root: Path, runs: Sequence[Run]) -> None:
    missing = sorted({str(p) for r in runs for p in v1_paths(v1_root, r) if not p.is_file()})
    if missing:
        raise FileNotFoundError(
            f"v1 reference CSVs missing under {v1_root} ({len(missing)}): "
            + ", ".join(missing[:6]) + (" ..." if len(missing) > 6 else "")
        )


def check_run(run: Run, v1_root: Path) -> Tuple[bool, Optional[bool], List[str]]:
    """(hash_ok, identity_ok or None, problems) for a finished run."""
    problems: List[str] = []
    side = read_one(run.sidecar)
    v1_sum_path, v1_rounds_path = v1_paths(v1_root, run)
    v1 = read_one(v1_sum_path)
    hash_ok = (side["data_hash"] == v1["data_hash"]
               and side["partition_hash"] == v1["partition_hash"])
    if not hash_ok:
        problems.append(
            f"hash mismatch vs {v1_sum_path}: data {side['data_hash'][:12]}/{v1['data_hash'][:12]} "
            f"partition {side['partition_hash'][:12]}/{v1['partition_hash'][:12]}"
        )
    identity_ok: Optional[bool] = None
    if run.optimizer == "v1":
        v2s = read_one(run.summary)
        diffs = [k for k in v1 if k not in _IDENTITY_SKIP and v1[k] != v2s.get(k)]
        v1r, v2r = read_rows(v1_rounds_path), read_rows(run.rounds)
        if v1r != v2r:
            diffs.append("rounds CSV")
        identity_ok = not diffs
        if diffs:
            problems.append(f"A-mode differs from v1 in: {', '.join(diffs[:8])}")
    return hash_ok, identity_ok, problems


# --------------------------------------------------------------------------- #
# Execution
# --------------------------------------------------------------------------- #
def child_env(run: Run) -> Dict[str, str]:
    """run_sweep.build_env's settings for a CPU FL cell (wandb off)."""
    env = dict(os.environ)
    n = str(resources.threads_per_actor())
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[var] = n
    env["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    env[RESULTS_ROOT_ENV] = str(run.root.resolve())
    env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    env["PYTHONHASHSEED"] = str(run.seed)
    # VM clock drift kills Ray's dashboard agent (see ~/launch_sweep_vm.sh); no effect on results.
    env.setdefault("RAY_DASHBOARD_AGENT_CHECK_PARENT_INTERVAL_S", "86400")
    return env


def argv_for(run: Run) -> List[str]:
    argv = [
        sys.executable, "-m", "v2.models.fedavg_svm_v2.run",
        "--dataset", run.dataset, "--scheme", run.scheme,
        "--oversampling", run.oversampling, "--sampling_strategy", str(SAMPLING_STRATEGY),
        "--num_clients", str(NUM_CLIENTS), "--random_seed", str(run.seed),
        "--use_wandb", "false", "--optimizer", run.optimizer, "--select", "last",
    ]
    if run.condition == "noniid":
        argv += ["--alpha", str(ALPHA)]
    if run.optimizer == "bcd":
        argv += ["--eta0", repr(float(run.eta0)), "--decay", repr(float(run.decay))]
    return argv


def _run_child(run: Run, timeout: float) -> Tuple[int, bool]:
    """Run one child in its own session; ``(exit code, timed out)``.

    On timeout the whole session (driver, raylet, gcs, workers) is terminated, so a
    run that hangs in Ray start-up (seen 2026-12-11: 5 h idle) fails instead of
    blocking every run after it.
    """
    import signal

    with open(run.log, "w") as lf:
        proc = subprocess.Popen(argv_for(run), cwd=REPO_ROOT, env=child_env(run),
                                stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            return proc.wait(timeout=timeout), False
        except subprocess.TimeoutExpired:
            for sig in (signal.SIGTERM, signal.SIGKILL):
                try:
                    os.killpg(proc.pid, sig)
                except ProcessLookupError:
                    break
                try:
                    proc.wait(timeout=30)
                    break
                except subprocess.TimeoutExpired:
                    continue
            lf.write(f"\n[runner] killed after the {timeout:.0f}s per-run timeout\n")
            return (proc.returncode if proc.returncode is not None else -9), True


def execute(run: Run, v1_root: Path, resume: bool, timeout: float = 1800.0) -> bool:
    for p in (run.root, run.sidecar, run.log, MASTER):
        assert_under_v2(p)
    if run.sidecar.is_file():
        if resume:
            print(f"[resume] {run.label()} — sidecar present, skipped")
            return True
        raise FileExistsError(
            f"{run.sidecar} exists; pass --resume to skip finished runs (v2 never overwrites one)"
        )
    require_cache(run.dataset, run.seed, run.condition, run.alpha, NUM_CLIENTS)
    run.log.parent.mkdir(parents=True, exist_ok=True)
    print(f"[run] {run.label()} -> {run.root.relative_to(REPO_ROOT)}", flush=True)
    t0 = time.time()
    returncode, timed_out = _run_child(run, timeout)
    wall = time.time() - t0
    row: Dict[str, object] = {
        "version": VERSION, "stage": run.stage, "mode_dir": run.mode_dir,
        "optimizer": run.optimizer,
        "eta0": "" if run.eta0 is None else repr(float(run.eta0)),
        "decay": "" if run.decay is None else repr(float(run.decay)),
        "dataset": run.dataset, "condition": run.condition, "arm": run.arm,
        "seed": run.seed, "exit_code": returncode, "wall_seconds": round(wall, 1),
        "log": str(run.log.relative_to(REPO_ROOT)),
    }
    notes = list(run.notes)
    ok = False
    if timed_out:
        row["status"] = "fail_timeout"
        notes.append(f"killed after {timeout:.0f}s; see log")
    elif returncode != 0:
        row["status"] = "fail_exit"
        notes.append(f"exit {returncode}; see log")
    elif not run.sidecar.is_file():
        row["status"] = "fail_no_sidecar"
        notes.append(f"exit 0 but no sidecar at {run.sidecar}")
    else:
        side = read_one(run.sidecar)
        for k in ("mean_client_fit_seconds", "best_round", "val_auprc_last", "test_auprc_last",
                  "val_auprc_best", "test_auprc_best", "data_hash", "partition_hash",
                  "git_head", "v2_code_clean"):
            row[k] = side[k]
        hash_ok, identity_ok, problems = check_run(run, v1_root)
        row["hash_ok"] = hash_ok
        row["identity_ok"] = "" if identity_ok is None else identity_ok
        notes += problems
        if not hash_ok:
            row["status"] = "fail_hash"
        elif identity_ok is False:
            row["status"] = "fail_identity"
        else:
            row["status"] = "success"
            ok = True
    row["note"] = "; ".join(notes)
    append_master(row)
    print(f"      {row['status']} in {wall:.1f}s"
          + (f" | test_last={row.get('test_auprc_last')}" if ok else f" | {row['note']}"),
          flush=True)
    return ok


# --------------------------------------------------------------------------- #
# Grid selection
# --------------------------------------------------------------------------- #
def _succeeded(run: Run) -> bool:
    """True iff the master CSV has a ``success`` row for this run (checks passed)."""
    if not MASTER.is_file():
        return False
    return any(
        m["mode_dir"] == run.mode_dir and m["dataset"] == run.dataset
        and m["condition"] == run.condition and m["arm"] == run.arm
        and int(m["seed"]) == run.seed and m["status"] == "success"
        for m in read_rows(MASTER)
    )


def _side_for(cell, seed, eta0, decay) -> Optional[Dict[str, str]]:
    """The sidecar of a grid point, or None unless it exists AND passed its checks."""
    ds, cond, arm = cell
    r = Run("grid", grid_dir(eta0, decay), ds, cond, arm, seed, "bcd", eta0, decay)
    if not r.sidecar.is_file() or not _succeeded(r):
        return None
    return read_one(r.sidecar)


def _winner(points: Dict[Tuple[float, float], Dict[str, str]]) -> Tuple[float, float]:
    return max(points, key=lambda p: (float(points[p]["val_auprc_last"]), -p[0], -p[1]))


def extension_points(winner: Tuple[float, float]) -> List[Tuple[float, float]]:
    e, d = winner
    pts: List[Tuple[float, float]] = []
    if e in ETA0_EXT:
        pts += [(ETA0_EXT[e], dd) for dd in DECAY_GRID]
    if d in DECAY_EXT:
        pts += [(ee, DECAY_EXT[d]) for ee in ETA0_GRID]
    if e in ETA0_EXT and d in DECAY_EXT:
        pts.append((ETA0_EXT[e], DECAY_EXT[d]))
    return pts


def grid_status(cell, seed=TUNING_SEED):
    """(base points found, missing base points, winner of base grid or None)."""
    base = [(e, d) for e in ETA0_GRID for d in DECAY_GRID]
    found = {p: s for p in base if (s := _side_for(cell, seed, *p)) is not None}
    missing = [p for p in base if p not in found]
    return found, missing, (_winner(found) if not missing else None)


def select_points(datasets) -> List[Dict[str, object]]:
    out, problems = [], []
    for cell in fl_cells(TUNING_SEED, datasets):
        found, missing, base_win = grid_status(cell)
        if missing:
            problems.append(f"{cell}: grid points missing or failed {missing}")
            continue
        ext = extension_points(base_win)
        all_pts = dict(found)
        ext_missing = []
        for p in ext:
            s = _side_for(cell, TUNING_SEED, *p)
            if s is None:
                ext_missing.append(p)
            else:
                all_pts[p] = s
        if ext_missing:
            problems.append(f"{cell}: extension points missing or failed {ext_missing}")
            continue
        win = _winner(all_pts)
        # Extension happens once (author, 2026-12-10). If the winner of the extended
        # grid sits on an edge of the explored grid again, it is used as found and
        # flagged; there is no second extension. decay 0 is a boundary, not an edge.
        etas = sorted({p[0] for p in all_pts})
        still_edge = bool(ext) and (win[0] in (etas[0], etas[-1])
                                    or win[1] == max(p[1] for p in all_pts))
        out.append({
            "version": VERSION, "dataset": cell[0], "condition": cell[1], "arm": cell[2],
            "eta0": repr(win[0]), "decay": repr(win[1]),
            "val_auprc_last": all_pts[win]["val_auprc_last"],
            "base_winner": f"{_g(base_win[0])}/{_g(base_win[1])}",
            "extended": bool(ext), "n_points": len(all_pts),
            "winner_on_extended_edge": still_edge,
        })
    if problems:
        raise RuntimeError("selection refused:\n  " + "\n  ".join(problems))
    return out


def load_selection() -> Dict[Tuple[str, str, str], Tuple[float, float]]:
    rows = read_rows(SELECTION)
    return {(r["dataset"], r["condition"], r["arm"]): (float(r["eta0"]), float(r["decay"]))
            for r in rows}


# --------------------------------------------------------------------------- #
# Stages
# --------------------------------------------------------------------------- #
def build_runs(stage: str, seeds: Sequence[int], datasets: Sequence[str]) -> List[Run]:
    runs: List[Run] = []
    if stage == "probe":
        ds, cond, arm = "paysim", "iid", "no-smote"
        runs.append(Run("probe", "probe/A", ds, cond, arm, TUNING_SEED, "v1"))
        e, d = PROBE_POINT
        runs.append(Run("probe", f"probe/B_eta{_g(e)}_decay{_g(d)}", ds, cond, arm,
                        TUNING_SEED, "bcd", e, d))
        return runs
    if stage in ("grid", "extend", "ablation", "repeat") and list(seeds) != [TUNING_SEED]:
        raise SystemExit(f"--stage {stage} runs on seed {TUNING_SEED} only (author, 2026-12-10)")
    if stage == "main" and TUNING_SEED in seeds:
        raise SystemExit(f"--stage main excludes seed {TUNING_SEED}: its selected run is the grid run")
    for seed in seeds:
        cells = fl_cells(seed, datasets)
        if stage == "a":
            runs += [Run("a", "A", *c, seed, "v1") for c in cells]
        elif stage == "grid":
            runs += [Run("grid", grid_dir(e, d), *c, seed, "bcd", e, d)
                     for c in cells for e in ETA0_GRID for d in DECAY_GRID]
        elif stage == "extend":
            for c in cells:
                _found, missing, win = grid_status(c)
                if missing:
                    raise SystemExit(f"{c}: grid incomplete, missing {missing}")
                for e, d in extension_points(win):
                    runs.append(Run("extend", grid_dir(e, d), *c, seed, "bcd", e, d,
                                    notes=[f"base winner {_g(win[0])}/{_g(win[1])} on an edge"]))
        elif stage == "main":
            sel = load_selection()
            for c in cells:
                if c not in sel:
                    raise SystemExit(f"{c}: no selected point in {SELECTION}")
                e, d = sel[c]
                runs.append(Run("main", "B_main", *c, seed, "bcd", e, d))
        elif stage == "ablation":
            runs += [Run("ablation", f"ablation_{m}", *c, seed, m) for c in cells for m in ("b", "bc")]
        elif stage == "repeat":
            sel = load_selection()
            for c in REPEAT_CELLS:
                if c in cells:
                    e, d = sel[c]
                    runs.append(Run("repeat", "B_repeat", *c, seed, "bcd", e, d))
    return runs


def compare_repeats() -> bool:
    sel = load_selection()
    ok = True
    for c in REPEAT_CELLS:
        e, d = sel[c]
        a = Run("grid", grid_dir(e, d), *c, TUNING_SEED, "bcd", e, d)
        b = Run("repeat", "B_repeat", *c, TUNING_SEED, "bcd", e, d)
        same_trace = a.trace.read_bytes() == b.trace.read_bytes()
        sa, sb = read_one(a.sidecar), read_one(b.sidecar)
        keys = [k for k in sa if k not in ("duration_seconds", "timestamp", "mean_client_fit_seconds")]
        same_side = all(sa[k] == sb[k] for k in keys)
        print(f"[repeat] {c}: trace identical={same_trace}, sidecar metrics identical={same_side}")
        ok &= same_trace and same_side
    return ok


def probe_report(runs: Sequence[Run]) -> None:
    rows = [read_one(r.sidecar) for r in runs if r.sidecar.is_file()]
    if len(rows) != 2:
        print("[probe] incomplete; see the master CSV")
        return
    master = read_rows(MASTER)
    walls = {}
    for r in runs:
        hits = [m for m in master if m["stage"] == "probe" and m["mode_dir"] == r.mode_dir
                and m["status"] == "success"]
        walls[r.mode_dir] = float(hits[-1]["wall_seconds"]) if hits else float("nan")
    a, b = rows
    fa, fb = float(a["mean_client_fit_seconds"]), float(b["mean_client_fit_seconds"])
    wa, wb = walls[runs[0].mode_dir], walls[runs[1].mode_dir]
    print("\n=== PROBE (PaySim IID no-SMOTE, seed 42) ===")
    print(f"  A (v1 optimiser): wall {wa:.1f}s, mean client fit {fa:.2f}s/round, test_last {a['test_auprc_last']}")
    print(f"  B (bcd {_g(PROBE_POINT[0])}/{_g(PROBE_POINT[1])}): wall {wb:.1f}s, mean client fit {fb:.2f}s/round, test_last {b['test_auprc_last']}")
    print(f"  overhead: fit x{fb / fa:.2f}, wall x{wb / wa:.2f}")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", required=True,
                   choices=["probe", "a", "grid", "extend", "select", "main", "ablation", "repeat", "verify"])
    p.add_argument("--seeds", default=None, help="comma list (default: 42 for seed-42 stages, all 10 for a, the other 9 for main)")
    p.add_argument("--datasets", default=",".join(DATASETS))
    p.add_argument("--v1-logs-root", default=str(REPO_ROOT / "results" / "seeds"),
                   help="tree holding seed<N>/logs/<ds>/svm/ of the v1 record")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--run-timeout", type=float, default=1800.0,
                   help="seconds before one run is killed and recorded fail_timeout "
                        "(v1's slowest FL SVM cell took 286 s)")
    args = p.parse_args()

    datasets = [d for d in args.datasets.split(",") if d]
    if args.seeds:
        seeds = [int(s) for s in args.seeds.split(",")]
    elif args.stage == "a":
        seeds = list(ALL_SEEDS)
    elif args.stage == "main":
        seeds = [s for s in ALL_SEEDS if s != TUNING_SEED]
    else:
        seeds = [TUNING_SEED]
    v1_root = Path(args.v1_logs_root).resolve()

    if args.stage == "select":
        rows = select_points(datasets)
        assert_under_v2(SELECTION)
        with open(SELECTION, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        for r in rows:
            print(f"[select] {r['dataset']}/{r['condition']}/{r['arm']}: eta0={r['eta0']} decay={r['decay']} "
                  f"val_last={float(r['val_auprc_last']):.4f} (extended={r['extended']}, "
                  f"still on edge={r['winner_on_extended_edge']})")
        print(f"[select] wrote {SELECTION}")
        return 0

    if args.stage == "verify":
        from experiments.verify_hashes import verify

        rc = 0
        v1_ref = (SVM_RESULTS / "v1_ref").resolve()
        for logs in sorted(SVM_RESULTS.glob("**/seed*/logs")):
            if v1_ref in logs.resolve().parents:
                continue  # the copied v1 reference, not a v2 tree
            seed = int(logs.parent.name.removeprefix("seed"))
            print(f"--- {logs.relative_to(REPO_ROOT)}")
            rc |= verify(str(logs), expect_seed=seed)
        return rc

    runs = build_runs(args.stage, seeds, datasets)
    check_v1_ref(v1_root, runs)
    print(f"[plan] stage={args.stage} runs={len(runs)} seeds={seeds} v1_ref={v1_root}")
    if args.dry_run:
        for r in runs:
            print("   ", r.label(), "->", r.root.relative_to(REPO_ROOT))
        return 0
    n_fail = sum(0 if execute(r, v1_root, args.resume, args.run_timeout) else 1 for r in runs)
    if args.stage == "probe":
        probe_report(runs)
    if args.stage == "repeat" and n_fail == 0:
        n_fail += 0 if compare_repeats() else 1
    print(f"\n=== {args.stage}: {len(runs) - n_fail} ok, {n_fail} failed ===")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
