"""v1-vs-v2 diagnostics for the FedAvg-SVM fix (v2/PLAN-svm.md §5).

Reads the v2 runs (``v2/results/svm/``) and the v1 record (``--v1-logs-root``).
Writes only ``v2/results/svm/svm_v2_summary.csv`` and
``v2/reports/svm/REPORT.md``. Nothing is merged into any v1 file.

"old" is the A-mode run (optimizer v1: v1 training unchanged, plus a weight
trace), whose identity to v1 the runner checked bit for bit. "new" is Option B at
the cell's selected point: the seed-42 grid run, or ``B_main`` for other seeds.

Metrics, per run:
* loop detector over rounds 11–20, p in 1..8, minimal p reported, three ways:
  exact (max |θ_r − θ_{r−p}| < 1e-12), near (‖θ_r − θ_{r−p}‖ / ‖θ_r‖ < 1e-3) and
  val (|val_r − val_{r−p}| < 1e-3). θ = (intercept, coef). p = 1 is a fixed
  point, p ≥ 2 an oscillation; they are counted separately;
* last-vs-best gap (test and val); round-to-round val swing, rounds 2–20 and 11–20.
Per cell: population std of test AUPRC (last round) over the seeds present.

A run that should exist but doesn't is an error. ``--partial`` writes the report
anyway, titled PARTIAL, with every missing run listed.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import io
import math
import platform
import statistics as st
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402

from v2.experiments.run_svm_v2 import (  # noqa: E402
    ALL_SEEDS, MASTER, REPEAT_CELLS, SELECTION, TUNING_SEED, Run, grid_dir,
    read_one, read_rows, v1_paths,
)
from v2.experiments.v2_paths import REPO_ROOT, SVM_REPORTS, SVM_RESULTS, assert_under_v2  # noqa: E402

SUMMARY = SVM_RESULTS / "svm_v2_summary.csv"
REPORT = SVM_REPORTS / "REPORT.md"
START_ROUND, MAX_P = 11, 8
TOL_EXACT, TOL_NEAR, TOL_VAL = 1e-12, 1e-3, 1e-3
COND_LABEL = {"iid": "IID", "noniid": "Non-IID"}
ARM_LABEL = {"smote": "SMOTE", "no-smote": "tanpa SMOTE"}
DS_LABEL = {"paysim": "PaySim", "creditcard": "ULB", "baf": "BAF"}


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def load_trace(path: Path) -> np.ndarray:
    rows = read_rows(path)
    rows.sort(key=lambda r: int(r["round"]))
    cols = [k for k in rows[0] if k != "round"]
    return np.array([[float(r[k]) for k in cols] for r in rows], dtype=np.float64)


def load_val(run: Run) -> List[float]:
    rows = sorted(read_rows(run.rounds), key=lambda r: int(r["round"]))
    return [float(r["val_auprc"]) for r in rows]


def minimal_period(dist, n: int) -> Optional[int]:
    """Smallest p in 1..MAX_P with dist(r, r−p) under tolerance for every r ≥ START_ROUND."""
    for p in range(1, MAX_P + 1):
        if all(dist(r, r - p) for r in range(START_ROUND, n + 1) if r - p >= 1):
            return p
    return None


def loop_stats(theta: np.ndarray, val: List[float]) -> Dict[str, Optional[int]]:
    n = len(val)  # rounds 1..n; theta[i] / val[i] is round i+1
    th = lambda r: theta[r - 1]  # noqa: E731
    return {
        "loop_exact_p": minimal_period(lambda a, b: np.max(np.abs(th(a) - th(b))) < TOL_EXACT, n),
        "loop_theta_p": minimal_period(
            lambda a, b: np.linalg.norm(th(a) - th(b)) / max(np.linalg.norm(th(a)), 1e-300) < TOL_NEAR, n),
        "loop_val_p": minimal_period(lambda a, b: abs(val[a - 1] - val[b - 1]) < TOL_VAL, n),
    }


def swing(val: List[float], start: int) -> float:
    return st.mean(abs(val[i] - val[i - 1]) for i in range(start - 1, len(val)))


def succeeded_runs() -> List[Dict[str, str]]:
    return [m for m in read_rows(MASTER) if m["status"] == "success"]


def cells_of_record() -> List[Tuple[str, str, str]]:
    seen = []
    for m in succeeded_runs():
        if m["stage"] == "a" and int(m["seed"]) == TUNING_SEED:
            c = (m["dataset"], m["condition"], m["arm"])
            if c not in seen:
                seen.append(c)
    if not seen:
        raise RuntimeError(f"no successful seed-{TUNING_SEED} A-mode runs in {MASTER}")
    return seen


def run_row(run: Run, side: str, v1_root: Path) -> Dict[str, object]:
    sc = read_one(run.sidecar)
    val = load_val(run)
    theta = load_trace(run.trace)
    if len(theta) != len(val):
        raise ValueError(f"{run.trace}: {len(theta)} trace rows vs {len(val)} rounds")
    v1_sum, _ = v1_paths(v1_root, run)
    v1 = read_one(v1_sum)
    row = {
        "version": "v2", "seed": run.seed, "dataset": run.dataset, "condition": run.condition,
        "arm": run.arm, "side": side, "mode_dir": run.mode_dir, "optimizer": run.optimizer,
        "eta0": sc["eta0"], "decay": sc["decay"],
        "test_auprc_last": float(sc["test_auprc_last"]), "test_auprc_best": float(sc["test_auprc_best"]),
        "gap_test_last_minus_best": float(sc["test_auprc_last"]) - float(sc["test_auprc_best"]),
        "val_auprc_last": float(sc["val_auprc_last"]), "val_auprc_best": float(sc["val_auprc_best"]),
        "gap_val_last_minus_best": float(sc["val_auprc_last"]) - float(sc["val_auprc_best"]),
        "best_round": int(sc["best_round"]),
        "swing_2_20": swing(val, 2), "swing_11_20": swing(val, 11),
        **loop_stats(theta, val),
        "v1_test_auprc": float(v1["test_auprc"]),
        "hash_equal_v1": sc["data_hash"] == v1["data_hash"] and sc["partition_hash"] == v1["partition_hash"],
        "data_hash": sc["data_hash"], "partition_hash": sc["partition_hash"],
    }
    return row


# --------------------------------------------------------------------------- #
# Collect
# --------------------------------------------------------------------------- #
def collect(v1_root: Path):
    sel = {(r["dataset"], r["condition"], r["arm"]): r for r in read_rows(SELECTION)}
    ok = {(m["mode_dir"], m["dataset"], m["condition"], m["arm"], int(m["seed"]))
          for m in succeeded_runs()}
    rows, ablation, missing = [], [], []
    cells = cells_of_record()

    def want(run: Run, side: str, into: list):
        key = (run.mode_dir, run.dataset, run.condition, run.arm, run.seed)
        if key not in ok or not run.sidecar.is_file():
            missing.append(f"{side}: {run.label()} ({run.mode_dir})")
            return
        into.append(run_row(run, side, v1_root))

    for seed in ALL_SEEDS:
        for c in cells:
            want(Run("a", "A", *c, seed, "v1"), "old", rows)
            e, d = float(sel[c]["eta0"]), float(sel[c]["decay"])
            mode_dir = grid_dir(e, d) if seed == TUNING_SEED else "B_main"
            want(Run("new", mode_dir, *c, seed, "bcd", e, d), "new", rows)
    for c in cells:
        for m in ("b", "bc"):
            want(Run("ablation", f"ablation_{m}", *c, TUNING_SEED, m), f"ablation_{m}", ablation)
    return rows, ablation, missing, sel, cells


# --------------------------------------------------------------------------- #
# Report helpers
# --------------------------------------------------------------------------- #
def fmt(x, nd=4) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    return f"{x:.{nd}f}" if isinstance(x, float) else str(x)


def cell_name(c) -> str:
    return f"{DS_LABEL[c[0]]} {COND_LABEL[c[1]]} {ARM_LABEL[c[2]]}"


def loop_counts(rs, key) -> str:
    ps = [r[key] for r in rs]
    osc = sum(1 for p in ps if p is not None and p >= 2)
    fix = sum(1 for p in ps if p == 1)
    return f"{osc}/{fix}/{len(ps) - osc - fix}"


def sh(cmd: List[str]) -> str:
    try:
        out = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True)
        return (out.stdout + out.stderr).rstrip() or "(no output)"
    except OSError as e:
        return f"(could not run {cmd[0]}: {e})"


def freeze_block() -> str:
    from experiments.verify_hashes import verify

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = verify()
    return "\n".join([
        "$ git status --porcelain -- models experiments results data",
        sh(["git", "status", "--porcelain", "--", "models", "experiments", "results", "data"]),
        "$ git diff --stat -- models experiments results data",
        sh(["git", "diff", "--stat", "--", "models", "experiments", "results", "data"]),
        "$ python -m experiments.verify_hashes   (frozen seed-42 record)",
        buf.getvalue().rstrip() + f"\n(exit {rc})",
        "$ git status --porcelain   (whole tree; v2/ must be the only new path from this work)",
        sh(["git", "status", "--porcelain"]),
    ])


def repeat_block(sel) -> List[str]:
    out = []
    for c in REPEAT_CELLS:
        e, d = float(sel[c]["eta0"]), float(sel[c]["decay"])
        a = Run("grid", grid_dir(e, d), *c, TUNING_SEED, "bcd", e, d)
        b = Run("repeat", "B_repeat", *c, TUNING_SEED, "bcd", e, d)
        if not (a.trace.is_file() and b.trace.is_file()):
            out.append(f"| {cell_name(c)} | missing | – |")
            continue
        same = a.trace.read_bytes() == b.trace.read_bytes()
        out.append(f"| {cell_name(c)} | {'identical' if same else 'DIFFERENT'} | "
                   f"{read_one(a.sidecar)['test_auprc_last']} / {read_one(b.sidecar)['test_auprc_last']} |")
    return out


def write_report(rows, ablation, missing, sel, cells, partial: bool) -> None:
    master = read_rows(MASTER)
    by = {}
    for r in rows:
        by.setdefault((r["dataset"], r["condition"], r["arm"], r["side"]), []).append(r)
    L: List[str] = []
    title = "FedAvg-SVM v2 — v1 vs v2" + (" (PARTIAL)" if partial else "")
    L += [f"# {title}", "",
          f"Generated {time.strftime('%Y-%m-%d %H:%M %Z')} on `{platform.node()}` by "
          "`v2/experiments/svm_fix_diagnostics.py`. Plan and decisions: `v2/PLAN-svm.md`.",
          f"Repository HEAD at report time: `{sh(['git', 'rev-parse', 'HEAD'])}`.",
          "", "\"old\" = A-mode (v1 training unchanged, checked bit for bit against the v1 record). "
          "\"new\" = Option B at the cell's selected point. Primary metric: last round (every model).", ""]
    heads: Dict[Tuple[str, str], int] = {}
    for m in master:
        if m["status"] == "success":
            heads[(m.get("git_head", ""), m.get("v2_code_clean", ""))] = \
                heads.get((m.get("git_head", ""), m.get("v2_code_clean", "")), 0) + 1
    L += ["## Provenance", "", "| git_head of the runs | v2 code clean | successful runs |", "|---|---|---|"]
    L += [f"| `{h or '(none: pre-commit probe)'}` | {c or '–'} | {n} |" for (h, c), n in sorted(heads.items())]
    if len(heads) != 1 or any(c != "True" for (_h, c) in heads):
        L += ["", "**Warning:** the runs do not all come from one clean commit (see the table)."]
    L += [""]
    edge = [cell_name(c) for c in cells if sel[c]["winner_on_extended_edge"] == "True"]
    if edge:
        L += ["**Flag (extension once only):** the winner of the extended grid is on an edge "
              "again for: " + "; ".join(edge) + ". The best point found is used.", ""]
    if missing:
        L += ["## Missing runs", ""] + [f"- {m}" for m in missing] + [""]

    L += ["## 1. Selected point per cell (seed 42, last-round val AUPRC)", "",
          "| cell | eta0 | decay | val AUPRC (last) | base-grid winner | extended | points | still on edge |",
          "|---|---|---|---|---|---|---|---|"]
    for c in cells:
        s = sel[c]
        L.append(f"| {cell_name(c)} | {s['eta0']} | {s['decay']} | {float(s['val_auprc_last']):.4f} | "
                 f"{s['base_winner']} | {s['extended']} | {s['n_points']} | {s['winner_on_extended_edge']} |")

    L += ["", "## 2. Test AUPRC (last round) over seeds, old vs new", "",
          "| cell | n old/new | mean old | mean new | std old | std new | std new/old | mean last−best old | mean last−best new |",
          "|---|---|---|---|---|---|---|---|---|"]
    for c in cells:
        o, n = by.get((*c, "old"), []), by.get((*c, "new"), [])
        so = st.pstdev([r["test_auprc_last"] for r in o]) if len(o) > 1 else float("nan")
        sn = st.pstdev([r["test_auprc_last"] for r in n]) if len(n) > 1 else float("nan")
        L.append(
            f"| {cell_name(c)} | {len(o)}/{len(n)} | "
            f"{fmt(st.mean([r['test_auprc_last'] for r in o]) if o else None)} | "
            f"{fmt(st.mean([r['test_auprc_last'] for r in n]) if n else None)} | {fmt(so)} | {fmt(sn)} | "
            f"{fmt(sn / so if so and not math.isnan(so) and not math.isnan(sn) else None, 2)} | "
            f"{fmt(st.mean([r['gap_test_last_minus_best'] for r in o]) if o else None)} | "
            f"{fmt(st.mean([r['gap_test_last_minus_best'] for r in n]) if n else None)} |")

    L += ["", "## 3. Loops and swing, old vs new", "",
          "Loop columns: runs oscillating (p ≥ 2) / at a fixed point (p = 1) / neither, over rounds "
          f"{START_ROUND}–20, p ≤ {MAX_P}. θ-near: ‖Δθ‖/‖θ‖ < {TOL_NEAR:g}; val: |Δ val AUPRC| < {TOL_VAL:g}; "
          f"exact: max|Δθ| < {TOL_EXACT:g}. Swing: mean |val_r − val_(r−1)|.", "",
          "| cell | exact old | exact new | θ-near old | θ-near new | val old | val new | swing 2–20 old | swing 2–20 new | swing 11–20 old | swing 11–20 new |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in cells:
        o, n = by.get((*c, "old"), []), by.get((*c, "new"), [])
        m = lambda rs, k: fmt(st.mean([r[k] for r in rs]) if rs else None)  # noqa: E731
        L.append(f"| {cell_name(c)} | {loop_counts(o, 'loop_exact_p')} | {loop_counts(n, 'loop_exact_p')} | "
                 f"{loop_counts(o, 'loop_theta_p')} | {loop_counts(n, 'loop_theta_p')} | "
                 f"{loop_counts(o, 'loop_val_p')} | {loop_counts(n, 'loop_val_p')} | "
                 f"{m(o, 'swing_2_20')} | {m(n, 'swing_2_20')} | {m(o, 'swing_11_20')} | {m(n, 'swing_11_20')} |")

    L += ["", "## 4. Seed spread, focus cells (§5.2 of the plan)", "",
          "| cell | std old | std new | test AUPRC per seed old | per seed new |", "|---|---|---|---|---|"]
    for c in [c for c in cells if (c[0], c[1]) in (("paysim", "iid"), ("baf", "noniid"))]:
        o = sorted(by.get((*c, "old"), []), key=lambda r: ALL_SEEDS.index(r["seed"]))
        n = sorted(by.get((*c, "new"), []), key=lambda r: ALL_SEEDS.index(r["seed"]))
        L.append(f"| {cell_name(c)} | {fmt(st.pstdev([r['test_auprc_last'] for r in o]) if len(o) > 1 else None)} | "
                 f"{fmt(st.pstdev([r['test_auprc_last'] for r in n]) if len(n) > 1 else None)} | "
                 + " ".join(f"{r['seed']}:{r['test_auprc_last']:.3f}" for r in o) + " | "
                 + " ".join(f"{r['seed']}:{r['test_auprc_last']:.3f}" for r in n) + " |")

    L += ["", "## 5. Ablation, seed 42 (test AUPRC last round / swing 2–20 / val loop p)", "",
          "| cell | v1 | b | b+c | b+c+d (selected) |", "|---|---|---|---|---|"]
    abl = {(r["dataset"], r["condition"], r["arm"], r["side"]): r for r in ablation}
    old42 = {(r["dataset"], r["condition"], r["arm"]): r for r in rows if r["seed"] == TUNING_SEED and r["side"] == "old"}
    new42 = {(r["dataset"], r["condition"], r["arm"]): r for r in rows if r["seed"] == TUNING_SEED and r["side"] == "new"}
    f3 = lambda r: "–" if r is None else f"{r['test_auprc_last']:.4f} / {r['swing_2_20']:.4f} / {r['loop_val_p'] or '–'}"  # noqa: E731
    for c in cells:
        L.append(f"| {cell_name(c)} | {f3(old42.get(c))} | {f3(abl.get((*c, 'ablation_b')))} | "
                 f"{f3(abl.get((*c, 'ablation_bc')))} | {f3(new42.get(c))} |")

    n_status: Dict[str, int] = {}
    for m in master:
        n_status[m["status"]] = n_status.get(m["status"], 0) + 1
    L += ["", "## 6. Checks", "",
          f"- Master CSV rows by status: {', '.join(f'{k} {v}' for k, v in sorted(n_status.items()))}.",
          f"- Runs in this report with v2 hashes == v1 hashes: "
          f"{sum(1 for r in rows + ablation if r['hash_equal_v1'])}/{len(rows) + len(ablation)}.",
          f"- A-mode runs identical to v1 (summary + every round): "
          f"{sum(1 for m in master if m['stage'] == 'a' and m['identity_ok'] == 'True')} / "
          f"{sum(1 for m in master if m['stage'] == 'a')} attempted.",
          "", "Determinism (seed 42, selected point, run twice):", "",
          "| cell | trace | test AUPRC grid / repeat |", "|---|---|---|"] + repeat_block(sel)

    L += ["", "## 7. Freeze check", "", "```", freeze_block(), "```", ""]
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    assert_under_v2(REPORT).write_text("\n".join(L) + "\n")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--v1-logs-root", default=str(REPO_ROOT / "results" / "seeds"))
    p.add_argument("--partial", action="store_true", help="write the report even if runs are missing")
    args = p.parse_args()
    rows, ablation, missing, sel, cells = collect(Path(args.v1_logs_root).resolve())
    if missing and not args.partial:
        print("missing runs (pass --partial to report anyway):\n  " + "\n  ".join(missing))
        return 1
    allrows = rows + ablation
    if not allrows:
        raise RuntimeError("no runs to summarise")
    assert_under_v2(SUMMARY)
    with open(SUMMARY, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(allrows[0]))
        w.writeheader()
        w.writerows(allrows)
    write_report(rows, ablation, missing, sel, cells, partial=bool(missing))
    print(f"wrote {SUMMARY.relative_to(REPO_ROOT)} ({len(allrows)} rows) and {REPORT.relative_to(REPO_ROOT)}")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
