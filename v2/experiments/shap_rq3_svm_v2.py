"""RQ3 SHAP stability for the v2 federated SVM: 11 cells x 10 seeds.

    python -m v2.experiments.shap_rq3_svm_v2 --gate --seeds 1,2,3,4,5,6
    python -m v2.experiments.shap_rq3_svm_v2 --seeds 42,123,2024,1,2,3,4,5,6,7

The measurement is v1's: ``experiments/shap_rq3.py`` is imported read-only and its
``process_cell`` runs unchanged (LinearExplainer, per-client backgrounds, explained
rows drawn with rng(seed)). Only the models (v2, last round: ``model.joblib``) and
the output folder differ.

* ``--gate`` explains v1's own SVM models (``results/seeds/seed<N>/models``) and
  requires every summary column of every cell to equal v1's
  ``<--v1-ref>/seed<N>/shap_v2/shap_summary_v2.csv``. It shows that this machine and this wrapper
  measure what v1 measured.
* Without it, the v2 models are explained: the seed-42 grid run at the selected
  point, ``B_main`` for the other seeds.

Writes only ``v2/results/svm/shap_v2/`` (``_gate_v1/`` for the gate). The cache must
already hold every entry. A cell that errors, is missing or is not ``ok`` fails the run.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402

from experiments import shap_rq3 as RQ3  # noqa: E402
from experiments.shap_analysis import discover, explanation_set  # noqa: E402
from v2.experiments.run_svm_v2 import ALL_SEEDS, SELECTION, TUNING_SEED, grid_dir  # noqa: E402
from v2.experiments.v2_paths import (  # noqa: E402
    REPO_ROOT, SVM_RESULTS, assert_under_v2, git_provenance, require_cache,
)

OUT = SVM_RESULTS / "shap_v2"
DATASETS = ("paysim", "creditcard", "baf")
COND = {"iid": "iid", "noniid": "dirichlet"}
ARM = {"smote": "smote", "no-smote": "none"}


def cells():
    """The 11 federated SVM cells as (dataset, condition, arm) in v1's SHAP naming."""
    return [(d, c, a) for d in DATASETS for c in ("iid", "dirichlet") for a in ("none", "smote")
            if not (d == "baf" and c == "iid" and a == "smote")]


def v2_artifacts(seed: int) -> dict:
    """{cell: artifact} of the v2 models explained for one seed."""
    if seed != TUNING_SEED:
        roots = {SVM_RESULTS / "B_main" / f"seed{seed}" / "models": set(cells())}
    else:
        roots = {}
        with open(SELECTION, newline="") as f:
            for r in csv.DictReader(f):
                d = SVM_RESULTS / grid_dir(float(r["eta0"]), float(r["decay"])) / f"seed{seed}" / "models"
                roots.setdefault(d, set()).add((r["dataset"], COND[r["condition"]], ARM[r["arm"]]))
    out = {}
    for root, want in roots.items():
        if not root.is_dir():
            raise FileNotFoundError(root)
        for a in discover(root=root, seed=seed):
            k = (a["dataset"], a["condition"], a["arm"])
            if a["run_name"].startswith("svm_v2_") and k in want:
                if k in out:
                    raise RuntimeError(f"two v2 models for seed {seed} {k}")
                out[k] = a
    return out


def v1_artifacts(seed: int) -> dict:
    root = REPO_ROOT / "results" / "seeds" / f"seed{seed}" / "models"
    return {(a["dataset"], a["condition"], a["arm"]): a for a in discover(root=root, seed=seed)
            if a["model"] == "svm" and a["condition"] != "centralized"}


def run_seed(seed: int, arts: dict, out: Path) -> list:
    if set(arts) != set(cells()):
        raise RuntimeError(f"seed {seed}: cells {sorted(set(cells()) ^ set(arts))} missing or unexpected")
    assert_under_v2(out)
    summary = out / "shap_summary_v2.csv"
    if summary.exists():
        raise RuntimeError(f"{summary} exists; this script never overwrites a finished seed")
    RQ3.configure(seed)          # seed for split, partition and backgrounds
    RQ3.OUT, RQ3.SUMMARY, RQ3.MODELS = out, summary, None
    X = {}
    rows, prov = [], []
    for k in cells():
        a = arts[k]
        require_cache(a["dataset"], seed, "iid" if a["condition"] == "iid" else "noniid", a["alpha"])
        if a["dataset"] not in X:
            X[a["dataset"]] = explanation_set(a["dataset"], np.random.default_rng(seed))
        x, dh = X[a["dataset"]]
        row = RQ3.process_cell(a, "local", x, dh)
        if row["status"] != "ok":
            raise RuntimeError(f"seed {seed} {k}: status {row['status']} ({row['note']})")
        rows.append(row)
        prov.append({"cell": "/".join(k), "model_dir": str(a["dir"].relative_to(REPO_ROOT)),
                     "model_sha256": hashlib.sha256((a["dir"] / "model.joblib").read_bytes()).hexdigest()})
    RQ3.write_summary(rows)
    import shap
    import sklearn
    head, clean = git_provenance()
    (out / "provenance.json").write_text(json.dumps({
        "seed": seed, "git_head": head, "v2_code_clean": clean,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "shap_rq3_sha256": hashlib.sha256(Path(RQ3.__file__).read_bytes()).hexdigest(),
        "shap": shap.__version__, "sklearn": sklearn.__version__, "models": prov}, indent=1))
    return rows


def compare_with_v1(seed: int, out: Path, ref_root: Path) -> int:
    """Every summary column of the 11 cells must equal v1's. Returns mismatches."""
    ref_path = ref_root / f"seed{seed}" / "shap_v2" / "shap_summary_v2.csv"

    def load(p):
        with open(p, newline="") as f:
            return {(r["dataset"], r["condition"], r["arm"]): r for r in csv.DictReader(f)
                    if r["model"] == "svm" and r["bg"] == "local" and r["condition"] != "centralized"}
    new, ref = load(out / "shap_summary_v2.csv"), load(ref_path)
    if set(new) != set(cells()) or set(ref) != set(cells()):
        raise RuntimeError(f"seed {seed}: cells differ from v1's {ref_path}")
    bad = 0
    for k in cells():
        diff = {c: (ref[k][c], new[k][c]) for c in RQ3.SUMMARY_COLS if ref[k][c] != new[k][c]}
        if diff:
            bad += 1
            print(f"  DIFFERS seed {seed} {k}: {diff}")
    return bad


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", default=",".join(map(str, ALL_SEEDS)))
    ap.add_argument("--gate", action="store_true", help="reproduce v1's SVM SHAP from v1's models")
    ap.add_argument("--v1-ref", type=Path, default=REPO_ROOT / "results" / "seeds",
                    help="gate only: tree with v1's seed<N>/shap_v2/shap_summary_v2.csv")
    a = ap.parse_args(argv)
    bad = 0
    for seed in (int(s) for s in a.seeds.split(",")):
        print(f"=== seed {seed} ({'gate: v1 models' if a.gate else 'v2 models'})")
        if a.gate:
            out = OUT / "_gate_v1" / f"seed{seed}"
            run_seed(seed, v1_artifacts(seed), out)
            bad += compare_with_v1(seed, out, a.v1_ref)
        else:
            run_seed(seed, v2_artifacts(seed), OUT / f"seed{seed}")
    print(f"=== done: {'gate mismatches ' + str(bad) if a.gate else 'all cells ok'}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
