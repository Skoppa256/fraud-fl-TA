"""Ten-seed page data with the v2 federated SVM in place of v1's.

    ~/miniconda3/envs/fraud-fl/bin/python -m v2.experiments.pages_svm_v2 --svm v1   # gate
    ~/miniconda3/envs/fraud-fl/bin/python -m v2.experiments.pages_svm_v2 --svm v2

Builds a composite project tree under ``v2/results/svm/pages/<v1|v2>/``: links to the
v1 record for every other model and the 11 federated SVM cells per seed from v2
(test metrics, run logs, SHAP). Then it runs copies of the page scripts there:
analysis/seeds/{build_bundle,analyze,export_dashboard,mean10,shap10}.py and
analysis/ranking/{rank_models,export_page}.py. Nothing outside ``v2/`` is written.

* ``--svm v1`` puts v1's SVM back in and requires every page file's rows to equal the
  published ones (results/seeds/_bundle/page, results/seeds/_mean10/page,
  results/shap10/page, results/ranking/page).
* The "book" column stays what buku/ prints, the v1 seed-42 value. mean10.py takes
  book and seed 42 from one tree; its copy here reads the book from v1's seed 42 and
  the ten seeds from the composite (``patch_mean10``).
* Some v2 run logs were overwritten (PLAN-svm.md, Run log). Only a log that names its
  own cell is linked. The lost-client check for all 110 cells is svm_v2_replay.csv,
  which must report every cell identical.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd  # noqa: E402

from v2.experiments.run_svm_v2 import ALL_SEEDS, SELECTION, TUNING_SEED, Run, grid_dir, read_rows  # noqa: E402
from v2.experiments.v2_paths import REPO_ROOT, SVM_RESULTS, assert_under_v2  # noqa: E402

PAGES = SVM_RESULTS / "pages"
V1 = REPO_ROOT / "results" / "seeds"
SCHEME = {"iid": "iid", "noniid": "dirichlet"}
OV = {"smote": "smote", "no-smote": "none"}
PUBLISHED = {"results/seeds/_bundle/page": V1 / "_bundle" / "page",
             "results/seeds/_mean10/page": V1 / "_mean10" / "page",
             "results/shap10/page": REPO_ROOT / "results" / "shap10" / "page",
             "results/ranking/page": REPO_ROOT / "results" / "ranking" / "page"}
NOTE = ("Federated SVM: v2 (v2/PLAN-svm.md), last round, 11 cells x 10 seeds, from v2/results/svm "
        "(metrics: logs/<dataset>/svm_v2/, SHAP: shap_v2/). Every other model, and centralized SVM: v1, "
        "results/seeds/. Built by v2/experiments/pages_svm_v2.py.")


def link(src: Path, dst: Path):
    if not src.exists():
        raise FileNotFoundError(src)
    dst.parent.mkdir(parents=True, exist_ok=True)
    os.symlink(src, dst)


def v2_runs() -> dict:
    out = {}
    for r in read_rows(SELECTION):
        e, d = float(r["eta0"]), float(r["decay"])
        for s in ALL_SEEDS:
            out[(s, r["dataset"], SCHEME[r["condition"]], OV[r["arm"]])] = Run(
                "pages", grid_dir(e, d) if s == TUNING_SEED else "B_main",
                r["dataset"], r["condition"], r["arm"], s, "bcd", e, d)
    if len(out) != 110:
        raise RuntimeError(f"expected 110 v2 runs, found {len(out)}")
    return out


def check_replay(runs):
    p = SVM_RESULTS / "svm_v2_replay.csv"
    with open(p, newline="") as f:
        ok = {(int(r["seed"]), r["dataset"], SCHEME[r["condition"]], OV[r["arm"]])
              for r in csv.DictReader(f) if r["identical"] == "True"}
    if ok != set(runs):
        raise RuntimeError(f"{p}: {len(ok)} of {len(runs)} cells proven free of lost clients")


def own_log(run: Run):
    """The run's stdout log if one survives that names this very cell, else None."""
    name = f"{run.run_name}.log"
    for p in (run.root / "run_logs" / run.dataset / name, run.root / "run_logs" / name):
        if p.is_file():
            head = p.read_text(errors="replace")
            if f"[run] === svm_v2 | dataset={run.dataset} scheme={run.scheme} " in head:
                return p
    return None


def build_tree(root: Path, svm: str):
    assert_under_v2(root)
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    for d in ("data", "buku", "docs", "experiments", "evaluation", "partitioning", "preprocessing", "models"):
        link(REPO_ROOT / d, root / d)
    link(REPO_ROOT / "analysis" / "10seeds", root / "analysis" / "10seeds")
    link(REPO_ROOT / "results" / "analysis", root / "results" / "analysis")
    for rel in ("analysis/book_numbers.py", "analysis/rq3_wilcoxon.py", "analysis/seeds", "analysis/ranking"):
        src = REPO_ROOT / rel
        for p in ([src] if src.is_file() else sorted(src.glob("*.py"))):
            dst = root / p.relative_to(REPO_ROOT)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, dst)
    (root / "results" / "ranking").mkdir(parents=True)
    shutil.copyfile(REPO_ROOT / "results/ranking/gbm_saturation_replay.csv",
                    root / "results/ranking/gbm_saturation_replay.csv")
    seeds = root / "results" / "seeds"
    link(V1 / "_invalid_2026-12-08", seeds / "_invalid_2026-12-08")
    link(V1 / "seed42", seeds / "book_seed42")

    runs = v2_runs() if svm == "v2" else {}
    if runs:
        check_replay(runs)
    n_logs = 0
    for s in ALL_SEEDS:
        src, dst = V1 / f"seed{s}", seeds / f"seed{s}"
        if not runs:
            link(src, dst)
            continue
        mine = {k[1:]: r for k, r in runs.items() if k[0] == s}
        dst.mkdir(parents=True)
        # ---- clean_summary.csv: swap the 11 rows, same columns, same place
        d = pd.read_csv(src / "clean_summary.csv", dtype=str, keep_default_na=False)
        seen = set()
        for i, r in d.iterrows():
            k = (r.dataset, r.scheme, r.oversampling)
            if r.model != "svm" or r.scheme == "centralized":
                continue
            new = read_rows(mine[k].summary)[-1]
            if set(new) != set(d.columns):
                raise RuntimeError(f"{mine[k].summary}: columns differ from clean_summary.csv")
            if (new["data_hash"], new["partition_hash"], int(new["random_seed"])) != (
                    r.data_hash, r.partition_hash, s):
                raise RuntimeError(f"{mine[k].summary}: hashes or seed differ from v1's row")
            new = {c: ("" if v in ("NA", "n/a") else v) for c, v in new.items()}
            d.loc[i] = pd.Series({**new, "model": "svm"})
            seen.add(k)
        if seen != set(mine):
            raise RuntimeError(f"seed {s}: swapped {len(seen)} of 11 SVM rows")
        d.to_csv(dst / "clean_summary.csv", index=False)
        # ---- sweep/: v1 logs, v2's own for the SVM cells
        for p in sorted((src / "sweep").iterdir()):
            if not ("_svm_" in p.name and "_centralized_" not in p.name):
                link(p, dst / "sweep" / p.name)
        for (ds, sch, ov), run in mine.items():
            log = own_log(run)
            if log is not None:
                cond = "noniid" if sch == "dirichlet" else "iid"
                a = "a0.5" if cond == "noniid" else "ana"
                arm = "smote" if ov == "smote" else "no-smote"
                link(log, dst / "sweep" / f"{ds}_{arm}_{cond}_svm_{a}_s{s}" / "run.log")
                n_logs += 1
        # ---- shap_v2/
        sv1, sv2 = src / "shap_v2", SVM_RESULTS / "shap_v2" / f"seed{s}"
        for ds in ("paysim", "creditcard", "baf"):
            for m in sorted(p for p in (sv1 / ds).iterdir() if p.is_dir() and p.name != "svm"):
                link(m, dst / "shap_v2" / ds / m.name)
            for c in sorted((sv1 / ds / "svm").iterdir()):
                if c.name.startswith("centralized"):
                    link(c, dst / "shap_v2" / ds / "svm" / c.name)
            for c in sorted((sv2 / ds / "svm").iterdir()):
                link(c, dst / "shap_v2" / ds / "svm" / c.name)
        with open(sv1 / "shap_summary_v2.csv", newline="") as f:
            rd = csv.DictReader(f)
            cols, rows = rd.fieldnames, list(rd)
        with open(sv2 / "shap_summary_v2.csv", newline="") as f:
            new = {(r["dataset"], r["condition"], r["arm"]): r for r in csv.DictReader(f)}
        n = 0
        for i, r in enumerate(rows):
            if r["model"] == "svm" and r["condition"] != "centralized":
                if r["bg"] != "local" or r["explainer"] != "linear":
                    raise RuntimeError(f"seed {s}: unexpected SVM SHAP row {r}")
                rows[i] = new[(r["dataset"], r["condition"], r["arm"])]
                n += 1
        if n != 11 or len(new) != 11:
            raise RuntimeError(f"seed {s}: swapped {n} of 11 SVM SHAP rows")
        with open(dst / "shap_v2" / "shap_summary_v2.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)
    print(f"tree {root.relative_to(REPO_ROOT)} built ({svm} SVM; {n_logs} of 110 v2 run logs usable)")


def patch_mean10(path: Path):
    """Book = v1 seed 42 (what buku/ prints), kept apart from the ten seeds."""
    t = path.read_text()

    def sub(a, b, n=1):
        nonlocal t
        if t.count(a) != n:
            raise RuntimeError(f"mean10.py changed: {t.count(a)} (not {n}) of {a!r}")
        t = t.replace(a, b)
    sub('BOOK = 42\n', 'BOOK = "book"                # v1 seed 42, what buku/ prints (pages_svm_v2.py)\n'
                       'ALL = SEEDS + [BOOK]\n\n\ndef ten(d):\n    """The ten seeds of a per-seed dict, without the book."""\n'
                       '    return {k: v for k, v in d.items() if k != BOOK}\n\n\n')
    sub('    for s in SEEDS:\n        root = ROOT / "results" / "seeds" / f"seed{s}"\n',
        '    for s in ALL:\n        root = ROOT / "results" / "seeds" / ("book_seed42" if s == BOOK else f"seed{s}")\n')
    sub('v = [x for x in vals.values() if x is not None]', 'v = [x for x in ten(vals).values() if x is not None]')
    sub('sum(1 for x in vals.values() if x is not None and x > b)',
        'sum(1 for x in ten(vals).values() if x is not None and x > b)')
    sub('seeds={str(k): v for k, v in vals.items()}, **s', 'seeds={str(k): v for k, v in ten(vals).items()}, **s')
    sub('return {s: float(P[s].v(ds, m, sch, ov, col)) for s in SEEDS}',
        'return {s: float(P[s].v(ds, m, sch, ov, col)) for s in ALL}')
    sub('per = {s: pct(a_vals[s], b_vals[s]) for s in SEEDS}', 'per = {s: pct(a_vals[s], b_vals[s]) for s in ALL}')
    sub('ma, mb = st.fmean(a_vals.values()), st.fmean(b_vals.values())',
        'ma, mb = st.fmean(ten(a_vals).values()), st.fmean(ten(b_vals).values())')
    sub('same = sum(1 for v in per.values() if', 'same = sum(1 for v in ten(per).values() if')
    sub('per = {s: largest_drop(row(P[s])) for s in SEEDS}', 'per = {s: largest_drop(row(P[s])) for s in ALL}')
    sub('                for s in SEEDS:\n                    c = S[s].cells(lambda d, mm, *_: d == ds and mm == m)',
        '                for s in ALL:\n                    c = S[s].cells(lambda d, mm, *_: d == ds and mm == m)')
    sub('a = {s: S[s].v(ds, m, "iid", arm, col) for s in SEEDS}', 'a = {s: S[s].v(ds, m, "iid", arm, col) for s in ALL}')
    sub('b = {s: S[s].v(ds, m, "dirichlet", arm, col) for s in SEEDS}',
        'b = {s: S[s].v(ds, m, "dirichlet", arm, col) for s in ALL}')
    sub('(None if a[s] is None or b[s] is None else b[s] - a[s]) for s in SEEDS}',
        '(None if a[s] is None or b[s] is None else b[s] - a[s]) for s in ALL}')
    sub('same_sign=sum(1 for v in d.values() if v is not None', 'same_sign=sum(1 for v in ten(d).values() if v is not None')
    sub('{s: S[s].v(ds, m, "dirichlet", arm, "kuncheva") for s in SEEDS}',
        '{s: S[s].v(ds, m, "dirichlet", arm, "kuncheva") for s in ALL}')
    sub('        w, bt, det = {}, {}, {}\n        for s in SEEDS:', '        w, bt, det = {}, {}, {}\n        for s in ALL:')
    sub('        lists = {}\n        for s in SEEDS:', '        lists = {}\n        for s in ALL:')
    sub('for lst in lists.values():', 'for lst in ten(lists).values():')
    sub('dict(book=lists[BOOK], n=len(lists),', 'dict(book=lists[BOOK], n=len(ten(lists)),')
    sub('seeds={str(s): lst for s, lst in lists.items()})', 'seeds={str(s): lst for s, lst in ten(lists).items()})')
    sub('(lambda h, t: (None if h is None else bool(h), t))(*fn(s)) for s in SEEDS}',
        '(lambda h, t: (None if h is None else bool(h), t))(*fn(s)) for s in ALL}')
    sub('"; the book is seed 42 "', '"; the book is v1 seed 42 "')
    path.write_text(t)


def run(root: Path, *args):
    env = {**os.environ, "PYTHONPATH": str(root), "PYTHONDONTWRITEBYTECODE": "1"}
    log = root / "logs" / (Path(args[0]).stem + ".log")
    log.parent.mkdir(exist_ok=True)
    with open(log, "w") as f:
        rc = subprocess.run([sys.executable, "-W", "ignore", *args], cwd=root, env=env,
                            stdout=f, stderr=subprocess.STDOUT).returncode
    if rc:
        print(log.read_text()[-3000:])
        raise SystemExit(f"{args[0]} failed (exit {rc}), see {log}")
    print(f"  {args[0]} ok")


def annotate(root: Path):
    """Name the v2 SVM source in every page file's Sources."""
    for rel in PUBLISHED:
        for p in sorted((root / rel).glob("*.json")):
            j = json.loads(p.read_text())
            j["meta"] = [{"label": "SVM", "value": NOTE}] + j["meta"]
            p.write_text(json.dumps(j, ensure_ascii=False))


def compare(root: Path) -> int:
    bad = 0
    for rel, pub in PUBLISHED.items():
        names = sorted(p.name for p in pub.glob("*.json"))
        if sorted(p.name for p in (root / rel).glob("*.json")) != names:
            raise RuntimeError(f"{rel}: file names differ from the published ones")
        for n in names:
            a, b = (json.loads((x / n).read_text())["rows"] for x in (pub, root / rel))
            diff = len(a) != len(b) or any(x != y for x, y in zip(a, b))
            bad += diff
            print(f"  {'DIFFERS' if diff else 'equal  '} {rel}/{n} ({len(a)} rows)")
    return bad


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--svm", choices=["v1", "v2"], required=True)
    a = ap.parse_args(argv)
    root = PAGES / a.svm
    build_tree(root, a.svm)
    patch_mean10(root / "analysis/seeds/mean10.py")
    run(root, "analysis/seeds/build_bundle.py")
    if a.svm == "v2":       # the replay proves these cells: no "not checked" reason
        p = root / "results/seeds/_bundle/metrics_long.csv"
        d = pd.read_csv(p, dtype=str, keep_default_na=False)
        k = (d.model == "svm") & (d.condition != "centralized") & d.reason.str.contains("client dropout not checked")
        d.loc[k, "reason"] = ""
        d.to_csv(p, index=False)
        print(f"  {int(k.sum())} SVM cells checked for lost clients by replay instead of run.log")
    for s in ("analysis/seeds/analyze.py", "analysis/seeds/export_dashboard.py", "analysis/seeds/mean10.py",
              "analysis/seeds/shap10.py", "analysis/ranking/rank_models.py", "analysis/ranking/export_page.py"):
        run(root, s)
    if a.svm == "v1":
        bad = compare(root)
        print(f"=== gate: {bad} page files differ from the published data")
        return 1 if bad else 0
    annotate(root)
    print("=== page data written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
