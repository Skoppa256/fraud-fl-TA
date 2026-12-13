"""RQ3 (SHAP stability) across the ten seeds: data for the SHAP-only page.

    ~/miniconda3/envs/fraud-fl/bin/python analysis/seeds/shap10.py \
        [--rq3-exclude 7:baf/bert_fraud/dirichlet_smote]

Reads (never writes):
    results/seeds/seed<N>/shap_v2/shap_summary_v2.csv     66 main federated cells per seed
    results/seeds/_mean10/page/{claims,cells,features}.json   (analysis/seeds/mean10.py)
Writes results/shap10/page/*.json as {rows, meta}.

- agree.json: weighted and unweighted between-client rank correlation, Kuncheva and
  Jaccard@5 per seed and main federated cell. An excluded cell has no values and says why.
- wilcoxon.json: the BAB 4 §4.3.2 test per seed, exactly as analysis/rq3_wilcoxon.py
  (one-sided Wilcoxon, H1 IID > Non-IID on weighted_between, 30 pairs; KernelSHAP 15;
  LR/SVM/GBM 15), plus the same test on the ten-seed mean of each cell.
- claims / cells / features: the RQ3 rows of the ten-seed means page (Kesimpulan 3
  claims, the seven RQ3 tables, top features), copied from mean10.py's output.
An excluded cell must be named on the command line; it is never filled.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[2]
SEEDS = [1, 2, 3, 4, 5, 6, 7, 42, 123, 2024]
MEAN10 = ROOT / "results/seeds/_mean10/page"
OUT = ROOT / "results/shap10/page"
MAIN = {"linear", "tree", "kernel"}
KERNEL = {"ffd", "bert_fraud", "fedxgbllr"}
GROUPS = {"all": None, "kernel": lambda m: m in KERNEL, "lsg": lambda m: m not in KERNEL}
GROUP_LABEL = {"all": "All six models", "kernel": "FFD, FT-Transformer, FedXGBllr (KernelSHAP)",
               "lsg": "LR, SVM, GBM (LinearSHAP / TreeSHAP)"}
LABEL = {"lr": "LR", "svm": "SVM", "ffd": "FFD", "bert_fraud": "FT-Transformer", "gbm": "GBM", "fedxgbllr": "FedXGBllr"}
DS = {"paysim": "PaySim", "creditcard": "ULB", "baf": "BAF"}
COND = {"iid": "IID", "dirichlet": "Non-IID"}
METRICS = ["weighted_between", "between_mean", "kuncheva", "jaccard_at5"]


def fail(msg):
    sys.exit(f"shap10: {msg}")


def clean(v):
    if isinstance(v, (float, np.floating)):
        v = float(v)
        return None if math.isnan(v) or math.isinf(v) else v
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.bool_):
        return bool(v)
    return v


def load(excl):
    frames = []
    for s in SEEDS:
        p = ROOT / f"results/seeds/seed{s}/shap_v2/shap_summary_v2.csv"
        if not p.is_file():
            fail(f"missing {p}")
        d = pd.read_csv(p)
        d = d[(d.bg == "local") & d.explainer.isin(MAIN) & d.condition.isin(["iid", "dirichlet"])].copy()
        if len(d) != 66:
            fail(f"{p}: expected 66 main federated cells, found {len(d)}")
        if (d.status != "ok").any():
            fail(f"{p}: status not ok in {d[d.status != 'ok'][['dataset', 'model', 'condition', 'arm']].values.tolist()}")
        d["seed"] = s
        d["excluded"] = ""
        for (ds, m, cond, arm) in excl.get(s, ()):
            k = (d.dataset == ds) & (d.model == m) & (d.condition == cond) & (d.arm == arm)
            if k.sum() != 1:
                fail(f"--rq3-exclude {s}:{ds}/{m}/{cond}_{arm}: no such cell")
            d.loc[k, METRICS] = np.nan
            d.loc[k, "excluded"] = "recomputing: built from a model that lost clients"
        for c in METRICS:
            d[c] = pd.to_numeric(d[c], errors="coerce")
        bad = d[(d.excluded == "") & d[METRICS].isna().any(axis=1)]
        if len(bad):
            fail(f"seed {s}: undefined metric in {bad[['dataset', 'model', 'condition', 'arm']].values.tolist()}")
        frames.append(d)
    return pd.concat(frames, ignore_index=True)


def test(frame) -> list[dict]:
    """rq3_wilcoxon.py's test on one table of cells (one seed, or the seed means)."""
    p = frame.pivot_table(index=["dataset", "model", "arm"], columns="condition",
                          values="weighted_between", aggfunc="first").dropna()
    out = []
    for g, keep in GROUPS.items():
        q = p if keep is None else p[[keep(m) for m in p.index.get_level_values("model")]]
        drop = q["iid"] - q["dirichlet"]
        r = wilcoxon(q["iid"], q["dirichlet"], alternative="greater")
        out.append({"group": g, "group_label": GROUP_LABEL[g], "pairs": int(len(q)),
                    "decreases": int((drop > 0).sum()), "mean_decrease": float(drop.mean()),
                    "W": float(r.statistic), "p": float(r.pvalue), "sig": bool(r.pvalue < 0.05)})
    return out


def meta_for(*paths, extra=()):
    m = [{"label": p.relative_to(ROOT).as_posix(), "value": p.read_text(), "type": "code", "lang": "python"} for p in paths]
    return m + list(extra)


def write(name, rows, meta):
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [{k: clean(v) for k, v in r.items()} for r in rows]
    (OUT / f"{name}.json").write_text(json.dumps({"rows": rows, "meta": meta}, ensure_ascii=False))
    print(f"{name}: {len(rows)} rows")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rq3-exclude", action="append", default=[])
    a = ap.parse_args()
    excl = {}
    for x in a.rq3_exclude:
        for item in x.split(","):
            s, cell = item.split(":", 1)
            ds, m, ca = cell.split("/")
            cond, arm = ca.rsplit("_", 1)
            excl.setdefault(int(s), set()).add((ds, m, cond, arm))
    excl_txt = "; ".join(f"seed {s}: " + ", ".join("/".join((d, m, f"{c}_{r}")) for d, m, c, r in sorted(v))
                         for s, v in sorted(excl.items())) or "none"
    d = load(excl)
    here = Path(__file__)
    src = {"label": "Input", "value": "results/seeds/seed<N>/shap_v2/shap_summary_v2.csv, N = " + ", ".join(map(str, SEEDS))}
    left = {"label": "RQ3 cells left out", "value": excl_txt}

    # agreement per seed and cell
    rows = []
    for r in d.itertuples():
        rows.append({"id": f"{r.seed}|{r.dataset}|{r.model}|{r.condition}|{r.arm}", "seed": str(r.seed),
                     "dataset": DS[r.dataset], "model": LABEL[r.model], "entry": r.model,
                     "condition": COND[r.condition], "arm": "SMOTE" if r.arm == "smote" else "tanpa SMOTE",
                     "explainer": r.explainer, **{c: getattr(r, c) for c in METRICS}, "excluded": r.excluded})
    write("agree", rows, meta_for(here, extra=[src, left]))

    # per-seed and mean-of-seeds Wilcoxon
    rows = []
    for s in SEEDS:
        for t in test(d[d.seed == s]):
            rows.append({"id": f"{s}|{t['group']}", "seed": str(s), **t})
    means = d.groupby(["dataset", "model", "condition", "arm"], as_index=False)["weighted_between"].mean()
    for t in test(means):
        rows.append({"id": f"mean|{t['group']}", "seed": "mean", **t})
    write("wilcoxon", rows, meta_for(here, ROOT / "analysis/rq3_wilcoxon.py", extra=[src, left]))

    # RQ3 rows of the ten-seed means page
    for name, keep in (("claims", lambda r: str(r["id"]).startswith("K3")),
                       ("cells", lambda r: str(r["table"]).startswith("tab-4-rq3")),
                       ("features", lambda r: True)):
        f = MEAN10 / f"{name}.json"
        if not f.is_file():
            fail(f"missing {f}: run analysis/seeds/mean10.py first")
        j = json.loads(f.read_text())
        sub = [r for r in j["rows"] if keep(r)]
        if not sub:
            fail(f"{f}: no RQ3 rows")
        write(name, sub, j["meta"])


if __name__ == "__main__":
    main()
