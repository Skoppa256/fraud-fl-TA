#!/usr/bin/env python3
"""RQ3: does the IID vs Non-IID direction hold across the ten training seeds?

    ~/miniconda3/envs/fraud-fl/bin/python analysis/rq3_seed_direction.py

Reanalysis of stored SHAP outputs; trains and explains nothing. The statistic, the
pairing and the per-seed test are imported from analysis/rq3_wilcoxon.py.

Reads   results/seeds/seed<N>/shap_v2/        every model, SVM v1 (sensitivity)
        v2/results/svm/shap_v2/seed<N>/       SVM v2 (main analysis)
Writes  results/rq3_seed_direction/{deltas.csv,summary.csv,REPORT.md}

delta = stat(IID) - stat(Dirichlet); delta > 0 is the published direction. The unit
of every over-seeds test is the seed. "consistent" = exact two-sided sign test
p < 0.05 (fixed before the data were read). A delta of exactly 0 is dropped from the
sign test, and its count is shown. A row that is missing, not "ok", undefined or
duplicated is never filled: its pair is excluded and listed.
"""
from __future__ import annotations

import contextlib
import io
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, false_discovery_control, wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import rq3_wilcoxon as W  # noqa: E402
from evaluation.results_paths import assert_writable  # noqa: E402

SEEDS_ROOT = ROOT / "results/seeds"
V2_ROOT = ROOT / "v2/results/svm/shap_v2"
OUT = ROOT / "results/rq3_seed_direction"
EXACT = {"kernel-exact-grouped"}
WEIGHTED, UNWEIGHTED = "weighted_between", "between_mean"
MODELS = ["lr", "svm", "ffd", "bert_fraud", "gbm", "fedxgbllr"]
KERNEL = ["ffd", "bert_fraud", "fedxgbllr"]
DATASETS = ["paysim", "creditcard", "baf"]
LABEL = {"lr": "LR", "svm": "SVM", "ffd": "FFD", "bert_fraud": "FT-Transformer", "gbm": "GBM",
         "fedxgbllr": "FedXGBllr", "paysim": "PaySim", "creditcard": "ULB", "baf": "BAF",
         "none": "no SMOTE", "smote": "SMOTE"}
MAIN_CELLS = [(d, m, a) for d in DATASETS for m in MODELS for a in ("none", "smote")
              if not (d == "baf" and a == "smote")]
EXACT_CELLS = [("paysim", m, a) for m in KERNEL for a in ("none", "smote")]
GATE = {"all six models": (30, 22, 0.023, 0.0017),
        "FFD, BERT, FedXGBllr (KernelSHAP)": (15, 13, 0.035, None)}
TRACKED = ["results/clean_summary.csv", "results/sweep", "results/logs", "results/models",
           "results/shap_v2", "results/seeds"]
ALL, LSG, KER = W.GROUPS


def die(msg):
    raise SystemExit(f"FATAL: {msg}")


def read(p: Path) -> pd.DataFrame:
    if not p.is_file():
        die(f"input not found: {p}")
    return pd.read_csv(p, keep_default_na=False)


def fed(d):
    return d[d.condition.isin(["iid", "dirichlet"])]


def load(seeds):
    """{(seed, 'v1'|'v2'): table}; stops unless SVM v2 is complete and on the same data."""
    out, cover = {}, []
    for s in seeds:
        v1 = read(SEEDS_ROOT / f"seed{s}/shap_v2/shap_summary_v2.csv")
        v2 = fed(read(V2_ROOT / f"seed{s}/shap_summary_v2.csv"))
        others, old = fed(v1[v1.model != "svm"]), fed(v1[v1.model == "svm"])
        key = ["dataset", "condition", "arm", "bg", "explainer"]
        same = lambda c, k: all(  # noqa: E731
            set(others[(others[k] == r[k].iloc[0]).all(axis=1)][c]) == {r[c].iloc[0]}
            for r in (v2.iloc[[i]] for i in range(len(v2))))
        full = (sorted(map(tuple, v2[key].values)) == sorted(map(tuple, old[key].values))
                and len(v2) == 11 and set(v2.model) == {"svm"} and (v2.status == "ok").all())
        ph, dh = same("partition_hash", ["dataset", "condition"]), same("data_hash", ["dataset"])
        cover.append({"seed": s, "rows": len(v1), "v2 cells": len(v2), "complete": full,
                      "partition": ph, "data": dh})
        out[s, "v1"] = v1
        out[s, "v2"] = pd.concat([v1[v1.model != "svm"], v2], ignore_index=True)
    if not all(c["complete"] and c["partition"] and c["data"] for c in cover):
        die("SVM v2 coverage:\n" + pd.DataFrame(cover).to_string())
    return out, cover


def deltas(table, cells, explainers, column):
    """Pairs of one seed through rq3_wilcoxon.pairs, plus a reason for every cell without one."""
    t = table[(table.bg == "local") & table.explainer.isin(explainers)
              & table.condition.isin(["iid", "dirichlet"])]
    ok, why = [], {}
    for ds, m, a in cells:
        for c in ("iid", "dirichlet"):
            r = t[(t.dataset == ds) & (t.model == m) & (t.arm == a) & (t.condition == c)]
            if len(r) != 1:
                reason = f"{c}: {len(r)} rows"
            elif r.status.iloc[0] != "ok":
                reason = f"{c}: status {r.status.iloc[0]} ({r.note.iloc[0]})"
            elif not np.isfinite(pd.to_numeric(r[column], errors="coerce").iloc[0]):
                reason = f"{c}: {column} = {r[column].iloc[0]}"
            else:
                ok.append(r)
                continue
            why[ds, m, a] = "; ".join(filter(None, [why.get((ds, m, a)), reason]))
    with contextlib.redirect_stdout(io.StringIO()):
        p = W.pairs(pd.concat(ok), column, explainers)
    extra = set(p.index) - set(cells)
    if extra or len(p) + len(why) != len(cells):
        die(f"pairing mismatch: {len(p)} pairs + {len(why)} excluded != {len(cells)}; extra {extra}")
    p["delta"] = (p["iid"] - p["dirichlet"]).round(6)
    return p, why


def over_seeds(x: pd.Series) -> dict:
    """Sign test, Wilcoxon (both two-sided, unit = seed) and spread of one value per seed."""
    x = x.dropna()
    pos, neg = int((x > 0).sum()), int((x < 0).sum())
    p = binomtest(pos, pos + neg).pvalue if pos + neg else float("nan")
    w = wilcoxon(x).pvalue if pos + neg else float("nan")
    lab = ("not consistent" if not p < 0.05 else
           "consistent: Dirichlet lower" if pos > neg else "consistent: IID lower")
    return {"n_seeds": len(x), "n_pos": pos, "n_zero": len(x) - pos - neg, "sign_p": p,
            "wilcoxon_p": w, "median": x.median(), "min": x.min(), "max": x.max(),
            "q1": x.quantile(.25), "q3": x.quantile(.75), "label": lab}


def snapshot():
    return {str(p): (p.stat().st_size, p.stat().st_mtime_ns)
            for r in ("results/seeds", "results/shap_v2", "results/clean_summary.csv", "results/sweep",
                      "results/logs", "results/models", "v2/results")
            for p in ([ROOT / r] if (ROOT / r).is_file() else (ROOT / r).rglob("*")) if p.is_file()}


def md(rows, cols):
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    return "\n".join(out + ["| " + " | ".join(str(r[c]) for c in cols) + " |" for r in rows])


f4 = lambda v: f"{v:+.4f}"  # noqa: E731
pf = lambda v: "n/a" if v != v else f"{v:.4f}" if v >= 1e-4 else f"{v:.1e}"  # noqa: E731
cell = lambda k: {"Dataset": LABEL[k[0]], "Model": LABEL[k[1]], "Arm": LABEL[k[2]]}  # noqa: E731


def stat_cols(r):
    z = f" ({r['n_zero']} zero)" if r["n_zero"] else ""
    return {"Seeds Δ>0": f"{r['n_pos']}/{r['n_seeds']}{z}", "Sign p": pf(r["sign_p"]),
            "Wilcoxon p": pf(r["wilcoxon_p"]), "Median Δ": f4(r["median"]),
            "Range": f"{f4(r['min'])} to {f4(r['max'])}", "Label": r["label"]}


def main():
    assert_writable(OUT)
    before = snapshot()
    found = sorted(int(p.parents[1].name[4:]) for p in SEEDS_ROOT.glob("seed*/shap_v2/shap_summary_v2.csv"))
    if len(found) != 10 or 42 not in found:
        die(f"expected 10 seeds including 42, found {found}")
    tables, cover = load(found)

    # ---- gate: the book's seed-42 numbers (SVM v1)
    p42, why = deltas(tables[42, "v1"], MAIN_CELLS, W.MAIN_EXPLAINERS, WEIGHTED)
    gate = {g: W.group_test(p42, g) for g in GATE}
    for g, (n, k, mean, p) in GATE.items():
        t = gate[g]
        if (t["pairs"], t["decreases"], round(t["mean_decrease"], 3)) != (n, k, mean) or \
                (p is not None and round(t["p"], 4) != p):
            die(f"reproduction gate, {g}: expected {GATE[g]}, got {t}")

    # ---- deltas
    rec, P, missing = [], {}, []
    for s in found:
        for v in ("v2", "v1"):
            for tier, cells, ex in (("main", MAIN_CELLS, W.MAIN_EXPLAINERS), ("exact", EXACT_CELLS, EXACT)):
                got = {c: deltas(tables[s, v], cells, ex, c) for c in (WEIGHTED, UNWEIGHTED)}
                for c in got:
                    P[s, v, tier, c] = got[c][0]
                for k in cells:
                    if v == "v1" and k[1] != "svm":
                        continue  # identical rows: only SVM differs between v1 and v2
                    row = {"seed": s, "dataset": k[0], "model": k[1], "arm": k[2], "tier": tier,
                           "svm_version": v if k[1] == "svm" else "n/a"}
                    for c, nm in ((WEIGHTED, ""), (UNWEIGHTED, "_unweighted")):
                        q = got[c][0]
                        a, b, d = q.loc[k, ["iid", "dirichlet", "delta"]] if k in q.index else [np.nan] * 3
                        row |= {f"stat_IID{nm}": a, f"stat_Dirichlet{nm}": b, f"delta{nm}": d}
                        if k in got[c][1]:
                            missing.append({"Seed": s, **cell(k), "Tier": tier, "SVM": row["svm_version"],
                                            "Statistic": c, "Reason": got[c][1][k]})
                    row["status"] = "; ".join(f"{c}: {got[c][1][k]}" for c in got if k in got[c][1]) or "ok"
                    rec.append(row)
            print(f"seed {s:>4} SVM {v}: {len(tables[s, v])} rows, "
                  f"{len(P[s, v, 'main', WEIGHTED])} main pairs, {len(P[s, v, 'exact', WEIGHTED])} exact pairs")

    def wide(v, tier, c):  # rows = seeds, columns = pair cells
        return pd.DataFrame({s: P[s, v, tier, c]["delta"] for s in found}).T

    # ---- A
    A = {v: [{"seed": s, **{g: W.group_test(P[s, v, "main", WEIGHTED], g) for g in W.GROUPS}} for s in found]
         for v in ("v2", "v1")}

    # ---- B, C, D, E
    summ = []
    scopes = [("B", "overall", "all", lambda k: True)]
    scopes += [("C", "dataset", d, lambda k, d=d: k[0] == d) for d in DATASETS]
    scopes += [("C", "model", m, lambda k, m=m: k[1] == m) for m in MODELS]
    scopes += [("C", "arm", a, lambda k, a=a: k[2] == a) for a in ("none", "smote")]
    for v in ("v2", "v1"):
        for c in (WEIGHTED, UNWEIGHTED):
            x = wide(v, "main", c)
            for sec, by, g, keep in scopes:
                sub = x[[k for k in x.columns if keep(k)]]
                summ.append({"section": sec, "svm": v, "statistic": c, "by": by, "group": g,
                             "n_cells": sub.shape[1], **over_seeds(sub.mean(axis=1))})
            if c == WEIGHTED:
                D = [{"section": "D", "svm": v, "statistic": c, "by": "cell", "group": "/".join(k), "key": k,
                      "n_cells": 1, **over_seeds(x[k])} for k in x.columns]
                for r, q in zip(D, false_discovery_control([r["sign_p"] for r in D])):
                    r["sign_p_bh"] = float(q)
                summ += D
    x = wide("v2", "exact", WEIGHTED)
    summ += [{"section": "E", "svm": "n/a", "statistic": WEIGHTED, "by": "cell", "group": "/".join(k),
              "key": k, "n_cells": 1, **over_seeds(x[k])} for k in EXACT_CELLS]
    summ.append({"section": "E", "svm": "n/a", "statistic": WEIGHTED, "by": "overall", "group": "all",
                 "n_cells": x.shape[1], **over_seeds(x.mean(axis=1))})

    # ---- E: max |client0 - client1| of the stored per-client mean |SHAP|
    R = {}
    for s in found:
        for k in EXACT_CELLS:
            gap = {}
            for c in ("iid", "dirichlet"):
                d = SEEDS_ROOT / f"seed{s}/shap_v2/paysim_exact/grouped/paysim/{k[1]}/{c}_{k[2]}"
                t = read(d / "importance_per_client_seed.csv")
                if len(t) != 9 or not (t.client_0_s11 == t.client_0_s22).all() or \
                        not (t.client_1_s11 == t.client_1_s22).all():
                    die(f"not an exact-tier file (9 features, identical seeds): {d}")
                gap[c] = float((t.client_0_s11 - t.client_1_s11).abs().max())
            if not gap["iid"] > 0:
                die(f"zero IID gap: seed {s}, {k}")
            R[s, k] = gap["dirichlet"] / gap["iid"]
    for k in EXACT_CELLS:
        r = pd.Series([R[s, k] for s in found])
        summ.append({"section": "E-ratio", "svm": "n/a", "statistic": "max_gap_ratio_dirichlet_over_iid",
                     "by": "cell", "group": "/".join(k), "key": k, "n_cells": 1, "n_seeds": len(r),
                     "n_pos": int((r > 1).sum()), "n_zero": int((r == 1).sum()), "median": r.median(),
                     "min": r.min(), "max": r.max(), "q1": r.quantile(.25), "q3": r.quantile(.75)})

    def pick(sec, v="v2", c=WEIGHTED, by=None):
        return [r for r in summ if r["section"] == sec and r["svm"] == v and r["statistic"] == c
                and by in (None, r["by"])]

    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rec).to_csv(OUT / "deltas.csv", index=False)
    S = pd.DataFrame([{k: v for k, v in r.items() if k != "key"} for r in summ])
    S.to_csv(OUT / "summary.csv", index=False)

    # ---- freeze check
    changed = [k for k, v in snapshot().items() if before.get(k) != v] + \
        [k for k in before if not Path(k).is_file()]
    git = lambda *a: subprocess.run(["git", *a, "--", *TRACKED], cwd=ROOT, capture_output=True,  # noqa: E731
                                    text=True, check=True).stdout.strip()
    diff, status = git("diff", "HEAD", "--stat"), git("status", "--short")
    if changed or diff or status:
        die(f"freeze check: changed {changed[:5]}; diff {diff!r}; status {status!r}")

    # ---- report
    L = ["# RQ3: IID vs Non-IID direction across ten seeds", "",
         "Δ = stat(IID) − stat(Dirichlet). Δ > 0 means between-client agreement is lower under Dirichlet, "
         "the published direction. Main analysis: SVM v2. Sensitivity: SVM v1. All other models are the same "
         "in both. Generated by `analysis/rq3_seed_direction.py`.", "",
         "**Consistency rule, fixed before the results were read:** a direction is *consistent* if the exact "
         "two-sided sign test over seeds gives p < 0.05. With 10 nonzero seeds that needs at least 9 in one "
         "direction. A Δ of exactly 0 is dropped from the sign test and shown as \"zero\". The unit is the "
         "seed. Over-seeds p-values are two-sided; the per-seed test in Table A is one-sided, as in the thesis. "
         "The stored statistics have 4 decimals.", "",
         "## 1. Step 0 facts and reproduction gate", "",
         "- **Primary statistic:** `weighted_between`, the magnitude-weighted between-client rank correlation.",
         "- **Pair:** same dataset, model and SMOTE arm, IID vs Dirichlet, local background.",
         "- **Pair cells:** 30 (6 models × 3 datasets × 2 arms, minus the 6 BAF SMOTE cells, which have no IID run).",
         "- **PaySim tiers:** exact-tier rows have `explainer = kernel-exact-grouped` (9 players, "
         "`nsamples = 510`). Sampled-tier rows have `explainer = kernel`.",
         "- **Tier in the main test:** sampled for PaySim. The exact tier is reported only in section 6.", "",
         "Seeds, rows and pairs:", "",
         md([{"Seed": c["seed"], "Rows in shap_summary_v2.csv": c["rows"],
              "Main pairs": len(P[c["seed"], "v2", "main", WEIGHTED]),
              "Exact pairs": len(P[c["seed"], "v2", "exact", WEIGHTED]), "SVM v2 cells": f"{c['v2 cells']}/11",
              "v2 partition_hash = other models": "yes", "v2 data_hash = other models": "yes"} for c in cover],
            ["Seed", "Rows in shap_summary_v2.csv", "Main pairs", "Exact pairs", "SVM v2 cells",
             "v2 partition_hash = other models", "v2 data_hash = other models"]), "",
         "Reproduction gate on seed 42, SVM v1 (the version the book prints): **passed**.", "",
         md([{"Group": g, "Expected (book)": f"{e[1]}/{e[0]}, mean {e[2]}" + (f", p {e[3]}" if e[3] else ""),
              "Obtained": f"{gate[g]['decreases']}/{gate[g]['pairs']}, mean {gate[g]['mean_decrease']:.4f}, "
                          f"p {pf(gate[g]['p'])}"} for g, e in GATE.items()],
            ["Group", "Expected (book)", "Obtained"]), "",
         "p is the one-sided Wilcoxon signed-rank test (H1: IID > Non-IID) across pairs.", "",
         "## 2. Table A: seed 42 in context", ""]
    for v, ttl in (("v2", "SVM v2 (main)"), ("v1", "SVM v1 (sensitivity)")):
        ks = [r[ALL]["decreases"] for r in A[v]]
        ms = [r[ALL]["mean_decrease"] for r in A[v]]
        i = found.index(42)
        L += [f"**{ttl}**", "",
              md([{"Seed": f"**{r['seed']}**" if r["seed"] == 42 else r["seed"],
                   "k of 30": f"{r[ALL]['decreases']}/{r[ALL]['pairs']}", "Mean Δ": f4(r[ALL]["mean_decrease"]),
                   "p": pf(r[ALL]["p"]), "KernelSHAP k, mean Δ, p":
                   f"{r[KER]['decreases']}/{r[KER]['pairs']}, {f4(r[KER]['mean_decrease'])}, {pf(r[KER]['p'])}",
                   "LR/SVM/GBM k, mean Δ, p":
                   f"{r[LSG]['decreases']}/{r[LSG]['pairs']}, {f4(r[LSG]['mean_decrease'])}, {pf(r[LSG]['p'])}"}
                  for r in A[v]],
                 ["Seed", "k of 30", "Mean Δ", "p", "KernelSHAP k, mean Δ, p", "LR/SVM/GBM k, mean Δ, p"]), "",
              f"Seed 42 ranks {1 + sum(k > ks[i] for k in ks)} of 10 on k "
              f"({ks.count(ks[i]) - 1} other seeds tied) and {1 + sum(m > ms[i] for m in ms)} of 10 on mean Δ "
              f"(1 = largest). Seeds with one-sided p < 0.05: {sum(r[ALL]['p'] < .05 for r in A[v])} of 10.", ""]
    L += ["p-values here are per seed. Cells within a seed share one partition, so they are not independent.", "",
          "## 3. Overall, over seeds (B)", "",
          "Seed-level mean Δ over the 30 cells. Read with section 4, which splits it by dataset and model.", "",
          md([{"SVM": v + (" (main)" if v == "v2" else " (sensitivity)"), **stat_cols(pick("B", v)[0])}
              for v in ("v2", "v1")],
             ["SVM", "Seeds Δ>0", "Sign p", "Wilcoxon p", "Median Δ", "Range", "Label"]), "",
          "## 4. Per dataset, model and SMOTE arm (C)", ""]
    ccols = ["Group", "Cells", "Seeds Δ>0", "Sign p", "Wilcoxon p", "Median Δ", "Range", "Label"]
    for v, ttl in (("v2", "SVM v2 (main)"), ("v1", "SVM v1 (sensitivity; only groups that contain SVM)")):
        L += [f"**{ttl}**", "", md([{"Group": LABEL[r["group"]], "Cells": r["n_cells"], **stat_cols(r)}
                                   for r in pick("C", v) if v == "v2" or r["by"] != "model" or r["group"] == "svm"],
                                  ccols), ""]
    L += ["The SMOTE arm has no BAF cells, so the two arms cover different datasets.", "",
          "## 5. The 30 pair cells (D), sorted by median Δ", "",
          "BH p is the sign-test p adjusted across the 30 cells (Benjamini–Hochberg). The label uses the "
          "unadjusted sign p. With 10 seeds the smallest possible two-sided sign p is 0.002.", ""]
    dcols = ["Dataset", "Model", "Arm", "Seeds Δ>0", "Sign p", "BH p", "Wilcoxon p", "Median Δ", "IQR", "Label"]
    drow = lambda r: {**cell(r["key"]), **stat_cols(r), "BH p": pf(r.get("sign_p_bh", float("nan"))),  # noqa: E731
                      "IQR": f"{f4(r['q1'])} to {f4(r['q3'])}"}
    for v, ttl in (("v2", "SVM v2 (main)"), ("v1", "SVM v1 cells (sensitivity; BH over the 30 cells with v1)")):
        rows = sorted(pick("D", v), key=lambda r: -r["median"])
        L += [f"**{ttl}**", "", md([drow(r) for r in rows if v == "v2" or r["key"][1] == "svm"], dcols), ""]
        if v == "v2":
            n = lambda t: sum(r["label"] == t for r in rows)  # noqa: E731
            L += [f"Labels: {n('consistent: Dirichlet lower')} consistent with Dirichlet lower, "
                  f"{n('consistent: IID lower')} consistent with IID lower, {n('not consistent')} not consistent. "
                  f"BH-adjusted p < 0.05: {sum(r['sign_p_bh'] < .05 for r in rows)} of 30.", ""]
    L += ["## 6. PaySim exact tier (E)", "", "Grouped exact KernelSHAP, zero estimator noise. No SVM here.", "",
          md([drow(r) for r in sorted(pick("E", "n/a", by="cell"), key=lambda r: -r["median"])],
             [c for c in dcols if c != "BH p"]), "", "Seed-level mean Δ over the 6 cells:", "",
          md([stat_cols(pick("E", "n/a", by="overall")[0])],
             ["Seeds Δ>0", "Sign p", "Wilcoxon p", "Median Δ", "Range", "Label"]), "",
          "**Max |client₀ − client₁| gap, Dirichlet / IID ratio.** Computed from the stored per-client mean |SHAP| "
          "per feature (`importance_per_client_seed.csv`), not from raw per-row values, which are not stored. "
          "A ratio above 1 means a larger gap under Dirichlet.", "",
          md([{"Seed": s, **{f"{LABEL[k[1]]}, {LABEL[k[2]]}": f"{R[s, k]:.2f}" for k in EXACT_CELLS}} for s in found]
             + [{"Seed": t, **{f"{LABEL[r['key'][1]]}, {LABEL[r['key'][2]]}": g(r) for r in summ
                               if r["section"] == "E-ratio"}}
                for t, g in (("Median", lambda r: f"{r['median']:.2f}"),
                             ("Seeds > 1", lambda r: f"{r['n_pos']}/{r['n_seeds']}"))],
             ["Seed"] + [f"{LABEL[k[1]]}, {LABEL[k[2]]}" for k in EXACT_CELLS]), "",
          "## 7. Weighted vs unweighted (F)", "",
          "Unweighted statistic: `between_mean`, the between-client Spearman. SVM v2.", ""]
    fr = []
    for a, b in zip(pick("B") + pick("C"), pick("B", c=UNWEIGHTED) + pick("C", c=UNWEIGHTED)):
        assert a["group"] == b["group"]
        fr.append({"Group": LABEL.get(a["group"], "Overall"), "Weighted Δ>0": stat_cols(a)["Seeds Δ>0"],
                   "Weighted median Δ": f4(a["median"]), "Weighted label": a["label"],
                   "Unweighted Δ>0": stat_cols(b)["Seeds Δ>0"], "Unweighted sign p": pf(b["sign_p"]),
                   "Unweighted Wilcoxon p": pf(b["wilcoxon_p"]), "Unweighted median Δ": f4(b["median"]),
                   "Unweighted label": b["label"], "Label differs": "yes" if a["label"] != b["label"] else "no"})
    dif = [r["Group"] for r in fr if r["Label differs"] == "yes"]
    L += [md(fr, list(fr[0])), "", f"Labels differ for: {', '.join(dif) or 'none'}.", "", "## 8. Missing data (G)", "",
          md(missing, list(missing[0])) if missing else
          f"No Δ is missing: every seed has {len(MAIN_CELLS)} of {len(MAIN_CELLS)} main pairs and "
          f"{len(EXACT_CELLS)} of {len(EXACT_CELLS)} exact pairs, for both statistics and both SVM versions.", "",
          "The 6 BAF SMOTE cells (one per model) are outside the 30 in every seed: BAF has no IID run with SMOTE.", "",
          "## 9. Freeze check", "",
          f"- `git diff HEAD --stat` and `git status --short` on {', '.join(f'`{t}`' for t in TRACKED)}: empty.",
          f"- Size and modification time of all {len(before)} files in those paths and in `v2/results/` are the same "
          "before and after this run. No file was added or removed, including under `results/seeds/` "
          "(which git ignores).", ""]
    (OUT / "REPORT.md").write_text("\n".join(L))
    print(f"gate passed; freeze check clean over {len(before)} files; wrote {OUT.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
