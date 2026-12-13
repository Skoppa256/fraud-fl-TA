#!/usr/bin/env python3
"""Partition metric vs result swings, 10 seeds. Reads results/seeds/_bundle/*.csv only.

    python analysis/seeds/analyze.py

The tests and their verdict rules were fixed beforehand in docs/predictions-seeds.md.
Writes into results/seeds/_bundle/ (gitignored): effects.csv, correlations.csv,
pooled.csv, slopes.csv, mediation.csv, ranks.csv, concordance.csv, findings.json.
"""

from __future__ import annotations

import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis" / "seeds"))
import partition_metrics as PM  # noqa: E402

B = ROOT / "results" / "seeds" / "_bundle"
DS = ["baf", "creditcard", "paysim"]
MODELS = ["gbm", "fedxgbllr", "lr", "svm", "ffd", "bert_fraud"]
PARADIGM = {"gbm": "best_model", "fedxgbllr": "tree_ensemble", "lr": "fedavg", "svm": "fedavg",
            "ffd": "acc_weighted", "bert_fraud": "acc_weighted"}
PRIMARY = "amp_max"
# identical ranking within a dataset -> one test, named by the first (docs/predictions-seeds.md)
TWIN = {"synth_frac_max": "amp_max", "min_epv": "min_n_minority", "size_cv": "size_sd"}
METRICS = PM.MECHANISM + PM.GENERIC
DISTINCT = [m for m in METRICS if m not in TWIN]
GENERIC = [m for m in PM.GENERIC if m not in TWIN]

PERM = np.array(list(itertools.permutations(range(10))), dtype=np.int8)      # 10! = 3,628,800


def center(v):
    r = rankdata(v)
    return r - r.mean()


def rho_of(x, y):
    a, b = center(x), center(y)
    d = math.sqrt((a @ a) * (b @ b))
    return float(a @ b / d) if d > 0 else math.nan


def exact_p(x, y):
    """Exact two-sided permutation p of Spearman's rho: every ordering of the 10 (9) seeds."""
    n = len(x)
    a, b = center(x), center(y)
    if not (a @ a > 0 and b @ b > 0):
        return math.nan
    P = PERM if n == 10 else np.array(list(itertools.permutations(range(n))), dtype=np.int8)
    obs, hit = abs(a @ b), 0
    b32 = b.astype(np.float32)
    for i in range(0, len(P), 400_000):
        hit += int((np.abs(b32[P[i:i + 400_000]] @ a.astype(np.float32)) >= obs - 1e-3).sum())
    return hit / len(P)


def bh(p):
    p = np.asarray(p, float)
    ok = ~np.isnan(p)
    q = np.full(len(p), np.nan)
    v = p[ok]
    o = np.argsort(v)
    r = np.minimum.accumulate((v[o] * len(v) / np.arange(1, len(v) + 1))[::-1])[::-1]
    w = np.empty(len(v)); w[o] = np.minimum(r, 1)
    q[ok] = w
    return q


def slope(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    c = x - x.mean()
    return float(c @ y / (c @ c))


def main():
    M = pd.read_csv(B / "metrics_long.csv")
    if set(M.status) - {"ok", "not_run"}:
        sys.exit(f"analyze: unusable cells: {M.status.value_counts().to_dict()}")
    pm = pd.read_csv(B / "partition_metrics.csv")
    X = pm[pm.condition == "noniid"].set_index(["dataset", "seed"]).sort_index()
    seeds = sorted(M.seed.unique().tolist())
    assert len(seeds) == 10
    A = M[M.status == "ok"].set_index(["seed", "dataset", "model", "condition", "smote"])["test_auprc"]
    F = {"meta": {"seeds": seeds}}

    # ------------------------------------------------------------ effects
    E = []
    for d in DS:
        for m in MODELS:
            for s in seeds:
                for kind, (a, b) in {
                    "smote_noniid": ((s, d, m, "noniid", "none"), (s, d, m, "noniid", "smote")),
                    "smote_iid": ((s, d, m, "iid", "none"), (s, d, m, "iid", "smote")),
                    "noniid_none": ((s, d, m, "iid", "none"), (s, d, m, "noniid", "none")),
                    # BAF IID with SMOTE is the same run as without (a no-op), so its arm starts there
                    "noniid_smote": ((s, d, m, "iid", "none" if d == "baf" else "smote"),
                                     (s, d, m, "noniid", "smote")),
                }.items():
                    if b not in A.index or a not in A.index:
                        continue
                    u, v = A[a], A[b]
                    E.append([s, d, m, PARADIGM[m], kind, u, v, v - u, (v / u - 1) * 100, math.log(v / u)])
    E = pd.DataFrame(E, columns=["seed", "dataset", "model", "paradigm", "effect", "before", "after",
                                 "abs", "rel_pct", "log_ratio"])
    E.to_csv(B / "effects.csv", index=False)
    Y = {k: g.set_index("seed").log_ratio.reindex(seeds) for k, g in E.groupby(["effect", "dataset", "model"])}

    # ------------------------------------------------------------ correlations
    R = []
    for (eff, d, m), y in Y.items():
        if eff == "smote_iid":
            continue
        if y.isna().any():
            sys.exit(f"analyze: {eff} {d} {m} incomplete")
        for met in METRICS:
            x = X.loc[d].reindex(seeds)[met].to_numpy(float)
            yy = y.to_numpy()
            loo = {s: rho_of(np.delete(x, i), np.delete(yy, i)) for i, s in enumerate(seeds)}
            r = rho_of(x, yy)
            vals = [v for v in loo.values() if not math.isnan(v)]
            far = max(loo, key=lambda s: abs(loo[s] - r)) if vals else None
            # a seed carries it: p < 0.05 with all ten, sign flips or the 9-seed line is missed without it
            p = exact_p(x, yy) if met in DISTINCT else math.nan
            R.append([eff, d, m, met, "primary" if met == PRIMARY else "twin" if met in TWIN else
                      "mechanism" if met in PM.MECHANISM else "generic", r, p,
                      min(vals) if vals else math.nan, max(vals) if vals else math.nan, far,
                      ",".join(str(s) for s in seeds if p < .05 and (loo[s] * r < 0 or abs(loo[s]) < 0.700))])
    R = pd.DataFrame(R, columns=["effect", "dataset", "model", "metric", "role", "rho", "p_exact",
                                 "loo_min", "loo_max", "loo_most_influential", "fails_without"])
    ex = (R.effect == "smote_noniid") & R.role.isin(["mechanism", "generic"])
    for eff in ("smote_noniid", "noniid_none", "noniid_smote"):      # one family per outcome
        k = (R.effect == eff) & R.role.isin(["mechanism", "generic"])
        R.loc[k, "q_bh"] = bh(R.loc[k, "p_exact"])
    for tw, base in TWIN.items():       # twins share the test
        k = ["effect", "dataset", "model"]
        src = R[R.metric == base].set_index(k)
        i = R.metric == tw
        for c in ("p_exact", "q_bh"):
            R.loc[i, c] = [src.loc[t, c] for t in R.loc[i, k].itertuples(index=False, name=None)]
        a = R.loc[i].set_index(k).rho; b = src.rho
        assert np.allclose(a, b.reindex(a.index), equal_nan=True), tw
    R.to_csv(B / "correlations.csv", index=False)

    # ------------------------------------------------------------ pooled: ranks within dataset
    rng = np.random.default_rng(20261208)
    T = []
    for m in MODELS:
        for met in DISTINCT:
            xs = [center(X.loc[d].reindex(seeds)[met]) for d in DS]
            ys = [center(Y[("smote_noniid", d, m)]) for d in DS]
            x, y = np.concatenate(xs), np.concatenate(ys)
            den = math.sqrt((x @ x) * (y @ y))
            r = x @ y / den
            null = np.zeros(100_000)
            for a, b in zip(xs, ys):
                null += rng.permuted(np.tile(b, (100_000, 1)), axis=1) @ a
            p = (1 + (np.abs(null) >= abs(x @ y) - 1e-9).sum()) / 100_001
            T.append([m, met, r, p])
    T = pd.DataFrame(T, columns=["model", "metric", "rho", "p_perm"])
    k = T.metric != PRIMARY
    T.loc[k, "q_bh"] = bh(T.loc[k, "p_perm"])
    T.to_csv(B / "pooled.csv", index=False)

    # ------------------------------------------------------------ slopes, cliff
    L = []
    for d in DS:
        lx = np.log10(X.loc[d].reindex(seeds)[PRIMARY].to_numpy(float))
        for m in MODELS:
            y = Y[("smote_noniid", d, m)].to_numpy()
            b = slope(lx, y); a = y.mean() - b * lx.mean()
            sst = ((y - y.mean()) ** 2).sum()
            r2 = 1 - ((y - a - b * lx) ** 2).sum() / sst if sst > 0 else math.nan
            o = np.argsort(lx); best = None
            for c in range(2, 9):                # at least two seeds each side
                l, h = y[o[:c]], y[o[c:]]
                sse = ((l - l.mean()) ** 2).sum() + ((h - h.mean()) ** 2).sum()
                if best is None or sse < best[0]:
                    best = (sse, c, 10 ** lx[o[c - 1]], 10 ** lx[o[c]], l.mean(), h.mean())
            no42 = [i for i, s in enumerate(seeds) if s != 42]
            L.append([d, m, PARADIGM[m], b, a, r2, 1 - best[0] / sst if sst > 0 else math.nan, best[1],
                      best[2], best[3], best[4], best[5], slope(lx[no42], y[no42])])
    L = pd.DataFrame(L, columns=["dataset", "model", "paradigm", "slope", "intercept", "r2_line", "r2_step",
                                 "n_below", "step_lo", "step_hi", "mean_below", "mean_above", "slope_no42"])
    L.to_csv(B / "slopes.csv", index=False)

    # ------------------------------------------------------------ mediation
    W = pd.read_csv(B / "client_weights.csv")
    W = W[W.condition == "noniid"]
    D = []
    for d in DS:
        for s in seeds:
            c = int(X.loc[(d, s), "amp_max_client"])
            for m in ("ffd", "bert_fraud"):
                g = W[(W.seed == s) & (W.dataset == d) & (W.model == m) & (W.client_id == c)]
                sm, no = g[g.smote == "smote"], g[g.smote == "none"]
                f = lambda q, col: float(q[q["round"] == 20][col].iloc[0])
                assert len(sm) == 20 and len(no) == 20
                D.append([s, d, m, c, X.loc[(d, s), PRIMARY], X.loc[(d, s), "amp_max_client_share"],
                          f(sm, "weight"), f(no, "weight"), f(sm, "local_auprc"), f(no, "local_auprc"),
                          Y[("smote_noniid", d, m)][s]])
    D = pd.DataFrame(D, columns=["seed", "dataset", "model", "client_id", "amp_max", "data_share",
                                 "weight_smote", "weight_none", "auprc_smote", "auprc_none", "log_ratio"])
    D["weight_per_share"] = D.weight_smote / D.data_share
    D.to_csv(B / "mediation.csv", index=False)
    F["mediation"] = {f"{d}/{m}": {"amp_vs_weight": rho_of(g.amp_max, g.weight_smote),
                                   "weight_vs_effect": rho_of(g.weight_smote, g.log_ratio),
                                   "share_vs_effect": rho_of(g.data_share, g.log_ratio),
                                   "amp_vs_share": rho_of(g.amp_max, g.data_share),
                                   "amp_vs_local_auprc": rho_of(g.amp_max, g.auprc_smote),
                                   "local_auprc_vs_effect": rho_of(g.auprc_smote, g.log_ratio)}
                      for (d, m), g in D.groupby(["dataset", "model"])}

    # ------------------------------------------------------------ rankings
    K, C = [], []
    for d in DS:
        for cond in ("centralized", "iid", "noniid"):
            for arm in ("none", "smote"):
                if d == "baf" and arm == "smote" and cond != "noniid":
                    continue
                ms = [("xgb" if m == "fedxgbllr" and cond == "centralized" else m) for m in MODELS]
                T2 = np.array([[A[(s, d, m, cond, arm)] for m in ms] for s in seeds])
                rk = np.array([rankdata(-t) for t in T2])
                for i, s in enumerate(seeds):
                    for j, m in enumerate(ms):
                        K.append([d, cond, arm, s, m, T2[i, j], rk[i, j]])
                tot = rk.sum(0)
                W_ = 12 * ((tot - tot.mean()) ** 2).sum() / (len(seeds) ** 2 * (len(ms) ** 3 - len(ms)))
                ref = rk[seeds.index(42)]
                top = ms[int(np.argmin(ref))]
                C.append([d, cond, arm, W_, int((rk == ref).all(1).sum()), top,
                          int((rk[:, ms.index(top)] == 1).sum()),
                          ms[int(np.argmin(tot))], float(np.mean([rho_of(ref, r) for i, r in enumerate(rk) if seeds[i] != 42]))])
    pd.DataFrame(K, columns=["dataset", "condition", "smote", "seed", "model", "auprc", "rank"]).to_csv(B / "ranks.csv", index=False)
    C = pd.DataFrame(C, columns=["dataset", "condition", "smote", "kendall_w", "seeds_same_full_order_as_42",
                                 "best_at_42", "seeds_best_at_42_is_best", "best_overall", "mean_rho_with_42"])
    C.to_csv(B / "concordance.csv", index=False)

    # ------------------------------------------------------------ verdicts (BAF Non-IID)
    g = R[(R.effect == "smote_noniid") & (R.dataset == "baf")].set_index(["metric", "model"])
    h1 = {m: {"rho": g.loc[(PRIMARY, m), "rho"], "p": g.loc[(PRIMARY, m), "p_exact"]} for m in MODELS}
    good = [m for m in ("ffd", "bert_fraud") if h1[m]["rho"] < 0 and h1[m]["p"] < .05]
    F["H1"] = {"per_model": h1, "verdict": ["refuted", "partly", "confirmed"][len(good)]}
    s_ = L[L.dataset == "baf"].groupby("paradigm").slope.mean().to_dict()
    order = sorted(s_, key=lambda p: -abs(s_[p]))
    full = order == ["acc_weighted", "fedavg", "tree_ensemble", "best_model"]
    conf = full and s_["acc_weighted"] < 0 and abs(s_["best_model"]) < .05
    F["H2"] = {"slopes": s_, "order": order, "verdict": "confirmed" if conf else
               "partly" if order[0] == "acc_weighted" and order[-1] == "best_model" else "refuted"}
    mean_abs = {k: float(np.mean([abs(g.loc[(k, m), "rho"]) for m in ("ffd", "bert_fraud")])) for k in METRICS}
    bestg = max(GENERIC, key=mean_abs.get)
    F["H3"] = {"mean_abs_rho": mean_abs, "best_generic": bestg,
               "verdict": "confirmed" if mean_abs[PRIMARY] > mean_abs[bestg] else "refuted"}
    no = [s for s in seeds if s != 42]
    x9 = X.loc["baf"].reindex(no)[PRIMARY].to_numpy(float)
    h4 = {m: {"rho": rho_of(x9, Y[("smote_noniid", "baf", m)].reindex(no).to_numpy()),
              "p": exact_p(x9, Y[("smote_noniid", "baf", m)].reindex(no).to_numpy())} for m in ("ffd", "bert_fraud")}
    good9 = [m for m in h4 if h4[m]["rho"] < 0 and h4[m]["p"] < .05]
    F["H4"] = {"per_model": h4, "verdict": "confirmed" if sorted(good9) == sorted(good) else
               "refuted" if any(h4[m]["rho"] * h1[m]["rho"] < 0 for m in h4) else "partly"}
    # ------------------------------------------------------------ caveats found afterwards (post hoc)
    sn = L[L.dataset == "baf"].groupby("paradigm").slope_no42.mean().to_dict()
    F["H2"]["slopes_without_42"] = sn
    F["H2"]["order_without_42"] = sorted(sn, key=lambda p: -abs(sn[p]))
    pp = E[(E.effect == "smote_noniid") & (E.dataset == "baf")].groupby(["seed", "paradigm"]).log_ratio.mean().unstack()
    seq = pp[["best_model", "tree_ensemble", "fedavg", "acc_weighted"]].to_numpy()
    F["baf_paradigm_order_seeds"] = [int(s) for s, r in zip(pp.index, seq) if (np.diff(r) < 0).all()]
    F["baf_worst_paradigm"] = pp.idxmin(axis=1).to_dict()
    top3 = set(X.loc["baf"][PRIMARY].nlargest(3).index)
    F["top3_post_hoc"] = {"seeds": sorted(int(s) for s in top3),
                          "models_whose_3_worst_are_those": [m for m in MODELS if m != "gbm" and
                              set(Y[("smote_noniid", "baf", m)].nsmallest(3).index) == top3],
                          "chance_per_model": 1 / math.comb(10, 3)}
    F["bh"] = {"tests": int(R.loc[ex, "p_exact"].notna().sum()), "min_q": float(R.loc[ex, "q_bh"].min())}
    (B / "findings.json").write_text(json.dumps(F, indent=1, default=float))

    pd.set_option("display.width", 220, "display.max_rows", 400, "display.float_format", "{:.3f}".format)
    print(json.dumps({k: v for k, v in F.items() if k != "meta"}, indent=1, default=lambda v: round(float(v), 4)))
    print(E[(E.effect == "smote_noniid")].pivot_table(index=["dataset", "model"], columns="seed", values="rel_pct").round(1).to_string())
    print(L.to_string()); print(T[T.metric == PRIMARY].to_string()); print(C.to_string())
    print(R[(R.effect == "smote_noniid")].pivot_table(index=["dataset", "metric"], columns="model", values="rho").reindex(METRICS, level=1).to_string())
    print(R[(R.effect == "smote_noniid") & (R.metric == PRIMARY)].to_string())
    print(D[D.dataset == "baf"].sort_values(["model", "amp_max"]).to_string())


if __name__ == "__main__":
    main()
