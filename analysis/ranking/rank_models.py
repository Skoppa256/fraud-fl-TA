"""Rank the six models across blocks (dataset x condition x SMOTE arm), 10 seeds.

    ~/miniconda3/envs/fraud-fl/bin/python analysis/ranking/rank_models.py

Reads (never writes):
    results/seeds/_bundle/metrics_long.csv          test AUPRC, 10 seeds x 96 cells
    results/seeds/seed<N>/clean_summary.csv         GBM n_iter_selected (reporting rule)
    analysis/10seeds/cache/ulb_gbm_*.csv            GBM saturation counts, when present
Writes only results/ranking/.

Method: Demsar (2006, JMLR 7:1-30) for mean ranks, Friedman / Iman-Davenport and
the Nemenyi critical difference; Benavoli, Corani & Mangili (2016, JMLR 17(5):1-10)
for pairwise Wilcoxon signed-rank tests with Holm's correction instead of the
mean-rank post-hoc. Expectations stated before computing: docs/predictions-ranking.md.

A block is ranked only if all six entries have a value; a missing cell is reported
and the whole block is left out for every model. Nothing is ever filled.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
BUNDLE = ROOT / "results/seeds/_bundle/metrics_long.csv"
SEEDS_DIR = ROOT / "results/seeds"
CACHE10 = ROOT / "analysis/10seeds/cache"
OUT = ROOT / "results/ranking"

SEEDS = [1, 2, 3, 4, 5, 6, 7, 42, 123, 2024]
BOOK_SEED = 42
N_BOOT = 10_000
BOOT_RNG = 20261210
ALPHA = 0.05
# Studentized range statistic / sqrt(2), alpha = 0.05 (Demsar 2006, Table 5a).
Q_NEMENYI_05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949,
                8: 3.031, 9: 3.102, 10: 3.164}

# Entry id -> (label, paradigm). The FedXGBllr entry is `xgb` in centralized blocks.
ENTRIES = ["lr", "svm", "ffd", "bert_fraud", "gbm", "fedxgbllr"]
LABEL = {"lr": "LR", "svm": "SVM", "ffd": "FFD", "bert_fraud": "FT-Transformer",
         "gbm": "GBM", "fedxgbllr": "FedXGBllr"}
PARADIGM = {"lr": "fedavg", "svm": "fedavg", "ffd": "acc_weighted",
            "bert_fraud": "acc_weighted", "gbm": "best_model", "fedxgbllr": "tree_ensemble"}
DATASETS = ["paysim", "creditcard", "baf"]
DS_LABEL = {"paysim": "PaySim", "creditcard": "ULB", "baf": "BAF"}
CONDS = ["centralized", "iid", "noniid"]
COND_LABEL = {"centralized": "Centralized", "iid": "IID", "noniid": "Non-IID"}
ARMS = ["none", "smote"]
ARM_LABEL = {"none": "no SMOTE", "smote": "SMOTE"}

DESCRIPTIVE = "blocks not independent (3 datasets); treat as descriptive"


def fail(msg: str) -> None:
    sys.exit(f"rank_models: {msg}")


def block_id(ds, cond, arm) -> str:
    return f"{ds}/{cond}/{arm}"


def block_label(b: str) -> str:
    ds, cond, arm = b.split("/")
    return f"{DS_LABEL[ds]} {COND_LABEL[cond]} {ARM_LABEL[arm]}"


# --------------------------------------------------------------------------- #
# Pure functions (tested in tests/test_ranking.py)
# --------------------------------------------------------------------------- #
def rank_rows(scores: np.ndarray) -> np.ndarray:
    """Rank each row of a (blocks x models) score matrix, 1 = highest score.
    Exact ties get the average rank. NaN is refused, never ranked."""
    scores = np.asarray(scores, dtype=float)
    if np.isnan(scores).any():
        raise ValueError("NaN in a score matrix: drop the block, do not rank it")
    return stats.rankdata(-scores, method="average", axis=-1)


def complete_blocks(cells: pd.DataFrame, blocks, entries, n_seeds: int):
    """Split blocks into usable and excluded. A block is usable only if every entry
    has an `ok` AUPRC in all n_seeds seeds. Returns (usable, {block: reason})."""
    usable, excluded = [], {}
    for b in blocks:
        reasons = []
        for e in entries:
            c = cells[(cells.block == b) & (cells.entry == e)]
            okc = c[(c.status == "ok") & c.test_auprc.notna()]
            if len(okc) < n_seeds:
                bad = c[~c.index.isin(okc.index)]
                why = sorted(set(bad.reason.fillna("").astype(str))) or ["no row"]
                reasons.append(f"{LABEL[e]}: {len(okc)}/{n_seeds} seeds ({'; '.join(why)})")
        if reasons:
            excluded[b] = " | ".join(reasons)
        else:
            usable.append(b)
    return usable, excluded


def regret(scores: np.ndarray) -> np.ndarray:
    """1 - score / best score in the row (0 for the best model)."""
    s = np.asarray(scores, dtype=float)
    return 1.0 - s / s.max(axis=-1, keepdims=True)


def log_regret(scores: np.ndarray) -> np.ndarray:
    s = np.asarray(scores, dtype=float)
    return np.log(s.max(axis=-1, keepdims=True) / s)


def critical_difference(k: int, n: int, q: float | None = None) -> float:
    """Nemenyi CD = q_alpha * sqrt(k (k+1) / (6 N)) (Demsar 2006, eq. after Table 5)."""
    q = Q_NEMENYI_05[k] if q is None else q
    return q * math.sqrt(k * (k + 1) / (6.0 * n))


def friedman(mean_ranks: np.ndarray, n: int) -> dict:
    """Friedman chi^2_F from mean ranks and the Iman-Davenport F (Demsar 2006, §3.2.2)."""
    k = len(mean_ranks)
    chi2 = 12.0 * n / (k * (k + 1)) * (np.sum(np.square(mean_ranks)) - k * (k + 1) ** 2 / 4.0)
    df1, df2 = k - 1, (k - 1) * (n - 1)
    denom = n * (k - 1) - chi2
    f = (n - 1) * chi2 / denom if denom > 0 else math.inf
    return {"k": k, "N": n, "chi2_F": chi2, "p_chi2": float(stats.chi2.sf(chi2, k - 1)),
            "F_ID": f, "df1": df1, "df2": df2,
            "p_F": 0.0 if math.isinf(f) else float(stats.f.sf(f, df1, df2))}


def holm(pvals) -> np.ndarray:
    """Holm step-down adjusted p-values, monotone and capped at 1."""
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p, kind="stable")
    adj = np.empty(m)
    running = 0.0
    for i, idx in enumerate(order):
        running = max(running, (m - i) * p[idx])
        adj[idx] = min(1.0, running)
    return adj


def wilcoxon_p(x, y) -> tuple[float, str]:
    """Two-sided Wilcoxon signed-rank p for paired samples. Exact when there are no
    zero differences and no tied |differences|; otherwise the normal approximation
    (scipy's own choice), and the method is returned so it can be reported."""
    d = np.asarray(x, float) - np.asarray(y, float)
    if np.all(d == 0):
        return 1.0, "all differences zero"
    nz = d[d != 0]
    exact = len(nz) == len(d) and len(np.unique(np.abs(nz))) == len(nz)
    method = "exact" if exact else "approx"
    r = stats.wilcoxon(x, y, alternative="two-sided", zero_method="wilcox", method=method)
    return float(r.pvalue), method


def contiguous_groups(order, separable) -> list[list[str]]:
    """Maximal runs of models, in score order, in which no pair is separable
    (the bars of a CD diagram). `separable(a, b)` -> bool."""
    runs = []
    for i in range(len(order)):
        j = i
        while j + 1 < len(order) and all(not separable(order[a], order[j + 1]) for a in range(i, j + 1)):
            j += 1
        runs.append((i, j))
    keep = [r for r in runs if not any(o != r and o[0] <= r[0] and r[1] <= o[1] for o in runs)]
    return [order[i:j + 1] for i, j in keep]


# --------------------------------------------------------------------------- #
def load() -> pd.DataFrame:
    if not BUNDLE.is_file():
        fail(f"bundle not found at {BUNDLE}; it is not rebuilt here")
    m = pd.read_csv(BUNDLE)
    need = {"seed", "dataset", "model", "paradigm", "condition", "smote", "status", "reason", "test_auprc"}
    if not need <= set(m.columns):
        fail(f"{BUNDLE} lacks columns {need - set(m.columns)}")
    if sorted(m.seed.unique()) != SEEDS:
        fail(f"seeds in bundle {sorted(m.seed.unique())} != {SEEDS}")
    bad_xgb = m[(m.model == "xgb") & (m.condition != "centralized")]
    bad_fx = m[(m.model == "fedxgbllr") & (m.condition == "centralized")]
    if len(bad_xgb) or len(bad_fx):
        fail("xgb outside centralized or fedxgbllr inside centralized")
    m["entry"] = m.model.replace({"xgb": "fedxgbllr"})
    if set(m.entry) != set(ENTRIES):
        fail(f"entries {sorted(set(m.entry))} != {sorted(ENTRIES)}")
    m["block"] = [block_id(*t) for t in zip(m.dataset, m.condition, m.smote)]
    dup = m.duplicated(["seed", "block", "entry"])
    if dup.any():
        fail(f"duplicate (seed, block, entry): {m[dup][['seed', 'block', 'entry']].values.tolist()[:5]}")
    return m


def all_blocks():
    return [block_id(d, c, a) for d in DATASETS for c in CONDS for a in ARMS]


def scope_blocks(usable):
    fed = [b for b in usable if b.split("/")[1] != "centralized"]
    sc = {
        "A": list(usable),
        "B": fed,
        "B_none": [b for b in fed if b.endswith("/none")],
        "B_smote": [b for b in fed if b.endswith("/smote")],
    }
    for d in DATASETS:
        sc[f"C_{DS_LABEL[d]}"] = [b for b in usable if b.startswith(d + "/")]
    return sc


SCOPE_NOTE = {
    "A": "all blocks", "B": "federated only (IID + Non-IID)",
    "B_none": "federated, no SMOTE", "B_smote": "federated, SMOTE",
    "C_PaySim": "PaySim only", "C_ULB": "ULB only", "C_BAF": "BAF only",
}
FRIEDMAN_SCOPES = ["A", "B"]  # C and the arm splits are too few blocks


def cube(m: pd.DataFrame, blocks) -> np.ndarray:
    """(seeds x blocks x entries) AUPRC array."""
    piv = m.pivot_table(index=["seed", "block"], columns="entry", values="test_auprc", aggfunc="first")
    arr = np.full((len(SEEDS), len(blocks), len(ENTRIES)), np.nan)
    for i, s in enumerate(SEEDS):
        for j, b in enumerate(blocks):
            arr[i, j] = piv.loc[(s, b), ENTRIES].to_numpy(float)
    if np.isnan(arr).any():
        fail("NaN inside usable blocks after the completeness check")
    return arr


def mean_rank_table(R: np.ndarray) -> np.ndarray:
    return R.mean(axis=0)


def summary_rows(scope, blocks, R, S, Rg, boot, p1):
    rows = []
    for k, e in enumerate(ENTRIES):
        r = R[:, k]
        worst_j = np.flatnonzero(r == r.max())
        rg = Rg[:, k]
        mj = int(np.argmax(rg))
        rows.append({
            "scope": scope, "n_blocks": len(blocks), "entry": e, "model": LABEL[e],
            "paradigm": PARADIGM[e],
            "mean_rank": r.mean(), "median_rank": float(np.median(r)),
            "best_rank": r.min(), "worst_rank": r.max(),
            "worst_rank_blocks": "; ".join(blocks[j] for j in worst_j),
            "n_first": int(np.sum(r == 1.0)),
            "mean_rank_ci_lo": boot[0][k], "mean_rank_ci_hi": boot[1][k],
            "p_first": p1[k],
            "mean_regret": rg.mean(), "max_regret": rg[mj], "max_regret_block": blocks[mj],
            "n_regret_gt_10pct": int(np.sum(rg > 0.10)),
        })
    return rows


def bootstrap(arr: np.ndarray, rng) -> tuple:
    """Resample seeds; recompute seed-mean scores, block ranks, mean ranks.
    Returns (lo, hi, P(#1) with ties split, all mean ranks)."""
    n = arr.shape[0]
    idx = rng.integers(0, n, size=(N_BOOT, n))
    means = arr[idx].mean(axis=1)                       # (R, blocks, entries)
    ranks = stats.rankdata(-means, method="average", axis=-1)
    mr = ranks.mean(axis=1)                             # (R, entries)
    best = mr.min(axis=1, keepdims=True)
    winners = np.isclose(mr, best, rtol=0, atol=1e-12)
    p1 = (winners / winners.sum(axis=1, keepdims=True)).mean(axis=0)
    lo, hi = np.percentile(mr, [2.5, 97.5], axis=0)
    return lo, hi, p1, mr


def kendall(a, b) -> float:
    return float(stats.kendalltau(a, b).statistic)


# --------------------------------------------------------------------------- #
def gbm_diagnostics() -> pd.DataFrame:
    """GBM n_iter_selected per (seed, block) from clean_summary.csv, plus the count
    of test rows at probability exactly 1.0 where a replay has measured it
    (analysis/10seeds/cache). A count that was never measured stays empty."""
    rows = []
    sch = {"centralized": "centralized", "iid": "iid", "dirichlet": "noniid"}
    for s in SEEDS:
        p = SEEDS_DIR / f"seed{s}" / "clean_summary.csv"
        if not p.is_file():
            fail(f"missing {p}")
        c = pd.read_csv(p)
        g = c[c.model == "gbm"]
        if len(g) != 16:
            fail(f"{p}: expected 16 GBM rows, found {len(g)}")
        for r in g.itertuples():
            rows.append({"seed": s, "block": block_id(r.dataset, sch[r.scheme], r.oversampling),
                         "n_iter_selected": r.n_iter_selected, "test_auprc": r.test_auprc})
    d = pd.DataFrame(rows)
    d["test_rows_p1"] = np.nan
    d["p1_source"] = ""
    f = CACHE10 / "ulb_gbm_iid_clients.csv"
    if f.is_file():
        w = pd.read_csv(f)
        w = w[w.winner]
        for r in w.itertuples():
            m = (d.seed == r.seed) & (d.block == "creditcard/iid/none")
            d.loc[m, "test_rows_p1"] = r.test_rows_p1
            d.loc[m, "p1_source"] = f.relative_to(ROOT).as_posix()
    f = CACHE10 / "ulb_gbm_boosting.csv"
    if f.is_file():
        bst = pd.read_csv(f)
        for (s, var), g in bst.groupby(["seed", "variant"]):
            if var not in ("none", "smote"):
                continue
            blk = f"creditcard/centralized/{var}"
            row = d[(d.seed == s) & (d.block == blk)]
            if row.empty:
                continue
            k = int(row.n_iter_selected.iloc[0])
            hit = g[g["iter"] == k]
            if len(hit):
                d.loc[row.index, "test_rows_p1"] = int(hit.n_test_saturated.iloc[0])
                d.loc[row.index, "p1_source"] = f.relative_to(ROOT).as_posix()
    # written by gbm_saturation.py, if run: counts exactly p == 1.0 (the cache counts
    # p >= 1 - 1e-12), so it overrides the cache where both exist
    extra = OUT / "gbm_saturation_replay.csv"
    if extra.is_file():
        x = pd.read_csv(extra)
        for r in x.itertuples():
            m = (d.seed == r.seed) & (d.block == r.block)
            d.loc[m, "test_rows_p1"] = r.test_rows_p1
            d.loc[m, "p1_source"] = extra.relative_to(ROOT).as_posix()
    return d


def gbm_flag(block: str, diag: pd.DataFrame) -> dict:
    ds, cond, arm = block.split("/")
    g = diag[diag.block == block]
    one = int((g.n_iter_selected == 1).sum())
    meas = g.test_rows_p1.dropna()
    return {
        "block": block,
        "no_smote_ulb_or_paysim": arm == "none" and ds in ("creditcard", "paysim"),
        "seeds_one_tree": f"{one}/{len(g)}",
        "seeds_p1_measured": int(len(meas)),
        "seeds_with_p1_rows": int((meas > 0).sum()),
        "median_p1_rows": float(meas.median()) if len(meas) else None,
        "saturated_one_tree_case": bool(one >= len(g) / 2 and len(meas) and (meas > 0).mean() >= 0.5),
    }


TIE = 1e-9


def scorecard(summ: pd.DataFrame, fried: dict, gflags: list) -> list[dict]:
    """Verdicts for P1-P4 with the rules in docs/predictions-ranking.md."""
    out = []
    B = summ[summ.scope == "B"].set_index("entry")
    A = summ[summ.scope == "A"].set_index("entry")
    mx = B.max_regret.sort_values()
    best = mx.iloc[0]
    tied_best = [e for e in mx.index if mx[e] - best <= TIE]
    gb = mx["gbm"]
    second = mx[mx > best + TIE].iloc[0] if (mx > best + TIE).any() else None
    gf = next(f for f in gflags if f["scope"] == "B" and f["kind"] == "max_regret")
    order_txt = ", ".join(f"{LABEL[e]} {mx[e]:.3f}" for e in mx.index)
    why = (f"GBM's max regret {gb:.3f} comes from {B.loc['gbm', 'max_regret_block']}; "
           f"no-SMOTE ULB/PaySim block: {gf['no_smote_ulb_or_paysim']}; one-tree winners {gf['seeds_one_tree']}; "
           f"seeds with test rows at p = 1.0: {gf['seeds_with_p1_rows']} of {gf['seeds_p1_measured']} measured.")
    if tied_best == ["gbm"]:
        v = "confirmed"
    elif "gbm" in tied_best:
        v = "partly (tie for smallest)"
    elif second is not None and abs(gb - second) <= TIE and gb - best <= 0.02:
        v = "partly"
    else:
        v = "refuted"
    out.append({"id": "P1", "prediction": "GBM is the most robust (smallest max regret) in scope B",
                "verdict": v, "evidence": f"Max regret in B, smallest first: {order_txt}. {why}"})

    top2 = list(mx.index[::-1][:2])
    blocks = {e: B.loc[e, "max_regret_block"] for e in ("ffd", "bert_fraud")}
    both = set(top2) == {"ffd", "bert_fraud"}
    from_baf = all(b == "baf/noniid/smote" for b in blocks.values())
    if both and from_baf:
        v = "confirmed"
    elif len({"ffd", "bert_fraud"} & set(top2)) == 1 or both:
        v = "partly"
    else:
        v = "refuted"
    top_txt = ", ".join(f"{LABEL[e]} {mx[e]:.3f} ({B.loc[e, 'max_regret_block']})" for e in top2)
    out.append({"id": "P2", "prediction": "FFD and FT-Transformer have the worst worst case in scope B, from BAF Non-IID SMOTE",
                "verdict": v,
                "evidence": f"Two largest max regrets in B: {top_txt}. "
                            f"FFD {mx['ffd']:.3f} from {blocks['ffd']}; FT-Transformer {mx['bert_fraud']:.3f} from {blocks['bert_fraud']}."})

    def sets(S):
        mr, rg = S.mean_rank, S.max_regret
        return ({e for e in S.index if mr[e] - mr.min() <= TIE}, {e for e in S.index if rg[e] - rg.min() <= TIE})
    bA, rA = sets(A)
    bB, rB = sets(B)
    diffB, diffA = not (bB & rB), not (bA & rA)
    v = "confirmed" if diffB else ("partly" if diffA else "refuted")
    name = lambda s: " = ".join(sorted(LABEL[e] for e in s))
    out.append({"id": "P3", "prediction": "The best-on-average model and the most robust model are not the same model",
                "verdict": v,
                "evidence": f"B: lowest mean rank {name(bB)} ({B.mean_rank.min():.3f}), smallest max regret {name(rB)} ({B.max_regret.min():.3f}). "
                            f"A: lowest mean rank {name(bA)} ({A.mean_rank.min():.3f}), smallest max regret {name(rA)} ({A.max_regret.min():.3f})."})

    fA = fried["A"]
    if not fA["rejects_at_alpha"]:
        v, ev = "did not materialize (Friedman did not reject)", f"Iman-Davenport p = {fA['p_F']:.3g}."
    else:
        mr = fA["mean_ranks"]
        gaps = {(a, b): abs(mr[a] - mr[b]) for a, b in (("GBM", "FedXGBllr"), ("GBM", "FFD"), ("FedXGBllr", "FFD"))}
        below = sum(g < fA["CD"] for g in gaps.values())
        v = "confirmed" if below == 3 else ("partly" if below else "refuted")
        ev = (f"Friedman rejects (Iman-Davenport F = {fA['F_ID']:.2f}, p = {fA['p_F']:.2g}); CD = {fA['CD']:.3f}; gaps "
              + ", ".join(f"{a}-{b} {g:.3f}" for (a, b), g in gaps.items()) + f". {DESCRIPTIVE}.")
    out.append({"id": "P4", "prediction": "GBM, FedXGBllr and FFD cannot be separated by the Nemenyi CD in scope A",
                "verdict": v, "evidence": ev})
    return out


# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    m = load()

    # ---- blocks ---------------------------------------------------------------
    usable, excluded = complete_blocks(m, all_blocks(), ENTRIES, len(SEEDS))
    scopes = scope_blocks(usable)
    expect = {"A": 16, "B": 11, "B_none": 6, "B_smote": 5, "C_PaySim": 6, "C_ULB": 6, "C_BAF": 4}
    got = {k: len(v) for k, v in scopes.items()}
    if got != expect:
        fail(f"block counts {got} != expected {expect}; excluded: {excluded}")

    arr_all = cube(m, usable)                                  # seeds x blocks x entries
    bi = {b: j for j, b in enumerate(usable)}

    # ---- block_scores.csv ------------------------------------------------------
    rows = []
    for b in usable:
        for k, e in enumerate(ENTRIES):
            v = arr_all[:, bi[b], k]
            raw = m[(m.block == b) & (m.entry == e)].model.iloc[0]
            rows.append({"block": b, "block_label": block_label(b), "entry": e, "model": LABEL[e],
                         "bundle_model": raw, "paradigm": PARADIGM[e],
                         "seed_mean": v.mean(), "seed_median": float(np.median(v)),
                         "seed42": v[SEEDS.index(BOOK_SEED)], "sd": v.std(ddof=1), "n_seeds": len(v)})
    pd.DataFrame(rows).to_csv(OUT / "block_scores.csv", index=False)

    rng = np.random.default_rng(BOOT_RNG)
    rank_rows_out, summ, fried, pairs_out, boot_out, lodo_out = [], [], {}, [], [], []
    regret_out, flips_out, seedregret_out = [], [], []
    ranks_by_scope = {}

    for sc, blocks in scopes.items():
        A = arr_all[:, [bi[b] for b in blocks], :]
        S_mean, S_med, S_42 = A.mean(0), np.median(A, 0), A[SEEDS.index(BOOK_SEED)]
        R_mean, R_med, R_42 = rank_rows(S_mean), rank_rows(S_med), rank_rows(S_42)
        R_seed = rank_rows(A)                                  # seeds x blocks x entries
        R_ws = R_seed.mean(0)                                  # mean of within-seed ranks
        Rg, Lg = regret(S_mean), log_regret(S_mean)
        ranks_by_scope[sc] = (blocks, R_mean, S_mean)
        for j, b in enumerate(blocks):
            for k, e in enumerate(ENTRIES):
                rank_rows_out.append({"scope": sc, "block": b, "entry": e, "model": LABEL[e],
                                      "seed_mean": S_mean[j, k], "rank_mean": R_mean[j, k],
                                      "rank_median": R_med[j, k], "rank_seed42": R_42[j, k],
                                      "rank_within_seed_mean": R_ws[j, k],
                                      "regret": Rg[j, k], "log_regret": Lg[j, k]})
        lo, hi, p1, mr_boot = bootstrap(A, rng)
        summ += summary_rows(sc, blocks, R_mean, S_mean, Rg, (lo, hi), p1)
        for k, e in enumerate(ENTRIES):
            boot_out.append({"scope": sc, "entry": e, "model": LABEL[e], "n_blocks": len(blocks),
                             "mean_rank": R_mean[:, k].mean(), "ci_lo": lo[k], "ci_hi": hi[k],
                             "p_first": p1[k], "boot_sd": mr_boot[:, k].std(ddof=1),
                             "n_boot": N_BOOT, "rng_seed": BOOT_RNG})
        # sensitivity comparisons on mean ranks
        mr = {"mean": R_mean.mean(0), "median": R_med.mean(0), "seed42": R_42.mean(0),
              "within_seed": R_ws.mean(0)}
        for var in ("median", "seed42", "within_seed"):
            tau = kendall(mr["mean"], mr[var])
            disc = [f"{LABEL[ENTRIES[a]]}/{LABEL[ENTRIES[c]]}" for a, c in combinations(range(6), 2)
                    if np.sign(mr["mean"][a] - mr["mean"][c]) * np.sign(mr[var][a] - mr[var][c]) < 0]
            flips_out.append({"scope": sc, "variant": var, "level": "mean_rank_order",
                              "kendall_tau": tau, "n_discordant_pairs": len(disc),
                              "discordant_pairs": "; ".join(disc), "block": "", "entry": "",
                              "rank_10seed": None, "rank_variant": None})
            if var == "seed42" and sc == "A":
                for j, b in enumerate(blocks):
                    tb = kendall(R_mean[j], R_42[j])
                    for k, e in enumerate(ENTRIES):
                        if R_mean[j, k] != R_42[j, k]:
                            flips_out.append({"scope": sc, "variant": var, "level": "block",
                                              "kendall_tau": tb, "n_discordant_pairs": None,
                                              "discordant_pairs": "", "block": b, "entry": LABEL[e],
                                              "rank_10seed": R_mean[j, k], "rank_variant": R_42[j, k]})
        # per-seed regret
        Rg_seed = regret(A)                                    # seeds x blocks x entries
        for k, e in enumerate(ENTRIES):
            worst = Rg_seed[:, :, k].max(1)
            wb = [blocks[j] for j in Rg_seed[:, :, k].argmax(1)]
            for i, s in enumerate(SEEDS):
                seedregret_out.append({"scope": sc, "entry": e, "model": LABEL[e], "seed": s,
                                       "max_regret": worst[i], "block": wb[i]})
        # Friedman / Nemenyi / Wilcoxon-Holm
        if sc in FRIEDMAN_SCOPES:
            n = len(blocks)
            fr = friedman(R_mean.mean(0), n)
            fr_scipy = stats.friedmanchisquare(*[S_mean[:, k] for k in range(6)])
            cd = critical_difference(6, n)
            mrk = R_mean.mean(0)
            sep = {f"{LABEL[ENTRIES[a]]}|{LABEL[ENTRIES[c]]}": bool(abs(mrk[a] - mrk[c]) >= cd)
                   for a, c in combinations(range(6), 2)}
            fried[sc] = {**fr, "chi2_F_scipy_tiecorrected": float(fr_scipy.statistic),
                         "p_scipy": float(fr_scipy.pvalue), "alpha": ALPHA,
                         "q_alpha": Q_NEMENYI_05[6], "q_source": "Demsar 2006, Table 5a (k = 6)",
                         "CD": cd, "mean_ranks": {LABEL[e]: float(mrk[k]) for k, e in enumerate(ENTRIES)},
                         "nemenyi_separable": sep,
                         "rejects_at_alpha": bool(fr["p_F"] < ALPHA),
                         "blocks": blocks, "note": DESCRIPTIVE}
            pl, meta = [], []
            for a, c in combinations(range(6), 2):
                p, how = wilcoxon_p(S_mean[:, a], S_mean[:, c])
                d = S_mean[:, a] - S_mean[:, c]
                pl.append(p)
                meta.append((a, c, how, float(np.median(d)), int((d > 0).sum()), int((d < 0).sum())))
            adj = holm(pl)
            for (a, c, how, med, wa, wc), p, q in zip(meta, pl, adj):
                pairs_out.append({"scope": sc, "a": LABEL[ENTRIES[a]], "b": LABEL[ENTRIES[c]],
                                  "n_blocks": n, "median_diff_a_minus_b": med,
                                  "blocks_a_higher": wa, "blocks_b_higher": wc,
                                  "p_raw": p, "p_holm": q, "method": how,
                                  "separable_holm": bool(q < ALPHA),
                                  "separable_nemenyi": sep[f"{LABEL[ENTRIES[a]]}|{LABEL[ENTRIES[c]]}"],
                                  "note": DESCRIPTIVE})
        # leave one dataset out
        if sc in ("A", "B"):
            for d in DATASETS:
                keep = [j for j, b in enumerate(blocks) if not b.startswith(d + "/")]
                mrd = R_mean[keep].mean(0)
                top = [LABEL[ENTRIES[k]] for k in np.flatnonzero(np.isclose(mrd, mrd.min()))]
                for k, e in enumerate(ENTRIES):
                    lodo_out.append({"scope": sc, "dropped": DS_LABEL[d], "n_blocks": len(keep),
                                     "entry": e, "model": LABEL[e], "mean_rank": mrd[k],
                                     "rank_of_mean_rank": stats.rankdata(mrd)[k],
                                     "top": " = ".join(top),
                                     "top_full_scope": " = ".join(
                                         LABEL[ENTRIES[k2]] for k2 in np.flatnonzero(
                                             np.isclose(R_mean.mean(0), R_mean.mean(0).min())))})
        for j, b in enumerate(blocks):
            for k, e in enumerate(ENTRIES):
                regret_out.append({"scope": sc, "block": b, "entry": e, "model": LABEL[e],
                                   "regret": Rg[j, k], "log_regret": Lg[j, k]})

    # ---- within-block separability (seeds directly) --------------------------
    wb_rows = []
    for b in usable:
        X = arr_all[:, bi[b], :]
        mean = X.mean(0)
        order = [ENTRIES[k] for k in np.argsort(-mean, kind="stable")]
        pl, meta = [], []
        for a, c in combinations(range(6), 2):
            p, how = wilcoxon_p(X[:, a], X[:, c])
            pl.append(p)
            meta.append((ENTRIES[a], ENTRIES[c], how))
        adj = holm(pl)
        sepd = {}
        for (a, c, how), q in zip(meta, adj):
            sepd[(a, c)] = sepd[(c, a)] = bool(q < ALPHA)
        groups = contiguous_groups(order, lambda x, y: sepd[(x, y)])
        txt = " > ".join("{" + ", ".join(LABEL[e] for e in g) + "}" if len(g) > 1 else LABEL[g[0]]
                         for g in groups)
        methods = sorted({how for _, _, how in meta})
        wb_rows.append({"block": b, "block_label": block_label(b),
                        "order_by_seed_mean": " > ".join(LABEL[e] for e in order),
                        "groups": txt, "n_groups": len(groups),
                        "n_separable_pairs": int(sum(q < ALPHA for q in adj)),
                        "separable_pairs": "; ".join(f"{LABEL[a]}|{LABEL[c]}" for (a, c, _), q in zip(meta, adj) if q < ALPHA),
                        "min_p_raw": float(min(pl)), "min_p_holm": float(min(adj)), "methods": "/".join(methods),
                        "note": "n = 10 seeds: smallest exact two-sided p = 2/1024 = 0.00195; after Holm over 15 pairs the smallest possible is 0.029. Overlapping groups share members."})

    # ---- GBM reporting rule --------------------------------------------------
    diag = gbm_diagnostics()
    diag.to_csv(OUT / "gbm_diagnostics.csv", index=False)
    summ_df = pd.DataFrame(summ)
    gflags = []
    for r in summ_df[summ_df.entry == "gbm"].itertuples():
        for kind, blks in (("worst_rank", r.worst_rank_blocks.split("; ")), ("max_regret", [r.max_regret_block])):
            for b in blks:
                gflags.append({"scope": r.scope, "kind": kind, **gbm_flag(b, diag)})
    pd.DataFrame(gflags).to_csv(OUT / "gbm_worst_case_flags.csv", index=False)

    # ---- per-arm mean ranks side by side (arms unequal: 6 vs 5 blocks) -------
    arm = summ_df[summ_df.scope.isin(["B_none", "B_smote", "B"])].pivot(
        index=["entry", "model", "paradigm"], columns="scope", values="mean_rank").reset_index()
    arm = arm.rename(columns={"B_none": "mean_rank_no_smote_6", "B_smote": "mean_rank_smote_5",
                              "B": "mean_rank_pooled_11"})
    arm["entry"] = pd.Categorical(arm.entry, ENTRIES)
    arm.sort_values("entry").to_csv(OUT / "arm_mean_ranks.csv", index=False)

    # ---- scorecard for docs/predictions-ranking.md (rules fixed in advance) --
    pd.DataFrame(scorecard(summ_df, fried, gflags)).to_csv(OUT / "predictions_scorecard.csv", index=False)

    # ---- write ---------------------------------------------------------------
    pd.DataFrame(rank_rows_out).to_csv(OUT / "block_ranks.csv", index=False)
    summ_df.to_csv(OUT / "rank_summary.csv", index=False)
    pd.DataFrame(pairs_out).to_csv(OUT / "wilcoxon_holm_pairs.csv", index=False)
    pd.DataFrame(wb_rows).to_csv(OUT / "within_block_groups.csv", index=False)
    pd.DataFrame(boot_out).to_csv(OUT / "bootstrap_ranks.csv", index=False)
    pd.DataFrame(lodo_out).to_csv(OUT / "lodo_ranks.csv", index=False)
    pd.DataFrame(flips_out).to_csv(OUT / "sensitivity_flips.csv", index=False)
    pd.DataFrame(seedregret_out).to_csv(OUT / "per_seed_max_regret.csv", index=False)
    meta = {"bundle": BUNDLE.relative_to(ROOT).as_posix(), "seeds": SEEDS,
            "blocks_per_scope": got, "scopes": {k: {"note": SCOPE_NOTE[k], "blocks": v} for k, v in scopes.items()},
            "excluded_blocks": excluded, "n_boot": N_BOOT, "rng_seed": BOOT_RNG,
            "friedman_scopes_only": FRIEDMAN_SCOPES,
            "scope_C_and_arm_splits": "too few blocks for Friedman/Nemenyi; ranks reported descriptively"}
    (OUT / "friedman_nemenyi.json").write_text(json.dumps({"meta": meta, **fried}, indent=1))
    print(f"blocks per scope {got}; excluded {len(excluded)}: " + "; ".join(f"{k} ({v})" for k, v in excluded.items()))
    print(f"wrote {sorted(p.name for p in OUT.glob('*.csv')) + ['friedman_nemenyi.json']}")


if __name__ == "__main__":
    main()
