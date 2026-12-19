#!/usr/bin/env python3
"""RQ3 over the ten training seeds: every number BAB 4 §4.3 quotes (2026-12-16 draft).

    ~/miniconda3/envs/fraud-fl/bin/python analysis/rq3_ten_seeds.py

Reanalysis of stored SHAP outputs; explains and writes nothing. Exits non-zero,
naming the number, if anything §4.3 states disagrees with the data.

Reads
  results/seeds/seed<N>/shap_v2/shap_summary_v2.csv   every model but SVM
  v2/results/svm/shap_v2/seed<N>/shap_summary_v2.csv  SVM v2 (the thesis method)
  .../shap_v2/<ds>/<model>/<cond>_<arm>/{aggregated.json,importance_per_client_seed.csv}
  v2/results/svm/pages/v2/results/seeds/_bundle/{metrics_long,partitions}.csv
  results/rq3_seed_direction/{deltas,summary}.csv    (analysis/rq3_seed_direction.py)

A cell is one federated model on one dataset, partition (IID / Non-IID) and SMOTE
arm, local background: 66 per seed (BAF IID has no SMOTE arm), 660 in all.
"Agreement" is weighted_between, the magnitude-weighted between-client rank
correlation. Means are over cells (and seeds) unless stated.
"""
from __future__ import annotations

import json
import statistics
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SEEDS = [1, 2, 3, 4, 5, 6, 7, 42, 123, 2024]
MODELS = ["lr", "svm", "gbm", "ffd", "bert_fraud", "fedxgbllr"]
KERNEL = ["ffd", "bert_fraud", "fedxgbllr"]
MAIN = {"linear", "tree", "kernel"}
BUNDLE = ROOT / "v2/results/svm/pages/v2/results/seeds/_bundle"
DIRECTION = ROOT / "results/rq3_seed_direction"
NUM = ["weighted_between", "weighted_within", "kuncheva", "between_mean"]


def fail(msg):
    sys.exit(f"rq3_ten_seeds: {msg}")


def shap_root(seed, model):
    if model == "svm":
        return ROOT / f"v2/results/svm/shap_v2/seed{seed}"
    return ROOT / f"results/seeds/seed{seed}/shap_v2"


def load(read=pd.read_csv):
    """The 660 main federated cells, SVM from the v2 tree. `read(path)` loads a CSV."""
    frames = []
    for s in SEEDS:
        parts = []
        for root, keep in ((shap_root(s, "lr"), lambda m: m != "svm"),
                           (shap_root(s, "svm"), lambda m: m == "svm")):
            p = root / "shap_summary_v2.csv"
            if not p.is_file():
                fail(f"missing {p}")
            d = read(p)
            d = d[(d.bg == "local") & d.explainer.isin(MAIN)
                  & d.condition.isin(["iid", "dirichlet"]) & d.model.map(keep)]
            parts.append(d)
        d = pd.concat(parts, ignore_index=True)
        if len(d) != 66 or sorted(d.model.unique()) != sorted(MODELS):
            fail(f"seed {s}: expected 66 main federated cells over six models, found {len(d)}")
        if (d.status != "ok").any():
            fail(f"seed {s}: status not ok in "
                 f"{d[d.status != 'ok'][['dataset', 'model', 'condition', 'arm']].values.tolist()}")
        d = d.assign(seed=s)
        frames.append(d)
    d = pd.concat(frames, ignore_index=True)
    for c in NUM:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    if d[NUM].isna().any().any():
        fail("an undefined agreement value in a main cell")
    return d


def cell_dir(seed, ds, model, cond, arm):
    return shap_root(seed, model) / ds / model / f"{cond}_{arm}"


def zero_share(r):
    """Mean over clients of the share of features whose mean |SHAP| is 0 (<= 1e-9)."""
    p = cell_dir(r.seed, r.dataset, r.model, r.condition, r.arm) / "aggregated.json"
    if not p.is_file():
        fail(f"missing {p}")
    return float(np.mean([x[0] for x in json.loads(p.read_text())["near_zero_fraction"]]))


def top5(seed, ds):
    """The book's top-5 rule (analysis/book_numbers.py top5_overall) on one seed,
    over the twelve tanpa SMOTE federated cells, SVM v2."""
    ranks = {}
    for cond in ("iid", "dirichlet"):
        for m in MODELS:
            p = cell_dir(seed, ds, m, cond, "none") / "importance_per_client_seed.csv"
            if not p.is_file():
                fail(f"missing {p}")
            f = pd.read_csv(p).sort_values(["mean", "feature"], ascending=[False, True])
            for i, feat in enumerate(f.feature, 1):
                ranks.setdefault(feat, []).append(i)
    return sorted(ranks, key=lambda x: (-sum(v <= 5 for v in ranks[x]),
                                        statistics.mean(ranks[x]), x))[:5]


def r3(x):
    return round(float(x) + 1e-12, 3)


def numbers(d):
    """Everything §4.3 quotes, as plain Python values."""
    N = {}
    w = d.weighted_between
    N["overall"] = (r3(w.mean()), r3(w.min()))
    g = d.groupby("model")
    N["model_mean"] = {m: r3(v) for m, v in g.weighted_between.mean().items()}
    N["model_min"] = {m: r3(v) for m, v in g.weighted_between.min().items()}
    N["model_kuncheva"] = {m: r3(v) for m, v in g.kuncheva.mean().items()}
    per_seed = d.groupby(["seed", "model"]).weighted_between.mean().unstack()
    N["lr_first_every_seed"] = bool((per_seed.idxmax(axis=1) == "lr").all())
    N["dataset_mean"] = {k: r3(v) for k, v in d.groupby("dataset").weighted_between.mean().items()}
    baf = d[d.dataset == "baf"].groupby("model").weighted_between.mean()
    N["baf_two_lowest"] = {m: r3(baf[m]) for m in baf.nsmallest(2).index}

    # Kuncheva: identical top-5 across all clients, one differing feature, dataset means
    one = d.kuncheva == 1.0
    N["kuncheva_overall"] = (r3(d.kuncheva.mean()), int(one.sum()), len(d))
    N["kuncheva_identical_lr_baf"] = (int(one[d.model == "lr"].sum()), int((d.model == "lr").sum()),
                                      int(one[d.dataset == "baf"].sum()), int((d.dataset == "baf").sum()))
    hi = d.weighted_between >= 0.98
    N["kuncheva_high_corr_differ"] = (int((hi & ~one).sum()), int(hi.sum()))
    nfeat = {}
    for ds in ("paysim", "creditcard", "baf"):
        f = cell_dir(42, ds, "lr", "iid", "none") / "importance_per_client_seed.csv"
        nfeat[ds] = len(pd.read_csv(f))
    N["kuncheva_one_swap"] = {ds: r3((4 - 25 / m) / (5 - 25 / m)) for ds, m in nfeat.items()}
    N["kuncheva_dataset"] = {k: r3(v) for k, v in d.groupby("dataset").kuncheva.mean().items()}
    N["kuncheva_ft_baf"] = r3(d[(d.dataset == "baf") & (d.model == "bert_fraud")].kuncheva.mean())

    # BAF: importance spread over many features (share of total mean |SHAP| held by the top 5)
    share = []
    for r in d.itertuples():
        v = pd.read_csv(cell_dir(r.seed, r.dataset, r.model, r.condition, r.arm)
                        / "importance_per_client_seed.csv")["mean"].to_numpy()
        v = np.sort(v)[::-1]
        share.append(v[:5].sum() / v.sum())
    d = d.assign(top5_share=share)
    N["top5_share"] = {k: round(100 * v + 1e-9, 1) for k, v in d.groupby("dataset").top5_share.mean().items()}

    # GBM, ULB tanpa SMOTE: zero-SHAP features
    gb = d[(d.model == "gbm") & (d.dataset == "creditcard")].copy()
    gb["zero"] = [zero_share(r) for r in gb.itertuples()]
    t = gb.groupby(["condition", "arm"]).agg(w=("weighted_between", "mean"), z=("zero", "mean"))
    N["gbm_ulb"] = {f"{c}/{a}": (r3(t.loc[(c, a), "w"]), round(100 * t.loc[(c, a), "z"]))
                    for c, a in t.index}

    # KernelSHAP: repeat (within) vs between
    k = d[d.model.isin(KERNEL)]
    N["kernel_within_between"] = (r3(k.weighted_within.mean()), r3(k.weighted_between.mean()))
    N["kernel_within_gt"] = (int((k.weighted_within > k.weighted_between).sum()), len(k))
    N["kernel_detected"] = (int((k.verdict == "clients_differ").sum()), len(k))
    sp = k.assign(floor=pd.to_numeric(k.floor_mean), between=pd.to_numeric(k.between_mean))
    sp = sp.groupby("model")[["floor", "between"]].mean()
    N["kernel_spearman"] = {m: (r3(sp.loc[m, "floor"]), r3(sp.loc[m, "between"])) for m in sp.index}
    N["kernel_noise_limited"] = (int((k.verdict == "noise_limited").sum()),
                                 int(((k.model == "fedxgbllr") & (k.verdict == "noise_limited")).sum()))
    N["fedxgbllr_noise_limited"] = (int(((k.model == "fedxgbllr") & (k.verdict == "noise_limited")).sum()),
                                    int((k.model == "fedxgbllr").sum()))

    # SMOTE vs tanpa SMOTE on agreement, same seed, dataset, model and partition
    p = d.pivot_table(index=["seed", "dataset", "model", "condition"], columns="arm",
                      values="weighted_between").dropna()
    p["up"] = p.smote - p["none"]
    if (p.groupby(level=0).size() != 30).any():
        fail("expected 30 SMOTE pairs per seed")
    s = p.groupby(level=0).up.mean()
    N["smote_seeds_up"] = int((s > 0).sum())
    N["smote_pairs_up"] = (int((p.up > 0).sum()), len(p))
    bym = p.groupby(["seed", "model"]).up.mean().unstack()
    N["smote_gbm"] = (int((bym.gbm > 0).sum()), r3(bym.gbm.mean()))
    N["smote_ft"] = (int((bym.bert_fraud < 0).sum()), r3(-bym.bert_fraud.mean()))
    byd = p.groupby(["seed", "dataset"]).up.mean().unstack()
    N["smote_baf_down"] = int((byd.baf < 0).sum())

    # IID vs Non-IID on the ten-seed mean of each of the 30 pairs (BAB 3: one-sided Wilcoxon)
    pm = d.groupby(["dataset", "model", "arm", "condition"]).weighted_between.mean().unstack().dropna()
    if len(pm) != 30:
        fail(f"expected 30 IID/Non-IID pairs, found {len(pm)}")
    pct = 100 * (pm.dirichlet / pm.iid - 1)
    N["pairs_test"] = (int((pm.iid > pm.dirichlet).sum()), len(pm),
                       r3(pm.iid.mean()), r3(pm.dirichlet.mean()))
    N["pairs_under_5pct"] = int((pct.abs() < 5).sum())
    N["pairs_pct"] = {k: round(float(pct[k]) + 1e-9, 1) for k in
                      [("creditcard", "gbm", "none"), ("paysim", "gbm", "none"), ("baf", "svm", "none"),
                       ("paysim", "fedxgbllr", "none"), ("paysim", "svm", "none")]}
    N["pairs_iid_low"] = (r3(pm.loc[("creditcard", "gbm", "none"), "iid"]),
                          r3(pm.loc[("paysim", "gbm", "none"), "iid"]),
                          r3(pm.loc[("baf", "svm", "none"), "iid"]))
    sm = d.groupby(["dataset", "model", "condition", "arm"]).weighted_between.mean().unstack().dropna()
    keep = d.set_index(["dataset", "model", "condition"]).index.isin(sm.index)
    t = d[keep]

    def smote_pct(sub):
        a = sub.groupby("arm").weighted_between.mean()
        return (round(100 * (a.smote / a["none"] - 1) + 1e-9, 1), r3(a["none"]), r3(a.smote))
    N["smote_mean"] = (smote_pct(t), int((sm.smote > sm["none"]).sum()), len(sm))
    cell = 100 * (sm.smote / sm["none"] - 1)
    N["smote_cells_under_5pct"] = int((cell.abs() < 5).sum())
    low3 = sm["none"].nsmallest(3)
    N["smote_gbm_low3"] = (sorted(k[1] for k in low3.index) == ["gbm"] * 3,
                           [r3(v) for v in low3], bool((sm.smote[low3.index] > 0.96).all()))
    baf = cell.xs("baf")
    N["smote_baf_over_1pct_drop"] = sorted(k[0] for k in baf[baf < -1].index)

    # IID vs Non-IID (rq3_seed_direction.py, SVM v2): extreme clients
    dl = pd.read_csv(DIRECTION / "deltas.csv")
    dl = dl[(dl.tier == "main") & (dl.svm_version.isna() | (dl.svm_version == "v2")) & (dl.status == "ok")]
    if (dl.groupby("seed").size() != 30).any():
        fail(f"{DIRECTION / 'deltas.csv'}: expected 30 main pairs per seed")
    seed_delta = dl.groupby("seed").delta.mean()
    N["seed42_decreases"] = int((dl[dl.seed == 42].delta > 0).sum())
    N["seeds_lower_nonidd"] = sorted(int(x) for x in seed_delta[seed_delta > 0].index)
    ds_delta = dl.groupby(["dataset", "seed"]).delta.mean()
    N["paysim42_ulb4_delta"] = (r3(ds_delta[("paysim", 42)]), r3(ds_delta[("creditcard", 4)]))
    N["largest_in_dataset"] = (int(ds_delta["paysim"].idxmax()), int(ds_delta["creditcard"].idxmax()))
    N["without"] = (r3(dl[(dl.seed == 42) & (dl.dataset != "paysim")].delta.mean()),
                    r3(dl[(dl.seed == 4) & (dl.dataset != "creditcard")].delta.mean()))
    part = pd.read_csv(BUNDLE / "partitions.csv")
    part = part[part.condition == "noniid"]

    def client(ds, seed):
        c = part[(part.dataset == ds) & (part.seed == seed)].sort_values("fraud_rate").iloc[-1]
        return int(c.n_total), int(c.n_minority), round(100 * c.fraud_rate, 1)
    N["extreme_clients"] = {"paysim42": client("paysim", 42), "ulb4": client("creditcard", 4),
                            "baf4": client("baf", 4), "baf2": client("baf", 2)}
    N["baf_extreme_delta"] = (r3(ds_delta[("baf", 4)]), r3(ds_delta[("baf", 2)]))
    N["clients_over_5pct"] = (int((part.fraud_rate > 0.05).sum()), len(part))

    # FedXGBllr PaySim tanpa SMOTE, and LR BAF Non-IID
    m = pd.read_csv(BUNDLE / "metrics_long.csv")
    m = m[m.status == "ok"]

    def auprc(seed, ds, model, cond, arm):
        r = m[(m.seed == seed) & (m.dataset == ds) & (m.model == model)
              & (m.condition == cond) & (m.smote == arm)]
        if len(r) != 1:
            fail(f"metrics_long.csv: {len(r)} rows for {seed}/{ds}/{model}/{cond}/{arm}")
        return float(r.test_auprc.iloc[0])
    fx = d[(d.dataset == "paysim") & (d.model == "fedxgbllr") & (d.arm == "none")].pivot_table(
        index="seed", columns="condition", values="weighted_between")
    N["fx_seed42"] = (r3(fx.loc[42, "iid"]), r3(fx.loc[42, "dirichlet"]))
    N["fx_decrease_seeds"] = int((fx.iid > fx.dirichlet).sum())
    N["fx_means"] = (r3(fx.iid.mean()), r3(fx.dirichlet.mean()))
    N["fx_auprc_min"] = r3(min(auprc(s, "paysim", "fedxgbllr", c, "none")
                               for s in SEEDS for c in ("iid", "noniid")))
    lr = d[(d.dataset == "baf") & (d.model == "lr") & (d.condition == "dirichlet")]
    k42 = lr[lr.seed == 42].set_index("arm").kuncheva
    N["lr_baf42"] = (r3(k42["none"]), r3(k42["smote"]),
                     r3(auprc(42, "baf", "lr", "noniid", "none")), r3(auprc(42, "baf", "lr", "noniid", "smote")))
    tops = {}
    for arm in ("none", "smote"):
        f = pd.read_csv(cell_dir(42, "baf", "lr", "dirichlet", arm) / "importance_per_client_seed.csv")
        tops[arm] = [f.loc[f[f"client_{c}_s11"].idxmax(), "feature"] for c in range(5)]
    N["lr_baf42_tops"] = (Counter(tops["none"]).most_common(1)[0],
                          sum(t.startswith("housing_status") for t in tops["smote"]))
    others = [s for s in SEEDS if s != 42]
    N["lr_baf_others"] = (
        all(lr[(lr.seed == s) & (lr.arm == a)].top_feature.iloc[0] == "prev_address_months_count_missing"
            for s in others for a in ("none", "smote")),
        r3(max(abs(auprc(s, "baf", "lr", "noniid", "smote") - auprc(s, "baf", "lr", "noniid", "none"))
               for s in others)))

    # PaySim top-5 over the ten seeds, and each model's top feature (§4.3.3, <tab-4-rq3-paysim-feature>)
    tops, in5, ncell = {}, Counter(), 0
    for m in MODELS:
        for s in SEEDS:
            for cond in ("iid", "dirichlet"):
                p = cell_dir(s, "paysim", m, cond, "none") / "importance_per_client_seed.csv"
                if not p.is_file():
                    fail(f"missing {p}")
                f = pd.read_csv(p).sort_values(["mean", "feature"], ascending=[False, True])
                tops.setdefault(m, Counter())[f.feature.iloc[0]] += 1
                in5.update(f.feature.iloc[:5])
                ncell += 1
    N["paysim_top5_cells"] = (ncell, {k: in5[k] for k in ("errorBalanceOrig", "newbalanceOrig", "amount",
                                                           "type_CASH_IN", "type_PAYMENT")})
    N["paysim_top1"] = {m: tops[m].most_common(1)[0] for m in MODELS}

    # PaySim fraud pattern, from the raw data (every row)
    raw = ROOT / "data" / "paysim" / "paysim.csv"
    if not raw.is_file():
        fail(f"missing {raw}")
    ps = pd.read_csv(raw, usecols=["type", "amount", "oldbalanceOrg", "newbalanceOrig", "isFraud"])
    fr = ps.isFraud == 1
    eo = ps.newbalanceOrig - ps.oldbalanceOrg + ps.amount   # preprocessing/paysim.py errorBalanceOrig
    pct = lambda x: round(100 * float(x.mean()) + 1e-9, 1)
    N["paysim_pattern"] = (sorted(ps[fr].type.unique()),
                           pct(np.isclose(ps.amount[fr], ps.oldbalanceOrg[fr])),
                           pct(eo[fr].abs() < 1e-6), pct(eo[~fr].abs() < 1e-6))
    return N


STATED = {
    "kernel_spearman": {"bert_fraud": (0.997, 0.961), "fedxgbllr": (0.928, 0.941), "ffd": (0.997, 0.979)},
    "kernel_detected": (281, 330),
    "kernel_noise_limited": (49, 33),
    "overall": (0.954, 0.339),
    "model_mean": {"lr": 0.98, "ffd": 0.962, "svm": 0.955, "bert_fraud": 0.951,
                   "fedxgbllr": 0.947, "gbm": 0.928},
    "model_min": {"lr": 0.896, "ffd": 0.78, "svm": 0.715, "bert_fraud": 0.695,
                  "fedxgbllr": 0.628, "gbm": 0.339},
    "model_kuncheva": {"lr": 0.923, "ffd": 0.899, "svm": 0.885, "bert_fraud": 0.83,
                       "fedxgbllr": 0.836, "gbm": 0.852},
    "kuncheva_overall": (0.871, 233, 660),
    "kuncheva_dataset": {"paysim": 0.87, "creditcard": 0.905, "baf": 0.826},
    "kuncheva_ft_baf": 0.7,
    "top5_share": {"paysim": 83.6, "creditcard": 56.6, "baf": 36.7},
    "dataset_mean": {"paysim": 0.951, "creditcard": 0.961, "baf": 0.949},
    "baf_two_lowest": {"svm": 0.891, "bert_fraud": 0.909},
    "gbm_ulb": {"iid/none": (0.755, 64), "dirichlet/none": (0.863, 24),
                "iid/smote": (0.962, 0), "dirichlet/smote": (0.965, 0)},
    "smote_gbm": (10, 0.088),
    "pairs_test": (20, 30, 0.955, 0.956),
    "pairs_under_5pct": 27,
    "pairs_pct": {("creditcard", "gbm", "none"): 14.4, ("paysim", "gbm", "none"): 10.3,
                  ("baf", "svm", "none"): 9.9, ("paysim", "fedxgbllr", "none"): -4.8,
                  ("paysim", "svm", "none"): -4.4},
    "pairs_iid_low": (0.755, 0.853, 0.837),
    "smote_mean": ((1.0, 0.95, 0.959), 15, 30),
    "smote_cells_under_5pct": 25,
    "smote_gbm_low3": (True, [0.755, 0.853, 0.863], True),
    "smote_baf_over_1pct_drop": ["bert_fraud", "ffd"],
    "smote_ft": (10, 0.029),
    "smote_baf_down": 9,
    "paysim42_ulb4_delta": (0.071, 0.076),
    "largest_in_dataset": (42, 4),
    "extreme_clients": {"paysim42": (3340, 2089, 62.5), "ulb4": (9, 7, 77.8),
                        "baf4": (2110, 2047, 97.0), "baf2": (8685, 6992, 80.5)},
    "baf_extreme_delta": (-0.006, -0.02),
    "clients_over_5pct": (17, 150),
    "fx_seed42": (0.948, 0.88),
    "lr_baf42": (0.868, 1.0, 0.139, 0.097),
    "lr_baf42_tops": (("prev_address_months_count_missing", 5), 4),
    "lr_baf_others": (True, 0.006),
    "paysim_top5_cells": (120, {"errorBalanceOrig": 120, "newbalanceOrig": 94, "amount": 73, "type_CASH_IN": 62,
                                "type_PAYMENT": 60}),
    "paysim_top1": {"lr": ("errorBalanceOrig", 20), "svm": ("errorBalanceOrig", 20),
                    "gbm": ("errorBalanceOrig", 15), "ffd": ("errorBalanceOrig", 12),
                    "bert_fraud": ("type_PAYMENT", 18), "fedxgbllr": ("errorBalanceOrig", 20)},
    "paysim_pattern": (["CASH_OUT", "TRANSFER"], 97.8, 99.5, 19.3),
}


def main():
    got = numbers(load())
    bad = [f"  {k}: §4.3 states {STATED[k]!r}, data give {got[k]!r}"
           for k in STATED if got[k] != STATED[k]]
    if bad:
        fail("numbers disagree with §4.3:\n" + "\n".join(bad))
    print(f"rq3_ten_seeds: all {len(STATED)} groups of §4.3 numbers match the data")


if __name__ == "__main__":
    main()
