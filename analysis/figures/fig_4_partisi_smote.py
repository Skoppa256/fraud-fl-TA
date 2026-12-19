#!/usr/bin/env python3
"""Partisi client Non-IID sebelum dan sesudah SMOTE beserta perubahan AUPRC setiap
model, pada lima seed dengan multiplier sintesis terbesar (BAB 4 §4.2.2).

    python analysis/figures/fig_4_partisi_smote.py

Writes three PNGs of one design into buku/resources/:

  fig-4-baf-partisi-smote.png     <fig-4-baf-partisi-smote>     BAF
  fig-4-paysim-partisi-smote.png  <fig-4-paysim-partisi-smote>  PaySim
  fig-4-ulb-partisi-smote.png     <fig-4-ulb-partisi-smote>     ULB

One row per seed: the five seeds whose largest per-client synthesis multiplier
is highest, largest first. Left, four 100% bars with one colour per client:
  Data           the client's share of training rows
  Fraud asli     its share of the real training frauds
  Setelah SMOTE  its share of the frauds after local SMOTE; the hatched part of
                 a segment is synthetic
  Bobot FFD      its accuracy-weighted FedAvg weight in FFD's last round with
                 SMOTE (client_weights.csv)
Right, each federated model's change in test AUPRC due to SMOTE,
100 x (SMOTE / tanpa SMOTE - 1), on that seed.

History: until 2026-12-16 this was fig_4_baf_partisi_smote.py, drawing the first
three bars for all ten BAF seeds. On 2026-12-16 the author asked for the five
seeds of Tabel <tab-4-amp-baf> with the model results beside them (the table was
then dropped), and for the same figure for PaySim and ULB.

Sources (read only): C.TEN_SEED_PARTITIONS, client_weights.csv and
C.TEN_SEED_METRICS of the v2 bundle, Non-IID. Checks before drawing: the seeds,
multipliers, client counts, FFD weights and AUPRC changes §4.2.2 states.
"""

from __future__ import annotations

import _common as C
import _diag as D

COLORS = ["#2a78d6", "#e8702a", "#2e9e6a", "#8a5cd1", "#c9a227"]
MODELS = ["bert_fraud", "gbm", "fedxgbllr", "ffd", "lr", "svm"]  # as <fig-4-stabilitas>
BARS = ["Data", "Fraud asli", "Setelah SMOTE", "Bobot FFD"]
BAR_C, LABEL_FROM = "#6f6f6f", 10.0

# per dataset: output, x-range of the right panel, and what §4.2.2 states
SPEC = {
    "baf": dict(
        out="fig-4-baf-partisi-smote.png", seeds=[42, 2, 3, 4, 1], xlim=(-95, 12),
        amp={42: 185, 2: 53, 3: 50, 4: 15, 1: 13},
        top_w={42: "0.84", 2: "0.90", 3: "0.90"},
        pct={(42, "ffd"): "-70.9", (42, "bert_fraud"): "-70.7", (42, "lr"): "-30.5",
             (2, "fedxgbllr"): "-19.8"},
        clients={}),
    "paysim": dict(
        out="fig-4-paysim-partisi-smote.png", seeds=[7, 6, 3, 1, 2], xlim=(-20, 75),
        amp={6: 232, 7: 2866},
        top_w={},
        pct={},
        # (seed, client) -> (real frauds, synthetic, % data, % FFD weight)
        clients={(7, 4): (9, 25790, "58", "53")}),
    "creditcard": dict(
        out="fig-4-ulb-partisi-smote.png", seeds=[2, 1, 123, 7, 5], xlim=(-25, 25),
        amp={2: 78},
        top_w={},
        pct={},
        clients={(2, 3): (10, 775, "39", "38")}),
}
FFD_MEDIAN = {}  # FFD SMOTE change over ten seeds, when §4.2.2 quotes it (none since 2026-12-16)


def main() -> None:
    C.apply_style()
    parts = C.read_csv(C.TEN_SEED_PARTITIONS, ["seed", "dataset", "condition", "client_id",
                                               "n_minority", "data_share", "smote_synthetic",
                                               "amp"])
    weights = C.read_csv(C.TEN_SEED_BUNDLE / "client_weights.csv",
                         ["seed", "dataset", "condition", "smote", "model", "round",
                          "client_id", "weight", "local_auprc"])
    metrics = C.read_csv(C.TEN_SEED_METRICS, ["seed", "dataset", "model", "condition", "smote",
                                              "status", "test_auprc"])
    # ULB: the top-weight client's local AUPRC over all ten seeds (§4.2.2: 0,79–0,97)
    W = last_round(weights, "creditcard")
    top = W.loc[W.groupby("seed").weight.idxmax()]
    D.expect("ULB top-weight local AUPRC range",
             (C.half_up(top.local_auprc.min(), 2), C.half_up(top.local_auprc.max(), 2)),
             ("0.79", "0.97"))
    sources = dict(C._SOURCES)  # save() clears them; every figure reads the same CSVs
    ready = [(prepare(ds, spec, parts, weights, metrics), spec) for ds, spec in SPEC.items()]
    for (P, pct), spec in ready:  # every check has passed before the first figure is drawn
        C._SOURCES.update(sources)
        draw(P, pct, spec)


def last_round(weights, ds):
    W = weights[(weights.dataset == ds) & (weights.condition == "noniid")
                & (weights.smote == "smote") & (weights.model == "ffd")]
    return W[W["round"] == W.groupby("seed")["round"].transform("max")]


def prepare(ds, spec, parts, weights, metrics):
    name = C.label(C.DATASET_LABEL, ds, "dataset")
    P = parts[(parts.dataset == ds) & (parts.condition == "noniid")].copy()
    top5 = list(P.groupby("seed").amp.max().sort_values(ascending=False).index[:5])
    if top5 != spec["seeds"]:
        C.fail(f"{name}: five largest multipliers are on seeds {top5}, expected {spec['seeds']}")
    P = P[P.seed.isin(spec["seeds"])]
    if (P.groupby("seed").size() != 5).any():
        C.fail(f"{name}: expected 5 Non-IID clients per seed in {C.TEN_SEED_PARTITIONS}")
    P["syn"] = P.smote_synthetic.fillna(0)
    P["fr_share"] = P.n_minority / P.groupby("seed").n_minority.transform("sum")
    after = P.groupby("seed").n_minority.transform("sum") + P.groupby("seed").syn.transform("sum")
    P["real_after"], P["syn_after"] = P.n_minority / after, P.syn / after

    W = last_round(weights, ds)
    W = W[W.seed.isin(spec["seeds"])]
    if (W.groupby("seed").size() != 5).any() or W.seed.nunique() != 5:
        C.fail(f"{name}: client_weights.csv lacks a client in FFD's last SMOTE round")
    P = P.merge(W[["seed", "client_id", "weight"]], on=["seed", "client_id"], how="left",
                validate="one_to_one")

    M = metrics[(metrics.status == "ok") & (metrics.dataset == ds)
                & (metrics.condition == "noniid") & metrics.model.isin(MODELS)]
    A = M.pivot_table(index=["seed", "model"], columns="smote", values="test_auprc")
    if A.isna().any().any() or len(A) != 10 * len(MODELS):
        C.fail(f"{name}: Non-IID tanpa SMOTE / SMOTE is incomplete in {C.TEN_SEED_METRICS}")
    pct = 100 * (A.smote / A["none"] - 1)

    amp = P.groupby("seed").amp.max()
    for s, want in spec["amp"].items():
        D.expect(f"{name} seed {s} largest multiplier", int(round(amp[s])), want)
    for s, want in spec["top_w"].items():
        D.expect(f"{name} seed {s} top FFD weight", C.half_up(P[P.seed == s].weight.max(), 2), want)
    for key, want in spec["pct"].items():
        D.expect(f"{name} seed {key[0]} {key[1]} SMOTE change", C.half_up(pct[key], 1), want)
    for (s, cid), (real, syn, data, w) in spec["clients"].items():
        r = P[(P.seed == s) & (P.client_id == cid)].iloc[0]
        D.expect(f"{name} seed {s} client {cid}",
                 (int(r.n_minority), int(r.syn), C.half_up(100 * r.data_share, 0),
                  C.half_up(100 * r.weight, 0)), (real, syn, data, w))
    if ds in FFD_MEDIAN:
        D.expect(f"{name} FFD median SMOTE change",
                 C.half_up(pct.xs("ffd", level="model").median(), 1), FFD_MEDIAN[ds])
    if ds == "paysim" and min(pct[(6, "ffd")], pct[(7, "ffd")]) <= -1.0:
        C.fail("PaySim seeds 6/7: FFD drops 1% or more; §4.2.2 says no meaningful drop")
    if ds == "baf" and (pct.xs("gbm", level="model").abs() > 1e-12).any():
        C.fail("GBM AUPRC changes under SMOTE on a BAF Non-IID seed; §4.2.2 says it never does")
    P.attrs["amp"] = amp
    return P, pct


def draw(P, pct, spec) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    seeds, amp = spec["seeds"], P.attrs["amp"]
    fig, axes = plt.subplots(len(seeds), 2, figsize=(C.TEXT_WIDTH_IN, 7.4),
                             gridspec_kw={"width_ratios": [2.1, 1], "hspace": 0.45,
                                          "wspace": 0.42})
    for row, s in enumerate(seeds):
        a, b = axes[row]
        g = P[P.seed == s].sort_values("client_id")
        for j, name in enumerate(BARS):
            left = 0.0
            for _, r in g.iterrows():
                c = COLORS[int(r.client_id)]
                if name == "Setelah SMOTE":
                    a.barh(j, r.real_after, left=left, height=0.8, color=c, edgecolor="white", lw=0.5)
                    left += r.real_after
                    if r.syn_after > 0:
                        a.barh(j, r.syn_after, left=left, height=0.8, color=c, alpha=0.45,
                               hatch="//////", edgecolor="white", lw=0.5)
                        left += r.syn_after
                    continue
                w = {"Data": r.data_share, "Fraud asli": r.fr_share, "Bobot FFD": r.weight}[name]
                a.barh(j, w, left=left, height=0.8, color=c, edgecolor="white", lw=0.5)
                if name in ("Data", "Bobot FFD") and w >= 0.12:
                    a.text(left + w / 2, j, f"{C.idn(100 * w)}%", ha="center", va="center",
                           fontsize=6, color="white")
                left += w
        a.set_yticks(range(len(BARS)), BARS, fontsize=7)
        a.invert_yaxis()
        a.set_xlim(0, 1)
        a.tick_params(axis="y", length=0)
        a.set_title(f"Seed {s} (multiplier terbesar {C.idn(amp[s])}×)", fontsize=8,
                    loc="left", fontweight="bold")
        for k in ("top", "right", "left"):
            a.spines[k].set_visible(False)
        last = row == len(seeds) - 1
        a.set_xticks([0, .25, .5, .75, 1],
                     ["0%", "25%", "50%", "75%", "100%"] if last else [], fontsize=7)

        v = [pct[(s, k)] for k in MODELS]
        b.barh(range(len(MODELS)), v, height=0.7, color=BAR_C)
        span = spec["xlim"][1] - spec["xlim"][0]
        for y, x in enumerate(v):
            if abs(x) >= LABEL_FROM:
                lab = C.idn(float(C.half_up(x, 1)), 1).replace("-", "−")
                off = 0.02 * span
                b.text(x - off if x < 0 else x + off, y, lab, ha="right" if x < 0 else "left",
                       va="center", fontsize=6, color=C.INK)
        b.axvline(0, color=C.INK, lw=0.7)
        b.set_yticks(range(len(MODELS)), [C.label(C.MODEL_LABEL, k, "model") for k in MODELS],
                     fontsize=6.5)
        b.invert_yaxis()
        b.set_xlim(*spec["xlim"])
        b.tick_params(axis="y", length=0)
        b.grid(axis="x", color=C.RULE, lw=0.4)
        b.set_axisbelow(True)
        for k in ("top", "right"):
            b.spines[k].set_visible(False)
        b.xaxis.set_major_formatter(C.idn_formatter(0))
        if row == 0:
            b.set_title("Perubahan AUPRC akibat SMOTE (%)", fontsize=8, loc="left")
        b.tick_params(axis="x", labelbottom=last, labelsize=7)

    handles = [Patch(color=c, label=f"Client {k + 1}") for k, c in enumerate(COLORS)]
    handles.append(Patch(facecolor="#bdbdbd", hatch="//////", edgecolor="white",
                         label="Sampel sintetis"))
    D.legend(fig, handles, ncol=6, y=0.0)
    fig.subplots_adjust(left=0.13, right=0.98, top=0.96, bottom=0.07)
    C.save(fig, spec["out"])


if __name__ == "__main__":
    main()
