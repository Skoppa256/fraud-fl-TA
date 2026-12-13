"""Draft figures for the model ranking (reads results/ranking/, writes results/ranking/figs/).

    ~/miniconda3/envs/fraud-fl/bin/python analysis/ranking/figs.py --lang en
    ~/miniconda3/envs/fraud-fl/bin/python analysis/ranking/figs.py --lang id

1. CD diagram, scopes A and B (Nemenyi, alpha 0.05; descriptive, blocks not independent)
2. Rank heatmap: models x 16 blocks, cell = rank, small label = seed-mean AUPRC
3. Mean rank vs max regret, scopes A and B, one point per model

Paradigm colours are the seeds dashboard's (analysis/seeds/dashboard/page.css).
Nothing is written to buku/: book versions are made only after the author approves.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
IN = ROOT / "results/ranking"
OUT = IN / "figs"

PCOL = {"best_model": "#b0459a", "tree_ensemble": "#12936a", "fedavg": "#2a78d6", "acc_weighted": "#d9501e"}
INK, MUTED, GRID, SURF = "#1f1e1d", "#6b6a68", "#d8d6d0", "#ffffff"
ORDER = ["gbm", "fedxgbllr", "lr", "svm", "ffd", "bert_fraud"]          # by paradigm
MARK = {"lr": "o", "svm": "s", "ffd": "o", "bert_fraud": "s", "gbm": "o", "fedxgbllr": "o"}

T = {
    "en": {
        "cd_title": "Mean rank across blocks, scope {s} ({n} blocks)",
        "cd_note": "Nemenyi CD = {cd} (α = 0.05, k = 6). Bars join models closer than the CD. "
                   "Blocks are not independent (3 datasets); descriptive.",
        "rank": "Mean rank (1 = best)",
        "scope": {"A": "all blocks", "B": "federated only"},
        "heat_title": "Rank per block (1 = best); small number = mean test AUPRC over 10 seeds",
        "cond": {"centralized": "Centralized", "iid": "IID", "noniid": "Non-IID"},
        "arm": {"none": "no SMOTE", "smote": "SMOTE"},
        "sc_title": "Best on average vs most robust",
        "sc_x": "Mean rank (1 = best), 95% bootstrap interval over seeds",
        "sc_y": "Max regret: 1 − AUPRC / best AUPRC in the block",
        "par": {"best_model": "Best-model selection", "tree_ensemble": "Tree ensemble",
                "fedavg": "FedAvg", "acc_weighted": "Accuracy-weighted FedAvg"},
        "panel": "Scope {s}: {d} ({n} blocks)",
        "fx_note": "FedXGBllr's centralized cells are plain XGBoost.",
    },
    "id": {
        "cd_title": "Peringkat rata-rata antar blok, cakupan {s} ({n} blok)",
        "cd_note": "CD Nemenyi = {cd} (α = 0,05, k = 6). Garis menghubungkan model yang selisihnya di bawah CD. "
                   "Blok tidak independen (3 dataset); deskriptif.",
        "rank": "Peringkat rata-rata (1 = terbaik)",
        "scope": {"A": "seluruh blok", "B": "federated saja"},
        "heat_title": "Peringkat per blok (1 = terbaik); angka kecil = rata-rata AUPRC test atas 10 seed",
        "cond": {"centralized": "Terpusat", "iid": "IID", "noniid": "Non-IID"},
        "arm": {"none": "Tanpa SMOTE", "smote": "SMOTE"},
        "sc_title": "Terbaik rata-rata dan paling robust",
        "sc_x": "Peringkat rata-rata (1 = terbaik), interval bootstrap 95% atas seed",
        "sc_y": "Regret maksimum: 1 − AUPRC / AUPRC terbaik di blok",
        "par": {"best_model": "Best-model selection", "tree_ensemble": "Tree ensemble",
                "fedavg": "FedAvg", "acc_weighted": "Accuracy-weighted FedAvg"},
        "panel": "Cakupan {s}: {d} ({n} blok)",
        "fx_note": "Sel terpusat FedXGBllr adalah XGBoost biasa.",
    },
}
# label offsets (dx in rank units, dy in regret units) chosen by eye on the drafts
LABEL_AT = {"bert_fraud": (0.0, 0.016, "center", "bottom"), "ffd": (0.12, 0.010, "left", "bottom"),
            "gbm": (0.12, -0.012, "left", "top"), "fedxgbllr": (0.12, 0.012, "left", "bottom"),
            "lr": (-0.12, 0.012, "right", "bottom"), "svm": (-0.12, 0.012, "right", "bottom")}
DS = {"paysim": "PaySim", "creditcard": "ULB", "baf": "BAF"}


def num(x, lang, nd=3):
    s = f"{x:.{nd}f}"
    return s.replace(".", ",") if lang == "id" else s


def style(ax):
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=9)


def cd_diagram(scope, lang, fried, summ):
    t = T[lang]
    f = fried[scope]
    mr = summ[summ.scope == scope].set_index("entry").mean_rank
    lab = summ[summ.scope == scope].set_index("entry").model
    par = summ[summ.scope == scope].set_index("entry").paradigm
    order = mr.sort_values().index.tolist()
    cd = f["CD"]
    fig, ax = plt.subplots(figsize=(7.2, 3.0), dpi=200)
    fig.patch.set_facecolor(SURF)
    ax.set_xlim(0.6, 6.4); ax.set_ylim(-3.4, 1.4)
    ax.axhline(0, color=MUTED, lw=1)
    for r in range(1, 7):
        ax.plot([r, r], [0, 0.12], color=MUTED, lw=1)
        ax.text(r, 0.22, str(r), ha="center", va="bottom", fontsize=9, color=MUTED)
    ax.plot([1, 1 + cd], [1.0, 1.0], color=INK, lw=2, solid_capstyle="butt")
    for x in (1, 1 + cd):
        ax.plot([x, x], [0.92, 1.08], color=INK, lw=1.5)
    ax.text(1 + cd / 2, 1.13, f"CD = {num(cd, lang, 2)}", ha="center", va="bottom", fontsize=9, color=INK)
    pos = {}
    for e in order:
        tie = [o for o in order if abs(mr[o] - mr[e]) < 1e-9]
        pos[e] = mr[e] + (tie.index(e) - (len(tie) - 1) / 2) * 0.06
    left, right = order[:3], order[3:][::-1]
    for i, e in enumerate(left):
        y = -0.9 - 0.65 * i
        ax.plot([pos[e], pos[e], 0.75], [0, y, y], color=PCOL[par[e]], lw=1.6)
        ax.plot(pos[e], 0, MARK[e], color=PCOL[par[e]], ms=7, mec=SURF, mew=1.5, zorder=3)
        ax.text(0.72, y, f"{lab[e]}  {num(mr[e], lang, 2)}", ha="right", va="center", fontsize=9, color=INK)
    for i, e in enumerate(right):
        y = -0.9 - 0.65 * i
        ax.plot([pos[e], pos[e], 6.25], [0, y, y], color=PCOL[par[e]], lw=1.6)
        ax.plot(pos[e], 0, MARK[e], color=PCOL[par[e]], ms=7, mec=SURF, mew=1.5, zorder=3)
        ax.text(6.28, y, f"{num(mr[e], lang, 2)}  {lab[e]}", ha="left", va="center", fontsize=9, color=INK)
    # contiguous non-separable groups (CD bars)
    runs = []
    for i in range(6):
        j = i
        while j + 1 < 6 and mr[order[j + 1]] - mr[order[i]] < cd:
            j += 1
        if j > i:
            runs.append((i, j))
    runs = [r for r in runs if not any(o != r and o[0] <= r[0] and r[1] <= o[1] for o in runs)]
    for k, (i, j) in enumerate(runs):
        y = -0.35 - 0.16 * k
        ax.plot([mr[order[i]] - 0.03, mr[order[j]] + 0.03], [y, y], color=INK, lw=3, solid_capstyle="round")
    ax.axis("off")
    ax.set_title(t["cd_title"].format(s=scope, n=f["N"]) + f" — {t['scope'][scope]}", fontsize=10.5,
                 color=INK, loc="left")
    note = t["cd_note"].format(cd=num(cd, lang, 2))
    ties = [f"{lab[a]} = {lab[b]}" for i, a in enumerate(order) for b in order[i + 1:] if abs(mr[a] - mr[b]) < 1e-9]
    if ties:
        note += (" Tied: " if lang == "en" else " Sama: ") + ", ".join(ties) + "."
    import textwrap
    fig.text(0.01, 0.01, textwrap.fill(note, 135), fontsize=7.5, color=MUTED, va="bottom")
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    return fig


def heatmap(lang, br, bs):
    t = T[lang]
    a = br[br.scope == "A"]
    blocks = [f"{d}/{c}/{m}" for d in ("paysim", "creditcard", "baf") for c in ("centralized", "iid", "noniid")
              for m in ("none", "smote") if f"{d}/{c}/{m}" in set(a.block)]
    R = a.pivot(index="entry", columns="block", values="rank_mean").loc[ORDER, blocks]
    S = a.pivot(index="entry", columns="block", values="seed_mean").loc[ORDER, blocks]
    lab = bs.drop_duplicates("entry").set_index("entry").model
    par = bs.drop_duplicates("entry").set_index("entry").paradigm
    fig, ax = plt.subplots(figsize=(11.5, 4.3), dpi=200)
    fig.patch.set_facecolor(SURF)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("r", ["#1b4f8f", "#5f93cf", "#c7dbf1", "#f3f7fc"])
    ax.imshow(R.to_numpy(), cmap=cmap, vmin=1, vmax=6, aspect="auto")
    for i in range(R.shape[0]):
        for j in range(R.shape[1]):
            r = R.iat[i, j]
            c = SURF if r <= 2.5 else INK
            rt = f"{r:g}".replace(".", ",") if lang == "id" else f"{r:g}"
            ax.text(j, i - 0.12, rt, ha="center", va="center", fontsize=10, color=c, fontweight="medium")
            ax.text(j, i + 0.25, num(S.iat[i, j], lang), ha="center", va="center", fontsize=6.5, color=c)
    ax.set_yticks(range(len(ORDER)))
    ax.set_yticklabels([lab[e] for e in ORDER], fontsize=9)
    for tl, e in zip(ax.get_yticklabels(), ORDER):
        tl.set_color(INK)
    for k, e in enumerate(ORDER):
        ax.add_patch(plt.Rectangle((-0.5 - 0.14, k - 0.4), 0.09, 0.8, color=PCOL[par[e]], clip_on=False))
    ax.set_xticks(range(len(blocks)))
    ax.set_xticklabels([t["arm"][b.split("/")[2]] for b in blocks], fontsize=7.5, rotation=0)
    # condition and dataset headers
    for j0 in range(len(blocks)):
        d, c, m = blocks[j0].split("/")
        if j0 == 0 or blocks[j0 - 1].split("/")[:2] != [d, c]:
            span = [j for j, b in enumerate(blocks) if b.split("/")[:2] == [d, c]]
            ax.text(np.mean(span), -0.85, t["cond"][c], ha="center", va="bottom", fontsize=8.5, color=INK)
        if j0 == 0 or blocks[j0 - 1].split("/")[0] != d:
            span = [j for j, b in enumerate(blocks) if b.split("/")[0] == d]
            ax.text(np.mean(span), -1.45, DS[d], ha="center", va="bottom", fontsize=10, color=INK, fontweight="bold")
            if j0:
                ax.axvline(j0 - 0.5, color=SURF, lw=4)
    ax.tick_params(length=0)
    ax.tick_params(axis="y", pad=14)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(t["heat_title"], fontsize=10, color=INK, loc="left", pad=62)
    fig.text(0.01, 0.01, t["fx_note"], fontsize=7.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    return fig


def scatter(lang, summ):
    t = T[lang]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), dpi=200, sharey=True)
    fig.patch.set_facecolor(SURF)
    for ax, sc in zip(axes, ("A", "B")):
        s = summ[summ.scope == sc].set_index("entry")
        style(ax)
        ax.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
        for e in ORDER:
            r = s.loc[e]
            col = PCOL[r.paradigm]
            ax.plot([r.mean_rank_ci_lo, r.mean_rank_ci_hi], [r.max_regret] * 2, color=col, lw=2, alpha=0.55,
                    solid_capstyle="round")
            ax.plot(r.mean_rank, r.max_regret, MARK[e], color=col, ms=8, mec=SURF, mew=2, zorder=3)
            dx, dy, ha, va = LABEL_AT.get(e, (0.12, 0.012, "left", "bottom"))
            ax.text(r.mean_rank + dx, r.max_regret + dy, r.model, fontsize=8.5, color=INK, ha=ha, va=va)
        ax.set_xlim(1, 6.2); ax.set_ylim(0, 0.6)
        ax.set_title(t["panel"].format(s=sc, d=t["scope"][sc], n=int(s.n_blocks.iloc[0])), fontsize=10,
                     color=INK, loc="left")
        ax.set_xlabel(t["sc_x"], fontsize=8.5, color=MUTED)
        if lang == "id":
            ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, p: f"{v:g}".replace(".", ",")))
            ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, p: f"{v:.1f}".replace(".", ",")))
    axes[0].set_ylabel(t["sc_y"], fontsize=8.5, color=MUTED)
    hs = [plt.Line2D([], [], marker="o", ls="", color=PCOL[p], ms=7, label=t["par"][p])
          for p in ("best_model", "tree_ensemble", "fedavg", "acc_weighted")]
    fig.legend(handles=hs, loc="upper right", ncol=4, frameon=False, fontsize=8.5, bbox_to_anchor=(0.99, 1.0))
    fig.suptitle(t["sc_title"], x=0.01, ha="left", fontsize=11, color=INK)
    fig.text(0.01, 0.01, t["fx_note"], fontsize=7.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 0.94))
    return fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", choices=["en", "id"], default="en")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    fried = json.loads((IN / "friedman_nemenyi.json").read_text())
    summ = pd.read_csv(IN / "rank_summary.csv")
    br = pd.read_csv(IN / "block_ranks.csv")
    bs = pd.read_csv(IN / "block_scores.csv")
    for sc in ("A", "B"):
        cd_diagram(sc, a.lang, fried, summ).savefig(OUT / f"cd_{sc}_{a.lang}.png", facecolor=SURF)
    heatmap(a.lang, br, bs).savefig(OUT / f"rank_heatmap_{a.lang}.png", facecolor=SURF)
    scatter(a.lang, summ).savefig(OUT / f"rank_vs_regret_{a.lang}.png", facecolor=SURF)
    print(sorted(p.name for p in OUT.glob(f"*_{a.lang}.png")))


if __name__ == "__main__":
    main()
