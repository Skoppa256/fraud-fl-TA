#!/usr/bin/env python3
"""Bobot agregasi client 1 per putaran, BAF Non-IID (alpha = 0,5), FFD dan FT-Transformer,
tanpa dan dengan SMOTE — sidang deck, slide 29. Not a book figure.

    python analysis/figures/slide_fig_bobot_client1.py

Writes only slide_figs/slide29_bobot_client1.png. Nothing in buku/ is touched.

Source (seed-42 re-run, read only), per (model, arm):

* results/seeds/seed42/sweep/baf_<arm>_noniid_<model>_a0.5_s42/run.log — the
  lines the aggregation strategy prints every round
  (models/ffd/strategy.py, models/bert_fraud/strategy.py, aggregate_fit):

      [FFD] round r aggregation weights:
        client i: n=<n_c> | local_auprc=<alpha_c> | weight=<normalized_c>

  `weight` is `normalized`, the factor the server multiplies into every
  parameter layer of client i (`norm * params[i]`), i.e. the aggregation
  weight actually used: (n_c/n)·alpha_c renormalised over the five clients.
  `local_auprc` is the raw local AUPRC (alpha_c) and is not plotted. The log
  prints both to four decimals; four is therefore the precision of record.
  The re-run sorts results by client id before aggregating (in_client_order),
  so `client 1` is client id 1; this script also checks its n against the
  partition census.
* results/seeds/seed42/logs/baf/<model>/<model>_dirichlet_alpha0.5_<arm>_seed42_rounds.csv
  — global validation AUPRC per round, cross-checked against the
  `[server] round r | ... val_auprc=` line of the same log.
* results/seeds/seed42/sweep/<run>/completion.json — status and rounds.
* results/analysis/minority_census.csv (frozen, read only) — client 1 of the
  seed-42 BAF Dirichlet 0,5 partition: training size, fraud count, SMOTE count.

The record version of these curves (results/wireframe_client_weights.csv, from
the pre-re-run logs in which clients were printed in arrival order) is not read.

Before drawing, every value the author verified on 2026-12-03 is checked
(REFERENCE); any mismatch stops the script with a non-zero exit and no PNG.
"""

from __future__ import annotations

import json
import re

import numpy as np

import _common as C

OUT = "slide29_bobot_client1.png"
CLIENT = 1
K = 5
ROUNDS = 20
ALPHA = "0.5"
MODELS = [("ffd", "FFD", "FFD"), ("bert_fraud", "bert_fraud", "FT-Transformer")]  # code, log tag, label
ARMS = [("none", "no-smote", "Tanpa SMOTE"), ("smote", "smote", "Dengan SMOTE")]

# Verified by the author on 2026-12-03 (slide 29). Dot-decimal strings.
REFERENCE = {
    "n_train": 391355, "n_fraud": 21,
    "final_weight": {("ffd", "none"): "0.017", ("bert_fraud", "none"): "0.026",
                     ("ffd", "smote"): "0.842", ("bert_fraud", "smote"): "0.852"},
    "ffd_smote_round2_weight": "0.171",
    "ffd_smote_val_from": (2, "0.135"),     # (round, global val AUPRC)
    "ffd_smote_val_to": (ROUNDS, "0.041"),
    "sample_share": "0.56",
}

NAVY = C.FLOOR_COLOR      # Tanpa SMOTE
ORANGE = "#e8812f"        # Dengan SMOTE

HEAD = re.compile(r"^\[(?P<tag>[A-Za-z_]+)\] round (?P<r>\d+) aggregation weights(?P<fb>.*):$")
LINE = re.compile(r"^  client (?P<i>\d+): n=(?P<n>[\d,]+) \| "
                  r"local_auprc=(?P<a>[\d.]+) \| weight=(?P<w>[\d.]+)$")
SERVER = re.compile(r"^\[server\] round (?P<r>\d+) \|.* val_auprc=(?P<v>[\d.]+) ")


def run_dir(model: str, arm_dir: str):
    return C.BAB4_ROOT / "sweep" / f"baf_{arm_dir}_noniid_{model}_a{ALPHA}_s42"


def parse_log(path, tag: str):
    """Per round: list of (client, n, local_auprc, weight) and the server's
    val_auprc. Every irregularity is fatal and names the path.

    run.log mixes the driver's stdout (these prints, in order) with stderr
    lines from flwr, wandb and the Ray actors, and stdout is block-buffered: in
    baf_no-smote_noniid_ffd the round-16 block stops after client 1 and resumes
    ~75 lines later, after "FL finished". Foreign lines are therefore skipped,
    not treated as the end of a block; a block ends only at its own
    `[server] round r` line, which must name the same round."""
    if not path.is_file():
        C.fail(f"aggregation log not found.\n  looked in: {path}")
    C._register(path)
    rounds, server, cur, fallback = {}, {}, None, []
    for ln, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        h = HEAD.match(line)
        if h:
            if h["tag"] != tag:
                C.fail(f"{path}:{ln}: strategy tag {h['tag']!r}, expected {tag!r}")
            if cur is not None:
                C.fail(f"{path}:{ln}: round {h['r']} starts before round {cur} "
                       f"reached its [server] line")
            cur = int(h["r"])
            if cur in rounds:
                C.fail(f"{path}:{ln}: round {cur} aggregated twice (restarted run?)")
            rounds[cur] = []
            if h["fb"]:
                fallback.append(cur)
            continue
        m = LINE.match(line)
        if m:
            if cur is None:
                C.fail(f"{path}:{ln}: client weight line outside an aggregation block")
            rounds[cur].append((int(m["i"]), int(m["n"].replace(",", "")),
                                float(m["a"]), float(m["w"])))
            continue
        s = SERVER.match(line)
        if s:
            r = int(s["r"])
            if r == 0 and cur is None and not rounds:
                continue   # evaluation of the initial model, before any aggregation
            if r != cur or len(rounds[cur]) != K:
                C.fail(f"{path}:{ln}: [server] round {r} closes block {cur} with "
                       f"{len(rounds.get(cur, []))} client lines, expected {K}")
            server[r] = float(s["v"])
            cur = None
        # any other line (flwr / wandb / Ray actor stderr) is skipped
    if cur is not None:
        C.fail(f"{path}: round {cur} has no [server] line")
    if sorted(rounds) != list(range(1, ROUNDS + 1)):
        C.fail(f"{path}: aggregation rounds {sorted(rounds)}, expected 1..{ROUNDS}")
    for r, rows in rounds.items():
        if [c for c, *_ in rows] != list(range(K)):
            C.fail(f"{path}: round {r} lists clients {[c for c, *_ in rows]}, "
                   f"expected 0..{K - 1} in id order")
        s = sum(w for *_, w in rows)
        if abs(s - 1) > 5e-4:   # 5 weights printed to 4 decimals
            C.fail(f"{path}: round {r} weights sum to {s}, not 1")
    if sorted(server) != list(range(1, ROUNDS + 1)):
        C.fail(f"{path}: [server] val_auprc rounds {sorted(server)}, expected 1..{ROUNDS}")
    return rounds, server, fallback


def load():
    cen = C.read_csv(C.MINORITY_CENSUS, ["dataset", "seed", "scheme", "alpha",
                                         "client_id", "n_total", "n_minority",
                                         "n_synthetic"])
    c1 = cen[(cen["dataset"] == "baf") & (cen["seed"] == C.SEED)
             & (cen["scheme"] == "dirichlet") & (cen["alpha"] == float(ALPHA))
             & (cen["client_id"] == CLIENT)]
    if len(c1) != 1:
        C.fail(f"expected one census row for BAF Dirichlet {ALPHA} client {CLIENT}, "
               f"found {len(c1)}\n  path: {C.MINORITY_CENSUS}")
    c1 = c1.iloc[0]
    n_train, n_fraud, n_syn = int(c1["n_total"]), int(c1["n_minority"]), int(c1["n_synthetic"])
    if (n_train, n_fraud) != (REFERENCE["n_train"], REFERENCE["n_fraud"]):
        C.fail(f"census client {CLIENT}: n={n_train}, fraud={n_fraud}; the slide says "
               f"{REFERENCE['n_train']} and {REFERENCE['n_fraud']} ({C.MINORITY_CENSUS})")
    expected_n = {"none": n_train, "smote": n_train + n_syn}

    series = {}
    for model, tag, _lab in MODELS:
        for arm, arm_dir, _alab in ARMS:
            d = run_dir(model, arm_dir)
            comp = C.read_json(d / "completion.json")
            if comp.get("status") != "success" or comp.get("rounds_completed") != ROUNDS:
                C.fail(f"{d / 'completion.json'}: {comp}")
            rounds, server, fallback = parse_log(d / "run.log", tag)
            rc_path = (C.BAB4_ROOT / "logs" / "baf" / model
                       / f"{model}_dirichlet_alpha{ALPHA}_{arm}_seed42_rounds.csv")
            rc = C.read_csv(rc_path, ["round", "val_auprc"])
            if list(rc["round"]) != list(range(1, ROUNDS + 1)):
                C.fail(f"{rc_path}: rounds {list(rc['round'])}, expected 1..{ROUNDS}")
            val = rc["val_auprc"].to_numpy(float)
            off = [r for r, v in zip(rc["round"], val) if abs(server[r] - v) > 5e-5]
            if off:
                C.fail(f"{rc_path} and {d / 'run.log'} disagree on val_auprc in "
                       f"rounds {off}: not the same run")
            n1 = {rows[CLIENT][1] for rows in rounds.values()}
            if n1 != {expected_n[arm]}:
                C.fail(f"{d / 'run.log'}: client {CLIENT} n={sorted(n1)}, census gives "
                       f"{expected_n[arm]} for arm {arm}")
            w = np.array([rounds[r][CLIENT][3] for r in range(1, ROUNDS + 1)])
            share = rounds[1][CLIENT][1] / sum(n for _, n, _, _ in rounds[1])
            series[(model, arm)] = {"w": w, "val": val, "share": share,
                                    "fallback": fallback, "log": d / "run.log"}
            print(f"{model:10s} {arm:5s} {C.rel(d / 'run.log')}: {ROUNDS} rounds x {K} "
                  f"clients; client {CLIENT} n={expected_n[arm]:,}; "
                  f"sample share {share:.4f}; FedAvg-fallback rounds {fallback or 'none'}")
    return series


def check(series) -> float:
    ref = REFERENCE
    checks = []
    for (model, arm), exp in ref["final_weight"].items():
        checks.append((f"bobot akhir (putaran {ROUNDS}) {model} {arm}",
                       series[(model, arm)]["w"][-1], 3, exp))
    fs = series[("ffd", "smote")]
    checks.append(("FFD smote bobot putaran 2", fs["w"][1], 3, ref["ffd_smote_round2_weight"]))
    for key in ("ffd_smote_val_from", "ffd_smote_val_to"):
        r, exp = ref[key]
        checks.append((f"FFD smote AUPRC validasi global putaran {r}", fs["val"][r - 1], 3, exp))
    shares = {arm: series[("ffd", arm)]["share"] for arm, _, _ in ARMS}
    for (model, arm), s in series.items():
        if s["share"] != shares[arm]:
            C.fail(f"sample share differs between models for arm {arm}")
    for arm, s in shares.items():
        checks.append((f"porsi sampel client {CLIENT} ({arm}, n yang dilaporkan ke server)",
                       s, 2, ref["sample_share"]))
    C.check_references(checks, "slide 29")

    # The slide does not name the rounds of 0,135 and 0,041; report every round
    # whose global val AUPRC rounds (half-up) to each value.
    for _key in ("ffd_smote_val_from", "ffd_smote_val_to"):
        _r, v = ref[_key]
        hits = [i + 1 for i, x in enumerate(fs["val"]) if C.half_up(x, 3) == v]
        print(f"  FFD smote: val AUPRC {C.idn(float(v), 3)} in round(s) {hits}")
    lo = int(np.argmin(fs["val"]))
    print(f"  FFD smote: lowest val AUPRC {fs['val'][lo]:.4f} in round {lo + 1}; "
          f"best {fs['val'].max():.4f} in round {int(np.argmax(fs['val'])) + 1}")
    return shares["none"]   # the training-set share, before any oversampling


def draw(series, share) -> None:
    C.apply_style()
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams.update({"font.size": 14, "axes.titlesize": 15, "axes.labelsize": 15,
                         "xtick.labelsize": 13, "ytick.labelsize": 13,
                         "legend.fontsize": 14})
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 4.6), sharey=True, layout="constrained")
    x = np.arange(1, ROUNDS + 1)
    style = {"none": dict(color=NAVY, marker="s"), "smote": dict(color=ORANGE, marker="o")}
    for ax, (model, _tag, lab) in zip(axes, MODELS):
        ax.axhline(share, color=C.INK2, linestyle=(0, (5, 3)), linewidth=1.3, zorder=1)
        ax.text(ROUNDS + 0.3, share + 0.025, f"porsi sampel {C.idn(float(C.half_up(share, 2)), 2)}",
                ha="right", va="bottom", fontsize=12, color=C.INK2)
        for arm, _d, _alab in ARMS:
            ax.plot(x, series[(model, arm)]["w"], linewidth=1.8, markersize=5.5,
                    zorder=3, **style[arm])
        ax.set_title(lab, fontweight="bold")
        ax.set_xlim(0.3, ROUNDS + 0.7)
        ax.set_xticks([1, 5, 10, 15, 20])
        ax.set_xlabel("Putaran")
        ax.set_ylim(0, 1)
        ax.set_yticks(np.arange(0, 1.0001, 0.2))
        ax.yaxis.set_major_formatter(C.idn_formatter(1))
        ax.grid(axis="y", color=C.RULE, linewidth=0.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel(f"Bobot client {CLIENT}")
    handles = [Line2D([], [], linewidth=1.8, markersize=6.5, **style[arm], label=alab)
               for arm, _d, alab in reversed(ARMS)]
    fig.legend(handles=handles, loc="outside upper center", ncol=2, frameon=False)
    C.save(fig, OUT, out_dir=C.SLIDE_FIGS, exact_size=True)


def main() -> None:
    series = load()
    share = check(series)
    draw(series, share)


if __name__ == "__main__":
    main()
