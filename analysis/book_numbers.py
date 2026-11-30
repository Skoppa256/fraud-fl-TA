#!/usr/bin/env python3
"""Every number BAB 4 prints, computed from the experiment CSVs.

    python analysis/book_numbers.py                # the record (results/)
    python analysis/book_numbers.py --seed 42      # results/seeds/seed42/
    python analysis/book_numbers.py --check        # compare tables with content.typ

The BAB 4 tables in buku/content.typ are typed by hand. This script prints each
of them in the same Typst markup, plus the numbers the prose quotes, so that no
value has to be copied by hand. ``--check`` extracts the cells of every table
below from buku/content.typ (read only) and reports each cell that differs.

Sources (read only):
  performance  <root>/clean_summary.csv               (96 cells)
  RQ3          <root>/shap_v2/shap_summary_v2.csv     (main cells: local
               background, explainer of record, federated -> 66 cells)
where <root> is results/ (the record) or results/seeds/seed<N>/.

Rounding (reproduces the book): AUPRC, Recall@5%FPR, correlations and
Kuncheva to 3 decimals half-up; calibration slope to 2; medians of correlation
and the two-seed agreement to 4. A relative change (%) is computed from the
unrounded values, 1 decimal. A SHAP-table delta is the difference of the
already rounded values. Indonesian format: decimal comma, typographic minus.

Writes nothing. Standard library only.
"""

from __future__ import annotations

import argparse
import csv
import re
import statistics
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONTENT = ROOT / "buku" / "content.typ"

MODELS = ["lr", "svm", "gbm", "ffd", "bert_fraud", "fedxgbllr"]
NAME = {"lr": "LR", "svm": "SVM", "gbm": "GBM", "ffd": "FFD",
        "bert_fraud": "BERT", "fedxgbllr": "FedXGBllr", "xgb": "XGBoost"}
DS = {"creditcard": "ULB", "baf": "BAF", "paysim": "PaySim"}
KERNEL = {"ffd", "bert_fraud", "fedxgbllr"}
DASH = "—"
NONIID = "Non-IID ($alpha$ = 0,5)"


# --------------------------------------------------------------------------- #
# formatting
# --------------------------------------------------------------------------- #
def dec(x) -> Decimal:
    if isinstance(x, Decimal):
        return x
    if isinstance(x, str):
        return Decimal(x)
    return Decimal(repr(float(x)))


def rnd(x, nd: int) -> Decimal:
    return dec(x).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP)


def idn(x, nd: int) -> str:
    return str(rnd(x, nd)).replace("-", "−").replace(".", ",")


def signed(d: Decimal, nd: int, suffix: str = "") -> str:
    """'+0,092', '−0,004', '0,000'. A value that rounds to zero is written
    without a sign ('0,0%', '0,000'), whatever its unrounded sign (the
    author's rule, 2026-11-30)."""
    mag = rnd(abs(d), nd)
    sign = "" if mag == 0 else ("+" if d > 0 else "−")
    return f"{sign}{idn(mag, nd)}{suffix}"


def pct_change(a, b) -> str:
    rel = (dec(b) - dec(a)) / dec(a) * 100
    return signed(rel, 1, "%")


def cell(s: str) -> str:
    return f"[{s}]"


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #
def fail(msg: str) -> None:
    sys.exit(f"book_numbers: {msg}")


def read(path: Path):
    if not path.is_file():
        fail(f"missing input: {path}")
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


class Perf:
    def __init__(self, path: Path):
        self.rows = read(path)
        if len(self.rows) != 96:
            fail(f"{path}: expected 96 cells, found {len(self.rows)}")
        self.by = {}
        for r in self.rows:
            k = (r["dataset"], r["model"], r["scheme"], r["oversampling"])
            if k in self.by:
                fail(f"{path}: duplicate cell {k}")
            self.by[k] = r

    def has(self, ds, m, sch, ov):
        return (ds, m, sch, ov) in self.by

    def v(self, ds, m, sch, ov, col="test_auprc"):
        r = self.by.get((ds, m, sch, ov))
        if r is None:
            fail(f"no cell {(ds, m, sch, ov)}")
        x = r[col].strip()
        return None if x in ("", "nan", "NaN") else dec(x)

    def fl_cells(self, ds, m):
        return [(sch, ov) for (d, mm, sch, ov) in self.by
                if d == ds and mm == m and sch != "centralized"]


class Shap:
    def __init__(self, path: Path):
        rows = read(path)
        self.main = [r for r in rows if r["bg"] == "local"
                     and r["explainer"] in ("linear", "tree", "kernel")
                     and r["condition"] != "centralized"]
        if len(self.main) != 66:
            fail(f"{path}: expected 66 main federated cells, found {len(self.main)}")
        self.by = {(r["dataset"], r["model"], r["condition"], r["arm"]): r
                   for r in self.main}

    def v(self, ds, m, cond, arm, col="weighted_between"):
        return dec(self.by[(ds, m, cond, arm)][col])

    def pairs(self, col):
        """(ds, model, arm, iid, noniid) for the 30 IID/Non-IID pairs."""
        out = []
        for ds in ("baf", "creditcard", "paysim"):
            for arm in ("none", "smote"):
                for m in MODELS:
                    a, b = (ds, m, "iid", arm), (ds, m, "dirichlet", arm)
                    if a in self.by and b in self.by:
                        out.append((ds, m, arm, dec(self.by[a][col]), dec(self.by[b][col])))
        if len(out) != 30:
            fail(f"expected 30 IID/Non-IID pairs, found {len(out)}")
        return out


# --------------------------------------------------------------------------- #
# tables (each returns a list of rows; a row is a list of cell markup strings)
# --------------------------------------------------------------------------- #
def t_metric(P, ds, col):
    rows = []
    for m in MODELS + ["xgb"]:
        r = [cell(NAME[m])]
        for sch in ("centralized", "dirichlet", "iid"):
            if P.has(ds, m, sch, "none"):
                r.append(cell(idn(P.v(ds, m, sch, "none", col), 3)))
            else:
                r.append(cell(DASH))
        rows.append(r)
    return rows


CAL_ROWS = {
    "creditcard": [("centralized", "none", "Terpusat, tanpa SMOTE"),
                   ("centralized", "smote", "Terpusat, SMOTE"),
                   ("dirichlet", "none", f"{NONIID}, tanpa SMOTE"),
                   ("dirichlet", "smote", f"{NONIID}, SMOTE"),
                   ("iid", "none", "IID, tanpa SMOTE"),
                   ("iid", "smote", "IID, SMOTE")],
    "baf": [("centralized", "none", "Terpusat, tanpa SMOTE"),
            ("dirichlet", "none", f"{NONIID}, tanpa SMOTE"),
            ("dirichlet", "smote", f"{NONIID}, SMOTE"),
            ("iid", "none", "IID, tanpa SMOTE")],
}
CAL_ROWS["paysim"] = CAL_ROWS["creditcard"]
CAL_COLS = ["lr", "gbm", "ffd", "bert_fraud", "fedxgbllr", "xgb"]


def t_cal(P):
    rows = []
    for ds in ("creditcard", "baf", "paysim"):
        rows.append([f"table.cell(colspan: 7)[*{DS[ds]}*]"])
        for sch, ov, label in CAL_ROWS[ds]:
            r = [cell(label)]
            for m in CAL_COLS:
                if not P.has(ds, m, sch, ov):
                    r.append(cell(DASH))
                    continue
                x = P.v(ds, m, sch, ov, "test_cal_slope")
                r.append(cell("n/d" if x is None else idn(x, 2)))
            rows.append(r)
    return rows


DONG = [("TabTransformer", "0,1080"), ("FFN", "0,1234"), ("LightGBM", "0,1442"),
        ("FCorrTransformer", "0,1458"), ("FT-Transformer + CAR", "0,1602"),
        ("FT-Transformer", "0,1607")]  # literature values (Dong et al.), not ours
COND = {("iid", "none"): "federated, IID",
        ("dirichlet", "none"): f"federated, {NONIID}",
        ("dirichlet", "smote"): f"federated, {NONIID}, SMOTE"}


def best_fl(P, ds, m):
    """(value, (scheme, oversampling)) of a model's best federated cell."""
    return max(((P.v(ds, m, sch, ov), (sch, ov)) for sch, ov in P.fl_cells(ds, m)),
               key=lambda t: t[0])


def t_bench(P):
    rows = [[f'table.cell(rowspan: 6)[#cite(<dong2026fcorr>, form: "prose")]']]
    for name, v in DONG:
        rows.append([cell(name), cell(v), cell("terpusat")])
    ours = sorted(((best_fl(P, "baf", m), m) for m in MODELS),
                  key=lambda t: t[0][0], reverse=True)
    rows.append(["table.cell(rowspan: 7)[Studi ini]"])
    for i, ((v, where), m) in enumerate(ours):
        s = idn(v, 4)
        rows.append([cell(NAME[m]), cell(f"*{s}*" if i == 0 else s), cell(COND[where])])
    rows.append([cell("XGBoost"), cell(idn(P.v("baf", "xgb", "centralized", "none"), 4)),
                 cell("n/a (terpusat)")])
    return rows


def t_delta(P, groups, a, b, col="test_auprc"):
    """groups: [(ds, label)], a/b: (scheme, ov) -> rows with % change."""
    rows = []
    for ds, label in groups:
        rows.append([f"table.cell(rowspan: 6)[{label}]"])
        for m in MODELS:
            x, y = P.v(ds, m, *a, col), P.v(ds, m, *b, col)
            rows.append([cell(NAME[m]), cell(idn(x, 3)), cell(idn(y, 3)), cell(pct_change(x, y))])
    return rows


def t_baf_smote(P, col):
    spec = [("Best-model selection", ["gbm"]), ("Tree ensemble aggregation", ["fedxgbllr"]),
            ("FedAvg", ["lr", "svm"]), ("Accuracy-weighted FedAvg", ["ffd", "bert_fraud"])]
    rows = []
    for grp, ms in spec:
        if len(ms) > 1:
            rows.append([f"table.cell(rowspan: {len(ms)})[{grp}]"])
        for m in ms:
            x = P.v("baf", m, "dirichlet", "none", col)
            y = P.v("baf", m, "dirichlet", "smote", col)
            head = [] if len(ms) > 1 else [cell(grp)]
            rows.append(head + [cell(NAME[m]), cell(idn(x, 3)), cell(idn(y, 3)), cell(pct_change(x, y))])
    return rows


def t_rq3_kuncheva(S):
    rows = []
    for ds in ("baf", "creditcard", "paysim"):
        r = [cell(DS[ds])]
        for m in ("lr", "svm", "gbm"):
            cells = [c for c in S.main if c["dataset"] == ds and c["model"] == m]
            for col in ("kuncheva", "jaccard_at5"):
                r.append(cell(idn(statistics.fmean(dec(c[col]) for c in cells), 3)))
        rows.append(r)
    return rows


def t_rq3_pairs(S, col, arm, datasets):
    rows = []
    for ds in datasets:
        rows.append([f"table.cell(rowspan: 6)[{DS[ds]}]"])
        for m in MODELS:
            a = rnd(S.v(ds, m, "iid", arm, col), 3)
            b = rnd(S.v(ds, m, "dirichlet", arm, col), 3)
            rows.append([cell(NAME[m]), cell(idn(a, 3)), cell(idn(b, 3)), cell(signed(b - a, 3))])
    return rows


def t_rq3_smote(S):
    spec = [("creditcard", "gbm"), ("baf", "lr"), ("baf", "svm")]
    rows = []
    for ds, m in spec:
        rows.append([cell(f"{DS[ds]} -- {NAME[m]}"),
                     cell(idn(S.v(ds, m, "dirichlet", "none", "kuncheva"), 3)),
                     cell(idn(S.v(ds, m, "dirichlet", "smote", "kuncheva"), 3)),
                     "[…teks…]"])
    return rows


def t_rq3_seeds(S):
    rows = []
    for m in ("ffd", "bert_fraud", "fedxgbllr"):
        cells = [c for c in S.main if c["model"] == m]
        within = statistics.median(dec(c["weighted_within"]) for c in cells)
        between = statistics.median(dec(c["weighted_between"]) for c in cells)
        det = sum(c["verdict"] == "clients_differ" for c in cells)
        rows.append([cell(NAME[m]), cell(idn(within, 4)), cell(idn(between, 4)),
                     cell(f"{det} dari {len(cells)}")])
    return rows


def tables(P, S):
    return {
        "tab-4-auprc-ulb": t_metric(P, "creditcard", "test_auprc"),
        "tab-4-auprc-baf": t_metric(P, "baf", "test_auprc"),
        "tab-4-auprc-paysim": t_metric(P, "paysim", "test_auprc"),
        "tab-4-rfpr-ulb": t_metric(P, "creditcard", "test_recall_at_fpr"),
        "tab-4-rfpr-baf": t_metric(P, "baf", "test_recall_at_fpr"),
        "tab-4-rfpr-paysim": t_metric(P, "paysim", "test_recall_at_fpr"),
        "tab-4-cal-slope": t_cal(P),
        "tab-4-baf-auprc-bench": t_bench(P),
        "tab-4-iid-noniid": t_delta(P, [("creditcard", "ULB"), ("baf", "BAF"), ("paysim", "PaySim")],
                                    ("iid", "none"), ("dirichlet", "none")),
        "tab-4-iid-smote": t_delta(P, [("creditcard", "ULB"), ("paysim", "PaySim")],
                                   ("iid", "none"), ("iid", "smote")),
        "tab-4-baf-smote": t_baf_smote(P, "test_auprc"),
        "tab-4-baf-smote-rfpr": t_baf_smote(P, "test_recall_at_fpr"),
        "tab-4-rq3-kuncheva": t_rq3_kuncheva(S),
        "tab-4-rq3-noniid": t_rq3_pairs(S, "weighted_between", "none", ["baf", "creditcard", "paysim"]),
        "tab-4-rq3-noniid-smote": t_rq3_pairs(S, "weighted_between", "smote", ["creditcard", "paysim"]),
        "tab-4-rq3-kuncheva-noniid": t_rq3_pairs(S, "kuncheva", "none", ["baf", "creditcard", "paysim"]),
        "tab-4-rq3-kuncheva-noniid-smote": t_rq3_pairs(S, "kuncheva", "smote", ["creditcard", "paysim"]),
        "tab-4-rq3-smote": t_rq3_smote(S),
        "tab-4-rq3-seeds": t_rq3_seeds(S),
    }


# --------------------------------------------------------------------------- #
# numbers the prose quotes
# --------------------------------------------------------------------------- #
def prose(P, S):
    out = {}
    a3 = lambda x: idn(x, 3)

    # §4.1.1 calibration (P01, P02)
    fx = [(P.v(ds, "fedxgbllr", sch, ov, "test_cal_slope"), ds, sch, ov)
          for ds in DS for sch, ov in P.fl_cells(ds, "fedxgbllr")]
    fxv = [x for x, *_ in fx if x is not None]
    out["fedxgbllr slope n/d cells"] = sum(x is None for x, *_ in fx)
    if fxv:
        out["fedxgbllr slope min–max, median (FL)"] = (
            f"{idn(min(fxv), 2)}–{idn(max(fxv), 2)}, median {idn(statistics.median(fxv), 2)}")
    ps = [x for x, ds, *_ in fx if ds == "paysim" and x is not None]
    if ps:
        out["fedxgbllr slope PaySim min–max"] = f"{idn(min(ps), 2)}–{idn(max(ps), 2)}"
    out["fedxgbllr slope > 1 datasets"] = sorted({DS[ds] for x, ds, *_ in fx
                                                  if x is not None and rnd(x, 2) > 1})
    out["fedxgbllr slope ULB SMOTE"] = [idn(x, 2) for x, ds, sch, ov in fx
                                        if ds == "creditcard" and ov == "smote"]
    for m in ("gbm", "lr"):
        out[f"{NAME[m]} slope PaySim (all cells)"] = [
            idn(P.v("paysim", m, sch, ov, "test_cal_slope"), 2)
            for sch, ov in [(s, o) for s, o in [("centralized", "none"), ("centralized", "smote"),
                                                ("dirichlet", "none"), ("dirichlet", "smote"),
                                                ("iid", "none"), ("iid", "smote")]]]
    for ov in ("none", "smote"):
        v = [rnd(P.v("creditcard", "lr", sch, ov, "test_cal_slope"), 2)
             for sch in ("centralized", "dirichlet", "iid")]
        out[f"LR slope ULB {ov} min–max (incl. terpusat)"] = f"{idn(min(v), 2)}–{idn(max(v), 2)}"
        # P01 quotes the federated cells only, the definition P02 uses
        out[f"LR slope ULB {ov} min–max (federated cells)"] = f"{idn(min(v[1:]), 2)}–{idn(max(v[1:]), 2)}"
    fxub = [x for x, ds, *_ in fx if ds != "paysim" and x is not None]
    if fxub:
        out["fedxgbllr slope ULB+BAF min–max"] = f"{idn(min(fxub), 2)}–{idn(max(fxub), 2)}"
    # "Median calibration slope" of LR/GBM/FFD/BERT (§4.1.1). The record's
    # 0,86–0,97 is the median over ALL of a model's cells (terpusat and
    # federated, both arms). From the re-run on the book quotes the median over
    # the FEDERATED cells only (IID and Non-IID, both arms), as its sentence
    # says ("model federated lainnya") — the author's decision, 2026-11-30.
    # XGBoost's 1,23 is the median over its terpusat cells.
    for tag, keep in (("all cells", lambda k: True),
                      ("federated cells", lambda k: k[2] != "centralized")):
        med = {m: statistics.median([P.v(*k, "test_cal_slope") for k in P.by
                                     if k[1] == m and keep(k)
                                     and P.v(*k, "test_cal_slope") is not None])
               for m in ("lr", "gbm", "ffd", "bert_fraud")}
        out[f"median slope per model ({tag})"] = {NAME[m]: idn(v, 2) for m, v in med.items()}
        out[f"median slope LR/GBM/FFD/BERT min–max ({tag})"] = (
            f"{idn(min(med.values()), 2)}–{idn(max(med.values()), 2)}")
    xg = [P.v(ds, "xgb", "centralized", ov, "test_cal_slope")
          for ds in DS for ov in ("none", "smote") if P.has(ds, "xgb", "centralized", ov)]
    out["median slope XGBoost terpusat"] = idn(statistics.median(xg), 2)
    for m in ("ffd", "bert_fraud"):
        out[f"{NAME[m]} slope BAF Non-IID SMOTE"] = idn(
            P.v("baf", m, "dirichlet", "smote", "test_cal_slope"), 2)

    # §4.1.2 (Task 4 rows, P03)
    for m in ("lr", "svm"):
        for ds in ("paysim", "creditcard"):
            v, w = best_fl(P, ds, m)
            out[f"best FL {NAME[m]} {DS[ds]}"] = f"{a3(v)} ({w[0]}, {w[1]})"
    for ds in DS:
        v, w = best_fl(P, ds, "fedxgbllr")
        out[f"best FL FedXGBllr {DS[ds]}"] = f"{a3(v)} ({w[0]}, {w[1]})"
    for label, (ds, sch, ov) in {"BAF IID": ("baf", "iid", "none"),
                                 "BAF Non-IID SMOTE": ("baf", "dirichlet", "smote"),
                                 "PaySim Non-IID": ("paysim", "dirichlet", "none")}.items():
        out[f"{label}: FFD, BERT, FedXGBllr"] = ", ".join(
            a3(P.v(ds, m, sch, ov)) for m in ("ffd", "bert_fraud", "fedxgbllr"))
    bests = {ds: {m: best_fl(P, ds, m) for m in MODELS} for ds in DS}
    u = bests["creditcard"]
    out["ULB best FL per model"] = {NAME[m]: f"{a3(v)} ({w[0]}, {w[1]})" for m, (v, w) in u.items()}
    out["ULB FedXGBllr − FFD (best FL, rounded / unrounded)"] = (
        f"{signed(rnd(u['fedxgbllr'][0], 3) - rnd(u['ffd'][0], 3), 3)} / "
        f"{signed(u['fedxgbllr'][0] - u['ffd'][0], 4)}")
    out["ULB models with best FL above FedXGBllr"] = [NAME[m] for m in MODELS
                                                       if u[m][0] > u["fedxgbllr"][0]]
    out["BAF models with best FL above FedXGBllr"] = [NAME[m] for m in MODELS
                                                       if bests["baf"][m][0] > bests["baf"]["fedxgbllr"][0]]

    # §4.1.3
    allv = {ds: max((P.v(*k), k) for k in P.by if k[0] == ds) for ds in DS}
    for ds, (v, k) in allv.items():
        base = dec(P.by[k]["baseline_auprc"])
        out[f"best AUPRC {DS[ds]} (any cell)"] = (
            f"{a3(v)} {k[1:]} = {int(rnd(v / base, 0))} kali batas bawah")
    v, w = bests["baf"]["bert_fraud"]
    out["BERT BAF FL cells"] = {f"{s}/{o}": a3(P.v("baf", "bert_fraud", s, o))
                                for s, o in P.fl_cells("baf", "bert_fraud")}
    out["BERT BAF terpusat"] = a3(P.v("baf", "bert_fraud", "centralized", "none"))

    # §4.2.1 (P04, P05)
    for ds in DS:
        out[f"Δ Non-IID {DS[ds]}"] = {NAME[m]: pct_change(P.v(ds, m, "iid", "none"),
                                                          P.v(ds, m, "dirichlet", "none"))
                                      for m in MODELS}
    for m in ("bert_fraud", "ffd", "svm"):
        x, y = P.v("paysim", m, "iid", "none"), P.v("paysim", m, "dirichlet", "none")
        out[f"PaySim {NAME[m]} IID→Non-IID"] = f"{a3(x)} → {a3(y)} ({pct_change(x, y)})"

    # §4.2.2 (Task 4) — the % come from tab-4-baf-smote
    for m in MODELS:
        out[f"BAF Non-IID SMOTE effect {NAME[m]}"] = pct_change(
            P.v("baf", m, "dirichlet", "none"), P.v("baf", m, "dirichlet", "smote"))
    for ds in ("creditcard", "paysim"):
        out[f"IID SMOTE effect {DS[ds]}"] = {NAME[m]: pct_change(P.v(ds, m, "iid", "none"),
                                                                 P.v(ds, m, "iid", "smote"))
                                             for m in MODELS}
    rf = {m: dec(pct_change(P.v("baf", m, "dirichlet", "none", "test_recall_at_fpr"),
                            P.v("baf", m, "dirichlet", "smote", "test_recall_at_fpr"))
                 .replace("−", "-").replace(",", ".").rstrip("%")) for m in MODELS}
    au = {m: dec(out[f"BAF Non-IID SMOTE effect {NAME[m]}"].replace("−", "-")
                 .replace(",", ".").rstrip("%")) for m in MODELS}
    order = lambda d: [NAME[m] for m in sorted(d, key=lambda m: d[m], reverse=True)]
    out["BAF SMOTE order, mildest→worst (AUPRC)"] = order(au)
    out["BAF SMOTE order, mildest→worst (Recall@5%FPR)"] = order(rf)
    rb = [P.v("baf", m, sch, "none", "test_recall_at_fpr")
          for m in MODELS + ["xgb"] for sch in ("centralized", "dirichlet", "iid")
          if P.has("baf", m, sch, "none")]
    out["BAF Recall@5%FPR mean (tanpa SMOTE table cells)"] = idn(statistics.fmean(rb), 3)
    for ds in DS:
        v = [P.v(*k) for k in P.by if k[0] == ds]
        out[f"AUPRC {DS[ds]} all 32/ cells min–max"] = f"{a3(min(v))}–{a3(max(v))} (n={len(v)})"

    # Kesimpulan 1, 3
    out["Kesimpulan 1 BAF best FL (4 dp)"] = {NAME[m]: idn(bests["baf"][m][0], 4) for m in MODELS}
    out["FedXGBllr PaySim FL AUPRC"] = [idn(P.v("paysim", "fedxgbllr", s, o), 3)
                                        for s, o in P.fl_cells("paysim", "fedxgbllr")]
    out["LR BAF Non-IID AUPRC none→smote"] = (
        f"{a3(P.v('baf', 'lr', 'dirichlet', 'none'))} → {a3(P.v('baf', 'lr', 'dirichlet', 'smote'))}")

    # §4.3.1 (P06)
    for m in MODELS:
        v = [dec(c["weighted_between"]) for c in S.main if c["model"] == m]
        out[f"weighted median / range {NAME[m]}"] = (
            f"{idn(statistics.median(v), 4)} / {idn(min(v), 4)}–{idn(max(v), 4)}")
    for m in MODELS:
        v = [dec(c["kuncheva"]) for c in S.main if c["model"] == m]
        out[f"mean Kuncheva {NAME[m]}"] = idn(statistics.fmean(v), 4)

    # §4.3.2 (P08–P12)
    W = S.pairs("weighted_between")
    for ds in DS:
        sub = [(a, b) for d, m, arm, a, b in W if d == ds]
        dn = sum(rnd(b, 3) < rnd(a, 3) for a, b in sub)
        out[f"weighted pairs {DS[ds]}: decrease"] = (
            f"{dn} dari {len(sub)}; mean decrease raw {idn(statistics.fmean(a - b for a, b in sub), 3)}"
            f", from rounded {idn(statistics.fmean(rnd(a, 3) - rnd(b, 3) for a, b in sub), 3)}")
    for grp, ms in (("LR/SVM/GBM", {"lr", "svm", "gbm"}), ("FFD/BERT/FedXGBllr", KERNEL)):
        sub = [(a, b) for d, m, arm, a, b in W if m in ms]
        out[f"weighted {grp}: decrease"] = (
            f"{sum(b < a for a, b in sub)} dari {len(sub)}, mean {idn(statistics.fmean(a - b for a, b in sub), 3)}")
    drops = sorted(((rnd(a, 3) - rnd(b, 3), f"{NAME[m]} {DS[d]} {arm}") for d, m, arm, a, b in W),
                   reverse=True)
    out["weighted largest drops (rounded Δ)"] = [f"{w}: {idn(x, 3)}" for x, w in drops[:6]]
    out["weighted largest rise"] = f"{drops[-1][1]}: {idn(-drops[-1][0], 3)}"
    bert = [(rnd(a, 3) - rnd(b, 3), f"{DS[d]} {arm}") for d, m, arm, a, b in W if m == "bert_fraud"]
    out["BERT weighted: pairs decreasing, largest"] = (
        f"{sum(x > 0 for x, _ in bert)} dari {len(bert)}; {max(bert)[1]} {idn(max(bert)[0], 3)}")
    out["SVM BAF none weighted IID→Non-IID"] = (
        f"{idn(S.v('baf', 'svm', 'iid', 'none'), 3)} → {idn(S.v('baf', 'svm', 'dirichlet', 'none'), 3)}")
    out["FedXGBllr PaySim none weighted IID→Non-IID"] = (
        f"{idn(S.v('paysim', 'fedxgbllr', 'iid', 'none'), 3)} → "
        f"{idn(S.v('paysim', 'fedxgbllr', 'dirichlet', 'none'), 3)}")

    K = S.pairs("kuncheva")
    d = [rnd(a, 3) - rnd(b, 3) for _, _, _, a, b in K]
    out["Kuncheva pairs decrease / increase / same"] = (
        f"{sum(x > 0 for x in d)} / {sum(x < 0 for x in d)} / {sum(x == 0 for x in d)}")
    out["Kuncheva mean decrease (all 30, rounded Δ / raw)"] = (
        f"{idn(statistics.fmean(d), 3)} / {idn(statistics.fmean(a - b for *_, a, b in K), 3)}")
    sub = [(a, b) for ds, m, arm, a, b in K if ds == "paysim"]
    dd = [rnd(a, 3) - rnd(b, 3) for a, b in sub]
    out["Kuncheva PaySim decrease, mean (rounded Δ / raw)"] = (
        f"{sum(x > 0 for x in dd)} dari {len(dd)}; {idn(statistics.fmean(dd), 3)} / "
        f"{idn(statistics.fmean(a - b for a, b in sub), 3)}")
    for grp, ms in (("LR/SVM/GBM", {"lr", "svm", "gbm"}), ("FFD/BERT/FedXGBllr", KERNEL)):
        dd = [rnd(a, 3) - rnd(b, 3) for _, m, _, a, b in K if m in ms]
        out[f"Kuncheva {grp} mean decrease (rounded Δ)"] = idn(statistics.fmean(dd), 3)
    for m in MODELS:
        dd = [rnd(a, 3) - rnd(b, 3) for _, mm, _, a, b in K if mm == m]
        out[f"Kuncheva {NAME[m]} mean decrease (rounded Δ)"] = idn(statistics.fmean(dd), 3)
    kd = sorted(((rnd(a, 3) - rnd(b, 3), f"{NAME[m]} {DS[ds]} {arm}: {idn(a, 3)} → {idn(b, 3)}")
                 for ds, m, arm, a, b in K), reverse=True)
    out["Kuncheva largest drops"] = [w for _, w in kd[:4]]
    out["Kuncheva increases"] = [w for x, w in kd if x < 0]

    for m in MODELS:
        out[f"PaySim Non-IID weighted none→SMOTE {NAME[m]}"] = (
            f"{idn(S.v('paysim', m, 'dirichlet', 'none'), 3)} → {idn(S.v('paysim', m, 'dirichlet', 'smote'), 3)}")
    out["LR BAF Non-IID Kuncheva none→smote"] = (
        f"{idn(S.v('baf', 'lr', 'dirichlet', 'none', 'kuncheva'), 3)} → "
        f"{idn(S.v('baf', 'lr', 'dirichlet', 'smote', 'kuncheva'), 3)}")

    # §4.3.3 (P13)
    kern = [c for c in S.main if c["model"] in KERNEL]
    out["kernel cells: clients_differ / total"] = (
        f"{sum(c['verdict'] == 'clients_differ' for c in kern)} dari {len(kern)}")
    return out


# --------------------------------------------------------------------------- #
# output and --check
# --------------------------------------------------------------------------- #
CELL = re.compile(r"\[((?:[^\[\]])*)\]")


def norm(s: str) -> str:
    return " ".join(s.split())


def book_cells(label: str) -> list:
    text = CONTENT.read_text(encoding="utf-8")
    end = text.find(f") <{label}>")
    if end < 0:
        fail(f"<{label}> not found in {CONTENT}")
    start = text.rfind("#figure(", 0, end)
    block = text[start:end]
    h = block.find("table.header(")
    if h < 0:
        fail(f"<{label}>: no table.header")
    depth, i = 0, h + len("table.header")
    while True:  # skip the balanced header call
        depth += {"(": 1, ")": -1}.get(block[i], 0)
        i += 1
        if depth == 0:
            break
    body = block[i:block.rfind("caption:")]
    return [norm(c) for c in CELL.findall(body)]


def script_cells(rows) -> list:
    return [norm(c) for r in rows for c in CELL.findall(", ".join(r))]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seed", type=int, default=None,
                    help="read results/seeds/seed<N>/ instead of the record")
    ap.add_argument("--check", action="store_true",
                    help="compare every table with buku/content.typ")
    args = ap.parse_args()
    root = ROOT / "results" if args.seed is None else ROOT / "results" / "seeds" / f"seed{args.seed}"
    P = Perf(root / "clean_summary.csv")
    S = Shap(root / "shap_v2" / "shap_summary_v2.csv")
    T = tables(P, S)
    print(f"# source: {root.relative_to(ROOT)}")

    if args.check:
        bad = 0
        for label, rows in T.items():
            got, want = script_cells(rows), book_cells(label)
            if label == "tab-4-rq3-smote":  # free-text column is not computed
                got = [c for c in got if c != "…teks…"]
                want = [c for j, c in enumerate(want) if j % 4 != 3]
            diffs = [(j, g, w) for j, (g, w) in enumerate(zip(got, want)) if g != w]
            if len(got) != len(want):
                diffs.append((-1, f"{len(got)} cells", f"{len(want)} cells"))
            print(f"{'OK  ' if not diffs else 'DIFF'} <{label}>  ({len(want)} cells)")
            for j, g, w in diffs:
                bad += 1
                ctx = want[max(0, j - 4):j] if j >= 0 else []
                print(f"      cell {j}: script {g!r}  book {w!r}   after {ctx}")
        print(f"\n{bad} differing cell(s)")
        sys.exit(1 if bad else 0)

    for label, rows in T.items():
        print(f"\n// ---- <{label}>")
        for r in rows:
            print("    " + ", ".join(r) + ",")
    print("\n// ---- prose")
    for k, v in prose(P, S).items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
