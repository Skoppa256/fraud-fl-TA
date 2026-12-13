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
Kuncheva to 3 decimals half-up; medians of correlation
and the two-seed agreement to 4. A relative change (%) is computed from the
unrounded values, 1 decimal. A SHAP-table delta is the difference of the
already rounded values. Indonesian format: decimal comma, typographic minus.

Writes nothing. Standard library only.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONTENT = ROOT / "buku" / "content.typ"

MODELS = ["lr", "svm", "gbm", "ffd", "bert_fraud", "fedxgbllr"]
NAME = {"lr": "LR", "svm": "SVM", "gbm": "GBM", "ffd": "FFD",
        "bert_fraud": "FT-Transformer", "fedxgbllr": "FedXGBllr", "xgb": "XGBoost"}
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
        self.root = path.parent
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
        self.root = path.parent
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
    rows.append(["table.cell(rowspan: 7)[Penelitian ini]"])
    for i, ((v, where), m) in enumerate(ours):
        s = idn(v, 4)
        rows.append([cell(NAME[m]), cell(f"*{s}*" if i == 0 else s), cell(COND[where])])
    rows.append([cell("XGBoost"), cell(idn(P.v("baf", "xgb", "centralized", "none"), 4)),
                 cell("n/a (terpusat)")])
    return rows


PARADIGMS = [("FedAvg", ["lr", "svm"]), ("Best-model selection", ["gbm"]),
             ("Accuracy-weighted FedAvg", ["ffd", "bert_fraud"]),
             ("Tree ensemble aggregation", ["fedxgbllr"])]


def where_label(where):
    sch, ov = where
    return ("IID" if sch == "iid" else "Non-IID") + (", SMOTE" if ov == "smote" else "")


def t_best_fl(P):
    """§4.1.2: each model's best federated AUPRC per dataset and the cell it
    comes from. A condition without "SMOTE" is tanpa SMOTE."""
    rows = []
    for para, ms in PARADIGMS:
        for i, m in enumerate(ms):
            r = ([f"table.cell(rowspan: {len(ms)})[{para}]"] if len(ms) > 1 and i == 0
                 else [cell(para)] if len(ms) == 1 else [])
            r.append(cell(NAME[m]))
            for ds in ("creditcard", "baf", "paysim"):
                v, where = best_fl(P, ds, m)
                r.append(cell(f"{idn(v, 3)} ({where_label(where)})"))
            rows.append(r)
    return rows


DLFX_CONDS = [("iid", "none"), ("iid", "smote"), ("dirichlet", "none"), ("dirichlet", "smote")]


def t_dl_fx(P):
    """§4.1.2: FFD, BERT and FedXGBllr in every federated condition.
    "Δ penurunan terbesar" is the larger drop from IID to Non-IID over the two arms
    (tanpa SMOTE: IID -> Non-IID; SMOTE: IID SMOTE -> Non-IID SMOTE), from
    unrounded values; the two cells it compares are bold, and a row with no
    decrease in either arm shows "—" with nothing bold. BAF has no IID SMOTE
    cell because SMOTE skips every BAF IID client (ratio >= 0,01, census
    `target_met`), so its SMOTE arm is compared with IID tanpa SMOTE."""
    rows = []
    for ds in ("creditcard", "baf", "paysim"):
        for i, m in enumerate(("ffd", "bert_fraud", "fedxgbllr")):
            vals = [P.v(ds, m, s, o) if P.has(ds, m, s, o) else None for s, o in DLFX_CONDS]
            iid_s = 1 if vals[1] is not None else 0   # BAF: IID tanpa stands in
            arms = [(0, 2), (iid_s, 3)]
            ref, tgt = min(arms, key=lambda a: (vals[a[1]] - vals[a[0]]) / vals[a[0]])
            drop = vals[tgt] < vals[ref]  # no decrease in either arm: "—", nothing bold
            r = [f"table.cell(rowspan: 3)[{DS[ds]}]"] if i == 0 else []
            r.append(cell(NAME[m]))
            for j, v in enumerate(vals):
                s_ = DASH if v is None else idn(v, 3)
                r.append(cell(f"*{s_}*" if drop and j in (ref, tgt) else s_))
            r.append(cell(pct_change(vals[ref], vals[tgt]) if drop else DASH))
            rows.append(r)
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
        # Spearman, as BAB 3 defines the noise floor and as the matching test
        # uses (evaluation/shap_inference.py): floor_mean = mean over the 5
        # within-client pairs, between_mean = mean over the 20 same-seed pairs.
        within = statistics.median(dec(c["floor_mean"]) for c in cells)
        between = statistics.median(dec(c["between_mean"]) for c in cells)
        det = sum(c["verdict"] == "clients_differ" for c in cells)
        rows.append([cell(NAME[m]), cell(idn(within, 4)), cell(idn(between, 4)),
                     cell(f"{det} dari {len(cells)}")])
    return rows


TOP_K, TOP_MIN_MODELS = 5, 3  # a feature is listed when >= 3 of 6 models put it in their top 5


def top_features(S, ds, cond, arm="none"):
    """Per model, the features ranked by the mean importance over clients and
    seeds (column ``mean`` of importance_per_client_seed.csv, the vector the
    weighted correlation also uses). Returns {feature: (n_models_in_top5,
    mean_rank_over_models)} for the features in >= TOP_MIN_MODELS top-5 lists."""
    ranks = {}
    for m in MODELS:
        cell = S.root / ds / m / f"{cond}_{arm}"
        meta = json.loads((cell / "aggregated.json").read_text(encoding="utf-8"))
        if meta["bg"] != "local" or meta["explainer"] not in ("linear", "tree", "kernel"):
            fail(f"{cell}: not the local-background measurement ({meta['bg']}, {meta['explainer']})")
        rows = read(cell / "importance_per_client_seed.csv")
        order = sorted(rows, key=lambda r: (-float(r["mean"]), r["feature"]))
        for i, r in enumerate(order, 1):
            ranks.setdefault(r["feature"], {})[m] = i
    out = {}
    for f, rk in ranks.items():
        n = sum(1 for m in MODELS if rk[m] <= TOP_K)
        if n >= TOP_MIN_MODELS:
            out[f] = (n, statistics.mean(rk.values()))
    return dict(sorted(out.items(), key=lambda kv: (-kv[1][0], kv[1][1], kv[0])))


def t_rq3_top(S):
    rows = []
    for ds in ("baf", "creditcard", "paysim"):
        r = [cell(DS[ds])]
        for cond in ("iid", "dirichlet"):
            r.append(cell(", ".join(f"`{f}` ({n})" for f, (n, _) in top_features(S, ds, cond).items())))
        rows.append(r)
    return rows


# BAB 4 preamble feature tables (author, 2026-12-01): per dataset, the five
# features that most often sit in a model's top 5 by mean |SHAP| (mean over
# clients and seeds), over the 12 lists of 6 models x {IID, Non-IID} tanpa
# SMOTE; ties broken by mean rank over the 12 lists. The full feature list
# goes to an appendix. Type and description are written here, not computed.
FEATURE_INFO = {
    "errorBalanceOrig": ("Numerik", "Selisih antara perubahan saldo pengirim dan nominal transaksi; bernilai nol pada transaksi yang tercatat wajar"),
    "type_PAYMENT": ("Biner", "Penanda jenis transaksi PAYMENT (pembayaran)"),
    "amount": ("Numerik", "Nominal transaksi"),
    "newbalanceOrig": ("Numerik", "Saldo pengirim setelah transaksi"),
    "type_CASH_OUT": ("Biner", "Penanda jenis transaksi CASH_OUT (penarikan tunai)"),
    "prev_address_months_count_missing": ("Biner", "Indikator missing untuk lama tinggal di alamat sebelumnya (bernilai −1 pada data asli)"),
    "phone_home_valid": ("Biner", "Validitas nomor telepon rumah yang diberikan pemohon"),
    "has_other_cards": ("Biner", "Pemohon memiliki kartu lain di bank yang sama"),
    "housing_status_BA": ("Biner", "Status tempat tinggal pemohon kategori BA (kode kategori dianonimkan)"),
    "keep_alive_session": ("Biner", "Pemohon memilih tetap login selama sesi aplikasi"),
}
PCA_INFO = ("Numerik", "Komponen PCA hasil anonimisasi; makna aslinya tidak dipublikasikan")


def top5_overall(S, ds):
    ranks = {}
    for cond in ("iid", "dirichlet"):
        for m in MODELS:
            cell_ = S.root / ds / m / f"{cond}_none"
            meta = json.loads((cell_ / "aggregated.json").read_text(encoding="utf-8"))
            if meta["bg"] != "local" or meta["explainer"] not in ("linear", "tree", "kernel"):
                fail(f"{cell_}: not the local-background measurement")
            rows = sorted(read(cell_ / "importance_per_client_seed.csv"),
                          key=lambda r: (-float(r["mean"]), r["feature"]))
            for i, r in enumerate(rows, 1):
                ranks.setdefault(r["feature"], []).append(i)
    order = sorted(ranks, key=lambda f: (-sum(x <= TOP_K for x in ranks[f]),
                                         statistics.mean(ranks[f]), f))
    return order[:TOP_K]


def t_feat(S, ds):
    rows = []
    for f in top5_overall(S, ds):
        if ds == "creditcard" and f.startswith("V"):
            typ, desc = PCA_INFO
        elif f in FEATURE_INFO:
            typ, desc = FEATURE_INFO[f]
        else:
            fail(f"no type/description written for top feature {f!r} ({DS[ds]}); add it to FEATURE_INFO")
        rows.append([cell(f"`{f}`"), cell(typ), cell(desc)])
    return rows


def tables(P, S):
    return {
        "tab-4-fitur-paysim": t_feat(S, "paysim"),
        "tab-4-fitur-baf": t_feat(S, "baf"),
        "tab-4-auprc-ulb": t_metric(P, "creditcard", "test_auprc"),
        "tab-4-auprc-baf": t_metric(P, "baf", "test_auprc"),
        "tab-4-auprc-paysim": t_metric(P, "paysim", "test_auprc"),
        "tab-4-rfpr-ulb": t_metric(P, "creditcard", "test_recall_at_fpr"),
        "tab-4-rfpr-baf": t_metric(P, "baf", "test_recall_at_fpr"),
        "tab-4-rfpr-paysim": t_metric(P, "paysim", "test_recall_at_fpr"),
        "tab-4-best-fl": t_best_fl(P),
        "tab-4-dl-fx": t_dl_fx(P),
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
def baf_mechanism(root: Path) -> dict:
    """Numbers for the §4.2.3 mechanism paragraph (FFD/BERT, BAF Non-IID)."""
    out = {}
    census = [r for r in read(ROOT / "results" / "analysis" / "minority_census.csv")
              if r["dataset"] == "baf" and r["scheme"] == "dirichlet" and r["alpha"] == "0.5"
              and r["seed"] == "42"]
    if len(census) != 5:
        fail(f"minority_census.csv: expected 5 BAF Non-IID clients, found {len(census)}")
    c = min(census, key=lambda r: int(r["n_minority"]))
    cid = int(c["client_id"])
    th = lambda n: f"{int(n):,}".replace(",", ".")
    out["BAF Non-IID client with fewest frauds"] = (
        f"client {cid}: {th(c['n_total'])} sampel, {c['n_minority']} fraud, "
        f"{th(c['n_synthetic'])} sintetis = {idn(dec(c['synthesis_multiplier']), 0)} kali")
    pat = re.compile(r"round (\d+) aggregation weights[^\n]*:\n((?:  client.*\n)+)")
    for m in ("ffd", "bert_fraud"):
        for ov, tag in (("smote", "smote"), ("none", "no-smote")):
            log = root / "sweep" / f"baf_{tag}_noniid_{m}_a0.5_s42" / "run.log"
            if not log.is_file():
                out[f"{NAME[m]} BAF Non-IID {ov}: weights"] = f"MISSING {log.relative_to(ROOT)}"
                continue
            w = {}
            for r, block in pat.findall(log.read_text(encoding="utf-8")):
                x = re.search(rf"client {cid}: n=([\d,]+) \| local_auprc=([\d.]+) \| weight=([\d.]+)", block)
                w[int(r)] = (int(x.group(1).replace(",", "")), dec(x.group(2)), dec(x.group(3)))
            n_all = {}
            for r, block in pat.findall(log.read_text(encoding="utf-8")):
                n_all[int(r)] = sum(int(v.replace(",", "")) for v in re.findall(r"n=([\d,]+)", block))
            last = max(w)
            out[f"{NAME[m]} BAF Non-IID {ov}: client {cid}"] = (
                f"n={w[last][0]:,}".replace(",", ".")
                + f"; local AUPRC r{last} {idn(w[last][1], 3)}; weight r1 {idn(w[1][2] * 100, 1)}%, "
                f"r{last} {idn(w[last][2] * 100, 1)}%, max {idn(max(v[2] for v in w.values()) * 100, 1)}%; "
                f"share by size alone {idn(dec(w[last][0]) / dec(n_all[last]) * 100, 1)}%")
            rounds = read(root / "logs" / "baf" / m / f"{m}_dirichlet_alpha0.5_{ov}_seed42_rounds.csv")
            out[f"{NAME[m]} BAF Non-IID {ov}: val AUPRC per round"] = " ".join(
                f"r{r['round']} {idn(dec(r['val_auprc']), 3)}" for r in rounds)
    return out


def prose(P, S):
    out = {}
    a3 = lambda x: idn(x, 3)

    # §4.1.1 terpusat -> federated, per model, dataset and arm (the paragraph
    # after <fig-4-auprc-boxplot>). FedXGBllr has no terpusat cell, so its
    # reference is the XGBoost terpusat cell of the same arm.
    ref = lambda m: "xgb" if m == "fedxgbllr" else m
    for ds in DS:
        for ov in ("none", "smote"):
            for m in ("ffd", "bert_fraud", "gbm", "fedxgbllr"):
                if not P.has(ds, ref(m), "centralized", ov):
                    continue
                t = P.v(ds, ref(m), "centralized", ov)
                i, n = P.v(ds, m, "iid", ov), P.v(ds, m, "dirichlet", ov)
                arrow = lambda x: "naik" if x > t else ("turun" if x < t else "sama")
                out[f"terpusat→IID/Non-IID {DS[ds]} {ov} {NAME[m]}"] = (
                    f"{a3(t)} → {a3(i)} ({arrow(i)}) / {a3(n)} ({arrow(n)}); "
                    f"|Δ| maks {idn(max(abs(i - t), abs(n - t)), 4)}")
    # BAF has no terpusat SMOTE cell: the "tidak melebihi 0,01" check covers
    # the tanpa SMOTE arm, which is every BAF cell with a terpusat reference.
    baf = {(m, sch): abs(P.v("baf", m, sch, "none") - P.v("baf", ref(m), "centralized", "none"))
           for m in ("ffd", "bert_fraud", "gbm", "fedxgbllr") for sch in ("iid", "dirichlet")}
    out["BAF |terpusat − federated| > 0,01"] = {f"{NAME[m]} {sch}": idn(d, 4)
                                               for (m, sch), d in baf.items() if d > dec("0.01")}

    # ABSTRAK / ABSTRACT: gap between the best terpusat and the best federated
    # AUPRC per dataset, and the largest IID -> Non-IID drop of FFD/BERT, each
    # over the tanpa SMOTE arm (what Tabel 4.4–4.6 and 4.12 show) and over both
    # arms pooled (the recipe behind the 1,6% / 22,8% of 2026-11-30).
    for tag, arms in (("tanpa SMOTE", ("none",)), ("both arms", ("none", "smote"))):
        gaps = {}
        for ds in DS:
            t = max(P.v(*k) for k in P.by if k[0] == ds and k[2] == "centralized" and k[3] in arms)
            f = max(P.v(*k) for k in P.by if k[0] == ds and k[2] != "centralized" and k[3] in arms)
            gaps[DS[ds]] = f"{a3(t)} vs {a3(f)} = {idn((t - f) / t * 100, 1)}%"
        out[f"abstract gap terpusat−FL best ({tag})"] = gaps
        drops = {f"{NAME[m]} {DS[ds]} {ov}": (P.v(ds, m, "iid", ov) - P.v(ds, m, "dirichlet", ov)) / P.v(ds, m, "iid", ov)
                 for m in ("ffd", "bert_fraud") for ds in DS for ov in arms if P.has(ds, m, "iid", ov)}
        k = max(drops, key=drops.get)
        out[f"abstract max DL IID→Non-IID drop ({tag})"] = f"{k}: {idn(drops[k] * 100, 1)}%"
    fl_all = [(P.v(*k), k) for k in P.by if k[2] != "centralized"]
    out["abstract FL AUPRC max / PaySim min (all cells)"] = (
        f"{a3(max(fl_all)[0])} / {a3(min(P.v(*k) for k in P.by if k[0] == 'paysim'))}")

    # §4.2.3: the BAF Non-IID client with the fewest real frauds, its SMOTE
    # census (frozen results/analysis/minority_census.csv; the partition is the
    # same in the re-run) and its accuracy-weighted FedAvg weight per round
    # (printed by the strategy into <root>/sweep/<cell>/run.log; the round CSVs
    # do not record weights).
    out.update(baf_mechanism(P.root))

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

    # PENDING (author, 2026-12-01): draft table <tab-4-rq3-top-fitur> for the end
    # of §4.3.1. Move t_rq3_top back into tables() once it is in content.typ.
    out["PENDING <tab-4-rq3-top-fitur> rows"] = [", ".join(r) for r in t_rq3_top(S)]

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
