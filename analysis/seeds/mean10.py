#!/usr/bin/env python3
"""BAB 4 numbers as ten-seed means, next to the value the book prints.

    python analysis/seeds/mean10.py
    python analysis/seeds/mean10.py --rq3-dir 7=/abs/path/shap_v2 \
        --rq3-exclude 7:baf/bert_fraud/iid_none,7:baf/bert_fraud/dirichlet_none

The book prints seed 42: `analysis/book_numbers.py --seed 42 --check` passes
with 0 differing cells. So every "book" value below is the seed-42 value under
the book's rounding, and the script asserts that the Kesimpulan and ABSTRAK
numbers it rebuilds from seed 42 equal the text typed in the book.

Mean tables follow the book's recipe applied to the mean values: a % change is
computed from the two mean AUPRCs (not the mean of per-seed %), a SHAP Δ from
the rounded means, a "best federated cell" is the best cell of the mean table.
Each cell also carries the ten per-seed values, so the spread is visible.

Reads (read only): results/seeds/seed<N>/clean_summary.csv and
results/seeds/seed<N>/shap_v2/ for the ten seeds. --rq3-dir points one seed's
RQ3 at another folder; --rq3-exclude drops RQ3 cells (counted as missing, so a
seed with a missing cell drops out of any statistic that needs that cell).
Writes results/seeds/_mean10/mean10.json and cells.csv. Needs scipy (Wilcoxon).
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis"))
import book_numbers as B  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

SEEDS = [1, 2, 3, 4, 5, 6, 7, 42, 123, 2024]
BOOK = 42
OUT = ROOT / "results" / "seeds" / "_mean10"
MODELS = B.MODELS
NAME = B.NAME
DS = B.DS
KERNEL = B.KERNEL
SCH_LABEL = {"centralized": "Terpusat", "dirichlet": "Non-IID", "iid": "IID"}


def fail(msg):
    sys.exit(f"mean10: {msg}")


# --------------------------------------------------------------------------- #
# loading
# --------------------------------------------------------------------------- #
class Rq3:
    """One seed's 66 main federated RQ3 cells; an excluded cell is None."""

    def __init__(self, seed, folder: Path, exclude):
        self.seed, self.root = seed, folder
        rows = B.read(folder / "shap_summary_v2.csv")
        self.by = {(r["dataset"], r["model"], r["condition"], r["arm"]): r for r in rows
                   if r["bg"] == "local" and r["explainer"] in ("linear", "tree", "kernel")
                   and r["condition"] != "centralized"}
        if len(self.by) != 66:
            fail(f"{folder}: expected 66 main federated cells, found {len(self.by)}")
        for k in exclude:
            if k not in self.by:
                fail(f"--rq3-exclude {seed}:{k}: no such cell in {folder}")
            self.by[k] = None
        self.excluded = sorted(exclude)

    def v(self, ds, m, cond, arm, col):
        r = self.by[(ds, m, cond, arm)]
        return None if r is None else float(r[col])

    def cells(self, pred):
        """Rows matching pred, or None if any matching cell is excluded."""
        out = []
        for k, r in self.by.items():
            if pred(*k):
                if r is None:
                    return None
                out.append(r)
        return out


def load(args):
    over = dict(x.split("=", 1) for x in args.rq3_dir)
    excl = {}
    for x in args.rq3_exclude:
        for item in x.split(","):
            s, cell = item.split(":", 1)
            ds, m, ca = cell.split("/")
            cond, arm = ca.rsplit("_", 1)
            excl.setdefault(int(s), set()).add((ds, m, cond, arm))
    P, S = {}, {}
    for s in SEEDS:
        root = ROOT / "results" / "seeds" / f"seed{s}"
        P[s] = B.Perf(root / "clean_summary.csv")
        folder = Path(over[str(s)]) if str(s) in over else root / "shap_v2"
        if not (folder / "shap_summary_v2.csv").is_file():
            fail(f"seed {s}: no RQ3 summary in {folder}")
        S[s] = Rq3(s, folder, excl.get(s, set()))
    return P, S


# --------------------------------------------------------------------------- #
# formatting and statistics
# --------------------------------------------------------------------------- #
def fmt(x, nd):
    return "—" if x is None else B.idn(B.dec(x), nd)


def pct(a, b):
    return (b - a) / a * 100


def fpct(a, b):
    return B.pct_change(B.dec(a), B.dec(b))


def stats(vals):
    v = [x for x in vals.values() if x is not None]
    if not v:
        fail("statistic with no values")
    return dict(mean=st.fmean(v), sd=st.stdev(v) if len(v) > 1 else 0.0,
                min=min(v), max=max(v), median=st.median(v), n=len(v))


CELLS = []  # every comparison record, in page order


def add(table, row, col, vals, nd, kind="value", book_txt=None, mean_txt=None, **extra):
    """vals: {seed: float|None}. book = seed 42."""
    s = stats(vals)
    b = vals.get(BOOK)
    if b is None:
        fail(f"{table}/{row}/{col}: seed 42 value missing")
    if "mean_override" in extra:  # a % change: the mean table's own % (of the two means)
        s["mean"] = extra.pop("mean_override")
    rank = 1 + sum(1 for x in vals.values() if x is not None and x > b)
    z = None if s["sd"] == 0 else (b - s["mean"]) / s["sd"]
    rec = dict(table=table, row=row, col=col, kind=kind, nd=nd,
               book=b, book_txt=book_txt or fmt(b, nd),
               mean_txt=mean_txt or fmt(s["mean"], nd), sd_txt=fmt(s["sd"], nd),
               range_txt=f"{fmt(s['min'], nd)} – {fmt(s['max'], nd)}",
               rank42=rank, z=z, seeds={str(k): v for k, v in vals.items()}, **s, **extra)
    CELLS.append(rec)
    return rec


def perf_vals(P, ds, m, sch, ov, col="test_auprc"):
    return {s: float(P[s].v(ds, m, sch, ov, col)) for s in SEEDS}


def add_pct(table, row, col, a_vals, b_vals):
    """% change. mean_txt = % change of the two means (the mean table's own
    recipe); the per-seed % are the 'seeds'."""
    per = {s: pct(a_vals[s], b_vals[s]) for s in SEEDS}
    ma, mb = st.fmean(a_vals.values()), st.fmean(b_vals.values())
    book = per[BOOK]
    same = sum(1 for v in per.values() if (v > 0) == (book > 0) and abs(v) >= 0.05)
    return add(table, row, col, per, 1, kind="pct",
               book_txt=fpct(a_vals[BOOK], b_vals[BOOK]), mean_txt=fpct(ma, mb),
               same_sign=same, mean_of_values_pct=pct(ma, mb), mean_override=pct(ma, mb))


# --------------------------------------------------------------------------- #
# performance tables (BAB 4 §4.1, §4.2)
# --------------------------------------------------------------------------- #
def perf_tables(P):
    T = []
    for col, tag, title in (("test_auprc", "auprc", "AUPRC test, tanpa SMOTE"),
                            ("test_recall_at_fpr", "rfpr", "Recall@5%FPR test, tanpa SMOTE")):
        for ds in ("creditcard", "baf", "paysim"):
            label = f"tab-4-{tag}-{ 'ulb' if ds == 'creditcard' else ds}"
            T.append(dict(label=label, title=f"{title} — {DS[ds]}",
                          cols=["Terpusat", "Non-IID", "IID"]))
            for m in MODELS + ["xgb"]:
                for sch in ("centralized", "dirichlet", "iid"):
                    if P[BOOK].has(ds, m, sch, "none"):
                        add(label, NAME[m], SCH_LABEL[sch], perf_vals(P, ds, m, sch, "none", col), 3)

    # IID -> Non-IID, tanpa SMOTE
    T.append(dict(label="tab-4-iid-noniid", title="AUPRC IID vs Non-IID, tanpa SMOTE",
                  cols=["IID", "Non-IID", "Δ%"]))
    for ds in ("creditcard", "baf", "paysim"):
        for m in MODELS:
            a, b = perf_vals(P, ds, m, "iid", "none"), perf_vals(P, ds, m, "dirichlet", "none")
            add("tab-4-iid-noniid", f"{DS[ds]} · {NAME[m]}", "IID", a, 3)
            add("tab-4-iid-noniid", f"{DS[ds]} · {NAME[m]}", "Non-IID", b, 3)
            add_pct("tab-4-iid-noniid", f"{DS[ds]} · {NAME[m]}", "Δ%", a, b)

    T.append(dict(label="tab-4-iid-smote", title="SMOTE effect on AUPRC, IID (ULB, PaySim)",
                  cols=["Tanpa SMOTE", "SMOTE", "Δ%"]))
    for ds in ("creditcard", "paysim"):
        for m in MODELS:
            a, b = perf_vals(P, ds, m, "iid", "none"), perf_vals(P, ds, m, "iid", "smote")
            add("tab-4-iid-smote", f"{DS[ds]} · {NAME[m]}", "Tanpa SMOTE", a, 3)
            add("tab-4-iid-smote", f"{DS[ds]} · {NAME[m]}", "SMOTE", b, 3)
            add_pct("tab-4-iid-smote", f"{DS[ds]} · {NAME[m]}", "Δ%", a, b)

    for col, label, title in (("test_auprc", "tab-4-baf-smote", "SMOTE effect on AUPRC, BAF Non-IID"),
                              ("test_recall_at_fpr", "tab-4-baf-smote-rfpr",
                               "SMOTE effect on Recall@5%FPR, BAF Non-IID")):
        T.append(dict(label=label, title=title, cols=["Tanpa SMOTE", "SMOTE", "Δ%"]))
        for m in ("gbm", "fedxgbllr", "lr", "svm", "ffd", "bert_fraud"):
            a = perf_vals(P, "baf", m, "dirichlet", "none", col)
            b = perf_vals(P, "baf", m, "dirichlet", "smote", col)
            add(label, NAME[m], "Tanpa SMOTE", a, 3)
            add(label, NAME[m], "SMOTE", b, 3)
            add_pct(label, NAME[m], "Δ%", a, b)

    # DL / FedXGBllr in every federated condition
    T.append(dict(label="tab-4-dl-fx", title="FFD, FT-Transformer, FedXGBllr in every federated condition",
                  cols=["IID", "IID SMOTE", "Non-IID", "Non-IID SMOTE"]))
    for ds in ("creditcard", "baf", "paysim"):
        for m in ("ffd", "bert_fraud", "fedxgbllr"):
            for (sch, ov), c in zip(B.DLFX_CONDS, ["IID", "IID SMOTE", "Non-IID", "Non-IID SMOTE"]):
                if P[BOOK].has(ds, m, sch, ov):
                    add("tab-4-dl-fx", f"{DS[ds]} · {NAME[m]}", c, perf_vals(P, ds, m, sch, ov), 3)
    return T


def mean_perf(P):
    """A Perf-like view of the ten-seed mean (for best-cell tables)."""
    class M:
        def __init__(self):
            self.by = P[BOOK].by

        def has(self, *k):
            return P[BOOK].has(*k)

        def v(self, ds, m, sch, ov, col="test_auprc"):
            return B.dec(st.fmean(float(P[s].v(ds, m, sch, ov, col)) for s in SEEDS))

        def fl_cells(self, ds, m):
            return P[BOOK].fl_cells(ds, m)
    return M()


def best_tables(P, PM):
    rows = []
    for ds in ("creditcard", "baf", "paysim"):
        for m in MODELS:
            vb, wb = B.best_fl(P[BOOK], ds, m)
            vm, wm = B.best_fl(PM, ds, m)
            per = {s: B.best_fl(P[s], ds, m) for s in SEEDS}
            agree = sum(1 for s in SEEDS if per[s][1] == wb)
            rows.append(dict(ds=DS[ds], model=NAME[m],
                             book_txt=f"{B.idn(vb, 3)} ({B.where_label(wb)})",
                             mean_txt=f"{B.idn(vm, 3)} ({B.where_label(wm)})",
                             same_cell=wm == wb, agree=agree,
                             seeds={str(s): [float(per[s][0]), B.where_label(per[s][1])] for s in SEEDS}))
    # BAF ranking by best federated AUPRC (tab-4-baf-auprc-bench)
    def ranking(PP):
        return [NAME[m] for m in sorted(MODELS, key=lambda m: B.best_fl(PP, "baf", m)[0], reverse=True)]
    rb, rm = ranking(P[BOOK]), ranking(PM)
    per = {s: ranking(P[s]) for s in SEEDS}
    bench = dict(book=rb, mean=rm,
                 same_order=sum(1 for s in SEEDS if per[s] == rb),
                 same_top=sum(1 for s in SEEDS if per[s][0] == rb[0]),
                 top_by_seed={str(s): per[s][0] for s in SEEDS},
                 seeds={str(s): per[s] for s in SEEDS})
    return rows, bench


def largest_drop(vals):
    """book_numbers.t_dl_fx's 'Δ penurunan terbesar' on a 4-value row."""
    iid_s = 1 if vals[1] is not None else 0
    ref, tgt = min([(0, 2), (iid_s, 3)], key=lambda a: (vals[a[1]] - vals[a[0]]) / vals[a[0]])
    return pct(vals[ref], vals[tgt]) if vals[tgt] < vals[ref] else None


def dlfx_drops(P, PM):
    out = []
    for ds in ("creditcard", "baf", "paysim"):
        for m in ("ffd", "bert_fraud", "fedxgbllr"):
            def row(PP):
                return [float(PP.v(ds, m, s, o)) if P[BOOK].has(ds, m, s, o) else None
                        for s, o in B.DLFX_CONDS]
            per = {s: largest_drop(row(P[s])) for s in SEEDS}
            mb = largest_drop(row(PM))
            out.append(dict(row=f"{DS[ds]} · {NAME[m]}",
                            book_txt="—" if per[BOOK] is None else B.signed(B.dec(per[BOOK]), 1, "%"),
                            mean_txt="—" if mb is None else B.signed(B.dec(mb), 1, "%"),
                            seeds={str(s): per[s] for s in SEEDS}))
    return out


# --------------------------------------------------------------------------- #
# RQ3 tables (BAB 4 §4.3)
# --------------------------------------------------------------------------- #
def rq3_tables(S):
    T = []
    T.append(dict(label="tab-4-rq3-kuncheva", title="Mean Kuncheva and Jaccard@5 (LR, SVM, GBM)",
                  cols=[f"{NAME[m]} {c}" for m in ("lr", "svm", "gbm") for c in ("Kuncheva", "Jaccard@5")]))
    for ds in ("baf", "creditcard", "paysim"):
        for m in ("lr", "svm", "gbm"):
            for col, cl in (("kuncheva", "Kuncheva"), ("jaccard_at5", "Jaccard@5")):
                vals = {}
                for s in SEEDS:
                    c = S[s].cells(lambda d, mm, *_: d == ds and mm == m)
                    vals[s] = None if c is None else st.fmean(float(r[col]) for r in c)
                add("tab-4-rq3-kuncheva", DS[ds], f"{NAME[m]} {cl}", vals, 3)

    for col, arm, label, title, dss in (
            ("weighted_between", "none", "tab-4-rq3-noniid", "Weighted rank correlation, tanpa SMOTE",
             ("baf", "creditcard", "paysim")),
            ("weighted_between", "smote", "tab-4-rq3-noniid-smote", "Weighted rank correlation, SMOTE",
             ("creditcard", "paysim")),
            ("kuncheva", "none", "tab-4-rq3-kuncheva-noniid", "Kuncheva index, tanpa SMOTE",
             ("baf", "creditcard", "paysim")),
            ("kuncheva", "smote", "tab-4-rq3-kuncheva-noniid-smote", "Kuncheva index, SMOTE",
             ("creditcard", "paysim"))):
        T.append(dict(label=label, title=f"{title}: IID vs Non-IID", cols=["IID", "Non-IID", "Δ"]))
        for ds in dss:
            for m in MODELS:
                a = {s: S[s].v(ds, m, "iid", arm, col) for s in SEEDS}
                b = {s: S[s].v(ds, m, "dirichlet", arm, col) for s in SEEDS}
                ra, rb_ = add(label, f"{DS[ds]} · {NAME[m]}", "IID", a, 3), \
                    add(label, f"{DS[ds]} · {NAME[m]}", "Non-IID", b, 3)
                d = {s: (None if a[s] is None or b[s] is None else b[s] - a[s]) for s in SEEDS}
                bd = B.rnd(B.dec(b[BOOK]), 3) - B.rnd(B.dec(a[BOOK]), 3)
                md = B.rnd(B.dec(rb_["mean"]), 3) - B.rnd(B.dec(ra["mean"]), 3)
                add(label, f"{DS[ds]} · {NAME[m]}", "Δ", d, 3, kind="delta",
                    book_txt=B.signed(bd, 3), mean_txt=B.signed(md, 3),
                    same_sign=sum(1 for v in d.values() if v is not None
                                  and (v < 0) == (bd < 0) and round(v, 3) != 0))

    T.append(dict(label="tab-4-rq3-smote", title="Kuncheva after SMOTE, Non-IID",
                  cols=["Tanpa SMOTE", "SMOTE"]))
    for ds, m in (("creditcard", "gbm"), ("baf", "lr"), ("baf", "svm")):
        for arm, c in (("none", "Tanpa SMOTE"), ("smote", "SMOTE")):
            add("tab-4-rq3-smote", f"{DS[ds]} · {NAME[m]}", c,
                {s: S[s].v(ds, m, "dirichlet", arm, "kuncheva") for s in SEEDS}, 3)

    T.append(dict(label="tab-4-rq3-seeds", title="KernelSHAP: two-seed agreement vs between-client agreement",
                  cols=["Median within", "Median between", "Clients differ (of 18)"]))
    for m in ("ffd", "bert_fraud", "fedxgbllr"):
        w, bt, det = {}, {}, {}
        for s in SEEDS:
            c = S[s].cells(lambda d, mm, *_: mm == m)
            w[s] = None if c is None else st.median(float(r["floor_mean"]) for r in c)
            bt[s] = None if c is None else st.median(float(r["between_mean"]) for r in c)
            det[s] = None if c is None else float(sum(r["verdict"] == "clients_differ" for r in c))
        add("tab-4-rq3-seeds", NAME[m], "Median within", w, 4)
        add("tab-4-rq3-seeds", NAME[m], "Median between", bt, 4)
        add("tab-4-rq3-seeds", NAME[m], "Clients differ (of 18)", det, 1, kind="count",
            book_txt=f"{int(det[BOOK])} dari 18")
    return T


def feature_tables(S):
    out = {}
    for ds in ("paysim", "baf"):
        lists = {}
        for s in SEEDS:
            need = S[s].cells(lambda d, mm, cond, arm: d == ds and arm == "none")
            if need is None:
                continue  # an excluded cell feeds this list
            lists[s] = B.top5_overall(type("R", (), {"root": S[s].root})(), ds)
        freq = {}
        for lst in lists.values():
            for f in lst:
                freq[f] = freq.get(f, 0) + 1
        out[DS[ds]] = dict(book=lists[BOOK], n=len(lists),
                           book_counts={f: freq.get(f, 0) for f in lists[BOOK]},
                           most_frequent=sorted(freq.items(), key=lambda kv: (-kv[1], kv[0]))[:8],
                           seeds={str(s): lst for s, lst in lists.items()})
    return out


# --------------------------------------------------------------------------- #
# claims in KESIMPULAN and ABSTRAK, tested seed by seed
# --------------------------------------------------------------------------- #
def a3(x):
    return B.idn(B.dec(x), 3)


def claims(P, S, PM):
    C = []

    def claim(cid, where, text, fn, book_expect, kind="bool"):
        """fn(PP_or_seed) -> (holds: bool|None, shown: str). book_expect: the text
        the book prints; seed 42 must reproduce it."""
        per = {s: (lambda h, t: (None if h is None else bool(h), t))(*fn(s)) for s in SEEDS}
        if per[BOOK][1] != book_expect:
            fail(f"claim {cid}: seed 42 gives {per[BOOK][1]!r}, the book prints {book_expect!r}")
        valid = [s for s in SEEDS if per[s][0] is not None]
        C.append(dict(id=cid, where=where, text=text, book=book_expect,
                      mean=fn("mean")[1], holds=sum(1 for s in valid if per[s][0]), n=len(valid),
                      seeds={str(s): dict(holds=per[s][0], shown=per[s][1]) for s in SEEDS}))

    def PP(s):
        return PM if s == "mean" else P[s]

    def best(s, ds, m):
        return B.best_fl(PP(s), ds, m)[0]

    # ABSTRAK
    def gap(s):
        g = {}
        for ds in DS:
            t = max(PP(s).v(*k) for k in P[BOOK].by if k[0] == ds and k[2] == "centralized" and k[3] == "none")
            f = max(PP(s).v(*k) for k in P[BOOK].by if k[0] == ds and k[2] != "centralized" and k[3] == "none")
            g[ds] = (t - f) / t * 100
        ds = max(g, key=g.get)
        return None, f"{B.idn(g[ds], 1)}% ({DS[ds]})"
    claim("A1", "ABSTRAK", "Largest gap between the best terpusat and the best federated AUPRC "
          "(tanpa SMOTE) is 2,2%", gap, "2,2% (ULB)")

    def flmax(s):
        v = max(PP(s).v(*k) for k in P[BOOK].by if k[2] != "centralized")
        return None, a3(v)
    claim("A2", "ABSTRAK", "Highest federated AUPRC is 0,996", flmax, "0,996", kind="value")

    def paymin(s):
        k = min((k for k in P[BOOK].by if k[0] == "paysim"), key=lambda k: PP(s).v(*k))
        return k[1] == "svm", f"{a3(PP(s).v(*k))} ({NAME[k[1]]})"
    claim("A3", "ABSTRAK", "Lowest AUPRC on the dataset with the highest AUPRC (PaySim) is 0,311 (SVM)",
          paymin, "0,311 (SVM)")

    def dldrop(s):
        d = {(m, ds): (PP(s).v(ds, m, "iid", "none") - PP(s).v(ds, m, "dirichlet", "none"))
             / PP(s).v(ds, m, "iid", "none") for m in ("ffd", "bert_fraud") for ds in DS}
        k = max(d, key=d.get)
        return None, f"{B.idn(d[k] * 100, 1)}% ({NAME[k[0]]} {DS[k[1]]})"
    claim("A4", "ABSTRAK", "Deep learning AUPRC drops by up to 14,9% under Non-IID (tanpa SMOTE)",
          dldrop, "14,9% (FT-Transformer PaySim)", kind="value")

    # KESIMPULAN 1
    def fx_paysim(s):
        v = [PP(s).v("paysim", "fedxgbllr", sc, o) for sc, o in P[BOOK].fl_cells("paysim", "fedxgbllr")]
        gbm = best(s, "paysim", "gbm")
        return min(v) >= B.dec("0.99"), f"{a3(min(v))}–{a3(max(v))} (GBM {a3(gbm)})"
    claim("K1a", "Kesimpulan 1", "PaySim: FedXGBllr ≈ 0,996 under IID and Non-IID, comparable with GBM",
          fx_paysim, "0,995–0,996 (GBM 0,996)")

    def fx_beats_linear(s):
        ok = all(best(s, ds, "fedxgbllr") > max(best(s, ds, "lr"), best(s, ds, "svm")) for ds in DS)
        lost = [DS[ds] for ds in DS if best(s, ds, "fedxgbllr") <= max(best(s, ds, "lr"), best(s, ds, "svm"))]
        return ok, "all three" if ok else "not on " + ", ".join(lost)
    claim("K1b", "Kesimpulan 1", "Best federated FedXGBllr beats LR and SVM on all three datasets",
          fx_beats_linear, "all three")

    def fx_baf(s):
        f = best(s, "baf", "fedxgbllr")
        above = [NAME[m] for m in ("gbm", "ffd", "bert_fraud") if best(s, "baf", m) > f]
        return len(above) == 3, (f"FedXGBllr {a3(f)}; above it: " + (", ".join(above) or "none"))
    claim("K1c", "Kesimpulan 1", "BAF: best FedXGBllr (0,152) is below GBM (0,162), FFD (0,159) and "
          "FT-Transformer (0,166)", fx_baf, "FedXGBllr 0,152; above it: GBM, FFD, FT-Transformer")

    def fx_ulb(s):
        f, ffd = best(s, "creditcard", "fedxgbllr"), best(s, "creditcard", "ffd")
        above = all(best(s, "creditcard", m) > f for m in ("gbm", "bert_fraud"))
        close = abs(B.rnd(f, 3) - B.rnd(ffd, 3)) <= B.dec("0.005")
        return above and close, f"FedXGBllr {a3(f)} vs FFD {a3(ffd)}; GBM, FT above: {'yes' if above else 'no'}"
    claim("K1d", "Kesimpulan 1", "ULB: FedXGBllr below GBM and FT-Transformer, about level with FFD "
          "(0,816 vs 0,819)", fx_ulb, "FedXGBllr 0,816 vs FFD 0,819; GBM, FT above: yes")

    # KESIMPULAN 2
    def svm_up(s):
        a, b = PP(s).v("paysim", "svm", "iid", "none"), PP(s).v("paysim", "svm", "dirichlet", "none")
        return b > a, f"{a3(a)} → {a3(b)}"
    claim("K2a", "Kesimpulan 2", "PaySim tanpa SMOTE: SVM rises from IID to Non-IID (0,311 → 0,577)",
          svm_up, "0,311 → 0,577")

    def ft_down(s):
        a, b = PP(s).v("paysim", "bert_fraud", "iid", "none"), PP(s).v("paysim", "bert_fraud", "dirichlet", "none")
        return b < a, f"{a3(a)} → {a3(b)}"
    claim("K2b", "Kesimpulan 2", "PaySim tanpa SMOTE: FT-Transformer falls from IID to Non-IID "
          "(0,884 → 0,752)", ft_down, "0,884 → 0,752")

    def iid_smote(s):
        n = sum(1 for ds in ("creditcard", "paysim") for m in MODELS
                if pct(float(PP(s).v(ds, m, "iid", "none")), float(PP(s).v(ds, m, "iid", "smote"))) > -1.05)
        return n >= 11, f"{n} of 12 rise or hold (≥ −1,0%)"
    claim("K2c", "Kesimpulan 2", "SMOTE under IID mostly raises or keeps AUPRC on ULB and PaySim",
          iid_smote, "12 of 12 rise or hold (≥ −1,0%)")

    def baf_dl(s):
        f = pct(float(PP(s).v("baf", "ffd", "dirichlet", "none")), float(PP(s).v("baf", "ffd", "dirichlet", "smote")))
        b = pct(float(PP(s).v("baf", "bert_fraud", "dirichlet", "none")),
                float(PP(s).v("baf", "bert_fraud", "dirichlet", "smote")))
        return f <= -50 and b <= -50, f"FFD {B.signed(B.dec(f), 1, '%')}, FT {B.signed(B.dec(b), 1, '%')}"
    claim("K2d", "Kesimpulan 2", "BAF Non-IID: SMOTE cuts FFD and FT-Transformer AUPRC by about 70% "
          "(holds = both lose ≥ 50%)", baf_dl, "FFD −70,9%, FT −70,7%")

    def baf_dl_sign(s):
        f = PP(s).v("baf", "ffd", "dirichlet", "smote") < PP(s).v("baf", "ffd", "dirichlet", "none")
        b = PP(s).v("baf", "bert_fraud", "dirichlet", "smote") < PP(s).v("baf", "bert_fraud", "dirichlet", "none")
        return f and b, "both fall" if f and b else ("FFD falls" if f else ("FT falls" if b else "neither falls"))
    claim("K2e", "Kesimpulan 2", "BAF Non-IID: SMOTE lowers FFD and FT-Transformer AUPRC (direction only)",
          baf_dl_sign, "both fall")

    def baf_fx_gbm(s):
        fx = pct(float(PP(s).v("baf", "fedxgbllr", "dirichlet", "none")),
                 float(PP(s).v("baf", "fedxgbllr", "dirichlet", "smote")))
        g = pct(float(PP(s).v("baf", "gbm", "dirichlet", "none")), float(PP(s).v("baf", "gbm", "dirichlet", "smote")))
        return fx < 0 and abs(g) < 0.05, f"FedXGBllr {B.signed(B.dec(fx), 1, '%')}, GBM {B.signed(B.dec(g), 1, '%')}"
    claim("K2f", "Kesimpulan 2", "BAF Non-IID: SMOTE lowers FedXGBllr (−7,3%), GBM about unchanged",
          baf_fx_gbm, "FedXGBllr −7,3%, GBM 0,0%")

    def baf_order(s):
        """§4.2.2: paradigms from mildest to worst SMOTE effect on BAF Non-IID
        (paradigm = mean % of its models): best-model, tree ensemble, FedAvg,
        accuracy-weighted."""
        eff = {m: pct(float(PP(s).v("baf", m, "dirichlet", "none")), float(PP(s).v("baf", m, "dirichlet", "smote")))
               for m in MODELS}
        par = {p: st.fmean(eff[m] for m in ms) for p, ms in B.PARADIGMS}
        order = sorted(par, key=par.get, reverse=True)
        want = ["Best-model selection", "Tree ensemble aggregation", "FedAvg", "Accuracy-weighted FedAvg"]
        short = {"Best-model selection": "best-model", "Tree ensemble aggregation": "tree ensemble",
                 "FedAvg": "FedAvg", "Accuracy-weighted FedAvg": "acc-weighted"}
        return order == want, " > ".join(short[p] for p in order)
    claim("B1", "§4.2.2", "BAF Non-IID SMOTE: paradigm order from mildest to worst is best-model, "
          "tree ensemble, FedAvg, accuracy-weighted FedAvg",
          baf_order, "best-model > tree ensemble > FedAvg > acc-weighted")

    # KESIMPULAN 3 (RQ3)
    def SS(s):
        return None if s == "mean" else S[s]

    def mean_rq3(ds, m, cond, arm, col):
        v = [S[s].v(ds, m, cond, arm, col) for s in SEEDS]
        v = [x for x in v if x is not None]
        return st.fmean(v)

    def rq3v(s, ds, m, cond, arm, col):
        return mean_rq3(ds, m, cond, arm, col) if s == "mean" else S[s].v(ds, m, cond, arm, col)

    def med_rank(s):
        if s != "mean" and S[s].cells(lambda *k: True) is None:
            return None, "n/a (cells pending)"
        med = {}
        for m in MODELS:
            keys = [k for k in S[BOOK].by if k[1] == m]
            med[m] = st.median(rq3v(s, *k, "weighted_between") for k in keys)
        top2 = sorted(MODELS, key=med.get, reverse=True)[:2]
        return set(top2) == {"lr", "svm"}, (f"LR {B.idn(B.dec(med['lr']), 4)}, SVM {B.idn(B.dec(med['svm']), 4)}; "
                                            f"top two: {NAME[top2[0]]}, {NAME[top2[1]]}")
    claim("K3a", "Kesimpulan 3", "LR and SVM have the highest median weighted rank correlation "
          "(0,9845 and 0,9895)", med_rank, "LR 0,9845, SVM 0,9895; top two: SVM, LR")

    def pairs(s):
        out = []
        for ds in ("baf", "creditcard", "paysim"):
            for arm in ("none", "smote"):
                for m in MODELS:
                    if (ds, m, "iid", arm) in S[BOOK].by:
                        a = rq3v(s, ds, m, "iid", arm, "weighted_between")
                        b = rq3v(s, ds, m, "dirichlet", arm, "weighted_between")
                        if a is None or b is None:
                            return None
                        out.append((ds, m, a, b))
        if len(out) != 30:
            fail(f"expected 30 pairs, found {len(out)}")
        return out

    def wil(s):
        p = pairs(s)
        if p is None:
            return None, "n/a (cells pending)"
        dn = sum(b < a for *_, a, b in p)
        md = st.fmean(a - b for *_, a, b in p)
        pv = wilcoxon([a for *_, a, b in p], [b for *_, a, b in p], alternative="greater").pvalue
        return pv < 0.05, f"{dn} of 30, mean {B.idn(B.dec(md), 3)}, p {B.idn(B.dec(pv), 4)}"
    claim("K3b", "Kesimpulan 3", "Weighted rank correlation falls from IID to Non-IID in 22 of 30 pairs, "
          "mean 0,023, p = 0,0017 (holds = p < 0,05)", wil, "22 of 30, mean 0,023, p 0,0017")

    def paysim_pairs(s):
        p = pairs(s)
        if p is None:
            return None, "n/a (cells pending)"
        sub = [(a, b) for ds, m, a, b in p if ds == "paysim"]
        dn = sum(B.rnd(B.dec(b), 3) < B.rnd(B.dec(a), 3) for a, b in sub)
        return dn >= 11, f"{dn} of 12"
    claim("K3c", "Kesimpulan 3", "The fall is mainly on PaySim: 11 of 12 pairs", paysim_pairs, "11 of 12")

    def groups(s):
        p = pairs(s)
        if p is None:
            return None, "n/a (cells pending)"
        k = st.fmean(a - b for ds, m, a, b in p if m in KERNEL)
        o = st.fmean(a - b for ds, m, a, b in p if m not in KERNEL)
        return k > o, f"KernelSHAP {B.idn(B.dec(k), 3)} vs LR/SVM/GBM {B.idn(B.dec(o), 3)}"
    claim("K3d", "Kesimpulan 3", "The fall is larger for FFD, FT-Transformer, FedXGBllr (0,035) than for "
          "LR, SVM, GBM (0,011)", groups, "KernelSHAP 0,035 vs LR/SVM/GBM 0,011")

    def fx_rq3(s):
        a = rq3v(s, "paysim", "fedxgbllr", "iid", "none", "weighted_between")
        b = rq3v(s, "paysim", "fedxgbllr", "dirichlet", "none", "weighted_between")
        return b < a, f"{a3(a)} → {a3(b)}"
    claim("K3e", "Kesimpulan 3", "PaySim tanpa SMOTE: FedXGBllr correlation falls 0,948 → 0,880",
          fx_rq3, "0,948 → 0,880")

    def lr_kun(s):
        a = rq3v(s, "baf", "lr", "dirichlet", "none", "kuncheva")
        b = rq3v(s, "baf", "lr", "dirichlet", "smote", "kuncheva")
        x, y = PP(s).v("baf", "lr", "dirichlet", "none"), PP(s).v("baf", "lr", "dirichlet", "smote")
        return b > a and y < x, f"Kuncheva {a3(a)} → {a3(b)}, AUPRC {a3(x)} → {a3(y)}"
    claim("K3f", "Kesimpulan 3", "BAF Non-IID LR: SMOTE raises Kuncheva (0,868 → 1,000) while AUPRC falls "
          "(0,139 → 0,097)", lr_kun, "Kuncheva 0,868 → 1,000, AUPRC 0,139 → 0,097")
    return C


# --------------------------------------------------------------------------- #
# page data: one {rows, meta} JSON per dataset, for the ten-seed-means page
# --------------------------------------------------------------------------- #
def export_page(doc):
    out = OUT / "page"
    out.mkdir(parents=True, exist_ok=True)
    src = ("results/seeds/seed<N>/clean_summary.csv and shap_v2/shap_summary_v2.csv "
           "(+ importance_per_client_seed.csv for the feature lists), seeds "
           + ", ".join(map(str, SEEDS)) + "; the book is seed 42 "
           "(analysis/book_numbers.py --seed 42 --check: 0 differing cells)")
    prov = "; ".join(f"seed {s}: RQ3 from {v}" for s, v in doc["rq3_sources"].items()
                     if not v.startswith("results/")) or "all RQ3 from results/seeds/"
    excl = "; ".join(f"seed {s}: {', '.join(v)}" for s, v in doc["rq3_excluded"].items()) or "none"
    meta = [{"label": "mean10.py", "value": Path(__file__).read_text(encoding="utf-8"),
             "type": "code", "lang": "python"},
            {"label": "book_numbers.py", "value": (ROOT / "analysis" / "book_numbers.py").read_text(encoding="utf-8"),
             "type": "code", "lang": "python"},
            {"label": "Input", "value": src},
            {"label": "RQ3 sources", "value": prov},
            {"label": "RQ3 cells left out", "value": excl}]
    S = [str(s) for s in SEEDS]

    def clean(v):
        return None if isinstance(v, float) and v != v else v

    def write(name, rows):
        body = ",\n".join(json.dumps({k: clean(v) for k, v in r.items()}, ensure_ascii=False,
                                     separators=(",", ":"), allow_nan=False) for r in rows)
        (out / f"{name}.json").write_text('{"rows":[\n' + body + '\n],"meta":'
                                          + json.dumps(meta, ensure_ascii=False) + "}\n", encoding="utf-8")
        print(f"  page/{name}.json: {len(rows)} rows, {(out / f'{name}.json').stat().st_size / 1024:.0f} KB")

    cells = []
    for i, c in enumerate(doc["cells"], 1):
        r = {"id": f"c{i:03d}", **{k: c.get(k) for k in (
            "table", "row", "col", "kind", "nd", "book_txt", "mean_txt", "sd_txt", "range_txt",
            "book", "mean", "sd", "min", "max", "n", "rank42", "z", "same_sign")}}
        r.update({f"s{s}": c["seeds"][s] for s in S})
        cells.append(r)
    write("cells", cells)

    claims_ = []
    for c in doc["claims"]:
        r = {k: c[k] for k in ("id", "where", "text", "book", "mean", "holds", "n")}
        r.update({f"h{s}": c["seeds"][s]["holds"] for s in S})
        r.update({f"t{s}": c["seeds"][s]["shown"] for s in S})
        claims_.append(r)
    write("claims", claims_)

    best = []
    for i, b in enumerate(doc["best_fl"], 1):
        r = {"id": f"b{i:02d}", "dataset": b["ds"], "model": b["model"], "book_txt": b["book_txt"],
             "mean_txt": b["mean_txt"], "same_cell": b["same_cell"], "agree": b["agree"]}
        r.update({f"s{s}": f"{fmt(b['seeds'][s][0], 3)} ({b['seeds'][s][1]})" for s in S})
        best.append(r)
    for i, d in enumerate(doc["dlfx_drop"], 1):
        best.append({"id": f"d{i:02d}", "dataset": d["row"].split(" · ")[0], "model": d["row"].split(" · ")[1],
                     "book_txt": d["book_txt"], "mean_txt": d["mean_txt"], "same_cell": None, "agree": None,
                     "kind": "dlfx_drop",
                     **{f"s{s}": ("—" if d["seeds"][s] is None else B.signed(B.dec(d["seeds"][s]), 1, "%"))
                        for s in S}})
    write("best", best)

    bench = doc["bench"]
    rank = [{"seed": s, "order": " > ".join(bench["seeds"][s]), "top": bench["seeds"][s][0],
             "same_as_book": bench["seeds"][s] == bench["book"]} for s in S]
    rank.append({"seed": "mean", "order": " > ".join(bench["mean"]), "top": bench["mean"][0],
                 "same_as_book": bench["mean"] == bench["book"]})
    write("ranking", rank)

    feats = []
    for ds, f in doc["features"].items():
        seen = {x for lst in f["seeds"].values() for x in lst}
        for feat in sorted(seen, key=lambda x: (-sum(x in lst for lst in f["seeds"].values()), x)):
            feats.append({"key": f"{ds}|{feat}", "dataset": ds, "feature": feat,
                          "in_book_top5": feat in f["book"],
                          "book_rank": f["book"].index(feat) + 1 if feat in f["book"] else None,
                          "seeds_in_top5": sum(feat in lst for lst in f["seeds"].values()), "n": f["n"]})
    write("features", feats)


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rq3-dir", action="append", default=[], metavar="SEED=DIR")
    ap.add_argument("--rq3-exclude", action="append", default=[], metavar="SEED:ds/model/cond_arm,...")
    args = ap.parse_args()
    P, S = load(args)
    PM = mean_perf(P)
    tables = perf_tables(P) + rq3_tables(S)
    best, bench = best_tables(P, PM)
    doc = dict(
        seeds=SEEDS, book_seed=BOOK,
        rq3_sources={str(s): str(S[s].root.relative_to(ROOT)) if S[s].root.is_relative_to(ROOT)
                     else "outside repo (provisional)" for s in SEEDS},
        rq3_excluded={str(s): ["/".join(k[:2]) + f"/{k[2]}_{k[3]}" for k in S[s].excluded]
                      for s in SEEDS if S[s].excluded},
        tables=tables, cells=CELLS, best_fl=best, bench=bench, dlfx_drop=dlfx_drops(P, PM),
        features=feature_tables(S), claims=claims(P, S, PM))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "mean10.json").write_text(json.dumps(doc, ensure_ascii=False, indent=1, default=float))
    with (OUT / "cells.csv").open("w", newline="", encoding="utf-8") as f:
        cols = ["table", "row", "col", "kind", "book_txt", "mean_txt", "sd_txt", "range_txt",
                "rank42", "z", "n"] + [f"s{s}" for s in SEEDS]
        w = csv.writer(f)
        w.writerow(cols)
        for c in CELLS:
            w.writerow([c[k] for k in cols[:11]] + [c["seeds"][str(s)] for s in SEEDS])
    export_page(doc)
    print(f"{len(CELLS)} cells, {len(doc['claims'])} claims -> {OUT.relative_to(ROOT)}")
    for c in doc["claims"]:
        print(f"  {c['id']:4} {c['holds']}/{c['n']}  book: {c['book']}  |  mean: {c['mean']}")


if __name__ == "__main__":
    main()
