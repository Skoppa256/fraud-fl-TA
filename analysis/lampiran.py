"""Build buku/lampiran.typ, the thesis appendices, from the ten-seed v2 data.

    python analysis/lampiran.py           # write buku/lampiran.typ
    python analysis/lampiran.py --check   # fail if buku/lampiran.typ is stale

Lampiran A: the configurations that were run, and SMOTE's status and synthesis
multiplier on every client of the Non-IID partitions. Lampiran B: test AUPRC,
mean ± standard deviation over the ten seeds. Lampiran C: between-client
agreement of the SHAP explanations (weighted rank correlation and Kuncheva
index), mean ± standard deviation over the ten seeds.

Inputs are read only:
  v2/results/svm/pages/v2/results/seeds/_bundle/metrics_long.csv
  v2/results/svm/pages/v2/results/seeds/_bundle/partitions.csv
  the 660 main federated SHAP cells, through analysis/rq3_ten_seeds.load()

Before writing, the script recomputes a few numbers BAB 4 quotes and stops if
the data disagree (CLAUDE.md, "No silent successes").
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import rq3_ten_seeds as R  # noqa: E402

BUNDLE = ROOT / "v2/results/svm/pages/v2/results/seeds/_bundle"
METRICS = BUNDLE / "metrics_long.csv"
PARTITIONS = BUNDLE / "partitions.csv"
OUT = ROOT / "buku/lampiran.typ"

SEEDS = [1, 2, 3, 4, 5, 6, 7, 42, 123, 2024]
DATASETS = [("paysim", "PaySim"), ("creditcard", "ULB"), ("baf", "BAF")]
FL_MODELS = [("lr", "LR"), ("svm", "SVM"), ("gbm", "GBM"), ("ffd", "FFD"),
             ("bert_fraud", "FT-Transformer"), ("fedxgbllr", "FedXGBllr")]
CONDITIONS = [("centralized", "Terpusat"), ("iid", "IID"), ("noniid", "Non-IID")]
ARMS = [("none", "Tanpa SMOTE"), ("smote", "SMOTE")]


def fail(msg: str) -> None:
    sys.exit(f"lampiran: {msg}")


def read(path: Path) -> pd.DataFrame:
    if not path.is_file():
        fail(f"missing {path}")
    d = pd.read_csv(path)
    if d.empty:
        fail(f"empty {path}")
    return d


def num(x: float, nd: int = 3) -> str:
    return f"{x:.{nd}f}".replace(".", ",")


def thousands(n: int) -> str:
    return f"{n:,}".replace(",", ".")


def mean_sd(v: pd.Series) -> str:
    if len(v) != len(SEEDS) or v.isna().any():
        fail(f"expected {len(SEEDS)} defined values, found {v.notna().sum()}")
    return f"{num(v.mean())} ± {num(v.std(ddof=1))}"


def figure(columns: int, header: str, rows: list[str], caption: str, label: str) -> str:
    cols = ", ".join(["auto"] * columns)
    body = "\n".join(f"    {r}" for r in rows)
    return (f"#figure(\n  kind: table,\n  table(\n    columns: ({cols}),\n"
            f"    table.header(\n{header}\n    ),\n{body}\n  ),\n"
            f"  caption: [{caption}],\n) <{label}>\n")


def cells(*xs: str) -> str:
    return ", ".join(f"[{x}]" for x in xs) + ","


# ---------------------------------------------------------------- Lampiran A
def lampiran_a(m: pd.DataFrame, p: pd.DataFrame) -> str:
    rows = []
    for ds, dname in DATASETS:
        for k, (cond, cname) in enumerate(CONDITIONS):
            out = []
            for arm, _ in ARMS:
                g = m[(m.dataset == ds) & (m.condition == cond) & (m.smote == arm)]
                per_seed = g[g.status == "ok"].groupby("seed").size()
                if len(g) != 6 * len(SEEDS):
                    fail(f"{ds} {cond} {arm}: expected 60 rows, found {len(g)}")
                if per_seed.empty:
                    if set(g.status) != {"not_run"}:
                        fail(f"{ds} {cond} {arm}: mixed status")
                    out.append("Tidak dijalankan")
                elif (per_seed == 6).all() and len(per_seed) == len(SEEDS):
                    out.append("6 model")
                else:
                    fail(f"{ds} {cond} {arm}: incomplete seeds {per_seed.to_dict()}")
            first = f"table.cell(rowspan: 3)[{dname}], " if k == 0 else ""
            rows.append(first + cells(cname, *out))
    n_ok = int((m.status == "ok").sum())
    if n_ok != 960:
        fail(f"expected 960 runs, found {n_ok}")
    skipped = m[m.status == "not_run"]
    if set(zip(skipped.dataset, skipped.condition, skipped.smote)) != {
            ("baf", "centralized", "smote"), ("baf", "iid", "smote")}:
        fail("not-run configurations other than BAF terpusat and IID with SMOTE")

    header = "      " + cells("Dataset", "Kondisi", "Tanpa SMOTE", "SMOTE")
    t1 = figure(4, header, rows, "Konfigurasi eksperimen yang dijalankan pada setiap seed",
                "tab-a-konfigurasi")

    # SMOTE status per client, Non-IID
    q = p[p.condition == "noniid"]
    if len(q) != len(SEEDS) * 3 * 5:
        fail(f"{PARTITIONS}: expected 150 Non-IID client rows, found {len(q)}")
    known = {"applied", "skipped_sparse", "target_met"}
    if not set(q.smote_branch) <= known:
        fail(f"unknown smote_branch {set(q.smote_branch) - known}")

    def cell(r) -> str:
        if r.smote_branch == "skipped_sparse":
            if r.n_minority >= 6:
                fail(f"seed {r.seed} {r.dataset} client {r.client_id}: skipped_sparse with {r.n_minority} fraud")
            return "a"
        if r.smote_branch == "target_met":
            if r.n_minority / r.n_majority < 0.01:
                fail(f"seed {r.seed} {r.dataset} client {r.client_id}: target_met below 0,01")
            return "b"
        a = r.amp
        if not a > 0:
            fail(f"seed {r.seed} {r.dataset} client {r.client_id}: applied with multiplier {a}")
        return (num(a, 1) if a < 10 else str(int(round(a)))) + "×"

    rows = []
    for ds, dname in DATASETS:
        for k, s in enumerate(SEEDS):
            g = q[(q.dataset == ds) & (q.seed == s)].sort_values("client_id")
            if list(g.client_id) != [0, 1, 2, 3, 4]:
                fail(f"{ds} seed {s}: clients {list(g.client_id)}")
            first = f"table.cell(rowspan: {len(SEEDS)})[{dname}], " if k == 0 else ""
            rows.append(first + cells(str(s), *[cell(r) for r in g.itertuples()]))
    # the multipliers BAB 4 §4.2.2 quotes
    top = q.groupby(["dataset", "seed"]).amp.max()
    for (ds, s), v in {("baf", 42): 185, ("baf", 2): 53, ("baf", 3): 50}.items():
        if int(round(top[(ds, s)])) != v:
            fail(f"{ds} seed {s}: largest multiplier {top[(ds, s)]:.1f}, BAB 4 says {v}")
    header = "      " + cells("Dataset", "Seed", *[f"Client {i}" for i in range(1, 6)])
    t2 = figure(7, header, rows,
                "Multiplier sintesis SMOTE setiap client pada kondisi Non-IID",
                "tab-a-smote-client")

    iid = p[(p.condition == "iid") & (p.dataset != "baf")]
    if set(iid.smote_branch) != {"applied"}:
        fail("an IID client of PaySim or ULB where SMOTE was not applied")
    if set(p[(p.condition == "iid") & (p.dataset == "baf")].smote_branch) != {"arm_not_run"}:
        fail("BAF IID: expected the SMOTE arm not to have run")
    rng = {ds: (iid[iid.dataset == ds].amp.min(), iid[iid.dataset == ds].amp.max())
           for ds in ("paysim", "creditcard")}
    counts = q.smote_branch.value_counts()

    return f"""#lampiran("A", "Konfigurasi Eksperimen dan Status SMOTE")

Setiap seed menjalankan enam model pada setiap kombinasi dataset, kondisi, dan SMOTE sebagaimana disajikan pada @tab-a-konfigurasi. Model terpusat terdiri atas LR, SVM, GBM, FFD, FT-Transformer, dan XGBoost, sedangkan model federated terdiri atas LR, SVM, GBM, FFD, FT-Transformer, dan FedXGBllr. Konfigurasi BAF dengan SMOTE pada kondisi terpusat dan IID tidak dijalankan karena rasio fraud pada training set tersebut telah mencapai nilai `sampling_strategy` sebesar 0,01. Dengan demikian, setiap seed terdiri atas 96 konfigurasi, atau {thousands(n_ok)} eksekusi pada sepuluh seed.

{t1}
Pada kondisi IID, SMOTE diterapkan pada seluruh client PaySim dan ULB dengan multiplier sintesis sebesar {num(rng['paysim'][0], 1)}–{num(rng['paysim'][1], 1)} kali pada PaySim dan {num(rng['creditcard'][0], 1)}–{num(rng['creditcard'][1], 1)} kali pada ULB. Pada kondisi Non-IID, pemeriksaan SMOTE dilakukan pada setiap client sehingga statusnya berbeda antar client, sebagaimana disajikan pada @tab-a-smote-client. Dari 150 client Non-IID pada sepuluh seed, SMOTE diterapkan pada {counts.get('applied', 0)} client, dilewati pada {counts.get('skipped_sparse', 0)} client karena fraud-nya kurang dari enam (ditandai a), dan dilewati pada {counts.get('target_met', 0)} client karena rasio fraud-nya telah mencapai 0,01 (ditandai b). Nilai pada client lainnya adalah multiplier sintesis, yaitu rasio jumlah sampel sintetis terhadap jumlah fraud asli client tersebut.

{t2}"""


# ---------------------------------------------------------------- Lampiran B
def lampiran_b(m: pd.DataFrame) -> str:
    ok = m[m.status == "ok"]
    rows_by_ds = {}
    for ds, dname in DATASETS:
        rows = []
        for cond, cname in CONDITIONS:
            models = FL_MODELS[:5] + ([("xgb", "XGBoost")] if cond == "centralized"
                                      else [("fedxgbllr", "FedXGBllr")])
            for k, (model, mname) in enumerate(models):
                out = []
                for arm, _ in ARMS:
                    g = ok[(ok.dataset == ds) & (ok.model == model)
                           & (ok.condition == cond) & (ok.smote == arm)]
                    if g.empty:
                        if not (ds == "baf" and arm == "smote" and cond != "noniid"):
                            fail(f"{ds} {model} {cond} {arm}: no runs")
                        out.append("–")
                    else:
                        if sorted(g.seed) != sorted(SEEDS):
                            fail(f"{ds} {model} {cond} {arm}: seeds {sorted(g.seed)}")
                        out.append(mean_sd(g.test_auprc))
                first = f"table.cell(rowspan: {len(models)})[{cname}], " if k == 0 else ""
                rows.append(first + cells(mname, *out))
        rows_by_ds[ds] = rows

    # BAB 4 checks: GBM on ULB +10,4% Non-IID vs IID tanpa SMOTE; LR PaySim federated 0,64–0,68
    def mean(ds, model, cond, arm):
        return ok[(ok.dataset == ds) & (ok.model == model) & (ok.condition == cond)
                  & (ok.smote == arm)].test_auprc.mean()
    pct = 100 * (mean("creditcard", "gbm", "noniid", "none") / mean("creditcard", "gbm", "iid", "none") - 1)
    if round(pct, 1) != 10.4:
        fail(f"GBM ULB Non-IID vs IID: {pct:.2f}%, BAB 4 says 10,4%")
    lr = [mean("paysim", "lr", c, a) for c in ("iid", "noniid") for a in ("none", "smote")]
    if not (0.635 <= min(lr) and max(lr) < 0.685):
        fail(f"LR PaySim federated means {lr}, BAB 4 says 0,64–0,68")

    header = "      " + cells("Kondisi", "Model", *[a for _, a in ARMS])
    tables = []
    for ds, dname in DATASETS:
        tables.append(figure(4, header, rows_by_ds[ds],
                             f"AUPRC test {dname} (rata-rata ± simpangan baku sepuluh seed)",
                             f"tab-b-auprc-{dname.lower()}"))
    def auprc(ds, cond):
        def value(arm, model, seed):
            g = ok[(ok.dataset == ds) & (ok.model == model) & (ok.condition == cond)
                   & (ok.smote == arm) & (ok.seed == seed)]
            if len(g) != 1:
                fail(f"{ds} {model} {cond} {arm} seed {seed}: {len(g)} runs")
            return float(g.test_auprc.iloc[0])
        return value

    # per-seed numbers BAB 4 quotes
    ffd = auprc("paysim", "iid")
    ffd_n = auprc("paysim", "noniid")
    if (num(ffd("none", "ffd", 42)), num(ffd_n("none", "ffd", 42))) != ("0,750", "0,647"):
        fail("FFD PaySim seed 42 tanpa SMOTE: BAB 4 says 0,750 (IID) and 0,647 (Non-IID)")
    lr_baf = auprc("baf", "noniid")
    if (num(lr_baf("none", "lr", 42)), num(lr_baf("smote", "lr", 42))) != ("0,139", "0,097"):
        fail("LR BAF Non-IID seed 42: BAB 4 says 0,139 tanpa SMOTE and 0,097 SMOTE")

    refs = ", ".join(f"@tab-b-auprc-{d.lower()}" for _, d in DATASETS[:2]) + f", dan @tab-b-auprc-{DATASETS[2][1].lower()}"
    return f"""#lampiran("B", "AUPRC Sepuluh Seed")

AUPRC test setiap model pada PaySim, ULB, dan BAF disajikan pada {refs}. Setiap nilai merupakan rata-rata dan simpangan baku dari sepuluh seed. Pada kondisi terpusat, FedXGBllr digantikan oleh XGBoost sebagai pembandingnya. Tanda – menunjukkan konfigurasi yang tidak dijalankan.

""" + "\n".join(tables)


# ---------------------------------------------------------------- Lampiran C
def lampiran_c(d: pd.DataFrame) -> str:
    conds = [("iid", "IID"), ("dirichlet", "Non-IID")]

    def table(metric: str, caption: str, label: str) -> str:
        rows = []
        for ds, dname in DATASETS:
            for k, (model, mname) in enumerate(FL_MODELS):
                out = []
                for cond, _ in conds:
                    for arm, _ in ARMS:
                        g = d[(d.dataset == ds) & (d.model == model)
                              & (d.condition == cond) & (d.arm == arm)]
                        if g.empty:
                            if not (ds == "baf" and cond == "iid" and arm == "smote"):
                                fail(f"{ds} {model} {cond} {arm}: no SHAP cells")
                            out.append("–")
                        else:
                            out.append(mean_sd(g.set_index("seed").loc[SEEDS, metric]))
                first = f"table.cell(rowspan: {len(FL_MODELS)})[{dname}], " if k == 0 else ""
                rows.append(first + cells(mname, *out))
        header = ("      table.cell(rowspan: 2)[Dataset],\n      table.cell(rowspan: 2)[Model],\n"
                  + "\n".join(f"      table.cell(colspan: 2)[{c}]," for _, c in conds)
                  + "\n      " + cells(*[a for _ in conds for _, a in ARMS]))
        return figure(6, header, rows, caption, label)

    if len(d) != 660:
        fail(f"expected 660 main federated SHAP cells, found {len(d)}")
    # BAB 4 §4.3.1: overall mean 0,954; LR 0,980; GBM 0,928
    for key, v in {None: 0.954, "lr": 0.980, "gbm": 0.928}.items():
        got = d.weighted_between.mean() if key is None else d[d.model == key].weighted_between.mean()
        if round(got, 3) != v:
            fail(f"weighted correlation {key or 'overall'} {got:.4f}, BAB 4 says {v}")

    for key, v in {None: 0.871, "lr": 0.923}.items():
        got = d.kuncheva.mean() if key is None else d[d.model == key].kuncheva.mean()
        if round(got, 3) != v:
            fail(f"Kuncheva {key or 'overall'} {got:.4f}, BAB 4 says {v}")

    t1 = table("weighted_between",
               "Korelasi peringkat berbobot antar client (rata-rata ± simpangan baku sepuluh seed)",
               "tab-c-korelasi")
    t2 = table("kuncheva",
               "Indeks Kuncheva lima fitur terpenting antar client (rata-rata ± simpangan baku sepuluh seed)",
               "tab-c-kuncheva")
    return f"""#lampiran("C", "Kesamaan Interpretasi Sepuluh Seed")

Kesamaan interpretasi antar client pada setiap konfigurasi federated disajikan pada @tab-c-korelasi untuk korelasi peringkat berbobot dan @tab-c-kuncheva untuk indeks Kuncheva. Setiap nilai merupakan rata-rata dan simpangan baku dari sepuluh seed. Konfigurasi BAF IID dengan SMOTE tidak dijalankan sehingga ditandai –.

{t1}
{t2}"""


def build() -> str:
    m = read(METRICS)
    p = read(PARTITIONS)
    shap = R.load()
    head = ("// GENERATED by analysis/lampiran.py from the ten-seed v2 data. Do not edit by hand:\n"
            "// change the script and rerun it. `python analysis/lampiran.py --check` fails if\n"
            "// this file and the data disagree.\n"
            '#import "template.typ": lampiran\n\n')
    return head + "\n".join(
        [lampiran_a(m, p), lampiran_b(m), lampiran_c(shap)])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    text = build()
    if ap.parse_args().check:
        if not OUT.is_file() or OUT.read_text() != text:
            fail(f"{OUT} is stale; rerun python analysis/lampiran.py")
        print(f"lampiran: {OUT.relative_to(ROOT)} matches the data")
        return
    OUT.write_text(text)
    print(f"lampiran: wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
