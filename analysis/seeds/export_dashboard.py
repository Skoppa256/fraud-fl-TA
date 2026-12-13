#!/usr/bin/env python3
"""Data files behind the ten-seed dashboard, from results/seeds/_bundle/ (run analyze.py first).

    python analysis/seeds/export_dashboard.py      ->  results/seeds/_bundle/page/*.json
"""
import json
import math
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
B = ROOT / "results" / "seeds" / "_bundle"
OUT = B / "page"
code = lambda n: {"label": n, "value": (ROOT / "analysis/seeds" / n).read_text(), "type": "code", "lang": "python"}


def clean(v):
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return None
    if isinstance(v, float):
        return int(v) if v == int(v) and abs(v) < 1e12 else v
    return v.item() if hasattr(v, "item") else v


def write(name, df, scripts, inputs):
    rows = [{k: clean(v) for k, v in r.items()} for r in df.astype(object).where(df.notna(), None).to_dict("records")]
    meta = [code(s) for s in scripts] + [{"label": "Input", "value": inputs}]
    body = ",\n".join(json.dumps(r, separators=(",", ":"), allow_nan=False) for r in rows)
    (OUT / f"{name}.json").write_text('{"rows":[\n' + body + '\n],"meta":' + json.dumps(meta) + "}\n")
    print(f"{name}: {len(rows)} rows, {(OUT / f'{name}.json').stat().st_size / 1024:.0f} KB")


def main():
    OUT.mkdir(exist_ok=True)
    rd = lambda n: pd.read_csv(B / f"{n}.csv")
    M = rd("metrics_long").drop(columns=["paradigm"])
    write("results", M, ["build_bundle.py"], "results/seeds/seed<N>/clean_summary.csv, sweep/*/run.log")
    P = rd("partitions")
    write("partitions", P, ["partition_metrics.py"], "data/*/*.csv target column and the seed; hash-checked against every run")
    write("partition_metrics", rd("partition_metrics"), ["partition_metrics.py"], "partitions.csv")
    C = rd("correlations")
    T = rd("pooled").rename(columns={"p_perm": "p_exact"}).assign(dataset="pooled", effect="smote_noniid")
    write("tests", pd.concat([C, T], ignore_index=True), ["analyze.py"], "metrics_long.csv, partition_metrics.csv")
    write("slopes", rd("slopes"), ["analyze.py"], "metrics_long.csv, partition_metrics.csv")
    write("mediation", rd("mediation"), ["analyze.py"], "client_weights.csv, partition_metrics.csv, metrics_long.csv")

    F = json.loads((B / "findings.json").read_text())
    h1, h4 = F["H1"]["per_model"], F["H4"]["per_model"]
    V = [{"id": "H1", "verdict": F["H1"]["verdict"], "ffd_rho": h1["ffd"]["rho"], "ffd_p": h1["ffd"]["p"],
          "bert_rho": h1["bert_fraud"]["rho"], "bert_p": h1["bert_fraud"]["p"]},
         {"id": "H2", "verdict": F["H2"]["verdict"], **{f"slope_{k}": v for k, v in F["H2"]["slopes"].items()},
          **{f"no42_{k}": v for k, v in F["H2"]["slopes_without_42"].items()}},
         {"id": "H3", "verdict": F["H3"]["verdict"], "amp_max": F["H3"]["mean_abs_rho"]["amp_max"],
          "best_generic": F["H3"]["best_generic"], "best_generic_rho": F["H3"]["mean_abs_rho"][F["H3"]["best_generic"]]},
         {"id": "H4", "verdict": F["H4"]["verdict"], "ffd_rho": h4["ffd"]["rho"], "ffd_p": h4["ffd"]["p"],
          "bert_rho": h4["bert_fraud"]["rho"], "bert_p": h4["bert_fraud"]["p"]}]
    write("verdicts", pd.DataFrame(V), ["analyze.py"], "docs/predictions-seeds.md (rules), findings.json")

    c = json.loads((B / "checks.json").read_text())
    n = [("seeds", ", ".join(map(str, c["seeds"])), "Seeds found"),
         ("valid", c["status_counts"].get("ok", 0), "Runs with valid results"),
         ("invalid", c["status_counts"].get("invalid", 0), "Runs marked invalid"),
         ("missing", c["status_counts"].get("missing", 0), "Runs missing"),
         ("not_run", c["status_counts"].get("not_run", 0), "Cells never run (BAF with SMOTE, centralized and IID)"),
         ("rerun", len(list((ROOT / "results/seeds/_invalid_2026-12-08").glob("seed*/sweep/*/run.log"))), "Runs redone after losing clients"),
         ("hashes", c["partition_hash_matches"], "Client partitions rebuilt with a matching fingerprint"),
         ("logs", c["smote_log"]["logs_read"], "Federated run logs read"),
         ("smote_lines", c["smote_log"]["smote_lines_checked"], "SMOTE log lines compared with the formula"),
         ("mismatches", c["smote_log"]["mismatches"], "Lines that disagreed with the formula"),
         ("clients_checked", c["clients_total"] - len(c["clients_without_a_smote_log"]), "Clients whose SMOTE volume matches its log"),
         ("sparse", sum(c["sparse_clients_per_seed"].values()), "Clients where SMOTE was skipped (under 6 frauds)"),
         ("tests_bh", F["bh"]["tests"], "Exploratory tests adjusted together"),
         ("min_q", F["bh"]["min_q"], "Smallest adjusted q-value")]
    write("checks", pd.DataFrame(n, columns=["id", "value", "label"]), ["build_bundle.py"], "checks.json")


if __name__ == "__main__":
    main()
