#!/usr/bin/env python3
"""Tidy tables of the multi-seed run, under results/seeds/_bundle/ (gitignored).

    python analysis/seeds/build_bundle.py

Reads (never writes) results/seeds/seed<N>/{clean_summary.csv,sweep/*/run.log}
and data/*/*.csv (target column only). Writes:

  metrics_long.csv      one row per seed x cell of the 108-cell grid, NA + reason kept
  partitions.csv        one row per seed x dataset x condition x client
  client_weights.csv    logged per-round aggregation weights (FFD, BERT)
  partition_metrics.csv every candidate metric per seed x dataset x condition
  checks.json           every check below with its counts

Partitions are recomputed from the target column and the seed with the repo's
own partitioner, then proven equal to the trained ones: the SHA-256 of the
recomputed client indices must equal the partition_hash every run recorded.
This file does not relate any metric to any outcome.
"""

from __future__ import annotations

import csv
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis" / "seeds"))

from experiments.data_cache import _extract_indices, _sha256_arrays  # noqa: E402
import partition_metrics as PM  # noqa: E402

SEEDS_DIR = ROOT / "results" / "seeds"
OUT = SEEDS_DIR / "_bundle"
DATASETS = {"creditcard": ("data/creditcard/creditcard.csv", "Class"),
            "baf": ("data/baf/baf.csv", "fraud_bool"),
            "paysim": ("data/paysim/paysim.csv", "isFraud")}
MODELS = ["lr", "svm", "gbm", "ffd", "bert_fraud", "fedxgbllr"]
PARADIGM = {"lr": "fedavg", "svm": "fedavg", "gbm": "best_model", "ffd": "acc_weighted",
            "bert_fraud": "acc_weighted", "fedxgbllr": "tree_ensemble", "xgb": "tree_ensemble"}
COND = {"centralized": "centralized", "iid": "iid", "dirichlet": "noniid"}
METRICS = ["test_auprc", "test_f1", "test_precision", "test_recall", "test_recall_at_fpr",
           "test_brier", "test_cal_intercept", "test_cal_slope", "best_val_auprc",
           "rounds_completed"]
ALPHA = 0.5
checks: dict = {}


def die(msg):
    sys.exit(f"build_bundle: {msg}")


def find_seeds():
    s = sorted(int(p.name[4:]) for p in SEEDS_DIR.glob("seed*") if re.fullmatch(r"seed\d+", p.name))
    if not s:
        die(f"no seed trees under {SEEDS_DIR}")
    return s


# --------------------------------------------------------------------------- #
def build_metrics(seeds):
    rows, hashes = [], defaultdict(set)
    per_seed = {}
    for s in seeds:
        df = pd.read_csv(SEEDS_DIR / f"seed{s}" / "clean_summary.csv")
        if set(df["random_seed"]) != {s}:
            die(f"seed{s}: random_seed column holds {set(df['random_seed'])}")
        got = {}
        for r in df.to_dict("records"):
            k = (r["dataset"], r["model"], r["scheme"], r["oversampling"])
            if k in got:
                die(f"seed{s}: duplicate cell {k}")
            got[k] = r
            hashes[("data", s, r["dataset"])].add(r["data_hash"])
            if r["scheme"] != "centralized":
                hashes[("part", s, r["dataset"], r["scheme"])].add(r["partition_hash"])
        missing, used = [], set()
        for ds in DATASETS:
            for m in MODELS:
                for sch in COND:
                    for ov in ("none", "smote"):
                        mm = "xgb" if m == "fedxgbllr" and sch == "centralized" else m
                        r = got.get((ds, mm, sch, ov))
                        row = {"seed": s, "dataset": ds, "model": mm, "paradigm": PARADIGM[mm],
                               "condition": COND[sch], "smote": ov}
                        if r is None:
                            noop = ds == "baf" and ov == "smote" and sch != "dirichlet"
                            row["status"] = "not_run" if noop else "missing"
                            row["reason"] = ("BAF already meets the 1% target, SMOTE would add nothing"
                                             if noop else "no row in clean_summary.csv")
                            if not noop:
                                missing.append((ds, mm, sch, ov))
                        else:
                            used.add((ds, mm, sch, ov))
                            row["status"], row["reason"] = "ok", ""
                            na = [c for c in METRICS if pd.isna(r[c])]
                            if na:
                                row["reason"] = "undefined: " + ", ".join(na)
                            row.update({c: r[c] for c in METRICS})
                            if pd.isna(r["test_auprc"]):
                                die(f"seed{s} {ds}/{mm}/{sch}/{ov}: no test_auprc")
                        rows.append(row)
        if set(got) - used:
            die(f"seed{s}: unexpected cells {set(got) - used}")
        per_seed[s] = {"rows": len(df), "missing": missing}
    checks["cells_per_seed"] = per_seed
    multi = {str(k): len(v) for k, v in hashes.items() if len(v) != 1}
    checks["within_seed_hash_conflicts"] = multi
    checks["n_hash_groups"] = len(hashes)
    by = defaultdict(list)
    for k, v in hashes.items():
        by[(k[0],) + k[2:]].append(next(iter(v)))
    checks["distinct_hashes_across_seeds"] = {"/".join(k): f"{len(set(v))} of {len(v)}" for k, v in by.items()}
    return hashes, rows


# --------------------------------------------------------------------------- #
def build_partitions(seeds, hashes):
    parts, ok = {}, 0
    for ds, (path, target) in DATASETS.items():
        y = pd.read_csv(ROOT / path, usecols=[target])[target].to_numpy()
        for s in seeds:
            idx = np.arange(len(y))
            tr, _ = train_test_split(idx, test_size=0.30, stratify=y, random_state=s)
            yt = y[tr].astype(np.int32)
            for sch, cond in (("iid", "iid"), ("dirichlet", "noniid")):
                ix = _extract_indices(yt, sch, ALPHA if sch == "dirichlet" else None, 5, s)
                h = _sha256_arrays([np.sort(i) for i in ix])
                want = hashes[("part", s, ds, sch)]
                if want != {h}:
                    die(f"seed{s} {ds} {sch}: recomputed partition hash {h[:12]} != recorded {want}")
                ok += 1
                parts[(s, ds, cond)] = [{"n_total": len(i), "n_minority": int(yt[i].sum())} for i in ix]
        print(f"  partitions {ds}: {len(seeds)} seeds reproduced")
    checks["partition_hash_matches"] = ok
    return parts


# --------------------------------------------------------------------------- #
ANSI = re.compile(r"\x1b\[[0-9;]*m")
SM_APPLIED = re.compile(r"\[smote\] client (\d): applied — ([\d,]+) synthetic from ([\d,]+) real minority")
SM_MET = re.compile(r"\[smote\] client (\d): skipping SMOTE — target already met")
SM_SPARSE = re.compile(r"\[smote\] WARN client (\d): skipping SMOTE — insufficient fraud samples \(have (\d+),")
SM_TABLE = re.compile(r"^\s+(\d) \|\s+([\d,]+) \|\s+([\d,]+) \|\s+([\d,]+) \|\s+([\d,]+) \|")
HEAD = re.compile(r"^\[(?:FFD|bert_fraud)\] round (\d+) aggregation weights(.*):$")
WLINE = re.compile(r"^  client (\d): n=([\d,]+) \| local_auprc=([\d.]+) \| weight=([\d.]+)$")
SERVER = re.compile(r"^\[server\] round (\d+) \|")
RECEIVED = re.compile(r"fit_round (\d+) received (\d+) results and (\d+) failures")
num = lambda t: int(t.replace(",", ""))


def last_attempt(path: Path) -> list[str]:
    lines = ANSI.sub("", path.read_text(encoding="utf-8", errors="replace")).splitlines()
    starts = [i for i, l in enumerate(lines) if l.startswith("=== ATTEMPT")]
    return lines[starts[-1]:] if starts else lines


def log_dir(s, ds, ov, cond, m):
    a = "a0.5" if cond == "noniid" else "ana"
    return SEEDS_DIR / f"seed{s}" / "sweep" / f"{ds}_{'smote' if ov == 'smote' else 'no-smote'}_{cond}_{m}_{a}_s{s}" / "run.log"


def build_logs(seeds, parts):
    """SMOTE log events -> compared with the formula; aggregation weights -> csv."""
    logged = defaultdict(lambda: defaultdict(set))   # (s,ds,cond) -> client -> {(branch, synthetic, real)}
    n_events, n_logs, n_tab, mism, missing_logs = 0, 0, 0, [], []
    weights, weight_missing, fallbacks = [], [], []
    dropped, unchecked = {}, []      # runs whose rounds lost clients / whose log is absent or cut short
    for s in seeds:
        for ds in DATASETS:
            for cond in ("iid", "noniid"):
                P = parts[(s, ds, cond)]
                for ov in ("none", "smote"):
                    if ds == "baf" and cond == "iid" and ov == "smote":
                        continue
                    for m in MODELS:
                        p = log_dir(s, ds, ov, cond, m)
                        key = (s, ds, m, cond, ov)
                        if not p.is_file():
                            unchecked.append(key)
                            missing_logs.append(f"seed{s} {ds} {cond} {ov} {m}")
                            if m in ("ffd", "bert_fraud"):
                                weight_missing.append(f"seed{s} {ds} {cond} {ov} {m}")
                            continue
                        lines = last_attempt(p)
                        n_logs += 1
                        # ---- clients lost in a round: Flower aggregates the rest and the
                        # run still ends with exit code 0, so only the log shows it
                        got = [tuple(map(int, x.groups())) for l in lines if (x := RECEIVED.search(l))]
                        bad = [r for r, ok_, f in got if ok_ != 5 or f]
                        if bad:
                            dropped[key] = f"clients lost in {len(bad)} of {len(got)} rounds (Ray out of memory)"
                        elif not got:
                            unchecked.append(key)
                            if m in ("ffd", "bert_fraud"):
                                weight_missing.append(f"seed{s} {ds} {cond} {ov} {m} (log cut short)")
                        # ---- SMOTE events, every model, every round
                        for l in lines:
                            ev = None
                            if (x := SM_APPLIED.search(l)):
                                ev = (int(x[1]), ("applied", num(x[2]), num(x[3])))
                            elif (x := SM_MET.search(l)):
                                ev = (int(x[1]), ("target_met", 0, P[int(x[1])]["n_minority"]))
                            elif (x := SM_SPARSE.search(l)):
                                ev = (int(x[1]), ("skipped_sparse", 0, int(x[2])))
                            if ev:
                                if ov == "none":
                                    die(f"{p}: SMOTE ran in the none arm")
                                n_events += 1
                                k, e = ev
                                logged[(s, ds, cond)][k].add(e)
                                c = P[k]
                                syn, br = PM.smote_client(c["n_total"], c["n_minority"])
                                if e != (br, syn, c["n_minority"]):
                                    mism.append([s, ds, cond, m, k, list(e), [br, syn, c["n_minority"]]])
                            elif (x := SM_TABLE.match(l)):
                                n_tab += 1
                                c = P[int(x[1])]
                                if (num(x[2]), num(x[4])) != (c["n_total"], c["n_minority"]):
                                    mism.append([s, ds, cond, m, int(x[1]), l.strip(), c])
                        # ---- aggregation weights
                        if m in ("ffd", "bert_fraud") and got and not bad:
                            cur, rounds = None, {}
                            for l in lines:
                                if (x := HEAD.match(l)):
                                    cur = int(x[1])
                                    if cur in rounds:
                                        die(f"{p}: round {cur} aggregated twice")
                                    rounds[cur] = []
                                    if x[2]:
                                        fallbacks.append(f"seed{s} {ds} {cond} {ov} {m} r{cur}")
                                elif (x := WLINE.match(l)) and cur is not None:
                                    rounds[cur].append((int(x[1]), num(x[2]), float(x[3]), float(x[4])))
                                elif SERVER.match(l) and cur is not None:
                                    cur = None
                            if sorted(rounds) != list(range(1, 21)) or any(
                                    [w[0] for w in v] != list(range(5)) for v in rounds.values()):
                                die(f"{p}: rounds {sorted(rounds)} / clients "
                                    f"{ {r: len(v) for r, v in rounds.items() if len(v) != 5} }")
                            for r, v in rounds.items():
                                if abs(sum(w[3] for w in v) - 1) > 6e-4:
                                    die(f"{p}: round {r} weights sum to {sum(w[3] for w in v)}")
                                for k, n, a, w in v:
                                    weights.append([s, ds, cond, ov, m, r, k, n, a, w])
    pd.DataFrame(weights, columns=["seed", "dataset", "condition", "smote", "model", "round",
                                   "client_id", "n_examples", "local_auprc", "weight"]
                 ).to_csv(OUT / "client_weights.csv", index=False)
    checks["smote_log"] = {"logs_read": n_logs, "smote_lines_checked": n_events,
                           "table_rows_checked": n_tab, "mismatches": len(mism), "examples": mism[:5]}
    checks["federated_logs_missing"] = missing_logs
    checks["weights"] = {"rows": len(weights), "missing_logs": weight_missing,
                         "fedavg_fallback_rounds": fallbacks,
                         "lr_svm": "not logged (LR/SVM runs print no aggregation weights)"}
    checks["client_dropout"] = {" ".join(map(str, k)): v for k, v in dropped.items()}
    checks["client_dropout_unchecked"] = Counter(f"seed{k[0]}" for k in unchecked)
    return logged, dropped, set(unchecked)


def write_metrics(rows, dropped, unchecked):
    for r in rows:
        k = (r["seed"], r["dataset"], r["model"], r["condition"], r["smote"])
        if r["status"] != "ok":
            continue
        if k in dropped:
            r["status"], r["reason"] = "invalid", dropped[k]
        elif k in unchecked:
            r["reason"] = "; ".join(x for x in (r["reason"], "client dropout not checked: run.log not on the laptop") if x)
    df = pd.DataFrame(rows)
    checks["status_counts"] = {str(k): int(v) for k, v in df.status.value_counts().items()}
    df.to_csv(OUT / "metrics_long.csv", index=False)


# --------------------------------------------------------------------------- #
def write_partitions(seeds, parts, logged):
    rows, branch, unlogged = [], Counter(), []
    for (s, ds, cond), P in sorted(parts.items()):
        N = sum(c["n_total"] for c in P)
        for k, c in enumerate(P):
            syn, br = PM.smote_client(c["n_total"], c["n_minority"])
            ev = logged.get((s, ds, cond), {}).get(k)
            if ev is not None and len(ev) != 1:
                die(f"seed{s} {ds} {cond} client {k}: logs disagree {ev}")
            lsyn = next(iter(ev))[1] if ev else ""
            if not ev:
                unlogged.append(f"seed{s} {ds} {cond} client{k}")
            # "no-op": the arm is never run because every client already meets the target
            b = "arm_not_run" if ds == "baf" and cond == "iid" else br
            branch[(s, ds, cond, b)] += 1
            rows.append({"seed": s, "dataset": ds, "condition": cond, "client_id": k,
                         "n_total": c["n_total"], "n_majority": c["n_total"] - c["n_minority"],
                         "n_minority": c["n_minority"], "fraud_rate": c["n_minority"] / c["n_total"],
                         "data_share": c["n_total"] / N, "smote_synthetic": lsyn,
                         "smote_synthetic_formula": syn, "amp": PM.amp(syn, c["n_minority"]),
                         "synth_frac": PM.synth_frac(syn, c["n_minority"]), "smote_branch": b})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "partitions.csv", index=False)
    checks["clients_total"] = len(rows)
    checks["clients_without_a_smote_log"] = unlogged
    t = df.groupby(["dataset", "condition", "smote_branch"]).size()
    checks["smote_branches"] = {"/".join(k): int(v) for k, v in t.items()}
    checks["sparse_clients_per_seed"] = {
        str(s): int(((df.seed == s) & (df.smote_branch == "skipped_sparse")).sum()) for s in seeds}

    med = {ds: float(np.median(df[(df.dataset == ds) & (df.condition == "iid")]["amp"])) for ds in DATASETS}
    checks["iid_median_amp"] = med
    out = []
    for (s, ds, cond), P in sorted(parts.items()):
        out.append({"seed": s, "dataset": ds, "condition": cond, **PM.partition_metrics(ds, P, med[ds])})
    pd.DataFrame(out).to_csv(OUT / "partition_metrics.csv", index=False)


def main():
    seeds = find_seeds()
    OUT.mkdir(exist_ok=True)
    checks["seeds"] = seeds
    print("seeds", seeds)
    hashes, rows = build_metrics(seeds)
    parts = build_partitions(seeds, hashes)
    logged, dropped, unchecked = build_logs(seeds, parts)
    write_metrics(rows, dropped, unchecked)
    write_partitions(seeds, parts, logged)
    (OUT / "checks.json").write_text(json.dumps(checks, indent=1, default=str))
    print(json.dumps({k: v for k, v in checks.items()
                      if k not in ("clients_without_a_smote_log", "federated_logs_missing")}, indent=1, default=str))


if __name__ == "__main__":
    main()
