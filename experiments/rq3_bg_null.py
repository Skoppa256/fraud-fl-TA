"""RQ3 background-redraw null, Phase A pilot: measure background-draw noise.

The main RQ3 arm explains one shared set of test rows with a per-client background,
so the 100 rows each client draws are the only per-client input. This script redraws
those rows B times per client and asks whether two draws of ONE client agree more
than draws of two different clients.

    python experiments/rq3_bg_null.py hash-before   # sha256 of results/seeds/*/shap_v2
    python experiments/rq3_bg_null.py run           # gate + draws (resumable)
    python experiments/rq3_bg_null.py report        # vectors.parquet, summary.csv, REPORT.md
    python experiments/rq3_bg_null.py hash-after    # compare with hash-before

All four in order, unattended: experiments/run_rq3_bg_null.sh. Writes only under --out
(default results/rq3_bg_null/). Reads models, recorded SHAP and the data cache, and
never builds a cache entry.

What is production code, imported and called: the pools (``client_backgrounds``, with
its SMOTE), the explained rows (``explanation_set``), the models (``load_predictor``),
the explainers (``kernel_g`` / ``det_g``), the PaySim grouping (``build_groups``) and
the statistics (``evaluation.shap_inference``). Repeated from ``process_cell``, because
it is inline there: the k-means call and the DenseData grouping wrap. The reproduction
gate covers those lines: production's background seed must give the recorded vectors.

Two deliberate differences, both needed:
* Pools above 100 rows go to TreeExplainer / LinearExplainer as
  ``shap.maskers.Independent(bg, max_samples=len(bg))``. Given a bare array, shap
  0.49.1 wraps it in ``Independent(max_samples=100)`` and silently subsamples it to
  100 rows. At 100 rows the bare array is passed, as in production.
* Kernel cells use one coalition seed, SHAP_SEEDS[0] = 11, not production's two.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import os
import platform
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from evaluation import shap_inference as SI  # noqa: E402
from evaluation import shap_stability as ST  # noqa: E402
from evaluation.results_paths import assert_writable, seed_root  # noqa: E402
from experiments import shap_rq3 as RQ3  # noqa: E402

COALITION_SEED = RQ3.SHAP_SEEDS[0]
PROD_SIZE = RQ3.N_BG
SIZES = (100, 300, 1000)
N_PERM = 10_000
PERM_SEED = 20261214
KERNEL_BUDGET_H = 24.0
THRESHOLDS = (0.95, 0.99)
N_SEEDS = 10  # training seeds under results/seeds/, for the Phase B estimate
KERNEL = ("ffd", "bert_fraud", "fedxgbllr")


def _c(model, ds, cond, arm, seed, B):
    return {"model": model, "dataset": ds, "condition": cond, "arm": arm, "seed": seed, "B": B,
            "exact": model in KERNEL and ds == "paysim",
            "id": f"{ds}/{model}/{cond}/{arm}/seed{seed}"}


CELLS = [
    _c("gbm", "creditcard", "iid", "none", 1, 20),
    _c("gbm", "creditcard", "dirichlet", "none", 1, 20),
    _c("gbm", "paysim", "iid", "none", 1, 20),
    _c("gbm", "creditcard", "iid", "none", 42, 20),
    _c("gbm", "creditcard", "dirichlet", "none", 42, 20),
    _c("gbm", "creditcard", "iid", "smote", 42, 20),
    _c("gbm", "baf", "dirichlet", "none", 42, 20),
    *[_c(m, d, "dirichlet", "none", 42, 20)
      for m in ("lr", "svm") for d in ("paysim", "creditcard", "baf")],
    *[_c(m, d, c, "none", 42, 5)
      for d, c in (("paysim", "iid"), ("paysim", "dirichlet"), ("creditcard", "iid"),
                   ("baf", "dirichlet"))
      for m in KERNEL],
]


# --------------------------------------------------------------------------- #
# files
# --------------------------------------------------------------------------- #
def write_atomic(path: Path, data: str | bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data.encode() if isinstance(data, str) else data)
    os.replace(tmp, path)


def cell_key(cell) -> str:
    return cell["id"].replace("/", "__")


def shap_hashes() -> dict:
    root = PROJECT_ROOT / "results" / "seeds"
    files = sorted(p for p in root.glob("*/shap_v2/**/*") if p.is_file())
    if not files:
        raise FileNotFoundError(f"no files under {root}/*/shap_v2/")
    return {str(p.relative_to(PROJECT_ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in files}


def recorded_dir(cell) -> Path:
    root = seed_root(cell["seed"]) / "shap_v2"
    if cell["exact"]:
        root = root / "paysim_exact" / "grouped"
    return root / cell["dataset"] / cell["model"] / f"{cell['condition']}_{cell['arm']}"


def recorded(cell):
    """(feature names, K x M vectors at coalition seed 11, stability.json)."""
    d = recorded_dir(cell)
    with open(d / "importance_per_client_seed.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    cols = [f"client_{c}_s{COALITION_SEED}" for c in range(RQ3.NUM_CLIENTS)]
    G = np.array([[float(r[c]) for r in rows] for c in cols])
    return [r["feature"] for r in rows], G, json.loads((d / "stability.json").read_text())


# --------------------------------------------------------------------------- #
# one cell: inputs and one importance vector
# --------------------------------------------------------------------------- #
class GateError(Exception):
    """The cell cannot be reproduced, so it is dropped. Anything else (out of memory, a
    crash) propagates: it must be retried, not recorded as a failed reproduction."""


class _WholePool:
    """Stands in for the Generator inside ``client_backgrounds``: returns every row in
    order, so production builds each client's full (post-SMOTE) pool for us."""

    def choice(self, n, size, replace):
        if replace is not False:
            raise RuntimeError("client_backgrounds no longer draws without replacement")
        return np.arange(n)


def draw(pool, size, rng):
    """The draw of ``client_backgrounds.sample_bg``, with the size as a parameter."""
    return pool[rng.choice(len(pool), min(size, len(pool)), replace=False)]


def bg_seed(cell, c, b) -> int:
    """First 8 bytes of sha256('rq3_bg_null|<cell id>|c<client>|b<draw>'), mod 2**63."""
    h = hashlib.sha256(f"rq3_bg_null|{cell['id']}|c{c}|b{b}".encode()).digest()
    s = int.from_bytes(h[:8], "big") % 2 ** 63
    if s == cell["seed"] + 1:
        raise RuntimeError("derived background seed equals production's")
    return s


class Cell:
    """Everything fixed across draws: model, explained rows, client pools, grouping."""

    def __init__(self, cell, models_root):
        from v2.experiments.v2_paths import require_cache
        self.cell = cell
        seed = cell["seed"]
        root = Path(models_root.format(seed=seed))
        RQ3.configure(seed)
        arts = [a for a in RQ3.discover(root=root, seed=seed)
                if all(a[k] == cell[k] for k in ("model", "dataset", "condition", "arm"))]
        if len(arts) != 1:
            raise GateError(f"{len(arts)} persisted models for {cell['id']} under {root}")
        self.art = art = arts[0]
        require_cache(art["dataset"], seed, "iid" if art["condition"] == "iid" else "noniid",
                      art["alpha"])
        self.X, dh = RQ3.explanation_set(art["dataset"], np.random.default_rng(seed))
        self.pools, ph = RQ3.client_backgrounds(art, _WholePool())
        prod, _ = RQ3.client_backgrounds(art, np.random.default_rng(seed + 1))
        rng = np.random.default_rng(seed + 1)
        self.prod = [draw(p, PROD_SIZE, rng) for p in self.pools]
        for c, (a, b) in enumerate(zip(prod, self.prod)):
            if not np.array_equal(a, b):
                raise GateError(f"client {c}: draw() does not reproduce client_backgrounds")
        self.obj, self.kind = RQ3.load_predictor(art)
        self.groups = self.gnames = None
        self.nsamples = RQ3.NSAMPLES
        if cell["exact"]:
            self.groups, self.gnames = RQ3.build_groups(art)
            self.nsamples = 2 ** len(self.groups) - 2
        self.names = self.gnames or RQ3.feature_names(art)
        self.hashes = {"manifest_sha256": RQ3.manifest_hash(art["dir"]), "data_hash": dh[:16],
                       "partition_hash": ph[:16]}

    def vector(self, bg):
        import shap
        d = len(self.names)
        if self.kind == "kernel":
            s = shap.kmeans(bg, RQ3.KMEANS_K)
            if self.groups is not None:  # as process_cell: cluster sizes stay the weights
                from shap.utils._legacy import DenseData
                s = DenseData(np.asarray(s.data), list(self.gnames), list(self.groups),
                              np.array(s.weights, float))
            g, nz, _ = RQ3.kernel_g(self.obj, s, self.X, COALITION_SEED, self.nsamples)
            if self.groups is None and d > 10 and 0 <= nz <= 10:
                raise RuntimeError(f"l1_reg signature: at most {nz} nonzeros per row, M = {d}")
        else:
            ref = bg
            if len(bg) > PROD_SIZE:
                ref = shap.maskers.Independent(bg, max_samples=len(bg))
                if len(ref.data) != len(bg):
                    raise RuntimeError(f"shap kept {len(ref.data)} of {len(bg)} rows")
            g, delta = RQ3.det_g(self.obj, self.kind, ref, self.X)
            if delta != 0.0:
                raise RuntimeError(f"deterministic explainer differs across seeds: {delta}")
        if g.shape != (d,):
            raise RuntimeError(f"vector has shape {g.shape}, expected ({d},)")
        return np.asarray(g, float)


# --------------------------------------------------------------------------- #
# Step 0: reproduction gate
# --------------------------------------------------------------------------- #
def beyond_rounding(G, R):
    """max |G - R| after allowing for R's rounding to 6 significant digits.

    The recorded CSVs hold f"{v:.6g}", so a perfect replay still differs from them by up
    to half a unit in the 6th digit."""
    e = np.zeros_like(R)
    nz = R != 0
    e[nz] = np.floor(np.log10(np.abs(R[nz])))
    half = 0.5 * 10.0 ** (e - 5)
    return float(np.maximum(np.abs(G - R) - half * (1 + 1e-9), 0).max())


def gate(cell, obj, out):
    names, R, rec = recorded(cell)
    res = {"cell": cell["id"], "explainer": obj.kind, "exact_tier": cell["exact"],
           "pool_rows": [len(p) for p in obj.pools]}
    bad = [k for k, v in obj.hashes.items() if rec[k] != v]
    if bad:
        return {**res, "status": "dropped", "why": f"provenance differs from record: {bad}"}
    if list(names) != list(obj.names):
        return {**res, "status": "dropped", "why": "feature names differ from record"}
    G, secs = [], []
    for c, bg in enumerate(obj.prod):
        t = time.time()
        G.append(obj.vector(bg))
        secs.append(time.time() - t)
        print(f"    gate client {c}: {secs[-1]:.1f}s", flush=True)
    G = np.array(G)
    exact = obj.kind != "kernel" or cell["exact"]
    raw, excess = float(np.abs(G - R).max()), beyond_rounding(G, R)
    digits = all(float(f"{g:.6g}") == r for g, r in zip(G.ravel(), R.ravel()))
    stat = production_statistic(G)
    ok = digits or excess <= 1e-12 if exact else excess <= 1e-6
    np.save(out / "parts" / f"{cell_key(cell)}__gate.npy", G)
    return {**res, "status": "pass" if ok else "dropped",
            "why": "" if ok else "replayed vectors differ from the record",
            "criterion": "exact to the 6 recorded digits" if exact else "<= 1e-6 beyond rounding",
            "max_abs_delta": raw, "max_delta_beyond_rounding": excess,
            "all_6_digits_equal": bool(digits),
            "weighted_replayed_seed11": stat["weighted"],
            "weighted_recorded": rec["weighted_between"], "sec_per_call": float(np.median(secs)),
            "gate_seconds": float(np.sum(secs))}


# --------------------------------------------------------------------------- #
# Step 2: draws
# --------------------------------------------------------------------------- #
def jobs(cell, pool_rows, B, sizes):
    """(size, client, draw) in the order they run."""
    if cell["model"] not in KERNEL:
        return [(n, c, b) for n in sizes for c in range(len(pool_rows)) for b in range(1, B + 1)]
    big = int(np.argmax(pool_rows))
    return ([(PROD_SIZE, c, b) for b in range(1, B + 1) for c in range(len(pool_rows))]
            + [(n, big, b) for n in sizes if n != PROD_SIZE for b in range(1, B + 1)])


def part_path(out, cell, n, c, b):
    return out / "parts" / cell_key(cell) / f"n{n}_c{c}_b{b}.json"


def run_draws(cell, obj, out, B, sizes):
    todo = [(j, part_path(out, cell, *j)) for j in jobs(cell, [len(p) for p in obj.pools], B, sizes)]
    for k, ((n, c, b), p) in enumerate(todo):
        if p.is_file():
            continue
        s, t = bg_seed(cell, c, b), time.time()
        bg = draw(obj.pools[c], n, np.random.default_rng(s))
        v = obj.vector(bg)
        dt = time.time() - t
        write_atomic(p, json.dumps({
            "cell": cell["id"], "client": c, "draw": b, "pool_size": n, "rows_used": len(bg),
            "bg_seed": s, "seconds": dt, "degenerate": bool(ST.is_degenerate(v)),
            "features": list(obj.names), "phi": [float(x) for x in v]}))
        if cell["model"] in KERNEL:
            print(f"    [{k + 1}/{len(todo)}] n={n} client {c} draw {b}: {dt:.1f}s", flush=True)


def cmd_run(args, out):
    import shap
    if shap.__version__ != "0.49.1":
        raise SystemExit(f"shap {shap.__version__}, but the record was made with 0.49.1")
    if not (out / "sha256_before.json").is_file():
        raise SystemExit(f"run hash-before first: {out / 'sha256_before.json'} is missing")
    (out / "parts").mkdir(parents=True, exist_ok=True)
    cells = [c for c in CELLS if not args.cells or any(s in c["id"] for s in args.cells.split(","))]
    if not cells:
        raise SystemExit(f"--cells {args.cells} matches nothing")
    write_atomic(out / "run_info.json", json.dumps({
        "host": platform.node(), "cpu_count": os.cpu_count(), "shap": shap.__version__,
        "numpy": np.__version__, "models_root": args.models_root, "started": time.strftime("%F %T"),
        "git_head": subprocess.run(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True,
                                   capture_output=True, check=True).stdout.strip(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "cells": [c["id"] for c in cells]}, indent=1))
    gp = out / "gate.json"
    gates = json.loads(gp.read_text()) if gp.is_file() else {}

    def load_and_gate(cell):
        """The loaded cell, or None when it is dropped."""
        if gates.get(cell["id"], {}).get("status") == "dropped" and not args.retry_dropped:
            print("    dropped earlier:", gates[cell["id"]]["why"])
            return None
        obj = None
        try:
            obj = Cell(cell, args.models_root)
        except GateError as e:
            gates[cell["id"]] = {"cell": cell["id"], "status": "dropped", "why": str(e)}
        if obj is not None and gates.get(cell["id"], {}).get("status") != "pass":
            gates[cell["id"]] = gate(cell, obj, out)
        write_atomic(gp, json.dumps(gates, indent=1))
        g = gates[cell["id"]]
        print(f"    gate: {g['status']} {g['why']} max|d|={g.get('max_abs_delta')} "
              f"beyond rounding={g.get('max_delta_beyond_rounding')}", flush=True)
        return obj if g["status"] == "pass" else None

    failed = []

    def guarded(cell, obj, B, sizes):
        """One cell's draws. A failure is printed and fails the run at the end (exit 4), but
        does not stop the cells after it; finished draws are kept for the next attempt."""
        try:
            run_draws(cell, obj or Cell(cell, args.models_root), out, B, sizes)
        except Exception:  # noqa: BLE001 - reported below and in the exit code
            traceback.print_exc()
            failed.append(cell["id"])

    for cell in (c for c in cells if c["model"] not in KERNEL):
        print(f"[{cell['id']}]", flush=True)
        obj = load_and_gate(cell)
        if obj is not None:
            guarded(cell, obj, cell["B"], SIZES)

    # Kernel: gate every cell first. The gate's calls are the timing, per cell, not per model.
    kernel = [c for c in cells if c["model"] in KERNEL]
    for cell in kernel:
        print(f"[{cell['id']}] gate", flush=True)
        load_and_gate(cell)
    kernel = [c for c in kernel if gates[c["id"]]["status"] == "pass"]
    if kernel:
        pp = out / "kernel_plan.json"
        if pp.is_file():  # a resumed run keeps the plan it started with
            plan = json.loads(pp.read_text())
        else:
            def hours(B, sizes):
                return sum(gates[c["id"]]["gate_seconds"] + gates[c["id"]]["sec_per_call"]
                           * len(jobs(c, gates[c["id"]]["pool_rows"], B, sizes))
                           for c in kernel) / 3600
            full = hours(5, SIZES)
            plan = {"B": 5, "sizes": list(SIZES), "estimated_h": full, "cut": ""}
            if full > KERNEL_BUDGET_H:
                plan = {"B": 3, "sizes": [100, 1000], "estimated_h": hours(3, (100, 1000)),
                        "cut": f"full plan estimated {full:.1f} h > {KERNEL_BUDGET_H:.0f} h: "
                               "B cut from 5 to 3 and pool size 300 dropped"}
            write_atomic(pp, json.dumps(plan, indent=1))
        for c in kernel:
            print(f"    {c['id']}: {gates[c['id']]['sec_per_call']:.1f} s per call")
        print(f"KERNEL PLAN: {plan}", flush=True)
        for cell in kernel:
            print(f"[{cell['id']}] draws", flush=True)
            guarded(cell, None, plan["B"], plan["sizes"])
    dropped = [g for g in gates.values() if g["status"] != "pass"]
    print(f"run finished: {len(cells) - len(dropped)} cells measured, {len(dropped)} dropped")
    for g in dropped:
        print("  DROPPED", g["cell"], g["why"])
    if failed:
        print("  FAILED", ", ".join(failed))
        return 4
    return 3 if dropped else 0


# --------------------------------------------------------------------------- #
# Step 3: statistics
# --------------------------------------------------------------------------- #
def production_statistic(G):
    """weighted_between and spearman as process_cell writes them, for K vectors.

    Undefined (nan) when any vector is degenerate, as in production."""
    if ST.degenerate_clients(list(G)):
        return {"weighted": float("nan"), "spearman": float("nan")}
    return {"weighted": SI.weighted_between_within(G[:, None, :])["weighted_between_mean"],
            "spearman": float(np.mean([SI.spearman(a, b) for a, b in itertools.combinations(G, 2)]))}


def permutation_p(R, K, B, n_perm=N_PERM, seed=PERM_SEED):
    """One-sided Monte Carlo test that client labels are exchangeable.

    R: correlations of K*B vectors ordered by client. Statistic: mean(within-client pairs)
    - mean(cross-client pairs, any two draws). Returns (observed, p)."""
    N = K * B
    R = R.copy()
    np.fill_diagonal(R, 0.0)
    lab = np.repeat(np.arange(K), B)
    total, nw = R.sum() / 2, K * B * (B - 1) / 2
    nb = N * (N - 1) / 2 - nw

    def stat(order):
        P = R[np.ix_(order, order)].reshape(K, B, K, B)
        w = sum(P[k, :, k, :].sum() for k in range(K)) / 2
        return w / nw - (total - w) / nb
    obs = stat(np.arange(N))
    rng = np.random.default_rng(seed)
    hits = sum(stat(rng.permutation(N)) >= obs - 1e-12 for _ in range(n_perm))
    assert len(lab) == N
    return float(obs), (1 + int(hits)) / (n_perm + 1)


def quart(x):
    return [float(v) for v in np.quantile(x, [0.5, 0.25, 0.75])]


def cell_stats(V, rec):
    """V: {client: B x M}. Every Step 3 number for one cell at one pool size."""
    clients = sorted(V)
    B = len(V[clients[0]])
    allv = np.concatenate([V[c] for c in clients])
    out = {"clients": len(clients), "B": B,
           "zeros_median": float(np.median((allv == 0).sum(1))), "n_features": allv.shape[1]}
    n_deg = sum(ST.is_degenerate(v) for v in allv)
    if n_deg:
        return {**out, "status": "undefined", "note": f"{n_deg} degenerate vectors"}
    out["status"] = "ok"
    w = np.abs(allv).mean(0)  # one weight vector per cell: unchanged by relabelling clients
    N = len(allv)
    for tag, f in (("w", lambda a, b: SI.weighted_spearman(a, b, w)), ("s", SI.spearman)):
        R = np.eye(N)
        for i, j in itertools.combinations(range(N), 2):
            R[i, j] = R[j, i] = f(allv[i], allv[j])
        if not np.isfinite(R).all():
            return {**out, "status": "undefined", "note": "undefined pairwise correlation"}
        iu = np.triu_indices(B, 1)
        per = [R[k * B:(k + 1) * B, k * B:(k + 1) * B][iu] for k in range(len(clients))]
        wi = np.concatenate(per)
        out[f"{tag}_within_median"], out[f"{tag}_within_q25"], out[f"{tag}_within_q75"] = quart(wi)
        out[f"{tag}_within_per_client"] = " ".join(f"c{c}:{np.median(p):.4f}"
                                                   for c, p in zip(clients, per))
        if len(clients) < 2:
            continue
        be = [R[i * B + b, j * B + b] for b in range(B)
              for i, j in itertools.combinations(range(len(clients)), 2)]
        out[f"{tag}_between_median"], out[f"{tag}_between_q25"], out[f"{tag}_between_q75"] = quart(be)
        out[f"{tag}_gap"] = out[f"{tag}_within_median"] - out[f"{tag}_between_median"]
        out[f"{tag}_perm_stat"], out[f"{tag}_perm_p"] = permutation_p(R, len(clients), B)
    if len(clients) > 1:
        out["perm_min_p"] = 1 / (N_PERM + 1)
        per = [production_statistic(np.array([V[c][b] for c in clients])) for b in range(B)]
        for k, rk in (("weighted", "weighted_between"), ("spearman", "between_mean")):
            x = np.array([p[k] for p in per])
            out[f"prod_{k}_recorded"] = rec[rk]
            out[f"prod_{k}_draws_median"] = float(np.median(x))
            out[f"prod_{k}_draws_p5"], out[f"prod_{k}_draws_p95"] = map(float, np.quantile(x, [.05, .95]))
            out[f"prod_{k}_draws_min"], out[f"prod_{k}_draws_max"] = float(x.min()), float(x.max())
            if B >= 20:
                out[f"prod_{k}_percentile"] = 100 * float(np.mean(x <= rec[rk]))
        out["per_draw_weighted"] = " ".join(repr(p["weighted"]) for p in per)
    return out


def load_parts(cell, out):
    d = out / "parts" / cell_key(cell)
    return [json.loads(p.read_text()) for p in sorted(d.glob("*.json"))] if d.is_dir() else []


# --------------------------------------------------------------------------- #
# Step 4: outputs
# --------------------------------------------------------------------------- #
def fmt(x, nd=3):
    return "–" if x is None or (isinstance(x, float) and x != x) else (
        f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def md_table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
                     + ["| " + " | ".join(str(v) for v in r) + " |" for r in rows])


def cmd_report(args, out):
    import pandas as pd
    gates = json.loads((out / "gate.json").read_text())
    info = json.loads((out / "run_info.json").read_text())
    pp = out / "kernel_plan.json"
    plan = json.loads(pp.read_text()) if pp.is_file() else {"B": 5, "sizes": list(SIZES), "cut": ""}
    cells = [c for c in CELLS if c["id"] in info["cells"]]
    vec, summ, parts = [], [], {}
    for cell in cells:
        g = gates.get(cell["id"])
        if g is None:
            raise SystemExit(f"{cell['id']} has no gate result: the run is incomplete")
        if g["status"] != "pass":
            continue
        kern = cell["model"] in KERNEL
        want = jobs(cell, g["pool_rows"], plan["B"] if kern else cell["B"],
                    plan["sizes"] if kern else SIZES)
        got = {(p["pool_size"], p["client"], p["draw"]): p for p in load_parts(cell, out)}
        if set(want) - set(got):
            raise SystemExit(f"{cell['id']}: {len(set(want) - set(got))} of {len(want)} draws missing "
                             f"under {out / 'parts' / cell_key(cell)}")
        parts[cell["id"]] = got = {k: got[k] for k in want}
        vec += [{k: p[k] for k in ("cell", "client", "draw", "pool_size", "rows_used", "bg_seed")}
                | {"feature": f, "mean_abs_phi": v}
                for p in got.values() for f, v in zip(p["features"], p["phi"])]
        rec = recorded(cell)[2]
        for n in sorted({k[0] for k in got}):
            V = {c: np.array([got[k]["phi"] for k in sorted(got) if k[:2] == (n, c)])
                 for c in sorted({k[1] for k in got if k[0] == n})}
            summ.append({"cell": cell["id"], "model": cell["model"], "dataset": cell["dataset"],
                         "condition": cell["condition"], "arm": cell["arm"], "seed": cell["seed"],
                         "pool_size": n, "capped_clients": " ".join(
                             f"c{c}:{len_}" for c, len_ in enumerate(g["pool_rows"])
                             if c in V and len_ < n),
                         **cell_stats(V, rec)})
            print(f"  {cell['id']} n={n}: {summ[-1]['status']}", flush=True)
    if not summ:
        raise SystemExit("no cell passed the gate: nothing to report")
    S = pd.DataFrame(summ)
    by = {(r["cell"], r["pool_size"]): r for r in summ}
    contrast = contrasts(cells, by)
    S.to_csv(out / "summary.csv", index=False)
    pd.DataFrame(contrast).to_csv(out / "contrasts.csv", index=False)
    pd.DataFrame(vec).to_parquet(out / "vectors.parquet", index=False)
    write_atomic(out / "REPORT.md", report_text(out, info, gates, plan, cells, summ, by, contrast, parts))
    print(f"wrote {out}/vectors.parquet, summary.csv, contrasts.csv, REPORT.md")
    return 0


def contrasts(cells, by):
    rows = []
    ids = {c["id"]: c for c in cells}
    for m, d in [("gbm", "creditcard"), *[(m, "paysim") for m in KERNEL]]:
        a, b = f"{d}/{m}/iid/none/seed42", f"{d}/{m}/dirichlet/none/seed42"
        if a not in ids or b not in ids:
            continue
        for n in SIZES:
            x, y = by.get((a, n)), by.get((b, n))
            if not x or not y or "per_draw_weighted" not in x or "per_draw_weighted" not in y:
                continue
            xi, yi = (np.array([float(v) for v in r["per_draw_weighted"].split()]) for r in (x, y))
            delta = y["prod_weighted_recorded"] - x["prod_weighted_recorded"]
            diff = yi[None, :] - xi[:, None]
            rows.append({"model": m, "dataset": d, "tier": "exact" if ids[a]["exact"] else "main",
                         "pool_size": n, "recorded_iid": x["prod_weighted_recorded"],
                         "recorded_dirichlet": y["prod_weighted_recorded"], "recorded_delta": delta,
                         "iid_p5": x["prod_weighted_draws_p5"], "iid_p95": x["prod_weighted_draws_p95"],
                         "iid_min": xi.min(), "iid_max": xi.max(),
                         "dirichlet_p5": y["prod_weighted_draws_p5"],
                         "dirichlet_p95": y["prod_weighted_draws_p95"],
                         "dirichlet_min": yi.min(), "dirichlet_max": yi.max(),
                         "delta_draws_median": float(np.median(diff)), "pairs": diff.size,
                         "same_direction": float(np.mean(np.sign(diff) == np.sign(delta)))})
    return rows


def phase_b(gates, parts):
    """Seconds for ONE background redraw of every federated cell of every seed."""
    sec = {}
    for cid, got in parts.items():
        d, m, *_ = cid.split("/")
        for (n, *_r), p in got.items():
            sec.setdefault((d, m, n), []).append(p["seconds"])
    sec = {k: float(np.median(v)) for k, v in sec.items()}
    rows, missing = {}, set()
    with open(seed_root(42) / "shap_v2" / "shap_summary_v2.csv", newline="") as f:
        for r in csv.DictReader(f):
            if r["condition"] == "centralized" or r["bg"] != "local":
                continue
            kern = r["model"] in KERNEL
            # the sampled PaySim tier is costed from the exact tier (500 vs 510 coalitions)
            for n in SIZES:
                s = sec.get((r["dataset"], r["model"], 100 if kern else n))
                if s is None:
                    missing.add(f"{r['dataset']}/{r['model']}")
                    continue
                rows.setdefault((r["model"], n), []).append(s * int(r["n_clients"]))
    return {k: (len(v) * N_SEEDS, sum(v) * N_SEEDS / 3600) for k, v in rows.items()}, sorted(missing)


def report_text(out, info, gates, plan, cells, summ, by, contrast, parts):
    L = ["# RQ3 background-redraw null: Phase A pilot", "",
         f"Host `{info['host']}`, shap {info['shap']}, git `{info['git_head'][:7]}` (script sha256 "
         f"`{info['script_sha256'][:16]}`), started {info['started']}. Models: `{info['models_root']}`.",
         "Weighted = production's magnitude-weighted Spearman; numbers are at the recorded log-odds/"
         "margin scale. `creditcard` is ULB.", "", "## 1. How each explainer builds its background", "",
         "- **Rows.** `client_backgrounds` (`experiments/shap_analysis.py`) draws 100 rows without "
         "replacement from each client's local training partition. In the SMOTE arm the partition is "
         "oversampled first (`sampling_strategy=0.01`, `k_neighbors=5`); if SMOTE raises, the raw rows "
         "are used. One generator, `default_rng(seed + 1)`, serves the five clients in order.",
         "- **LinearSHAP (LR, SVM):** the 100 raw rows. Only their column means enter the result.",
         "- **TreeSHAP (GBM):** the 100 raw rows, interventional, raw margin.",
         "- **KernelSHAP (FFD, `bert_fraud`, FedXGBllr):** the 100 rows reduced to 10 k-means centroids "
         "(`random_state=0`), each feature snapped to the nearest observed value, weighted by cluster "
         "size. `l1_reg=False`, 500 coalitions; the PaySim exact tier groups the `type` columns and "
         "enumerates all 510.",
         "- **The explained rows** are 500 central-test rows, the same for every client, drawn at the "
         "test set's fraud rate (at least one fraud).",
         "- **shap 0.49.1 caps raw arrays at 100 rows.** Tree and Linear explainers subsample a larger "
         "array to 100 without a warning. The 300 and 1,000 sizes here pass an `Independent` masker "
         "that keeps every row; at 100 rows the call is production's.",
         "- **Background seeds here:** first 8 bytes of sha256(`rq3_bg_null|<cell>|c<client>|b<draw>`), "
         "mod 2^63. Kernel cells use coalition seed 11 only.", "", "## 2. Reproduction gate", "",
         "The recorded vectors are rounded to 6 significant digits, so `beyond rounding` is the "
         "difference left after allowing for that. Deterministic and exact cells must match every "
         "recorded digit; sampled kernel cells must be within 1e-6 beyond rounding. Kernel cells were "
         "gated on coalition seed 11.", "",
         md_table(["cell", "result", "max abs Δφ", "beyond rounding", "reason"],
                  [[c["id"], gates[c["id"]]["status"],
                    f"{gates[c['id']]['max_abs_delta']:.2g}" if "max_abs_delta" in gates[c["id"]] else "–",
                    f"{gates[c['id']]['max_delta_beyond_rounding']:.2g}"
                    if "max_delta_beyond_rounding" in gates[c["id"]] else "–",
                    gates[c["id"]]["why"]] for c in cells]), "",
         "## 3. Pool size 100", "",
         "Within: all pairs of one client's draws. Between: the 10 client pairs within each draw index. "
         "Both use one weight vector per cell (mean importance over all its draws). p: one-sided "
         f"permutation of client labels, {N_PERM:,} permutations, statistic mean(within) − mean(all "
         f"cross-client pairs), smallest possible p {1 / (N_PERM + 1):.1e}.", "",
         md_table(["cell", "B", "within median (IQR)", "between median (IQR)", "gap", "p",
                   "unweighted within / between / p", "features exactly 0"],
                  [[r["cell"], r["B"]] + (
                      [f"{fmt(r['w_within_median'])} ({fmt(r['w_within_q25'])}–{fmt(r['w_within_q75'])})",
                       f"{fmt(r['w_between_median'])} ({fmt(r['w_between_q25'])}–{fmt(r['w_between_q75'])})",
                       fmt(r["w_gap"]), f"{r['w_perm_p']:.4f}",
                       f"{fmt(r['s_within_median'])} / {fmt(r['s_between_median'])} / {r['s_perm_p']:.4f}"]
                      if r["status"] == "ok" else ["undefined"] + [r["note"]] + ["–"] * 3)
                   + [f"{r['zeros_median']:g} of {r['n_features']}"]
                   for r in summ if r["pool_size"] == 100]), "",
         "Per-client within medians:", "",
         *[f"- {r['cell']}: {r['w_within_per_client']}" for r in summ
           if r["pool_size"] == 100 and r["status"] == "ok"], "",
         "## 4. Size sweep: within-client weighted median", "",
         "Kernel cells: the client with the most rows only, at every size in this table. The last two "
         "columns give the smallest tested size reaching each value.", ""]
    rows = []
    for c in cells:
        if gates[c["id"]]["status"] != "pass":
            continue
        kern, med = c["model"] in KERNEL, {}
        big = int(np.argmax(gates[c["id"]]["pool_rows"]))
        for n in SIZES:
            r = by.get((c["id"], n))
            if r and r["status"] == "ok":
                per = dict(x.split(":") for x in r["w_within_per_client"].split())
                med[n] = float(per[f"c{big}"]) if kern else r["w_within_median"]
        capped = {r["capped_clients"] for r in summ if r["cell"] == c["id"]} - {""}
        rows.append([c["id"] + (f" (c{big})" if kern else "")] + [fmt(med.get(n)) for n in SIZES]
                    + [next((str(n) for n in SIZES if med.get(n, -1) >= t), "none") for t in THRESHOLDS]
                    + ["; ".join(sorted(capped)) or "none"])
    L += [md_table(["cell", *map(str, SIZES), "≥ 0.95", "≥ 0.99", "clients smaller than the pool (rows)"],
                   rows), "", "## 5. Where the recorded value falls among redraws (B = 20, pool 100)", "",
          "The between-client statistic computed as `shap_summary_v2.csv` does, once per draw. "
          "Percentile: share of the 20 values at or below the recorded one.", "",
          md_table(["cell", "recorded", "redraw median", "5–95%", "min–max", "percentile",
                    "unweighted recorded / percentile"],
                   [[r["cell"], fmt(r["prod_weighted_recorded"]), fmt(r["prod_weighted_draws_median"]),
                     f"{fmt(r['prod_weighted_draws_p5'])}–{fmt(r['prod_weighted_draws_p95'])}",
                     f"{fmt(r['prod_weighted_draws_min'])}–{fmt(r['prod_weighted_draws_max'])}",
                     f"{r['prod_weighted_percentile']:.0f}",
                     f"{fmt(r['prod_spearman_recorded'])} / {r['prod_spearman_percentile']:.0f}"]
                    for r in summ if r["pool_size"] == 100 and "prod_weighted_percentile" in r]),
          "", "## 6. IID vs Dirichlet", "",
          "Δ = Dirichlet − IID. Same direction: share of all (IID draw, Dirichlet draw) pairs whose Δ "
          "has the recorded sign. Recorded values always come from 100-row backgrounds.", "",
          md_table(["cell pair", "tier", "pool", "recorded IID → Dirichlet", "recorded Δ",
                    "IID 5–95% (min–max)", "Dirichlet 5–95% (min–max)", "median Δ over pairs",
                    "same direction"],
                   [[f"{r['dataset']}/{r['model']}", r["tier"], r["pool_size"],
                     f"{r['recorded_iid']:.3f} → {r['recorded_dirichlet']:.3f}", f"{r['recorded_delta']:+.3f}",
                     *[f"{r[k + '_p5']:.3f}–{r[k + '_p95']:.3f} ({r[k + '_min']:.3f}–{r[k + '_max']:.3f})"
                       for k in ("iid", "dirichlet")], f"{r['delta_draws_median']:+.3f}",
                     f"{100 * r['same_direction']:.0f}% of {r['pairs']}"] for r in contrast])
          if contrast else "No pair has both conditions measured.",
          "", "## 7. Background-noise-limited at 100 rows", "",
          "Two separate readings of the section 3 numbers: whether clients can be told apart from "
          "redraws of one client (weighted p < 0.05, unadjusted), and whether one client agrees with "
          "itself at 0.95 or more.", "",
          md_table(["cell", "clients distinguishable (p < 0.05)", "within median ≥ 0.95"],
                   [[r["cell"], "yes" if r["w_perm_p"] < .05 else "no",
                     "yes" if r["w_within_median"] >= .95 else "no"]
                    for r in summ if r["pool_size"] == 100 and r["status"] == "ok"]), ""]
    draw_h = {k: sum(p["seconds"] for cid, g in parts.items() for p in g.values()
                     if (cid.split("/")[1] in KERNEL) == k) / 3600 for k in (True, False)}
    gate_h = sum(g.get("gate_seconds", 0) for g in gates.values()) / 3600
    est, missing = phase_b(gates, parts)
    L += ["## 8. Runtime", "",
          f"Explainer time: gate {gate_h:.2f} h, kernel draws {draw_h[True]:.2f} h, GBM/LR/SVM draws "
          f"{draw_h[False]:.2f} h. Kernel plan: B = {plan['B']}, sizes {plan['sizes']}, estimated "
          f"{fmt(plan.get('estimated_h'), 1)} h before launch. Cut: {plan['cut'] or 'nothing'}.", "",
          "Phase B estimate: hours for **one** redraw of every federated main-arm and exact-tier cell of "
          f"all {N_SEEDS} seeds (seed 42's cell list x {N_SEEDS}), one coalition seed, at this pilot's "
          "speed; GBM time varies with each seed's tree count. Multiply by the "
          "number of redraws. Kernel time does not depend on the pool size, because the centroid "
          "count is fixed.", "",
          md_table(["model", "cells", *[f"{n} rows" for n in SIZES]],
                   [[m, next(v[0] for k, v in est.items() if k[0] == m),
                     *[f"{est[(m, n)][1]:.2f} h" if (m, n) in est else "–" for n in SIZES]]
                    for m in dict.fromkeys(k[0] for k in est)]),
          "", ("Not costed, because the pilot did not time them: " + ", ".join(missing) + "."
               if missing else "Every dataset and model was timed."), "",
          "Phase B has not been started.", "", "## 9. Freeze check", "", "<!-- FREEZE -->", ""]
    return "\n".join(L)


def cmd_hash(args, out):
    p = out / "sha256_before.json"
    if args.cmd == "hash-before":
        if p.exists():
            raise SystemExit(f"{p} exists; a second baseline would hide a change")
        h = shap_hashes()
        write_atomic(p, json.dumps(h, indent=0))
        print(f"{len(h)} files hashed -> {p}")
        return 0
    before, now = json.loads(p.read_text()), shap_hashes()
    diff = sorted(k for k in before.keys() | now.keys() if before.get(k) != now.get(k))
    frozen = ["results/clean_summary.csv", "results/sweep", "results/logs", "results/models",
              "results/shap_v2"]
    gd = subprocess.run(["git", "diff", "--stat", "HEAD", "--", *frozen], cwd=PROJECT_ROOT, text=True,
                        capture_output=True, check=True).stdout.strip()
    txt = (f"- sha256 under `results/seeds/*/shap_v2/`: {len(now)} files, "
           + (f"**{len(diff)} changed**: {', '.join(diff[:10])}" if diff else "0 changed") + ".\n"
           + "- `git diff --stat` on the frozen paths: " + (f"\n\n```\n{gd}\n```" if gd else "clean") + ".")
    print(txt)
    rep = out / "REPORT.md"
    if rep.is_file():
        write_atomic(rep, rep.read_text().split("## 9. Freeze check")[0]
                     + "## 9. Freeze check\n\n" + txt + "\n")
    return 1 if diff or gd else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["hash-before", "run", "report", "hash-after"])
    ap.add_argument("--out", default=str(PROJECT_ROOT / "results" / "rq3_bg_null"))
    ap.add_argument("--models-root", default=str(PROJECT_ROOT / "results/seeds/seed{seed}/models"))
    ap.add_argument("--cells", default="", help="comma-separated substrings of cell ids")
    ap.add_argument("--retry-dropped", action="store_true")
    args = ap.parse_args(argv)
    out = Path(args.out).resolve()
    assert_writable(out)
    if (PROJECT_ROOT / "results" / "seeds") in out.parents:
        raise SystemExit("--out may not be inside results/seeds/")
    out.mkdir(parents=True, exist_ok=True)
    return {"run": cmd_run, "report": cmd_report}.get(args.cmd, cmd_hash)(args, out)


if __name__ == "__main__":
    raise SystemExit(main())
