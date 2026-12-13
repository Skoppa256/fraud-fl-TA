"""Proof that no reported v2 SVM run lost a client: replay all 110 without Ray.

    python -m v2.experiments.svm_v2_replay [--workers 8]

Flower aggregates whatever clients return, so a run that lost one still exits 0
(docs/seeds-findings.md, 2026-12-08). The "received 5 results and 0 failures" line
is the usual check, but the first ``full`` run overwrote part of its run logs
(v2/PLAN-svm.md, Run log). Here every final run (110 = 11 cells x 10 seeds) is
recomputed in-process with the same client class, strategy and config. All five
clients are fitted in every round, so a lost client anywhere would change the
weights. Each round's float32 global weights must equal the run's trace exactly.

Run it on the machine that made the runs (the VM). Reads the cache and the traces;
writes only ``v2/results/svm/svm_v2_replay.csv``. Exit 1 on any difference.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import io
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "2")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from v2.experiments.run_svm_v2 import (  # noqa: E402
    ALL_SEEDS, ALPHA, NUM_CLIENTS, SAMPLING_STRATEGY, SELECTION, TUNING_SEED, Run, grid_dir, read_rows,
)
from v2.experiments.v2_paths import SVM_RESULTS, assert_under_v2, require_cache  # noqa: E402

OUT = SVM_RESULTS / "svm_v2_replay.csv"


def final_runs() -> list:
    out = []
    for r in read_rows(SELECTION):
        e, d = float(r["eta0"]), float(r["decay"])
        for s in ALL_SEEDS:
            mode_dir = grid_dir(e, d) if s == TUNING_SEED else "B_main"
            out.append(Run("replay", mode_dir, r["dataset"], r["condition"], r["arm"], s, "bcd", e, d))
    return out


def replay(run: Run) -> dict:
    import numpy as np
    from flwr.common import Code, FitRes, Status, ndarrays_to_parameters, parameters_to_ndarrays
    from experiments import data_cache
    from preprocessing.oversampling import apply_oversampling_to_all_clients
    from v2.experiments.svm_fix_diagnostics import load_trace
    from v2.models.fedavg_svm_v2.client import FraudFLClient
    from v2.models.fedavg_svm_v2.run import _load_base_cfg
    from v2.models.fedavg_svm_v2.strategy import get_strategy

    class Proxy:  # in_client_order only reads .cid
        def __init__(self, cid):
            self.cid = str(cid)

    t0 = time.time()
    cfg = _load_base_cfg()
    cfg["num_clients"] = NUM_CLIENTS
    cfg.setdefault("v2", {}).update(optimizer="bcd", eta0=run.eta0, decay=run.decay, select="last")
    alpha = ALPHA if run.condition == "noniid" else None
    require_cache(run.dataset, run.seed, run.condition, alpha)
    with contextlib.redirect_stdout(io.StringIO()):
        clients, _ = data_cache.get_partition_clients(run.dataset, run.seed, run.scheme, alpha, NUM_CLIENTS)
        clients = apply_oversampling_to_all_clients(
            clients, method=run.oversampling, k_neighbors=int(cfg.get("smote_k_neighbors", 5)),
            sampling_strategy=SAMPLING_STRATEGY, base_seed=run.seed)
        strat = get_strategy(cfg, n_features=int(clients[0]["x"].shape[1]), server_eval_fn=lambda *a: None)
        # as in the simulation: a new client object for every fit call
        glob = parameters_to_ndarrays(strat.initial_parameters)
        hist = []
        for rnd in range(1, int(cfg["num_rounds"]) + 1):
            res = []
            for c in range(NUM_CLIENTS):
                p, n, m = FraudFLClient(clients[c], cfg, run.seed).fit(
                    [a.copy() for a in glob], {"local_epochs": int(cfg["local_epochs"]), "round": rnd})
                res.append((Proxy(c), FitRes(Status(Code.OK, ""), ndarrays_to_parameters(p), n, m)))
            glob = parameters_to_ndarrays(strat.aggregate_fit(rnd, res, [])[0])
            coef, icpt = glob
            hist.append(np.concatenate([icpt.reshape(-1), coef.reshape(-1)]).astype(np.float64))
    got, ref = np.array(hist), load_trace(run.trace)
    same = got.shape == ref.shape and bool((got == ref).all())
    diff = float(np.abs(got - ref).max()) if got.shape == ref.shape else float("nan")
    return {"dataset": run.dataset, "condition": run.condition, "arm": run.arm, "seed": run.seed,
            "rounds": len(hist), "identical": same, "max_abs_diff": diff,
            "seconds": round(time.time() - t0, 1)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None, help="first N runs only (no file written)")
    a = ap.parse_args(argv)
    runs = final_runs()
    if len(runs) != 110:
        raise RuntimeError(f"expected 110 final runs, found {len(runs)}")
    runs = runs[: a.limit]
    rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        fut = {ex.submit(replay, r): r for r in runs}
        for f in as_completed(fut):
            r = f.result()
            rows.append(r)
            print(f"[{len(rows)}/{len(runs)}] {r}", flush=True)
    bad = [r for r in rows if not r["identical"]]
    if a.limit is None:
        assert_under_v2(OUT)
        rows.sort(key=lambda r: (r["dataset"], r["condition"], r["arm"], r["seed"]))
        with open(OUT, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    print(f"=== replay: {len(rows) - len(bad)} identical, {len(bad)} different")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
