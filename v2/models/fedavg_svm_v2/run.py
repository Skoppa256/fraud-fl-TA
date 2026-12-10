"""End-to-end entry point for the FedAvg-SVM pipeline.

CLI examples
------------
    python -m models.fedavg_svm.run --scheme iid --num_rounds 50
    python -m models.fedavg_svm.run --scheme dirichlet --alpha 0.5 --oversampling smote
    python -m models.fedavg_svm.run --scheme iid --num_rounds 50 --oversampling adasyn
    python -m models.fedavg_svm.run --scheme iid --num_rounds 50 --oversampling none

v2 (v2/PLAN-svm.md)
-------------------
Launched by ``v2/experiments/run_svm_v2.py``. A by-hand run must set
``SWEEP_RESULTS_ROOT`` to an absolute path under ``v2/results/``; anything else
is refused before data is loaded, and so is a run whose cache entries are
missing (v2 never builds the cache). Outputs, all under that root:

* ``logs/<ds>/svm_v2/<run>.csv`` and ``_rounds.csv`` — the v1 schema (primary
  = last round), written by the unchanged ``write_fl_results``;
* ``models/<ds>/<run>/model.joblib`` (last round) + ``model_best.joblib``;
* ``v2/<ds>/<run>_v2.csv`` — one sidecar row with ``version="v2"``, the
  optimiser settings, both the last- and best-round test metrics, and the
  ``git_head`` the run came from (plus whether v2/ was clean at it). It is
  written last, so it doubles as the completion marker;
* ``v2/<ds>/<run>_trace.csv`` — the global (intercept, coef) of every fit round.

The sidecar and trace sit outside ``logs/`` so ``experiments.verify_hashes``,
which reads every non-rounds CSV under ``logs/``, sees only v1-schema rows.
"""

from __future__ import annotations

import argparse
import csv
import os
import time
from pathlib import Path
from typing import Any, Dict

import flwr as fl
import numpy as np
import yaml

from evaluation.results_paths import RESULTS_ROOT_ENV, results_root
from evaluation.results_writer import build_run_name, write_fl_results
from experiments import resources
from experiments.determinism import seed_everything
from experiments import data_cache
from evaluation.metrics import baseline_auprc
from evaluation import model_persistence
from experiments.sweep_preflight import detect_gpus
from preprocessing.loader import DATASETS, load_dataset
from preprocessing.oversampling import apply_oversampling_to_all_clients, VALID_METHODS
from partitioning.dirichlet import get_partition

from v2.experiments.v2_paths import assert_under_v2, git_provenance, require_cache

from .client import OPTIMIZERS, build_client_fn, optimizer_of
from .server import make_server_eval_fn
from .strategy import get_strategy


# Output name: every file name differs from v1's ("svm_v2_..." vs "svm_...").
MODEL_NAME: str = "svm_v2"
# Resource class in experiments/sweep_resources.yaml: the same CPU budget as v1.
RESOURCE_CLASS: str = "svm"
VERSION: str = "v2"

SIDECAR_COLUMNS = (
    "version", "run_name", "dataset", "scheme", "alpha", "oversampling",
    "random_seed", "optimizer", "eta0", "decay", "select", "num_rounds",
    "data_hash", "partition_hash",
    "best_round", "val_auprc_best", "val_auprc_last",
    "test_auprc_last", "test_f1_last", "test_precision_last", "test_recall_last",
    "test_recall_at_fpr_last", "threshold_last",
    "test_auprc_best", "test_f1_best", "test_precision_best", "test_recall_best",
    "test_recall_at_fpr_best", "threshold_best",
    "mean_client_fit_seconds", "duration_seconds", "timestamp",
    "git_head", "v2_code_clean",
)


def _str2bool(v) -> bool:
    if isinstance(v, bool):
        return v
    s = v.lower()
    if s in ("yes", "true", "t", "y", "1"):
        return True
    if s in ("no", "false", "f", "n", "0"):
        return False
    raise argparse.ArgumentTypeError(f"boolean expected, got {v!r}")


def _parse_sampling_strategy(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return s


def _load_base_cfg() -> Dict[str, Any]:
    path = os.path.join(os.path.dirname(__file__), "conf", "base.yaml")
    with open(path) as f:
        return yaml.safe_load(f)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=f"FL run for {MODEL_NAME}")
    p.add_argument("--dataset", choices=list(DATASETS), default=None)
    p.add_argument("--scheme", choices=["iid", "dirichlet"], default=None)
    p.add_argument("--alpha", type=float, default=None)
    p.add_argument("--num_rounds", type=int, default=None)
    p.add_argument("--num_clients", type=int, default=None)
    p.add_argument("--local_epochs", type=int, default=None)
    p.add_argument(
        "--oversampling",
        choices=list(VALID_METHODS),
        default=None,
        help="Local oversampling method applied per-client (smote | adasyn | none).",
    )
    p.add_argument(
        "--sampling_strategy",
        type=_parse_sampling_strategy,
        default=None,
        help=(
            "Per-client imblearn sampling_strategy. 'auto' = 1:1 fraud:non-fraud. "
            "A float sets the post-resample minority/majority ratio "
            "(e.g. 0.01 for 1:100 fraud:non-fraud)."
        ),
    )
    p.add_argument("--random_seed", type=int, default=None)
    p.add_argument("--use_wandb", type=_str2bool, default=None)
    p.add_argument("--wandb_project", type=str, default=None)
    # v2
    p.add_argument("--optimizer", choices=list(OPTIMIZERS), default=None)
    p.add_argument("--eta0", type=float, default=None)
    p.add_argument("--decay", type=float, default=None)
    p.add_argument("--select", choices=["last", "best"], default=None)
    return p.parse_args()


_V2_KEYS = ("optimizer", "eta0", "decay", "select")


def _apply_cli_overrides(cfg: dict, args: argparse.Namespace) -> dict:
    for k, v in vars(args).items():
        if v is None:
            continue
        if k in ("scheme", "alpha"):
            cfg["partition"][k] = v
        elif k in _V2_KEYS:
            cfg.setdefault("v2", {})[k] = v
        else:
            cfg[k] = v
    return cfg


def _v2_preflight(cfg: dict) -> None:
    """Refuse a run that could write outside v2/ or would need a cache build."""
    if not os.environ.get(RESULTS_ROOT_ENV, "").strip():
        raise RuntimeError(
            f"{RESULTS_ROOT_ENV} is not set; a v2 run must name a tree under v2/results/ "
            "(launch through v2/experiments/run_svm_v2.py)"
        )
    assert_under_v2(results_root())
    mode = optimizer_of(cfg)
    v2 = cfg.get("v2") or {}
    if mode == "bcd" and (v2.get("eta0") is None or v2.get("decay") is None):
        raise ValueError("optimizer 'bcd' needs --eta0 and --decay")
    if mode != "bcd" and (v2.get("eta0") is not None or v2.get("decay") is not None):
        raise ValueError(f"--eta0/--decay apply only to optimizer 'bcd', not {mode!r}")
    scheme = cfg["partition"]["scheme"]
    condition = "iid" if scheme == "iid" else "noniid"
    require_cache(
        str(cfg.get("dataset", "paysim")).lower(), int(cfg["random_seed"]), condition,
        cfg["partition"]["alpha"], int(cfg["num_clients"]),
    )


def _write_csv_row(path: Path, columns, row: Dict[str, Any]) -> None:
    path = assert_under_v2(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(columns))
        w.writeheader()
        w.writerow(row)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _write_trace(path: Path, trace) -> None:
    """One row per fit round: round, intercept, coef_0..coef_{d-1} (float32 as sent)."""
    path = assert_under_v2(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    d = int(np.asarray(trace[0][1]).reshape(-1).shape[0])
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["round", "intercept"] + [f"coef_{j}" for j in range(d)])
        for rnd, coef, intercept in trace:
            w.writerow(
                [int(rnd), repr(float(np.asarray(intercept).reshape(-1)[0]))]
                + [repr(float(c)) for c in np.asarray(coef).reshape(-1)]
            )
    os.replace(tmp, path)


def run(cfg: dict):
    """Run the FedAvg-SVM pipeline end-to-end. Returns ``(history, state)``."""
    _v2_preflight(cfg)
    t_start = time.time()
    seed = int(cfg["random_seed"])
    seed_everything(seed)
    dataset = str(cfg.get("dataset", "paysim")).lower()
    scheme = cfg["partition"]["scheme"]
    alpha = cfg["partition"]["alpha"]
    oversampling = str(cfg.get("oversampling", "smote")).lower()
    num_clients = int(cfg["num_clients"])
    num_rounds = int(cfg["num_rounds"])

    print(
        f"[run] === {MODEL_NAME} | dataset={dataset} scheme={scheme} alpha={alpha} "
        f"K={num_clients} R={num_rounds} oversampling={oversampling} "
        f"seed={seed} ==="
    )

    data, data_hash = data_cache.get_preprocessed(dataset, seed)  # cache-consumed; fail loudly if absent
    x_train, y_train = data["x_train"], data["y_train"]
    x_val, y_val = data["x_val"], data["y_val"]
    x_test, y_test = data["x_test"], data["y_test"]
    # Initial global coef shape is derived from the data at runtime so the
    # strategy/clients agree on the feature dimension for any dataset.
    n_features = int(x_train.shape[1])

    clients, partition_hash = data_cache.get_partition_clients(
        dataset, seed, scheme, alpha, num_clients
    )
    n_below_floor = sum(1 for c in clients if int(c["n_fraud"]) < 6)

    clients = apply_oversampling_to_all_clients(
        clients,
        method=oversampling,
        k_neighbors=int(cfg.get("smote_k_neighbors", 5)),
        sampling_strategy=cfg.get("sampling_strategy", "auto"),
        base_seed=seed,
    )

    run_name = build_run_name(MODEL_NAME, scheme, alpha, oversampling, seed)
    wandb_run = None
    if bool(cfg.get("use_wandb", False)):
        import wandb

        wandb_run = wandb.init(
            project=cfg.get("wandb_project", "fraud-fl-TA"),
            name=run_name,
            config=cfg,
        )

    server_eval_fn, eval_state = make_server_eval_fn(
        cfg=cfg,
        x_val=x_val,
        y_val=y_val,
        x_test=x_test,
        y_test=y_test,
        wandb_run=wandb_run,
    )

    strategy = get_strategy(cfg, n_features=n_features, server_eval_fn=server_eval_fn)
    client_fn = build_client_fn(clients, cfg, seed=seed)

    # Resource allocation from the central config (experiments/sweep_resources.yaml)
    # — the single source of truth. SVM is CPU-only, so gpu_available is
    # irrelevant (config pins num_gpus=0); pass False to make that explicit.
    _res = resources.for_model(RESOURCE_CLASS, gpu_available=False)
    resources.pin_threads()
    client_resources = {"num_cpus": _res["num_cpus"], "num_gpus": _res["num_gpus"]}
    print(
        f"[run] FL starting: {num_rounds} rounds, {num_clients} clients "
        f"(client_resources={client_resources})"
    )
    history = fl.simulation.start_simulation(
        client_fn=client_fn,
        num_clients=num_clients,
        config=fl.server.ServerConfig(num_rounds=num_rounds),
        strategy=strategy,
        client_resources=client_resources,
        ray_init_args={
            "num_gpus": detect_gpus()[0],
            "object_store_memory": resources.object_store_memory(),
        },
    )

    print(
        f"[run] best val_auprc: {eval_state['best_val_auprc']:.4f} "
        f"at round {eval_state['best_round']}"
    )
    if eval_state.get("final_test"):
        ft = eval_state["final_test"]
        print(
            f"[run] final test: auprc={ft['test_auprc']:.4f} | "
            f"f1={ft['test_f1']:.4f} | precision={ft['test_precision']:.4f} | "
            f"recall={ft['test_recall']:.4f}"
        )

    duration_seconds = time.time() - t_start
    # Persist the frozen final global model + provenance (commit 5b).
    if eval_state.get("final_model") is not None:
        _ft = eval_state.get("final_test") or {}
        model_persistence.persist_run(
            "sklearn", dataset=dataset, run_name=run_name,
            scaler=data.get("scaler"), feature_names=data.get("feature_names", []),
            data_hash=data_hash, partition_hash=partition_hash,
            threshold=_ft.get("threshold"), sklearn_model=eval_state["final_model"],
        )
    write_fl_results(
        model=MODEL_NAME,
        dataset=dataset,
        scheme=scheme,
        alpha=alpha,
        oversampling=oversampling,
        seed=seed,
        num_rounds=num_rounds,
        num_clients=num_clients,
        best_round=eval_state.get("best_round", -1),
        best_val_auprc=eval_state.get("best_val_auprc", -1.0),
        history=eval_state.get("history") or [],
        final_test=eval_state.get("final_test"),
        duration_seconds=duration_seconds,
        data_hash=data_hash,
        partition_hash=partition_hash,
        n_clients_below_smote_floor=n_below_floor,
        baseline_auprc=baseline_auprc(y_test),
    )

    # ---- v2 outputs: best-round model, weight trace, sidecar (written last) ----
    if eval_state.get("final_test_last") is None or eval_state.get("final_test_best") is None:
        raise RuntimeError(
            f"{run_name}: the final round was not evaluated (no last/best test metrics); "
            "no sidecar is written, so the runner records this run as failed"
        )
    import joblib

    art_dir = assert_under_v2(model_persistence.run_artifact_dir(dataset, run_name))
    joblib.dump(eval_state["best_model"], art_dir / "model_best.joblib")

    side_dir = assert_under_v2(results_root() / "v2" / dataset)
    _write_trace(side_dir / f"{run_name}_trace.csv", eval_state["trace"])

    fit_secs = [float(v) for _r, v in history.metrics_distributed_fit.get("fit_seconds", [])]
    hist = eval_state.get("history") or []
    fit_hist = [h for h in hist if int(h.get("round", 0)) >= 1]
    last, best = eval_state["final_test_last"], eval_state["final_test_best"]
    v2cfg = cfg.get("v2") or {}
    git_head, v2_clean = git_provenance()
    sidecar = {
        "git_head": git_head,
        "v2_code_clean": v2_clean,
        "version": VERSION,
        "run_name": run_name,
        "dataset": dataset,
        "scheme": scheme,
        "alpha": "" if alpha is None else alpha,
        "oversampling": oversampling,
        "random_seed": seed,
        "optimizer": optimizer_of(cfg),
        "eta0": "" if v2cfg.get("eta0") is None else repr(float(v2cfg["eta0"])),
        "decay": "" if v2cfg.get("decay") is None else repr(float(v2cfg["decay"])),
        "select": eval_state["select"],
        "num_rounds": num_rounds,
        "data_hash": data_hash,
        "partition_hash": partition_hash,
        "best_round": eval_state["best_round"],
        "val_auprc_best": eval_state["best_val_auprc"],
        "val_auprc_last": fit_hist[-1]["val_auprc"] if fit_hist else "",
        **{f"{k}_last": last[k] for k in (
            "test_auprc", "test_f1", "test_precision", "test_recall", "test_recall_at_fpr")},
        "threshold_last": last["threshold"],
        **{f"{k}_best": best[k] for k in (
            "test_auprc", "test_f1", "test_precision", "test_recall", "test_recall_at_fpr")},
        "threshold_best": best["threshold"],
        # Mean over rounds of the sample-weighted mean client fit time (timing only).
        "mean_client_fit_seconds": (sum(fit_secs) / len(fit_secs)) if fit_secs else "",
        "duration_seconds": round(time.time() - t_start, 3),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    _write_csv_row(side_dir / f"{run_name}_v2.csv", SIDECAR_COLUMNS, sidecar)
    print(f"[run] v2 sidecar: {side_dir / f'{run_name}_v2.csv'}")

    if wandb_run is not None:
        wandb_run.summary["best_val_auprc"] = eval_state["best_val_auprc"]
        wandb_run.summary["best_round"] = eval_state["best_round"]
        wandb_run.summary["duration_seconds"] = duration_seconds
        if eval_state.get("final_test"):
            wandb_run.summary.update(eval_state["final_test"])
        wandb_run.finish()

    return history, eval_state


def main():
    cfg = _load_base_cfg()
    args = _parse_args()
    cfg = _apply_cli_overrides(cfg, args)
    print(f"[run] resolved config: {cfg}")
    run(cfg)


if __name__ == "__main__":
    main()
