"""Server-side evaluation for the FedAvg-SVM pipeline.

Identical structure to the LR server, but builds a
:class:`sklearn.linear_model.SGDClassifier` (``loss="hinge"``, i.e. a
linear SVM) for evaluation, uses ``decision_function`` as the ranking
score, and tunes the binary-decision threshold on validation (max-F1).
The raw ``decision_function`` margins are scale-agnostic, so the tuner
sweeps them directly. The eval model is
never trained — it only holds the server-aggregated ``coef_`` /
``intercept_`` to score val/test — so its hyperparameters are irrelevant;
the class just has to expose ``decision_function``. See the client module
docstring for why the trainable model is SGD-hinge rather than LinearSVC.

v2 (v2/PLAN-svm.md, fix a)
--------------------------
* Every fit round's global ``(coef, intercept)`` is kept in ``state["trace"]``
  (the loop detector reads it; v1 stored no weights).
* Whenever val AUPRC beats the running best (strict ``>``, as v1, so a tie keeps
  the earlier round), the weights and that round's tuned threshold are copied
  into ``state["best_snapshot"]``.
* After the final round, test is evaluated on the **last** weights (the v1 code
  path, unchanged) and on the **best** snapshot with its own threshold.
  ``cfg["v2"]["select"]`` names the primary one (``last``, the author's decision
  of 2026-12-10, same as every other model); the other is kept as secondary.
"""

from __future__ import annotations

import copy
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
from sklearn.linear_model import SGDClassifier

from evaluation.metrics import (
    best_f1_threshold,
    metrics_at_threshold,
    calibration_for,
    format_recall_at_fpr,
)


CLASSES: np.ndarray = np.array([0, 1])


def _build_eval_svm(cfg: dict) -> SGDClassifier:
    params = dict(cfg.get("svm_params", {}))
    return SGDClassifier(
        loss="hinge",
        alpha=float(params.get("alpha", 1e-4)),
        max_iter=int(params.get("max_iter", 5)),
        random_state=int(cfg.get("random_seed", 42)),
    )


def _set_params(
    model: SGDClassifier, parameters: List[np.ndarray]
) -> None:
    coef, intercept = parameters
    model.coef_ = coef.astype(np.float64, copy=False)
    model.intercept_ = intercept.astype(np.float64, copy=False)
    model.classes_ = CLASSES
    # Feature count read from the aggregated coef so the eval model matches
    # the dataset (13 for PaySim, 30 for creditcard, ...).
    model.n_features_in_ = int(coef.shape[1])


def _scores(model: SGDClassifier, x: np.ndarray) -> np.ndarray:
    return model.decision_function(x)


def _test_block(
    model: SGDClassifier, x_test: np.ndarray, y_test: np.ndarray, threshold: float
) -> Dict[str, Any]:
    """The v1 ``final_test`` dict for ``model`` at a validation-tuned threshold."""
    test_scores = _scores(model, x_test)
    t = metrics_at_threshold(y_test, test_scores, threshold)
    return {
        "test_auprc": t["auprc"],
        "test_f1": t["f1"],
        "test_precision": t["precision"],
        "test_recall": t["recall"],
        "test_recall_at_fpr": t["recall_at_fpr"],
        "test_threshold_at_fpr": t["threshold_at_fpr"],
        "test_actual_fpr": t["actual_fpr"],
        "threshold": threshold,
        **calibration_for(y_test, test_scores, is_probability=False),
    }


def make_server_eval_fn(
    cfg: dict,
    x_val: np.ndarray,
    y_val: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    wandb_run=None,
) -> Tuple[Callable, Dict[str, Any]]:
    """Return ``(eval_fn, state)``. See ``fedavg_lr.server`` for shape contract."""
    patience: int = int(cfg.get("early_stop_patience", 10))
    num_rounds: int = int(cfg["num_rounds"])
    select: str = str((cfg.get("v2") or {}).get("select", "last"))
    if select not in ("last", "best"):
        raise ValueError(f"v2.select must be 'last' or 'best', got {select!r}")

    state: Dict[str, Any] = {
        "best_val_auprc": -1.0,
        "best_round": -1,
        "patience_counter": 0,
        "early_stop_triggered": False,
        "history": [],
        "final_test": None,
        # v2
        "select": select,
        "trace": [],  # [(round, coef (1, d) float32, intercept (1,) float32)]
        "best_snapshot": None,
        "final_test_last": None,
        "final_test_best": None,
    }

    def eval_fn(server_round: int, parameters: List[np.ndarray], eval_config: Dict[str, Any]):
        model = _build_eval_svm(cfg)
        _set_params(model, parameters)

        val_scores = _scores(model, x_val)
        # Tune the margin cut-off on validation (max-F1); AUPRC is
        # threshold-free. See evaluation.metrics for the rationale.
        threshold = best_f1_threshold(y_val, val_scores)
        v = metrics_at_threshold(y_val, val_scores, threshold)
        val_loss = 1.0 - v["auprc"]

        print(
            f"[server] round {server_round} | thr={threshold:.4f} | "
            f"val_auprc={v['auprc']:.4f} | val_f1={v['f1']:.4f} | "
            f"val_precision={v['precision']:.4f} | val_recall={v['recall']:.4f} | "
            f"val_{format_recall_at_fpr(v)}"
        )

        metrics: Dict[str, float] = {
            "val_auprc": v["auprc"],
            "val_f1": v["f1"],
            "val_precision": v["precision"],
            "val_recall": v["recall"],
            "val_recall_at_fpr": v["recall_at_fpr"],
        }
        if wandb_run is not None:
            wandb_run.log({"round": server_round, "val_loss": val_loss, **metrics})

        if server_round > 0:
            coef, intercept = parameters
            state["trace"].append(
                (server_round, np.array(coef, copy=True), np.array(intercept, copy=True))
            )
            if v["auprc"] > state["best_val_auprc"]:
                state["best_val_auprc"] = v["auprc"]
                state["best_round"] = server_round
                state["patience_counter"] = 0
                state["best_snapshot"] = {
                    "round": server_round,
                    "parameters": copy.deepcopy([np.asarray(p) for p in parameters]),
                    "threshold": threshold,
                    "val_auprc": v["auprc"],
                }
            else:
                state["patience_counter"] += 1
            if (
                state["patience_counter"] >= patience
                and not state["early_stop_triggered"]
            ):
                print(
                    f"[server] early-stop signal at round {server_round}: "
                    f"val_auprc unchanged for {patience} rounds "
                    f"(best={state['best_val_auprc']:.4f} at round "
                    f"{state['best_round']})"
                )
                state["early_stop_triggered"] = True

        state["history"].append({"round": server_round, **metrics})

        if server_round == num_rounds:
            test_scores = _scores(model, x_test)
            # Reuse the threshold tuned on this round's validation scores.
            t = metrics_at_threshold(y_test, test_scores, threshold)
            test_loss = 1.0 - t["auprc"]
            print(
                f"[server] FINAL round {server_round} | "
                f"test_auprc={t['auprc']:.4f} | test_f1={t['f1']:.4f} | "
                f"test_precision={t['precision']:.4f} | "
                f"test_recall={t['recall']:.4f} | "
                f"test_{format_recall_at_fpr(t)}"
            )
            state["final_test"] = {
                "test_auprc": t["auprc"],
                "test_f1": t["f1"],
                "test_precision": t["precision"],
                "test_recall": t["recall"],
                "test_recall_at_fpr": t["recall_at_fpr"],
                "test_threshold_at_fpr": t["threshold_at_fpr"],
                "test_actual_fpr": t["actual_fpr"],
                "threshold": threshold,
                **calibration_for(y_test, test_scores, is_probability=False),
            }
            state["final_test_last"] = state["final_test"]
            state["last_model"] = model

            snap = state["best_snapshot"]
            if snap is None:
                raise RuntimeError(
                    "no best-round snapshot after the final round — no fit round "
                    "was evaluated, so there is nothing to test"
                )
            best_model = _build_eval_svm(cfg)
            _set_params(best_model, snap["parameters"])
            state["final_test_best"] = _test_block(
                best_model, x_test, y_test, snap["threshold"]
            )
            state["best_model"] = best_model
            print(
                f"[server] BEST round {snap['round']} | "
                f"val_auprc={snap['val_auprc']:.4f} | "
                f"test_auprc={state['final_test_best']['test_auprc']:.4f}"
            )
            if select == "best":
                state["final_test"] = state["final_test_best"]
                state["final_model"] = best_model
            else:
                state["final_model"] = model
            if wandb_run is not None:
                wandb_run.log(
                    {
                        "round": server_round,
                        "test_loss": test_loss,
                        **state["final_test"],
                    }
                )

        return val_loss, metrics

    return eval_fn, state
