"""Partition metrics: how badly a client partition starves clients of real fraud.

Everything here is computable from per-client (n_total, n_minority) before any
training. No file access; analysis/seeds/build_bundle.py feeds it.

SMOTE volume per client mirrors preprocessing/smote.py plus imblearn's float
``sampling_strategy`` rule:

    n_minority < k_neighbors + 1            -> skipped, 0 synthetic ("skipped_sparse")
    n_minority >= strategy * n_majority     -> skipped, 0 synthetic ("target_met")
    otherwise  int(strategy * n_majority - n_minority) synthetic   ("applied")

The first guard matters: a client with 2 frauds in 2 million rows gets NO
synthetic points, so a formula without the guard reports a huge amplification
that never happens (kept below as ``amp_max_noguard`` for comparison only).
"""

from __future__ import annotations

import math
import statistics

STRATEGY = 0.01
K_NEIGHBORS = 5
DIM = {"paysim": 13, "creditcard": 30, "baf": 55}


def smote_client(n_total: int, n_minority: int,
                 strategy: float = STRATEGY, k: int = K_NEIGHBORS) -> tuple[int, str]:
    """(synthetic points, branch) for one client's SMOTE arm."""
    n_majority = n_total - n_minority
    if n_minority < k + 1:
        return 0, "skipped_sparse"
    if n_minority >= strategy * n_majority:
        return 0, "target_met"
    return int(strategy * n_majority - n_minority), "applied"


def unguarded_synthetic(n_total: int, n_minority: int, strategy: float = STRATEGY) -> int:
    """The same volume without the n_minority < 6 guard (not what the code does)."""
    return max(0, int(strategy * (n_total - n_minority) - n_minority))


def amp(synthetic: int, n_minority: int) -> float:
    return synthetic / n_minority if n_minority > 0 else (0.0 if synthetic == 0 else math.inf)


def synth_frac(synthetic: int, n_minority: int) -> float:
    d = synthetic + n_minority
    return synthetic / d if d > 0 else 0.0


def _gini(xs) -> float:
    xs = sorted(xs)
    n, s = len(xs), sum(xs)
    if s == 0:
        return 0.0
    return sum((2 * i - n - 1) * x for i, x in enumerate(xs, 1)) / (n * s)


def _js_to_global(p: float, q: float) -> float:
    """Jensen-Shannon divergence (bits) between Bernoulli(p) and Bernoulli(q)."""
    def kl(a, b):
        return sum(x * math.log2(x / y) for x, y in ((a, b), (1 - a, 1 - b)) if x > 0)
    m = (p + q) / 2
    return (kl(p, m) + kl(q, m)) / 2


def partition_metrics(dataset: str, clients: list[dict], iid_median_amp: float) -> dict:
    """clients: dicts with n_total, n_minority. Returns every candidate metric."""
    n = [c["n_total"] for c in clients]
    m = [c["n_minority"] for c in clients]
    N, M = sum(n), sum(m)
    syn = [smote_client(a, b)[0] for a, b in zip(n, m)]
    amps = [amp(s, b) for s, b in zip(syn, m)]
    fracs = [synth_frac(s, b) for s, b in zip(syn, m)]
    rate = [b / a for a, b in zip(n, m)]
    pairs = [s / math.comb(b, 2) if s else 0.0 for s, b in zip(syn, m)]
    top = max(range(len(n)), key=lambda i: amps[i])
    noguard = [amp(unguarded_synthetic(a, b), b) for a, b in zip(n, m)]
    sd, mean = statistics.pstdev, statistics.fmean
    return {
        # mechanism-based
        "amp_max": max(amps),
        "synth_frac_max": max(fracs),
        "min_n_minority": min(m),
        "min_epv": min(m) / DIM[dataset],
        "synth_per_pair_max": max(pairs),
        "amp_size_weighted": sum(a / N * f for a, f in zip(n, fracs)),
        "n_share_starved": sum(a for a, x in zip(n, amps) if x > iid_median_amp) / N,
        # generic heterogeneity
        "fraud_rate_sd": sd(rate),
        "fraud_rate_cv": sd(rate) / mean(rate),
        "n_minority_sd": sd(m),
        "n_minority_gini": _gini(m),
        "js_mean": mean(_js_to_global(r, M / N) for r in rate),
        "size_sd": sd(n),
        "size_cv": sd(n) / mean(n),
        # bookkeeping, not candidates
        "amp_max_client": top if amps[top] > 0 else None,
        "amp_max_client_share": n[top] / N if amps[top] > 0 else None,
        "amp_max_noguard": max(noguard),
        "n_clients_applied": sum(1 for a, b in zip(n, m) if smote_client(a, b)[1] == "applied"),
        "n_clients_skipped_sparse": sum(1 for b in m if b < K_NEIGHBORS + 1),
    }


MECHANISM = ["amp_max", "synth_frac_max", "min_n_minority", "min_epv",
             "synth_per_pair_max", "amp_size_weighted", "n_share_starved"]
GENERIC = ["fraud_rate_sd", "fraud_rate_cv", "n_minority_sd", "n_minority_gini",
           "js_mean", "size_sd", "size_cv"]
