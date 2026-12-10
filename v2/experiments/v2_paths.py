"""Paths and guards shared by the v2 SVM code (v2/PLAN-svm.md §2–3).

* v2 code writes only under ``v2/results/`` (outputs, git-ignored) and
  ``v2/reports/`` (reports, tracked). :func:`assert_under_v2` enforces that for
  every path before anything is written.
* v2 never builds the shared input cache (``results/cache/``). A missing entry is
  an error that names the path, not a reason to rebuild (author's rule,
  2026-12-10). :func:`require_cache` checks this before any data is loaded.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import List, Optional, Tuple

from experiments import data_cache

V2_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = V2_ROOT.parent
V2_RESULTS = V2_ROOT / "results"
V2_REPORTS = V2_ROOT / "reports"
SVM_RESULTS = V2_RESULTS / "svm"
SVM_REPORTS = V2_REPORTS / "svm"


def assert_under_v2(path: os.PathLike | str) -> Path:
    """Return ``path`` resolved, or raise unless it lies under v2/results or v2/reports."""
    p = Path(path).resolve()
    for allowed in (V2_RESULTS, V2_REPORTS):
        a = allowed.resolve()
        if p == a or a in p.parents:
            return p
    raise RuntimeError(
        f"refusing to write {p}: v2 code writes only under {V2_RESULTS} or "
        f"{V2_REPORTS} (v2/PLAN-svm.md §2)"
    )


def git_provenance() -> Tuple[str, bool]:
    """``(HEAD sha, v2 code clean)``. Raises if git can't answer.

    ``clean`` is True iff ``git status --porcelain -- v2 .gitignore`` is empty, i.e.
    the v2 code that runs is exactly the committed one (``v2/results/`` is ignored).
    """
    def _git(*args: str) -> str:
        out = subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True)
        if out.returncode != 0:
            raise RuntimeError(f"git {' '.join(args)} failed in {REPO_ROOT}: {out.stderr.strip()}")
        return out.stdout

    head = _git("rev-parse", "HEAD").strip()
    clean = _git("status", "--porcelain", "--", "v2", ".gitignore").strip() == ""
    return head, clean


def cache_manifests(
    dataset: str, seed: int, condition: str, alpha: Optional[float], num_clients: int = 5
) -> List[Path]:
    """The two cache manifests one FL run reads: preprocessing and partition."""
    pre = data_cache._preproc_dir(
        data_cache.preprocessing_config(dataset, seed), data_cache.CACHE_ROOT
    )
    a = float(alpha) if condition == "noniid" else None
    part = data_cache._partition_dir(
        data_cache.partition_config(dataset, seed, a, condition, num_clients),
        data_cache.CACHE_ROOT,
    )
    return [pre / "manifest.json", part / "manifest.json"]


def require_cache(
    dataset: str, seed: int, condition: str, alpha: Optional[float], num_clients: int = 5
) -> None:
    """Raise, naming every missing manifest, unless the run's cache entries exist."""
    missing = [p for p in cache_manifests(dataset, seed, condition, alpha, num_clients)
               if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            "cache entry missing; v2 never builds the cache (v2/PLAN-svm.md §3): "
            + ", ".join(str(p) for p in missing)
        )
