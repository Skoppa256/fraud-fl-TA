# v2 — fixes re-run beside the frozen v1 record

`v2/` holds re-implementations of individual models whose v1 behaviour has a
documented defect. The v1 code, configs and results are frozen and stay as they
are; v2 copies the affected model package, changes the copy, imports everything
else from v1 read-only, and writes only under `v2/`. The thesis cites v1 and v2
side by side. Nothing from v2 is merged into a v1 file.

```
v2/
  README.md                      this file (shared by every v2 fix)
  PLAN-svm.md                    FedAvg-SVM: diagnosis, decisions, plan
  models/fedavg_svm_v2/          copy of models/fedavg_svm/, then changed
  experiments/v2_paths.py        write guard + cache guard shared by v2 code
  experiments/run_svm_v2.py      runner (stages; checks after every run)
  experiments/svm_fix_diagnostics.py
  experiments/shap_rq3_svm_v2.py  RQ3 SHAP on the v2 SVM models (v1 measurement, imported)
  experiments/svm_v2_replay.py   recomputes all 110 final runs without Ray (no lost clients)
  experiments/pages_svm_v2.py    ten-seed page data with v2's SVM in place of v1's
  results/                       outputs (git-ignored: `.gitignore` line `v2/results/`)
  reports/                       reports (tracked)
```

Rules every v2 script follows:

- **Writes only under `v2/results/` or `v2/reports/`.** Every output path is
  checked with `v2_paths.assert_under_v2` before writing; a model entry point
  refuses to start unless `SWEEP_RESULTS_ROOT` names a tree under `v2/results/`.
- **Reads the shared cache, never builds it.** `results/cache/` entries are
  content-addressed by seed and source hashes; a missing entry is an error that
  names the path (`v2_paths.require_cache`).
- **No silent success.** A run counts only if it exited 0, wrote its sidecar, its
  `data_hash`/`partition_hash` equal the v1 record's, and (for runs meant to
  reproduce v1) its outputs equal v1's exactly.
- File names never reuse a v1 name; v2 CSVs carry `version = "v2"`.

## FedAvg-SVM (`PLAN-svm.md`)

**Defect.** Each round, every client builds a fresh `SGDClassifier` seeded with
`seed + cid`, and `fit()` resets sklearn's step counter, so the `"optimal"`
schedule restarts at η = 10 (α = 1e-4) every round. One FedAvg round is
therefore the same map every time, and the global model settles onto near-cycles
(PaySim IID without SMOTE: 8 of 10 seeds) whose round-20 phase decides the
reported AUPRC (test vs round-20 val AUPRC: Pearson 0.985 over 110 runs).

**Changes in `models/fedavg_svm_v2/`** (`diff -r models/fedavg_svm v2/models/fedavg_svm_v2`):

| file | change |
|---|---|
| `client.py` | `cfg.v2.optimizer` picks the local optimiser: `v1` (unchanged), `b` (row order seeded by `derive_seed(seed, round, cid)`), `bc` (+ `average=True`), `bcd` (+ constant step inside a round, decayed across rounds: η_r = eta0 / (1 + decay·r) with r = 1, 2, …, 20 the Flower round, so round 1 uses eta0 / (1 + decay); Li et al. 2020). `alpha`, `max_iter = 5` and `local_epochs` unchanged. Clients also report their fit time. |
| `server.py` | Keeps every round's global weights (trace) and a best-val-AUPRC snapshot with its own threshold; after round 20 tests both the last weights (v1 code path) and the snapshot. `cfg.v2.select = last` makes the last round primary, as for every other model. |
| `run.py` | Output name `svm_v2`; v2 flags `--optimizer --eta0 --decay --select`; write and cache guards; writes `model_best.joblib`, a weight trace and a sidecar row (`version`, settings, last- and best-round metrics). |
| `conf/base.yaml` | `v2:` block; its defaults reproduce v1 training. |
| `strategy.py` | unchanged (the round number was already in the fit config). |

**Runs** (`python -m v2.experiments.run_svm_v2 --stage <stage> --v1-logs-root <tree>`):

| stage | what | seeds | runs |
|---|---|---|---|
| `probe` | PaySim IID no-SMOTE, A-mode + one B point: averaged-SGD overhead | 42 | 2 |
| `a` | v1 training + trace, every FL cell; checked bit for bit against v1 | all 10 | 110 |
| `grid` | Option B, 12 points × 11 cells | 42 | 132 |
| `extend` | one step beyond an edge winner | 42 | 0–8 per edge cell |
| `select` | per-cell winner by last-round val AUPRC → `results/svm/svm_v2_selection.csv` | 42 | – |
| `main` | Option B at the selected point | the other 9 | 99 |
| `ablation` | modes `b`, `bc` per cell | 42 | 22 |
| `repeat` | 2 cells again at the selected point; traces must be byte-identical | 42 | 2 |
| `verify` | `experiments.verify_hashes` over every v2 tree | – | – |

`--resume` skips runs whose sidecar exists; without it a finished run is never
overwritten. Every run appends one fsync'd row to `results/svm/svm_v2_master.csv`.
Grid extension happens once only: if the winner of the extended grid is on an
edge again, it is used as found and flagged (`select` output and REPORT.md).
Every sidecar and master row records `git_head` and whether v2/ was clean.

All stages in order, from the repo root on the VM:

```bash
bash v2/experiments/run_svm_v2_all.sh full          # seeds 42, 123, 2024, 1-6
bash v2/experiments/run_svm_v2_all.sh add-seed 7    # once seed 7's cache entries are in place
python -m v2.experiments.svm_fix_diagnostics --v1-logs-root v2/results/svm/v1_ref   # after all 10 seeds
```

Run-time safeguards (added 2026-12-11 after the first launch):
- The runner sets `RAY_DASHBOARD_AGENT_CHECK_PARENT_INTERVAL_S=86400` against the
  VM's clock drift, which leaves each run's Ray dashboard agent behind; the
  wrapper therefore runs a reaper that kills orphaned agents every 30 s. Without
  it, 169 agents filled the VM's 20 GB cap, 6 runs failed in round 1 and one hung
  for 5 h.
- Each run is killed after `--run-timeout` (1800 s) with its whole process
  session and recorded `fail_timeout`.
- Per-run stdout logs are `run_logs/<dataset>/<run>.log`. Before this fix they were
  flat, and runs of different datasets at one grid point overwrote each other's
  log (results were never affected).

The wrapper refuses to start unless v2/ and `.gitignore` equal HEAD, no Ray job
is running, and `experiments.verify_hashes` prints 96 passed / 0 failures; it
checks verify_hashes again at the end, logs each stage to
`results/svm/logs/`, prints the selected (eta0, decay) table after `select`,
and stops at the first failed stage.

The FL cells per seed are 11 (PaySim 4, ULB 4, BAF 3; BAF IID SMOTE is a no-op,
by `run_sweep.smote_status`). Centralized SVM (`LinearSVC`) is unaffected and not
re-run.

**Report.** `python -m v2.experiments.svm_fix_diagnostics` writes
`results/svm/svm_v2_summary.csv` and `reports/svm/REPORT.md`: selected points,
old vs new test AUPRC and seed spread, loop detector (exact / near / val),
last-vs-best gap, swing, ablation, hash and determinism checks, and the freeze
check output.

**After the report** (2026-12-11):

```bash
python -m v2.experiments.shap_rq3_svm_v2 --gate --seeds 1,2,3,4,5,6 --v1-ref v2/results/svm/v1_ref   # VM
python -m v2.experiments.shap_rq3_svm_v2          # VM: 11 cells x 10 seeds -> results/svm/shap_v2/
python -m v2.experiments.svm_v2_replay            # VM: -> results/svm/svm_v2_replay.csv
python -m v2.experiments.pages_svm_v2 --svm v1    # laptop: must reproduce the published page data
python -m v2.experiments.pages_svm_v2 --svm v2    # laptop: -> results/svm/pages/v2/
```

**Where it runs.** The VM (CPU only; `num_cpus: 2` per client as v1). The v1
reference CSVs come from the laptop's `results/seeds/` and are copied to
`v2/results/svm/v1_ref/` on the VM (`--v1-logs-root v2/results/svm/v1_ref`).
