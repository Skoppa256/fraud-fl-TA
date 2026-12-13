# PLAN — Federated SVM (FedAvg + hinge SGD) looping fix, v2

Phase 1 output: read-only investigation, written 2026-12-10.

## Decisions (author, 2026-12-10), binding over the rest of this file

1. **Option B.**
2. Q1 = **(ii)**: last round is the primary metric for every model; best round is
   a v2-only secondary metric.
3. Tuning: (eta0, decay) chosen **per cell on seed 42** by **last-round** val
   AUPRC, then frozen for seeds 123, 2024 and 1–7. The chosen point is reported
   per cell.
4. Grid: **12 points**, eta0 ∈ {1e-4, 1e-3, 1e-2, 1e-1} × decay ∈ {0, 0.1, 0.5}.
   A winner on a grid edge gets one more step in that direction, for that cell
   only, and is reported.
5. Seeds: **all 10**.
6. `max_iter` stays **5** per round.
7. Ablation at the selected point on seed 42 (b, b+c, b+c+d): **yes**.
8. SHAP, ranking and mean10 stay on v1.
9. v2 code ships with `v2/README.md`; `buku/` follows the numbers after approval.
10. `.gitignore` gets the single line `v2/results/`; reports go to `v2/reports/`
    (tracked).
11. The step-counter claim (prompt §1.5) is dropped from all write-ups.
12. Machine: **the VM**. The cache must exist there for all 10 seeds; the
    refuse-to-build rule stands.
13. The `CLAUDE.md` note: the author fixes it.

Order: the 2-cell timing probe first, then the author's go before the full launch.

Implementation choices made inside these decisions (approved by the author,
2026-12-10, after the probe):
- **Edge step.** eta0 extends ×10 / ÷10 (1e-1 → 1, 1e-4 → 1e-5) across all three
  decays; decay 0.5 extends to 2.5 (the grid's ×5 spacing) across all four
  eta0; decay 0 is a boundary (a negative decay would grow the step) and is not
  extended. Ties: smaller eta0, then smaller decay.
- **Seed 42's Option-B result** is its selected grid run (not re-run); the
  `repeat` stage re-runs two cells and checks the traces are byte-identical.
- **Step schedule (fix d), exactly as implemented** (`client.py`, `round_step`):

  η_r = eta0 / (1 + decay · r),  r = 1, 2, …, 20 (the Flower round number)

  so round 1 already uses eta0 / (1 + decay), and round 20 uses
  eta0 / (1 + 20 · decay). Within a round the step is constant
  (`learning_rate="constant"`).

## Launch conditions (author, 2026-12-10, after the probe)

1. **Seed 7:** the author copies its 6 missing VM cache entries (2 preprocessing,
   4 partitions) from gbit; they are never built into `results/cache`. Fallback,
   only if the copy is impossible: a `CACHE_ROOT` override that builds into
   `v2/cache/` only, with the per-run hash check against v1. Launch now for seeds
   42, 123, 2024, 1–6; seed 7 is added later with `--resume`. Diagnostics run
   only after all 10 seeds are complete.
2. v2/ and `.gitignore` are committed on the laptop and pulled on the VM before
   launch. Every sidecar and master row records `git rev-parse HEAD` (and whether
   v2/ was clean at it); `REPORT.md` lists them. `experiments.verify_hashes` runs
   on the VM before the first stage and again after the `verify` stage; both must
   print 96 passed / 0 failures.
3. **Grid extension happens once only.** If the winner of the extended grid is on
   an edge again: no further extension; the cell is flagged in the report and the
   best point found is used.
4. The wrapper (`v2/experiments/run_svm_v2_all.sh`) stops at the first failed
   stage, logs each stage to `v2/results/svm/logs/`, and prints the selected
   (eta0, decay) table after `select`.
5. No other Ray job on the VM while this runs (the wrapper refuses to start if a
   `raylet` is running).

## Run log

- 2026-12-10 23:47 (VM): `full` launched at `54c9862`; stage `a` 99/99, every
  A-mode run bit-identical to v1.
- 2026-12-11: `grid` 125 ok / 7 failed. Cause: the runner's Ray setting without
  the launcher's reaper; 169 orphaned dashboard agents filled the 20 GB cap (6 runs
  lost all clients in round 1, 1 hung 5 h in Ray start-up and was killed by PID).
  An external reaper (`~/svm_v2_reaper.sh`) was started; `full` relaunched at
  09:27 with `--resume` (failed rows stay in the master). The flat `run_logs/`
  let datasets overwrite each other's stdout logs, including those of the
  failures. Fix for the next commit: per-dataset run logs, the reaper inside the
  wrapper, a per-run timeout.
- 2026-12-11 11:23: `full` done. All 7 failed grid points succeeded on retry; main
  88/88, ablation 22/22, repeat 2/2 byte-identical, verify_hashes 96/0.
- 2026-12-11 14:46-15:04: seed 7 at `c61a21b` (a 11/11, main 11/11, verify_hashes
  96/0). Its 6 cache entries were copied from gbit; every array and partition hash
  was recomputed and equals v1's seed-7 record. `v2/models/` is identical at
  `54c9862` and `c61a21b`, so the report's mixed-commit warning has no effect on
  the results.
- 2026-12-11 15:05: diagnostics over all 10 seeds -> `v2/reports/svm/REPORT.md`.
  Not in the report: PaySim IID SMOTE is below v1 in 10/10 seeds (test mean -0.0091)
  and PaySim Non-IID SMOTE in 9/10 (-0.0133). For PaySim IID SMOTE v1's seed-42 val
  AUPRC (0.6518) already exceeds the best grid point (0.6410). BAF IID val AUPRC
  peaks in round 1 in 10/10 new runs.
- 2026-12-11, author: "use all, run the SHAP on VM. update all artifacts using this
  data". v2 replaces v1 for all 11 cells, and SHAP, the ranking and the ten-seed means
  move to v2 as well (this replaces decision 8).
- SHAP (`v2/experiments/shap_rq3_svm_v2.py`, VM): 110/110 cells ok, two passes
  identical. Gate: on v1's models it reproduces v1's SVM rows for seeds 1-6 exactly
  (66/66). Output: `v2/results/svm/shap_v2/seed<N>/`.
- Lost clients: only 50 of the 110 final runs kept a usable log, so all 110 were
  recomputed without Ray (`v2/experiments/svm_v2_replay.py`, VM). Every round's weights are identical in
  110/110, so no run lost a client (`v2/results/svm/svm_v2_replay.csv`).
- Pages: `v2/experiments/pages_svm_v2.py` rebuilds the data of the four ten-seed pages
  from a composite tree (v1 for every other model). Gate: with v1's SVM it reproduces
  all 29 published files. The old page sources are in
  `v2/results/svm/pages/_published_v1/`. The "book" column is still what `buku/`
  prints (v1 SVM).
- `buku/` is not changed yet. With v2's SVM, `book_numbers.py --seed 42 --check` finds
  79 differing cells.

---

Evidence was gathered on the laptop from the frozen per-round CSVs of all 10
seeds (`results/seeds/seed{42,123,2024,1..7}/logs/*/svm/`), from the code at
HEAD `3b062f4`, and from scikit-learn 1.5.0 (the version on gbit, the VM and the
laptop env `fraud-fl`).

---

## 1. Diagnosis checked against the code

| # | Claim in the prompt | Evidence | Verdict |
|---|---|---|---|
| 1 | Every round replays the same map `w_next = F(w)` | `client.py:88` `self.seed = seed + client_id`, `client.py:68` `random_state=seed`; `client_fn` (`client.py:158-161`) builds a new `FraudFLClient` and a new `SGDClassifier` every round; sklearn 1.5.0 `_stochastic_gradient.py:722-723` sets `self.t_ = 1.0` ("Clear iteration count for multiple call to fit"); `:709` warm start `coef_init = self.coef_`. With `learning_rate="optimal"`, α = 1e-4 and hinge loss, the step at the first sample of every round is η = typw = (1/√α)^½ = **10**, decaying within the round to 0.0009–0.57 depending on client size (seed-42 table in §4.3). The fit config already carries the round number (`strategy.py:63` sends `"round": rnd`; `client.py:111` reads it but never uses it). | **Confirmed** for the map. |
| 1′ | "Exact loop" / "exact replay" of the *values* | The orbit of `F` settles onto **near**-cycles, not exact ones. Seed 42 PaySim IID no-SMOTE val AUPRC, rounds 11–20: 0.3396 0.3557 0.4575 0.3395 0.3559 0.4576 0.3396 0.3558 0.4576 0.3396, a period of 3 that drifts in the 4th decimal. An exact test (equality of val AUPRC over the tail) flags **1 of 110** FL SVM cells (ULB IID no-SMOTE, seed 2024, p = 3 from round 11). With tolerance \|Δ val AUPRC\| < 1e-3 over rounds 11–20 and p ≤ 8: PaySim IID no-SMOTE **8/10** seeds (periods 3, 2, 1, 6, 5, 4, –, 2, –, 1). That matches the prompt's "8/10, loop or stuck point". Seed 6 has period 7 (amplitude drift ≈ 1e-3), so p ∈ {1..5} is too narrow. | **Correction:** write "near-cycle" / "siklus hampir periodik", not "exact loop". The §3 loop detector needs a tolerance (§5.1). |
| 2 | The last round is reported; test vs round-20 val Pearson 0.98; seed 42 PaySim IID ends on the worst of 3 loop values | `server.py:129` evaluates test only when `server_round == num_rounds`. Pearson(test AUPRC, round-20 val AUPRC) = **0.985** over all 110 FL SVM cells (11 cells × 10 seeds). Seed 42 PaySim IID, round 20 = 0.3396, the lowest of {0.4576, 0.3396, 0.3558}; test = 0.3112. | **Confirmed.** |
| 3 | With SMOTE the loops disappear | PaySim IID SMOTE: near-fixed point (p = 1) in 8/10 seeds, p = 2 with tiny amplitude in 2. PaySim non-IID SMOTE: p = 1 in 9/10. Mean round-to-round val swing 0.0004–0.0006, against 0.049 (IID) / 0.070 (non-IID) without SMOTE. The "≈8× more frauds per client" figure was not re-measured. | **Consistent.** |
| 4 | §3.3.4 / §3.4.4 already say the best-validation round is selected | **Contradicted by the current book.** `content.typ:1324`: "Model yang dievaluasi pada test set adalah model global pada putaran terakhir yang dijalankan." `content.typ:1444`: for LR, SVM, FFD and FT-Transformer, val AUPRC only *monitors*; training always runs to the round limit. `content.typ:1515`: "Evaluasi dilakukan terhadap model akhir, yaitu model global pada putaran terakhir". The code matches the book: `server.py:108-111` tracks `best_round`, and nothing uses it. | **Code and book agree on last round.** Fix (a) is therefore a **method change**, not a spec fix, and needs edits at those three places. |
| 5 | (dropped by the author, 2026-12-10: not recorded anywhere) | Swing baseline, measured: mean \|Δ val AUPRC\| over rounds 2–20, 10-seed mean, v1 BAF IID no-SMOTE **0.0068**, BAF non-IID 0.0011 (no SMOTE) / 0.0038 (SMOTE). | Baseline definition pinned in §5.4. |

Other findings the prompt doesn't account for:

- **Only 11 of the 16 SVM cells are federated.** Centralized SVM is a batch
  `LinearSVC(C=1.0, max_iter=1000)` (`experiments/centralized_baseline/run_svm.py:199`).
  It has no rounds and no SGD, so fixes (a)–(d) don't apply to it. The FL cells per
  seed are PaySim 4, ULB 4 and BAF 3 (BAF IID SMOTE is the second no-op,
  `skipped_inoperative`). v2 re-runs **11 FL cells per seed**; the 5 centralized
  cells are untouched and need no v2 copy.
- **The prompt's snippet changes the epoch budget.** v1 runs `local_epochs: 1` ×
  `fit(max_iter=5)` = **5 SGD epochs per round** (`conf/base.yaml:4,20`,
  `client.py:132-133`). The snippet's `max_iter=local_epochs` would be 1 epoch.
  Plan: keep `max_iter = svm_params.max_iter` (5) and the `local_epochs` loop, so
  only the step schedule, averaging and row order differ.
- **v1 stores no per-round weights**, only per-round val metrics. The "old"
  side of the loop detector is obtained by re-running v1 behaviour in v2 with a
  weight trace (§2, `optimizer: v1` mode), not by reading v1 files.
- **Bib:** FedAvg already exists as **`mcmahan2023fedavg`** (`buku/bibliography.bib:223`).
  Reuse it; don't add `mcmahan2017communication`. There is no scikit-learn,
  Li et al. or Bottou entry yet.

---

## 2. Files: what is copied and how each copy changes

Nothing outside `v2/` is created or edited. v1 modules are imported read-only:
`experiments.data_cache`, `experiments.determinism` (`derive_seed`,
`seed_everything`, `in_client_order`), `experiments.resources`,
`experiments.sweep_preflight.detect_gpus`, `experiments.verify_hashes.verify`,
`experiments.run_sweep.smote_status`, `evaluation.*`, `preprocessing.oversampling`.

```
v2/__init__.py                      empty; shared with the FT-Transformer work
v2/models/__init__.py               empty; shared
v2/experiments/__init__.py          empty; shared
v2/README.md                        shared with PLAN-ft; SVM section only
v2/models/fedavg_svm_v2/            cp -p of models/fedavg_svm/{__init__,client,server,strategy,run}.py + conf/base.yaml
v2/experiments/run_svm_v2.py
v2/experiments/svm_fix_diagnostics.py
v2/results/svm/                     outputs only (see the .gitignore question, §7 Q7)
```

The copy is made first and left byte-identical, so `diff -r models/fedavg_svm
v2/models/fedavg_svm_v2` shows exactly the v2 changes below.

**`conf/base.yaml`** adds a `v2:` block. All v1 keys stay as they are.
```yaml
v2:
  select: best          # best | last   — which snapshot is tested (fix a)
  optimizer: v1         # v1 = unchanged client (Option A); v2 = fixes b+c+d (Option B)
  eta0: null            # B only; set by the grid
  decay: null           # B only; set by the grid
  average: true         # B only (fix c)
```

**`server.py`** (fix a; Options A and B)
- `state` gains `best_snapshot = None` and `trace = []`.
- Each round with `server_round > 0`: append `(round, coef.copy(), intercept.copy())`
  (float32 as received) to `trace`. If `v["auprc"] > best_val_auprc` (same strict
  `>` as v1, so ties keep the earlier round), store `copy.deepcopy` of
  `coef`/`intercept` plus that round's tuned `threshold` in `best_snapshot`.
- At `server_round == num_rounds`: evaluate test **twice**, on the final weights
  (→ `test_*_last`, identical to v1's code path) and on `best_snapshot` with
  *its own* round's val threshold (→ `test_*_best`). `final_test` holds the one
  named by `select`; both go into a sidecar. Calibration is computed for both.
- `state["final_model"]` = the selected model; `state["last_model"]` is also kept.
- Early-stop signal unchanged (still only printed, as in v1).

**`client.py`** (fixes b, c, d; Option B only, behind `optimizer: v2`; with
`optimizer: v1` the v1 code path runs unchanged)
- `fit`: `r = int(config["round"])` (already sent by the strategy).
- Build a new estimator per fit:
  `SGDClassifier(loss="hinge", alpha=α, learning_rate="constant",
  eta0=eta0/(1+decay·r), average=True, random_state=derive_seed(seed, r, cid),
  max_iter=svm_params.max_iter (5), tol=None)`, then
  `fit(x, y, coef_init=w_global, intercept_init=b_global)`. With `average=True`,
  sklearn returns the averaged iterate in `coef_` (`_stochastic_gradient.py:777`).
  The base seed is the run seed: `derive_seed(seed, r, cid)`, not `seed + cid`.
- The single-class skip, the float32 return and the metrics dict are unchanged.

**`strategy.py`**: no logic change (the round is already in the fit config,
`strategy.py:63`). Only the docstring changes.

**`run.py`**
- `MODEL_NAME = "svm_v2"`, so every file name differs from v1
  (`svm_v2_iid_alpha-_none_seed42.csv` …).
- Reads `v2/models/fedavg_svm_v2/conf/base.yaml`. New CLI flags: `--select`,
  `--optimizer`, `--eta0`, `--decay`, `--grid_tag`.
- **Write guard:** `SWEEP_RESULTS_ROOT` must be set and resolve under
  `<repo>/v2/`, otherwise exit before loading data. Every output path
  (logs, models, sidecar, trace) passes `assert_under_v2(path)` before writing.
  `evaluation.results_paths.assert_writable` (frozen-folder guard) still runs too.
- Persists `model.joblib` for the selected snapshot, `model_last.joblib`, and the
  weight trace (`trace.csv`: round, intercept, coef_0..coef_{d-1}).
- Calls `write_fl_results` unchanged (v1 schema, `extrasaction="ignore"`), plus a
  sidecar row with `version="v2"`, `select`, `optimizer`, `eta0`, `decay`,
  `best_round`, `val_auprc_best`, `test_auprc_best`, `test_f1_best`, …,
  `test_auprc_last`, `test_f1_last`, …, `data_hash`, `partition_hash`.

**`v2/experiments/run_svm_v2.py`** (thin runner)
- Builds the 11 FL cells per seed. The SMOTE no-op skip comes from
  `run_sweep.smote_status` (read-only import), not hard-coded.
- One subprocess per run (as `run_sweep.py` does: one Ray instance per process),
  `cwd` = repo root, `SWEEP_RESULTS_ROOT=<repo>/v2/results/svm/<mode>/seed<N>`,
  where `<mode>` is `A`, `B_grid/<eta0>_<decay>` or `v1replay`.
- Sequential; `--resume` skips runs with a completed sidecar row.
- Master CSV `v2/results/svm/svm_v2_master.csv` (fsync per row, `version` column).
- After each run: the hash check (§3) and the **A-mode identity check**: with
  `optimizer: v1`, `test_auprc_last` and every per-round val AUPRC must equal
  v1's CSV bit for bit. Otherwise the copy isn't faithful, and the run is marked
  `fail_identity`.

**`v2/experiments/svm_fix_diagnostics.py`**: §5. Reads v1 CSVs and v2 outputs;
writes only `v2/results/svm/svm_v2_summary.csv` and `v2/results/svm/REPORT.md`.

---

## 3. Reusing the v1 cache and proving equal hashes

- `data_cache.get_preprocessed(ds, seed)` and `get_partition_clients(ds, seed,
  scheme, 0.5|None, 5)` with the default `CACHE_ROOT` (`results/cache`). These
  are the same calls `models/fedavg_svm/run.py:123,131` makes, so the arrays are
  the same. The cache is content-addressed by the sources' SHA. On 2026-12-10 the
  laptop's seed-42 keys equal the existing dirs (e.g.
  `paysim_seed42_454981200d13247e`, `paysim_seed42_iid_-_644db7588b68c86b`), so
  these calls only **read**.
- **Caveat:** if a seed's cache entry is missing on the run machine,
  `get_preprocessed` *builds* it into `results/cache/`. That is the same
  deterministic entry v1 built, but it is a write outside `v2/`. The runner
  therefore checks first that every needed manifest exists and refuses to start
  otherwise (no silent build). The laptop has seed 42 only.
- Proof, per run: (1) v2 `data_hash` / `partition_hash` == the cache's (the same
  check as `verify_hashes`, by calling `verify_hashes.verify(logs_root=<v2 logs>,
  expect_seed=N)` read-only), and (2) == the v1 summary row for the same cell in
  `results/seeds/seed<N>/logs/<ds>/svm/svm_*.csv` (and, for seed 42, also
  `results/logs/`). Mismatch → `fail_hash`, reported, never overwritten.

---

## 4. Options, grid and compute

### 4.1 Options (the author picks)

| | v2 runs per seed | What it answers |
|---|---|---|
| **A** | 11 (optimizer v1, select best) | Removes the round-20 phase lottery. Trajectories are bit-identical to v1, so `test_auprc_last` reproduces v1 exactly. The near-cycles stay. |
| **B** | 11 × grid (optimizer v2) + the 11 A-mode runs as the "old" baseline with weight traces | Removes the cause (step reset, replayed order, last-iterate jumps). |
| **C** | 0 | Limitation paragraph only. The §1 measurements above (8/10, Pearson 0.985) are already enough to support it. |

**Recommendation: B, with last round kept as the primary metric for every
model (consistency option ii, Q1).** Reasons: (1) the book and LR/FFD/BERT all
report the last round (`content.typ:1324,1515`). (2) If B removes the
oscillation, last ≈ best, so the SVM no longer needs a selection rule the
other models lack. B then *shows* the fix works instead of hiding it.
(3) A alone fixes reporting for SVM only, creating the inconsistency Q1 is
about. Whether B actually removes the oscillation is exactly what §5 measures.

### 4.2 Tuning on central validation (Option B)

GBM's `n_iter` is chosen **per cell** on the server's central validation set
(`content.typ:1436`). The like-for-like version for SVM:

- **B1 (recommended), per cell:** for every (dataset, condition, arm, seed),
  run each grid point as a full 20-round FL run. Pick the point with the highest
  val AUPRC under the primary metric (last-round val if Q1 = ii, best-round val
  if Q1 = i). Ties → smaller η₀, then smaller decay. Test only the winner (all
  points' test values are still logged, flagged `selected=0`, never used for
  selection). Report the chosen (η₀, decay) per cell.
- **B2, one setting per dataset:** choose on seed 42 by mean val AUPRC over that
  dataset's FL cells, then fix it for all 10 seeds. Cheaper to describe, but it
  makes seed 42 the tuning seed.

**Grid.** The prompt's grid is η₀ ∈ {1e-4, 1e-3, 1e-2} × decay ∈ {0, 0.1, 0.5}.
v1's in-round step runs from 10 down to:

| seed 42, end of a round (5 epochs) | η range across clients |
|---|---|
| PaySim IID / non-IID | 0.0022 / 0.0009–0.57 |
| ULB IID / non-IID | 0.050 / 0.017–0.36 |
| BAF IID / non-IID | 0.014 / 0.005–0.32 |

So η₀ = 1e-2 is already at or below v1's *smallest* step, and on ULB every grid
point is below it. That may make SVM learn too slowly in 20 rounds there.
**Proposed grid:** add **η₀ = 1e-1** → 4 × 3 = **12 points** (Q4).

### 4.3 Compute estimate

Measured from the v1 sweep masters, 10 seeds, FL SVM cells (wall time, Ray
start-up included):

| cell group | median per run | max |
|---|---|---|
| PaySim IID | 56 s | 175 s |
| PaySim non-IID | 71 s | 286 s |
| ULB (all 4) | 20 s | 22 s |
| BAF (all 3) | 31 s | 53 s |
| **11 cells, one seed** | **≈ 426 s ≈ 7 min** | |

`average=True` adds an unmeasured overhead. A 2-cell timing probe (PaySim IID
no-SMOTE, seed 42, one grid point, plus its A-mode twin) runs before the
full launch, and the estimate is updated from it.

| Scope | A | B, 9-point grid | B, 12-point grid |
|---|---|---|---|
| seed 42 only | 7 min | 7 + 64 min ≈ **1.2 h** | 7 + 85 min ≈ **1.5 h** |
| all 10 seeds | 71 min | 71 min + 10.7 h ≈ **11.9 h** | 71 min + 14.2 h ≈ **15.4 h** |
| + determinism repeat (2 cells, 2×) | +3 min | +3 min | +3 min |

If ASGD costs 1.3×, the B column grows by about 30 %. These are CPU-only runs
(`num_cpus: 2` per client, `experiments/sweep_resources.yaml:30`), sequential,
with no GPU. They can run beside other work but not beside another Ray-based
sweep in the same account (port clash seen 2026-11-27).

---

## 5. Verification plan (`svm_fix_diagnostics.py`)

All numbers come from runs, none are asserted. For each v1 vs v2 comparison
the "old" side is the A-mode run, whose identity to v1 is checked bit for bit.

1. **Loop detector.** For each run, take the per-round global `(w, b)` trace.
   Report three things for p ∈ {1..8} over rounds 11–20:
   - exact cycle: max‖θ_r − θ_{r−p}‖ < 1e-12, as the prompt asks;
   - near cycle: max‖θ_r − θ_{r−p}‖ / ‖θ_r‖ < 1e-3;
   - the val-AUPRC near cycle at \|Δ\| < 1e-3 (matches §1).
   p = 1 ("fixed point") and p ≥ 2 ("oscillating") are counted separately,
   because a fixed point is the desired outcome with SMOTE. Report the share of
   runs per cell, old vs new.
2. **Seed spread.** Population std of test AUPRC over the 10 seeds, old vs new,
   for PaySim IID and BAF non-IID (both arms), and for the other cells as
   context. v1 baselines: PaySim IID no-SMOTE 0.129, SMOTE 0.012; BAF non-IID
   no-SMOTE 0.0079, SMOTE 0.0120.
3. **Last-vs-best gap.** `test_auprc_last − test_auprc_best` per run, and
   `val_last − val_best`.
4. **Round-to-round swing.** Mean \|val_r − val_{r−1}\| over r = 2..20 (and
   r = 11..20). v1 BAF IID no-SMOTE 10-seed mean is 0.0068.
5. **Hash check.** Per run, as in §3. Then `python -m experiments.verify_hashes`
   (frozen record) and `--seed N` for each seed run must still print
   96 passed / 0 failures.
6. **Determinism.** Two cells (PaySim IID no-SMOTE and BAF non-IID SMOTE,
   seed 42, B mode at the selected point) run twice; the traces must be
   bit-identical.
7. **Freeze check**, pasted verbatim into REPORT.md (§6).

Output: `v2/results/svm/svm_v2_summary.csv` (one row per cell × seed, `version`
column, v1 and v2 values side by side) and `v2/results/svm/REPORT.md`. Nothing
is merged into v1 files.

---

## 6. Freeze check

Run at every checkpoint (after copying, after implementing, after each launch,
before the report):

```
git status --porcelain -- models experiments results data   # must print nothing (no M/D/??)
git diff --stat -- models experiments results data           # must be empty
python -m experiments.verify_hashes                          # 96 passed, 0 unverified, 0 failures
git status --porcelain                                       # new paths only under v2/
```

**Baseline, laptop, 2026-12-10 (before any v2 file existed):**
- `git status --porcelain -- models experiments results data` → empty.
- `git diff --stat` on those paths → empty.
- `python -m experiments.verify_hashes` → child==cache 96, unverified 0,
  failures 0, `=== OK ===`. `--seed 42` → the same. The cache dir listing
  checksum was identical before and after (no cache writes).
- Pre-existing changes elsewhere in the tree (`buku/`, `analysis/`,
  `CLAUDE.md`, `docs/`, `tests/`, …) are the author's and outside this work.

---

## 7. Open questions (the author decides)

1. **Best-round consistency across FL models.** v1 LR/FFD/BERT test only the
   last round (`fedavg_lr/server.py:127`, `ffd/server.py:107`,
   `bert_fraud/server.py:114`), and the book says so (`content.typ:1324,1515`).
   (i) Also rerun LR (and FFD) in `v2/` with only the best-round snapshot added.
   (ii) Keep last round as the primary metric for all models; best round is a
   v2-only secondary metric. **Recommended: (ii) together with Option B.**
   This must be coordinated with `v2/PLAN-ft.md`, which doesn't exist yet. Its
   prompt (`claude/claude-code-prompt-ft-transformer-fix.md`) isn't in the repo
   either; where is it?
2. **Option A / B / C.**
3. **Tuning scheme:** B1 per cell (recommended) or B2 one setting per dataset
   chosen on seed 42?
4. **Grid:** the prompt's 9 points, or 12 with η₀ = 1e-1 (§4.2)?
5. **Seeds:** seed 42 only, or all 10 seeds? The book now works with 10 seeds,
   and §5.2 needs 10 anyway for two cells. Recommended: all 10 (≈ 15 h for B-12).
6. **Machine:** which box is "tmux `TA_Deo`", gbit or the VM? It must have the
   cache for every seed run (the runner refuses to build one). The laptop has
   the seed-42 cache, so a seed-42-only run could be done here.
7. **.gitignore.** `results/*` is anchored to the top-level `results/`, so it
   doesn't cover `v2/results/`. `*.csv`, `*.joblib` and `*.log` are covered by
   extension, but `manifest.json` (written by `persist_run`), `completion`-style
   JSON and `REPORT.md` are not. Options: add one line `v2/results/` (with
   `!v2/results/svm/REPORT.md` if you want the report tracked), or leave it.
   I won't edit `.gitignore` without your answer.
8. **Snippet vs v1 epoch budget:** OK to keep 5 SGD epochs per round
   (`max_iter: 5`) rather than the snippet's `max_iter=local_epochs` (1)?
9. **Ablation.** B changes three things at once (order, averaging, schedule),
   so a penguji may ask which one matters. An optional ablation at the selected
   point (b only, b+c, b+c+d) on seed 42 costs 3 × 7 min. Include it?
10. **Downstream.** RQ3 SHAP, the 10-seed ranking (`analysis/ranking`) and
    `mean10` all read v1 SVM models and values. v2 leaves them alone unless you
    ask; the book would cite v1 and v2 side by side as stated.
11. **Thesis wording (after the numbers).** With Option A or (i), lines 1324,
    1444 and 1515 must change from "putaran terakhir" for SVM. With B + (ii),
    only the SVM paragraph (§3.4.4, ~1432) and the hyperparameter table (~1478,
    + η₀, decay, average) change. Bib to add after verification:
    `li2020convergence`, `pedregosa2011scikit`. Reuse `mcmahan2023fedavg`. I'll
    read `panduan-gaya-penulisan.md` before writing any prose.
12. **Repo rule vs prompt timing.** `CLAUDE.md` ("Documentation ships with the
    code — same change, not later") calls a code change without a matching
    `buku/` update incomplete. The prompt (§4) puts thesis edits after you
    approve the numbers. v2 doesn't replace v1 in the pipeline, so I read it as
    "v2 code lands with `v2/README.md` only; `buku/` follows the numbers". Is
    that right?
13. **Stale note in `CLAUDE.md`.** It says "§3.3.4 and §3.4.4 say the final model
    is chosen by the best validation AUPRC … flagged to the author". The book no
    longer says that (`content.typ:1324,1444,1515`), so the note is out of date.
    I won't edit `CLAUDE.md` (it's a shared file); flagged only.

Runner behaviour follows `CLAUDE.md` "No silent successes": a missing cache
entry, a hash mismatch, a v1-identity mismatch or a run without a sidecar row
fails loudly, naming the path, and is never counted as success.
