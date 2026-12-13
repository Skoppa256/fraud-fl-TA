**Written after seeing the 10-seed mean page; these are stated expectations, not blind predictions.**

# Stated expectations: ranking the six models across blocks, 10 seeds

**Written 2026-12-10, before any rank, regret or test was computed.** Approved by the
author the same day, before computing, with scope B set to 11 blocks. Contrary outcomes
are results to report, not failures.

## What was already known

Being honest about this matters, because the predictions are not blind:

- Seed 42 in full (BAB 4).
- The ten-seed means of every BAB 4 table (`analysis/seeds/mean10.py`, page made
  2026-12-10). That includes each model's best federated AUPRC and the BAF order:
  FT-Transformer is first on BAF in 9 of 10 seeds, and the book's BAF order holds
  in 2 of 10.
- The BAF Non-IID SMOTE losses per seed (`docs/seeds-findings.md`): large in
  seeds 2, 3 and 42 and small elsewhere.
- No rank across blocks, regret, Friedman or Wilcoxon result has been computed.

## Data and design (checked 2026-12-10)

- `results/seeds/_bundle/metrics_long.csv` has 1,080 rows: 960 `ok` (10 seeds × 96
  cells) and 120 `not_run`. The 120 are the 2 BAF blocks where SMOTE does nothing
  (centralized and IID), × 6 models × 10 seeds. No `ok` row lacks `test_auprc`.
- The 7 BAF runs that lost clients (seeds 6 and 7) were redone before the bundle
  was built. The bundle carries the new runs.
- Seed 42's `test_auprc` equals `results/seeds/seed42/clean_summary.csv`, the file
  `book_numbers.py --seed 42` reads, in all 96 cells. The difference is exactly 0.
- **The design is paired.** In every (seed, dataset, condition), all models and both
  SMOTE arms share one `partition_hash` (federated) or one `data_hash`
  (centralized). That holds in 90 of 90 groups.
- Labels: `xgb` (paradigm `tree_ensemble`) appears only in centralized cells.
  `fedxgbllr` (also `tree_ensemble`) appears only in IID and Non-IID cells.

## Definitions

- **Score:** test AUPRC.
- **Block:** one (dataset, condition, SMOTE arm). There are 3 × 3 × 2 = 18, minus the
  2 BAF blocks where SMOTE does nothing, so 16.
- **Entries:** LR, SVM, FFD, FT-Transformer, GBM and FedXGBllr. The FedXGBllr entry
  is `xgb` in the centralized blocks, that is, plain XGBoost with K = 1 and no
  aggregation stage.
- **Scopes:**
  - **A.** All 16 blocks.
  - **B.** Federated only (IID and Non-IID): **11 blocks, not the 10 in the
    request.** That is 2 conditions × 2 arms × 3 datasets, minus BAF IID with SMOTE.
    It splits into tanpa SMOTE (6 blocks) and SMOTE (5 blocks).
  - **C.** Per dataset: PaySim 6, ULB 6 and BAF 4 blocks. C is descriptive only.
- **Primary score:** seed-mean AUPRC per (block, entry).
- **Primary ranking:** mean rank in scope B. Rank 1 is best, and ties get average
  ranks.
- **Regret:** 1 − AUPRC / best AUPRC in the block, on seed means. **Max regret** is
  a model's largest regret over a scope's blocks.
- **Missing cells:** a block is ranked only if all six entries have a value, and it is
  then dropped for every model. None is expected to be missing, because all 960 are
  `ok`.

## Predictions (the author's)

| | Prediction | Confirmed | Partly | Refuted |
|---|---|---|---|---|
| **P1** | **GBM is the most robust** (smallest max regret) in scope B, because best-model selection on central validation cannot be corrupted by a poisoned client | GBM has the smallest max regret in B | GBM is second, within 0.02 of the smallest | anything else |
| **P2** | **FFD and FT-Transformer have the worst worst case** in scope B, driven by the BAF Non-IID SMOTE blocks | FFD and FT-Transformer have the two largest max regrets in B, and both come from BAF Non-IID SMOTE | one of the two is in the top two, or both are but a max comes from another block | neither is in the top two |
| **P3** | The best-on-average model and the most robust model are **not the same model** | in B, the entry with the lowest mean rank differs from the entry with the smallest max regret | they differ in A but not in B | the same entry in both A and B |
| **P4** | **GBM, FedXGBllr and FFD cannot be separated** by the Nemenyi critical difference in scope A | all three pairwise mean-rank gaps are below the CD | one or two of the three gaps are below the CD | all three gaps are at or above the CD |

The thresholds for "partly" are my proposal; change them before approving.

**P4 when Friedman does not reject.** Demšar (2006, §3.2.2) runs Nemenyi only after
the Friedman test rejects. If the Iman–Davenport test does not reject in scope A,
nothing is separable by construction, and P4 is recorded as "did not materialize
(Friedman did not reject)", not as confirmed.

## Rules fixed in advance

- **Ties in the verdicts.** Scores are compared at full precision, and values within
  1e-9 count as tied.
  - P1: if GBM ties another entry for the smallest max regret, P1 is "partly".
  - P3: if several entries tie for the lowest mean rank or the smallest max regret,
    the two are "the same model" when any entry is in both tied sets.
- **Fixed constants:**
  - Nemenyi q₀.₀₅ for k = 6 is 2.850 (Demšar 2006, Table 5a).
  - CD = q·√(k(k+1)/(6N)), so 2.850 · √(42 / (6N)).
  - Test of the formula: Demšar's worked example, k = 4 and N = 14, gives
    q = 2.569 and CD = 1.25.
- **Pairwise across blocks:**
  - Wilcoxon signed-rank, two-sided, Holm over the 15 pairs.
  - The smallest exact p is 2/2^N: 3.1e-5 for A (N = 16) and 9.8e-4 for B (N = 11).
- **Within a block:**
  - Wilcoxon across the 10 seeds, Holm over the 15 pairs.
  - The smallest exact two-sided p is 2/1024 = 0.00195. After Holm the smallest
    possible adjusted p is 15 × 0.00195 = 0.029.
  - So a pair separates only when nearly every seed agrees in sign.
- **Bootstrap:** 10,000 resamples of the 10 seeds, with replacement and
  `numpy.random.default_rng(20261210)`. Seed-mean scores, then block ranks, then mean
  ranks, are recomputed in every resample.
- **Labelling:** Friedman and Nemenyi results are labelled "blocks not independent
  (3 datasets); treat as descriptive" everywhere. Leave-one-dataset-out is computed
  for A and B.
- **Not used:** the mean of raw AUPRC across datasets.

## Expected weak point

The BAF blocks dominate the regret, because BAF AUPRC is about 0.15, so a gap of
0.03 there is a 20% regret. On PaySim the same gap is 3%. That is the intended
reading of a worst case. But it means P1 and P2 are decided mostly by BAF, and the
per-seed max regret will show whether that worst case is stable or rests on seeds
2, 3 and 42.
