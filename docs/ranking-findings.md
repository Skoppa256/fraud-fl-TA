# Ranking the six models across blocks: working notes (2026-12-10)

English working notes, not thesis prose. Every number is read from `results/ranking/`
(made by `analysis/ranking/rank_models.py`; GBM replay by `analysis/ranking/gbm_saturation.py`).
Expectations stated before computing: `docs/predictions-ranking.md`.

## Data facts

- `results/seeds/_bundle/metrics_long.csv` has 1,080 rows: 960 `ok` (10 seeds × 96 cells)
  and 120 `not_run`. The 120 are the 2 BAF SMOTE blocks that SMOTE cannot change
  (centralized, IID) × 6 models × 10 seeds. No `ok` row lacks `test_auprc`.
- Seed 42's `test_auprc` equals `results/seeds/seed42/clean_summary.csv` (what
  `analysis/book_numbers.py --seed 42` reads; `--check` finds 0 cells differing from
  the book) in all 96 cells, difference exactly 0.
- Paired design: one `partition_hash` (federated) or `data_hash` (centralized) per (seed,
  dataset, condition) across all models and both arms, 90 of 90 groups.
- Labels: `xgb` (`tree_ensemble`) only in centralized cells, `fedxgbllr` (`tree_ensemble`)
  only in IID/Non-IID cells. They form one entry, "FedXGBllr".
- Blocks: A 16, B 11 (no SMOTE 6, SMOTE 5), PaySim 6, ULB 6, BAF 4. Excluded: BAF
  centralized SMOTE and BAF IID SMOTE (not run by design). No block lost to a missing cell.

## Winners per scope

| scope | lowest mean rank [95% CI], P(#1) | smallest max regret (block) |
|---|---|---|
| A (16) | FT-Transformer 2.25 [2.06, 2.63], 0.64 | FedXGBllr 0.097 (BAF IID no SMOTE) |
| B (11) | FT-Transformer 2.09 [1.82, 2.45], 0.94 | FedXGBllr 0.097 (BAF IID no SMOTE) |
| B no SMOTE (6) | FT-Transformer 1.83 [1.67, 2.33], 0.92 | FedXGBllr 0.097 (BAF IID no SMOTE) |
| B SMOTE (5) | GBM 1.40 [1.20, 2.20], 0.91 | GBM 0.026 (ULB IID SMOTE) |
| PaySim (6) | GBM 1.17 [1.00, 1.33], 1.00 | GBM 0.001 (PaySim IID no SMOTE) |
| ULB (6) | FT-Transformer 2.00 [1.50, 2.50], 0.69 | FedXGBllr 0.052 (ULB IID no SMOTE) |
| BAF (4) | FT-Transformer 1.50 [1.00, 2.00], 1.00 | FedXGBllr 0.097 (BAF IID no SMOTE) |

Full order, scope B (mean rank / max regret): FT-Transformer 2.09 / 0.222, GBM 2.55 /
0.194, FedXGBllr 2.55 / 0.097, FFD 3.27 / 0.238, LR 4.73 / 0.362, SVM 5.82 / 0.527.
GBM and FedXGBllr tie exactly on mean rank in B.

Per arm (B): no SMOTE FT-Transformer 1.83, FFD 2.50, FedXGBllr 2.83, GBM 3.50, LR 4.50,
SVM 5.83; SMOTE GBM 1.40, FedXGBllr 2.20, FT-Transformer 2.40, FFD 4.20, LR 5.00,
SVM 5.80. GBM goes from 4th to 1st with SMOTE and FFD from 2nd to 4th.

FT-Transformer is never worse than 3rd in any of the 16 blocks (worst rank 3), but its
max regret is 0.222 (PaySim Non-IID no SMOTE: 0.775 against GBM's 0.996). FedXGBllr is
never worse than 4th and never more than 10% below the best (0 blocks with regret > 10%).

**Per-seed worst case (scope B).** Each model's worst block per seed, then across seeds:
FedXGBllr 0.100–0.280 (median 0.134), GBM 0.168–0.249 (0.196), FT-Transformer
0.145–0.700 (0.212), FFD 0.211–0.718 (0.239), LR 0.345–0.402, SVM 0.371–0.706.
FedXGBllr has the smallest per-seed worst case in 9 of 10 seeds (GBM in seed 2). FFD's
per-seed worst reaches 0.63–0.72 on seeds 2, 3 and 42, FT-Transformer's 0.68–0.70 on seeds
2 and 42 (0.52 on seed 7), from BAF Non-IID SMOTE or PaySim Non-IID; the seed mean dilutes them.

**Two kinds of uncertainty.** P(#1) and the intervals resample seeds only: they say how
sure the ranking is for these 16 blocks. The across-block tests below ask whether the
ranking would hold for other blocks, and there the top four cannot be separated.

## Friedman, Nemenyi, Wilcoxon–Holm (blocks not independent: descriptive)

- A: χ²_F = 48.82, Iman–Davenport F(5, 75) = 23.49, p = 4.0e-14. CD = 1.885
  (q = 2.850, k = 6, N = 16). Nemenyi separates LR from FT-Transformer, GBM and
  FedXGBllr; SVM from FFD, FT-Transformer, GBM and FedXGBllr. Nothing among the top four.
- B: χ²_F = 33.75, F(5, 50) = 15.89, p = 2.4e-9. CD = 2.274 (N = 11). Nemenyi separates
  LR from FT-Transformer; SVM from FFD, FT-Transformer, GBM and FedXGBllr.
- Wilcoxon–Holm, A: every pair involving LR or SVM is separated (p_Holm ≤ 0.021), and
  FFD < FT-Transformer (p_Holm 0.008). FFD–GBM, FFD–FedXGBllr, FT–GBM, FT–FedXGBllr
  and GBM–FedXGBllr are not (p_Holm 0.145–0.562).
- Wilcoxon–Holm, B: LR–SVM, LR–FFD, LR–FT, LR–FedXGBllr, SVM–FFD, SVM–FT,
  SVM–FedXGBllr and FFD–FT are separated (p_Holm 0.015–0.039). LR–GBM (0.111) and
  SVM–GBM (0.068) are not; nor any pair among FFD, GBM, FedXGBllr, FT except FFD–FT.
- Wilcoxon–Holm is the more sensitive here: it separates LR–SVM and FFD–FT, which
  Nemenyi cannot.

## Within a block (10 seeds, Holm over 15 pairs)

PaySim blocks are almost fully ordered (12–15 of 15 pairs separable): GBM and FedXGBllr
on top (one pair unseparated in PaySim IID no SMOTE and Non-IID no SMOTE), then
FT-Transformer, FFD, LR, SVM. ULB is the least separable: ULB Non-IID no SMOTE has 4
separable pairs, ULB Non-IID SMOTE 6. BAF Non-IID SMOTE has 5:
{GBM, FedXGBllr, FT-Transformer} > {FedXGBllr, FT-Transformer, LR} > {LR, FFD} >
{FFD, SVM}. BAF IID no SMOTE is fully ordered (15): FT > FFD > FedXGBllr > LR > GBM > SVM.
Smallest Holm-adjusted p in every block is 0.029, the floor at n = 10.

## Seed 42 against ten seeds

- Mean-rank order, Kendall τ (10-seed vs seed 42): A 0.894, B 0.966, no SMOTE 0.867,
  SMOTE 1.000, PaySim 1.000, ULB 1.000, BAF 0.600.
- Strict flips of the overall order: none in A, B, SMOTE, PaySim or ULB. No SMOTE: FFD/
  FedXGBllr. BAF: FFD/GBM, FFD/FedXGBllr, GBM/FedXGBllr.
- In A, τ < 1 with no strict flip because seed 42 ties FT-Transformer, FedXGBllr and GBM
  at 2.438: the book's seed cannot tell the top three apart.
- 27 block-level rank changes in scope A (`results/ranking/sensitivity_flips.csv`), in 8 of
  16 blocks, all on ULB and BAF. Largest: ULB Non-IID no SMOTE GBM 4 → 6 under seed 42,
  BAF Non-IID SMOTE FT-Transformer 3 → 5 and SVM 6 → 4, ULB Non-IID SMOTE FFD 4 → 2,
  BAF centralized no SMOTE GBM 4 → 2. PaySim's 6 blocks have identical ranks.
- Seed median vs mean: A τ 1.000; B 0.786 (FFD/FedXGBllr flip). Mean of within-seed ranks
  vs mean: A 0.867 (FT/FedXGBllr flip: FedXGBllr 2.41 < FT 2.46), B 0.966 (no flip).

## Leave one dataset out (top model)

- A: without BAF FedXGBllr (2.08), without PaySim FT-Transformer (1.80), without ULB GBM
  (2.00). Full A: FT-Transformer.
- B: without BAF FT-Transformer (2.25), without PaySim FT-Transformer (1.57), without ULB
  GBM (2.00). Full B: FT-Transformer.
- The top model changes in 3 of 6 leave-outs. FT-Transformer's lead rests on BAF and ULB;
  PaySim alone favours GBM and FedXGBllr.

## GBM worst case (reporting rule)

- GBM's worst rank (6th) in A, B and B no SMOTE is ULB IID no SMOTE: a no-SMOTE ULB
  block and the saturated one-tree case. All 10 seeds' selected client kept 1 tree
  (n_iter_selected = 1), and the replay finds 31–66 test rows at probability exactly 1.0
  (median 40; 35–73 at ≥ 1 − 1e-12, the count in `analysis/10seeds/cache`).
- GBM's max regret in A, B and B no SMOTE (0.194) is BAF IID no SMOTE: not a ULB/PaySim
  block and not saturated. Selected models kept 53–90 trees; 0 test rows at 1.0 in any
  seed (max p 0.979–0.999). There each GBM client sees a fifth of the rows and the winner
  is one client's model, while the averaging models use all five.
- B SMOTE: worst rank and max regret both ULB IID SMOTE (rank 3, regret 0.026); 0 of 10
  one-tree (66–100 trees), 0 rows at 1.0.
- PaySim: worst rank and max regret are PaySim IID no SMOTE (rank 2, regret 0.001); 2 of
  10 seeds one-tree (seeds 2 and 2024), the rest 6–86 trees. Saturated in every seed all the
  same: 1,049–1,230 test rows at probability exactly 1.0 (median 1,224.5), with test AUPRC
  0.991–0.997. So PaySim no SMOTE is saturated but mostly not one-tree, and the saturation
  costs almost nothing there (regret 0.001).
- So P1 is refuted for a reason other than saturation: GBM's worst block is BAF IID, where
  it keeps one client's model trained on a fifth of the data.

## Scorecard (rules in docs/predictions-ranking.md)

| | expectation | verdict | why |
|---|---|---|---|
| P1 | GBM most robust in B | **refuted** | FedXGBllr 0.097 < GBM 0.194; GBM's max regret is BAF IID no SMOTE, not saturation |
| P2 | FFD/FT worst worst case in B, from BAF Non-IID SMOTE | **refuted** | SVM 0.527 and LR 0.362 are the two largest; FFD's and FT's max regrets (0.238, 0.222) come from PaySim Non-IID no SMOTE |
| P3 | best on average ≠ most robust | **confirmed** | B: FT-Transformer vs FedXGBllr (same in A) |
| P4 | GBM, FedXGBllr, FFD not separable by CD in A | **confirmed** | Friedman rejects; gaps 0.250, 0.688, 0.938 < CD 1.885 |

On P2: on seed means FFD's and FT's worst blocks are PaySim Non-IID, but per seed their
worst cases (0.63–0.72) do come from BAF Non-IID SMOTE in some seeds (FFD 3 of 10, FT 3
of 10). The verdict follows the pre-stated rule on seed means.

## Files

`results/ranking/`: block_scores.csv, block_ranks.csv, rank_summary.csv,
friedman_nemenyi.json, wilcoxon_holm_pairs.csv, within_block_groups.csv,
bootstrap_ranks.csv, lodo_ranks.csv, arm_mean_ranks.csv, sensitivity_flips.csv,
per_seed_max_regret.csv, predictions_scorecard.csv, gbm_diagnostics.csv,
gbm_worst_case_flags.csv, gbm_saturation_replay.csv, figs/*.png (EN and ID drafts),
page/*.json. Code: analysis/ranking/{rank_models,gbm_saturation,figs,export_page}.py,
dashboard/. Tests: tests/test_ranking.py.

All 40 GBM replays passed their gates: every client's validation AUPRC matches run.log
to 4 decimals, the winner matches `selected_client`, test AUPRC matches the log within
1e-6, and k* equals `n_iter_selected`.
