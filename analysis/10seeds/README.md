# 10-seed analysis

## BAF Centralized: why seeds 7 and 3 score low on AUPRC

**Finding:** seeds 7 and 3 drew harder test sets. Their models aren't worse.

The 70/15/15 split is stratified, so every seed's test set holds the same 1,654
frauds out of 150,000 rows. What changes is which frauds those are. To measure
how hard each test draw is, one fixed diagnostic model scored every BAF row
out-of-fold (5-fold, `HistGradientBoostingClassifier`; not a thesis model). Each
seed's test set was then scored with it.

- The neutral scorer's AUPRC per test set tracks the six thesis models' mean
  AUPRC: Spearman ρ = 0.82, p = 0.004, n = 10. Seeds 7, 6 and 3 have the three
  hardest test sets.
- The standard deviation across seeds is 0.0035 for test-draw difficulty alone
  and 0.0038 for the models' mean. The test draw accounts for nearly all of the
  seed-to-seed spread.
- An illustration, not the evidence: a fraud counts as "easy" when the scorer
  rates it above a cut-off set by the legit rows' scores. At the top-1% cut-off,
  seed 7's test set has 397 easy frauds and seed 2's has 433, and seed 3's has
  the most legit lookalikes (1,556). The counts depend on the cut-off. At the
  top 0.1%, seeds 3 and 7 have the most lookalikes (172 and 165, against 141–159
  elsewhere), but seed 7's easy-fraud count is average. The cut-off was not
  pre-declared. The threshold-free result is the scorer's AUPRC above.
- The t-SNE shows the three test sets cover the same clusters. The difference
  is a few dozen frauds, too small to see in an embedding.

**What this means:** a single seed's BAF Centralized AUPRC carries about ±0.004
from the test draw alone. Compare models within a seed (paired). Treat
seed-to-seed differences under about 0.01 as noise.

## Files

| File | What it does | Runtime |
|---|---|---|
| `01_oof_scores.py` | out-of-fold scores, per-seed test indices, `cache/oof_by_seed.csv` | ~5 min |
| `02_tsne.py` | easy-fraud counts (`cache/easy_counts.csv`), t-SNE of 11,029 frauds + 20,000 legit | ~10 min |
| `03_plot.py` | `figures/tsne_baf_splits.png`, `figures/testdraw_vs_models.png`, prints ρ | seconds |
| `11_ulb_oof.py` | ULB: out-of-fold HGB scores, per-seed test indices, `cache/ulb_oof_by_seed.csv` | ~1 min |
| `12_ulb_oof_multi.py` | ULB: adds OOF LR and XGBoost scorers, ρ with each model, `cache/ulb_oof_multi_by_seed.csv` | ~2 min |
| `13_ulb_tsne.py` | ULB t-SNE (492 frauds + 20,000 legit + 24 decoys), each seed's test frauds hard / easy, `figures/ulb_tsne_test_draw.png` | ~2 min |
| `14_ulb_testdraw_plot.py` | ULB: each model's AUPRC vs the neutral XGBoost scorer, plus hard frauds vs the 5-model mean, `figures/ulb_testdraw_vs_models.png` | seconds |
| `15_ulb_gbm_boosting.py` | ULB centralized GBM replayed per boosting iteration (none / SMOTE / none + l2 = 1), gated on the logs, `cache/ulb_gbm_boosting.csv` | ~3 min |
| `16_ulb_gbm_iid_clients.py` | ULB IID GBM: every client replayed (trees kept, saturated rows, l2 = 1 variant), gated on run.log and logged test, `cache/ulb_gbm_iid_clients.csv` | ~3 min |
| `17_ulb_fedxgbllr_trees.py` | ULB FedXGBllr (`--condition iid|noniid`, `--smote`): client tree ensembles refit (CPU; ungated approximation), one client / sum of 5 / pooled, `cache/ulb_fedxgbllr_trees[_noniid][_smote].csv` | ~2 min |
| `18_ulb_noniid_partition_plot.py` | Non-IID partitions as stacked bars (rows vs frauds per client), `--dataset ulb|baf|paysim`, `--smote` adds a frauds-after-SMOTE bar (real+synthetic), skipped clients and FFD's top client under SMOTE; `figures/{ulb,baf,paysim}_noniid_partition[_smote].png` | seconds |
| `19_paysim_oof.py` | PaySim: OOF LR and OOF XGBoost scorers over all 6.36M rows, per-seed test indices, ρ with each model, `cache/paysim_oof_by_seed.csv` | ~25 min |
| `20_paysim_tsne.py` | PaySim t-SNE (8,213 frauds + 20,000 legit), each seed's test frauds linear-hard / easy / tree-hard, `figures/paysim_tsne_test_draw.png` | ~3 min |
| `21_paysim_testdraw_plot.py` | PaySim: each model vs its family's neutral scorer, linear-hard count vs LR, FT test vs epoch-20 val, `figures/paysim_testdraw_vs_models.png` | ~1 min |
| `22_smote_tsne.py` | Where SMOTE's synthetic frauds land: t-SNE per dataset (seed 42) + legit share among each synthetic fraud's 5 nearest real rows, `cache/smote_knn.csv`, `figures/smote_tsne.png` (`--replot` from cache) | ~12 min |
| `23_smote_linear_check.py` | Centralized LR seed 42, ULB and PaySim: none / SMOTE / fraud-reweighted, gated on the logs; where hard test frauds sit and how far SMOTE moves them, `cache/smote_linear_check.csv` | ~8 min |

Run the scripts in order from the repo root with the `fraud-fl` env. They read
`data/baf/baf.csv` and `results/seeds/_bundle/metrics_long.csv` and write only
inside this folder. `cache/` holds about 20 MB of `.npy` arrays that `.gitignore`
does not cover. The CSVs are ignored by the `*.csv` rule.

## BAF IID: why SVM's seed ranking differs from the other models

SVM ranks seed 2 lowest and seed 7 high on BAF IID. The other models mostly
follow the test-draw difficulty above. SVM doesn't (ρ = −0.28).

**What SVM is here.** Federated SVM is `SGDClassifier(loss="hinge", alpha=1e-4,
learning_rate="optimal")` with 5 local epochs per round, 20 rounds, FedAvg. The
reported result is the last round's model. Centralized SVM is a different
solver: `LinearSVC` (C = 1, squared hinge loss, solved to convergence).

**Checks** (`04_svm_step_check.py`, `05_svm_weight_check.py`). These replay the
federated loop without Flower, using the repo's own client, server evaluation
and Flower's `aggregate`.

- **The replay is exact.** It reproduces all 10 logged runs: data and partition
  hashes, every round's validation AUPRC, and the final test AUPRC, all within
  1e-16 (`cache/svm_step_check_gate.csv`).
- **The step-size restart is not the cause.** sklearn's `fit()` resets the SGD
  step counter every round. Carrying it across rounds made things worse on
  every seed:
  - the swing per round grew from a median of 0.0069 to 0.0097 (Wilcoxon p = 0.002);
  - the final test AUPRC fell from a median of 0.098 to 0.088 (p = 0.006).
- **The ranking is fragile.** On seed 2, after round 3 the weights change by
  only 2–4% per round (cosine similarity with the previous round ≥ 0.999), yet
  AUPRC jumps by up to 0.03.
- **The model is weak.** Each client's own model scores 0.015–0.10 validation
  AUPRC. Averaging the global weights over rounds steadies the curve, but only
  at about 0.09 test AUPRC (seed 2), against 0.143 for centralized SVM.
- **Each seed has its own level.** Over rounds 11–20, the spread between seeds'
  mean levels (standard deviation 0.0086) is larger than the round-to-round
  noise within a seed (median standard deviation 0.0053). Seeds 2 and 42 are
  low in nearly every round, and seed 7 is high. That level is unrelated to the
  test-draw difficulty (ρ = −0.31, p = 0.38). The reported round 20 follows the
  level (ρ = 0.79), plus noise.

**Data or SGD order? Neither on its own** (`07_svm_seed_cross.py`,
`08_svm_seed_cross_analysis.py`, `figures/svm_seed_cross.png`). Each of the 10
data seeds (split and partition) was crossed with each of the 10 SGD seeds
(`random_state = SGD seed + client_id`), 100 replays. Every diagonal cell
reproduces its logged run (within 1e-16).

| Outcome (100 runs) | Data seed | SGD seed | Interaction |
|---|---|---|---|
| Level, mean test AUPRC over rounds 11–20 | 9% (p = 0.39) | 11% (p = 0.26) | 79% |
| Round-20 test AUPRC (reported) | 12% (p = 0.18) | 10% (p = 0.31) | 77% |

The level depends on the particular pairing of data and SGD order, not on
either one. Data seed 2 scores 0.086 with its own SGD seed but 0.094–0.117 with
the other nine; it is not hard data for SVM. Across the 100 runs the level
ranges from 0.069 to 0.123 (standard deviation 0.0097), about twice the
round-to-round noise within a run (median standard deviation 0.0048). The
logged seed 2 ranks 6th lowest of the 100, and seed 7 ranks 70th.

So a single federated SVM run on BAF IID is a draw from a wide spread, and its
seed ranking says nothing about the seed's data.

Figure: `figures/svm_rounds.png` (`06_plot_svm.py`).

## BAF Non-IID without SMOTE: seeds 2 and 3, and GBM on seed 123

All of this is post hoc: these measures were picked after seeing the results,
from 10 seeds. Treat it as explanation, not confirmation.

**Seeds 2 and 3: most frauds sit on small clients.** The Dirichlet partition
skews labels, not features. Each client's frauds are a random sample of all
frauds, so the t-SNE shows them spread over every region. What differs is which
clients hold them:

- Seed 2: 92% of training frauds sit on clients with 3.1% of the rows.
- Seed 3: 77% sit on clients with 5.4% of the rows.
- Seeds 7 and 5: almost no frauds on small clients.

Under row-weighted FedAvg (LR, SVM), those clients get almost no vote. One
measure, Σ over clients of (client's share of frauds × client's share of rows),
is 0.20 under IID; on Non-IID it is lowest for seeds 2 (0.054) and 3 (0.086).
Across seeds it tracks the IID → Non-IID change in AUPRC for LR (ρ = 0.79,
p = 0.006) and FFD (ρ = 0.85, p = 0.002). It does not track FT-Transformer
(ρ = 0.33) or FedXGBllr (ρ = 0.22).

FFD and FT-Transformer weight clients by rows × local AUPRC, which hands
fraud-dense clients more weight. With their actual final-round weights
(`client_weights.csv`), seed 2's fraud clients get 0.36 of the weight, not
0.05, yet seed 2 is still their worst seed. So for FFD and FT-Transformer the
cause is probably the mismatch between clients, not under-weighting: one client
with 80% fraud is averaged with clients that hold 0.02–1.2% fraud. This is not
tested.

Seed 7 is not hard on Non-IID because of its partition, which is the mildest of
the ten. It is low for LR, FFD and GBM, and LR still follows the test-draw
difficulty (ρ = 0.60), where seed 7 is the hardest.

**GBM on seed 123: the winning client held few frauds.** Best-model selection
keeps the one client model with the highest validation AUPRC (logged in
`sweep/*/run.log`, `[server] round 1 | ... selected_client=`).

- On 9 of 10 seeds the winner is the client with the most frauds.
- On seed 123 the winner was client 2 (48,073 rows, 1,677 frauds, 22% of
  frauds). Its validation AUPRC was 0.1481, against 0.1437 for client 1, which
  had twice the frauds (3,471).
- Across seeds, the winner's fraud count tracks GBM's test AUPRC (ρ = 0.53,
  p = 0.12). Without seed 2 it is ρ = 0.87 (p = 0.002), but dropping that seed
  was a post-hoc choice. Seed 2's winner is the tiny client with 80% fraud.
- GBM scores higher on Non-IID than on IID on every seed (+0.004 to +0.031).
  One client with many frauds beats five clients with ~1,540 each.

Figure: `figures/noniid_partition_tsne.png` (`09_noniid_partition_tsne.py`; it
checks the recomputed partitions against `_bundle/partitions.csv`).
`cache/noniid_fraud_weight.csv` holds the fraud-weight measure per seed.

**Seed 123 on Non-IID: best for the averaging models, worst for GBM.**

- **The partition is close to IID.** By label skew it is the second mildest of
  the ten (Jensen–Shannon 0.0021, fraud-rate standard deviation 0.012; only
  seed 7 is milder). Three quarters of its frauds sit on the two largest
  clients, so its fraud-weight measure (0.327) is the second highest.
- **Its test set is the second easiest** (neutral scorer 0.164).
- **So LR, FFD and FT-Transformer score about what they score on IID**
  (Non-IID − IID: +0.0004, +0.0028, −0.0009), and seed 123 was already near
  the top on IID. SVM's top spot there is the run-to-run spread shown above.
- **GBM picked the wrong client** (`10_gbm_noniid_clients.py`, which replays
  each client's model and scores it on test; per-client validation AUPRC,
  winner and winner's test AUPRC all match the logs):
  - On 9 of 10 seeds the winner is both the client with the most frauds and
    the client with the best test AUPRC.
  - Only seed 123 missed. Client 2 (1,677 frauds) beat client 1 (3,471
    frauds) by 0.0044 validation AUPRC, but client 1 would have scored 0.152
    on test against the winner's 0.145.
  - With client 1, seed 123 would rank 5th of 10 for GBM, not last.
  - The other half of the story is the same mild partition: no client holds
    a large block of frauds (at most 45%), so GBM has no fraud-rich client to
    pick.

The t-SNE figure now includes seed 123 (`--seeds 2 3 7 5 123`).

## BAF Non-IID with SMOTE: seeds 42, 2 and 3

**It is the partition combined with SMOTE.** SMOTE tops each client up to
1 fraud per 100 rows (`sampling_strategy` 0.01). A large client with very few
real frauds therefore gets thousands of synthetic frauds, interpolated between
a handful of real ones. Without SMOTE that client barely matters, because it
holds few frauds. With SMOTE it becomes the dominant voice in the average.

| Seed | Most-amplified client | Real + synthetic frauds | Synthetic per real | Share of rows | FFD weight | FT weight |
|---|---|---|---|---|---|---|
| 42 | c1 | 21 + 3,892 | 185 | 56% | 0.84 | 0.85 |
| 2 | c2 | 57 + 3,027 | 53 | 44% | 0.90 | 0.83 |
| 3 | c2 | 93 + 4,631 | 50 | 68% | 0.90 | 0.49 |
| 4 | c1 | 262 + 4,021 | 15 | 61% | 0.27 | 0.15 |
| 123 | c3 | 2,327 + 1,852 | 1 | 60% | 0.41 | 0.36 |

FFD and FT-Transformer weight clients by rows × local AUPRC, where local AUPRC
is measured on the client's own oversampled training data. Synthetic frauds
packed around a few real ones are easy to fit, so these clients score a local
AUPRC of 0.94–1.00 (FFD on 42, 2, 3; FT on 42) and take 83–90% of the weight.
The global model then becomes the model of the client whose "frauds" are 99%
synthetic. FFD loses 64–71% on these three seeds.

FT-Transformer on seed 3 is the exception that fits: its local AUPRC there was
only 0.10, the client got 0.49 of the weight, and FT lost 25%, not 64–71%. On
seed 4 (15 synthetic per real) the client's local AUPRC was 0.03–0.07, so no
collapse.

LR and SVM weight by rows only. Only seed 42's extreme case (185 synthetic per
real on 56% of the rows) moves LR much: −30%, against −5% and −2% on seeds 2
and 3.

This is the mechanism behind the cliff in `docs/seeds-findings.md`. It is post
hoc: the pre-declared prediction (ρ between amp_max and effect) was not
significant.

**GBM: SMOTE never touches the chosen client.** On all 10 seeds, GBM's test
AUPRC with SMOTE equals its test AUPRC without SMOTE to six decimals. The client
GBM picks always already has at least 1% fraud, so SMOTE adds nothing to it
(`smote_branch = target_met`). GBM's SMOTE column therefore repeats its Tanpa
SMOTE column:

- Seed 42 is high because its winner holds 4,976 real frauds (64% of all).
- Seed 123 is low because of the validation near-tie described above.

## ULB Centralized without SMOTE: seeds 7 and 2024 low, 3 and 6 high

The test draw explains it again, more strongly than on BAF. Each ULB test set
holds only 74 frauds (stratified), so one fraud is 1.35% of recall.

- Neutral scorers (`12_ulb_oof_multi.py`), out-of-fold over all 284,807 rows
  with fixed folds: OOF logistic regression (AUPRC 0.754 on all rows) and OOF
  XGBoost (0.854). Their AUPRC on each seed's test rows tracks the models:
  Spearman ρ with LR 0.98 / 0.92, FFD 0.98 / 0.94, SVM 0.92 / 0.84,
  XGB 0.87 / 0.94, GBM 0.59 / 0.66, FT-Transformer 0.45 / 0.37 (LR / XGBoost
  scorer).
- The scorers are fixed, so their spread is the test draw alone: sd 0.034
  (XGBoost) and 0.046 (LR) across seeds, the same size as the models' own
  spread (0.032–0.046). Nothing else is needed to explain the models' ranking.
- Rank by test-draw ease (LR / XGBoost scorer): seed 3 is 2nd / 1st, seed 6
  3rd / 4th, seed 2 1st / 2nd, seed 7 9th / 10th, seed 2024 10th / 9th.
- 11's HistGradientBoosting scorer is not used: it reaches only 0.67 on ULB
  and disagrees with every model (ρ 0.12–0.53).
- What makes a test set hard: 72 of the 492 frauds are "hard" (both scorers
  rank them below the 100th-highest legit of all 284,807 rows). A test set
  should get 10.8 of them. Seed 7 got 15 and seed 2024 got 14; seeds 2, 3 and
  4 got 8–9. Hard frauds in test vs the models' result: ρ −0.91 (LR, FFD),
  −0.87 (XGB), −0.74 (SVM), −0.60 (GBM), −0.16 (FT-Transformer). Without the
  hard frauds, XGBoost scores 0.95–1.00 on every seed.
- FT-Transformer does not follow because its own training noise is as large as
  the test-draw effect. Centralized FT trains 20 epochs and reports the last
  one. Its validation AUPRC moves 0.029 per epoch on average (FFD: 0.008), and
  the last epoch is the best one on only 2 of 10 seeds. Its validation AUPRC
  does track the validation draw (ρ 0.94 with the OOF XGBoost scorer on the
  validation rows), so it responds to data; the test value is just a noisy
  draw from where the last epoch landed. Seed 4 (FT's lowest) had the hardest
  validation draw of the ten (OOF XGBoost 0.778).
- Picture: `figures/ulb_tsne_test_draw.png`. Easy frauds form one tight
  cluster away from the legit cloud; hard frauds are scattered inside it.
  Seeds 7 and 2024 got more of the scattered ones.
- Chart: `figures/ulb_testdraw_vs_models.png` (one panel per model; 5-model mean
  vs the scorer ρ 0.94, vs hard frauds in test ρ −0.85).

## ULB Centralized with SMOTE

- Test-draw ranking holds: Spearman ρ with the OOF XGBoost scorer is
  0.75–0.93 for all six models (GBM 0.93, XGB 0.90, FFD/SVM 0.85, LR 0.84,
  FT-Transformer 0.75). Seeds 7 and 2024 lowest, seed 3 high, as without SMOTE.
- FT-Transformer joining the others is mostly one seed. Without SMOTE its
  ρ is 0.37, but 0.62 once seed 4 is left out; seed 4 was its outlier (0.733,
  last epoch landed badly) and with SMOTE it scores 0.862. The difference
  between 0.37 and 0.75 over 10 seeds is not significant (Fisher z, p = 0.27).
  SMOTE does steady FT a little: the sd of validation AUPRC over the last five
  epochs falls from 0.021 to 0.012 (per-epoch swing 0.029 → 0.025).
- SMOTE does not raise AUPRC for every model (SMOTE − tanpa SMOTE, 10 seeds):
  GBM +0.067 median, up on 10/10 (Wilcoxon p = 0.002); FT-Transformer +0.032,
  8/10 (p = 0.049); FFD +0.005, LR +0.004, SVM +0.002 (6–7/10, p 0.23–0.38);
  XGB −0.007, 4/10 (p 0.38).
- GBM's gain is a numerical fix, not learning from synthetic frauds
  (`15_ulb_gbm_boosting.py`, seeds 3, 7, 2024; gate: best prefix and its test
  AUPRC match the logs exactly for none and SMOTE).
  - Without SMOTE the logged runs keep n_iter_selected = 1 on every seed.
    Validation AUPRC falls after the first tree (seed 3: 0.742 at 1 tree, 0.582
    at 5, 0.006 at 100). The first tree already puts 53–63 test rows at
    probability exactly 1.0, so they tie.
  - Cause: HistGradientBoosting's leaf value is −Σg/Σh with no hessian floor
    and l2_regularization 0. At the base rate p = 0.0017 each fraud has
    g ≈ −1 and h = p(1−p) ≈ 0.0017, so a leaf of mostly frauds gets a Newton
    step of ≈ 580 × lr 0.1 = 58 logits; sigmoid rounds that to 1.0. SMOTE 1:100
    moves the base rate to ≈ 0.01, so the same leaf gets ≈ 10 logits.
  - Check: no SMOTE but l2_regularization = 1.0 (not a thesis setting) gives
    0.870 / 0.775 / 0.823 test AUPRC on seeds 3 / 7 / 2024, the same as SMOTE
    (0.874 / 0.774 / 0.803) and far above the logged 1-tree model (0.807 /
    0.719 / 0.726), with no saturated rows.
  - XGBoost has min_child_weight = 1 (a hessian floor) and lambda = 1 by
    default, which is why centralized XGB gains nothing from SMOTE, and why
    11's HGB neutral scorer reached only 0.67.

## ULB IID without SMOTE: split or partition? And why GBM / FedXGBllr vary so much

- Still the split. ρ with the OOF XGBoost test-draw scorer: FFD 0.94, GBM
  0.90, FedXGBllr 0.85, LR 0.83, SVM 0.82, FT-Transformer 0.70.
- The IID partition adds almost nothing for LR and FFD: IID − centralized
  median +0.003 (LR) and +0.001 (FFD), every seed within ±0.018, and the
  difference does not follow the test draw (ρ 0.05 / 0.12). SVM −0.018 and
  FT +0.016 are their usual noise.
- Seeds 7 and 2024's partitions are ordinary: clients hold 64–77 and 62–80 of
  the 344 training frauds (all seeds: 53–90; seed 123 is the most uneven and
  scores fine).
- GBM and FedXGBllr lose to centralized (median −0.066 / −0.085 against
  centralized GBM / XGB) and lose most on the hard seeds (−0.15 on both 7 and
  2024). The partition does not make those seeds hard, but these two models
  amplify a hard draw: slope of AUPRC against the neutral scorer is 1.5–1.6,
  against 1.1–1.2 for LR/FFD/SVM and 0.9 for centralized XGB; sd 0.061–0.064
  against 0.042–0.046.
- GBM (`16_ulb_gbm_iid_clients.py`; gates pass on all 10 seeds): the
  winning client is always a 1-tree model (k* = 1 for all 10 winners, 44 of 50
  clients), trained on 60–90 frauds, with a median 62 test rows at probability
  exactly 1. Same saturation as centralized GBM (previous section), but on a
  fifth of the frauds and with no further trees to sort the tied block. With
  l2_regularization = 1.0 (not a thesis setting) the winners keep 56–100 trees,
  score 0.76–0.86 and the sd halves (0.064 → 0.036).
- FedXGBllr (`17_ulb_fedxgbllr_trees.py`; CPU refit, reproduces the tree sums
  recorded in CLAUDE.md for seeds 42 / 123 / 2024 to 4 decimals):
  - medians: centralized XGB 0.837; the FedXGBllr client settings on all rows
    (pooled) 0.806; sum of the five client ensembles 0.749; one client alone
    0.712; logged FedXGBllr 0.750.
  - So the drop has two parts: the client settings (50 trees, alpha 5,
    gamma 5) cost ≈ 0.03, and splitting the 344 frauds over five ensembles
    costs ≈ 0.06 more. A client ensemble trained on ~70 frauds misses more of
    the hard test frauds (slope 1.29 for one client against 1.14 pooled).
  - The CNN adds noise on top: logged − sum5 ranges −0.058 to +0.055 (seed 7
    −0.058, seed 2 +0.054), although its validation AUPRC moves only
    0.0003–0.004 per round. Where it lands is set by its seeded start and the
    first few rounds, not by training.


## ULB IID with SMOTE

- Spread across seeds does not grow overall. sd over the 10 seeds, tanpa SMOTE
  → SMOTE: GBM 0.064 → 0.043, FedXGBllr 0.061 → 0.043, FFD 0.046 → 0.043,
  LR 0.042 → 0.050, SVM 0.046 → 0.050, FT-Transformer 0.033 → 0.042. All 60
  cells: 0.058 → 0.053. The box (IQR) grows only for FT (0.034 → 0.061) and
  LR (0.047 → 0.060); GBM's shrinks (0.036 → 0.022).
- FT's wider box is the test draw, not instability: its ρ with the neutral
  scorer rises 0.70 → 0.93 and its slope 0.73 → 1.07 (now like LR/FFD), while
  its round-to-round noise falls (validation AUPRC sd over the last five rounds
  0.0125 → 0.0051; per-round swing 0.0215 → 0.0170). Its biggest gains are on
  seeds 4 and 2 (+0.09), which stretches the top.
- Seed 4 is where models disagree most with SMOTE (range across the six models
  0.075 → 0.181): FT +0.093, GBM +0.127, FedXGBllr +0.077, but LR −0.032,
  SVM −0.028, FFD −0.018.
- AUPRC change, SMOTE − tanpa SMOTE: GBM +0.103 (10/10, p 0.002), FedXGBllr
  +0.040 (10/10, p 0.002), FT +0.023 (9/10, p 0.006); FFD +0.006 (7/10,
  p 0.19), LR +0.001 (5/10, p 0.85), SVM −0.008 (4/10, p 0.23).
- GBM: same saturation fix as centralized. No-SMOTE GBM with
  l2_regularization = 1.0 (16_ulb_gbm_iid_clients.py) has median 0.800, SMOTE
  GBM 0.809.
- FedXGBllr: its client XGBoost uses base_score 0.5 and min_child_weight 1, so
  it does not saturate; the gain is most likely more frauds per client
  ensemble (≈ 70 real + ≈ 330 synthetic), which the tanpa SMOTE section showed
  is what it lacks. Not tested here.

## ULB Non-IID without SMOTE: seed 1 in FedXGBllr, seed 7 in FT, 2024 everywhere else

- The test draw still leads: ρ with the neutral scorer FFD 0.98, LR 0.94,
  SVM 0.93, FedXGBllr 0.87, FT 0.71, GBM 0.54. Non-IID barely hurts on ULB:
  Non-IID − IID median FFD +0.013, GBM +0.050, FedXGBllr +0.018, FT +0.005,
  LR −0.004, SVM −0.003.
- Partitions: `figures/ulb_noniid_partition.png`. Fraud weight (Σ fraud share
  × row share; IID 0.20) runs from 0.16 (seed 7) and 0.17 (seed 1) to 0.40
  (seed 4). Seed 2024's is 0.34: its frauds sit on its two biggest clients
  (159 on 51% of rows, 116 on 29%), so its partition is benign and its low
  scores are the test draw. FT/FFD final-round weights on ULB follow row share
  closely (fraud weight from logged weights within 0.02 of the row-based one).
- FedXGBllr seed 1 (worst, 0.683) is its CNN, not its trees or partition
  (`17_ulb_fedxgbllr_trees.py --condition noniid`). The plain sum of the five
  client ensembles scores 0.736 (8th of 10; seed 2024 is last at 0.689). On
  9 seeds the CNN lands within −0.012 to +0.030 of that sum; on seed 1 it is
  −0.053. Its validation AUPRC rose 0.847 → 0.885 over rounds 1–3 while test
  ended below the tree sum; test per round is not logged, so where it went
  wrong is not visible. The CNN gave seed 2024 +0.030, lifting it off the
  bottom.
- FT seed 7 (worst, 0.733) = hard test draw (10th of 10) + the most
  concentrated partition: 237 of 344 frauds (69%) on a client with 8% of the
  rows, fraud weight 0.16. FT seed 2024 (5th) = hard draw, benign partition
  (0.34), and +0.048 over its IID run. FT's Non-IID − IID follows its fraud
  weight only loosely (ρ 0.50); its own noise is ±0.06 (seed 6 −0.064 at 0.30).
- FFD's Non-IID − IID follows fraud weight (ρ 0.68 by rows): +0.036/+0.037 on
  seeds 2024 and 4 (frauds on big clients), +0.001 on seed 1.

## ULB Non-IID with SMOTE: seed 1 recovers in FedXGBllr, seed 5 drops in FFD

- FedXGBllr seed 1 (0.683 → 0.777) (`17_ulb_fedxgbllr_trees.py --condition
  noniid --smote`; per-client synthetic counts match the bundle on all seeds):
  the tree sum rises 0.736 → 0.784 (+0.047), and the CNN no longer lands below
  it (gap −0.053 → −0.006). With SMOTE the CNN lands within −0.009 to +0.006
  of the tree sum on 9 seeds (seed 2024 +0.030 again), and FedXGBllr follows
  the test draw almost exactly (ρ 0.99). Seed 1 ends 7th, where its test draw
  puts it.
- FFD seed 5 (0.789 → 0.694, worst). Seed 5's client 2 holds 94% of the rows
  and gets 0.96 of FFD's weight with or without SMOTE, so FFD seed 5 is in
  effect that client's model. SMOTE gives it 1,772 synthetic frauds from 93
  real ones; the weight-averaged synthetic share of frauds is 0.915, the
  highest of the ten seeds (others 0.66–0.85; ρ with FFD's SMOTE change
  −0.54). Its local AUPRC rises 0.81 → 0.97 on its own oversampled data, while
  FFD's validation AUPRC peaks at round 6 (0.792) and falls every round after
  to 0.763 at round 20 (without SMOTE it climbs to 0.833 and stays). The last
  round is reported. Unlike BAF, no weight flip is involved: the weights barely
  move. FT on the same seed is unchanged (+0.001), so it is FFD-specific.
- Does SMOTE help (SMOTE − tanpa SMOTE): FedXGBllr +0.023 (10/10, p 0.002);
  GBM +0.056 (6/10, p 0.039; exactly 0 on seeds 5 and 7, where the winner is a
  target_met client with no synthetic rows); FT +0.012 (7/10, p 0.38); FFD
  +0.009 (7/10, p 0.49); LR −0.013 (4/10, p 0.13); SVM −0.012 (2/10, p 0.16).
- LR seed 2 −0.113: client 3 has 39% of the rows and 10 real + 775 synthetic
  frauds (amp 77.5), the BAF seed 42 pattern. But seed 1's client 2 (43% of the
  rows, amp 77) leaves LR unchanged (+0.006), so amplification on a big client
  is not enough by itself; not explained.

## PaySim Centralized without SMOTE: 42 and 2 worst for LR/SVM/FFD; FT

- It is the split, for LR almost exactly. An out-of-fold logistic regression
  (same C = 1, max_iter 1000, fixed folds; `19_paysim_oof.py`) scored on each
  seed's test rows reproduces the thesis LR: seed 42 0.6033 vs 0.6028, seed 2
  0.6139 vs 0.6138; ρ 0.99 with LR, 0.93 with SVM, 0.78 with FFD.
- "Hard" depends on the model family. 3,029 of the 8,213 frauds (37%) are
  hard for a linear model (OOF LR below the 5,000th-highest legit): small
  frauds (median amount 99,794 vs 1,051,018 for the rest). A test set should
  get 454; seed 2 got 480, seed 5 478, seed 42 477 (ρ with LR −0.89). For
  trees only 185 frauds are hard (184 of them also linear-hard), about 28 per
  test set, so the tree models sit at 0.985–0.998 with sd 0.0015–0.0027. The
  OOF XGBoost scorer tracks centralized XGB (ρ 0.84) with its own order (2024
  and 42 hardest) and does not track LR (0.07).
- FT-Transformer is not about the split: its test AUPRC equals its epoch-20
  validation AUPRC (Pearson 1.00). Validation AUPRC moves 0.038 per epoch and
  falls by more than 0.1 in 7 of 190 epoch steps; seeds 2 and 123 took one of
  those falls at epoch 20 (0.854 → 0.549 and 0.845 → 0.583), hence test 0.541
  and 0.568. Seed 42's epoch 20 landed normally (0.841 → test 0.830). FFD has
  no such drops and its epoch 20 is its best on all 10 seeds.
- Pictures: `figures/paysim_tsne_test_draw.png` (linear-hard frauds are the small-amount
  half of each fraud cluster; tree-hard ones are a few scattered points) and
  `figures/paysim_testdraw_vs_models.png`.

## PaySim Centralized with SMOTE

- LR/SVM ranking is still the test draw: ρ with the OOF LR scorer 0.85 (LR)
  and 0.98 (SVM); seed 42 is last for LR, SVM and FFD again.
- FT-Transformer's new bad seeds (3, 7, 6) are still last-epoch luck, but
  much smaller: test vs epoch-20 validation Pearson 0.96; per-epoch swing
  0.038 → 0.022; no epoch falls by more than 0.1 (7 of 190 without SMOTE);
  spread across seeds sd 0.126 → 0.024. Seed 3 (worst, 0.856) fell 0.941 →
  0.866 at epoch 20. FT follows neither neutral scorer (ρ −0.54 LR, −0.08 XGB).
- AUPRC change, SMOTE − tanpa SMOTE: FT +0.097 (9/10, p 0.006; +0.386 and
  +0.355 on seeds 2 and 123 where the collapse is gone, +0.081 median on the
  other 8); FFD +0.077 on every seed (+0.066 to +0.084); LR +0.022 on every
  seed (+0.011 to +0.050); GBM +0.0015 (9/10, at the ceiling); XGB 0.000
  (5/10); SVM −0.011 on every seed (−0.007 to −0.016).
- Likely reason the deep models gain here but not on ULB (not tested): PaySim
  has ≈ 5,750 real training frauds, so SMOTE interpolates inside dense fraud
  clusters, and 1:100 raises frauds per batch of 64 from ≈ 0.08 to ≈ 0.64.
  Why LR gains and LinearSVC (squared hinge, C = 1) loses on every seed is not
  explained.

## PaySim IID without SMOTE: federated SVM collapses on 42, 2024, 7, 4, 5

- LR, FFD and the trees behave as centralized: ρ with their family's neutral
  scorer LR 0.90, FFD 0.84, GBM 0.67; IID − centralized LR +0.012, FFD
  +0.004, GBM −0.002, FedXGBllr vs centralized XGB +0.008 (0.991–0.997).
- Federated SVM (SGDClassifier hinge, alpha 1e-4, 5 local epochs,
  learning_rate optimal) scores 0.31–0.67 against 0.61–0.65 for centralized
  LinearSVC; it follows neither the test draw (ρ 0.13) nor its centralized
  run (0.10). Test vs round-20 validation: Pearson 0.98.
- Its rounds lock into a repeating cycle. Each round every client is a fresh
  SGDClassifier started from the global weights, with random_state = seed +
  client id (the same sample order every round) and the step counter reset, so
  the global weights go through the same deterministic map every round. 8 of 10
  seeds settle into an exact cycle by about round 9 (period 1: seeds 7, 123,
  2024; 2: seed 5; 3: seed 42; 4: seed 3; 5: seed 2; 6: seed 1; repeat within
  0.0015 validation AUPRC); seeds 4 and 6 have no period up to 6.
- The reported value is where round 20 falls on that cycle. Seeds 7 and 2024
  are stuck on a bad fixed point (0.353, 0.366); seed 42 cycles 0.458 / 0.340 /
  0.356 and round 20 lands on 0.340, the lowest; seed 5 alternates 0.450 /
  0.531. Which cycle a seed falls into is not explained here (on BAF IID the
  data seed × SGD seed interaction carried 79% of the variance; 07/08).
- FT-Transformer IID: test vs last-round validation Pearson 0.91, swing 0.032
  per round, ρ 0.03 with the test draw: last-round luck again, smaller than
  centralized (sd 0.026).

## PaySim IID with SMOTE: federated SVM stops cycling

- SVM sd across seeds 0.136 → 0.012; all ten seeds score 0.632–0.673 and
  follow the test draw again (ρ 0.96 with the OOF LR scorer).
- The round map still has the same structure (fresh client, same sample
  order, step counter reset), but with SMOTE every seed sits on one fixed point
  from round 1: validation AUPRC is flat across all 20 rounds (seed 4 0.642 in
  every round; seed 1 alternates 0.664 / 0.667). Without SMOTE round 1 was
  0.30–0.56 and seeds then wandered into cycles. Inference, not tested: with
  ≈ 8,900 frauds per client instead of ≈ 1,150, the local fit ends in the same
  place whatever global weights it starts from, so the map has a single fixed
  point and it is a good one.
- Federated SVM with SMOTE beats centralized LinearSVC with SMOTE by
  +0.016 to +0.037 on every seed.
- AUPRC change, SMOTE − tanpa SMOTE: SVM +0.105 (9/10, p 0.004; +0.33 on the
  collapsed seeds), FFD +0.078 (10/10, +0.066 to +0.086), FT +0.048 (10/10,
  +0.028 to +0.102; sd 0.026 → 0.011), LR +0.036 (10/10, +0.025 to +0.053),
  GBM +0.002 (9/10), FedXGBllr +0.0002 (9/10). Every model gains; the trees
  were already at 0.99+.

## PaySim Non-IID without SMOTE

- Partitions: `figures/paysim_noniid_partition.png` (ordered by the OOF LR
  scorer, hardest for linear models at the top). Fraud weight: seed 42 0.045
  (87% of frauds on clients with 7% of the rows; its two big clients, 38% and
  49% of the rows, hold 4 and 2 frauds), seed 6 0.075, seed 7 0.085, the rest
  0.14–0.32.
- LR: still the test draw (ρ 0.94 with the OOF LR scorer; Non-IID − IID median
  −0.004). Seeds 2 and 42 are last for the same reason as centralized.
- FFD follows the partition: Non-IID − IID vs fraud weight ρ 0.99 (seed 42
  −0.103). The mechanism is its weighting (rows × local AUPRC on the client's
  own training data). A big client with a handful of frauds can still score a
  high local AUPRC: on seed 42 client 4 (49% of rows, 2 frauds, local AUPRC
  0.83) gets 0.74 of FFD's weight; seed 7 client 4 (58%, 9 frauds) 0.45; seed 6
  client 2 (49%, 94 frauds) 0.49. Those are FFD's three worst seeds.
- FT uses the same formula but its local AUPRC on seed 42's client 4 is 0.001,
  so that client gets 0.003; FT is not misled there (seed 42 is 9th from
  last-round noise: its last six rounds swing 0.46–0.76). On seed 7 FT's local
  AUPRC for client 4 is 0.39 and it gets 0.42 of the weight; FT collapses to
  0.478 there (last six rounds 0.41–0.70).
- SVM: cycling/drifting rounds again (ρ −0.07 with the test draw); seed 42 just
  settled near 0.60 (last rounds 0.599–0.606), seed 2 near 0.29.
- Trees: GBM's best-model selection keeps one client and every winner holds
  626–4,117 frauds, with validation AUPRC 0.996–0.998; clients with almost no
  frauds score 0.05–0.77 on validation and are never picked (seed 42 clients 2
  and 4: 0.28 and 0.08). On PaySim a tree needs only a few hundred frauds to
  reach 0.99 (only 185 frauds are hard for trees at all). FedXGBllr sd 0.0014,
  Non-IID − IID +0.0001.


## PaySim Non-IID with SMOTE: 42 last everywhere, 7 and 6 low for FFD/FT

- Seed 42: its two big clients (38% and 49% of rows) hold 4 and 2 frauds,
  below SMOTE's 6-fraud floor (`skipped_sparse`), so SMOTE adds nothing where
  the problem is. FFD still gives client 4 (2 frauds) 0.70 of the weight; FT's
  local AUPRC on that client rises 0.001 → 0.505 and its weight 0.003 → 0.667,
  so FT now falls into the same trap (Non-IID SMOTE − tanpa SMOTE −0.039, last).
  LR and SVM are last because seed 42 is also their hardest test draw (ρ 0.87 /
  0.81 with the OOF LR scorer) and the only seed where SMOTE gives them
  nothing (−0.005 each).
- Seeds 7 and 6 (FFD/FT): the BAF amplification pattern. Seed 7's client 4
  (58% of rows) gets 9 real + 25,790 synthetic frauds (amp 2,866) and 0.52–0.54
  of FFD/FT's weight (local AUPRC on its own oversampled data 0.70–0.74). Seed
  6's clients 2 and 3 (49% and 38% of rows) get 94 + 21,827 (amp 232) and
  92 + 16,634 (amp 181) and together 0.85 of the weight. FFD gains nothing on
  seed 7 (−0.0005 vs +0.067 to +0.104 elsewhere apart from 42).
- Spread: SVM sd 0.123 → 0.028 (follows the test draw again, ρ 0.81), FT
  0.110 → 0.078; FFD 0.045 → 0.069 because seeds 42 and 7 are left behind.
- AUPRC change, SMOTE − tanpa SMOTE: SVM +0.170, FT +0.119, FFD +0.073,
  LR +0.030 (each 9/10, p 0.004); GBM 0.000 (5/10), FedXGBllr +0.0002 (7/10).
  Same picture as IID, except seed 42 gains nothing for any model.
- Picture: `figures/paysim_noniid_partition_smote.png` (third bar per seed: each
  client's real + synthetic frauds after SMOTE).
- Picture: `figures/baf_noniid_partition_smote.png`. On seeds 42, 3 and 2 the
  client FFD trusts most under SMOTE is the amplified one (21 + 3,892,
  93 + 4,631, 57 + 3,027; local AUPRC 0.94–1.00, weight 0.84–0.90). On the
  other seven seeds FFD's top client has local AUPRC 0.06–0.36 and weight
  0.29–0.67, and no client is amplified more than 15×.
- Picture: `figures/ulb_noniid_partition_smote.png` (the ULB charts now list LR
  and FFD ranks too). On ULB, FFD's top client has local AUPRC 0.79–0.97 on
  every seed, so local AUPRC does not separate clients and FFD's weights stay
  close to row share; there is no BAF-style flip. Seed 5's client 2 (94% of
  rows, 93 + 1,772) gets 0.96 with or without SMOTE.

## Across datasets: does SMOTE only help PaySim?

`cache/smote_effect_all.csv` (written by an inline script; columns: median
tanpa SMOTE AUPRC, median Δ, median relative Δ, median Δ / (1 − AUPRC tanpa
SMOTE), seeds improved, Wilcoxon p). Verdict per model × condition cell
(Wilcoxon p < 0.05, uncorrected):

| dataset | helps | hurts | no effect | cells |
|---|---|---|---|---|
| PaySim | 14 | 1 (centralized SVM) | 3 (XGB centralized, GBM and FedXGBllr Non-IID, all at 0.99+) | 18 |
| ULB | 7 (GBM ×3, FedXGBllr ×2, FT ×2) | 0 | 11 (every LR, SVM, FFD cell) | 18 |
| BAF | 0 | 3 (FFD, SVM, FedXGBllr Non-IID) | 3 | 6 (only Non-IID has a SMOTE arm) |

With n = 10 the smallest exact Wilcoxon p is 0.002, so a Holm correction over
42 cells removes every cell; report effect size and seeds improved alongside p.

Dataset properties (results/seeds/_bundle/partitions.csv; typology and overlap
from analysis/separability/separability_summary.csv, frozen, read only):

| | ULB | BAF | PaySim |
|---|---|---|---|
| real training frauds | 344 | 7,720 | 5,749 |
| prevalence | 0.17% | 1.10% | 0.13% |
| synthetic per real (IID, median) | 4.8 | 0 (arm not run; prevalence above 1:100) | 6.7 |
| clients SMOTE skips or finds at target (Non-IID) | 16/50 | 27/50 | 14/50 |
| safe / rare+outlier minority | 71.5% / 18.6% | 0.3% / 93.1% | 57.6% / 31.8% |
| N1 / N3 (lower = cleaner) | 0.128 / 0.073 | 0.422 / 0.295 | 0.076 / 0.046 |
| median AUPRC tanpa SMOTE, LR/SVM/FFD | 0.74–0.81 | 0.12–0.16 | 0.49–0.81 |

Reading: SMOTE helps where it (1) actually runs, (2) has enough real frauds in
coherent regions that interpolation stays in fraud territory, and (3) the model
has headroom it can use. PaySim meets all three; ULB meets (1) and (2) but its
misses are the scattered hard frauds that interpolation cannot reach, so only
models with a numerical or batch-level fraud shortage gain; BAF fails (1) in
IID/centralized and (2) everywhere (93% rare/outlier), and in Non-IID it only
synthesizes on fraud-poor clients.

### Cause (2) measured: where synthetic frauds land (`22_smote_tsne.py`)

Legit share among the 5 nearest real training rows (full standardized feature
space, seed 42, up to 3,000 points):

| panel | synthetic frauds | real frauds |
|---|---|---|
| ULB, centralized SMOTE as run | 17% | 25% |
| PaySim, centralized SMOTE as run | 22% | 26% |
| BAF, forced 5 synthetic per real (not a thesis run) | 68% | 93% |
| BAF, Non-IID seed 42 client 1 as run (21 + 3,892) | 79% | 93% |

On ULB and PaySim synthetic frauds sit among real frauds; on BAF they sit among
legit rows, because BAF's real frauds already do (93% legit neighbours, the
same fact as the 93.1% rare+outlier in separability_summary.csv). The seed-42
client's synthetic frauds form stars in the t-SNE: 3,892 points interpolated
between 21 seeds. ULB passes this test but still gains little for LR/SVM/FFD:
its misses are the scattered hard frauds (13_ulb_tsne.py), which interpolation
between existing frauds does not reach.

### Why SMOTE does not help ULB's linear models but helps PaySim's (`23_smote_linear_check.py`)

Centralized LR, seed 42; none and SMOTE test AUPRC match the logs.

| | ULB | PaySim |
|---|---|---|
| test AUPRC none / SMOTE / fraud-reweighted, no new points | 0.750 / 0.767 / 0.769 | 0.603 / 0.625 / 0.617 |
| hard test frauds | 11 of 74 | 477 of 1,232 |
| hard frauds: legit share among 5 nearest training rows | 100% | 66% |
| easy frauds: same | 14% | 5% |
| hard frauds: median test legit scored above them, none → SMOTE | 12,938 → 12,900 | 11,188 → 7,329 |
| hard frauds ranked higher with SMOTE | 18% | 88% |
| easy frauds: median legit above, none → SMOTE | 2 → 2 | 10 → 11 |

- ULB: the easy frauds are already caught (2 legit above them), and the hard
  ones have no fraud at all among their 5 nearest neighbours, so neither SMOTE
  nor reweighting moves them. Nothing is left for SMOTE to fix. (Seed 42's
  +0.018 is at the high end; the 10-seed median for centralized LR is +0.004.)
- PaySim: the hard frauds sit in mixed zones (about a third of their
  neighbours are fraud). Giving frauds more weight pushes the boundary into
  those zones: 88% of them move up, by a third of the legit rows above them.
  Reweighting alone gives 0.014 of the 0.022 gain; the synthetic points add the
  rest.
- SMOTE turned ULB's coefficient vector more (cosine 0.925) than PaySim's
  (0.980), so the difference is not how much the boundary moves but whether
  any frauds lie where it moves to.


### What makes a fraud hard (inline profiling; uses the OOF caches)

ULB (72 hard, 420 easy):
- On the eight strongest features (univariate AUC 0.85–0.95: V14, V4, V12,
  V11, V10, V3, V2, V16) easy frauds sit far out (V14 median −7.48, V12
  −6.25, V10 −5.14) while hard frauds sit at legit values (V14 −0.83, V12
  −0.33, V10 −0.11; legit 0.05, 0.14, −0.09). 76% of hard frauds lie inside the
  legit 1st–99th percentile on all top-5 features at once (legit 92%, easy 1%).
  Distance from the legit centre on the top-8 features: legit 2.3, hard 3.2,
  easy 16.1 (legit-sd units). The features are anonymised PCA components, so
  what these transactions are cannot be named; on the recorded features they
  are indistinguishable from legit.

PaySim:
- Fraud signature: the transaction empties the origin account, amount equal to
  oldbalanceOrg > 0. 8,018 of 8,213 frauds have it and 3 of 2,762,196 legit
  TRANSFER/CASH_OUT rows (precision 1.000). No feature gives amount −
  oldbalanceOrg directly; errorBalanceOrig = newbalanceOrig − oldbalanceOrg +
  amount is 0 for 100% of easy frauds but also for 9.2% of legit transfers.
- Linear-hard (2,845 linear-hard only): they have the signature too (99.8%)
  but are small (median amount 105,733 vs 1,051,018 for easy frauds; legit
  median 171,034). An equality is not a linear direction, so LR falls back on
  size: among frauds its score follows amount (Spearman 0.90). Share of frauds
  that are linear-hard by amount band: 96% under 10k, 92% 10–50k, 83% 50–100k,
  70% 100–250k, 34% 250–500k, 7% 0.5–1M, 0.8% above 1M (fraud rate per band
  0.33%, 0.23%, 0.16%, 0.14%, 0.20%, 0.63%, 2.11%).
- Tree-hard (185): 33 lack the signature (79% of them start from a zero
  balance, as do 47% of legit transfers, so there is nothing to empty); 152
  have it but are small CASH_OUTs (median 21,751) whose destination balances
  update normally (errorBalanceDest = 0 for 72%, legit 71%). Why the tree misses
  those 152 is not tested; likely its threshold splits approximate the
  amount = balance equality poorly at small amounts among millions of small
  legit cash-outs.
