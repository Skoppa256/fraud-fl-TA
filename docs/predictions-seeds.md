# Pre-declared predictions: partition metric vs SMOTE effect, 10 seeds

**Written 2026-12-08, before any metric was compared with any outcome.**
Approved by the author the same day, before the analysis. Contrary outcomes are results to
report, not failures.

## What was already known

- Seed 42 in full. It produced the hypothesis, so it cannot confirm it on its own.
- Some seeds show drops of about 70% on BAF Non-IID with SMOTE (the author's remark,
  no seed named).
- Seeds 123 and 2024 were analysed in earlier work, mainly for RQ3.
- The metric values of all 10 seeds (no AUPRC beside them). Outcomes of seeds 1–7 have
  not been looked at.

## Definitions

- **Outcome:** `ln(AUPRC with SMOTE / AUPRC without)` on Non-IID, test AUPRC, one value
  per seed, dataset and model. Negative means SMOTE hurt.
- **Primary metric: `amp_max`, on a log10 scale.** The largest number of synthetic points
  per real fraud row that any client's SMOTE produces.
- **Guard.** The code skips SMOTE on a client with fewer than 6 fraud rows, so that client
  counts as 0. Without this, a client holding 2 frauds would score about 10,900 when
  nothing is synthesised for it (PaySim, seed 42).
- **Slope:** least-squares slope of the outcome on log10(`amp_max`), that is, the change
  per tenfold increase. A paradigm's slope is the mean of its models' slopes.

## The verdict comes from BAF

On BAF, SMOTE does nothing under IID because every client already meets the 1% target.
Under Non-IID it acts only on clients the partition made fraud-poor, so the dose comes
from the partition alone. On ULB and PaySim, SMOTE already acts on every IID client
(median `amp` 4.9 and 6.7). They are reported as replications with the same expected
sign for FFD and BERT, and carry no verdict.

## Predictions

| | Prediction (BAF Non-IID) | Confirmed | Partly | Refuted |
|---|---|---|---|---|
| **H1** | Higher `amp_max`, bigger SMOTE loss, for FFD and BERT | Spearman ρ < 0 with exact two-sided p < 0.05 for both | one of the two | neither |
| **H2** | Size of slope: accuracy-weighted FedAvg (FFD, BERT) > FedAvg (LR, SVM) > tree ensemble (FedXGBllr) > best-model selection (GBM) | full order holds, the FFD/BERT slope is negative, and GBM's slope is under 0.05 in size (about 5% of AUPRC per tenfold) | FFD/BERT steepest and GBM flattest, middle order wrong | anything else |
| **H3** | Generic spread metrics predict worse than `amp_max` | `amp_max` has a larger mean \|ρ\| over FFD and BERT than all six generic metrics | — | any generic metric ties or beats it |
| **H4** | The result does not rest on seed 42 | H1's verdict is unchanged without seed 42 | sign kept, significance lost | sign flips |

H2 uses only seeds where all six models have valid runs, so the models are compared on the
same partitions.

## Rules fixed in advance

- **Invalid runs are excluded, never repaired by hand.** Seven BAF runs (seeds 6 and 7) lost
  clients to out-of-memory kills and still reported success. If they are re-run before the
  analysis, the new values are used. If not, FFD has 9 seeds, BERT 8 and H2 8.
- **Significance line for |ρ|** (p < 0.05): 0.648 at 10 seeds, 0.700 at 9, 0.738 at 8.
- **Primary metric:** p-values as they are. **All others:** exploratory, Benjamini–Hochberg
  adjusted.
- **Identical candidates count once.** Within a dataset, `synth_frac_max` ranks exactly like
  `amp_max`, `min_epv` like `min_n_minority`, and `size_cv` like `size_sd`. The 14 candidates
  are 11 distinct tests.

## Expected weak point

On BAF, two generic metrics already track `amp_max` (Jensen–Shannon 0.71, fraud-rate SD
0.66), so H3's margin may be small. Ten seeds cannot reliably separate two close
correlations: H3 is descriptive.

## Outcomes

Filled in 2026-12-08, after the seven invalid runs were redone, so all 10 seeds count. The
predictions and rules above are unchanged.

- **H1: refuted.** FFD ρ −0.56 (p 0.096), FT-Transformer ρ −0.58 (p 0.088). Right sign, both miss
  p < 0.05.
- **H2: confirmed.** Slopes: accuracy-weighted −0.52, FedAvg −0.07, tree ensemble −0.05, best-model
  0.00. The middle order reverses without seed 42.
- **H3: confirmed.** Mean |ρ| 0.57 against 0.42 for the best generic metrics (fraud-rate SD and
  Jensen–Shannon, tied). For FFD alone, fraud-rate SD is stronger.
- **H4: confirmed, but moot.** H1 is refuted with and without seed 42 (ρ −0.40 and −0.42 without it),
  so the unchanged verdict supports nothing.
- **Replications:** the expected negative sign does not appear on ULB (0.03, 0.14). On PaySim it
  appears for FFD (−0.22) and not FT-Transformer (0.27). None is significant.

Details: `docs/seeds-findings.md`.
