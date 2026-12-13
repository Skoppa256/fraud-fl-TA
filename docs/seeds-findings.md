# Ten-seed findings (working notes, 2026-12-08)

Seeds 1–7, 42, 123, 2024. Every number below comes from `results/seeds/_bundle/`, rebuilt with
`analysis/seeds/build_bundle.py`, then `analyze.py`. Predictions and their rules:
`docs/predictions-seeds.md`. Changes are in test AUPRC unless stated.

## Short version

1. **Seed 42 is not a typical seed.** It drew the most extreme BAF partition of the ten. Its
   −71% for FFD and FT-Transformer is the worst of the ten; the medians are −6.3% and −2.3%.
2. **The main prediction failed.** `amp_max` points the right way on BAF (FFD ρ −0.56, p 0.096;
   FT-Transformer ρ −0.58, p 0.088) but misses p < 0.05, and shows nothing on ULB or PaySim.
3. **The large losses look like a cliff.** On BAF the three seeds with `amp_max` near 50 or
   above are the three worst for both FFD and FT-Transformer. This was seen after the fact.
4. **Several statements in the book hold only at seed 42** (list below).

## Data

960 runs, all valid; 120 cells never run (BAF with SMOTE under centralized and IID is a no-op).
All 60 client partitions were rebuilt from the seed and matched the recorded hashes. All 6,504
logged SMOTE lines match the formula. Seven BAF runs (seeds 6 and 7) had silently lost clients on
gbit and were redone on the VM. The new runs equal the old ones in all 38 rounds before the first
loss. Old files: `results/seeds/_invalid_2026-12-08/`.

- 2026-12-10: seed 7's RQ3 unpacked into `results/seeds/seed7/shap_v2/` (123 of 124 cells; 463 files
  added, none replaced; list and hashes in `results/seeds/_sha256_after_seed7_rq3.txt`). Why: the
  ten-seed means page needed seed 7's RQ3 from files of record, not a scratch copy. Source: the VM's
  tree, which is the PC run with the BAF FT-Transformer IID and Non-IID tanpa SMOTE cells recomputed
  from the retrained models. BAF FT-Transformer Non-IID SMOTE is still running on the VM; its row in
  `shap_summary_v2.csv` is the old invalid value and is excluded (`--rq3-exclude`). Done after the
  ranking's hash check passed (13,724 files unchanged).
- 2026-12-10, 18:50: seed 7's RQ3 completed (124 of 124): the recomputed BAF FT-Transformer Non-IID
  SMOTE cell added (4 files), `shap_summary_v2.csv` and `rq3_main.log` replaced, the PENDING note
  removed. `seed7/shap_v2/` now equals the VM's final tarball (sha256 7fb4eb14…); hashes appended to
  `results/seeds/_sha256_after_seed7_rq3.txt`. No exclusion is needed any more.

## SMOTE on BAF Non-IID, change per seed (%)

| Model | 123 | 6 | 7 | 2024 | 5 | 1 | 4 | 3 | 2 | 42 | median |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `amp_max` | 0.8 | 1.2 | 2.1 | 3.0 | 5.8 | 13 | 15 | 50 | 53 | 185 | |
| GBM | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| FedXGBllr | +0.2 | −3.1 | −2.0 | −3.4 | −2.6 | −4.5 | −4.8 | −2.6 | −19.8 | −7.3 | −3.2 |
| LR | +0.4 | −0.9 | +1.1 | +0.4 | −0.2 | +0.2 | −1.0 | −1.7 | −4.6 | −30.5 | −0.6 |
| SVM | −10.9 | −18.8 | −4.9 | −17.5 | −18.3 | −4.0 | −5.9 | +5.0 | −21.7 | −31.9 | −14.2 |
| FFD | −3.2 | −8.2 | −2.9 | −7.1 | −3.2 | −2.9 | −5.5 | −63.5 | −67.5 | −70.9 | −6.3 |
| FT-Transformer | 0.0 | −1.3 | −3.9 | +0.9 | −0.6 | −3.3 | +3.0 | −25.4 | −64.2 | −70.7 | −2.3 |

## Predictions

| | Verdict | Notes |
|---|---|---|
| H1 `amp_max` tracks the FFD and FT-Transformer loss | **Refuted** | ρ −0.56 (p 0.096) and −0.58 (p 0.088). |
| H2 slope order by paradigm | **Confirmed**, resting on seed 42 | Log AUPRC per tenfold: accuracy-weighted −0.52, FedAvg −0.07, tree ensemble −0.05, best-model 0.00. Without seed 42, FedAvg (+0.01) falls below the tree ensemble (−0.06). |
| H3 beats every generic metric | **Confirmed** (descriptive) | Mean \|ρ\| 0.57 against 0.42 for fraud-rate SD and JS divergence. For FFD alone, fraud-rate SD is stronger (−0.71). |
| H4 does not rest on seed 42 | **Confirmed, but moot** | The rule asks only that H1's verdict stay the same, and it was refuted either way. ρ drops to −0.40 and −0.42. |

`amp_max` does reach p < 0.05 on BAF for LR (ρ −0.81, p 0.007) and FedXGBllr (ρ −0.77, p 0.013).
H1 did not cover those models. LR's effect is within ±5% in nine seeds.

**Replications fail.** ULB: ρ 0.03 (FFD), 0.14 (FT-Transformer). PaySim: −0.22, 0.27. PaySim
seed 7 has the largest `amp_max` of all (2,866×: one client with 9 frauds), and there SMOTE
*raised* FT-Transformer by 65%. Amplification alone does not cause the damage.

## Why the rank test missed a visible pattern (post hoc)

- Seven seeds with `amp_max` up to 15 give FFD changes between −3% and −8%, in no order. Three
  seeds at 50 and above give −64% to −71%. A rank correlation counts the disorder among the seven.
- For FFD a single step between 15× and 50× explains 99% of the variance; a line explains 71%.
- The top three seeds by `amp_max` (2, 3, 42) are the worst three for FFD, FT-Transformer and LR.
  Chance per model: 1 in 120. With three seeds above the step this is a hypothesis for new seeds.
- Few frauds alone is not enough. Seed 1's client with 55 frauds in 77,475 rows (13×) cost FFD 3%.
  Seed 2's client with 57 frauds in 308,541 rows (53×) cost it 68%.

## The weight mechanism

Where losses are large, the mechanism the book describes is visible. The most amplified client's
final-round weight, without and with SMOTE:

| Seed | FFD | FT-Transformer |
|---|---|---|
| 2 | 6% → 90% | 13% → 83% |
| 3 | 7% → 90% | 6% → 49% |
| 42 | 2% → 84% | 3% → 85% |

FT-Transformer at seed 3 gained half the weight and lost 25%, between the two groups. Over all ten
seeds, weight against effect is ρ −0.84 (FFD) and −0.58 (FT-Transformer); `amp_max` against weight
is only 0.38 and 0.41, because below the step weight mostly follows client size. Descriptive.

## Other metrics (exploratory)

- For the SMOTE effect no metric survives Benjamini–Hochberg (170 tests, smallest q 0.14).
- Best for FFD and FT-Transformer on BAF: `n_share_starved`, the share of rows on amplified
  clients (mean |ρ| 0.68, against 0.57 for `amp_max`).
- IID → Non-IID without SMOTE: `n_share_starved` tracks FFD on BAF (ρ −0.94, q 0.037 among that
  outcome's 180 tests). The only adjusted hit among three outcomes, so treat it as a lead.

## Statements in the book that need a look

Nothing in `buku/` was edited. Line numbers are for `content.typ` on 2026-12-08.

| Where | What it says | Ten seeds |
|---|---|---|
| L1965–1972, `tab-4-baf-smote` | Order of BAF losses: best-model, tree ensemble, FedAvg, accuracy-weighted | Full order in 1 of 10 seeds (42). Accuracy-weighted is the worst paradigm in 4. |
| same, and the cumulative-analysis section | About 70% loss for FFD and FT-Transformer | Over 25% in 3 of 10 seeds for each. |
| §"Pengaruh Penanganan Class Imbalance", Non-IID paragraph | SMOTE tends to hurt on PaySim Non-IID | It helps LR, SVM, FFD and FT-Transformer in 9 of 10 seeds each. Seed 42's two largest clients hold 86% of the rows and 4 and 2 frauds, so SMOTE skipped them. |
| `tab-4-iid-noniid` and the text after it | SVM rises 85.4% on PaySim from IID to Non-IID | It falls in 8 of 10, median −12.0%. |
| same | FFD falls 13.7% on PaySim Non-IID | Falls in 4 of 10, median +0.6%. FT-Transformer's fall does hold (9 of 10). |

**What holds:** GBM is untouched by SMOTE on BAF Non-IID in 10 of 10 seeds. FT-Transformer is the
best BAF model without SMOTE (centralized 10, IID 10, Non-IID 8 of 10). SMOTE under IID helps GBM,
FedXGBllr and FT-Transformer on ULB, and FFD, FT-Transformer and LR on PaySim, in at least 9 of 10.
SVM and GBM rise from IID to Non-IID on BAF in 10 of 10. FFD loses AUPRC to SMOTE on BAF Non-IID in
10 of 10, usually by single digits.

## Files

`analysis/seeds/`: `partition_metrics.py`, `build_bundle.py`, `analyze.py`, `export_dashboard.py`,
`dashboard/` (page source). `tests/test_partition_metrics.py`. Dashboard:
https://claude.ai/artifact/R4gVacVUS9KzRgBdRqN7iA (private).
