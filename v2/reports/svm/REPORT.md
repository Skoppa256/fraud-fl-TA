# FedAvg-SVM v2 — v1 vs v2

Generated 2026-12-11 15:05 WIB on `DESKTOP-IDUHKKJ` by `v2/experiments/svm_fix_diagnostics.py`. Plan and decisions: `v2/PLAN-svm.md`.
Repository HEAD at report time: `c61a21bd4d56b5b86ffddc8a492c9f85bda52ed3`.

"old" = A-mode (v1 training unchanged, checked bit for bit against the v1 record). "new" = Option B at the cell's selected point. Primary metric: last round (every model).

## Provenance

| git_head of the runs | v2 code clean | successful runs |
|---|---|---|
| `54c986277c8d92afa9f385cd8d3437bbc3c3365a` | True | 383 |
| `c61a21bd4d56b5b86ffddc8a492c9f85bda52ed3` | True | 22 |

**Warning:** the runs do not all come from one clean commit (see the table).

**Flag (extension once only):** the winner of the extended grid is on an edge again for: PaySim IID SMOTE; PaySim IID tanpa SMOTE; PaySim Non-IID tanpa SMOTE; ULB IID SMOTE; ULB IID tanpa SMOTE; ULB Non-IID tanpa SMOTE. The best point found is used.

## 1. Selected point per cell (seed 42, last-round val AUPRC)

| cell | eta0 | decay | val AUPRC (last) | base-grid winner | extended | points | still on edge |
|---|---|---|---|---|---|---|---|
| PaySim IID SMOTE | 0.01 | 2.5 | 0.6410 | 0.001/0.5 | True | 16 | True |
| PaySim IID tanpa SMOTE | 0.1 | 2.5 | 0.6170 | 0.01/0.5 | True | 16 | True |
| PaySim Non-IID SMOTE | 0.1 | 0.0 | 0.6471 | 0.1/0 | True | 15 | False |
| PaySim Non-IID tanpa SMOTE | 1.0 | 0.5 | 0.6493 | 0.1/0 | True | 15 | True |
| ULB IID SMOTE | 0.01 | 2.5 | 0.6500 | 0.01/0.5 | True | 16 | True |
| ULB IID tanpa SMOTE | 0.1 | 2.5 | 0.6622 | 0.01/0.5 | True | 16 | True |
| ULB Non-IID SMOTE | 0.001 | 0.1 | 0.6464 | 0.001/0.1 | False | 12 | False |
| ULB Non-IID tanpa SMOTE | 0.1 | 2.5 | 0.6415 | 0.01/0.5 | True | 16 | True |
| BAF IID tanpa SMOTE | 0.0001 | 0.1 | 0.1156 | 0.0001/0.1 | True | 15 | False |
| BAF Non-IID SMOTE | 0.0001 | 0.5 | 0.1279 | 0.0001/0.5 | True | 20 | False |
| BAF Non-IID tanpa SMOTE | 0.0001 | 0.0 | 0.1359 | 0.0001/0 | True | 15 | False |

## 2. Test AUPRC (last round) over seeds, old vs new

| cell | n old/new | mean old | mean new | std old | std new | std new/old | mean last−best old | mean last−best new |
|---|---|---|---|---|---|---|---|---|
| PaySim IID SMOTE | 10/10 | 0.6552 | 0.6461 | 0.0115 | 0.0121 | 1.05 | -0.0014 | 0.0000 |
| PaySim IID tanpa SMOTE | 10/10 | 0.5093 | 0.6261 | 0.1294 | 0.0129 | 0.10 | -0.0490 | 0.0000 |
| PaySim Non-IID SMOTE | 10/10 | 0.6480 | 0.6347 | 0.0266 | 0.0057 | 0.22 | -0.0018 | -0.0035 |
| PaySim Non-IID tanpa SMOTE | 10/10 | 0.4714 | 0.5849 | 0.1162 | 0.0538 | 0.46 | -0.0572 | -0.0049 |
| ULB IID SMOTE | 10/10 | 0.7345 | 0.7507 | 0.0477 | 0.0477 | 1.00 | -0.0017 | -0.0017 |
| ULB IID tanpa SMOTE | 10/10 | 0.7411 | 0.7549 | 0.0434 | 0.0397 | 0.92 | -0.0002 | 0.0034 |
| ULB Non-IID SMOTE | 10/10 | 0.7292 | 0.7490 | 0.0414 | 0.0531 | 1.28 | -0.0020 | 0.0025 |
| ULB Non-IID tanpa SMOTE | 10/10 | 0.7359 | 0.7366 | 0.0385 | 0.0531 | 1.38 | -0.0037 | -0.0009 |
| BAF IID tanpa SMOTE | 10/10 | 0.0970 | 0.1147 | 0.0109 | 0.0046 | 0.42 | -0.0109 | -0.0082 |
| BAF Non-IID SMOTE | 10/10 | 0.1053 | 0.1258 | 0.0120 | 0.0074 | 0.62 | -0.0054 | -0.0048 |
| BAF Non-IID tanpa SMOTE | 10/10 | 0.1212 | 0.1267 | 0.0079 | 0.0085 | 1.07 | -0.0018 | -0.0035 |

## 3. Loops and swing, old vs new

Loop columns: runs oscillating (p ≥ 2) / at a fixed point (p = 1) / neither, over rounds 11–20, p ≤ 8. θ-near: ‖Δθ‖/‖θ‖ < 0.001; val: |Δ val AUPRC| < 0.001; exact: max|Δθ| < 1e-12. Swing: mean |val_r − val_(r−1)|.

| cell | exact old | exact new | θ-near old | θ-near new | val old | val new | swing 2–20 old | swing 2–20 new | swing 11–20 old | swing 11–20 new |
|---|---|---|---|---|---|---|---|---|---|---|
| PaySim IID SMOTE | 0/0/10 | 0/0/10 | 2/4/4 | 0/0/10 | 2/8/0 | 0/0/10 | 0.0006 | 0.0014 | 0.0006 | 0.0013 |
| PaySim IID tanpa SMOTE | 0/0/10 | 0/0/10 | 5/0/5 | 0/0/10 | 6/2/2 | 0/1/9 | 0.0489 | 0.0013 | 0.0411 | 0.0006 |
| PaySim Non-IID SMOTE | 0/0/10 | 0/0/10 | 0/6/4 | 0/0/10 | 0/9/1 | 0/0/10 | 0.0004 | 0.0024 | 0.0004 | 0.0024 |
| PaySim Non-IID tanpa SMOTE | 0/0/10 | 0/0/10 | 3/0/7 | 0/0/10 | 3/0/7 | 0/0/10 | 0.0702 | 0.0088 | 0.0711 | 0.0067 |
| ULB IID SMOTE | 0/0/10 | 0/0/10 | 0/0/10 | 0/0/10 | 0/0/10 | 1/1/8 | 0.0030 | 0.0012 | 0.0028 | 0.0007 |
| ULB IID tanpa SMOTE | 0/0/10 | 0/0/10 | 1/0/9 | 0/0/10 | 0/2/8 | 0/0/10 | 0.0016 | 0.0064 | 0.0015 | 0.0038 |
| ULB Non-IID SMOTE | 0/0/10 | 0/0/10 | 0/0/10 | 0/0/10 | 0/0/10 | 0/0/10 | 0.0030 | 0.0016 | 0.0031 | 0.0012 |
| ULB Non-IID tanpa SMOTE | 0/0/10 | 0/0/10 | 0/0/10 | 0/0/10 | 0/0/10 | 0/0/10 | 0.0024 | 0.0081 | 0.0027 | 0.0048 |
| BAF IID tanpa SMOTE | 0/0/10 | 0/0/10 | 0/0/10 | 0/10/0 | 0/0/10 | 5/4/1 | 0.0068 | 0.0010 | 0.0070 | 0.0006 |
| BAF Non-IID SMOTE | 0/0/10 | 0/0/10 | 0/0/10 | 0/10/0 | 1/0/9 | 3/6/1 | 0.0038 | 0.0008 | 0.0038 | 0.0004 |
| BAF Non-IID tanpa SMOTE | 0/0/10 | 0/0/10 | 0/0/10 | 1/5/4 | 1/6/3 | 4/3/3 | 0.0011 | 0.0009 | 0.0009 | 0.0006 |

## 4. Seed spread, focus cells (§5.2 of the plan)

| cell | std old | std new | test AUPRC per seed old | per seed new |
|---|---|---|---|---|
| PaySim IID SMOTE | 0.0115 | 0.0121 | 42:0.632 123:0.658 2024:0.662 1:0.655 2:0.640 3:0.654 4:0.666 5:0.650 6:0.662 7:0.673 | 42:0.622 123:0.647 2024:0.651 1:0.642 2:0.630 3:0.645 4:0.660 5:0.644 6:0.657 7:0.663 |
| PaySim IID tanpa SMOTE | 0.1294 | 0.0129 | 42:0.311 123:0.630 2024:0.329 1:0.641 2:0.614 3:0.577 4:0.425 5:0.518 6:0.667 7:0.381 | 42:0.598 123:0.626 2024:0.631 1:0.627 2:0.611 3:0.627 4:0.641 5:0.622 6:0.638 7:0.641 |
| BAF Non-IID SMOTE | 0.0120 | 0.0074 | 42:0.081 123:0.124 2024:0.103 1:0.117 2:0.092 3:0.112 4:0.108 5:0.099 6:0.101 7:0.116 | 42:0.127 123:0.123 2024:0.138 1:0.134 2:0.116 3:0.133 4:0.127 5:0.114 6:0.127 7:0.118 |
| BAF Non-IID tanpa SMOTE | 0.0079 | 0.0085 | 42:0.119 123:0.139 2024:0.125 1:0.121 2:0.118 3:0.106 4:0.115 5:0.122 6:0.125 7:0.122 | 42:0.133 123:0.119 2024:0.137 1:0.132 2:0.132 3:0.131 4:0.129 5:0.110 6:0.129 7:0.114 |

## 5. Ablation, seed 42 (test AUPRC last round / swing 2–20 / val loop p)

| cell | v1 | b | b+c | b+c+d (selected) |
|---|---|---|---|---|
| PaySim IID SMOTE | 0.6324 / 0.0001 / 1 | 0.6300 / 0.0022 / – | 0.6333 / 0.0024 / – | 0.6224 / 0.0014 / – |
| PaySim IID tanpa SMOTE | 0.3112 / 0.0875 / 3 | 0.4196 / 0.0761 / – | 0.5083 / 0.0967 / – | 0.5976 / 0.0010 / – |
| PaySim Non-IID SMOTE | 0.5722 / 0.0024 / – | 0.5806 / 0.0107 / – | 0.6043 / 0.0119 / – | 0.6292 / 0.0039 / – |
| PaySim Non-IID tanpa SMOTE | 0.5770 / 0.0041 / – | 0.5533 / 0.0194 / – | 0.5917 / 0.0191 / – | 0.6359 / 0.0050 / – |
| ULB IID SMOTE | 0.7336 / 0.0027 / – | 0.7364 / 0.0035 / – | 0.7420 / 0.0023 / – | 0.7824 / 0.0013 / – |
| ULB IID tanpa SMOTE | 0.7411 / 0.0025 / – | 0.7440 / 0.0020 / – | 0.7478 / 0.0034 / – | 0.7439 / 0.0061 / – |
| ULB Non-IID SMOTE | 0.7420 / 0.0018 / – | 0.7371 / 0.0014 / – | 0.7399 / 0.0029 / – | 0.7788 / 0.0007 / – |
| ULB Non-IID tanpa SMOTE | 0.7429 / 0.0013 / – | 0.7426 / 0.0025 / – | 0.7476 / 0.0044 / – | 0.7439 / 0.0066 / – |
| BAF IID tanpa SMOTE | 0.0848 / 0.0084 / – | 0.1163 / 0.0181 / – | 0.1331 / 0.0008 / – | 0.1152 / 0.0015 / – |
| BAF Non-IID SMOTE | 0.0813 / 0.0019 / – | 0.0867 / 0.0073 / – | 0.0979 / 0.0078 / – | 0.1275 / 0.0007 / 3 |
| BAF Non-IID tanpa SMOTE | 0.1194 / 0.0027 / – | 0.1252 / 0.0056 / – | 0.1329 / 0.0016 / – | 0.1332 / 0.0014 / – |

## 6. Checks

- Master CSV rows by status: fail_exit 7, success 405.
- Runs in this report with v2 hashes == v1 hashes: 242/242.
- A-mode runs identical to v1 (summary + every round): 110 / 110 attempted.

Determinism (seed 42, selected point, run twice):

| cell | trace | test AUPRC grid / repeat |
|---|---|---|
| PaySim IID tanpa SMOTE | identical | 0.5975784908030639 / 0.5975784908030639 |
| BAF Non-IID SMOTE | identical | 0.12749348067465016 / 0.12749348067465016 |

## 7. Freeze check

```
$ git status --porcelain -- models experiments results data
(no output)
$ git diff --stat -- models experiments results data
(no output)
$ python -m experiments.verify_hashes   (frozen seed-42 record)
=== HASH VERIFICATION (Part 3) ===
  child==cache checks passed : 96
  unverified (no hash emitted): 0
  failures                    : 0
=== OK ===
(exit 0)
$ git status --porcelain   (whole tree; v2/ must be the only new path from this work)
(no output)
```

