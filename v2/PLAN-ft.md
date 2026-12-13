# PLAN — FT-Transformer aligned with Gorishniy et al. (2021), v2

Phase 1 output, written 2026-12-11. **Status: waiting for the author's answers in
§8.** No code exists yet and nothing has been installed.

"v1" below means the current code and its ten-seed runs in
`results/seeds/seed{42,123,2024,1..7}/`. The older seed-42 runs in `results/logs/`
are called "the record". The thesis quotes the re-run, not the record (§1, row 6).

## Summary

- The diagnosis holds for centralized PaySim. It needs five corrections (§1).
- v1 **is** an FT-Transformer (tokenizer, [CLS], PreNorm), but a small custom one:
  106K parameters against the paper's 897K at 13 features. It differs from the
  paper's default in 12 of the 15 rows audited in §2.
- Recommended approach: use the authors' package, `rtdl_revisiting_models` 0.0.2,
  inside a thin wrapper that keeps v1's interface. SHAP then needs no new contract.
- Cost on the VM: about **10 h per seed** for the 16 cells (8.7–13.2 h), so
  **about 4 days for ten seeds**. That is close to v1's cost, because the batch is
  16× larger.
- **Main risk: federated under-training.** With 20 rounds fixed, batch 1024 gives
  each ULB client 2,340 steps in total instead of 37,440, at a tenth of the
  learning rate. A probe checks this before the full run (§6.3, Q3).
- **Batch 1024 cannot fix the least stable cell.** In PaySim Non-IID at seed 42, two
  clients hold 86% of the rows and 6 frauds between them.

---

## 1. Diagnosis checked against the code and the logs

Measured from the per-epoch `run.log` files (centralized) and the `*_rounds.csv`
files (federated): 160 FT-Transformer runs, ten seeds.

| # | Claim in the prompt | Evidence | Verdict |
|---|---|---|---|
| 1 | The last epoch or round is reported; centralized training has no checkpointing | `experiments/centralized_baseline/run_bert_fraud.py:230` loops over a fixed 20 epochs; `:264-266` scores test with the final weights. Federated: `models/bert_fraud/server.py:114` scores test only at `server_round == num_rounds`; `:94-96` records `best_round`, but nothing uses it. | **Confirmed** |
| 2 | Val AUPRC moves 0.03–0.04 per epoch; PaySim drops by more than 0.1 in 7 of 190 epochs | Centralized, no SMOTE: PaySim 0.0384 and 7/190; ULB 0.0287 and 1/190; BAF 0.0031 and 0/190. | **Confirmed for PaySim.** BAF is already steady. |
| 3 | Seeds 2 and 123 collapsed at epoch 20 | PaySim centralized, no SMOTE, epochs 19 → 20: seed 2, 0.854 → 0.549; seed 123, 0.845 → 0.583. Test: 0.541 and 0.568. | **Confirmed** |
| 4 | Test equals epoch-20 val (Pearson 1.00) | Across seeds, centralized: PaySim 0.997, ULB −0.02, BAF −0.14. | **PaySim only.** On ULB and BAF the differences between seeds come from the split, not from the last epoch. |
| 5 | SMOTE halves the jumpiness and removes the collapses | Centralized PaySim: 0.0384 → 0.0223, collapses 7 → 0. **Federated PaySim Non-IID: 12/190 collapses without SMOTE and still 5/190 with it** (0.0654 → 0.0394). | **Centralized only.** The worst cell is federated, and the prompt doesn't list it. |
| 6 | BAF SMOTE: val declines steadily 0.108 → 0.035; test −73% (FT-Transformer), −71% (FFD) | These are the record's figures. The re-run, which the thesis quotes (`content.typ:1959`), gives −70.7% and −70.9%. Val starts at 0.085 (round 1, the best), bottoms at 0.022 (round 11) and ends at 0.049, so the decline isn't steady. | **Correct the baseline:** v2 is compared with the re-run. |
| 7 | The effect is general | FT-Transformer loses 70.7% at seed 42, 64.2% at seed 2 and 25.4% at seed 3. The other seven seeds are within ±4% (median −2.3%, `docs/seeds-findings.md`). | **Seed-specific.** One seed can't settle whether it survives in v2. |
| 8 | The wireframe client gets 84.5% of the weight | `results/wireframe_client_weights.csv` (the record). FT-Transformer with SMOTE: mean 78.3% over 20 rounds, 85.2% in round 20. FFD: 71.4% and 84.5%. | **84.5% is FFD's round 20**, not FT-Transformer's figure. |
| 9 | Batch 64 holds about 0.1 fraud; lr is constant; no schedule, clipping or class weights | Mean frauds per batch of 64: PaySim 0.08, ULB 0.11, **BAF 0.71**. `client.py:96-103`, `conf/base.yaml:4-6`. | **Confirmed** for PaySim and ULB |
| 10 | `local_auprc` is computed on the client's own training rows | `client.py:74` and `:105-109`, on the rows before SMOTE. | **Confirmed.** Kept as is (prompt §4). |

### Other findings

- **Every round replays the same randomness.** `client.py:57` sets `seed + client_id`,
  and `:96` calls `torch.manual_seed` with it at every `fit`. Each client therefore
  sees the same three row orders and the same dropout stream in all 20 rounds. This is
  the pattern the SVM fix removed with `derive_seed(seed, round, cid)`. The AdamW state
  is also rebuilt every round (`:97`). See Q4.
- **`make_default_optimizer()` is documented in the package source.** It is
  `AdamW(self.make_parameter_groups(), lr=1e-4, weight_decay=1e-5)`, which matches the
  prompt's §2.3. The plan still passes the values explicitly and checks the groups.
- **One more deviation from the paper: feature scaling.** The paper applies a quantile
  transformation by default (§4.3). The cached arrays use `StandardScaler`
  (`preprocessing/{paysim,creditcard,baf}.py`). Every model must read the same arrays,
  so this stays, and it belongs in the thesis's list of deviations. PaySim's amounts
  are heavy-tailed, so it may matter there.
- **The citation key already exists** as `gorishniy2021fttransformer`
  (`bibliography.bib:614`). Adding `gorishniy2021revisiting` would list the paper twice.
  FedAvg is `mcmahan2023fedavg`. There is no AdamW entry.
- **The v1 SHAP `KeyError: 'bert_fraud'` is already fixed** (`shap_analysis.py:79-81`,
  `docs/shap_rq3_run.md:444`).

---

## 2. Architecture audit

v1: `models/bert_fraud/model.py` and `conf/base.yaml`. Paper: §3.3, §4.3, Table 12 and
Appendix E of arXiv 2106.11959v5, plus the package source, version 0.0.2.

| Item | v1 | Paper default / package | Same? |
|---|---|---|---|
| Feature tokenizer | `w_i·x_i + b_i` per feature (`model.py:48-49,91`) | same | **yes** |
| [CLS] token | first position, read at index 0 (`:94-101`) | same | **yes** |
| Normalization | PreNorm (`norm_first=True`, `:64`) | PreNorm | **yes** |
| First LayerNorm of block 1 | kept | **removed**; the paper calls this necessary for good performance | no |
| Blocks | 2 | 3 | no |
| Token size | 64 | 192 | no |
| Heads | 4 | 8 | no |
| FFN | GELU, 64 → 256 (factor 4) | ReGLU, factor 4/3 (hidden size 256) | no |
| Attention / FFN / residual dropout | 0.1 / 0.1 / 0.1 | 0.2 / 0.1 / 0.0 | no |
| Last block | every token attends | only [CLS] queries; same [CLS] output, less work | no |
| Tokenizer and [CLS] init | truncated normal, sd 0.02; zero bias | uniform ±1/√d | no |
| Linear init | Xavier (attention in-projection). `nn.TransformerEncoder` deep-copies one layer, so **both blocks start with identical weights** | PyTorch's default Kaiming-uniform, independent per block | no |
| Head | LayerNorm → Linear(64) → GELU → Dropout → Linear(2) | LayerNorm → ReLU → Linear(2) | no |
| Weight decay | 1e-4 on every parameter | 1e-5; 0 for tokenizer, [CLS], LayerNorm and biases | no |
| lr / batch | 1e-3 / 64 | 1e-4 / 1024 for datasets of 320K training rows and more | no |

| Parameters | PaySim (13) | ULB (30) | BAF (55) | 100 features |
|---|---|---|---|---|
| v1 | 106,114 | 108,290 | 111,490 | – |
| v2 | 897,026 | 903,554 | 913,154 | 930,434 |

The package gives 930,434 at 100 features with two outputs (930,241 with one), not
exactly 929K. A hidden size of 255 instead of 256 gives 928,507, so the paper's figure
probably comes from rounding 4/3 down. The check in §7 therefore tests for equality with
the v2 row above, not for "929K".

**Batch size.** Table 7 uses 512 up to 69K training rows and 1024 from 320K. PaySim
(4.45M) and BAF (700K) are clearly in the 1024 group. ULB (199K) falls in the gap, so
using 1024 there is our choice.

---

## 3. Approach

| | A. Package (recommended) | B. Reimplement |
|---|---|---|
| For | The authors' own code, so the thesis can cite it without an audit. One file; needs only `torch>=1.8,<3` (the env has 2.8.0). Provides the weight-decay groups. | No new dependency. |
| Against | One extra package on each machine. Last release 2023-11-30. | Every line has to be defended against the paper, which is the problem v1 has now. |

**The wrapper** (`v2/models/ft_transformer_v2/model.py`) holds an `FTTransformer` as
`self.net` and presents v1's interface, so the copied client, server and SHAP code work
unchanged:

- The constructor takes plain numbers (`input_dim`, `d_out=2`, `n_blocks=3`, `device`),
  so `arch_config.json` can rebuild the model through `model_persistence.load_torch`.
- `forward(x)` takes one tensor and returns `(N, 2)` logits: `self.net(x, None)`.
- `.device`, `get_weights`, `set_weights` and `predict_proba` behave as in v1.

**SHAP contract.** `shap_analysis.py:295-316` computes `z[:, 1] - z[:, 0]` from
`forward(x)`. With `d_out=2` and the same class order, that line stays valid. A v2 copy
of the pipeline changes only the imported class and the paths.

**Speed helper.** `models/cuda_graphs.py` is imported read-only. It is generic over the
model. A stand-in with v2's layer shapes ran through it on the VM (§6). Whether it
equals the eager path bit for bit on the real v2 model is a check in §7.

---

## 4. Files

Nothing outside `v2/` changes, and no SVM file changes.

| New file | Copied from | Change |
|---|---|---|
| `models/ft_transformer_v2/model.py` | – | The wrapper from §3, plus `make_optimizer()`: AdamW, lr 1e-4, wd 1e-5, built from `make_parameter_groups()`, with an assertion that the zero-decay group holds exactly the tokenizer, [CLS], LayerNorm and bias parameters. |
| `…/client.py` | `models/bert_fraud/client.py` | Model class, optimizer and batch size. `_compute_local_auprc`, `_apply_oversampling` and the returned metrics stay **identical**. The seed line depends on Q4. Logs frauds per batch and a SHA-256 of the post-SMOTE rows. |
| `…/strategy.py` | `models/bert_fraud/strategy.py` | Same aggregation. Also records each client's weight per round to a CSV, and **raises if a round returns fewer than 5 clients**. Seven v1 BAF runs lost clients and still reported success. |
| `…/server.py` | `models/bert_fraud/server.py` | Keeps the best-round weights (highest val AUPRC; ties keep the earlier round) with that round's threshold. After round 20, tests both the last and the best weights. Runs on the GPU; v1 runs on the CPU (`server.py:32`), and the model is now 8× larger. |
| `…/run.py` | `models/bert_fraud/run.py` | Name `ft_transformer_v2`, write and cache guards, a sidecar with both results, and both models saved. Resources still come from the v1 key `bert_fraud`. |
| `…/run_centralized.py` | `experiments/centralized_baseline/run_bert_fraud.py` | At most 100 epochs; stops after 17 consecutive epochs without improvement (patience 16 + 1, as in the paper); tests both the best and the last weights; writes a per-epoch CSV. |
| `…/conf/base.yaml` | v1's | Values from the prompt's §2.2–2.3. `num_rounds: 20` and `local_epochs: 3` unchanged. |
| `experiments/ft_paths.py` | – | FT output paths. Imports `assert_under_v2` from `v2_paths.py`, which stays as it is. |
| `experiments/run_ft_v2.py` | structure of `run_svm_v2.py` | Stages in §6.3. One process per run, `--resume`, one fsynced master row per run, `git_head` recorded, a timeout per dataset. |
| `experiments/run_ft_v2_all.sh` | structure of the SVM wrapper | Includes the reaper for orphaned Ray agents and the 96/0 hash check before and after. |
| `experiments/ft_fix_diagnostics.py` | – | §7 |
| `requirements-v2.txt` | – | `rtdl_revisiting_models==0.0.2`, installed with `--no-deps` so that no existing package moves |
| `README.md` | (exists) | One FT section appended |

Each sidecar and master row carries `version="v2"`, `best_round` (or `best_epoch`),
`val_auprc_best`, `test_auprc_best`, `test_auprc_last`, both thresholds, both hashes and
the epochs or rounds actually run.

**Two paths differ from the prompt**, to match what was decided for the SVM: `.gitignore`
already ignores `v2/results/`, so `REPORT.md` goes to the tracked folder
`v2/reports/ft/`. No `.gitignore` change is needed.

---

## 5. Reusing the cache and proving equal data

- The v2 runner calls `data_cache.get_preprocessed` and `get_partition_clients` with the
  same arguments as v1 (`run.py:158,168`; `run_bert_fraud.py:155`).
- Those functions **build** a missing entry, which would write outside `v2/`. The runner
  first checks that every manifest exists and stops if one doesn't.
- After each run, `data_hash` and `partition_hash` must equal both the cache's values and
  the v1 row for the same cell and seed. A mismatch is recorded as `fail_hash`.
- **These hashes don't cover the SMOTE rows**, which each client generates during
  training. To show that they are the same, the runner regenerates them once per cell
  with v1's `_apply_oversampling` and compares SHA-256 values with those v2 logged.
- The VM has the cache for nine seeds. **Seed 7 is missing for PaySim and ULB** (BAF is
  there). It is the same gap that blocks the SVM's seed 7.

---

## 6. Compute estimate

### 6.1 Measurement

On 2026-12-11 I timed training steps on the VM (RTX 5060 Ti **8 GB**, idle) for about a
minute, using random data. The code was sent over stdin: no file was written, nothing was
installed, and the repo was untouched. The model was a stand-in with the same layer
shapes and parameter counts as the package's.

| | v1, batch 64 | v2, batch 1024 | v2 peak GPU memory | v2 inference |
|---|---|---|---|---|
| PaySim, 13 features | 1.00 ms/step | 13.7 ms/step | 0.6 GB | 176K rows/s |
| ULB, 30 | 1.77 | 32.1 | 1.2 GB | 89K rows/s |
| BAF, 55 | 1.57 | 69.7 | 2.2 GB | 49K rows/s |

For v1, this method predicts 70 s of training per PaySim epoch. The measured 77 s also
includes validation.

### 6.2 Wall-clock

Assumes that GPU time adds up across clients, which is the cautious case. Federated
rounds include each client's `local_auprc` pass over its own rows. Ray start-up, SMOTE
and metric code aren't included; allow ±30%.

| | Time per epoch or round | Per cell | Cells | Total per seed |
|---|---|---|---|---|
| PaySim centralized | 65 s | 18 min (17 epochs) – 43 (40) – 109 (100) | 2 | 1.4 h at 40 epochs |
| ULB centralized | 7 s | 2 – 5 – 11 min | 2 | 0.2 h |
| BAF centralized | 51 s | 14 – 34 – 85 min | 1 | 0.6 h |
| PaySim federated | 210 s | 70 min (v1: 105) | 4 | 4.7 h |
| ULB federated | 22 s | 7 min (v1: 7) | 4 | 0.5 h |
| BAF federated | 160 s | 53 min (v1: 37) | 3 | 2.7 h |
| **All 16 cells** | | | 16 | **10.0 h** (8.7–13.2) |

Ten seeds: **about 100 h (87–132), or 3.6–5.5 days** of uninterrupted running.

### 6.3 Memory and order of work

- **GPU memory.** One BAF client needs about 2.7 GB including its CUDA context (an
  estimated 0.5 GB). Five at once need about 13 GB: too much for the VM and too tight for
  the 16 GB box. Plan: **one client at a time** (`SWEEP_GPU_FRACTION=1.0`). The GPU is
  the bottleneck at batch 1024, so little speed should be lost.
- **RAM.** The arrays are the same as v1's, which fit within the VM's 20 GB cap. Running
  one client at a time also lowers the risk of losing a client.
- **Machine.** The prompt names the 16 GB box (`TA_Deo`). I recommend the VM: it has the
  caches and the SVM v2 setup, it is idle, and it matched the box bit for bit in v1. I
  can't log in to the box from the laptop.

| Stage | What | Time |
|---|---|---|
| 1. `probe` | Seed 42, no SMOTE: ULB IID, ULB centralized, PaySim centralized, PaySim Non-IID. Includes the bit-identity checks and real timings. | ≈ 2–3 h |
| 2. Stop | The author reads the probe and gives the go (Q3) | |
| 3. `seed42` | The other 12 cells | ≈ 8 h |
| 4. `seeds` | The other nine seeds, if Q5 = all ten | ≈ 90 h |
| 5. `verify`, diagnostics | §7 | < 1 h |

---

## 7. Verification

`ft_fix_diagnostics.py` reads v1 files and writes only under `v2/`. Every "old" value is
computed by the same function, from the same ten seeds.

| # | Check | v1 baseline |
|---|---|---|
| 1 | Mean \|Δ val AUPRC\| per epoch or round, per cell | PaySim centralized 0.0384 (SMOTE 0.0223); PaySim Non-IID 0.0654 (0.0394); ULB centralized 0.0287 (0.0251) |
| 2 | Steps dropping by more than 0.1 | PaySim centralized 7/190; IID 2/190; Non-IID 12/190, with SMOTE 5/190 |
| 3 | Seed spread of test AUPRC (sample sd); seeds 2 and 123 shown separately | PaySim centralized 0.126 (SMOTE 0.024); ULB centralized 0.032 (0.039); PaySim Non-IID 0.110 |
| 4 | Best minus last, on val and on test | val: PaySim centralized, mean 0.072, max 0.310 |
| 5 | Frauds per batch, as logged | table below |
| 6 | BAF Non-IID, SMOTE against no SMOTE: last, best, and the wireframe client's weight per round | −70.7% at seed 42; median −2.3% over ten seeds |
| 7 | Parameter counts equal §2; block 1 has no attention LayerNorm, blocks 2 and 3 do | – |
| 8 | Hashes as in §5; `verify_hashes` still prints 96 passed, 0 failures | 96 / 0 today |
| 9 | Freeze: no `M` or `D` under `models experiments results data`; empty `git diff --stat` | clean today |
| 10 | Graph path equals eager path, and a repeated run equals the first, bit for bit | – |
| 11 | Every federated round received 5 of 5 clients | – |

**Expected frauds per batch of 1024, seed 42, no SMOTE**

| | IID | Non-IID, clients 0–4 |
|---|---|---|
| PaySim | 1.3 | 9.5 / 640 / **0.002** / 2.6 / **0.001** |
| ULB | 1.8 | 1.0 / 3.2 / 2.0 / 1.5 / 3.3 |
| BAF | 11.3 | 44 / **0.06** / 277 / 1.8 / 6.8 |

The batch-size fix works under IID and centralized training. Under Non-IID, some clients
still see almost no fraud, so collapses in PaySim Non-IID may remain. If they do, the
report says so. Clipping stays off unless the author approves it.

Four Non-IID clients across the ten seeds hold fewer than 1,024 rows (ULB 9, 452 and 582;
BAF 369). They train on one partial batch per epoch. The code handles this; the report
lists them.

**What v2 can and can't show.** v2 changes the architecture, learning rate, weight decay,
batch size and stopping rule together. If it is steadier, the result supports "the
paper's recipe is steadier", not "batch size was the cause" (Q7).

**SHAP on v2** needs its own approval. v2 does about 7× more arithmetic per row, and its
GPU inference ran at about a third of v1's speed, so its KernelSHAP cells will probably
take 3–7× longer. The noise floor must be measured again.

---

## 8. Questions for the author

The first five block the work. The rest have defaults I will use unless you object.

**Q1. Which round is primary?** You decided this for the SVM on 2026-12-10: last round
for every model, with best round as a v2-only secondary number. I recommend keeping it
for the federated cells, so LR and FFD need no rerun. *The alternative, rerunning LR and
FFD with a best-round snapshot, adds 22 runs per seed and changes the method described at
`content.typ:1324`, `:1444` and `:1515`.*

**Q2. And for the centralized cells?** The paper's protocol stops early, and you want the
best weights restored. If centralized reports "best" while federated reports "last", part
of the gap between them comes from model selection, not from federation. Centralized FFD
would also still report epoch 20.
*Recommended: best as primary for centralized, with the last value beside it in every
table and the difference stated in the text.*

**Q3. What if 20 rounds are too few?** Under IID, total local steps per client fall by
16×, and the learning rate by 10×:

| | v1 steps | v2 steps |
|---|---|---|
| PaySim | 835,140 | 52,200 |
| BAF | 131,280 | 8,220 |
| ULB | 37,440 | 2,340 |

*Recommended rule, fixed before any result is seen: if, in the ULB IID probe, the best
round is 19 or 20 and val AUPRC rose by more than 0.01 over the last five rounds, I stop
and you choose between (a) keeping 20 × 3 and reporting it as a limit, (b) more local
epochs for this model only, or (c) batch 256 on ULB.*

**Q4. Should each round draw a new row order and new dropout?** v1 repeats the same ones
for 20 rounds (§1).
*Recommended: yes, with `derive_seed(seed, round, cid)`, as in the SVM fix. The SMOTE
seed stays as in v1, so the synthetic rows are identical. It isn't in your prompt, so it
would be listed as a further change.*

**Q5. One seed or ten?** The prompt says 16 cells, but its check 3 needs ten seeds.
*Recommended: all ten, after the probe. The BAF result differs too much between seeds
(§1, row 7) for seed 42 alone to settle it. The minimum that covers the prompt is seed 42
plus nine more seeds of PaySim and ULB centralized without SMOTE: about 17 h (12–31).*

**Q6. Which numbers are official?** *Recommended: v1 stays official and v2 is a documented
revision, as for the SVM. RQ3, the ranking and the ten-seed means all rest on v1's
models. Making v2 official means redoing SHAP for this model. Please decide before the
results exist, so that the choice can't depend on which numbers look better.*

**Q7. Ablation?** One extra arm, the v1 architecture with the v2 training recipe, on
PaySim and ULB centralized at seed 42, would separate architecture from training.
*Default: no. I'd add it if the thesis will explain why v2 is steadier.*

**Q8. Installing the package.** May I install `rtdl_revisiting_models==0.0.2` with
`--no-deps` in the VM's `fraud-fl-TA` env and the laptop's `fraud-fl` env?
*Default: wait for a yes.*

**Q9. Machine.** *Default: the VM, one client at a time (§6.3).*

**Q10. Seed 7's cache.** *Default: the same copy from the box that the SVM is waiting
for. Seed 7 runs last.*

---

## 9. Thesis edits, after the results are approved

Nothing in `buku/` changes now. If v2 is adopted, these places are affected:

| Place | Change |
|---|---|
| `<tab-3-6>`, `content.typ:1494-1498` | FT-Transformer rows |
| §3.3.4 (`:1303`, `:1324`), §3.4.4 (`:1438`, `:1444`) | Paper's default configuration, early stopping for the centralized model, last and best round |
| §3.4.5 (`:1515`) | Which model is evaluated |
| `<tab-3-5>` | The new package |
| BAB 4 | Both numbers per cell. §4.1–4.2 are frozen, so I'd propose text and wait. |
| BAB 5, Saran (after `:2378`) | Evaluating `local_auprc` on held-out local rows. The item just above already proposes a weighting ablation, so the two need to be read together. |

Deviations to state: BAF one-hot columns as continuous features; 20 fixed rounds;
best-weight restore; `StandardScaler` instead of the quantile transformation; batch 1024
on ULB; and new randomness per round if Q4 = yes.

## Sources

- Gorishniy et al. (2021): https://arxiv.org/html/2106.11959v5
- Package source, 0.0.2:
  https://raw.githubusercontent.com/yandex-research/rtdl-revisiting-models/main/package/rtdl_revisiting_models.py
- Release data: https://pypi.org/pypi/rtdl-revisiting-models/json
