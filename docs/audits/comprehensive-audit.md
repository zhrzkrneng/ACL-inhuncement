# Comprehensive project audit

Scientific validation and discrepancy analysis of this repository. Written once, as documentation only: no source file, dataset, checkpoint, result or configuration was changed.
The working checklist that follows from it is in [`docs/app-issues/README.md`](../app-issues/README.md).

## A. Executive summary

**Audit date** 2026-12-31 (UTC). **Audited commit** `bb4fcc1532ed` on branch `initial-setup` (draft pull request 1).
**Repository** 6,398 lines of Python, 26 commits, 22 test modules. **Environment of the audit** Python 3.13.18, torch 2.16.0, scikit-learn 1.10.0, numpy 2.5.3, scipy 1.18.1, no GPU.

### Verdict

The measurement code is correct wherever it could be checked, the data handling is careful, and the statistical practice follows its own written rules
(decision rules fixed in advance, paired tests, an equivalence test, nulls reported as nulls). What the repository cannot do yet is support a claim about DORA, because the one DORA result the documents quote is not in it.
No P0 finding was made. There is one P1, thirteen P2 and seven P3 findings; nothing found invalidates a result that is stored in the repository.

| Count | P0 | P1 | P2 | P3 |
|---|---|---|---|---|
| Findings | 0 | 1 | 13 | 7 |

Confidence: 14 Confirmed, 4 Potential, 3 Unresolved (an item is counted by the first word of its confidence label).

### Answers to the questions the audit was asked

| Question | Answer | Basis |
|---|---|---|
| Correctly implemented? | Yes for everything that could be executed here. Not verified: the GPU training path, the real-encoder wiring, the Kaggle cell. | 225 tests pass, 1 skipped; lint clean; 65 stored result files recompute to a difference of 0.00 (Section E). ENG-01, ENG-03. |
| Scientifically and methodologically sound? | The probe and the knowledge experiment: yes in design (fixed in advance, paired, equivalence-tested, honest null). The DORA reproduction: cannot be judged yet. | PROV-01, STAT-01, STAT-02, LABEL-01. |
| Consistent with its stated objectives? | Mostly. The README says no DORA result exists while other documents quote one. | DOC-01. |
| Reproducible and independently verifiable? | Partly. The dataset revision is pinned and seeds are fixed; model weights, code version and libraries are not recorded or pinned. | REPR-01, REPR-02, REPR-03, DATA-03. |
| Evaluated with appropriate metrics and baselines? | Metrics: yes. The paired interval exists for macro F1 only, while the paper reports weighted F1. A frozen-feature head scores close to the published DORA number. | STAT-01, SCI-01, EVAL-01. |
| Robust against realistic failure cases? | The engine handles the known collapse (three selection rules) and refuses mismatched caches and resumes. Gaps: resume fingerprint, cache loading. | ENG-02, SEC-01. |
| Maintainable and computationally efficient? | Small, modular, mostly well tested. Cost per step was never profiled. | ENG-01, PERF-01. |
| Ethical and responsible? | The repository has no ethics, privacy or AI-assistance statement of its own. | RAI-01. |

### The six findings to act on first

- **PROV-01** (P1, High): DORA results that the documents quote are not in the repository.
- **STAT-01** (P2, Medium): The paired bootstrap over test memes exists for macro F1 only; the paper's measure is weighted F1.
- **DATA-01** (P2, Medium): Identical images across splits, one with opposite labels, and no gate that checks for them.
- **SEC-01** (P2, Medium): Feature caches are loaded with `weights_only=False`, which executes pickled code.
- **REPR-01** (P2, Medium): Results do not record which model weights, code or libraries produced them.
- **ENG-01** (P2, Medium): The encoder wiring that produces every real result has no automated test.

### What this audit did not do

It did not run a GPU job, did not re-train any model, did not run the Kaggle cell, and did not change any file other than the documents it was asked to write.
Section E lists what was executed and what was not. Skill packages named in the request (`grill-with-docs`, `codebase-design`) are not installed in the
environment used for this audit and were therefore not used. This audit was produced with AI assistance: every number in it was re-derived by the code in
Appendix A, and findings marked Potential or Unresolved are hypotheses, not conclusions.

## B. Architecture and execution maps

### B.1 Data and the frozen-feature head (the variance probe and the knowledge experiment)

```mermaid
flowchart LR
  HF[("BHM on the Hub, pinned revision")] --> DL["scripts/download_bhm.py: rows, files, task 2 subset"]
  DL --> CSV["data/bhm: CSVs and Memes"]
  CSV --> LOAD["src/data/bhm.py: load_records"]
  CSV --> EXT["scripts/extract_features.py: frozen CLIP B/32 and XGLM-564M"]
  EXT --> CACHE[("features/bhm/ENCODER: shards, then one file per split")]
  CACHE --> FD["src/data/features.py: FeatureDataset, labels joined by meme id"]
  LOAD --> FD
  FD --> TR["src/train.py: concat, align or cross head; select on validation; test read once"]
  TR --> RES[("runs/bhm: seed JSON and predictions")]
  RES --> SUM["summarise, uncertainty, compare_cells"]
```

### B.2 The DORA reproduction

```mermaid
flowchart LR
  CSV["data/bhm"] --> DS["src/dora/data.py: 224 by 224 bilinear resize, ImageNet normalisation"]
  DS --> M["src/dora/model.py: frozen CLIP image tower, one vector copied 50 times; XGLM-564M text; released-script head"]
  M --> E["src/dora/engine.py: MADGRAD, 20 epochs, three selection rules, test read once per distinct epoch"]
  E --> R[("seed JSON and predictions")]
  R --> C["scripts/dora_criterion.py: paper weighted F1 against mean plus or minus two sd"]
```

### B.3 Where each path runs

```mermaid
flowchart TB
  CI["CI on Python 3.10 and 3.12: tests and lint, no transformers, no GPU"]
  LOCAL["Local CPU: feature extraction, head training, statistics"]
  GPU["Colab T4 or Kaggle: DORA training via scripts/kaggle_dora.sh"]
  CI -.-> LOCAL
  LOCAL -.-> GPU
```

### B.4 Modules

| Module | Role | Tested by | Executed in this audit |
|---|---|---|---|
| src/data/bhm.py | Read CSVs, check labels and duplicates within a split, find missing images | tests/test_bhm.py | Yes (tests, independent re-check) |
| src/data/features.py | Feature cache with provenance and shards; dataset joined by meme id | tests/test_features.py | Yes (tests; real caches loaded) |
| src/encoders.py, src/dora/encoders.py | Real CLIP and XGLM wrappers | No test (ENG-01) | No |
| src/models/ | concat, align, cross fusion and the head | tests/ | Yes (tests) |
| src/train.py | Head training, validation selection, one test read | tests/ | Yes (tests; stored results recomputed) |
| src/dora/model.py, data.py, engine.py | DORA model, loader, training engine | tests/test_dora_*.py | Yes on CPU stand-ins; not on GPU |
| src/utils/ | metrics, bootstrap, seed, pooling, similarity | tests/ | Yes (tests; metrics recomputed by hand) |
| scripts/ | download, extraction, summary, uncertainty, paired comparison, criterion, launcher | tests/ | Partly: the Kaggle cell was not run (ENG-03) |

### B.5 Review areas that do not apply

| Area | Status | Evidence |
|---|---|---|
| Retrieval or RAG | N/A | A word-bounded search of `*.py`, `*.sh`, requirements and workflow files for retrieval, vector-store, reranking and indexing terms returned nothing (Appendix A.5). |
| LLM generation, prompting, hallucination | N/A | No `.generate(` call and no text-generation model. XGLM is used only as an encoder (`src/dora/encoders.py:35-43`). |
| Interpretability and explanation | N/A | No attribution, saliency or explanation code in the repository. |
| User interface and user experience | N/A | No UI framework. The user-facing surfaces are command-line scripts and one notebook cell. |
| Clinical or medical safety | N/A | The content domain is hateful memes; no medical data or decision. |
| Multi-user, deployment, serving | N/A | The project states that it is a study, not a deployed system. |

## C. Scientific validity assessment

### C.1 Research question

Whether the reported gain of DORA (frozen CLIP image side plus a fine-tuned XGLM text side) over its baselines on Bengali hateful memes (BHM, ACL 2024)
holds up when reproduced with several seeds, and then whether one stated limitation can be addressed. The repository so far contains (1) a variance probe
that measures how large a gap can be seen, (2) a pre-registered test of whether external knowledge (object counts) helps, which came out as a null,
and (3) the DORA reproduction, whose runs are in progress and whose results are not yet in the repository.

### C.2 Claims register

| Claim | Where made | Independent check | Status |
|---|---|---|---|
| Corpus sizes and class counts (task 1: 5,758 / 640 / 711; task 2: 2,117 / 241 / 266) | README, plan | Recomputed from the CSVs | Confirmed |
| Task 2 is exactly the hateful subset of task 1, in every split | README | Recomputed | Confirmed |
| Paper: 7,532 collected, 299 and 85 discarded, 7,148 final; Table 3 weighted-F1 values and deltas | README, plan | Read in the paper PDF | Confirmed |
| The CSVs hold 7,109 memes, 39 fewer than the paper | README | Recomputed; 598 unreferenced images also found | Confirmed; cause Unresolved (DATA-02) |
| 5 of 711 test and 3 of 640 validation memes have a training twin at cosine 0.99 or higher | README | Recomputed with separate code | Confirmed; exact byte-identical pairs add 2 test, 1 validation (DATA-01) |
| A gap of about 5 points (task 1) and 8.5 (task 2) is needed to see a difference between two systems | docs/variance-probe.md | Test-set sd and gap recomputed for four cells | Confirmed |
| Object counts add nothing: -0.30 points, 95% interval [-2.10, +1.51], p = 0.72; equivalence within 2 points, p = 0.031 | docs/knowledge-results.md | Recomputed with separate code and a separate random generator | Confirmed |
| The names arm is closed because name precision is 18.3% | docs/knowledge-plan.md | Arithmetic confirmed; the labels are one non-native reader's | Confirmed arithmetic; evidence weak (LABEL-01) |
| DORA task 2, seed 0, accuracy selection collapses to the all-TI predictor (accuracy 72.56, macro F1 21.02) | NOTES.md, plan | Arithmetic is consistent (193 of 266 is 72.56); the result file is not in the repository | Unverifiable (PROV-01) |

### C.3 Metrics

Accuracy, macro F1, weighted F1, per-class F1 and support were recomputed by hand from stored predictions for all 65 result files with a largest difference of 0.00.
Weighted F1 (the paper's measure) is implemented in the bootstrap and pinned against scikit-learn. AUROC is computed from normalised sigmoid scores for DORA task 2 and is
not comparable with the softmax heads (EVAL-01). The class set is pinned so a class missing from a resample cannot silently change the average.

### C.4 Data and splits

The official split is used and not reshuffled. Cross-split file-name overlap is zero, but exact duplicates and CLIP near-duplicates exist (DATA-01), and eight normalised
captions occur in more than one split, two of them with conflicting task-1 labels. The effect is bounded: at most 5 of 711 test memes, against gaps of 5 points.
The validation split is used only for selection, and the test split is read once per distinct selected epoch, after the loop.

### C.5 Baselines

Two baselines are in scope: the paper's published numbers (a single run each, no seed count, no standard deviation, no significance test, as far as the text read shows)
and this repository's frozen-feature heads. The heads score weighted F1 69.9 (task 1, CLIP B/32), 69.4 (task 1, with XGLM), 69.9 and 71.7 (task 2), against 71.8 and
72.0 for the paper's DORA. With a test-set sd of 1.8 (task 1) and 3.1 (task 2) these differences are inside the noise of one test set. That does not mean DORA gains nothing:
the heads were tuned differently and the paper has one run. It does mean a later claim of improvement over DORA needs the heads beside it (SCI-01).

### C.6 Statistics

Seed mean plus or minus sd, paired t tests, equivalence tests and a paired bootstrap over test memes are used, and a rule of thumb is not used as a verdict. Gaps:
the paired bootstrap is macro F1 only (STAT-01); three selection rules per task give several verdicts with no designated headline (STAT-02); five seeds leave four degrees of freedom,
which the documents already say.

### C.7 Threats to validity

| Threat | Direction | Handled? |
|---|---|---|
| Selection on validation accuracy collapses under imbalance | Makes the primary DORA number meaningless for minority classes | Yes: two more selections from the same run (Amendment 1); verdict rule still open (STAT-02) |
| Single reader, non-native, unblinded labels decided two arms | Either direction | Stated; not yet fixed (LABEL-01) |
| Frozen-head baseline may be stronger than the paper's baselines | Inflates any later claim of gain over DORA | No (SCI-01) |
| Library and weight drift | Unknown | No (REPR-01, REPR-02) |
| GPU nondeterminism inside the seed sd | Seed sd mislabelled | Not measured (REPR-03) |
| A cache or checkpoint from elsewhere executing code | Security | Partly: checkpoints are safe, caches are not (SEC-01) |
| Released-script behaviours differ from the paper text | The reproduction is of the script, not of the description | Documented and test-pinned (SCI-02) |

### C.8 What is done well and should be kept

- Decision rules and amendments are written before results and dated; the null results are reported as nulls.
- The test split is read once, after selection, and per-meme predictions are stored so uncertainty can be re-estimated later.
- Class set and metrics are pinned; a stored-versus-recomputed check passes exactly.
- The dataset revision is pinned, the loader refuses missing images, and task 2 is checked against task 1.
- Checkpoints load with `weights_only=True`, writes are atomic, and a resume refuses a changed fingerprint.
- No credential appears in tracked files or in the history, and no unsafe evaluation or shell call exists in the code.
- Tests were mutation-checked: guards were broken on purpose and failed as intended.

## D. Detailed findings

Findings are ordered by priority, then by the implementation order in `docs/app-issues/README.md`. Each appears once; the phase files in `docs/app-issues/`
hold the working checklist for the same identifiers.

### PROV-01 - DORA results that the documents quote are not in the repository

| | |
|---|---|
| Module | docs/, runs/ (results provenance) |
| Category | Provenance / unverifiable result |
| Severity | High |
| Confidence | Confirmed (absence); content Unresolved |
| Priority | P1 - A methodological amendment (selecting on three metrics instead of one) was made because of a result that no one can inspect from the repository. Every later DORA claim inherits that gap. |
| Phase | Phase 1 - Critical issues |
| Depends on | none |

**Evidence**

- NOTES.md:23 and docs/dora-reproduction-plan.md:102-103 quote a DORA task-2 seed-0 result (test accuracy 72.56, macro F1 21.02, weighted F1 61.02; all test memes predicted TI).
- No DORA result file exists in the audited checkout: `find runs -name 'seed*.json'` lists only the variance-probe and knowledge cells (`concat`, `concat+objects`, ...), none under a `dora/` directory.
- README.md says 'When results exist they will be added with the commit that produced them'. The seed-0 result exists (it was produced on a Colab T4) and was not added.
- The numbers reached this repository as text pasted from a notebook's output, not as `seed0.json` / `seed0.preds.npz`.

**File references**: `NOTES.md:23`, `docs/dora-reproduction-plan.md:102-108`, `README.md:11-13`, `.gitignore:/runs/`

**Reproduction**

- `find runs -path '*dora*' -name 'seed*.json'` returns nothing.
- `grep -n '21.02' NOTES.md docs/dora-reproduction-plan.md` shows the quoted result.

**Problem.** The one DORA result that changed the experimental protocol cannot be re-read, re-scored or checked against its stored predictions. The audit therefore could not recompute it, and the per-epoch history it relies on (epoch 1 = all-TI, validation accuracy 0.80 as printed) is also unavailable.

**Root cause** (hypothesis unless the evidence above says otherwise). `/runs/` is gitignored as a whole, so even a small result file is never committed, and nothing copies Colab or Kaggle output back into a tracked location.

**Current behaviour.** Result numbers live in prose; result files live on a Colab/Drive account.

**Expected behaviour.** Every number quoted in a document is reproducible from a tracked artefact (a few hundred KB of JSON and NPZ), named by the commit that produced it.

**Recommended solution.** Copy the Colab/Drive `seed*.json` and `seed*.preds.npz` files for every DORA seed that has been run into a tracked folder (for example `results/bhm/<task>/dora/<cell>/`, with `/runs/` still ignored) in the commit that quotes them. Add an un-ignore rule for `results/`. Keep the first collapsed run beside the re-run (the plan already says `first_run_collapsed`). Add `scripts/check_quotes.py` or a test that reads the numbers quoted in NOTES.md and the plan and compares them with the stored files.

**Impact.** Scientific: High: an amendment rests on an uninspectable result; reviewers cannot check the collapse that motivated it. Technical: Low: a copy step and one test. User: Readers and replicators cannot verify the central DORA statement.

**Blocked by.** Needs the result files from the user's Colab/Drive. They are not reachable from this environment.

**Acceptance criteria**

- [ ] Every DORA number in NOTES.md and docs/ is reproducible by a test from a tracked result file.
- [ ] The seed-0 history (all 20 epochs) is available as `history` in the stored JSON.
- [ ] `/runs/` stays ignored; the tracked folder holds results only, no data and no features.

**Testing requirements**

- A test loads each tracked DORA result and recomputes accuracy, macro F1 and weighted F1 from its `preds.npz` (the logic of Appendix A.3 of the audit report) and compares with the stored values.
- A test fails if a document quotes a result for which no tracked file exists.

### STAT-01 - The paired bootstrap over test memes exists for macro F1 only; the paper's measure is weighted F1

| | |
|---|---|
| Module | scripts/compare_cells.py, scripts/dora_criterion.py, src/utils/bootstrap.py |
| Category | Statistical validity |
| Severity | Medium |
| Confidence | Confirmed |
| Priority | P2 - Every comparison the paper makes is in weighted F1, so the claim 'inside the noise' needs a paired interval in that measure. |
| Phase | Phase 4 - Evaluation, hallucination and interpretability |
| Depends on | none |

**Evidence**

- `scripts/compare_cells.py:131-133` prints 'the bootstrap over memes is implemented for macro_f1 only' and returns for any other metric.
- `scripts/dora_criterion.py` decides 'consistent' from the seed mean plus or minus two seed standard deviations only; it carries no test-set term.
- `scripts/uncertainty.py --metric weighted_f1` (added in commit c8db80b) reports the test-set sd, but not a paired difference.

**File references**: `scripts/compare_cells.py:131-159`, `scripts/dora_criterion.py`, `src/utils/bootstrap.py:101-117`

**Reproduction**

- `python -m scripts.compare_cells --a <cellA> --b <cellB> --metric weighted_f1` prints the macro-only notice.

**Problem.** No paired, meme-level interval exists for the paper's measure.

**Root cause** (hypothesis unless the evidence above says otherwise). `paired_bootstrap_difference` calls `bootstrap_macro_f1` directly; a metric-generic `bootstrap_metric` was added later and is not yet used there.

**Current behaviour.** Macro only.

**Expected behaviour.** `--metric` works for macro and weighted F1 in the paired bootstrap, and the criterion output includes a meme-level interval for the difference to the paper's number where predictions exist.

**Recommended solution.** Give `paired_bootstrap_difference` a `metric` argument that calls `bootstrap_metric`; remove the early return; extend tests with a weighted-F1 case pinned to scikit-learn. Print the meme-level interval in `dora_criterion` beside the seed interval, labelled as such. The paper's own per-meme predictions are not available, so the criterion stays a seed-level screen, and the output should say so.

**Impact.** Scientific: Medium. Technical: Low. User: Reviewers.

**Acceptance criteria**

- [ ] `compare_cells --metric weighted_f1` prints a paired bootstrap interval.
- [ ] Output of `dora_criterion` states that the paper's per-meme predictions are unavailable.

**Testing requirements**

- Weighted-F1 paired bootstrap on synthetic predictions: identical systems give zero difference in every resample; a better system has an interval above zero (mirrors the existing macro tests).

### DATA-01 - Identical images across splits, one with opposite labels, and no gate that checks for them

| | |
|---|---|
| Module | data/bhm, scripts/check_leakage.py |
| Category | Data leakage |
| Severity | Medium |
| Confidence | Confirmed |
| Priority | P2 - Leakage is on the audit's highest-priority list, but the measured overlap is small (at most 5 of 711 test memes, 0.7%) against effects of 4.8 to 5.2 points, so Medium rather than High. |
| Phase | Phase 2 - Data integrity and ML pipeline |
| Depends on | none |

**Evidence**

- Byte-identical image files (SHA-256) across splits, found by snippet A.1 of the audit report: `KAM (121).jpg` (test, hateful) = `KAM (152).jpg` (train, not hateful); `KAM (205).png` (train) = `KAM (206).png` (test); `KAM (213).png` (train) = `KAM (214).png` (valid). Two test memes and one validation meme have an exact twin in train.
- CLIP-feature cosine >= 0.99 against any train image, recomputed without the repository's own similarity code (snippet A.2): 5 of 711 test memes and 3 of 640 validation memes. This reproduces the README's count.
- Eight normalised captions occur in more than one split, two of them with conflicting task-1 labels; 15 validation/test memes carry such a caption.
- A coarse 64-bit difference hash flagged 75 cross-split pairs. It was NOT used as evidence: pairs at hash distance 0 such as `Bangla Thug Life (125).jpg` (train, non-hate) and `tangaila (345).jpg` (test, hate) are different memes and are below the 0.99 CLIP threshold. The hash is too coarse for this corpus.

**File references**: `scripts/check_leakage.py:35-38`, `README.md:65-70`, `src/data/bhm.py:90-92`

**Reproduction**

- Run snippet A.1 of the audit report (reads `data/bhm`, writes nothing).
- `python -m scripts.check_leakage --config configs/clip_b32.yaml` for the CLIP view.

**Problem.** `KAM (121)` is hateful in test and its exact twin `KAM (152)` is not hateful in train: whatever a model learns from the train copy, one of the two labels is wrong or the label is ambiguous. Exact duplicates also let a model recall instead of generalise.

**Root cause** (hypothesis unless the evidence above says otherwise). File names are unique across splits, so the loader's check (`seen` set, bhm.py:90-92) passes; the same meme was collected from two pages and received two names. Whether the split was made by file or by meme is not stated in the paper text read.

**Current behaviour.** The overlap is reported in the README but is not part of any gate, and no result is reported with the affected memes excluded.

**Expected behaviour.** A pre-training check that lists exact and near duplicates across splits, and a reported sensitivity analysis.

**Recommended solution.** Run a byte-hash plus CLIP-threshold check as a step of `scripts/download_bhm.py --check-only`, writing the list of affected uids to `docs/data/duplicates.json`. Do not remove memes from the official split. Report every headline metric twice: on the full test split and with the flagged test memes removed, and report the difference.

**Impact.** Scientific: Medium: bounded by at most 5 of 711 test memes (0.7%) on task 1, but unreported. Technical: Low. User: A reviewer who finds the twins first will question the whole split.

**Acceptance criteria**

- [ ] `docs/data/duplicates.json` lists the byte-identical and CLIP>=0.99 pairs with their labels.
- [ ] The results report full-test and flagged-excluded metrics, with the difference.
- [ ] The pipeline prints the count and fails only on a changed dataset revision, not on the known pairs.

**Testing requirements**

- A fixture corpus with two identical files in train and test: the check finds the pair.
- A fixture with different files and equal names: not flagged.

### SEC-01 - Feature caches are loaded with `weights_only=False`, which executes pickled code

| | |
|---|---|
| Module | src/data/features.py |
| Category | Security |
| Severity | Medium |
| Confidence | Confirmed |
| Priority | P2 - Exploitation needs a tampered cache file, but the repository's own notes say caches are built on one machine and trained on another, and the fix is one argument. |
| Phase | Phase 2 - Data integrity and ML pipeline |
| Depends on | none |

**Evidence**

- `torch.load(..., weights_only=False)` at `src/data/features.py:104` and `:150`.
- All six local cache files (`features/bhm/*/{train,valid,test}.pt`) load under `weights_only=True` (tested in an isolated interpreter, torch 2.16.0), so the permissive mode is not needed for them.
- `src/dora/engine.py:237,358` already uses `weights_only=True` for checkpoints.

**File references**: `src/data/features.py:104`, `src/data/features.py:150`

**Reproduction**

- `python -I -c "import torch,glob;[torch.load(p,weights_only=True) for p in glob.glob('features/bhm/*/*.pt')]"` succeeds.

**Problem.** A cache file received from elsewhere can run arbitrary code when loaded.

**Root cause** (hypothesis unless the evidence above says otherwise). The loader was written before the cache format was restricted to tensors, strings and integers.

**Current behaviour.** Permissive unpickling.

**Expected behaviour.** Restricted unpickling for every `.pt` the repository reads.

**Recommended solution.** Switch both calls to `weights_only=True`; add a test that writes and reloads a cache and a shard (the shard dict carries `int` and `str` fields). If a field fails to load, store it as a tensor or in a JSON side file rather than loosening the loader.

**Impact.** Scientific: None. Technical: Medium (code execution risk). User: Anyone who downloads a shared cache.

**Acceptance criteria**

- [ ] No `weights_only=False` in the repository.
- [ ] Existing caches still load.

**Testing requirements**

- Round-trip test for a cache and for a shard under `weights_only=True`.
- A test that a pickle containing a callable is refused.

### REPR-01 - Results do not record which model weights, code or libraries produced them

| | |
|---|---|
| Module | src/dora/encoders.py, src/encoders.py, scripts/train_dora.py, src/train.py |
| Category | Reproducibility / provenance |
| Severity | Medium |
| Confidence | Confirmed |
| Priority | P2 - The project's purpose is reproducibility, and the fix is cheap, so it is first among the P2 items. |
| Phase | Phase 2 - Data integrity and ML pipeline |
| Depends on | none |

**Evidence**

- `from_pretrained(name)` without `revision=` in `src/dora/encoders.py:29,38,48`, `src/encoders.py:83-84,118-125`, `scripts/extract_entities.py:51-73`.
- `scripts/train_dora.py:271-278` records torch, device, GPU name and the transformers version only. `src/train.py:203-233` (`write_result`) records no environment at all.
- No result records the code version, Python, numpy, scikit-learn or CUDA version, the tokenizer revision, or peak GPU memory. The unattended Kaggle cell writes `CODE_VERSION.txt` outside the result files.

**File references**: `src/dora/encoders.py:29-48`, `src/encoders.py:83-125`, `scripts/train_dora.py:271-278`, `src/train.py:203-233`, `scripts/extract_entities.py:51-73`

**Reproduction**

- `git grep -n from_pretrained -- '*.py' | grep -v revision`.
- `python -c "import json;print(json.load(open('runs/bhm/task1/clip-b32+xglm-564m/concat/seed0.json')).get('environment'))"` prints `None`.

**Problem.** If a Hub repository changes, the same command can silently load different weights, and the stored results cannot show it.

**Root cause** (hypothesis unless the evidence above says otherwise). Result schemas were written separately for the two pipelines (probe and DORA) and neither captured the model revision.

**Current behaviour.** Names only.

**Expected behaviour.** Each result file states the exact model commit hashes, code version and library versions.

**Recommended solution.** Pin `revision=<commit hash>` for CLIP, XGLM, the tokenizer, YOLOS and the NER model; take the hashes from a run that is already known to work and record them as constants beside `DATASET_REVISION`. Give both result writers one shared `environment()` that returns Python, torch, transformers, numpy, scikit-learn, CUDA, GPU name, code version (an environment variable `CODE_VERSION` when there is no `.git`), model revisions and `torch.cuda.max_memory_allocated()`.

**Impact.** Scientific: Medium. Technical: Low. User: Replicators can see whether they ran the same weights.

**Acceptance criteria**

- [ ] Every new result file has the full environment block.
- [ ] No `from_pretrained` call in `src/` or `scripts/` lacks a revision.

**Testing requirements**

- Monkeypatch `from_pretrained` and assert `revision` is passed.
- A test asserts the keys of the environment block in both result writers.

### ENG-01 - The encoder wiring that produces every real result has no automated test

| | |
|---|---|
| Module | src/dora/encoders.py, src/encoders.py |
| Category | Test coverage |
| Severity | Medium |
| Confidence | Confirmed |
| Priority | P2 - Everything the project reports passes through these classes, and CI cannot see them by design. |
| Phase | Phase 3 - Model, LLM and RAG core |
| Depends on | REPR-01 |

**Evidence**

- `git grep` finds `build_encoders` in tests only inside a name list (`tests/test_train_dora.py:20`); `ClipImage`, `XglmText` and `src/encoders.py` classes are referenced by no test.
- The only evidence of correct wiring is a manual run on eight memes for two epochs, described in `docs/dora-reproduction-plan.md` and not stored.
- CI deliberately omits `transformers` (`.github/workflows/tests.yml`), so even a test that existed would be skipped there.

**File references**: `src/dora/encoders.py:29-48`, `src/encoders.py`, `tests/test_train_dora.py:20`, `.github/workflows/tests.yml`

**Reproduction**

- `git grep -n 'ClipImage\|XglmText' tests/` returns nothing.

**Problem.** A change in the library's output shape or padding behaviour would not fail any test.

**Root cause** (hypothesis unless the evidence above says otherwise). By design: tests must not import `transformers`. No separate job covers the real classes.

**Current behaviour.** Plumbing tested on stand-ins; real encoders untested.

**Expected behaviour.** A small offline test builds each encoder from a tiny random config and checks shapes, dtype, `requires_grad` and the 49-token effect of XGLM's leading token.

**Recommended solution.** Add `tests/test_encoders_offline.py` using `CLIPVisionConfig` and `XGLMConfig` with tiny sizes (no download, `pytest.importorskip('transformers')`) and run it in a second, optional workflow job that installs `transformers` CPU. Keep a manual 'real checkpoint' check as a documented script, not a CI test.

**Impact.** Scientific: Medium. Technical: Medium. User: Replicators.

**Acceptance criteria**

- [ ] The offline test exists and passes where `transformers` is installed; CI states clearly that the job is separate.

**Testing requirements**

- Shape test for both encoders; test that the image tower is frozen in `DORA`; test the padding/attention-mask path.

### SCI-01 - A frozen-feature head already scores within noise of the paper's DORA in weighted F1

| | |
|---|---|
| Module | docs/variance-probe.md, runs/ (probe cells), docs/dora-reproduction-plan.md |
| Category | Baseline strength / scientific framing |
| Severity | Medium |
| Confidence | Potential (numbers Confirmed; interpretation not) |
| Priority | P2 - It invalidates nothing that exists today, so it is not P1. It becomes important the moment a result is compared with DORA: if a cheap head sits this close, 'improvement over DORA' means little unless that head is reported beside it. It waits for STAT-01 and for the DORA seeds, hence order 8. |
| Phase | Phase 4 - Evaluation, hallucination and interpretability |
| Depends on | STAT-01 |

**Evidence**

- Test weighted F1 of the repository's own frozen-feature heads (5 seeds, seeds 0-4, `python -m scripts.uncertainty <cell> --metric weighted_f1 --seeds 0 1 2 3 4`): task 1, CLIP B/32: 69.89 (seed sd 0.83); task 1, CLIP B/32 + XGLM-564M: 69.36 (1.51); task 2, CLIP B/32: 69.86 (1.05); task 2, CLIP B/32 + XGLM-564M: 71.65 (1.17).
- Paper, Table 3 (weighted F1, read from the PDF text): task 1 CLIP 0.600, ALBEF 0.670, DORA 0.718; task 2 ALBEF 0.668, DORA 0.720.
- Test-set noise of those heads (bootstrap over test memes): sd 1.78 to 1.79 on task 1 and 3.05 to 3.07 on task 2, so the unpaired detectable gap is 4.9 to 5.0 and 8.5. The paper's DORA lies 1.9 and 2.4 points above the two task-1 heads, and 2.1 and 0.35 points above the two task-2 heads (CLIP-only and CLIP+XGLM).

**File references**: `docs/variance-probe.md (correction section)`, `docs/dora-reproduction-plan.md ('What this does not do')`, `README.md ('Limits of this setup')`

**Reproduction**

- `python -m scripts.uncertainty runs/bhm/task1/openai__clip-vit-base-patch32/concat --metric weighted_f1 --seeds 0 1 2 3 4`
- Repeat for the other three cells listed in the evidence.

**Problem.** No document says that the frozen head sits this close to the published DORA number, and the plan states the reproduction criterion only against the paper's single run.

**Root cause** (hypothesis unless the evidence above says otherwise). Hypothesis: the paper's baselines (a fine-tuned CLIP with a softmax layer at 0.600, ALBEF at 0.670) were not tuned as heavily as DORA, or fine-tuning the text tower gives little here. This audit cannot tell which.

**Current behaviour.** The probe is described as 'not comparable with the paper' and left there.

**Expected behaviour.** Any comparison with DORA lists the frozen head as a named reference row, with its test-set interval, and states the caveats (different training, selected on validation macro F1, one published run).

**Recommended solution.** Add the frozen CLIP-B/32 and CLIP-B/32+XGLM heads as named reference rows in the final result table, with weighted F1, macro F1, seed sd and a paired meme-level interval against each DORA selection. State in the README that the head is not a reproduction of any published baseline. Do not describe any later method as an improvement over DORA unless it is also compared with these rows.

**Impact.** Scientific: Medium now, High if ignored later: a claimed gain over DORA could be a gain over a weak baseline. Technical: Low. User: Reviewers will ask for this baseline.

**Acceptance criteria**

- [ ] The results table contains the frozen-head rows beside DORA.
- [ ] The README and plan state the weighted-F1 closeness and its caveats in one paragraph.

**Testing requirements**

- A test reads the final table and fails if a DORA row has no frozen-head reference row for the same task and measure.

### DOC-01 - The README and the plan say no DORA result exists, while NOTES and the plan quote one

| | |
|---|---|
| Module | README.md, NOTES.md, docs/dora-reproduction-plan.md |
| Category | Documentation consistency |
| Severity | Medium |
| Confidence | Confirmed |
| Priority | P2 - A reader of the README is told the opposite of what the notes report. |
| Phase | Phase 6 - Documentation and research improvements |
| Depends on | PROV-01 |

**Evidence**

- README.md:11 and docs/dora-reproduction-plan.md:4: '**No DORA result exists yet.**'
- README.md:12-13: 'Nothing in this repository claims a number about any model.' while `docs/variance-probe.md`, `docs/knowledge-results.md`, NOTES.md:23 and the plan's Amendment 1 report numbers for models.
- NOTES.md:23 and plan lines 102-108 report a DORA task-2 seed-0 result.

**File references**: `README.md:7-14`, `docs/dora-reproduction-plan.md:4`, `NOTES.md:23`

**Reproduction**

- `grep -n 'No DORA result' README.md docs/*.md`; `grep -n '21.02' NOTES.md docs/*.md`.

**Problem.** Contradictory status statements.

**Root cause** (hypothesis unless the evidence above says otherwise). The status line was written before the first DORA seed ran and was not revisited.

**Current behaviour.** Contradiction.

**Expected behaviour.** A status line that matches the stored results.

**Recommended solution.** After PROV-01, rewrite the status paragraph: which results exist (probe, knowledge, DORA seeds so far), where they are, and that DORA is incomplete. Replace 'Nothing ... claims a number' with an accurate sentence.

**Impact.** Scientific: Low. Technical: None. User: Readers.

**Acceptance criteria**

- [ ] No document says no result exists while another quotes one.

**Testing requirements**

- A test fails if 'No DORA result exists' appears while a DORA result file is tracked.

### STAT-02 - Three selection rules and two tasks give up to six verdicts, with no headline designated

| | |
|---|---|
| Module | docs/dora-reproduction-plan.md, scripts/dora_criterion.py |
| Category | Statistical validity / multiplicity |
| Severity | Medium |
| Confidence | Potential |
| Priority | P2 - It becomes a problem only when the results arrive, and it costs nothing to fix before they do. |
| Phase | Phase 4 - Evaluation, hallucination and interpretability |
| Depends on | none |

**Evidence**

- `scripts/dora_criterion.py` prints a verdict per selection (accuracy, weighted F1, macro F1).
- The plan keeps accuracy as primary and calls the other two secondary, 'a forking path the paper has to say out loud' (Amendment 1), but does not say which verdict is the headline or how disagreement is reported.

**File references**: `scripts/dora_criterion.py`, `docs/dora-reproduction-plan.md (Amendment 1)`

**Reproduction**

- Run `python -m scripts.dora_criterion` on a cell that has secondary selections.

**Problem.** With a collapsed accuracy-selected seed the primary verdict is likely to differ from the other two; without a rule written beforehand, any of them can be quoted.

**Root cause** (hypothesis unless the evidence above says otherwise). Hypothesis: the amendment addressed the selection collapse but not how verdicts are reported.

**Current behaviour.** Three verdicts per task.

**Expected behaviour.** One designated headline verdict per task, written before the five seeds exist; the rest labelled descriptive.

**Recommended solution.** Add a short amendment: the headline is the primary selection (accuracy) per task; the other two are reported as descriptive; no correction is applied because there is one headline per task. State that, because two tasks are run, the paper reports two headline verdicts.

**Impact.** Scientific: Medium. Technical: Low. User: Reviewers.

**Acceptance criteria**

- [ ] The plan names the headline verdict and the reporting rule before the remaining seeds are run.

**Testing requirements**

- `dora_criterion` output labels the headline and the descriptive verdicts (a string test).

### REPR-03 - Seeds are fixed, but GPU determinism is not enforced and not measured

| | |
|---|---|
| Module | src/utils/seed.py, src/dora/engine.py |
| Category | Reproducibility / determinism |
| Severity | Medium |
| Confidence | Potential |
| Priority | P2 - The five-seed standard deviation is the noise estimate every claim uses; if part of it is kernel nondeterminism it is mislabelled. |
| Phase | Phase 2 - Data integrity and ML pipeline |
| Depends on | REPR-01 |

**Evidence**

- `set_seed` sets cudnn deterministic and benchmark off only (seed.py:22-24); `torch.use_deterministic_algorithms` and `CUBLAS_WORKSPACE_CONFIG` appear nowhere (`git grep` finds none).
- No document in the repository reports a twin-run comparison, so 'same seed' is used throughout without a measurement of what it guarantees on a GPU.
- The shuffle order is pinned per (seed, epoch) (`engine.py:269-270`), which fixes order but not GPU kernels.

**File references**: `src/utils/seed.py:16-24`, `src/dora/engine.py:269-270`

**Reproduction**

- On a GPU: run one seed twice with `--force` and compare `seed*.preds.npz` probabilities.

**Problem.** 'Same seed' may not mean 'same result' on GPU, and no document says how large the difference is.

**Root cause** (hypothesis unless the evidence above says otherwise). Hypothesis: attention and embedding backward use atomics whose summation order varies. Not measured.

**Current behaviour.** Seeds are described as reproducible.

**Expected behaviour.** The claim is limited to what was measured.

**Recommended solution.** Run one task-2 seed twice on the same GPU and store max |delta probability| and whether argmax predictions differ. If they differ, state that seed sd includes kernel noise; optionally enable deterministic algorithms and record the cost in seconds per step before adopting them.

**Impact.** Scientific: Medium. Technical: Low (a check) to Medium (if deterministic mode costs speed). User: Cost matters: deterministic mode can slow training.

**Blocked by.** The twin-run check needs a GPU session (not available in this environment).

**Acceptance criteria**

- [ ] A stored twin-run comparison exists, and the README states what 'seed' fixes.

**Testing requirements**

- CPU twin-run test on the tiny stand-in encoders asserts identical probabilities (documents the CPU guarantee only).

### REPR-02 - Dependencies are lower bounds only, with no lockfile or constraints

| | |
|---|---|
| Module | requirements.txt, requirements-dora.txt, .github/workflows/tests.yml |
| Category | Reproducibility / environment |
| Severity | Medium |
| Confidence | Confirmed |
| Priority | P2 - A dependency drift has already broken a run (sentencepiece against protobuf on Colab), and CI installs the newest versions each time. |
| Phase | Phase 6 - Documentation and research improvements |
| Depends on | REPR-01 |

**Evidence**

- Both requirement files use `>=` ranges (`torch>=2.2`, `numpy>=1.24`, `scikit-learn>=1.3`, ...); only `transformers` and `sentencepiece` have upper bounds.
- The audit environment has torch 2.16.0, scikit-learn 1.10.0, numpy 2.5.3, scipy 1.18.1; the Colab run reported torch 2.14.1+cu130 and transformers 4.57.6. They differ.
- `requirements-dora.txt:8-11` documents the protobuf VersionError that sentencepiece 0.2.3 caused on a Colab image.

**File references**: `requirements.txt:1-17`, `requirements-dora.txt:7-18`, `.github/workflows/tests.yml:40-48`

**Reproduction**

- `pip list` in two environments gives different versions for the same requirement files.

**Problem.** Two replicators can install different library versions and obtain different numbers.

**Root cause** (hypothesis unless the evidence above says otherwise). Ranges were chosen to avoid breaking Colab and Kaggle images.

**Current behaviour.** Ranges.

**Expected behaviour.** A `constraints-reported.txt` listing the exact versions of the environment that produced the reported results.

**Recommended solution.** Add `constraints-reported.txt` (exact versions from the run environment, taken from the environment block of REPR-01) and mention it in the README and in `scripts/kaggle_dora.sh`'s usage. Keep ranges in the requirement files.

**Impact.** Scientific: Medium. Technical: Low. User: Replicators.

**Acceptance criteria**

- [ ] `pip install -r requirements-dora.txt -c constraints-reported.txt` reproduces the reported environment.

**Testing requirements**

- Extend the existing `tests/test_requirements_dora.py`: every package named in the constraints file is also covered by a requirement.

### LABEL-01 - The precision samples that closed the name and object arms were judged by one non-native, unblinded reader

| | |
|---|---|
| Module | docs/data/*.json, docs/knowledge-plan.md, docs/knowledge-results.md |
| Category | Label quality / evidence |
| Severity | Medium |
| Confidence | Confirmed |
| Priority | P2 - Two decisions (the names arm closed; objects run with a weak detector) rest on these labels, and wide intervals are not the only risk: a systematic misreading of Bengali spans would bias them. |
| Phase | Phase 4 - Evaluation, hallucination and interpretability |
| Depends on | none |

**Evidence**

- `docs/knowledge-plan.md:236` and `:309`, `docs/knowledge-results.md:67`: 'one non-native, unblinded reader'. The samples are `docs/data/ner-precision-sample.json`, `ner-candidates-sample.json`, `object-precision-sample.json`.
- Reported precisions have wide intervals (`docs/knowledge-plan.md:85,127,282`): 18.3% (95% CI 10.6 to 29.9, 11 of 60 spans), 28.3% (18.5 to 40.8, 17 of 60), 50.6% (39.7 to 61.5, 39 of 77 detections).
- Two of the three label files carry a free-text `judge` note ('one reader, not blind, not a native speaker' and 'one reader, not blind'); `ner-precision-sample.json` is a bare list with no metadata. None records a name, a date or which tool or person made each judgement.

**File references**: `docs/knowledge-plan.md:85,127,236,282,309`, `docs/knowledge-results.md:67`, `docs/data/*.json`

**Reproduction**

- `python3 -c "import json;print(type(json.load(open('docs/data/ner-precision-sample.json'))))"` prints `list`: that file has nowhere to record a labeller.

**Problem.** 'The names arm is closed: no off-the-shelf Bengali extractor gives usable spans' is stated more firmly than a single non-native judgement can support.

**Root cause** (hypothesis unless the evidence above says otherwise). The author of the repository does not read Bengali (stated in the plan), so there was no native reader.

**Current behaviour.** Limitation noted in prose, not in the data files.

**Expected behaviour.** A native Bengali reader re-labels the same samples without seeing model scores, agreement is reported, and each file records its labeller.

**Recommended solution.** Ask one or two native Bengali readers to label the existing samples blind; add `labeller`, `date`, `blind` fields; report Cohen's kappa against the existing labels; restate the conclusions with the new precision. Until then, word the conclusions as 'on one non-native reader's judgement'.

**Impact.** Scientific: Medium. Technical: Low. User: Necessary before the conclusion appears in a paper.

**Blocked by.** Needs a native Bengali reader.

**Acceptance criteria**

- [ ] Each label file, including the bare-list one, carries labeller metadata (who, date, blind or not).
- [ ] Agreement with a native reader is reported.
- [ ] The knowledge results text matches the strength of the evidence.

**Testing requirements**

- A schema test requires `judge`, `date` and `blind` in every label file.

### RAI-01 - No ethics, privacy or AI-assistance statement of this repository's own

| | |
|---|---|
| Module | README.md, docs/ |
| Category | Responsible AI / disclosure |
| Severity | Medium |
| Confidence | Unresolved |
| Priority | P2 - Venues commonly ask for it, and the repository handles hateful content, images of real people and per-image detections. |
| Phase | Phase 6 - Documentation and research improvements |
| Depends on | none |

**Evidence**

- The base paper has an 'Ethical Considerations' section (privacy, biases, intended use) and a limitations section (verified in the PDF text). The repository's README has a licence list only.
- `scripts/extract_entities.py` runs an object detector and a name extractor over memes that show real people; the plan records that face identification was deliberately not pursued, but this decision is not in the README.
- Nothing in the repository states that code, labels and text were written with AI assistance.

**File references**: `README.md:131-139`, `docs/knowledge-plan.md:239-244`

**Reproduction**

- `grep -ril 'ethic\|privacy' README.md docs/` finds only the plan's face-identification note.

**Problem.** Hateful content handling, use restrictions, third-party image copyright and the AI-assistance disclosure are unaddressed.

**Root cause** (hypothesis unless the evidence above says otherwise). The repository was built as a research pipeline first.

**Current behaviour.** Absent.

**Expected behaviour.** A short `docs/ethics-and-limitations.md`.

**Recommended solution.** Write it: what the content is and who should not use it; no re-identification of individuals; the face-identification decision; licence of images (the card says MIT, the memes are third-party material, as the paper's own copyright remark suggests); the AI-assistance statement in the form the target venue asks for. Link it from the README.

**Impact.** Scientific: Low. Technical: None. User: Required by most venue checklists; honesty about AI assistance is the author's call and must be stated accurately.

**Acceptance criteria**

- [ ] The document exists, is linked from the README, and matches what the repository actually does.

**Testing requirements**

- A link-check test for the README entry.

### ENG-03 - The unattended Kaggle path has never been run, and its archive extraction differs from the documented snippet

| | |
|---|---|
| Module | notebooks/kaggle_unattended.py, docs/dora-kaggle.md |
| Category | Unexecuted execution path |
| Severity | Medium |
| Confidence | Unresolved |
| Priority | P2 - It is the planned way to run the remaining seeds without a browser. |
| Phase | Phase 5 - UX, architecture and performance |
| Depends on | REPR-01 |

**Evidence**

- `tests/test_kaggle_cell.py` drives the launcher against a stub `python`; Kaggle's secrets, the GitHub archive call, Save-and-Run-All behaviour and the session cap were not exercised (stated in `docs/dora-kaggle.md`).
- The cell calls `archive.extractall(..., filter='data')` directly (`notebooks/kaggle_unattended.py:56`), while the snippet in `docs/dora-kaggle.md:48-50` wraps it in `try/except TypeError` for Pythons without extraction filters. The two disagree.

**File references**: `notebooks/kaggle_unattended.py:56`, `docs/dora-kaggle.md:48-50`, `tests/test_kaggle_cell.py`

**Reproduction**

- Compare the two extraction snippets.

**Problem.** On a Python without the `filter` argument the cell would raise TypeError before training starts. Whether Kaggle's Python lacks it is not known.

**Root cause** (hypothesis unless the evidence above says otherwise). Two copies of the fetch code, edited separately.

**Current behaviour.** Divergent copies.

**Expected behaviour.** One copy; a smoke run on Kaggle before the long run.

**Recommended solution.** Give the cell the same try/except as the guide (or have the guide point to the cell as the only source). Do a `--limit 200 --epochs 1` smoke run on Kaggle first and record the seconds per step and the GPU type in the plan.

**Impact.** Scientific: None. Technical: Medium. User: Budget: a failed long run wastes quota.

**Blocked by.** Kaggle is unavailable to the user until the other session finishes.

**Acceptance criteria**

- [ ] A smoke run on Kaggle completes and its output is stored.
- [ ] One authoritative fetch snippet.

**Testing requirements**

- A test asserts the cell handles a missing `filter` argument (inject a stub tarfile that raises TypeError).

### ENG-02 - Resuming a checkpoint is not refused when data-side settings differ; the MADGRAD resume test is skipped

| | |
|---|---|
| Module | src/dora/engine.py, tests/test_dora_engine.py |
| Category | Robustness |
| Severity | Low |
| Confidence | Confirmed (gap); consequence Potential |
| Priority | P3 - Resuming is optional (`--ckpt-dir`); neither `scripts/kaggle_dora.sh` nor the Kaggle cell passes it. |
| Phase | Phase 3 - Model, LLM and RAG core |
| Depends on | none |

**Evidence**

- `Settings.fingerprint()` (engine.py:80-91) lists task, epochs, lr, weight decay, optimiser, selection, scheduler step and seed. Batch size, image normalisation and max length are not fields of `Settings` (they are built from `args` outside it, `scripts/train_dora.py:260-269`), so a checkpoint written under one set can be resumed under another; a different head count would fail only through a shape mismatch.
- The resume test for MADGRAD, the optimiser used in every real run, is skipped when `madgrad` is absent (`tests/test_dora_engine.py:145-150`). It was skipped in this audit's run and CI does not install it.

**File references**: `src/dora/engine.py:80-91`, `tests/test_dora_engine.py:145-150`

**Reproduction**

- `python -m pytest tests/ -rs` lists the skip.

**Problem.** A resumed run could mix settings without any warning; the real optimiser's state restore has not been exercised in this environment.

**Root cause** (hypothesis unless the evidence above says otherwise). Data-side settings are held by the loaders, outside `Settings`.

**Current behaviour.** Partial fingerprint.

**Expected behaviour.** The fingerprint covers everything that changes what a seed means.

**Recommended solution.** Pass `batch_size`, `heads`, `normalisation` and `max_len` into the fingerprint (`TRACKED` in `scripts/train_dora.py:62-72` already lists the settings that name a result cell). Install `madgrad` (pure Python) in CI or run the skipped test once in the Colab/Kaggle environment and record the result.

**Impact.** Scientific: Low. Technical: Low. User: Minor.

**Acceptance criteria**

- [ ] Resuming with a changed batch size or normalisation is refused with a message naming the setting.
- [ ] The MADGRAD resume test has run at least once and its result is noted.

**Testing requirements**

- Resume under a different batch size: expect ValueError.
- Remove the skip by installing madgrad in the test environment.

### EVAL-01 - Task-2 AUROC is computed on row-normalised sigmoid scores

| | |
|---|---|
| Module | src/dora/model.py |
| Category | Metric definition |
| Severity | Low |
| Confidence | Confirmed (analytical); size not measured |
| Priority | P3 - The paper reports precision, recall and F1, not AUROC, so no comparison depends on it. |
| Phase | Phase 4 - Evaluation, hallucination and interpretability |
| Depends on | none |

**Evidence**

- `to_probabilities` divides the four sigmoid outputs by their row sum (model.py:144-154). The docstring correctly says the argmax does not move.
- One-vs-rest AUROC ranks examples by a class's score across examples; dividing each row by its own sum changes that ranking, so the reported AUROC (73.96 in the seed-0 run, per pasted output) is for the normalised score, not for the model's output.

**File references**: `src/dora/model.py:144-154`, `src/utils/metrics.py:61-71`

**Reproduction**

- Construct two examples with sigmoid outputs (0.9, 0.9, 0.1, 0.1) and (0.5, 0.1, 0.1, 0.1): the ordering on class 0 flips after normalisation.

**Problem.** AUROC for DORA task 2 is not comparable with AUROC of the softmax heads, and the file does not label it.

**Root cause** (hypothesis unless the evidence above says otherwise). `compute_metrics` expects rows that sum to one; the sigmoid head does not produce them.

**Current behaviour.** Unlabelled.

**Expected behaviour.** Labelled, or omitted for DORA.

**Recommended solution.** Either store the AUROC computed on raw sigmoid scores under a different key, or drop AUROC for the DORA task-2 cell and say so in `summarise`.

**Impact.** Scientific: Low. Technical: Low. User: Minor.

**Acceptance criteria**

- [ ] DORA task-2 AUROC is either absent or explicitly named as computed on normalised sigmoid scores.

**Testing requirements**

- A two-example test shows normalisation changes the AUROC ranking; a test pins the label in the summary.

### DATA-02 - 598 images no CSV references, 39 memes unaccounted for, and a dataset card that disagrees with the CSVs

| | |
|---|---|
| Module | data/bhm |
| Category | Data provenance |
| Severity | Low |
| Confidence | Confirmed (counts); cause Unresolved |
| Priority | P3 - Unreferenced images are never read, so training is unaffected. It matters only for how the dataset is described. |
| Phase | Phase 2 - Data integrity and ML pipeline |
| Depends on | none |

**Evidence**

- `data/bhm/Memes/` holds 7,707 image files plus `metadata.jsonl`; the task-1 CSVs reference 7,109 of them; 598 images are referenced by no CSV; none is missing.
- The paper says 7,532 collected, 299 discarded, 85 more discarded in labelling, 7,148 final (verified in the PDF: 7,532 - 299 - 85 = 7,148). The CSVs hold 7,109 distinct memes, 39 fewer.
- The dataset card header (`data/bhm/README.md`) declares `Labels: int32`; the CSVs contain strings (`hate`, `non-hate`, `TI`).

**File references**: `src/data/bhm.py:68-96`, `README.md ('One discrepancy to know about')`

**Reproduction**

- Run snippet A.1 and read the `files on disk` line.

**Problem.** It is not known whether the 598 extra images and the 39 missing memes are related, nor which version of the data the paper evaluated.

**Root cause** (hypothesis unless the evidence above says otherwise). Hypothesis: the unreferenced images are memes dropped during curation, but nothing in the corpus says so. Unresolved.

**Current behaviour.** The README states the 39 discrepancy; it does not mention the 598 images or the card mismatch.

**Expected behaviour.** The dataset section states all three facts and says that the cause is unknown.

**Recommended solution.** Add the 598 and the card mismatch to the README's discrepancy paragraph. Ask the dataset authors (the paper lists contacts) whether the 598 images are the removed memes. Do not train on the unreferenced images.

**Impact.** Scientific: Low. Technical: Low. User: Dataset size claims in a paper must match the data used.

**Acceptance criteria**

- [ ] The README states 7,109 / 7,148 / 598 and the card mismatch, with the cause marked unknown or answered by the authors.

**Testing requirements**

- `tests/test_bhm.py`: a test pins that the loader reads only CSV-referenced images (an extra file in a fixture folder is ignored).

### DATA-03 - The downloaded corpus is checked for existence, not for content

| | |
|---|---|
| Module | scripts/download_bhm.py |
| Category | Data integrity |
| Severity | Low |
| Confidence | Confirmed |
| Priority | P3 - The revision is pinned, which already ties the data to one commit; a content hash would add protection only against a corrupted or altered local copy. |
| Phase | Phase 2 - Data integrity and ML pipeline |
| Depends on | none |

**Evidence**

- `report()` (download_bhm.py:111-133) counts rows and checks that files exist; there is no checksum.
- Result files record `dataset_revision` as a constant (`scripts/train_dora.py:256`, `src/train.py:226`), not a digest of the files actually read.

**File references**: `scripts/download_bhm.py:111-133`, `scripts/train_dora.py:256`, `src/train.py:226`

**Reproduction**

- Truncate one image in a scratch copy of `data/bhm`: `--check-only` still reports 'local copy verified'.

**Problem.** A partially written or edited image passes the check and is recorded as the pinned revision.

**Root cause** (hypothesis unless the evidence above says otherwise). The check was written against missing files (a past mirror problem), not against altered ones.

**Current behaviour.** Existence check.

**Expected behaviour.** A manifest of file hashes for the pinned revision, verified on download and recorded in results.

**Recommended solution.** Generate `docs/data/bhm-manifest.sha256` once from a verified copy (file names and SHA-256, about 7,700 lines); verify it in `--check-only`; store the manifest's own hash in each result file.

**Impact.** Scientific: Low. Technical: Low. User: Minor.

**Acceptance criteria**

- [ ] A corrupted file in a scratch copy makes `--check-only` fail naming the file.
- [ ] Result files carry the manifest hash.

**Testing requirements**

- A fixture corpus with a changed byte fails verification; an intact one passes.

### PERF-01 - No profile of where a training step spends its time; the frozen image tower is recomputed every epoch

| | |
|---|---|
| Module | src/dora/data.py, src/dora/model.py |
| Category | Performance / cost |
| Severity | Low |
| Confidence | Potential |
| Priority | P3 - Cost matters (about 75 minutes per task-2 seed on a free T4), but the size of any saving is unknown. |
| Phase | Phase 5 - UX, architecture and performance |
| Depends on | REPR-01 |

**Evidence**

- One step at batch 4 takes 0.36 to 0.38 s on a Colab T4 (documented, from pasted output); peak GPU memory was not recorded.
- Every epoch decodes and resizes every image with PIL (`src/dora/data.py:32-41`, called from `__getitem__` at `:72-81`) and runs the frozen CLIP tower under `no_grad` (`src/dora/model.py:113-117`). There is no image augmentation, so the 512-d vector of each meme is identical in every epoch.

**File references**: `src/dora/data.py:32-41,72-81`, `src/dora/model.py:113-117`, `docs/dora-reproduction-plan.md ('Cost')`

**Reproduction**

- Profile 50 steps with `torch.profiler` on a GPU.

**Problem.** Possibly redundant compute; unmeasured.

**Root cause** (hypothesis unless the evidence above says otherwise). The reproduction mirrors the released script, which also recomputes the image features.

**Current behaviour.** No profile.

**Expected behaviour.** A profile first; a change only if the image path is a meaningful share of the step.

**Recommended solution.** Profile before changing anything. If the image tower plus decoding is a large share, cache the frozen image vectors (note that a cache must not change numerical results: compare probabilities against an uncached run). Record peak GPU memory in results (REPR-01).

**Impact.** Scientific: None, provided results are compared. Technical: Low. User: GPU hours.

**Blocked by.** Needs a GPU session.

**Acceptance criteria**

- [ ] A stored profile exists.
- [ ] If a cache is added, predictions match the uncached run within float tolerance.

**Testing requirements**

- A test that cached and uncached image vectors give identical probabilities on the stand-in encoders.

### SCI-02 - Documented departures from the paper's text, and options that exist but have never been evaluated

| | |
|---|---|
| Module | src/dora/model.py, src/dora/data.py, scripts/train_dora.py |
| Category | Methodology / implementation vs description |
| Severity | Low |
| Confidence | Unresolved |
| Priority | P3 - The departures are documented and deliberate; this is a scoping risk for wording, not a defect. |
| Phase | Phase 3 - Model, LLM and RAG core |
| Depends on | PROV-01 |

**Evidence**

- `src/dora/model.py:10-18`: the image side is one vector copied across 50 positions, the second attention branch cannot depend on the caption, and padding is averaged in. The plan table lists each with where it was seen in the authors' script.
- The plan states: 'Whether the second-branch and padding behaviours change accuracy has not been measured.'
- `--normalisation clip`, `--scheduler-step batch` and `--optimizer adamw|sgd` exist in `scripts/train_dora.py:118-129` and have no result cell in the repository.

**File references**: `src/dora/model.py:8-22`, `docs/dora-reproduction-plan.md (table 'What is reproduced')`, `scripts/train_dora.py:118-129`

**Reproduction**

- `ls runs/bhm/task*/dora` finds no cell; `python -m scripts.train_dora --help` lists the options.

**Problem.** Statements such as 'DORA reaches X' would describe the released script's behaviour, not the architecture in the paper's Figure 2 text.

**Root cause** (hypothesis unless the evidence above says otherwise). The authors' script and their text differ; this repository follows the script on purpose.

**Current behaviour.** Documented in the plan; not repeated in the README.

**Expected behaviour.** Every results table and the abstract name 'released-script DORA'.

**Recommended solution.** Use the term 'released-script DORA' wherever a number is reported. Do not spend GPU budget on the unevaluated options unless a claim depends on them; each task-2 seed cost about 75 minutes on a Colab T4.

**Impact.** Scientific: Low. Technical: None. User: Avoids over-claiming.

**Acceptance criteria**

- [ ] Every table caption and the abstract use the qualified name.

**Testing requirements**

- A test greps the README and results tables for unqualified 'DORA' next to a number.

### DOC-02 - README layout and run instructions omit the DORA code and the Kaggle/Colab paths

| | |
|---|---|
| Module | README.md |
| Category | Documentation completeness |
| Severity | Low |
| Confidence | Confirmed |
| Priority | P3 - Navigation only. |
| Phase | Phase 6 - Documentation and research improvements |
| Depends on | DOC-01 |

**Evidence**

- The 'Layout' block (README.md:78-89) lists `src/data`, `src/encoders.py`, `src/models`, `src/train.py`, `src/utils/bootstrap.py`, `scripts/` and one doc; it omits `src/dora/`, `scripts/train_dora.py`, `scripts/dora_criterion.py`, `scripts/kaggle_dora.sh`, `notebooks/`, `docs/dora-*.md`, `docs/knowledge-*.md`.
- The 'Run' block has no DORA command.

**File references**: `README.md:78-110`

**Reproduction**

- Read the README layout and run blocks.

**Problem.** A new reader cannot find the main code path.

**Root cause** (hypothesis unless the evidence above says otherwise). Layout was written before DORA.

**Current behaviour.** Stale.

**Expected behaviour.** Current.

**Recommended solution.** Add the missing paths and a four-line DORA run section pointing to `docs/dora-kaggle.md`.

**Impact.** Scientific: None. Technical: None. User: Readers.

**Acceptance criteria**

- [ ] Every top-level code folder appears in the layout.

**Testing requirements**

- A test lists top-level folders and checks each is named in the README layout.

---

## E. Validation summary

### E.1 Tests and checks executed

| Check | Result | Command or source |
|---|---|---|
| Test suite | 225 passed, 1 skipped, 19.18 s | `python -m pytest tests/ -q -rs` |
| The skipped test | `tests/test_dora_engine.py:150`, MADGRAD resume: the `madgrad` package is not installed here (ENG-02) | `-rs` output |
| Lint and format | `ruff check .` and `ruff format --check .` pass (69 files) | `ruff check .`; `ruff format --check .` |
| CI at the audited commit | `test (3.10)` and `test (3.12)` both succeeded on `bb4fcc1532ed` | GitHub check runs |
| Python 3.10 locally | Not executed; covered only by CI | - |

### E.2 Independent verification

| Quantity | Independent result | Compared with | Agrees |
|---|---|---|---|
| Corpus sizes, classes, within-split duplicates, task 2 subset | Recomputed from CSVs | README, plan | Yes |
| Images on disk and referenced | 7,707 files; 7,109 referenced; 598 unreferenced; 0 missing | README (39-meme gap only) | Yes; 598 is new |
| Byte-identical images (SHA-256) | 5 groups; 3 cross-split (2 test, 1 validation twins of train); one label conflict | README reports CLIP view only | Consistent; exact count is new |
| CLIP near-duplicates at 0.99 | test 5 of 711, validation 3 of 640 | README | Yes |
| Stored test metrics from stored predictions | 65 files; largest difference 0.00e+00; test uids and labels match the CSVs | Result JSON | Yes |
| Document statistics (objects versus baseline, 10 seeds) | diff -0.30, 95% [-2.10, +1.51], p 0.719; TOST p 0.031; bootstrap 95% [-1.03, +0.45] | docs/knowledge-results.md | Yes (bootstrap interval differs in the second decimal, within Monte-Carlo error and a different generator) |
| Weighted-F1 test-set sd, task 1 CLIP B/32 | 1.78 by the repository's code, matched by Appendix A.4 | docs/variance-probe.md | Yes |
| Paper claims (flow of 7,532 to 7,148; Table 3; macro 0.32 to 0.45) | Read in the PDF text | README, plan | Yes |
| Credentials in files and history | None found | Search for token prefixes and secret names | Yes |

### E.3 Not executed or not verifiable

- Any DORA GPU result. The task-2 seed-0 numbers reach this audit only as pasted notebook output (PROV-01).
- The Kaggle unattended cell and the Drive save and restore on real services (ENG-03).
- Feature extraction with real checkpoints and the real-encoder wiring (ENG-01); only the stored caches were loaded.
- Re-training any head: the audit was forbidden to write result files, so stored predictions were recomputed, not regenerated.
- GPU peak memory, Kaggle GPU speed, task-1 time per seed (an estimate), CUDA determinism (REPR-03, PERF-01).
- Whether the released-script quirks change accuracy (SCI-02).
- Native-reader validation of the precision labels (LABEL-01).
- A dependency vulnerability scan (no `pip-audit` here).
- The cause of the 598 unreferenced images and the 39-meme gap (DATA-02).

### E.4 Runtime verification status

| Path | Status |
|---|---|
| Tests and lint (local, CPU) | Executed |
| Data and result checks (local, CPU) | Executed, read-only |
| Head training and extraction | Not re-run; stored artefacts checked |
| DORA training on a T4 | Run by the owner; this audit saw pasted output only |
| Kaggle cell | Not run anywhere |

### E.5 Limitations of this audit

- Findings marked Potential rest on a hypothesis that was not tested; the finding says which.
- A dHash scan flagged 75 cross-split pairs. It was rejected as evidence: it is too coarse for this corpus (identical hashes on visibly different memes). Only byte-identical and CLIP-feature evidence is used.
- One auditor, no second reviewer. Numbers can be re-derived by Appendix A; judgements cannot.
- The paper's own code and per-meme predictions were not available, so the DORA criterion stays a seed-level screen.

## Appendix A. Verification code

Every script reads the repository and writes nothing in it. Paths assume the repository at `/home/user/acl-inhuncement`; change them to your clone.

### A.1 `data_checks.py`

Corpus and image checks (read-only). Set `ROOT` to the corpus folder. Step 4 (the perceptual-hash scan) is the one rejected in E.5; it is kept only so the reason can be seen.

```python
"""Independent data checks for the audit. Reads the corpus only; writes nothing in the repo."""

import csv, hashlib, sys, collections, json
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path("/home/user/acl-inhuncement/data/bhm")
SPLITS = ("train", "valid", "test")


def rows(task, split):
    with (ROOT / "data" / f"{split}-{task}.csv").open(
        encoding="utf-8", newline=""
    ) as h:
        return list(csv.DictReader(h))


t1 = {s: rows("task1", s) for s in SPLITS}
t2 = {s: rows("task2", s) for s in SPLITS}
out = {}

# 1. sizes, classes, within-split duplicates, task2 subset consistency
for s in SPLITS:
    c1 = collections.Counter(r["Labels"] for r in t1[s])
    c2 = collections.Counter(r["Labels"] for r in t2[s])
    dup1 = len(t1[s]) - len({r["image_name"] for r in t1[s]})
    hate = {
        r["image_name"] for r in t1[s] if r["Labels"].strip() not in ("non-hate", "0")
    }
    out[s] = dict(
        n1=len(t1[s]),
        n2=len(t2[s]),
        c1=dict(c1),
        c2=dict(c2),
        dup_within=dup1,
        task2_equals_t1_nonnonhate=(hate == {r["image_name"] for r in t2[s]}),
    )
print(json.dumps(out, indent=1))

# 2. orphan images
referenced = {r["image_name"] for s in SPLITS for r in t1[s]}
files = {p.name for p in (ROOT / "Memes").iterdir() if p.is_file()}
print(
    "files on disk:",
    len(files),
    "| referenced by task1 CSVs:",
    len(referenced),
    "| on disk but unreferenced:",
    len(files - referenced),
    "| referenced but absent:",
    len(referenced - files),
)
split_of = {r["image_name"]: s for s in SPLITS for r in t1[s]}
print(
    "cross-split filename overlap:",
    sum(
        1
        for s1 in SPLITS
        for s2 in SPLITS
        if s1 < s2
        for n in {r["image_name"] for r in t1[s1]} & {r["image_name"] for r in t1[s2]}
    ),
)


# 3. byte-identical files, 4. perceptual hash near-duplicates
def dhash(path, size=8):
    with Image.open(path) as im:
        g = im.convert("L").resize((size + 1, size), Image.Resampling.LANCZOS)
    a = np.asarray(g, dtype=np.int16)
    return (a[:, 1:] > a[:, :-1]).flatten()


sha = collections.defaultdict(list)
hashes = {}
for name in sorted(files):
    p = ROOT / "Memes" / name
    sha[hashlib.sha256(p.read_bytes()).hexdigest()].append(name)
    try:
        hashes[name] = dhash(p)
    except Exception as e:
        print("unreadable:", name, type(e).__name__)
dups = [v for v in sha.values() if len(v) > 1]
print(
    "byte-identical groups:", len(dups), "| files in them:", sum(len(v) for v in dups)
)
cross = [v for v in dups if len({split_of.get(n, "orphan") for n in v}) > 1]
print("  of which span more than one split (or orphan):", len(cross))
for v in cross[:10]:
    print("   ", [(n, split_of.get(n, "orphan")) for n in v])

names = [n for n in sorted(hashes) if n in referenced]
H = np.stack([hashes[n] for n in names]).astype(np.uint8)
split_arr = np.array([split_of[n] for n in names])
label1 = {r["image_name"]: r["Labels"] for s in SPLITS for r in t1[s]}
near = []
for i in range(len(names)):
    d = (H[i + 1 :] != H[i]).sum(axis=1)
    for j in np.nonzero(d <= 4)[0]:
        j = i + 1 + j
        if split_arr[i] != split_arr[j]:
            near.append(
                (int(d[j - i - 1]), names[i], split_arr[i], names[j], split_arr[j])
            )
print("cross-split pairs with dHash hamming <= 4:", len(near))
bytrain = [x for x in near if "train" in (x[2], x[4])]
print("  involving train and an evaluation split:", len(bytrain))
print(
    "  test-vs-train:",
    sum(1 for x in near if {x[2], x[4]} == {"train", "test"}),
    "| valid-vs-train:",
    sum(1 for x in near if {x[2], x[4]} == {"train", "valid"}),
    "| valid-vs-test:",
    sum(1 for x in near if {x[2], x[4]} == {"valid", "test"}),
)
for x in sorted(near)[:25]:
    print("  ", x, "labels:", label1[x[1]], "/", label1[x[3]])


# 5. identical captions across splits
def norm(t):
    return " ".join(t.split()).lower()


cap = collections.defaultdict(list)
for s in SPLITS:
    for r in t1[s]:
        cap[norm(r["Captions"])].append((s, r["image_name"], r["Labels"]))
shared = {c: v for c, v in cap.items() if len({x[0] for x in v}) > 1 and c}
print("captions (normalised, non-empty) appearing in more than one split:", len(shared))
conflict = {c: v for c, v in shared.items() if len({x[2] for x in v}) > 1}
print("  with conflicting task-1 labels:", len(conflict))
evalrows = sum(1 for c, v in shared.items() for x in v if x[0] in ("valid", "test"))
print("  eval-split memes whose caption also occurs in another split:", evalrows)
empty = sum(1 for s in SPLITS for r in t1[s] if not norm(r["Captions"]))
print("empty captions:", empty)
```

### A.2 `clip_dups.py`

CLIP-feature near-duplicates against the training split, using the stored caches.

```python
import sys, collections, csv
from pathlib import Path
import numpy as np, torch

sys.path.insert(0, "/home/user/acl-inhuncement")
from src.data.features import FeatureCache

D = Path("/home/user/acl-inhuncement/features/bhm/openai__clip-vit-base-patch32")
cache = {s: FeatureCache(D, s).load() for s in ("train", "valid", "test")}
lab = {}
for s in ("train", "valid", "test"):
    with open(
        f"/home/user/acl-inhuncement/data/bhm/data/{s}-task1.csv",
        encoding="utf-8",
        newline="",
    ) as h:
        for r in csv.DictReader(h):
            lab[r["image_name"]] = (
                s,
                r["Labels"],
                " ".join(r["Captions"].split()).lower(),
            )


def unit(x):
    x = x.float()
    return x / x.norm(dim=1, keepdim=True)


tr = unit(cache["train"]["image_features"])
for split in ("valid", "test"):
    ev = unit(cache[split]["image_features"])
    sim = ev @ tr.T
    best, idx = sim.max(dim=1)
    for thr in (0.99, 0.98, 0.95):
        print(f"{split}: cos>= {thr}: {(best >= thr).sum().item()} of {len(best)}")
    hits = torch.nonzero(best >= 0.99).flatten().tolist()
    for i in hits:
        u, v = cache[split]["uids"][i], cache["train"]["uids"][idx[i]]
        print(
            f"   {best[i]:.4f} {u} ~ {v}  labels {lab[u][1]}/{lab[v][1]}  same caption {lab[u][2] == lab[v][2]}"
        )
```

### A.3 `recompute.py`

Stored test metrics against hand-written numpy.

```python
"""Recompute stored test metrics from saved predictions with hand-written numpy, not the repo's code."""

import csv, json, sys
from pathlib import Path
import numpy as np

RUNS = Path("/home/user/acl-inhuncement/runs/bhm")
CLASSES = {"task1": ("non-hate", "hate"), "task2": ("TI", "TO", "TC", "TS")}
CSV = Path("/home/user/acl-inhuncement/data/bhm/data")


def f1_by_hand(y, p, k):
    cm = np.zeros((k, k), dtype=np.int64)
    for a, b in zip(y, p):
        cm[a, b] += 1
    tp = np.diag(cm).astype(float)
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp
    den = 2 * tp + fp + fn
    f1 = np.where(den > 0, 2 * tp / np.where(den > 0, den, 1), 0.0)
    sup = cm.sum(1)
    return tp.sum() / cm.sum(), f1.mean(), (f1 * sup).sum() / sup.sum(), f1, sup


worst = 0.0
n_files = 0
label_mismatch = 0
uid_mismatch = 0
for task in ("task1", "task2"):
    names = CLASSES[task]
    gold = {}
    with open(CSV / f"test-{task}.csv", encoding="utf-8", newline="") as h:
        for r in csv.DictReader(h):
            gold[r["image_name"]] = names.index(r["Labels"].strip())
    for js in sorted(RUNS.glob(f"{task}/*/*/seed*.json")):
        res = json.loads(js.read_text())
        npz = np.load(js.with_suffix("").with_suffix(".preds.npz"), allow_pickle=False)
        uids, y, probs = npz["uids"], npz["labels"], npz["probabilities"]
        p = probs.argmax(1)
        # labels in the npz must be the CSV's labels for the same memes
        if set(uids) != set(gold):
            uid_mismatch += 1
        label_mismatch += int(sum(gold[u] != l for u, l in zip(uids, y)))
        acc, macro, weighted, f1, sup = f1_by_hand(y, p, len(names))
        t = res["test"]
        diffs = [
            abs(acc - t["accuracy"]),
            abs(macro - t["macro_f1"]),
            abs(weighted - t["weighted_f1"]),
        ]
        diffs += [abs(f1[i] - t["per_class_f1"][n]) for i, n in enumerate(names)]
        diffs += [abs(int(sup[i]) - t["support"][n]) for i, n in enumerate(names)]
        worst = max(worst, max(diffs))
        n_files += 1
print(
    f"files recomputed: {n_files}; largest |stored - recomputed| over accuracy, macro, weighted, per-class F1, support: {worst:.2e}"
)
print(
    "test uid sets differing from the CSV:",
    uid_mismatch,
    "| labels in npz disagreeing with the CSV:",
    label_mismatch,
)
```

### A.4 `stats_check.py`

The documented statistics, with an independent random generator.

```python
"""Independent recomputation of statistics reported in docs/. Own code, own RNG."""

import json
from pathlib import Path
import numpy as np
from scipy import stats

R = Path("/home/user/acl-inhuncement/runs/bhm/task1/clip-b32+xglm-564m")


def load(cell, n=10):
    runs = [json.loads((R / cell / f"seed{s}.json").read_text()) for s in range(n)]
    z = [np.load(R / cell / f"seed{s}.preds.npz") for s in range(n)]
    return runs, z


def macro(y, p, k=2):
    f = []
    for c in range(k):
        tp = ((y == c) & (p == c)).sum()
        fp = ((y != c) & (p == c)).sum()
        fn = ((y == c) & (p != c)).sum()
        f.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0)
    return float(np.mean(f))


base, zb = load("concat")
obj, zo = load("concat+objects")
shuf, zs = load("concat+objects-shuffled")
a = np.array([r["test"]["macro_f1"] for r in obj]) * 100
b = np.array([r["test"]["macro_f1"] for r in base]) * 100
d = a - b
sem = d.std(ddof=1) / np.sqrt(len(d))
t = stats.t.ppf(0.975, len(d) - 1)
print(
    f"baseline {b.mean():.2f} +/- {b.std(ddof=1):.2f} | objects {a.mean():.2f} +/- {a.std(ddof=1):.2f}"
)
print(
    f"diff {d.mean():+.2f}  CI [{d.mean() - t * sem:+.2f}, {d.mean() + t * sem:+.2f}]  p={stats.ttest_1samp(d, 0).pvalue:.3f}   (doc: -0.30, [-2.10,+1.51], 0.72)"
)
m = 2.0
pl = stats.t.sf((d.mean() + m) / sem, 9)
pu = stats.t.cdf((d.mean() - m) / sem, 9)
print(f"TOST +/-2: p={max(pl, pu):.3f}   (doc: 0.031)")

# paired bootstrap over memes, my own RNG; seed-averaged macro F1 per resample
y = zb[0]["labels"]
assert all((z["labels"] == y).all() for z in zb + zo)
Pb = np.stack([z["probabilities"].argmax(1) for z in zb])
Po = np.stack([z["probabilities"].argmax(1) for z in zo])
rng = np.random.default_rng(12345)
n = len(y)
diffs = []
for _ in range(2000):
    i = rng.integers(0, n, n)
    diffs.append(
        100
        * (
            np.mean([macro(y[i], p[i]) for p in Po])
            - np.mean([macro(y[i], p[i]) for p in Pb])
        )
    )
diffs = np.array(diffs)
print(
    f"bootstrap diff {diffs.mean():+.2f}  95% [{np.percentile(diffs, 2.5):+.2f}, {np.percentile(diffs, 97.5):+.2f}]   (doc: -0.30, [-1.06,+0.45])"
)
print(
    f"  90% [{np.percentile(diffs, 5):+.2f}, {np.percentile(diffs, 95):+.2f}]  (doc: [-0.94,+0.34])"
)

# shuffled control vs objects (a documented descriptive comparison)
c = np.array([r["test"]["macro_f1"] for r in shuf]) * 100
dd = a - c
print(
    f"objects - shuffled {dd.mean():+.2f}  p={stats.ttest_1samp(dd, 0).pvalue:.3f}   (doc: -0.93, p=0.065)"
)

# weighted-F1 test-set sd for the probe, task1 CLIP B/32 (my own bootstrap): doc correction says 1.78
R2 = Path(
    "/home/user/acl-inhuncement/runs/bhm/task1/openai__clip-vit-base-patch32/concat"
)
zz = [np.load(R2 / f"seed{s}.preds.npz") for s in range(5)]
y2 = zz[0]["labels"]
P = np.stack([z["probabilities"].argmax(1) for z in zz])


def wf(y, p, k=2):
    tot = 0.0
    for c in range(k):
        tp = ((y == c) & (p == c)).sum()
        fp = ((y != c) & (p == c)).sum()
        fn = ((y == c) & (p != c)).sum()
        den = 2 * tp + fp + fn
        tot += (2 * tp / den if den else 0.0) * (y == c).sum()
    return tot / len(y)


rng = np.random.default_rng(777)
n = len(y2)
vals = np.empty((2000, 5))
for b in range(2000):
    i = rng.integers(0, n, n)
    vals[b] = [wf(y2[i], p[i]) for p in P]
print(
    f"weighted-F1 test-set sd (mean over 5 seeds of per-seed bootstrap sd): {100 * vals.std(axis=0, ddof=1).mean():.2f}   (doc: 1.78)"
)
```

### A.5 One-line checks

```bash
python -m pytest tests/ -q -rs && ruff check . && ruff format --check .
git grep -n -i -E '\.generate\(|retriev|vector.?store|faiss|chroma|rerank|\bshap\b|\blime\b|captum|saliency|streamlit|gradio|flask|fastapi|langchain' -- '*.py' '*.sh' 'requirements*.txt' '*.yml'
git grep -n 'weights_only=False\|from_pretrained' -- '*.py'
git log --all -p -S github_pat_ --oneline | head
```
