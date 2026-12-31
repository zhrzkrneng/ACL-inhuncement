# Phase 4 - Evaluation, hallucination and interpretability

Metrics, statistics, labels used as evidence. The repository has no generation and no explanation method, so hallucination and interpretability audits do not apply; only evaluation and statistics do.

Full records (root cause, impact, reproduction) are in section D of [`docs/audits/comprehensive-audit.md`](../audits/comprehensive-audit.md).

## STAT-01

**The paired bootstrap over test memes exists for macro F1 only; the paper's measure is weighted F1**

| | |
|---|---|
| Priority | P2: Every comparison the paper makes is in weighted F1, so the claim 'inside the noise' needs a paired interval in that measure. |
| Severity / confidence | Medium / Confirmed |
| Roadmap position | 2 of 21 |
| Depends on | none |

**Problem.** No paired, meme-level interval exists for the paper's measure.

**Evidence**

- `scripts/compare_cells.py:131-133` prints 'the bootstrap over memes is implemented for macro_f1 only' and returns for any other metric.
- `scripts/dora_criterion.py` decides 'consistent' from the seed mean plus or minus two seed standard deviations only; it carries no test-set term.
- `scripts/uncertainty.py --metric weighted_f1` (added in commit c8db80b) reports the test-set sd, but not a paired difference.

**Solution.** Give `paired_bootstrap_difference` a `metric` argument that calls `bootstrap_metric`; remove the early return; extend tests with a weighted-F1 case pinned to scikit-learn. Print the meme-level interval in `dora_criterion` beside the seed interval, labelled as such. The paper's own per-meme predictions are not available, so the criterion stays a seed-level screen, and the output should say so.

**Acceptance criteria**

- [ ] `compare_cells --metric weighted_f1` prints a paired bootstrap interval.
- [ ] Output of `dora_criterion` states that the paper's per-meme predictions are unavailable.

**Implementation checklist**

- [ ] Generalise the function
- [ ] Remove the macro-only guard
- [ ] Add the tests

**Regression tests**

- Weighted-F1 paired bootstrap on synthetic predictions: identical systems give zero difference in every resample; a better system has an interval above zero (mirrors the existing macro tests).

## SCI-01

**A frozen-feature head already scores within noise of the paper's DORA in weighted F1**

| | |
|---|---|
| Priority | P2: It invalidates nothing that exists today, so it is not P1. It becomes important the moment a result is compared with DORA: if a cheap head sits this close, 'improvement over DORA' means little unless that head is reported beside it. It waits for STAT-01 and for the DORA seeds, hence order 8. |
| Severity / confidence | Medium / Potential (numbers Confirmed; interpretation not) |
| Roadmap position | 7 of 21 |
| Depends on | [STAT-01](phase-4-evaluation-hallucination-interpretability.md#stat-01) |

**Problem.** No document says that the frozen head sits this close to the published DORA number, and the plan states the reproduction criterion only against the paper's single run.

**Evidence**

- Test weighted F1 of the repository's own frozen-feature heads (5 seeds, seeds 0-4, `python -m scripts.uncertainty <cell> --metric weighted_f1 --seeds 0 1 2 3 4`): task 1, CLIP B/32: 69.89 (seed sd 0.83); task 1, CLIP B/32 + XGLM-564M: 69.36 (1.51); task 2, CLIP B/32: 69.86 (1.05); task 2, CLIP B/32 + XGLM-564M: 71.65 (1.17).
- Paper, Table 3 (weighted F1, read from the PDF text): task 1 CLIP 0.600, ALBEF 0.670, DORA 0.718; task 2 ALBEF 0.668, DORA 0.720.
- Test-set noise of those heads (bootstrap over test memes): sd 1.78 to 1.79 on task 1 and 3.05 to 3.07 on task 2, so the unpaired detectable gap is 4.9 to 5.0 and 8.5. The paper's DORA lies 1.9 and 2.4 points above the two task-1 heads, and 2.1 and 0.35 points above the two task-2 heads (CLIP-only and CLIP+XGLM).

**Solution.** Add the frozen CLIP-B/32 and CLIP-B/32+XGLM heads as named reference rows in the final result table, with weighted F1, macro F1, seed sd and a paired meme-level interval against each DORA selection. State in the README that the head is not a reproduction of any published baseline. Do not describe any later method as an improvement over DORA unless it is also compared with these rows.

**Acceptance criteria**

- [ ] The results table contains the frozen-head rows beside DORA.
- [ ] The README and plan state the weighted-F1 closeness and its caveats in one paragraph.

**Implementation checklist**

- [ ] Add reference rows after the DORA seeds exist
- [ ] Add the caveat paragraph

**Regression tests**

- A test reads the final table and fails if a DORA row has no frozen-head reference row for the same task and measure.

## STAT-02

**Three selection rules and two tasks give up to six verdicts, with no headline designated**

| | |
|---|---|
| Priority | P2: It becomes a problem only when the results arrive, and it costs nothing to fix before they do. |
| Severity / confidence | Medium / Potential |
| Roadmap position | 9 of 21 |
| Depends on | none |

**Problem.** With a collapsed accuracy-selected seed the primary verdict is likely to differ from the other two; without a rule written beforehand, any of them can be quoted.

**Evidence**

- `scripts/dora_criterion.py` prints a verdict per selection (accuracy, weighted F1, macro F1).
- The plan keeps accuracy as primary and calls the other two secondary, 'a forking path the paper has to say out loud' (Amendment 1), but does not say which verdict is the headline or how disagreement is reported.

**Solution.** Add a short amendment: the headline is the primary selection (accuracy) per task; the other two are reported as descriptive; no correction is applied because there is one headline per task. State that, because two tasks are run, the paper reports two headline verdicts.

**Acceptance criteria**

- [ ] The plan names the headline verdict and the reporting rule before the remaining seeds are run.

**Implementation checklist**

- [ ] Write the amendment
- [ ] Label the output

**Regression tests**

- `dora_criterion` output labels the headline and the descriptive verdicts (a string test).

## LABEL-01

**The precision samples that closed the name and object arms were judged by one non-native, unblinded reader**

| | |
|---|---|
| Priority | P2: Two decisions (the names arm closed; objects run with a weak detector) rest on these labels, and wide intervals are not the only risk: a systematic misreading of Bengali spans would bias them. |
| Severity / confidence | Medium / Confirmed |
| Roadmap position | 12 of 21 |
| Depends on | none |

**Problem.** 'The names arm is closed: no off-the-shelf Bengali extractor gives usable spans' is stated more firmly than a single non-native judgement can support.

**Evidence**

- `docs/knowledge-plan.md:236` and `:309`, `docs/knowledge-results.md:67`: 'one non-native, unblinded reader'. The samples are `docs/data/ner-precision-sample.json`, `ner-candidates-sample.json`, `object-precision-sample.json`.
- Reported precisions have wide intervals (`docs/knowledge-plan.md:85,127,282`): 18.3% (95% CI 10.6 to 29.9, 11 of 60 spans), 28.3% (18.5 to 40.8, 17 of 60), 50.6% (39.7 to 61.5, 39 of 77 detections).
- Two of the three label files carry a free-text `judge` note ('one reader, not blind, not a native speaker' and 'one reader, not blind'); `ner-precision-sample.json` is a bare list with no metadata. None records a name, a date or which tool or person made each judgement.

**Solution.** Ask one or two native Bengali readers to label the existing samples blind; add `labeller`, `date`, `blind` fields; report Cohen's kappa against the existing labels; restate the conclusions with the new precision. Until then, word the conclusions as 'on one non-native reader's judgement'.

**Blocked by.** Needs a native Bengali reader.

**Acceptance criteria**

- [ ] Each label file, including the bare-list one, carries labeller metadata (who, date, blind or not).
- [ ] Agreement with a native reader is reported.
- [ ] The knowledge results text matches the strength of the evidence.

**Implementation checklist**

- [ ] Find readers
- [ ] Blind re-label
- [ ] Update the text

**Regression tests**

- A schema test requires `judge`, `date` and `blind` in every label file.

## EVAL-01

**Task-2 AUROC is computed on row-normalised sigmoid scores**

| | |
|---|---|
| Priority | P3: The paper reports precision, recall and F1, not AUROC, so no comparison depends on it. |
| Severity / confidence | Low / Confirmed (analytical); size not measured |
| Roadmap position | 16 of 21 |
| Depends on | none |

**Problem.** AUROC for DORA task 2 is not comparable with AUROC of the softmax heads, and the file does not label it.

**Evidence**

- `to_probabilities` divides the four sigmoid outputs by their row sum (model.py:144-154). The docstring correctly says the argmax does not move.
- One-vs-rest AUROC ranks examples by a class's score across examples; dividing each row by its own sum changes that ranking, so the reported AUROC (73.96 in the seed-0 run, per pasted output) is for the normalised score, not for the model's output.

**Solution.** Either store the AUROC computed on raw sigmoid scores under a different key, or drop AUROC for the DORA task-2 cell and say so in `summarise`.

**Acceptance criteria**

- [ ] DORA task-2 AUROC is either absent or explicitly named as computed on normalised sigmoid scores.

**Implementation checklist**

- [ ] Choose label or omit
- [ ] Add the test

**Regression tests**

- A two-example test shows normalisation changes the AUROC ranking; a test pins the label in the summary.
