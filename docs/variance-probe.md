# Variance probe: written before any result was seen

This file was committed before a single model was trained on BHM. Its purpose is
to fix, in advance, what each outcome of the probe will be taken to mean, so
that the threshold cannot be chosen after the numbers are known.

## The question

The BHM paper (Hossain et al., ACL 2024) reports every number from one run, and
its test split is small. DORA is credited with a 4.8 point gain in weighted F1
on task 1 and 5.2 on task 2, and with raising task 2 macro F1 from 0.32 to 0.45.
Task 2 has 266 test memes, and one of its four classes (`TS`) has **9**.

Before building anything on top of this benchmark: **how large a difference
between two systems can BHM's test splits resolve at all?**

## What is measured

Frozen features, a small head, five seeds. Two encoders, both tasks, `concat`
fusion:

| encoder | text tower |
| --- | --- |
| `openai/clip-vit-base-patch32` | CLIP's own (English only) |
| `clip-b32+xglm-564m` | XGLM-564M, which lists Bengali |

Per cell, two standard deviations of **macro F1**, in points:

- **seed sd**: across the five seeds, test set fixed
- **test-set sd**: across 2000 bootstrap resamples of the test memes, seeds fixed

and a per-class resampling sd for every class.

From the test-set sd, the unpaired detectable gap is `D = 1.96 * sqrt(2) * sd`.
This is conservative: two systems scored on the same memes share some of that
noise, which `scripts/compare_cells.py` accounts for when it compares them.

## What this probe is not

It is **not** the variance of DORA. The paper fine-tunes CLIP and XGLM end to
end; this probe freezes both and trains a head. Fine-tuning usually moves more
between seeds than a head on frozen features does, so the seed sd here is, if
anything, a lower bound on what the paper's runs would show. The test-set sd
does not depend on how the model was trained, only on the test memes, so it
transfers.

## Decision rule (fixed now)

Applied to task 2 macro F1, using the larger of the two encoders' `D`:

| `D` | meaning | what to do |
| --- | --- | --- |
| below 3 points | task 2 can support a claim of the size the paper makes | run both tasks as primary |
| 3 to 8 points | task 2 resolves only large effects | task 1 is primary; task 2 is reported with its intervals and no per-class claim about `TS`, `TC` or `TO` |
| above 8 points | task 2 cannot rank methods at this test size | task 1 is primary; task 2 is reported descriptively and said to be underpowered |

The thresholds are judgement, not statistics. 5 points is the size of the gain
the paper claims, so a gap that is a large fraction of that cannot be told apart
from noise. They are written down so that they are not moved later.

A separate, equally binding rule: **if the test-set sd exceeds the seed sd, the
test-set sd is the one quoted as the noise of a result.** Agreement across seeds
is not evidence of replication.

## Fixed in advance

- Checkpoint selection on validation **macro F1** (`train.select_metric`), for
  both tasks. Weighted F1, the paper's primary measure, is reported alongside.
- 20 epochs, learning rate 1e-4, no class weighting. Class weighting is a
  separate cell, not a rescue to try if the first one looks bad.
- Dataset pinned to revision `e42712a5e247ec85117415a63f92b7a08ff4da05`.
- Seeds 0 to 4. No seed is dropped.

## Result

Run after the rule above was committed; frozen features, `concat` fusion,
seeds 0 to 4, nothing dropped. Test-set sd is from 2000 bootstrap resamples of
the test memes. D = 1.96 x sqrt(2) x test-set sd.

| encoder | task | test memes | macro F1 | seed sd | test-set sd | D |
| --- | --- | --- | --- | --- | --- | --- |
| CLIP B/32 | task 2 | 266 | 48.11 | 4.17 | 5.10 | 14.1 |
| CLIP B/32 + XGLM-564M | task 2 | 266 | 48.18 | 3.22 | 4.83 | 13.4 |
| CLIP B/32 | task 1 | 711 | 67.37 | 1.28 | 1.85 | 5.1 |
| CLIP B/32 + XGLM-564M | task 1 | 711 | 66.90 | 1.99 | 1.87 | 5.2 |

**Decision.** Task 2 has D well above 8 for both encoders, so by the rule task 1
is the primary task and task 2 is descriptive: intervals are reported, and no
claim is made about any single class. On task 2 the test-set sd is larger than
the seed sd, so it is the one quoted.

Two things the rule does not decide but the numbers show:

- On task 1, D is about 5. The paper's reported gain of DORA over ALBEF on that
  task is +4.8 weighted F1, which is inside the unpaired gap. A paired
  comparison on the same test memes is tighter than this unpaired figure, so it
  is not a verdict, but a gain of that size cannot be read off two single runs.
  (The D in the table above is for macro F1; the paper's measure is weighted
  F1, which is recomputed in the correction below.)
- Task 2's smallest class has 9 test memes (TS). Its F1 resample sd is 12.6 and
  13.8 points.

These are frozen-feature heads, not the paper's fine-tuned model. The seed sd of
a fine-tuned model is not known from this and is likely larger.

## Correction (2026-12-20): D for the paper's own measure

The first version of the second bullet above compared the paper's gain in
**weighted** F1 with a gap computed on **macro** F1. They are different
measures, so the comparison was not like with like. `scripts/uncertainty.py`
now takes `--metric weighted_f1` and `--seeds`, and the same four cells (seeds
0 to 4, 2000 resamples, same resampling seed) give:

| encoder | task | test memes | weighted F1 | seed sd | test-set sd | D |
| --- | --- | --- | --- | --- | --- | --- |
| CLIP B/32 | task 1 | 711 | 69.89 | 0.83 | 1.78 | 4.9 |
| CLIP B/32 + XGLM-564M | task 1 | 711 | 69.36 | 1.51 | 1.79 | 5.0 |
| CLIP B/32 | task 2 | 266 | 69.86 | 1.05 | 3.07 | 8.5 |
| CLIP B/32 + XGLM-564M | task 2 | 266 | 71.65 | 1.17 | 3.05 | 8.5 |

What this changes: the number in the bullet (5.1 on task 1) becomes 4.9 to 5.0,
and the conclusion stands, since +4.8 is still inside it. What it adds: the
paper's task 2 gain in weighted F1 is +5.2, against a D of 8.5, so it too is
inside the unpaired gap. As before, the paired comparison that
`scripts/compare_cells.py` makes is tighter than D and decides nothing here.

The same caution as before applies: these are frozen-feature heads. The
test-set sd depends on the test memes and on how the predictions are spread
over the classes, not on how the model was trained, so it transfers
approximately and not exactly. The decision rule's thresholds (written for
macro F1 on task 2) are not re-applied to weighted F1, since choosing a rule
after seeing numbers is what this file exists to prevent.
