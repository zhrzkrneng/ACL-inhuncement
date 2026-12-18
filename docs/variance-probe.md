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
