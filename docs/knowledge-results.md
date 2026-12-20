# Results: object detections as external knowledge, task 1

Written after the cells in `docs/knowledge-plan.md` (Amendment 3) were run, and
reporting exactly the comparisons fixed there. Task 1, CLIP B/32 + XGLM-564M
frozen features, `concat`, seeds 0 to 9, test macro F1. Per-meme noise is
included: the bootstrap resamples the 711 test memes.

## Cells

| cell | macro F1 (mean +/- sd over 10 seeds) |
| --- | --- |
| `concat` (baseline) | 67.04 +/- 1.87 |
| `concat+objects` | 66.74 +/- 1.35 |
| `concat+objects-shuffled` (control) | 67.67 +/- 0.82 |
| `concat+person` (diagnostic) | 66.88 +/- 1.37 |
| `concat+nonperson` (diagnostic) | 66.30 +/- 1.82 |

The baseline's seeds 0 to 4 were re-run with the final code and are identical,
probabilities included, to the variance probe's files.

## The one primary comparison: +objects against baseline

| | difference (A - B) | interval | test |
| --- | --- | --- | --- |
| over seeds | -0.30 | 95% CI [-2.10, +1.51] | paired t, p = 0.72 |
| over test memes | -0.30 | 95% [-1.06, +0.45] | paired bootstrap |
| equivalence, seeds | | | TOST within +/-2, p = 0.031 |
| equivalence, memes | | 90% [-0.94, +0.34] | inside +/-2 |

No difference is found, and equivalence within +/-2 macro F1 holds on both
criteria, including the one that carries the test-set noise. This is the outcome
written down in advance. It is a null that was tested for, not one that was
merely not rejected.

## Descriptive comparisons (outside the family, not corrected)

| comparison | difference | note |
| --- | --- | --- |
| shuffled control - baseline | +0.63 | equivalent within +/-2 on both criteria |
| +objects - shuffled control | -0.93 | seeds p = 0.065; meme bootstrap 95% [-1.78, -0.06] |
| +person - baseline | -0.16 | equivalent on both |
| +nonperson - baseline | -0.74 | seed TOST p = 0.090, not shown equivalent; meme-level 90% inside +/-2 |

Four uncorrected comparisons, so none of these is a finding. Two observations
are worth keeping, with that caveat. The real object features scored slightly
below their own shuffled copy, which is the opposite of a knowledge effect. And
the shuffled control has the smallest spread over seeds (0.82 against 1.87 for
the baseline); an extra noisy input may stabilise training, which this design
cannot test.

## What this does and does not show

It shows that adding detections from an off-the-shelf COCO detector does not
change a frozen CLIP + XGLM head's task-1 macro F1 by more than about 2 points,
the margin fixed in advance.

It does not show that external knowledge is useless on this task:

- The input is, in practice, a person count plus noise (Amendment 2). Precision
  was 73% for `person` and 4% for every other class, on 77 judged detections.
- The text-entity arm was not run, because the available Bengali NER was 18%
  precise (Amendment 1).
- The head is frozen. The BHM paper fine-tunes its encoders.
- A real effect smaller than the margin cannot be excluded. The seed-level 95%
  interval reaches +1.5.
- One corpus, one 711-meme test split, one pair of encoders.
- The detection and NER labels in `docs/data/` were made by one non-native,
  unblinded reader.
