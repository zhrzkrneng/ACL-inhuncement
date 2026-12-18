# External knowledge on task 1: plan, written before any entity is extracted

## Question

BHM's authors list as their first limitation that they "did not consider the
background contexts, such as visual entities (i.e., detected objects) and
textual entities (i.e., person name, organization name), as external knowledge".
Does adding either to a frozen CLIP + XGLM classifier change task 1 macro F1?

Task 1 only. The variance probe (`docs/variance-probe.md`) found task 2 too
small to resolve a gap.

## Tools, fixed now

| role | model | licence | trained on |
| --- | --- | --- | --- |
| objects | `hustvl/yolos-tiny`, score >= 0.7 | Apache-2.0 | COCO (80 generic classes) |
| names | `sagorsarker/mbert-bengali-ner` (PER, ORG, LOC) | MIT | WikiANN Bengali |

Both are listed on the Hub with the licences above, which was read from their
cards. Their commit hashes are recorded by the extraction script.

Two limits that follow from the choice and are stated up front. COCO has no
politicians, flags or logos, so "visual entity" here means a generic object.
WikiANN is silver-standard text built from Wikipedia titles, and a meme caption
is informal; whether it transfers is not known. The author of this repository
cannot read Bengali, so NER output cannot be checked by eye.

## Stage 0: coverage gate

Extract entities for every meme, then count. A modality goes forward only if at
least 15% of **training** memes have at least one entity of that kind. The 15%
is a judgement fixed before the number is seen. Below it, the modality has too
little signal to matter and the result is reported as "did not fire".

## Representation, fixed now so it cannot be tuned to a result

- Objects: an 80-dimensional vector of `log(1 + count)` per COCO class.
- Names: the mean XGLM-564M embedding of the entity strings (same pooling as the
  caption), a zero vector when there are none, plus a has-entity flag.

Each goes through its own linear layer and is concatenated to the existing
CLIP + XGLM concat input.

## Cells and analysis

Baseline (concat, no knowledge), +objects, +names, +both; seeds 0 to 9; task 1;
validation macro F1 for selection; every other setting as in the probe.

Each added cell also has a **shuffled control**: the same features, permuted
across memes with a fixed seed. If a real cell beats baseline but not its
control, the gain is extra input width, not knowledge. The control does not
address the other explanation for a null, that the extractor is noisy.

- Primary family, fixed now: three paired comparisons against baseline
  (+objects, +names, +both). Paired t-test over seeds and paired bootstrap over
  test memes, Holm-corrected across the three.
- A claim of "no effect" needs equivalence, not a failed test: TOST with a
  margin of +/- 2.0 macro F1, chosen because the unpaired detectable gap on this
  task is about 5 and a margin wider than 2 would call real effects equal.
- Controls are descriptive and outside the family.

## What a null means

At 711 test memes a small true effect can be missed. A null here is reportable:
it says that, with these two off-the-shelf extractors, this limitation does not
move a frozen head by an amount that can be seen. It does not say the
limitation is unimportant for a model that is fine-tuned or has better
extractors.

## Amendment 1: the coverage gate was the wrong gate

Made after looking at the validation captions and before any model was trained
on entity features. No outcome of the experiment had been seen.

**What was seen.** The name extractor fires on 452 of 640 validation memes
(70.6%), so the stage-0 gate above would pass. But a gate on coverage cannot
tell a working extractor from one that tags ordinary words. I read a random
sample of 60 spans (`docs/data/ner-precision-sample.json`) and labelled each:
C a real named entity of the type given, P a real entity of the wrong type or a
span far too long, X not a named entity.

| | n | share | 95% CI (Wilson) |
| --- | --- | --- | --- |
| C | 11 | 18.3% | 10.6 to 29.9% |
| C + P | 18 | 30.0% | 19.9 to 42.5% |

By type, C was PER 4 of 11, LOC 6 of 25 and ORG 1 of 24. The model's own score
does not help: 5 of 20 spans at score >= 0.9 were C, 6 of 40 below. Typical
errors are ordinary words tagged as places or organisations (`ভার্সিটিতে`,
"at university"; `সুন্দরী`, "pretty"; `ক্রিকেট`, "cricket"; English `Syllabus`).

**Caveat on the labels.** One reader, not blind, not a native speaker, so a
disagreement with a native reader is likely on the borderline cases. The
direction is not borderline: at least two thirds of the spans are not entities.

**Decision.** This criterion is set after seeing the number, so it is a
decision and not a test. Features that are mostly noise are not external
knowledge, and a null from them would say nothing about the question. So:

- A modality goes forward only if its extractor reaches a strict precision of
  at least 50% on a fresh random sample of 60, drawn after any change to the
  extractor and never used to tune it.
- **Names fail this at 18.3%.** The names arm is not run. Replacing the model is
  allowed, but only through the rule above.
- **Objects have not been checked.** COCO detectors on memes (cartoons, text
  overlays, screenshots) may fail the same way. They get the same check, on
  images, before any training.

Also fixed on the way, in `scripts/extract_entities.py`: the checkpoint's labels
are `LABEL_0` to `LABEL_6` and are mapped to the WikiANN order, and the
tokenizer's offsets cut Bengali words, so spans are snapped to whole words.
Before the second fix, 108 of 150 captions had a "name" that was a single
character.
