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

## Amendment 2: what the object detector's output actually is

Made after reading 32 validation memes (two random sheets of 16, seeds 0 and 1,
`scripts/contact_sheet.py`) and before any model was trained on object features.
Labels are in `docs/data/object-precision-sample.json`. Each detection was
judged against the picture: correct (clearly there), wrong (clearly absent),
uncertain (plausible, not certain). Crowd counts (8, 9, 11, 16 persons in one
meme) cannot be verified and are left out: 56 detections.

| detected class | verifiable | correct | wrong | uncertain | strict precision (95% CI) |
| --- | --- | --- | --- | --- | --- |
| all | 77 | 39 | 23 | 15 | 50.6% (39.7 to 61.5%) |
| person | 52 | 38 | 12 | 2 | 73.1% (59.7 to 83.2%) |
| everything else | 25 | 1 | 11 | 13 | 4.0% (0.7 to 19.5%) |

**What this means.** The pooled figure is 50.6%, which clears the 50% line in
Amendment 1 by a hair, and its interval reaches 39.7%. It should not be read as
a pass. 76% of all detections in the corpus are `person`, and 48% of training
memes have no detection other than `person`. The detector is a decent person
counter (73%). Every other class is close to unusable on memes: `tennis racket`
for a guitar, `bus` for a military truck, `frisbee` for a logo, `cell phone`
twice on a black-and-white film still, `teddy bear` on a cartoon. The 13
uncertain ones are mostly `tie` and furniture.

Recall was not measured, but it is visibly incomplete: stylised and cartoon
figures are often missed (a Spider-Man-like figure got nothing; one of two Drake
panels was missed).

So the "+objects" input is, in practice, **a person count plus noise**. That is
a weaker thing than the "external knowledge" the BHM authors name, and the paper
must say so.

**Decision.** Run the pre-registered "+objects" cell exactly as specified:
training on cached features costs about a minute per run, and a null is
reportable. Two diagnostic cells are added now, before any training, to say
which part of the input carries any effect. They are descriptive and sit outside
the Holm family:

- `+person count only`: one number, `log(1 + persons)`.
- `+non-person only`: the 79 other classes, person removed.

Expectation, written down so it cannot be adjusted afterwards: a null for all
three, with at most a small effect from the person count. A positive result on
"+objects" that is matched by its shuffled control, or that disappears when
person is removed, will be reported as not coming from object knowledge.

The names arm stays parked under Amendment 1.

## Amendment 3: the cells that are actually run

Written before any model was trained on object features.

With names parked, the primary family of three comparisons shrinks to the one
that exists: **+objects against baseline**. One test needs no Holm correction,
and it is stated as one test. The family was never widened; it only lost members
that are not run, so no claim can have been moved out of it to survive.

All cells: task 1, `configs/clip_b32_xglm.yaml`, `concat`, seeds 0 to 9,
validation macro F1 for selection, 20 epochs, learning rate 1e-4, every other
setting as in the variance probe.

| cell | role |
| --- | --- |
| `concat` | baseline (seeds 0 to 4 are the probe's, seeds 5 to 9 are new; all ten are re-run with the final code and the five old ones checked against the probe's files) |
| `concat+objects` | **the one primary comparison** |
| `concat+objects-shuffled` | control: same input, rows permuted across memes |
| `concat+person` | diagnostic, descriptive |
| `concat+nonperson` | diagnostic, descriptive |

Reading rules, fixed now:

- Primary: `+objects` against `concat`, paired t-test over seeds and paired
  bootstrap over test memes (`scripts/compare_cells.py`), alpha = 0.05.
- A claim of "no effect" requires equivalence: TOST at +/- 2.0 macro F1, over
  seeds and, separately, the 90% interval over test memes inside +/- 2.0. If the
  seed-level TOST passes and the meme-level one does not, the null is reported as
  not established, because only the second carries the test-set noise.
- A difference in `+objects` that `+objects-shuffled` reproduces is not
  knowledge. The control is compared with the baseline in the same way.
- The diagnostics are descriptive and are not corrected for or counted in any
  family.

The baseline's seed-0 result on task 1 was reproduced bit for bit by the code
that adds the knowledge input (same epoch, same macro F1, probabilities equal),
which is what allows its earlier seeds to stand.

## Amendment 4: looking for a better name extractor, protocol fixed first

Written after the first experiment was reported and before any candidate was
run. It is a search for an extractor that passes the Amendment 1 rule (strict
precision of at least 50% on a fresh random sample), not a new experiment.

**Candidates, chosen on documentation and not on output.** An extractor is
considered only if its card states its licence and its labels, because the
first one's undocumented `LABEL_0..6` was exactly what made its output silently
wrong.

| id | model | licence | labels |
| --- | --- | --- | --- |
| C2 | `urchade/gliner_multi-v2.1`, zero-shot, prompts person / organization / location | Apache-2.0 | given by the prompt |
| C3 | `saiful9379/BanglaNER_BERT` (BanglaBERT, BILOU) | MIT | PER only, in the card |

Not considered: `celloscopeai/celloscope-28000-ner-banglabert-finetuned` and
`Kowsher/bert-base-bangla-ner`, whose cards give neither licence, training data
nor labels. C1 is the original checkpoint, already measured at 18.3%.

**Protocol.** All candidates run over the same 640 validation captions, with no
labels used, at a threshold fixed now: score >= 0.5 for both.

1. Screen: 40 spans per candidate, drawn at random, judged as before (C, P, X).
   A candidate with a strict point estimate below 50% is dropped.
2. Confirm: for any candidate that passes the screen, a **fresh** 60 spans,
   disjoint from the 40 and drawn after the screen result is known. The gate is
   strict precision >= 50% on this sample only. Selecting the best of two on the
   screen is optimistic, which is why the decision rests on the confirmation
   sample alone.
3. If nothing passes, the names arm is closed with the three measured numbers
   and the textual-entity limitation is reported as not addressable with
   off-the-shelf Bengali extractors, on these captions.

Judged by the same single reader. A gate passed on that basis is a claim to be
re-checked by a native Bengali reader before it appears in a paper.

**Not pursued, and why.** Naming real people in the images, for example by
matching faces or by asking CLIP whom a photo shows, would be the most direct
route to the visual entities the BHM authors mean, but it is face
identification of real individuals. The images cannot be judged without
identifying them either. It is left out on purpose.

### Amendment 4, screen result and one post-hoc candidate

Screen on 40 random spans each, strict precision (C = real named entity of the
type given; P = real entity, wrong type or wrong span; X = not an entity):

| candidate | C | P | X | strict |
| --- | --- | --- | --- | --- |
| C3 BanglaNER_BERT | 0 | 4 | 36 | 0% |
| C2 GLiNER multi v2.1 | 11 | 1 | 28 | 27.5% |

Both are below 50% and are dropped under the protocol. All 11 correct C2 spans
are in Latin script (`Iran`, `Bangabandhu`, `Bangladesh Bank`, `Dettol`); none
is in Bengali script. Its largest error is English pronouns tagged PER (`I`,
`you`, `she`, `me`: 10 of the 40).

**C2b is post-hoc.** It was defined after reading that screen, from what it
showed, so it is not a candidate chosen on documentation. C2b is C2 restricted
to spans with no Bengali characters, at least 3 characters long, and not made
only of scikit-learn's `ENGLISH_STOP_WORDS`. The rule was fixed before looking
at any C2b span. Its coverage on the validation captions is 23.1% (148 of 640),
above the 15% coverage gate; 47.7% of captions contain a Latin word at all.

C2b gets a new screen on 40 spans disjoint from the ones already read, then the
same confirmation step on a fresh 60. Being post-hoc, a pass is weaker evidence
than one for a candidate chosen in advance, and is reported as such.

What C2b can and cannot be: a detector of names written in Latin script. It says
nothing about names written in Bengali, and 52% of captions have no Latin word
at all. Even a pass leaves the Bengali-script half of the problem open.

### Amendment 4, outcome: the names arm is closed

| sample | strict precision (95% CI) |
| --- | --- |
| C3 BanglaNER_BERT, screen, 40 | 0/40 = 0% (0 to 8.8%) |
| C2 GLiNER, screen, 40 | 11/40 = 27.5% (16.1 to 42.8%) |
| C2b Latin-script GLiNER, screen, 40 | 20/40 = 50.0% (35.2 to 64.8%) |
| **C2b, confirmation, fresh 60** | **17/60 = 28.3% (18.5 to 40.8%)** |

C2b met the screen only at its boundary, then fell on fresh data to a level the
screen interval already contained. That is the usual regression of a lucky small
sample, and it is why the decision rests on the confirmation sample alone. It
fails the 50% gate. No candidate passed, so by the protocol the names arm is
closed.

What remained wrong at confirmation was common nouns and role words tagged as
people (`Guy`, `Mom`, `Teacher`, `Student`, `Doctor`, `Batsman`) and generic
phrases tagged as organisations. What was right was almost entirely well-known
Latin-script entities (`BJP`, `KKR`, `Chittagong`, `Angelina Jolie`).

Conclusion, limited to what was tested: of the two documented Bengali NER
checkpoints and one multilingual zero-shot model tried, none gives usable
named-entity spans on these captions, and the one that works at all works only on
Latin script, about half of the captions. A fix needs in-domain annotation: a
few hundred to a few thousand captions labelled by native readers, which is its
own piece of work and cannot be substituted by a model that was not trained on
this register.

Reproducibility notes. GLiNER was run in a separate directory, not installed
into the project environment. Under torch 2.16 with transformers 4.57, importing
DeBERTa-v2 fails because `torch.jit.script` is absent, so the exploration
replaced it by the identity function in that one process; scripting is only an
optimisation, so outputs do not change. GLiNER is therefore not a dependency of
this repository. The labelled samples are in `docs/data/ner-candidates-sample.json`;
the labels are one non-native reader's.
