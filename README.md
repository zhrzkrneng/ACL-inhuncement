# Re-evaluating Bengali hateful-meme classification

A multi-seed, test-set-aware re-evaluation of the Bengali Hateful Memes (BHM)
benchmark, and a place to test a fix for one of the limitations its authors
name.

**Status: a variance probe and one pre-registered experiment, both reported. See `docs/variance-probe.md` and `docs/knowledge-results.md`.**
Those used a small head on frozen features, which is not the paper's model.
DORA itself is being reproduced so that later results have a base to be measured
against: the plan is `docs/dora-reproduction-plan.md` and the way to run it on a
GPU is `docs/dora-kaggle.md`. **No DORA result exists yet.**
Nothing in this repository claims a number about any model. When results exist
they will be added with the commit that produced them.

## Why

BHM (Hossain, Sharif, Hoque and Preum, ACL 2024) introduces 7,148 Bengali memes
with two tasks, and DORA, a dual co-attention model credited with gains of 4.8
(task 1) and 5.2 (task 2) weighted-F1 points over the best baseline. Reading the
paper's text, I found no seed count, no standard deviation and no significance
test; the numbers read as single runs. The test splits are small:

| split | task 1 (hate / not) | task 2 (who is targeted) |
| --- | --- | --- |
| train | 5,758 | 2,117 |
| valid | 640 | 241 |
| test | 711 | 266 |

and task 2 is badly skewed. The test split holds `TI` 193, `TC` 37, `TO` 27 and
`TS` **9**. One meme moves the F1 of a nine-example class by tens of points, and
that class is a quarter of macro F1. The paper's headline task-2 improvement
(macro F1 0.32 to 0.45) is measured against a baseline whose own Table 4 scores
are 0.00 on `TS` and 0.04 on `TC`, so much of the gain sits in the two smallest
classes, where one meme decides the score.

This repository asks first how much the benchmark can resolve
([docs/variance-probe.md](docs/variance-probe.md), committed before any result),
and only then compares methods.

Hate-CLIPper (Kumar and Nandakumar, NLP4PI 2022) is cited in the BHM paper but
is not one of its baselines; its fusion variants (`concat`, `align`, `cross`) are
implemented here as the model family under test. Section 4.4 of the Hate-CLIPper
paper reports that on Tamil, a language CLIP had not seen, its fusion variants
gave no advantage over plain concatenation, and attributes that to misaligned
image and text feature spaces. Bengali is in the same position.

## Data

BHM is MIT licensed and is fetched, not vendored:

```bash
python -m scripts.download_bhm
```

This downloads a **pinned revision** (`e42712a5e247`) and then checks the files
rather than the row counts: every image a CSV row points at must exist, and task
2 must be exactly the hateful subset of task 1 in every split. Nothing under
`data/`, `features/` or `runs/` is committed.

One discrepancy to know about. The paper says 7,532 memes were collected, 299
removed in filtering, and 85 more discarded while labelling, leaving **7,148**.
The released CSVs hold 7,109 distinct memes (5,758 + 640 + 711). The 39 missing
are not explained by anything in the paper's text that I found.

No image file name is shared between splits, but file names are not memes: the
same meme collected from two pages gets two names. Comparing CLIP image features
(`python -m scripts.check_leakage`), **5 of 711 test memes (0.7%)** and 3 of 640
validation memes have a training image at cosine similarity >= 0.99, 3 of those
test memes among task 2's 266. The captions are identical after normalising
whitespace and case for 2 of the 5 test pairs; the other three differ by
spacing or a spelling variant, which looks like OCR or typing differences
rather than a different meme. One pair carries **different labels**: `KAM (121)`
is hateful in test and its twin `KAM (152)` is not hateful in train, an image
similarity of 1.0000. The threshold is a heuristic and the check is at the level
of one encoder's features, not of pixels, so this is a lower bound on
duplication and not a count of it.

## Layout

```
src/data/bhm.py        corpus reader and integrity checks
src/data/features.py   feature cache with provenance, shards, joined labels
src/encoders.py        frozen CLIP, and CLIP-vision + a language model
src/models/            concat / align / cross fusion, classification head
src/train.py           select on validation, read the test split once
src/utils/bootstrap.py resampling over test memes
scripts/               download, extract, summarise, uncertainty, compare_cells
docs/variance-probe.md the decision rule, fixed in advance
```

## Run

```bash
pip install -r requirements.txt
python -m scripts.download_bhm
python -m scripts.extract_features --config configs/clip_b32.yaml      # once per encoder
bash scripts/run_seeds.sh configs/clip_b32.yaml task2 concat 5
python -m scripts.uncertainty runs/bhm/task2/openai__clip-vit-base-patch32/concat
```

Features depend on the encoder and the meme, not on the task, so both tasks read
one cache. On a 4-core CPU, encoding all 7,109 memes with CLIP ViT-B/32 takes
roughly 12 minutes.

Checks before pushing:

```bash
ruff check . && ruff format --check . && python -m pytest tests/ -q
```

## What the analysis separates

Seeds measure how much a number moves when training is repeated on a *fixed*
test set. They say nothing about how it would move on another sample of memes.
`scripts/uncertainty.py` prints both, side by side, and
`scripts/compare_cells.py` reports a paired t-test over seeds **and** a paired
bootstrap over test memes. They can disagree; when they do, the bootstrap is the
one that speaks to whether a claim would replicate.

## Limits of this setup

- Encoders are **frozen** and only a head is trained. The BHM paper fine-tunes
  CLIP and XGLM end to end, so numbers from here are not comparable with the
  paper's, and the seed variance measured here is likely a lower bound on theirs.
- The `clip` text tower is English-only. That is deliberate: it is the baseline
  whose failure on Bengali is the point of comparison with XGLM.
- `transformers` is pinned below 5, because the major version changes the image
  features a CLIP checkpoint produces; a cache from the other side of that line
  is refused. Environment used: transformers 4.57.6, torch 2.16.

## Licences

- This code: MIT (see `LICENSE`).
- BHM: MIT, per the dataset card.
- XGLM-564M: MIT, per its Hub card, which lists Bengali.
- `openai/clip-vit-base-patch32`: the Hub card carries **no licence tag**, so no
  licence is asserted here for that checkpoint; check the model card before any
  use beyond research.

## References

- E. Hossain, O. Sharif, M. M. Hoque, S. M. Preum. *Deciphering Hate: Identifying
  Hateful Memes and Their Targets.* ACL 2024, pp. 8347-8359.
  [aclanthology.org/2024.acl-long.454](https://aclanthology.org/2024.acl-long.454/)
- G. K. Kumar, K. Nandakumar. *Hate-CLIPper: Multimodal Hateful Meme
  Classification based on Cross-modal Interaction of CLIP Features.* NLP4PI 2022,
  pp. 171-183.
  [aclanthology.org/2022.nlp4pi-1.20](https://aclanthology.org/2022.nlp4pi-1.20/)

Both entries were read from the ACL Anthology pages.
