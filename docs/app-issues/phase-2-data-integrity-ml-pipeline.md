# Phase 2 - Data integrity and ML pipeline

Dataset overlap, provenance of what produced a result, determinism, cache loading.

Full records (root cause, impact, reproduction) are in section D of [`docs/audits/comprehensive-audit.md`](../audits/comprehensive-audit.md).

## DATA-01

**Identical images across splits, one with opposite labels, and no gate that checks for them**

| | |
|---|---|
| Priority | P2: Leakage is on the audit's highest-priority list, but the measured overlap is small (at most 5 of 711 test memes, 0.7%) against effects of 4.8 to 5.2 points, so Medium rather than High. |
| Severity / confidence | Medium / Confirmed |
| Roadmap position | 3 of 21 |
| Depends on | none |

**Problem.** `KAM (121)` is hateful in test and its exact twin `KAM (152)` is not hateful in train: whatever a model learns from the train copy, one of the two labels is wrong or the label is ambiguous. Exact duplicates also let a model recall instead of generalise.

**Evidence**

- Byte-identical image files (SHA-256) across splits, found by snippet A.1 of the audit report: `KAM (121).jpg` (test, hateful) = `KAM (152).jpg` (train, not hateful); `KAM (205).png` (train) = `KAM (206).png` (test); `KAM (213).png` (train) = `KAM (214).png` (valid). Two test memes and one validation meme have an exact twin in train.
- CLIP-feature cosine >= 0.99 against any train image, recomputed without the repository's own similarity code (snippet A.2): 5 of 711 test memes and 3 of 640 validation memes. This reproduces the README's count.
- Eight normalised captions occur in more than one split, two of them with conflicting task-1 labels; 15 validation/test memes carry such a caption.
- A coarse 64-bit difference hash flagged 75 cross-split pairs. It was NOT used as evidence: pairs at hash distance 0 such as `Bangla Thug Life (125).jpg` (train, non-hate) and `tangaila (345).jpg` (test, hate) are different memes and are below the 0.99 CLIP threshold. The hash is too coarse for this corpus.

**Solution.** Run a byte-hash plus CLIP-threshold check as a step of `scripts/download_bhm.py --check-only`, writing the list of affected uids to `docs/data/duplicates.json`. Do not remove memes from the official split. Report every headline metric twice: on the full test split and with the flagged test memes removed, and report the difference.

**Acceptance criteria**

- [ ] `docs/data/duplicates.json` lists the byte-identical and CLIP>=0.99 pairs with their labels.
- [ ] The results report full-test and flagged-excluded metrics, with the difference.
- [ ] The pipeline prints the count and fails only on a changed dataset revision, not on the known pairs.

**Implementation checklist**

- [ ] Add byte-hash check
- [ ] Write duplicates.json
- [ ] Add the sensitivity columns to summarise

**Regression tests**

- A fixture corpus with two identical files in train and test: the check finds the pair.
- A fixture with different files and equal names: not flagged.

## SEC-01

**Feature caches are loaded with `weights_only=False`, which executes pickled code**

| | |
|---|---|
| Priority | P2: Exploitation needs a tampered cache file, but the repository's own notes say caches are built on one machine and trained on another, and the fix is one argument. |
| Severity / confidence | Medium / Confirmed |
| Roadmap position | 4 of 21 |
| Depends on | none |

**Problem.** A cache file received from elsewhere can run arbitrary code when loaded.

**Evidence**

- `torch.load(..., weights_only=False)` at `src/data/features.py:104` and `:150`.
- All six local cache files (`features/bhm/*/{train,valid,test}.pt`) load under `weights_only=True` (tested in an isolated interpreter, torch 2.16.0), so the permissive mode is not needed for them.
- `src/dora/engine.py:237,358` already uses `weights_only=True` for checkpoints.

**Solution.** Switch both calls to `weights_only=True`; add a test that writes and reloads a cache and a shard (the shard dict carries `int` and `str` fields). If a field fails to load, store it as a tensor or in a JSON side file rather than loosening the loader.

**Acceptance criteria**

- [ ] No `weights_only=False` in the repository.
- [ ] Existing caches still load.

**Implementation checklist**

- [ ] Change both calls
- [ ] Add the round-trip and refusal tests

**Regression tests**

- Round-trip test for a cache and for a shard under `weights_only=True`.
- A test that a pickle containing a callable is refused.

## REPR-01

**Results do not record which model weights, code or libraries produced them**

| | |
|---|---|
| Priority | P2: The project's purpose is reproducibility, and the fix is cheap, so it is first among the P2 items. |
| Severity / confidence | Medium / Confirmed |
| Roadmap position | 5 of 21 |
| Depends on | none |

**Problem.** If a Hub repository changes, the same command can silently load different weights, and the stored results cannot show it.

**Evidence**

- `from_pretrained(name)` without `revision=` in `src/dora/encoders.py:29,38,48`, `src/encoders.py:83-84,118-125`, `scripts/extract_entities.py:51-73`.
- `scripts/train_dora.py:271-278` records torch, device, GPU name and the transformers version only. `src/train.py:203-233` (`write_result`) records no environment at all.
- No result records the code version, Python, numpy, scikit-learn or CUDA version, the tokenizer revision, or peak GPU memory. The unattended Kaggle cell writes `CODE_VERSION.txt` outside the result files.

**Solution.** Pin `revision=<commit hash>` for CLIP, XGLM, the tokenizer, YOLOS and the NER model; take the hashes from a run that is already known to work and record them as constants beside `DATASET_REVISION`. Give both result writers one shared `environment()` that returns Python, torch, transformers, numpy, scikit-learn, CUDA, GPU name, code version (an environment variable `CODE_VERSION` when there is no `.git`), model revisions and `torch.cuda.max_memory_allocated()`.

**Acceptance criteria**

- [ ] Every new result file has the full environment block.
- [ ] No `from_pretrained` call in `src/` or `scripts/` lacks a revision.

**Implementation checklist**

- [ ] Collect the hashes
- [ ] Add the shared environment()
- [ ] Pin the calls
- [ ] Add the two tests

**Regression tests**

- Monkeypatch `from_pretrained` and assert `revision` is passed.
- A test asserts the keys of the environment block in both result writers.

## REPR-03

**Seeds are fixed, but GPU determinism is not enforced and not measured**

| | |
|---|---|
| Priority | P2: The five-seed standard deviation is the noise estimate every claim uses; if part of it is kernel nondeterminism it is mislabelled. |
| Severity / confidence | Medium / Potential |
| Roadmap position | 10 of 21 |
| Depends on | [REPR-01](phase-2-data-integrity-ml-pipeline.md#repr-01) |

**Problem.** 'Same seed' may not mean 'same result' on GPU, and no document says how large the difference is.

**Evidence**

- `set_seed` sets cudnn deterministic and benchmark off only (seed.py:22-24); `torch.use_deterministic_algorithms` and `CUBLAS_WORKSPACE_CONFIG` appear nowhere (`git grep` finds none).
- No document in the repository reports a twin-run comparison, so 'same seed' is used throughout without a measurement of what it guarantees on a GPU.
- The shuffle order is pinned per (seed, epoch) (`engine.py:269-270`), which fixes order but not GPU kernels.

**Solution.** Run one task-2 seed twice on the same GPU and store max |delta probability| and whether argmax predictions differ. If they differ, state that seed sd includes kernel noise; optionally enable deterministic algorithms and record the cost in seconds per step before adopting them.

**Blocked by.** The twin-run check needs a GPU session (not available in this environment).

**Acceptance criteria**

- [ ] A stored twin-run comparison exists, and the README states what 'seed' fixes.

**Implementation checklist**

- [ ] Twin run on GPU
- [ ] Document the finding
- [ ] Decide on deterministic mode

**Regression tests**

- CPU twin-run test on the tiny stand-in encoders asserts identical probabilities (documents the CPU guarantee only).

## DATA-02

**598 images no CSV references, 39 memes unaccounted for, and a dataset card that disagrees with the CSVs**

| | |
|---|---|
| Priority | P3: Unreferenced images are never read, so training is unaffected. It matters only for how the dataset is described. |
| Severity / confidence | Low / Confirmed (counts); cause Unresolved |
| Roadmap position | 17 of 21 |
| Depends on | none |

**Problem.** It is not known whether the 598 extra images and the 39 missing memes are related, nor which version of the data the paper evaluated.

**Evidence**

- `data/bhm/Memes/` holds 7,707 image files plus `metadata.jsonl`; the task-1 CSVs reference 7,109 of them; 598 images are referenced by no CSV; none is missing.
- The paper says 7,532 collected, 299 discarded, 85 more discarded in labelling, 7,148 final (verified in the PDF: 7,532 - 299 - 85 = 7,148). The CSVs hold 7,109 distinct memes, 39 fewer.
- The dataset card header (`data/bhm/README.md`) declares `Labels: int32`; the CSVs contain strings (`hate`, `non-hate`, `TI`).

**Solution.** Add the 598 and the card mismatch to the README's discrepancy paragraph. Ask the dataset authors (the paper lists contacts) whether the 598 images are the removed memes. Do not train on the unreferenced images.

**Acceptance criteria**

- [ ] The README states 7,109 / 7,148 / 598 and the card mismatch, with the cause marked unknown or answered by the authors.

**Implementation checklist**

- [ ] Update README
- [ ] Email the dataset authors

**Regression tests**

- `tests/test_bhm.py`: a test pins that the loader reads only CSV-referenced images (an extra file in a fixture folder is ignored).

## DATA-03

**The downloaded corpus is checked for existence, not for content**

| | |
|---|---|
| Priority | P3: The revision is pinned, which already ties the data to one commit; a content hash would add protection only against a corrupted or altered local copy. |
| Severity / confidence | Low / Confirmed |
| Roadmap position | 18 of 21 |
| Depends on | none |

**Problem.** A partially written or edited image passes the check and is recorded as the pinned revision.

**Evidence**

- `report()` (download_bhm.py:111-133) counts rows and checks that files exist; there is no checksum.
- Result files record `dataset_revision` as a constant (`scripts/train_dora.py:256`, `src/train.py:226`), not a digest of the files actually read.

**Solution.** Generate `docs/data/bhm-manifest.sha256` once from a verified copy (file names and SHA-256, about 7,700 lines); verify it in `--check-only`; store the manifest's own hash in each result file.

**Acceptance criteria**

- [ ] A corrupted file in a scratch copy makes `--check-only` fail naming the file.
- [ ] Result files carry the manifest hash.

**Implementation checklist**

- [ ] Create the manifest
- [ ] Add the verification
- [ ] Record the hash

**Regression tests**

- A fixture corpus with a changed byte fails verification; an intact one passes.
