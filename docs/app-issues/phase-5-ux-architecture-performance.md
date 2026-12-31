# Phase 5 - UX, architecture and performance

There is no user-facing application. This phase holds execution paths that were not run and the cost/performance questions.

Full records (root cause, impact, reproduction) are in section D of [`docs/audits/comprehensive-audit.md`](../audits/comprehensive-audit.md).

## ENG-03

**The unattended Kaggle path has never been run, and its archive extraction differs from the documented snippet**

| | |
|---|---|
| Priority | P2: It is the planned way to run the remaining seeds without a browser. |
| Severity / confidence | Medium / Unresolved |
| Roadmap position | 14 of 21 |
| Depends on | [REPR-01](phase-2-data-integrity-ml-pipeline.md#repr-01) |

**Problem.** On a Python without the `filter` argument the cell would raise TypeError before training starts. Whether Kaggle's Python lacks it is not known.

**Evidence**

- `tests/test_kaggle_cell.py` drives the launcher against a stub `python`; Kaggle's secrets, the GitHub archive call, Save-and-Run-All behaviour and the session cap were not exercised (stated in `docs/dora-kaggle.md`).
- The cell calls `archive.extractall(..., filter='data')` directly (`notebooks/kaggle_unattended.py:56`), while the snippet in `docs/dora-kaggle.md:48-50` wraps it in `try/except TypeError` for Pythons without extraction filters. The two disagree.

**Solution.** Give the cell the same try/except as the guide (or have the guide point to the cell as the only source). Do a `--limit 200 --epochs 1` smoke run on Kaggle first and record the seconds per step and the GPU type in the plan.

**Blocked by.** Kaggle is unavailable to the user until the other session finishes.

**Acceptance criteria**

- [ ] A smoke run on Kaggle completes and its output is stored.
- [ ] One authoritative fetch snippet.

**Implementation checklist**

- [ ] Unify the snippet
- [ ] Smoke run on Kaggle
- [ ] Record GPU type and s/step

**Regression tests**

- A test asserts the cell handles a missing `filter` argument (inject a stub tarfile that raises TypeError).

## PERF-01

**No profile of where a training step spends its time; the frozen image tower is recomputed every epoch**

| | |
|---|---|
| Priority | P3: Cost matters (about 75 minutes per task-2 seed on a free T4), but the size of any saving is unknown. |
| Severity / confidence | Low / Potential |
| Roadmap position | 19 of 21 |
| Depends on | [REPR-01](phase-2-data-integrity-ml-pipeline.md#repr-01) |

**Problem.** Possibly redundant compute; unmeasured.

**Evidence**

- One step at batch 4 takes 0.36 to 0.38 s on a Colab T4 (documented, from pasted output); peak GPU memory was not recorded.
- Every epoch decodes and resizes every image with PIL (`src/dora/data.py:32-41`, called from `__getitem__` at `:72-81`) and runs the frozen CLIP tower under `no_grad` (`src/dora/model.py:113-117`). There is no image augmentation, so the 512-d vector of each meme is identical in every epoch.

**Solution.** Profile before changing anything. If the image tower plus decoding is a large share, cache the frozen image vectors (note that a cache must not change numerical results: compare probabilities against an uncached run). Record peak GPU memory in results (REPR-01).

**Blocked by.** Needs a GPU session.

**Acceptance criteria**

- [ ] A stored profile exists.
- [ ] If a cache is added, predictions match the uncached run within float tolerance.

**Implementation checklist**

- [ ] Profile
- [ ] Decide
- [ ] Implement only if justified

**Regression tests**

- A test that cached and uncached image vectors give identical probabilities on the stand-in encoders.
