# Phase 6 - Documentation and research improvements

Reproducibility documentation, contradictions between documents, ethics and disclosure.

Full records (root cause, impact, reproduction) are in section D of [`docs/audits/comprehensive-audit.md`](../audits/comprehensive-audit.md).

## DOC-01

**The README and the plan say no DORA result exists, while NOTES and the plan quote one**

| | |
|---|---|
| Priority | P2: A reader of the README is told the opposite of what the notes report. |
| Severity / confidence | Medium / Confirmed |
| Roadmap position | 8 of 21 |
| Depends on | [PROV-01](phase-1-critical.md#prov-01) |

**Problem.** Contradictory status statements.

**Evidence**

- README.md:11 and docs/dora-reproduction-plan.md:4: '**No DORA result exists yet.**'
- README.md:12-13: 'Nothing in this repository claims a number about any model.' while `docs/variance-probe.md`, `docs/knowledge-results.md`, NOTES.md:23 and the plan's Amendment 1 report numbers for models.
- NOTES.md:23 and plan lines 102-108 report a DORA task-2 seed-0 result.

**Solution.** After PROV-01, rewrite the status paragraph: which results exist (probe, knowledge, DORA seeds so far), where they are, and that DORA is incomplete. Replace 'Nothing ... claims a number' with an accurate sentence.

**Acceptance criteria**

- [ ] No document says no result exists while another quotes one.

**Implementation checklist**

- [ ] Update README status
- [ ] Update the plan header

**Regression tests**

- A test fails if 'No DORA result exists' appears while a DORA result file is tracked.

## REPR-02

**Dependencies are lower bounds only, with no lockfile or constraints**

| | |
|---|---|
| Priority | P2: A dependency drift has already broken a run (sentencepiece against protobuf on Colab), and CI installs the newest versions each time. |
| Severity / confidence | Medium / Confirmed |
| Roadmap position | 11 of 21 |
| Depends on | [REPR-01](phase-2-data-integrity-ml-pipeline.md#repr-01) |

**Problem.** Two replicators can install different library versions and obtain different numbers.

**Evidence**

- Both requirement files use `>=` ranges (`torch>=2.2`, `numpy>=1.24`, `scikit-learn>=1.3`, ...); only `transformers` and `sentencepiece` have upper bounds.
- The audit environment has torch 2.16.0, scikit-learn 1.10.0, numpy 2.5.3, scipy 1.18.1; the Colab run reported torch 2.14.1+cu130 and transformers 4.57.6. They differ.
- `requirements-dora.txt:8-11` documents the protobuf VersionError that sentencepiece 0.2.3 caused on a Colab image.

**Solution.** Add `constraints-reported.txt` (exact versions from the run environment, taken from the environment block of REPR-01) and mention it in the README and in `scripts/kaggle_dora.sh`'s usage. Keep ranges in the requirement files.

**Acceptance criteria**

- [ ] `pip install -r requirements-dora.txt -c constraints-reported.txt` reproduces the reported environment.

**Implementation checklist**

- [ ] Freeze the versions after the final run
- [ ] Document the install line

**Regression tests**

- Extend the existing `tests/test_requirements_dora.py`: every package named in the constraints file is also covered by a requirement.

## RAI-01

**No ethics, privacy or AI-assistance statement of this repository's own**

| | |
|---|---|
| Priority | P2: Venues commonly ask for it, and the repository handles hateful content, images of real people and per-image detections. |
| Severity / confidence | Medium / Unresolved |
| Roadmap position | 13 of 21 |
| Depends on | none |

**Problem.** Hateful content handling, use restrictions, third-party image copyright and the AI-assistance disclosure are unaddressed.

**Evidence**

- The base paper has an 'Ethical Considerations' section (privacy, biases, intended use) and a limitations section (verified in the PDF text). The repository's README has a licence list only.
- `scripts/extract_entities.py` runs an object detector and a name extractor over memes that show real people; the plan records that face identification was deliberately not pursued, but this decision is not in the README.
- Nothing in the repository states that code, labels and text were written with AI assistance.

**Solution.** Write it: what the content is and who should not use it; no re-identification of individuals; the face-identification decision; licence of images (the card says MIT, the memes are third-party material, as the paper's own copyright remark suggests); the AI-assistance statement in the form the target venue asks for. Link it from the README.

**Acceptance criteria**

- [ ] The document exists, is linked from the README, and matches what the repository actually does.

**Implementation checklist**

- [ ] Draft
- [ ] Check against the venue's checklist
- [ ] Link from README

**Regression tests**

- A link-check test for the README entry.

## DOC-02

**README layout and run instructions omit the DORA code and the Kaggle/Colab paths**

| | |
|---|---|
| Priority | P3: Navigation only. |
| Severity / confidence | Low / Confirmed |
| Roadmap position | 21 of 21 |
| Depends on | [DOC-01](phase-6-documentation-research.md#doc-01) |

**Problem.** A new reader cannot find the main code path.

**Evidence**

- The 'Layout' block (README.md:78-89) lists `src/data`, `src/encoders.py`, `src/models`, `src/train.py`, `src/utils/bootstrap.py`, `scripts/` and one doc; it omits `src/dora/`, `scripts/train_dora.py`, `scripts/dora_criterion.py`, `scripts/kaggle_dora.sh`, `notebooks/`, `docs/dora-*.md`, `docs/knowledge-*.md`.
- The 'Run' block has no DORA command.

**Solution.** Add the missing paths and a four-line DORA run section pointing to `docs/dora-kaggle.md`.

**Acceptance criteria**

- [ ] Every top-level code folder appears in the layout.

**Implementation checklist**

- [ ] Update the block

**Regression tests**

- A test lists top-level folders and checks each is named in the README layout.
