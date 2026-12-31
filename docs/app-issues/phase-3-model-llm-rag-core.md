# Phase 3 - Model, LLM and RAG core

Architecture, training engine, encoder wiring. The repository contains no retrieval, no text generation and no RAG component, so only the model and training parts of this phase apply.

Full records (root cause, impact, reproduction) are in section D of [`docs/audits/comprehensive-audit.md`](../audits/comprehensive-audit.md).

## ENG-01

**The encoder wiring that produces every real result has no automated test**

| | |
|---|---|
| Priority | P2: Everything the project reports passes through these classes, and CI cannot see them by design. |
| Severity / confidence | Medium / Confirmed |
| Roadmap position | 6 of 21 |
| Depends on | [REPR-01](phase-2-data-integrity-ml-pipeline.md#repr-01) |

**Problem.** A change in the library's output shape or padding behaviour would not fail any test.

**Evidence**

- `git grep` finds `build_encoders` in tests only inside a name list (`tests/test_train_dora.py:20`); `ClipImage`, `XglmText` and `src/encoders.py` classes are referenced by no test.
- The only evidence of correct wiring is a manual run on eight memes for two epochs, described in `docs/dora-reproduction-plan.md` and not stored.
- CI deliberately omits `transformers` (`.github/workflows/tests.yml`), so even a test that existed would be skipped there.

**Solution.** Add `tests/test_encoders_offline.py` using `CLIPVisionConfig` and `XGLMConfig` with tiny sizes (no download, `pytest.importorskip('transformers')`) and run it in a second, optional workflow job that installs `transformers` CPU. Keep a manual 'real checkpoint' check as a documented script, not a CI test.

**Acceptance criteria**

- [ ] The offline test exists and passes where `transformers` is installed; CI states clearly that the job is separate.

**Implementation checklist**

- [ ] Write the test
- [ ] Add the optional CI job

**Regression tests**

- Shape test for both encoders; test that the image tower is frozen in `DORA`; test the padding/attention-mask path.

## ENG-02

**Resuming a checkpoint is not refused when data-side settings differ; the MADGRAD resume test is skipped**

| | |
|---|---|
| Priority | P3: Resuming is optional (`--ckpt-dir`); neither `scripts/kaggle_dora.sh` nor the Kaggle cell passes it. |
| Severity / confidence | Low / Confirmed (gap); consequence Potential |
| Roadmap position | 15 of 21 |
| Depends on | none |

**Problem.** A resumed run could mix settings without any warning; the real optimiser's state restore has not been exercised in this environment.

**Evidence**

- `Settings.fingerprint()` (engine.py:80-91) lists task, epochs, lr, weight decay, optimiser, selection, scheduler step and seed. Batch size, image normalisation and max length are not fields of `Settings` (they are built from `args` outside it, `scripts/train_dora.py:260-269`), so a checkpoint written under one set can be resumed under another; a different head count would fail only through a shape mismatch.
- The resume test for MADGRAD, the optimiser used in every real run, is skipped when `madgrad` is absent (`tests/test_dora_engine.py:145-150`). It was skipped in this audit's run and CI does not install it.

**Solution.** Pass `batch_size`, `heads`, `normalisation` and `max_len` into the fingerprint (`TRACKED` in `scripts/train_dora.py:62-72` already lists the settings that name a result cell). Install `madgrad` (pure Python) in CI or run the skipped test once in the Colab/Kaggle environment and record the result.

**Acceptance criteria**

- [ ] Resuming with a changed batch size or normalisation is refused with a message naming the setting.
- [ ] The MADGRAD resume test has run at least once and its result is noted.

**Implementation checklist**

- [ ] Extend fingerprint
- [ ] Run the MADGRAD test somewhere it can run

**Regression tests**

- Resume under a different batch size: expect ValueError.
- Remove the skip by installing madgrad in the test environment.

## SCI-02

**Documented departures from the paper's text, and options that exist but have never been evaluated**

| | |
|---|---|
| Priority | P3: The departures are documented and deliberate; this is a scoping risk for wording, not a defect. |
| Severity / confidence | Low / Unresolved |
| Roadmap position | 20 of 21 |
| Depends on | [PROV-01](phase-1-critical.md#prov-01) |

**Problem.** Statements such as 'DORA reaches X' would describe the released script's behaviour, not the architecture in the paper's Figure 2 text.

**Evidence**

- `src/dora/model.py:10-18`: the image side is one vector copied across 50 positions, the second attention branch cannot depend on the caption, and padding is averaged in. The plan table lists each with where it was seen in the authors' script.
- The plan states: 'Whether the second-branch and padding behaviours change accuracy has not been measured.'
- `--normalisation clip`, `--scheduler-step batch` and `--optimizer adamw|sgd` exist in `scripts/train_dora.py:118-129` and have no result cell in the repository.

**Solution.** Use the term 'released-script DORA' wherever a number is reported. Do not spend GPU budget on the unevaluated options unless a claim depends on them; each task-2 seed cost about 75 minutes on a Colab T4.

**Acceptance criteria**

- [ ] Every table caption and the abstract use the qualified name.

**Implementation checklist**

- [ ] Adopt the qualified term

**Regression tests**

- A test greps the README and results tables for unqualified 'DORA' next to a number.
