# Remediation roadmap

Derived from [`docs/audits/comprehensive-audit.md`](../audits/comprehensive-audit.md), audited commit `bb4fcc1532ed`, 2026-12-31.
21 findings, each in exactly one phase file. None of them has been started.

## How to read this

Priority: **P0** invalidates results, corrupts data or is a security hole; **P1** blocks a claim; **P2** weakens a claim or a guarantee; **P3** polish and wording.
No P0 was found. Roadmap position is the implementation order: priority first, and never before something it depends on, so a P2 may precede a P3 and a dependent item may
sit later than its priority suggests. Status: `[ ]` not started, `[/]` in progress, `[x]` done, `[!]` blocked.

## Phases

| Phase | File | Findings |
|---|---|---|
| 1 | [Phase 1 - Critical issues](phase-1-critical.md) | 1 |
| 2 | [Phase 2 - Data integrity and ML pipeline](phase-2-data-integrity-ml-pipeline.md) | 6 |
| 3 | [Phase 3 - Model, LLM and RAG core](phase-3-model-llm-rag-core.md) | 3 |
| 4 | [Phase 4 - Evaluation, hallucination and interpretability](phase-4-evaluation-hallucination-interpretability.md) | 5 |
| 5 | [Phase 5 - UX, architecture and performance](phase-5-ux-architecture-performance.md) | 2 |
| 6 | [Phase 6 - Documentation and research improvements](phase-6-documentation-research.md) | 4 |

## Master checklist

| # | ID | Title | Severity | Priority | Confidence | Phase | Depends on | Status |
|---|---|---|---|---|---|---|---|---|
| 1 | [PROV-01](phase-1-critical.md#prov-01) | DORA results that the documents quote are not in the repository | High | P1 | Confirmed | 1 | - | [ ] |
| 2 | [STAT-01](phase-4-evaluation-hallucination-interpretability.md#stat-01) | The paired bootstrap over test memes exists for macro F1 only; the paper's measure is weighted F1 | Medium | P2 | Confirmed | 4 | - | [ ] |
| 3 | [DATA-01](phase-2-data-integrity-ml-pipeline.md#data-01) | Identical images across splits, one with opposite labels, and no gate that checks for them | Medium | P2 | Confirmed | 2 | - | [ ] |
| 4 | [SEC-01](phase-2-data-integrity-ml-pipeline.md#sec-01) | Feature caches are loaded with `weights_only=False`, which executes pickled code | Medium | P2 | Confirmed | 2 | - | [ ] |
| 5 | [REPR-01](phase-2-data-integrity-ml-pipeline.md#repr-01) | Results do not record which model weights, code or libraries produced them | Medium | P2 | Confirmed | 2 | - | [ ] |
| 6 | [ENG-01](phase-3-model-llm-rag-core.md#eng-01) | The encoder wiring that produces every real result has no automated test | Medium | P2 | Confirmed | 3 | REPR-01 | [ ] |
| 7 | [SCI-01](phase-4-evaluation-hallucination-interpretability.md#sci-01) | A frozen-feature head already scores within noise of the paper's DORA in weighted F1 | Medium | P2 | Potential | 4 | STAT-01 | [ ] |
| 8 | [DOC-01](phase-6-documentation-research.md#doc-01) | The README and the plan say no DORA result exists, while NOTES and the plan quote one | Medium | P2 | Confirmed | 6 | PROV-01 | [ ] |
| 9 | [STAT-02](phase-4-evaluation-hallucination-interpretability.md#stat-02) | Three selection rules and two tasks give up to six verdicts, with no headline designated | Medium | P2 | Potential | 4 | - | [ ] |
| 10 | [REPR-03](phase-2-data-integrity-ml-pipeline.md#repr-03) | Seeds are fixed, but GPU determinism is not enforced and not measured | Medium | P2 | Potential | 2 | REPR-01 | [ ] |
| 11 | [REPR-02](phase-6-documentation-research.md#repr-02) | Dependencies are lower bounds only, with no lockfile or constraints | Medium | P2 | Confirmed | 6 | REPR-01 | [ ] |
| 12 | [LABEL-01](phase-4-evaluation-hallucination-interpretability.md#label-01) | The precision samples that closed the name and object arms were judged by one non-native, unblinded reader | Medium | P2 | Confirmed | 4 | - | [ ] |
| 13 | [RAI-01](phase-6-documentation-research.md#rai-01) | No ethics, privacy or AI-assistance statement of this repository's own | Medium | P2 | Unresolved | 6 | - | [ ] |
| 14 | [ENG-03](phase-5-ux-architecture-performance.md#eng-03) | The unattended Kaggle path has never been run, and its archive extraction differs from the documented snippet | Medium | P2 | Unresolved | 5 | REPR-01 | [ ] |
| 15 | [ENG-02](phase-3-model-llm-rag-core.md#eng-02) | Resuming a checkpoint is not refused when data-side settings differ; the MADGRAD resume test is skipped | Low | P3 | Confirmed | 3 | - | [ ] |
| 16 | [EVAL-01](phase-4-evaluation-hallucination-interpretability.md#eval-01) | Task-2 AUROC is computed on row-normalised sigmoid scores | Low | P3 | Confirmed | 4 | - | [ ] |
| 17 | [DATA-02](phase-2-data-integrity-ml-pipeline.md#data-02) | 598 images no CSV references, 39 memes unaccounted for, and a dataset card that disagrees with the CSVs | Low | P3 | Confirmed | 2 | - | [ ] |
| 18 | [DATA-03](phase-2-data-integrity-ml-pipeline.md#data-03) | The downloaded corpus is checked for existence, not for content | Low | P3 | Confirmed | 2 | - | [ ] |
| 19 | [PERF-01](phase-5-ux-architecture-performance.md#perf-01) | No profile of where a training step spends its time; the frozen image tower is recomputed every epoch | Low | P3 | Potential | 5 | REPR-01 | [ ] |
| 20 | [SCI-02](phase-3-model-llm-rag-core.md#sci-02) | Documented departures from the paper's text, and options that exist but have never been evaluated | Low | P3 | Unresolved | 3 | PROV-01 | [ ] |
| 21 | [DOC-02](phase-6-documentation-research.md#doc-02) | README layout and run instructions omit the DORA code and the Kaggle/Colab paths | Low | P3 | Confirmed | 6 | DOC-01 | [ ] |

## Progress

| Status | Count |
|---|---|
| `[ ]` not started | 21 |
| `[/]` in progress | 0 |
| `[x]` done | 0 |
| `[!]` blocked | 0 |

Update this table and the Status column together when an item changes.

## Blocked on something outside the repository

- [PROV-01](phase-1-critical.md#prov-01): Needs the result files from the user's Colab/Drive. They are not reachable from this environment.
- [REPR-03](phase-2-data-integrity-ml-pipeline.md#repr-03): The twin-run check needs a GPU session (not available in this environment).
- [LABEL-01](phase-4-evaluation-hallucination-interpretability.md#label-01): Needs a native Bengali reader.
- [ENG-03](phase-5-ux-architecture-performance.md#eng-03): Kaggle is unavailable to the user until the other session finishes.
- [PERF-01](phase-5-ux-architecture-performance.md#perf-01): Needs a GPU session.

These are not marked `[!]` yet because the blocking is about the work to be done, not about a started item; mark `[!]` when work on one actually stops.

## Why each priority

- [PROV-01](phase-1-critical.md#prov-01) (P1): A methodological amendment (selecting on three metrics instead of one) was made because of a result that no one can inspect from the repository. Every later DORA claim inherits that gap.
- [STAT-01](phase-4-evaluation-hallucination-interpretability.md#stat-01) (P2): Every comparison the paper makes is in weighted F1, so the claim 'inside the noise' needs a paired interval in that measure.
- [DATA-01](phase-2-data-integrity-ml-pipeline.md#data-01) (P2): Leakage is on the audit's highest-priority list, but the measured overlap is small (at most 5 of 711 test memes, 0.7%) against effects of 4.8 to 5.2 points, so Medium rather than High.
- [SEC-01](phase-2-data-integrity-ml-pipeline.md#sec-01) (P2): Exploitation needs a tampered cache file, but the repository's own notes say caches are built on one machine and trained on another, and the fix is one argument.
- [REPR-01](phase-2-data-integrity-ml-pipeline.md#repr-01) (P2): The project's purpose is reproducibility, and the fix is cheap, so it is first among the P2 items.
- [ENG-01](phase-3-model-llm-rag-core.md#eng-01) (P2): Everything the project reports passes through these classes, and CI cannot see them by design.
- [SCI-01](phase-4-evaluation-hallucination-interpretability.md#sci-01) (P2): It invalidates nothing that exists today, so it is not P1. It becomes important the moment a result is compared with DORA: if a cheap head sits this close, 'improvement over DORA' means little unless that head is reported beside it. It waits for STAT-01 and for the DORA seeds, hence order 8.
- [DOC-01](phase-6-documentation-research.md#doc-01) (P2): A reader of the README is told the opposite of what the notes report.
- [STAT-02](phase-4-evaluation-hallucination-interpretability.md#stat-02) (P2): It becomes a problem only when the results arrive, and it costs nothing to fix before they do.
- [REPR-03](phase-2-data-integrity-ml-pipeline.md#repr-03) (P2): The five-seed standard deviation is the noise estimate every claim uses; if part of it is kernel nondeterminism it is mislabelled.
- [REPR-02](phase-6-documentation-research.md#repr-02) (P2): A dependency drift has already broken a run (sentencepiece against protobuf on Colab), and CI installs the newest versions each time.
- [LABEL-01](phase-4-evaluation-hallucination-interpretability.md#label-01) (P2): Two decisions (the names arm closed; objects run with a weak detector) rest on these labels, and wide intervals are not the only risk: a systematic misreading of Bengali spans would bias them.
- [RAI-01](phase-6-documentation-research.md#rai-01) (P2): Venues commonly ask for it, and the repository handles hateful content, images of real people and per-image detections.
- [ENG-03](phase-5-ux-architecture-performance.md#eng-03) (P2): It is the planned way to run the remaining seeds without a browser.
- [ENG-02](phase-3-model-llm-rag-core.md#eng-02) (P3): Resuming is optional (`--ckpt-dir`); neither `scripts/kaggle_dora.sh` nor the Kaggle cell passes it.
- [EVAL-01](phase-4-evaluation-hallucination-interpretability.md#eval-01) (P3): The paper reports precision, recall and F1, not AUROC, so no comparison depends on it.
- [DATA-02](phase-2-data-integrity-ml-pipeline.md#data-02) (P3): Unreferenced images are never read, so training is unaffected. It matters only for how the dataset is described.
- [DATA-03](phase-2-data-integrity-ml-pipeline.md#data-03) (P3): The revision is pinned, which already ties the data to one commit; a content hash would add protection only against a corrupted or altered local copy.
- [PERF-01](phase-5-ux-architecture-performance.md#perf-01) (P3): Cost matters (about 75 minutes per task-2 seed on a free T4), but the size of any saving is unknown.
- [SCI-02](phase-3-model-llm-rag-core.md#sci-02) (P3): The departures are documented and deliberate; this is a scoping risk for wording, not a defect.
- [DOC-02](phase-6-documentation-research.md#doc-02) (P3): Navigation only.

## Completion criteria

The roadmap is complete when every P1 and P2 item is `[x]`, each P3 item is `[x]` or has a written reason for being left, every acceptance criterion in the phase files is met,
the tests named under each item exist and pass in CI, and `docs/audits/comprehensive-audit.md` has been re-run against the new commit with no open P1 or P2 finding.
