# Phase 1 - Critical issues

Anything that invalidates results, corrupts data or is a security hole. No P0 was found. The one P1 item is the DORA result that the documents quote and the repository does not hold.

Full records (root cause, impact, reproduction) are in section D of [`docs/audits/comprehensive-audit.md`](../audits/comprehensive-audit.md).

## PROV-01

**DORA results that the documents quote are not in the repository**

| | |
|---|---|
| Priority | P1: A methodological amendment (selecting on three metrics instead of one) was made because of a result that no one can inspect from the repository. Every later DORA claim inherits that gap. |
| Severity / confidence | High / Confirmed (absence); content Unresolved |
| Roadmap position | 1 of 21 |
| Depends on | none |

**Problem.** The one DORA result that changed the experimental protocol cannot be re-read, re-scored or checked against its stored predictions. The audit therefore could not recompute it, and the per-epoch history it relies on (epoch 1 = all-TI, validation accuracy 0.80 as printed) is also unavailable.

**Evidence**

- NOTES.md:23 and docs/dora-reproduction-plan.md:102-103 quote a DORA task-2 seed-0 result (test accuracy 72.56, macro F1 21.02, weighted F1 61.02; all test memes predicted TI).
- No DORA result file exists in the audited checkout: `find runs -name 'seed*.json'` lists only the variance-probe and knowledge cells (`concat`, `concat+objects`, ...), none under a `dora/` directory.
- README.md says 'When results exist they will be added with the commit that produced them'. The seed-0 result exists (it was produced on a Colab T4) and was not added.
- The numbers reached this repository as text pasted from a notebook's output, not as `seed0.json` / `seed0.preds.npz`.

**Solution.** Copy the Colab/Drive `seed*.json` and `seed*.preds.npz` files for every DORA seed that has been run into a tracked folder (for example `results/bhm/<task>/dora/<cell>/`, with `/runs/` still ignored) in the commit that quotes them. Add an un-ignore rule for `results/`. Keep the first collapsed run beside the re-run (the plan already says `first_run_collapsed`). Add `scripts/check_quotes.py` or a test that reads the numbers quoted in NOTES.md and the plan and compares them with the stored files.

**Blocked by.** Needs the result files from the user's Colab/Drive. They are not reachable from this environment.

**Acceptance criteria**

- [ ] Every DORA number in NOTES.md and docs/ is reproducible by a test from a tracked result file.
- [ ] The seed-0 history (all 20 epochs) is available as `history` in the stored JSON.
- [ ] `/runs/` stays ignored; the tracked folder holds results only, no data and no features.

**Implementation checklist**

- [ ] Obtain the Drive files from the user
- [ ] Create `results/` and the ignore exception
- [ ] Commit the files with the text that quotes them
- [ ] Add the quote-versus-file test

**Regression tests**

- A test loads each tracked DORA result and recomputes accuracy, macro F1 and weighted F1 from its `preds.npz` (the logic of Appendix A.3 of the audit report) and compares with the stored values.
- A test fails if a document quotes a result for which no tracked file exists.
