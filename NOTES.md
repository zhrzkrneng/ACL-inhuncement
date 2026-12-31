# Working notes

Conventions for this repository. Each exists because breaking it costs something.

## Results

- **No single-seed number is reported.** Use `scripts/run_seeds.sh` and report a
  mean and a sample standard deviation (ddof=1).
- **Seeds are not the only noise.** On a small test split the sampling noise of
  the test memes is usually the larger term. `scripts/uncertainty.py` reports
  both; quote the larger one as the noise of a result.
- **No F1 without its support.** A class with nine test memes has an F1 whose
  resampling sd is huge, and "macro F1 rose" says nothing until you know which
  class moved. Per-class F1 is always printed with its support.
- **The selection metric is fixed before results.** Checkpoints are chosen on
  validation macro F1 (`train.select_metric`). Weighted F1, the benchmark's
  published measure, is reported alongside, not substituted for it.
- **Select on validation, read the test split once**, at the end, with the
  selected weights.
- **Accuracy as a selection metric picks the majority-class epoch when classes
  are imbalanced.** DORA on task 2, seed 0, chose epoch 1 because an all-TI
  predictor scores 79.7% validation accuracy, and every test meme was then
  predicted TI (macro F1 21.02). A DORA run therefore keeps the best epoch for
  accuracy, weighted F1 and macro F1 from one training run and reports all
  three; the test split is read once per distinct selected epoch, after training
  (`docs/dora-reproduction-plan.md`, amendment 1). Check the per-epoch history
  (`history` in `seed*.json`) before reading any number from a single epoch.
- **A statistic is computed from raw values**, never from the rounded ones a
  table prints.
- **Synthetic-data numbers are not results.** Tests train on features that are
  random or separable by construction; they prove the plumbing, nothing else.

## Data

- **No dataset or feature file is committed.** `/data/`, `/features/` and
  `/runs/` are ignored, anchored with a leading slash so `src/data/` (code) is
  not swept up with them.
- **Check files, not row counts.** A mirror can carry every CSV row and a
  fraction of the images while the download reports success.
  `scripts/download_bhm.py` counts the images each row points at.
- **The dataset revision is pinned** (`src/data/bhm.py`) and recorded in every
  result file.
- **Check a reference against the ACL Anthology, not from memory**, before
  citing a venue or a page range.

## Code

- **Encoding is cached, never repeated.** Frozen features depend on the encoder
  and the meme alone, so they are computed once. The cache is keyed by encoder
  and by nothing else: not by task, so both tasks share one encoding.
- **A cache file says what produced it**: encoder, split, count, widths, time,
  and the torch and transformers versions. Training refuses a cache whose
  recorded encoder disagrees with the config, or whose transformers major
  version differs from the running one (the image processor changed in 5.x).
- **Long encodes write shards and resume.** A cloud container can be restarted
  without notice, which otherwise discards the whole split. Shards record their
  encoder and must tile the split from zero with no gap.
- **Result directories are keyed by everything that varies**: task, encoder,
  fusion, and class weighting. Leaving one out lets two variants overwrite each
  other's seed files, and a summary then averages whichever happened to be there.
- **DORA is the one path that fine-tunes an encoder, and it is kept apart.**
  `src/dora/` imports torch only, so CI runs it against stand-in encoders;
  `src/dora/encoders.py` is the one file that imports `transformers`, and
  `scripts/train_dora.py` reaches it through a wrapper that imports on call (a
  wrapper, so a test can replace it without a download).
- **The authors' code has no licence file: read it, do not copy it.** `src/dora/`
  is written from the paper and from what their script does, and
  `docs/dora-reproduction-plan.md` lists each behaviour with where it was seen.
- **A DORA result cell is named by every setting that is not the default**
  (`released+epochs=1`), and a smoke run (`--limit`) writes under `runs/smoke/`.
  A shortened run must not become another seed of the twenty-epoch cell.
- **Training must not import an encoder.** `src/train.py` reads tensors only.
  An import of `transformers` at module scope breaks test *collection*, which is
  worse than a failing test: the tests silently do not run.
  `tests/test_imports.py` blocks the import and walks every module to prove it.
- **CI installs a subset of `requirements.txt`**, so a third-party import that is
  not in the workflow's install list fails only in CI. A dependency that arrives
  transitively is not declared: `scipy` is named explicitly.
- **The floor is Python 3.10**, and ruff's `target-version` does not flag a
  standard-library API from a later release. Prefer `datetime.now(timezone.utc)`
  to `datetime.UTC`, and check the version before using anything newer.
- **Run one heavy job at a time.** Two torch jobs on four cores are slower than
  the same two in sequence.
- **A guard is only trusted once it has failed.** Before relying on a test that
  forbids something, add the forbidden thing and watch the test go red.
