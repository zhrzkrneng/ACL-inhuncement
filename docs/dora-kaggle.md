# Running DORA on a Kaggle GPU

The cloud container this repository is developed in has no GPU and cannot reach
Kaggle, so the runs themselves happen in a Kaggle notebook that you start. What
to run and what the plan is are in `docs/dora-reproduction-plan.md`; this page is
only the mechanics.

## Before you start

- **GPU quota.** Kaggle limits GPU hours per week. The limit is on your account
  and changes, so read it in your own account rather than trusting a number
  written here. It decides how many seeds you can fit in a week.
- **Time one short run first.** One XGLM-564M step took about 2.7 s on the
  container's CPU and 0.36 to 0.38 s on a free Colab T4; a Kaggle GPU has not been
  measured. The smoke command below prints seconds per step. Multiply by the steps a full run has
  (task 1: 1,440 per epoch x 20 epochs = 28,800, task 2: 530 x 20 = 10,600) and
  add a little for validation. Decide on five seeds only after that number.
- **Memory.** MADGRAD keeps three extra copies of every weight, so training needs
  about 11.4 GB of GPU memory plus activations. A 16 GB card is enough; the
  notebook prints the card it got.

## 1. A notebook with a GPU and internet

New notebook, then in the settings turn on a GPU accelerator and **Internet**
(the corpus and both encoders download from Hugging Face).

## 2. Get the code (the repository is private)

Create a GitHub **fine-grained token** limited to this one repository with
read-only "Contents" access. Add it in the notebook under *Add-ons -> Secrets*
with the name `GITHUB_TOKEN`. Never paste the token into a cell: a cell and its
output are saved with the notebook.

The repository uses SHA-256 object ids, which an ordinary `git clone` on a
Kaggle image may not handle, so download the archive instead:

```python
import glob, io, os, tarfile, urllib.request
from kaggle_secrets import UserSecretsClient

token = UserSecretsClient().get_secret("GITHUB_TOKEN")
request = urllib.request.Request(
    "https://api.github.com/repos/zhrzkrneng/ACL-inhuncement/tarball/initial-setup",
    headers={"Authorization": f"Bearer {token}"},
)
archive = tarfile.open(fileobj=io.BytesIO(urllib.request.urlopen(request).read()))
try:
    archive.extractall("/kaggle/working/code", filter="data")
except TypeError:  # an older Python without extraction filters
    archive.extractall("/kaggle/working/code")
os.chdir(glob.glob("/kaggle/working/code/*")[0])
print(os.getcwd())
```

Use the branch that holds the code (`initial-setup` until it is merged, then
`main`).

## 3. A short run that tells you the cost

```bash
!bash scripts/kaggle_dora.sh task1 1 /kaggle/working/runs --limit 200 --epochs 1 --log-every 10
```

It installs the requirements (`requirements-dora.txt`, which holds
`transformers<5` and `madgrad`), checks that a GPU is present, downloads and
verifies the corpus, and trains on 200 memes for one epoch. Read the
`... s/step` lines. Its output goes under `smoke/`, and its numbers mean nothing.

## 4. The real runs

```bash
!bash scripts/kaggle_dora.sh task1 5 /kaggle/working/runs
!bash scripts/kaggle_dora.sh task2 5 /kaggle/working/runs
```

One seed at a time, 20 epochs each. A seed whose result file exists is skipped,
so if the session ends you run the same line again and it carries on from the
next seed. A seed that was cut off in the middle starts over, unless you give
`--ckpt-dir`:

```bash
!bash scripts/kaggle_dora.sh task1 5 /kaggle/working/runs --ckpt-dir /kaggle/temp/ckpt
```

A checkpoint holds the weights and MADGRAD's state, about 9 GB, and is rewritten
every epoch beside the previous one, so the folder needs roughly 21 GB free while
it is written. **Check `df -h` for that folder first**; this has not been tried
on Kaggle. Without the flag nothing is written but the small result files.

## 5. Getting the results back

The results are `seed*.json` and `seed*.preds.npz` under
`/kaggle/working/runs/bhm/<task>/dora/released/`, a few hundred kilobytes. Save
the notebook version and download that folder (or zip it and download the zip).
They are not committed: `/runs/` is in `.gitignore`.

Then, in this repository:

```bash
python -m scripts.summarise runs/bhm/task1/dora/released
python -m scripts.uncertainty runs/bhm/task1/dora/released
```

and the criterion fixed in `docs/dora-reproduction-plan.md` is applied to what
comes out. Nothing is judged "reproduced" or "not" before that.
