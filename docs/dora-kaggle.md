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

## An unattended run: Save Version

A cell run by hand in the editor stops when the tab is closed or the connection
drops, which is what made long runs on a free Colab notebook so painful. A
Kaggle **Save Version -> Save & Run All (Commit)** run happens on Kaggle's own
servers: the tab can be closed, and what is written under `/kaggle/working` is
kept as that version's output.

`notebooks/kaggle_unattended.py` is one cell for that. Paste all of it into a
single code cell of a new notebook and edit the four settings at the top:

| setting | meaning |
| --- | --- |
| `TASK` | `"task1"` or `"task2"` |
| `SEEDS` | how many seeds this version trains |
| `FIRST_SEED` | the first of them (0, or 3 for a second version of a split task) |
| `BRANCH` | `initial-setup` until the work is merged, then `main` |

Before saving: turn on a GPU accelerator and **Internet**, and add the secrets
`GITHUB_TOKEN` and `HF_TOKEN` (see section 2; neither is printed). The cell
writes the commit it fetched to `/kaggle/working/CODE_VERSION.txt`, so each
result can be traced to the code that made it.

**What fits in one version.** A session is capped (about twelve hours, from
memory; read your own account). Measured on a Colab T4, a task-2 seed took 75
minutes, so five of them are about 6.3 hours. Task 1 has not been timed; at the
estimate of about 3 hours a seed, three seeds is the most one version should be
given, and the other two go in a second version with `FIRST_SEED = 3`,
`SEEDS = 2`. Kaggle's GPU has not been timed at all, so time one short run before
choosing.

**Putting the versions together.** Each version's output holds only its own
seeds. Download each, copy the `seed*.json` and `seed*.preds.npz` files into one
folder, and only then run `scripts.summarise` and `scripts.dora_criterion` on it:
a mean over the seeds of one version is not the cell's result. Run all five
seeds of a cell on the same kind of GPU; the numbers of two different cards
should not be mixed without checking that they agree.

What has **not** been tried: this cell on Kaggle itself. The launcher it drives
and the seed counting are tested (`tests/test_kaggle_cell.py`); the secrets, the
archive download and the saved-version behaviour are not, and the first run may
turn up something that a stub cannot.

## Running on Google Colab instead

This is the route the task-2 seed 0 run took, on a free **T4** (15.6 GB). One
seed took 4,517 s (about 75 minutes); the other measurements are in
`docs/dora-reproduction-plan.md`. Task 1 has not been timed on Colab.

Three things differ from Kaggle, and each cost a run once:

- **`/content` is wiped whenever the runtime resets**, and it resets when the GPU
  type is changed, when the session idles out and when the quota runs out. Code,
  data and results all live there. Anything worth keeping goes to Google Drive.
- **The free GPU quota runs out.** When it does, the runtime comes back with
  `torch ...+cpu` and the launcher stops with `no GPU: turn on a GPU accelerator`.
  Nothing is wrong with the code; wait for the quota, then choose *Runtime ->
  Change runtime type -> T4 GPU*. Do not run the training cells on a CPU runtime.
- **The data folder is relative to the code folder** (`data/bhm`). Fetching the
  code again creates a new folder with no data in it. Do not fetch the code
  between seeds of one session: the loop below changes into the newest folder.

Add two secrets under the key icon in the left bar, each with *Notebook access*
switched on: `GITHUB_TOKEN` (fine-grained, this repository only, Contents
read-only, short expiry) and `HF_TOKEN` (read). Never paste either into a cell or
print it: a cell and its output are saved with the notebook.

**Cell 1: the code, and whatever Drive already holds.**

```python
import glob, io, os, shutil, tarfile, urllib.request
from google.colab import userdata, drive

drive.mount("/content/drive")
token = userdata.get("GITHUB_TOKEN")
request = urllib.request.Request(
    "https://api.github.com/repos/zhrzkrneng/ACL-inhuncement/tarball/initial-setup",
    headers={"Authorization": f"Bearer {token}"},
)
archive = tarfile.open(fileobj=io.BytesIO(urllib.request.urlopen(request).read()))
archive.extractall("/content/code", filter="data")
os.chdir(sorted(glob.glob("/content/code/zhrzkrneng-ACL-inhuncement-*"), key=os.path.getmtime)[-1])
print("running from:", os.getcwd())

SAVE = "/content/drive/MyDrive/dora_runs"
if os.path.isdir(SAVE):
    shutil.copytree(SAVE, "/content/runs", dirs_exist_ok=True)
    !find /content/runs -name "seed*.json"
else:
    print("nothing saved on Drive yet")
```

**Cell 2: install, download the corpus, and seed 0 if it is not on Drive.** The
output must contain `GPU: Tesla T4`.

```python
os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
!bash scripts/kaggle_dora.sh task2 1 /content/runs --log-every 100
if os.path.isdir("/content/runs"):
    shutil.copytree("/content/runs", SAVE, dirs_exist_ok=True)
```

**Cell 3: the remaining seeds, saved to Drive after each one.** A cell cannot be
interrupted to save in the middle of a run, so the most a reset can cost is the
seed in flight.

```python
for seed in range(1, 5):
    !python -m scripts.train_dora --task task2 --seed {seed} --output-dir /content/runs --log-every 100
    shutil.copytree("/content/runs", SAVE, dirs_exist_ok=True)
```

**After a reset:** run cells 1 and 2 again (cell 2 skips every seed whose result
file the restore brought back), then cell 3. To resume only the seeds that are
missing, change the range in cell 3 to start at the first one.

**When it is finished:**

```python
!python -m scripts.summarise /content/runs/bhm/task2/dora/released
!python -m scripts.dora_criterion /content/runs/bhm/task2/dora/released
```

Disconnect the runtime afterwards (*Runtime -> Disconnect and delete runtime*):
the GPU quota is spent for as long as the GPU is attached, not for as long as a
cell is running.

`--ckpt-dir` on Drive does not fit: the training state is about 9 GB and the
preferred-epoch weights about 6.9 GB more, against 15 GB of free Drive.
