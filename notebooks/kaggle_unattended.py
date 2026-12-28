# One Kaggle notebook cell that runs DORA training with nobody watching.
#
# Paste the whole file into a single code cell, then use "Save Version" ->
# "Save & Run All (Commit)". That run happens on Kaggle's servers: the browser
# tab can be closed, and what the cell writes under /kaggle/working is kept as
# the version's output. A cell run by hand in the editor does not have either
# property.
#
# Settings on the notebook before saving: accelerator = a GPU, Internet = on.
# Secrets (Add-ons -> Secrets), each with notebook access on:
#   GITHUB_TOKEN  fine-grained, this repository only, Contents read-only
#   HF_TOKEN      Hugging Face read token
# Neither value is printed or written anywhere by this cell.
#
# A session is capped (about 12 hours, from memory: check your own account), so
# choose SEEDS to fit. Measured on a Colab T4, one task-2 seed took 75 minutes;
# task 1 has not been timed. Kaggle's GPU has not been timed either.
import glob
import io
import os
import subprocess
import tarfile
import urllib.request

from kaggle_secrets import UserSecretsClient

TASK = "task2"  # "task1" or "task2"
SEEDS = 5  # how many seeds this version trains
FIRST_SEED = 0  # a task split over several versions: 0, then 3, ...
BRANCH = "initial-setup"  # "main" once the work is merged

OUT = "/kaggle/working/runs"
secrets = UserSecretsClient()
os.environ["HF_TOKEN"] = secrets.get_secret("HF_TOKEN")
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["FIRST_SEED"] = str(FIRST_SEED)


def run(command):
    """Run a command and show its output as it appears; stop the cell if it fails."""
    process = subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
    )
    for line in process.stdout:
        print(line, end="", flush=True)
    if process.wait():
        raise SystemExit(f"{' '.join(command[:3])} exited with {process.returncode}")


request = urllib.request.Request(
    f"https://api.github.com/repos/zhrzkrneng/ACL-inhuncement/tarball/{BRANCH}",
    headers={"Authorization": f"Bearer {secrets.get_secret('GITHUB_TOKEN')}"},
)
archive = tarfile.open(fileobj=io.BytesIO(urllib.request.urlopen(request).read()))
archive.extractall("/kaggle/working/code", filter="data")
folder = sorted(glob.glob("/kaggle/working/code/*"), key=os.path.getmtime)[-1]
os.chdir(folder)
os.makedirs("/kaggle/working/runs", exist_ok=True)
# The folder name ends in the commit the archive was taken from: keep it with the
# results, so a number can be traced to the code that produced it.
with open("/kaggle/working/CODE_VERSION.txt", "w") as handle:
    handle.write(os.path.basename(folder) + "\n")
print("code:", os.path.basename(folder))

run(["bash", "scripts/kaggle_dora.sh", TASK, str(SEEDS), OUT, "--log-every", "100"])

cell = subprocess.check_output(
    [
        "python",
        "-m",
        "scripts.train_dora",
        "--task",
        TASK,
        "--output-dir",
        OUT,
        "--print-cell",
    ],
    text=True,
).strip()
run(["python", "-m", "scripts.dora_criterion", cell])
