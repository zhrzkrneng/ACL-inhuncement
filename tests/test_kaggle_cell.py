"""The unattended Kaggle cell and the launcher it drives.

The cell cannot run here (it needs Kaggle's secrets and a GPU), so these tests
pin what can be checked: the launcher counts seeds from FIRST_SEED, and the cell
only calls things that exist and never prints a secret.
"""

import ast
import os
import stat
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CELL = ROOT / "notebooks" / "kaggle_unattended.py"
LAUNCHER = ROOT / "scripts" / "kaggle_dora.sh"


def _seeds_trained(tmp_path, n, first=None):
    """Run the launcher against a stub `python` and list the seeds it trained."""
    stub_dir = tmp_path / "bin"
    stub_dir.mkdir()
    log = tmp_path / "calls.log"
    stub = stub_dir / "python"
    stub.write_text(
        "#!/usr/bin/env bash\n"
        'echo "$@" >> "$STUB_LOG"\n'
        'case "$*" in *--print-cell*) echo /tmp/cell;; esac\n'
        '[ "$1" = "-" ] && cat > /dev/null\n'
        "exit 0\n"
    )
    stub.chmod(stub.stat().st_mode | stat.S_IEXEC)
    env = {
        **os.environ,
        "PATH": f"{stub_dir}:{os.environ['PATH']}",
        "STUB_LOG": str(log),
    }
    env.pop("FIRST_SEED", None)
    if first is not None:
        env["FIRST_SEED"] = str(first)
    subprocess.run(
        ["bash", str(LAUNCHER), "task2", str(n), str(tmp_path / "out")],
        cwd=ROOT,
        env=env,
        check=True,
        capture_output=True,
    )
    seeds = []
    for line in log.read_text().splitlines():
        if "scripts.train_dora" in line and "--seed" in line:
            words = line.split()
            seeds.append(int(words[words.index("--seed") + 1]))
    return seeds


def test_seeds_start_at_zero_by_default(tmp_path):
    assert _seeds_trained(tmp_path, 3) == [0, 1, 2]


def test_first_seed_moves_the_whole_range_not_just_its_start(tmp_path):
    assert _seeds_trained(tmp_path, 2, first=3) == [3, 4]


def test_the_cell_is_valid_python_and_names_things_that_exist():
    source = CELL.read_text()
    ast.parse(source)
    assert "scripts/kaggle_dora.sh" in source and LAUNCHER.exists()
    assert "FIRST_SEED" in LAUNCHER.read_text()
    train = (ROOT / "scripts" / "train_dora.py").read_text()
    for flag in ("--print-cell", "--log-every"):
        assert flag in source and flag in train
    assert (ROOT / "scripts" / "dora_criterion.py").exists()
    assert "scripts.dora_criterion" in source


def test_the_cell_never_prints_a_secret_or_the_environment():
    tree = ast.parse(CELL.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "print":
            shown = ast.unparse(node).lower()
            for word in ("secret", "token", "environ"):
                assert word not in shown, shown
