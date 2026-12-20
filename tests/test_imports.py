"""A third-party import that CI does not install fails only in CI.

CI installs a subset of requirements.txt (no transformers), so this walks every
module and names the import that would break it, instead of leaving the failure
to surface as a bare ModuleNotFoundError in a log.
"""

import ast
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

# Mirrors the "Install" step of .github/workflows/tests.yml.
CI_INSTALLED = {
    "torch",
    "numpy",
    "scipy",
    "sklearn",
    "yaml",
    "tqdm",
    "PIL",
    "pytest",
}
LOCAL = {"src", "scripts", "tests"}
# Needs a GPU-sized dependency; allowed only where the file's job is encoding.
ENCODER_ONLY = {"transformers"}


def module_level_imports(path: Path) -> set[str]:
    """Top-level package names imported at module scope (not inside functions)."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found = set()

    def visit(nodes, guarded):
        for node in nodes:
            if isinstance(node, ast.Import) and not guarded:
                found.update(a.name.split(".")[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom) and not guarded and node.level == 0:
                found.add((node.module or "").split(".")[0])
            elif isinstance(node, ast.If):
                test = ast.unparse(node.test)
                visit(node.body, guarded or "TYPE_CHECKING" in test)
                visit(node.orelse, guarded)
            elif isinstance(node, ast.Try):
                visit(node.body + node.orelse + node.finalbody, guarded)

    visit(tree.body, False)
    return found


def modules():
    return sorted(p for d in ("src", "scripts") for p in (ROOT / d).rglob("*.py"))


@pytest.mark.parametrize("path", modules(), ids=lambda p: str(p.relative_to(ROOT)))
def test_module_imports_only_what_ci_installs(path):
    third_party = {
        m
        for m in module_level_imports(path)
        if m
        and m not in sys.stdlib_module_names
        and m not in LOCAL
        and m != "__future__"
    }
    allowed = CI_INSTALLED | (ENCODER_ONLY if path.name == "encoders.py" else set())
    unexpected = third_party - allowed
    assert not unexpected, (
        f"{path.relative_to(ROOT)} imports {sorted(unexpected)} at module scope; "
        "CI does not install it. Defer the import into the function that needs it."
    )


BLOCKER = """
import sys

class Blocker:
    def find_spec(self, name, path=None, target=None):
        if name in ("transformers", "huggingface_hub") or name.startswith(
            ("transformers.", "huggingface_hub.")
        ):
            raise ModuleNotFoundError(f"No module named {name!r}")

sys.meta_path.insert(0, Blocker())
sys.path.insert(0, __ROOT__)
import importlib
for name in __NAMES__:
    importlib.import_module(name)
print("ok")
"""


def test_training_and_scripts_import_without_transformers():
    """Reproduces CI's subset exactly, by blocking the import."""
    names = [
        "src.train",
        "src.evaluate",
        "src.data.features",
        "src.data.bhm",
        "src.data.entities",
        "src.data.knowledge",
        "src.dora.model",
        "src.dora.data",
        "src.dora.engine",
        "scripts.train_dora",
        "src.utils.pooling",
        "scripts.extract_features",
        "scripts.extract_entities",
        "scripts.download_bhm",
        "scripts.summarise",
        "scripts.dora_criterion",
        "scripts.uncertainty",
        "scripts.compare_cells",
    ]
    code = BLOCKER.replace("__ROOT__", repr(str(ROOT))).replace(
        "__NAMES__", repr(names)
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT
    )
    assert result.returncode == 0 and "ok" in result.stdout, result.stderr[-1500:]
