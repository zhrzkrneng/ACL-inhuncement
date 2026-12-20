"""Pins in requirements-dora.txt that exist because an environment broke."""

from __future__ import annotations

import re
from pathlib import Path

REQUIREMENTS = Path(__file__).resolve().parents[1] / "requirements-dora.txt"


def line_for(package: str) -> str:
    for line in REQUIREMENTS.read_text().splitlines():
        if re.match(rf"{package}\b", line.strip()):
            return line.split("#")[0].strip()
    raise AssertionError(f"{package} is not listed in {REQUIREMENTS.name}")


def test_sentencepiece_stays_below_the_release_that_needs_protobuf_7():
    # 0.2.3 raises VersionError on import under protobuf 6.x, which a Colab
    # image ships, and the failure comes after the data download.
    assert "<0.2.3" in line_for("sentencepiece")


def test_transformers_stays_below_5():
    assert "<5" in line_for("transformers")
