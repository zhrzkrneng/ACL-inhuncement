"""Random memes with the objects found in them, on one sheet, to check by eye.

    python -m scripts.contact_sheet --split valid --n 12 --seed 0 --out sheet.png

The detections are printed under each image, one count per class, so every
claim "there is a tv in this meme" can be checked against the picture.
"""

from __future__ import annotations

import argparse
import random
import sys
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.bhm import image_path
from src.data.entities import read_rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="data/bhm")
    p.add_argument("--entities", default="features/bhm/entities")
    p.add_argument("--split", default="valid")
    p.add_argument("--n", type=int, default=12)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cols", type=int, default=4)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    rows = read_rows(args.entities, args.split, "objects")
    random.Random(args.seed).shuffle(rows)
    rows = rows[: args.n]
    cell_w, cell_h, text_h = 330, 300, 62
    cols = args.cols
    nrows = -(-len(rows) // cols)
    sheet = Image.new("RGB", (cols * cell_w, nrows * (cell_h + text_h)), "white")
    draw = ImageDraw.Draw(sheet)
    for k, row in enumerate(rows):
        x, y = (k % cols) * cell_w, (k // cols) * (cell_h + text_h)
        with Image.open(image_path(args.root, row["uid"])) as im:
            im = im.convert("RGB")
            im.thumbnail((cell_w - 10, cell_h - 10))
            sheet.paste(im, (x + 5, y + 5))
        counts = Counter(d["label"] for d in row["items"])
        text = ", ".join(f"{c}x {lab}" if c > 1 else lab for lab, c in counts.items())
        draw.text((x + 5, y + cell_h + 2), f"#{k}  " + (text or "(none)"), fill="black")
    sheet.save(args.out)
    print(f"wrote {args.out}: {len(rows)} memes")


if __name__ == "__main__":
    main()
