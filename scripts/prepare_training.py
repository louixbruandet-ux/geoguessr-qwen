"""
prepare_training.py - Turn data/train.jsonl into the folder MLX-VLM's trainer reads.

Normal run (full training):
    python prepare_training.py                  # images shrunk to 512 px, 10% kept for validation
    python prepare_training.py --max-side 768   # use the same value as evaluate.py --max-side

Memorization test (check that LoRA training actually works):
    python prepare_training.py --memorize 10    # 10 images, 10 different countries -> data/memorize/

What it does:
  1. Shrinks every training image (same size as your evaluation, so training and testing match,
     and so training doesn't run out of memory or hit the GPU timeout).
  2. Normal mode: splits data/train.jsonl into train + valid (the trainer uses "valid" to report a
     validation loss while it learns). data/test.jsonl is NOT touched: it stays for the final evaluation.
     Memorize mode: picks N images (one per country when possible) and writes the SAME images to
     train.jsonl and valid.jsonl, so the validation loss should also fall to ~0. It also writes
     heldout.jsonl: N other images of the same countries, never trained on, to compare against.

Each output row keeps "image" (the shrunk path) and "country_code", so evaluate.py can run
directly on these files and see exactly the pictures the model was trained on.

Output:
  <out-dir>/train.jsonl, <out-dir>/valid.jsonl  (+ heldout.jsonl in memorize mode)
  <out-dir>/images/   the shrunk images

Requirements: pip install pillow
"""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from PIL import Image


def shrink(src: str, dst_dir: Path, max_side: int) -> str:
    dst = dst_dir / (Path(src).stem + ".jpg")
    if not dst.exists():
        img = Image.open(src).convert("RGB")
        img.thumbnail((max_side, max_side))
        img.save(dst, quality=90)
    return str(dst.resolve())


def to_row(r: dict, img_dir: Path, max_side: int) -> dict:
    small = shrink(r["image"], img_dir, max_side)
    # "images" + "messages" are what the trainer reads; the trainer ignores the other fields.
    return {"images": [small], "messages": r["messages"],
            "image": small, "country_code": r["country_code"]}


def pick_memorize(rows: list, n: int):
    """N training images spread over as many countries as possible, plus N held-out images
    from the same countries (different photos)."""
    by_country = defaultdict(list)
    for r in rows:
        by_country[r["country_code"]].append(r)
    countries = list(by_country)
    random.shuffle(countries)
    train, heldout = [], []
    i = 0
    while len(train) < n:
        pool = by_country[countries[i % len(countries)]]
        if pool:
            train.append(pool.pop())
            if pool:
                heldout.append(pool.pop())
        i += 1
        if i > n * len(countries) + n:
            raise SystemExit("Not enough images to pick from.")
    n_countries = len({r["country_code"] for r in train})
    if n_countries < n / 2:
        print("Warning: few distinct countries. A constant answer could score high "
              "without any memorization.")
    return train, heldout


def write(path: Path, items: list, img_dir: Path, max_side: int):
    with open(path, "w", encoding="utf-8") as f:
        for i, r in enumerate(items, 1):
            f.write(json.dumps(to_row(r, img_dir, max_side), ensure_ascii=False) + "\n")
            if i % 500 == 0:
                print(f"  {path.name}: {i}/{len(items)}")
    print(f"Wrote {len(items):,} examples to {path}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train", default="data/train.jsonl")
    p.add_argument("--out-dir", default=None, help="default: data/lora, or data/memorize with --memorize")
    p.add_argument("--max-side", type=int, default=512)
    p.add_argument("--valid-fraction", type=float, default=0.1)
    p.add_argument("--memorize", type=int, default=0,
                   help="build a tiny memorization set of N images instead of the full split")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    out = Path(args.out_dir or ("data/memorize" if args.memorize else "data/lora"))
    img_dir = out / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    rows = [json.loads(line) for line in open(args.train, encoding="utf-8")]
    random.seed(args.seed)
    random.shuffle(rows)

    if args.memorize:
        train, heldout = pick_memorize(rows, args.memorize)
        write(out / "train.jsonl", train, img_dir, args.max_side)
        write(out / "valid.jsonl", train, img_dir, args.max_side)  # same images on purpose
        write(out / "heldout.jsonl", heldout, img_dir, args.max_side)
        print("Countries:", ", ".join(sorted(r["country_code"] for r in train)))
    else:
        n_valid = max(1, round(len(rows) * args.valid_fraction))
        write(out / "valid.jsonl", rows[:n_valid], img_dir, args.max_side)
        write(out / "train.jsonl", rows[n_valid:], img_dir, args.max_side)

    print(f"Done. Train with:  --data {out}")


if __name__ == "__main__":
    main()
