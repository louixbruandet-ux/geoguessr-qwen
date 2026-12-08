"""
prepare_data.py - Build a small, balanced country-guessing dataset from OpenStreetView-5M.

Step 1: download a subset of OSV-5M from Hugging Face (the full dataset is 5 million images)
    python prepare_data.py download --train-zips 2 --test-zips 1 --delete-zips

Step 2: build balanced train/test JSONL files
    python prepare_data.py build --countries 30 --train-per-country 150 --test-per-country 30

Output (in ./data):
    train.jsonl, test.jsonl   one example per line, chat format + image path
    countries.json            the list of countries kept, with their names

Requirements: pip install pandas pycountry huggingface_hub
Dataset: osv5m/osv5m (CC BY-SA 4.0). Do not commit the images to GitHub.
"""

import argparse
import json
import os
import random
import zipfile
from pathlib import Path

import pandas as pd

QUESTION = "In which country was this photo taken? Answer with the country name only."
REPO_ID = "osv5m/osv5m"


def country_name(code: str) -> str:
    """Turn an ISO-2 code like 'FR' into a readable name like 'France'."""
    try:
        import pycountry

        c = pycountry.countries.get(alpha_2=str(code).upper())
        if c is None:
            return str(code)
        return getattr(c, "common_name", None) or c.name
    except ImportError:
        return str(code)


# --------------------------------------------------------------------------- download
def download(args):
    from huggingface_hub import hf_hub_download

    root = Path(args.data_dir)
    root.mkdir(parents=True, exist_ok=True)

    for csv in ["train.csv", "test.csv"]:
        print(f"Downloading {csv} ...")
        hf_hub_download(REPO_ID, csv, repo_type="dataset", local_dir=root)

    for split, n in [("train", args.train_zips), ("test", args.test_zips)]:
        for i in range(n):
            name = f"{i:02d}.zip"
            print(f"Downloading images/{split}/{name} (large file, several GB) ...")
            path = hf_hub_download(
                REPO_ID, name, subfolder=f"images/{split}", repo_type="dataset", local_dir=root
            )
            target = root / "images" / split
            print(f"Extracting {name} ...")
            with zipfile.ZipFile(path) as z:
                z.extractall(target)
            if args.delete_zips:
                os.remove(path)

    print("Done. Next: python prepare_data.py build")


# --------------------------------------------------------------------------- build
def index_images(folder: Path) -> dict:
    """Map image id (file name without extension) -> full path, whatever the folder layout."""
    index = {}
    for dirpath, _, files in os.walk(folder):
        for f in files:
            if f.lower().endswith((".jpg", ".jpeg", ".png")):
                index[Path(f).stem] = str(Path(dirpath, f).resolve())
    return index


def load_split(root: Path, split: str) -> pd.DataFrame:
    df = pd.read_csv(root / f"{split}.csv", dtype={"id": str}, usecols=["id", "country"])
    images = index_images(root / "images" / split)
    df["image"] = df["id"].map(images)
    df = df.dropna(subset=["image", "country"])
    print(f"{split}: {len(df):,} images available locally")
    return df


def make_example(row) -> dict:
    answer = country_name(row["country"])
    return {
        "image": row["image"],
        "images": [row["image"]],
        "country_code": row["country"],
        "country": answer,
        "messages": [
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": QUESTION}]},
            {"role": "assistant", "content": [{"type": "text", "text": answer}]},
        ],
    }


def build(args):
    root = Path(args.data_dir)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)

    train = load_split(root, "train")
    test = load_split(root, "test")

    # Keep countries that have enough images in BOTH splits, most frequent first.
    tr_counts = train["country"].value_counts()
    te_counts = test["country"].value_counts()
    eligible = [
        c
        for c in tr_counts.index
        if tr_counts[c] >= args.train_per_country and te_counts.get(c, 0) >= args.test_per_country
    ]
    countries = eligible[: args.countries]
    if len(countries) < args.countries:
        print(
            f"Only {len(countries)} countries have enough images. "
            "Download more zips or lower the per-country numbers."
        )

    def sample(df, n):
        parts = [df[df["country"] == c].sample(n=n, random_state=args.seed) for c in countries]
        return pd.concat(parts).sample(frac=1, random_state=args.seed)

    splits = {
        "train": sample(train, args.train_per_country),
        "test": sample(test, args.test_per_country),
    }

    for name, df in splits.items():
        path = out / f"{name}.jsonl"
        with open(path, "w", encoding="utf-8") as f:
            for _, row in df.iterrows():
                f.write(json.dumps(make_example(row), ensure_ascii=False) + "\n")
        print(f"Wrote {len(df):,} examples to {path}")

    meta = [{"code": c, "name": country_name(c)} for c in countries]
    with open(out / "countries.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(f"Kept {len(countries)} countries: {', '.join(m['name'] for m in meta)}")


# --------------------------------------------------------------------------- cleanup
def cleanup(args):
    """Delete every downloaded image that is NOT used in train.jsonl / test.jsonl."""
    out = Path(args.out_dir)
    keep = set()
    for name in ["train.jsonl", "test.jsonl"]:
        path = out / name
        if not path.exists():
            raise SystemExit(f"{path} not found: run the build step first.")
        with open(path, encoding="utf-8") as f:
            keep.update(str(Path(json.loads(line)["image"]).resolve()) for line in f)
    print(f"Images used by your dataset (kept): {len(keep):,}")

    images_dir = Path(args.data_dir) / "images"
    to_delete, freed = [], 0
    for dirpath, _, files in os.walk(images_dir):
        for f in files:
            p = Path(dirpath, f).resolve()
            if str(p) not in keep:
                to_delete.append(p)
                freed += p.stat().st_size

    print(f"Images to delete: {len(to_delete):,} (about {freed / 1e9:.1f} GB)")
    missing = [k for k in keep if not Path(k).exists()]
    if missing:
        raise SystemExit(f"{len(missing)} images used by your dataset are missing: nothing deleted.")
    if not args.yes:
        print("Nothing deleted yet. Run again with --yes to delete them permanently.")
        return

    for p in to_delete:
        p.unlink()
    # remove folders left empty
    for dirpath, _, _ in sorted(os.walk(images_dir), key=lambda x: len(x[0]), reverse=True):
        if dirpath != str(images_dir) and not os.listdir(dirpath):
            os.rmdir(dirpath)
    print(f"Deleted {len(to_delete):,} images. Your {len(keep):,} dataset images are untouched.")


# --------------------------------------------------------------------------- cli
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default="datasets/osv5m")
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("download")
    d.add_argument("--train-zips", type=int, default=2)
    d.add_argument("--test-zips", type=int, default=1)
    d.add_argument("--delete-zips", action="store_true", help="delete zips after extraction")

    b = sub.add_parser("build")
    b.add_argument("--out-dir", default="data")
    b.add_argument("--countries", type=int, default=30)
    b.add_argument("--train-per-country", type=int, default=150)
    b.add_argument("--test-per-country", type=int, default=30)
    b.add_argument("--seed", type=int, default=42)

    c = sub.add_parser("cleanup", help="delete downloaded images not used in train/test")
    c.add_argument("--out-dir", default="data")
    c.add_argument("--yes", action="store_true", help="actually delete (otherwise only a preview)")

    args = p.parse_args()
    {"download": download, "build": build, "cleanup": cleanup}[args.cmd](args)


if __name__ == "__main__":
    main()
