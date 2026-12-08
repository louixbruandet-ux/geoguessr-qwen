"""
evaluate.py - Measure how well a Qwen3.5 vision model guesses the country of street-view photos.

Run it twice: once on the base model (your "before" score), once with your LoRA adapter ("after").

    # Baseline
    python evaluate.py --model Qwen/Qwen3.5-4B --test data/test.jsonl --out results/baseline

    # After fine-tuning
    python evaluate.py --model Qwen/Qwen3.5-4B --adapter adapters/geo --test data/test.jsonl --out results/finetuned

    # Quick smoke test on 20 images
    python evaluate.py --model Qwen/Qwen3.5-4B --test data/test.jsonl --limit 20 --out results/smoke

Memorization test (is the adapter doing its job?):

    # 1. Before training: check that the trainer sees the same prompt as this script
    python evaluate.py --model MODEL --test data/memorize/train.jsonl --check-format

    # 2. After training: base vs adapter side by side, on the exact training images
    python evaluate.py --model MODEL --adapter adapters/memorize --compare \
        --test data/memorize/train.jsonl --out results/memorize_train

--test accepts both data/test.jsonl and the files written by prepare_training.py.

Outputs in --out: predictions.csv, summary.json (overall + per-country accuracy, most common confusions).
With --compare: base/ and adapter/ subfolders plus comparison.csv.

Requirements: pip install mlx-vlm pycountry pandas pillow
If you get a Metal "GPU Timeout" error, lower --max-side (e.g. 512) or use a 4-bit model.
MLX-VLM's API changes between versions; if a call fails, check `pip show mlx-vlm` and its README.
"""

import argparse
import gc
import json
import re
import string
import time
from collections import Counter
from pathlib import Path

import pandas as pd

# Must be word-for-word the QUESTION used in prepare_data.py.
QUESTION = "In which country was this photo taken? Answer with the country name only."


# --------------------------------------------------------------------------- answer matching
def normalize(text: str) -> str:
    text = text.lower().strip()
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"^(the|it is|this is|this photo was taken in|in)\s+", "", text)
    return re.sub(r"\s+", " ", text).strip()


def build_aliases(codes):
    """Map every accepted spelling of each country to its ISO-2 code."""
    aliases = {}
    try:
        import pycountry
    except ImportError:
        pycountry = None
    for code in codes:
        names = {code}
        if pycountry:
            c = pycountry.countries.get(alpha_2=code)
            if c:
                for attr in ("name", "common_name", "official_name"):
                    if getattr(c, attr, None):
                        names.add(getattr(c, attr))
        for n in names:
            aliases[normalize(n)] = code
    # A few frequent informal names
    extra = {"usa": "US", "united states of america": "US", "america": "US", "uk": "GB",
             "england": "GB", "britain": "GB", "great britain": "GB", "russia": "RU",
             "south korea": "KR", "korea": "KR", "czechia": "CZ", "czech republic": "CZ"}
    for k, v in extra.items():
        if v in codes:
            aliases[k] = v
    return aliases


def match_country(prediction: str, aliases: dict) -> str:
    """Return the ISO-2 code the model named, or 'OTHER'."""
    pred = normalize(prediction.split("\n")[0])
    if pred in aliases:
        return aliases[pred]
    # Longest alias contained in the answer wins (e.g. "I think it's France.")
    for alias in sorted(aliases, key=len, reverse=True):
        if len(alias) > 2 and re.search(rf"\b{re.escape(alias)}\b", pred):
            return aliases[alias]
    return "OTHER"


# --------------------------------------------------------------------------- data
def image_of(row: dict) -> str:
    """Works with data/test.jsonl rows and with prepare_training.py rows."""
    return row.get("image") or row["images"][0]


def code_of(row: dict) -> str:
    if "country_code" not in row:
        raise SystemExit("Rows need a 'country_code' field. Re-run prepare_training.py "
                         "(the new version keeps it).")
    return row["country_code"]


# --------------------------------------------------------------------------- model
def load_model(model_path, adapter_path=None):
    from mlx_vlm import load
    from mlx_vlm.utils import load_config

    if adapter_path:
        model, processor = load(model_path, adapter_path=adapter_path)
    else:
        model, processor = load(model_path)
    return model, processor, load_config(model_path)


def free_memory():
    gc.collect()
    try:
        import mlx.core as mx
        (getattr(mx, "clear_cache", None) or mx.metal.clear_cache)()
    except Exception:
        pass


def shrink(image_path, max_side, tmp_dir="results/.resized"):
    """Return a copy of the image whose longest side is at most max_side pixels.
    Large images create thousands of visual tokens and can make the Mac GPU time out."""
    if not max_side:
        return image_path
    from PIL import Image

    img = Image.open(image_path)
    if max(img.size) <= max_side:
        return image_path
    img = img.convert("RGB")
    img.thumbnail((max_side, max_side))
    Path(tmp_dir).mkdir(parents=True, exist_ok=True)
    out = Path(tmp_dir) / (Path(image_path).stem + f"_{max_side}.jpg")
    if not out.exists():
        img.save(out, quality=90)
    return str(out)


def strip_thinking(text: str) -> str:
    """Remove a <think>...</think> reasoning block. If thinking was cut off before it ended,
    there is no answer yet, so return an empty string."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    if "<think>" in text:
        return ""
    return text.replace("</think>", "").strip()


def build_prompt(processor, config, thinking=False):
    from mlx_vlm.prompt_utils import apply_chat_template

    if not thinking:
        try:  # recent mlx-vlm versions pass this through to Qwen's chat template
            return apply_chat_template(processor, config, QUESTION, num_images=1, enable_thinking=False)
        except TypeError:
            pass
    return apply_chat_template(processor, config, QUESTION, num_images=1)


def ask(model, processor, prompt, image_path, max_tokens, max_side=768):
    from mlx_vlm import generate

    image_path = shrink(image_path, max_side)
    try:
        out = generate(model, processor, prompt, [image_path], max_tokens=max_tokens,
                       temperature=0.0, verbose=False)
    except TypeError:  # older/newer signatures
        out = generate(model, processor, prompt, image=[image_path], max_tokens=max_tokens,
                       verbose=False)
    text = out if isinstance(out, str) else getattr(out, "text", str(out))
    return strip_thinking(text)


# --------------------------------------------------------------------------- format check
def check_format(model, processor, config, row, thinking=False):
    """Rebuild one training example exactly as mlx-vlm's trainer does, then show:
       - the answer tokens the loss is computed on (should be just the country name + end token)
       - whether the trainer's prompt matches the prompt this script uses at test time.
    A mismatch here is the #1 reason for 'training loss ~0 but answers are still wrong'."""
    import numpy as np
    from mlx_vlm.trainer.vlm.cross_entropy.dataset import VisionDataset

    ds = VisionDataset([row], model.config, processor, config={
        "train_on_completions": True,
        "chat_template_kwargs": {"enable_thinking": thinking},
    })
    item = ds[0]
    ids = np.array(item["input_ids"]).reshape(-1).tolist()
    mask = np.array(item["completion_mask"]).reshape(-1).tolist()
    tok = getattr(processor, "tokenizer", processor)
    prefix = tok.decode([t for t, m in zip(ids, mask) if not m])
    answer = tok.decode([t for t, m in zip(ids, mask) if m])

    def collapse(s):  # the image becomes hundreds of <|image_pad|> tokens: show it as one
        return re.sub(r"(<\|image_pad\|>)+", "<|image_pad|>", s).strip()

    eval_prompt = build_prompt(processor, config, thinking)
    print("=" * 70)
    print(f"Tokens in this training example: {len(ids)} "
          f"(of which graded answer tokens: {sum(mask)})")
    print(f"What the model is trained to answer: {answer!r}")
    print("-" * 70)
    print("Training prompt (end):", repr(collapse(prefix)[-160:]))
    print("Test prompt     (end):", repr(collapse(eval_prompt)[-160:]))
    if collapse(prefix) == collapse(eval_prompt):
        print("OK: training and test prompts are identical.")
    else:
        print("WARNING: training and test prompts differ (compare the two lines above).\n"
              "If the difference is only the <think> part, train with:\n"
              "  --dataset-config '{\"chat_template_kwargs\": {\"enable_thinking\": false}}'")
    if prefix.count("<|vision_start|>") > 1:
        print("WARNING: the training prompt contains the image more than once.")
    if "think>" in answer:
        print("WARNING: the graded answer contains <think> tags: the trainer's prompt and "
              "the test prompt handle thinking differently (see the flag above).")
    print("=" * 70)


# --------------------------------------------------------------------------- evaluation
def run_eval(model, processor, config, rows, aliases, args, label=""):
    prompt = build_prompt(processor, config, args.thinking)
    records, start = [], time.time()
    for i, r in enumerate(rows, 1):
        raw = ask(model, processor, prompt, image_of(r), args.max_tokens, args.max_side)
        pred = match_country(raw, aliases)
        records.append({"image": image_of(r), "true": code_of(r), "pred": pred,
                        "raw_answer": raw.strip(), "correct": pred == code_of(r)})
        if i % 25 == 0 or i == len(rows):
            acc = sum(x["correct"] for x in records) / len(records)
            print(f"{label}{i}/{len(rows)}  running accuracy {acc:.1%}  ({time.time() - start:.0f}s)")
    return pd.DataFrame(records)


def save_summary(df, out: Path, model, adapter):
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "predictions.csv", index=False)

    per_country = df.groupby("true")["correct"].mean().sort_values()
    confusions = Counter(
        (t, p_) for t, p_ in zip(df["true"], df["pred"]) if t != p_
    ).most_common(15)
    summary = {
        "model": model,
        "adapter": adapter,
        "n_images": len(df),
        "accuracy": round(float(df["correct"].mean()), 4),
        "unparseable_answers": int((df["pred"] == "OTHER").sum()),
        "per_country_accuracy": {k: round(float(v), 3) for k, v in per_country.items()},
        "top_confusions": [{"true": t, "predicted": p_, "count": n} for (t, p_), n in confusions],
    }
    with open(out / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nAccuracy: {summary['accuracy']:.1%} on {len(df)} images "
          f"({summary['unparseable_answers']} answers not matched to a country)")
    print("Hardest countries:", ", ".join(f"{k} {v:.0%}" for k, v in per_country.head(5).items()))
    print("Top confusions:", ", ".join(f"{t}->{p_} ({n})" for (t, p_), n in confusions[:5]))
    print(f"Saved to {out}/")
    return summary


def compare(args, rows, aliases):
    """Base model and base + adapter on the same images, answer by answer."""
    results = {}
    for name, adapter in [("base", None), ("adapter", args.adapter)]:
        print(f"\n### {name.upper()} {'(adapter: ' + adapter + ')' if adapter else '(no adapter)'}")
        model, processor, config = load_model(args.model, adapter)
        results[name] = run_eval(model, processor, config, rows, aliases, args, label=f"[{name}] ")
        save_summary(results[name], Path(args.out) / name, args.model, adapter)
        del model, processor
        free_memory()

    b, a = results["base"], results["adapter"]
    table = pd.DataFrame({
        "image": [Path(x).name for x in b["image"]],
        "true": b["true"],
        "base_answer": b["raw_answer"],
        "adapter_answer": a["raw_answer"],
        "base_ok": b["correct"],
        "adapter_ok": a["correct"],
    })
    table.to_csv(Path(args.out) / "comparison.csv", index=False)

    print("\n" + "=" * 70)
    with pd.option_context("display.max_colwidth", 30, "display.width", 140):
        print(table.drop(columns=["image"]).to_string(index=False))
    changed = int((b["raw_answer"] != a["raw_answer"]).sum())
    fixed = int((~b["correct"] & a["correct"]).sum())
    broken = int((b["correct"] & ~a["correct"]).sum())
    print("=" * 70)
    print(f"Base accuracy    : {b['correct'].mean():.1%}")
    print(f"Adapter accuracy : {a['correct'].mean():.1%}")
    print(f"Answers changed by the adapter: {changed}/{len(b)}  "
          f"(fixed {fixed}, broken {broken})")
    if changed == 0:
        print("-> The adapter changes NOTHING: it is probably not loaded or not trained "
              "(check the adapter path, and that training loss went down).")
    print(f"Saved to {args.out}/comparison.csv")


# --------------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--adapter", default=None)
    p.add_argument("--test", default="data/test.jsonl")
    p.add_argument("--out", default="results/run")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--max-tokens", type=int, default=32)
    p.add_argument("--thinking", action="store_true", help="let the model reason before answering (slower; needs --max-tokens 500+)")
    p.add_argument("--max-side", type=int, default=768,
                   help="shrink images to this size before inference (0 = keep original); lower it if the GPU times out")
    p.add_argument("--compare", action="store_true",
                   help="run the base model AND base + --adapter on the same images, answer by answer")
    p.add_argument("--check-format", action="store_true",
                   help="show what the trainer grades and compare its prompt with the test prompt, then exit")
    args = p.parse_args()

    rows = [json.loads(line) for line in open(args.test, encoding="utf-8")]
    if args.limit:
        rows = rows[: args.limit]
    codes = sorted({code_of(r) for r in rows})
    aliases = build_aliases(codes)

    if args.check_format:
        model, processor, config = load_model(args.model, args.adapter)
        check_format(model, processor, config, rows[0], args.thinking)
        return

    if args.compare:
        if not args.adapter:
            raise SystemExit("--compare needs --adapter")
        compare(args, rows, aliases)
        return

    model, processor, config = load_model(args.model, args.adapter)
    df = run_eval(model, processor, config, rows, aliases, args)
    save_summary(df, Path(args.out), args.model, args.adapter)


if __name__ == "__main__":
    main()
