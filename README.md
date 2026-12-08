# GeoGuessr on a Mac: fine-tuning a small vision model to guess countries

Can a 4-billion-parameter vision-language model, fine-tuned on a laptop, learn to tell which country a street photo was taken in?

This project measures how much **Qwen3.5-4B** (4-bit MLX build) can improve at recognising a country from a street-level photo. It first measures how well the model guesses countries out of the box, then fine-tunes it with LoRA on street-level photos from 30 countries. Everything runs locally on Apple Silicon with [MLX](https://github.com/ml-explore/mlx) and [mlx-vlm](https://github.com/Blaizzy/mlx-vlm).

**Adapter weights:** [huggingface.co/LouisBruandet/geoguessr-qwen-lora](https://huggingface.co/LouisBruandet/geoguessr-qwen-lora)

## Why this project

I love GeoGuessr, and my favourite mode is also the hardest: **NMPZ** (No Move, No Pan, No Zoom). You get a single frozen image and have to place it on the map from whatever clues it contains: road markings, bollards, vegetation, architecture, the script on a sign. That is exactly what a vision model has to do, so I wanted to see how far a small model running on my own laptop could get at the same exercise.

I see this repository as the **first step of a broader project**. The next stages are to refine the training (more data, higher-resolution images, longer runs) and to bring more information into the analysis: more visual clues from images, then videos, where sound such as spoken languages or bird songs can narrow down a location further.

| Photo | True country | Base answer | Fine tuned answer |
|---|---|---|---|
| <img  height="256" alt="172144612023997" src="https://github.com/user-attachments/assets/c1a849f4-ea7d-4acb-85ee-0c69c95d35f0" />| United States | Canada (wrong) | United States (correct)|

*Photo from the OpenStreetView-5M test set, CC BY-SA.*


## Results at a glance

Test set: **900 images, 30 countries, 30 images each**, never seen during training.

| Model | Accuracy | Unparseable answers | Accuracy on parseable answers |
|---|---|---|---|
| Base Qwen3.5-4B | 44.1% | 160 / 900 | 53.6% |
| **Fine-tuned (LoRA `geo_full_part2`)** | **47.9%** | **0 / 900** | 47.9% |

Random guessing would score 3.3% (1 in 30). Full results are in [`results/summary_base.json`](results/summary_base.json) and [`results/summary_finetuned.json`](results/summary_finetuned.json).

**What this shows, honestly:**

- Fine-tuning raises headline accuracy by about **4 points** (44.1% → 47.9%).
- Most of that gain comes from **format**. The base model gives an answer that can't be matched to one of the 30 countries about 18% of the time (a region, a refusal, a long explanation, a country outside the list). After fine-tuning it always answers with a valid country.
- On the images where the base model *does* give a valid answer, it is right 54% of the time, which is no worse than the fine-tuned model. This isn't a perfectly fair comparison, since the base model probably fails to answer mostly on the harder images. Even so, the fine-tune taught the model **how to answer** more clearly than it taught it **where it is**.
- The fine-tune did, however, **reshape what the model knows country by country** (see below). The next step is to find out whether more data or more training turns that shuffle into a net gain.

## Per-country changes

**Biggest gains**

| Country | Base | Fine-tuned | Change |
|---|---|---|---|
| Mexico | 23% | 73% | +50 |
| Turkey | 0% | 43% | +43 |
| Argentina | 0% | 40% | +40 |
| Canada | 43% | 80% | +37 |
| Hungary | 0% | 33% | +33 |
| South Africa | 30% | 63% | +33 |
| Spain | 43% | 73% | +30 |

**Biggest losses**

| Country | Base | Fine-tuned | Change |
|---|---|---|---|
| United States | 87% | 33% | −53 |
| Germany | 50% | 7% | −43 |
| Ireland | 83% | 43% | −40 |
| Italy | 57% | 27% | −30 |
| Portugal | 50% | 27% | −23 |
| Australia | 87% | 67% | −20 |

Turkey, Argentina and Hungary go from zero to usable. The base model almost never answered them correctly, often because its answers couldn't be parsed.

The losses are the flip side. The base model leaned heavily on a few "default" answers (United States, Ireland, Australia, Japan), which inflated its score on those countries. The fine-tuned model spreads its guesses out, so those countries drop.

## Where the models get confused

| Base model | Fine-tuned model |
|---|---|
| Canada → US (15) | Sweden → Finland (19) |
| UK → Ireland (14) | Pakistan → India (16) |
| Pakistan → India (12) | US → Canada (16) |
| Sweden → Finland (11) | Italy → Spain (15) |
| Romania → Russia (9) | Portugal → Spain (13) |
| South Africa → US (9) | Denmark → Netherlands (10) |

A few patterns:

- **Neighbours stay hard.** Sweden/Finland, Pakistan/India and Romania/Russia are confused before and after fine-tuning. These pairs share landscapes, road styles and sometimes scripts.
- **Overcorrection.** The base model labels Canada as the US. The fine-tuned model does the reverse and labels the US as Canada.
- **New "default" answers.** After fine-tuning, Spain absorbs much of southern Europe (Italy, Portugal and Greece all → Spain), and the Netherlands absorbs Denmark and Germany. The model swapped one set of fallback answers for another.

## How it works

```
street photo ──► Qwen3.5-4B (4-bit, frozen) + LoRA adapter (trained) ──► "France"
```

- **Base model:** `mlx-community/Qwen3.5-4B-MLX-4bit`, a 4-bit version compressed to fit in a laptop's memory.
- **LoRA:** instead of retraining all 4 billion parameters, training adds small "adapter" matrices on top. Only the language part of the model gets adapters. The vision encoder stays frozen, so the model sees each photo exactly as before. What it learns is how to interpret what it sees: which clues point to which country.
- **Task format:** a chat. The user sends a photo plus *"In which country was this photo taken? Answer with the country name only."* The assistant answers with the country name. Qwen's "thinking" mode is turned off.

## Dataset

- **Source:** [OpenStreetView-5M](https://huggingface.co/datasets/osv5m/osv5m) (Astruc et al., CVPR 2024): 5 million geotagged street-level photos, released under CC BY-SA. The images are not redistributed in this repo; the scripts download them. No Google Street View or GeoGuessr images are used.
- **Balanced subset:** 30 countries with 150 training photos and 30 test photos each. Every country has the same number of photos, so the model can't score well by always guessing the most common one.
- **Splits:** 4,500 training photos, of which 10% (about 450) are kept apart as a validation set to watch for overfitting, leaving about 4,050 to train on. The 900 test photos come from OSV-5M's separate test split and are only used for the final evaluation.
- **Preprocessing:** photos resized to 512 px on their longest side and written as chat-format JSONL.

**Countries:** Argentina, Australia, Austria, Brazil, Canada, Denmark, Finland, France, Germany, Greece, Hungary, India, Ireland, Italy, Japan, Mexico, Netherlands, New Zealand, Pakistan, Poland, Portugal, Romania, Russia, South Africa, Spain, Sweden, Thailand, Turkey, United Kingdom, United States.

## Training setup

| Setting | Value |
|---|---|
| Hardware | MacBook `MacBook Air M2`, `8` GB unified memory |
| Framework | mlx-vlm `0.8.2` |
| Steps | ~3,500 at batch size 1 (1,500 + 2,000 after a resume), about 0.86 passes over the training set |
| Learning rate | 1e-4, constant (AdamW) |
| LoRA rank / alpha / dropout | 16 / 32 / 0.05 |
| Trained on | Answers only (`--train-on-completions`) |
| Memory saving | 4-bit model + gradient checkpointing |
| Image size | 512 px |

## Reproduce it

### 1. Install

```bash
git clone https://github.com/louixbruandet-ux/geoguessr-qwen.git
cd geoguessr-qwen
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Download and prepare the data

```bash
python scripts/prepare_data.py download --train-zips 2 --test-zips 1 --delete-zips
python scripts/prepare_data.py build --countries 30 --train-per-country 150 --test-per-country 30
python scripts/prepare_training.py --max-side 512 --out-dir data/lora512
```

OSV-5M zips are several GB each, so check your free disk space first.

### 3. Measure the baseline

```bash
python scripts/evaluate.py --model mlx-community/Qwen3.5-4B-MLX-4bit \
  --test data/test.jsonl --max-side 512 --out results/baseline_512
```

### 4. Train

```bash
mkdir -p adapters/geo
caffeinate -i python -m mlx_vlm.train \
  --model mlx-community/Qwen3.5-4B-MLX-4bit \
  --data data/lora512 \
  --train-on-completions \
  --dataset-config '{"chat_template_kwargs": {"enable_thinking": false}}' \
  --grad-checkpoint --batch-size 1 --iters 4000 \
  --learning-rate 1e-4 \
  --lora-rank 16 --lora-alpha 32 --lora-dropout 0.05 \
  --steps-per-report 50 --steps-per-eval 250 --val-batches 25 \
  --steps-per-save 500 \
  --adapter-file adapters/geo/adapters.safetensors \
  --progress-file adapters/geo/progress.jsonl \
  2>&1 | tee -a adapters/geo/train_log.txt
```

`caffeinate` keeps the Mac awake during a run that lasts several hours.

**To pause cleanly**, run `touch adapters/geo/stop` from another terminal. To resume, delete that file and rerun the same command with `--resume-adapter-file adapters/geo/adapters.safetensors --resume-state adapters/geo/trainer_state.safetensors`. Avoid Ctrl+C: it loses everything since the last checkpoint, plus the optimizer's state.

### 5. Evaluate the fine-tuned model

```bash
python scripts/evaluate.py --model mlx-community/Qwen3.5-4B-MLX-4bit --adapter adapters/geo \
  --test data/test.jsonl --max-side 512 --out results/finetuned_512
```

Each run writes `predictions.csv` (one row per photo, with the model's raw answer) and `summary.json` (overall accuracy, unparseable answers, per-country accuracy and the 15 most common confusions). Generation uses temperature 0, so results are reproducible.

### 6. Try it on your own photo

```bash
python -m mlx_vlm.generate --model mlx-community/Qwen3.5-4B-MLX-4bit \
  --adapter-path adapters/geo --image my_photo.jpg \
  --prompt "In which country was this photo taken? Answer with the country name only."
```

## What I learned

1. **Check what the gain is made of.** The headline number went up, but splitting it into "valid answer" and "correct country" showed that most of the gain is formatting. Reporting accuracy on parseable answers alongside overall accuracy makes that visible.
2. **Long runs on a laptop need a plan for interruptions.** Stopping with Ctrl+C loses progress and resets the optimizer. Regular checkpoints, a stop file, a new seed when resuming and an appended log made a multi-night run manageable.
3. **Sanity-check the pipeline on a tiny set first.** Memorising 10 photos took minutes and caught setup problems before an overnight run.
4. **Image resolution limits what the model can see.** At 512 px, many useful clues (bollards, poles, the language on signs) become blurred, so the vision encoder can't pass them to the language model. Training and testing at a higher resolution should help.
5. **Pick a model your hardware can handle.** I started with the full-precision Qwen3.5-4B, which was too slow and memory-hungry for my laptop, so I switched to the 4-bit version.

## Limitations

- **A small test set per country.** With 30 images per country, one image is worth 3.3 points, so per-country numbers are noisy.
- **Only 30 countries.** In the real game any country is possible.
- **Answer matching.** A base-model answer counts as wrong when it can't be matched to a country, so its headline score partly measures instruction-following, not geographic knowledge.
- **All-or-nothing scoring.** The model is only scored on naming the right country. A guess of Spain for a photo taken in Portugal counts as just as wrong as a guess of Japan. A distance-based score, as in GeoGuessr itself, would reward near misses.

## Next steps

- Constrain the base model's answers (for example, give it the list of 30 countries) to separate geographic knowledge from answer formatting.
- Plot learning curves (10 / 25 / 50 / 100% of the training data) to see whether more data closes the gap on neighbouring countries.
- Train and evaluate at higher resolution (768 px or more) so the vision encoder doesn't miss small clues.
- Unfreeze the vision encoder (`--train-vision`) and compare.
- Measure performance by distance: predict GPS coordinates and report the error in km, using the coordinates OSV-5M provides for each photo.
- Longer term: extend to video, adding audio clues such as bird songs or spoken languages. This needs a model that can process sound, since Qwen3.5-4B only reads images and text.

## Data and licence

- [OpenStreetView-5M](https://github.com/gastruc/osv5m) (Astruc et al., CVPR 2024), CC BY-SA
- [MLX](https://github.com/ml-explore/mlx) and [mlx-vlm](https://github.com/Blaizzy/mlx-vlm)
- The [Qwen](https://github.com/QwenLM) team for the base model

Code released under the MIT License.

## Author

**Louis Bruandet**, Master in Management, ESCP Business School · [LinkedIn](https://www.linkedin.com/in/louis-b-4b4294264/)
