# Command reference

Every command is `python3 -m nutrition5k <command>` and runs from the repository root. `--help` on any of them
lists its options. The [README](../README.md) has the short path through them; this page has the detail.

| Group | Commands | Needs |
|---|---|---|
| [Data](#data) | `fetch`, `prepare`, `preprocess`, `check`, `clear`, `baseline` | `pip install -e .` |
| [Training](#training) | `train`, `heads`, `predict` | `.[train]`, a GPU for `train` |
| [Reference models](#reference-models) | `vlm` | `pip install -e .`, an API key or a local server |
| [Edge](#edge) | `export`, `edge` | `.[train,edge]`, a Qualcomm AI Hub token for `edge` |
| [Other cameras](#other-cameras) | `unified-build`, `unified-eval` | the two external datasets; `.[train]` for `unified-eval` |
| [Adaptation](#adaptation-lora-and-federated-learning) | `federated-cache`, `federated`, `federated-cost` | `.[train]`, a GPU for `federated` |

## Data

```bash
# Download the official metadata and the overhead split files.
python3 -m nutrition5k fetch

# Download the overhead images of the 32/8 pilot, then preprocess.
python3 -m nutrition5k prepare

# Only the metadata steps of prepare: excluded dishes and scan groups.
python3 -m nutrition5k preprocess

# Validate the local data.
python3 -m nutrition5k check

# Fit and evaluate the average baseline (it never looks at the image).
python3 -m nutrition5k baseline

# Remove data/nutrition5k/ and nothing else.
python3 -m nutrition5k clear
```

Add `--full` to `prepare`, `check`, `baseline` and `train` to use the complete official overhead split (2,758 train
and 507 test dishes, the `depth_*_ids.txt` files) instead of the pilot. The pilot is a fixed selection of 32 train
and 8 test dishes, listed in [nutrition5k-pilot.md](nutrition5k-pilot.md); it exists to check the code on a laptop
and gives no results.

Raw data stays in the ignored `data/nutrition5k/` directory. The source is the official
[Nutrition5k dataset](https://github.com/google-research-datasets/Nutrition5k), licensed under CC BY 4.0.

**`prepare`** downloads, for every dish of the split, the overhead capture of the Intel RealSense D435 to
`data/nutrition5k/imagery/realsense_overhead/<dish_id>/`: `rgb.png` (640x480) and `depth_raw.png` (16-bit depth,
x 1e-4 = metres; only the depth experiments read it). Dishes that already have both files are skipped, so an
interrupted run resumes with the same command, and files go through temporary `.part` files. A file absent upstream
counts as unavailable; a dish with any other error is reported and retried by the next `prepare`.

The models do not see the whole photo. They take the fixed square `CROP_BOX = (146, 0, 448)` (x0, y0, side;
`src/nutrition5k/dataset.py`), which holds the plate, and resize it to their input size (448 to 224 is exactly
half). The crop was chosen on a sample of train dishes in
`notebooks/data_preprocess/nutrition5k/views_and_crop.ipynb`.

**`preprocess`** (also run at the end of `prepare`; it only needs the metadata) writes two files to
`data/nutrition5k/`:

- `excluded_dishes.csv`: the dishes whose labels are impossible or inconsistent (ingredient grams more than 10%
  away from the total mass, more than 9 kcal/g, or one ingredient over 1.5 kg, such as "olives 7974 g"), plus the
  dishes listed by hand in `MANUAL_EXCLUSIONS` (`src/nutrition5k/preprocess.py`; one whose images show a phone, not
  food). Those dishes are left out of train, and so of validation. Test keeps them: runs and the baseline write
  `evaluation.json` on the official test and `evaluation_clean.json` without them.
- `dish_groups.csv`: the scan group of every dish. Nutrition5k scans a plate after each added item (and once more
  after mixing it); a dish joins the previous dish's group when it was scanned at most 300 s later and contains all
  its ingredients with at least the same grams. Validation holds out whole groups, so no plate has scans in both
  train and validation (the official split does the same for train and test).

`train` refuses to run before `preprocess`.

**`check`** reports, per split, how many dishes have an overhead image, and lists the dishes with no image, with no
depth image, or with an image that is not 640x480 (the crop assumes that size). It exits with 1 when any dish has no
RGB image or an unexpected size. Three train dishes of the official split have no overhead image upstream
(`dish_1557862384`, `dish_1558109511`, `dish_1558109714`), so `check --full` always lists them and exits with 1;
`train` leaves them out. Each list shows its first 5 dishes; add `--all` to print every one.

**`baseline`** writes these readable files to `outputs/average-baseline/pilot/` or `outputs/average-baseline/full/`:

- `model.json`: training means
- `predictions.csv`: one prediction per test dish
- `evaluation.json`: MAE and percentage MAE for the five nutrition targets
- `predictions_val.csv` and `evaluation_val.json`: the same on the validation split used by `train`, with the means
  fitted on the remaining training dishes

`fetch` is resumable too: it keeps existing non-empty metadata and split files, and downloads new files through
temporary `.part` files. To begin the data pipeline from scratch, run `clear`, then `fetch` and `prepare`. `clear`
removes only `data/nutrition5k/`; it keeps `outputs/`, the source code and `.venv/`.

## Training

Training needs the optional extra (PyTorch, timm, plotting, W&B):

```bash
python3 -m pip install -e .[train]
```

`train` fine-tunes a pretrained timm backbone to regress the five targets. It holds out a fixed 10% of the training
dishes for validation (whole scan groups), keeps the epoch with the best validation mean PMAE, and only then
evaluates on the official test split. The same command trains every backbone; they are grouped by design family
(`models/families.py`):

| Family | Backbones |
|---|---|
| `mobilenet` | `v2`, `v3`, `v4s`, `v4m`, `v4m-r256` |
| `hybrid_mobile` | `fastvit_s12`, `fastvit_sa12`, `v4hm` (MobileNetV4-Hybrid-M), `v4hm-r256` |
| `plain_vit` | `deit_t`, `deit_s`, `dinov2_s`; references `dinov2_l`, `dinov3_l` (~300M) |
| `hierarchical` | `swin_t`, `convnext_t` |

The common recipe of the report is not the command's default: without flags `train` runs 30 epochs with a
horizontal flip and a constant learning rate. The recipe adds three flags, and `--pooling` for the plain ViTs:

```bash
# MobileNetV2 with the common recipe, seed 0.
python3 -m nutrition5k train --backbone v2 --augment d4 --schedule cosine --epochs 80 --full

# DINOv2-S: last 6 blocks, CLS token concatenated with the mean of the patch tokens.
python3 -m nutrition5k train --backbone dinov2_s --unfreeze 6 --pooling cls+mean \
    --augment d4 --schedule cosine --epochs 80 --full
```

The rest of the recipe is the default: one shared head (`--heads single`), a 512-unit trunk (`--hidden 512`), a
256-unit hidden layer in the head (`--head-width 256`), 224 px, batch 32, AdamW with weight decay 0.01, backbone
learning rate 1e-4 and head learning rate 1e-3, frozen BatchNorm statistics, no dropout and no drop path.

Options:

- `--unfreeze N` trains the last N blocks (MobileNets, DeiT, DINOv2) or stages (FastViT, Swin, ConvNeXt); `0`
  freezes the backbone and `all` (default) trains it whole.
- `--heads single|grouped|per-target`, `--hidden` (repeatable; `0` for no trunk) and `--head-width` (`0`: linear)
  shape the regression head.
- `--pooling cls|mean|cls+mean` pools the tokens of the plain ViTs, the only backbones with a CLS token.
- `--augment d4` replaces the horizontal flip by a random rotation by 90° and flip of the square crop, and
  `--schedule cosine` decays both learning rates to 0 over the epochs.
- `--backbone-lr`, `--weight-decay` and `--drop-path` change the optimisation. Every backbone is created with
  dropout and stochastic depth at 0 (timm's defaults differ: `swin_t` has drop path 0.1).
- `--image-size 256` goes with `v4m-r256` and `v4hm-r256`, the MobileNetV4 weights pretrained at 256 px (`v4hm-r256`
  uses timm's `ix_e550` recipe; there is no e500 one at 256). `plain_vit` and `hierarchical` run at 224 px only.
- `--seed N` sets the seed; `--all-seeds` runs seeds 0, 1 and 2 (`SEEDS` in `training/regression.py`) and writes the
  mean and sample SD of every validation and test metric to `outputs/<family>/<full|pilot>/seeds/<run-name>.json`.

Each configuration writes to `outputs/<family>/<full|pilot>/<backbone>/<run-name>/`, with run names such as
`v2-ft_all-single-h512-224-d4-cosine-full-s0` (backbone, fine-tuned stages, heads, trunk, input size, non-default
options, split, seed). A non-default value adds its suffix to the name: `-<pooling>`, `-d4`, `-cosine`,
`-blr<lr>`, `-wd<decay>` or `-dp<rate>`. The folder holds:

- `config.json`: every hyperparameter, the crop box, parameter counts, split sizes, target scale, and the
  environment (GPU, torch and timm versions, git commit, start time)
- `history.csv`: one row per epoch with `train_loss`, `val_loss` (the same scaled L1, on dish-level validation
  predictions), validation mean and per-target PMAE, `seconds`, and peak `gpu_memory_gb`
- `best.pt` (best validation epoch), `last.pt` (for resuming)
- `predictions[_val].csv` plus `evaluation[_val].json` (MAE, PMAE, RMSE, R² per target)

A finished run is skipped when repeated, and an interrupted run resumes from `last.pt`.

If the `WANDB_API_KEY` environment variable is set, each run is also mirrored to
[Weights & Biases](https://wandb.ai) (project `nutrition5k`, run id = run name, so a resumed run continues the same
curves): the `history.csv` rows, the config, and the final validation and test PMAE. Without the variable nothing
is sent. The local files remain the record of the results.

### Heads on a frozen backbone

`heads` (stage 1) trains regression heads on a frozen backbone. The first call runs the backbone once over every
image under its 8 symmetries and caches the features in
`outputs/<family>/<full|pilot>/heads/<backbone>/features.pt`; each head then trains on them in seconds (80 epochs,
head lr 1e-3, same loss and validation as `train`) and writes the same files as a run. `--grid` runs the 9 heads of
the reduced grid (trunk 0, 512, 1024×1024 × linear single, single and grouped with a 256 hidden layer):

```bash
python3 -m nutrition5k heads --backbone v4m --grid --full
python3 -m nutrition5k heads --backbone deit_t --pooling mean --full
```

### Information used only while training

These options add a loss during training and leave the exported model unchanged (`training/extras.py`). Their runs
go to `outputs/training_extras/`.

```bash
# Feature distillation: the student's pooled features are pulled towards those of a trained DINOv2-L run.
python3 -m nutrition5k train --backbone dinov2_s --unfreeze 6 --pooling cls+mean --augment d4 --schedule cosine \
    --epochs 80 --distill features \
    --teacher outputs/plain_vit/full/dinov2_l/dinov2_l-ft_6-single-h512-224-cls+mean-d4-cosine-full-s0 --full
```

- `--distill features|oof` with `--teacher` and `--distill-weight`: feature distillation, or labels mixed with the
  out-of-fold predictions of teachers trained with `--fold k --folds 5`.
- `--ingredient-weight λ`: a head that predicts which of the frequent ingredients the dish holds.
- `--depth-weight λ`: a head that predicts the height above the table of each cell, from the depth sensor.

### One photo

`predict` estimates one dish from its overhead `rgb.png` (640x480, so the fixed crop applies) with a run's
`best.pt`. It runs on CPU:

```bash
python3 -m nutrition5k predict --run outputs/mobilenet/full/v2/<run-name> \
    data/nutrition5k/imagery/realsense_overhead/<dish_id>/rgb.png
```

## Reference models

`vlm` asks a vision-language model for the five targets of every test (or validation) dish, zero-shot: the same
plate crop at 448 px and one fixed prompt (`PROMPT` in `vlm.py`) through an OpenAI-compatible chat API. Providers:
`gemini` (key in `GEMINI_API_KEY`, from the environment or an ignored `.env` file, which
`notebooks/reference/api.ipynb` loads), `local` for a `llama-server` on port 8080, and `codex` for OpenAI models
through the Codex CLI signed in with a ChatGPT plan (use `--workers 1`). `--split` also takes the external sets of
`data/unified`. Answers, predictions and the usual `evaluation[_val].json` go to
`outputs/vlm/<full|pilot>/<model>-<split>[-n<limit>]-<full|pilot>/`, with `responses.jsonl` (resumable) and
`summary.json` (unparsed answers, tokens):

```bash
python3 -m nutrition5k vlm --provider gemini --model gemini-3.8-flash --split val --limit 30 --full
```

The published models (CalorieK, CalorieCLIP) have no command: `notebooks/reference/published.ipynb` runs them
through `published.py`, with the `published` extra installed.

## Edge

The edge phase runs on the laptop and needs one more extra (ONNX tools and the Qualcomm AI Hub client):

```bash
python3 -m pip install -e .[train,edge]
```

`export` turns a run's `best.pt` into `outputs/edge/<full|pilot>/<run>/model.onnx` and scores that file with
onnxruntime on validation and test. It needs no account. The scores must equal the run's own (`export.json` keeps
both; more than 0.05 points apart is an error), which checks the export and the preprocessing together:

```bash
python3 -m nutrition5k export --run outputs/mobilenet/full/v2/v2-ft_all-single-h512-224-d4-cosine-full-s0
```

The exported model takes the plate crop resized to the input size as RGB in [0, 1] (`1x3xSxS`, `plate_array` in
`edge.py`): the ImageNet normalisation is inside the model. It returns the five targets divided by the training
means (`output.scale` in `export.json`), so one int8 range fits the five of them; the caller multiplies.

`edge` measures an exported run on a real Snapdragon phone in Qualcomm's cloud through
[Qualcomm AI Hub](https://aihub.qualcomm.com) (free with a Qualcomm ID). Configure the API token once (Account >
Settings > API Token on the site); `qai-hub list-devices` then shows the phone names:

```bash
qai-hub configure --api_token <token>
python3 -m nutrition5k edge --run outputs/mobilenet/full/v2/<run> --precision int8_minmax --unit npu --accuracy
```

One call measures one compiled variant on one device and compute unit:

- `--precision`: `fp32`, `fp16` (float16 weights, LiteRT only), `int8` (weights and activations), `int8_minmax` (int8
  with the `min_max` range instead of AI Hub's default, which clips the predictions of large dishes), `w8a16` (int16
  activations) and `mixed` (AI Hub's beta mixed precision: the most sensitive 10% of layers in int16), both with
  `min_max` and only with `--runtime qnn_dlc`. Quantized variants are calibrated with `--calibration` training
  dishes (500).
- `--runtime`: `tflite` (LiteRT) or `qnn_dlc` (Qualcomm AI Engine Direct).
- `--device`: a phone name, by default `Samsung Galaxy S25 (Family)`; `--unit`: `npu`, `gpu` or `cpu`.
- `--accuracy` also runs the validation and test dishes on the phone and writes the usual `predictions[_val].csv`
  and `evaluation[_val].json`.

Results go to `outputs/edge/<split>/<run>/<precision>-<runtime>/<device>-<unit>/`: `summary.json` (latency of 100
inferences with random inputs, peak memory, load times, layers per compute unit, compiled size, job ids) and
`profile.json` (AI Hub's full answer, with every layer). Job ids are kept in `<run>/jobs.json` and dataset ids in
`outputs/edge/<split>/datasets.json`, so a compile is shared by every device and unit, images are uploaded once (AI
Hub deletes datasets after 30 days), and a repeated call submits only what is missing. `--no-wait` returns after
submitting; a later call without it collects the results. A failed job is reported with its link and forgotten, so
the next call submits it again. `notebooks/edge/experiments.ipynb` runs the staged plan this way, and
`results.load_edge` reads everything into one table.

## Other cameras

Two more public datasets carry the same five weighed labels. Neither is downloaded by a command:

| Dataset | Licence | Download | Expected at |
|---|---|---|---|
| [OmniFood8K](https://github.com/yudongjian/OmniFood8K-food) | CC BY-NC 4.0 | `0-OminiFood8k.zip`, 2.7 GB, from the link on its project page | `data/omnifood8k/raw/0-OminiFood8k/` |
| [NutritionVerse-Real](https://www.kaggle.com/datasets/nutritionverse/nutritionverse-real) | CC BY-NC-SA 4.0 | 1.1 GB, from Kaggle | `data/nutritionverse_real/raw/` |

```bash
# Write data/unified/ once: Nutrition5k plate crops, the two overhead cameras of OmniFood8K, NV-Real padded to a square.
python3 -m nutrition5k unified-build

# Score trained runs on the OmniFood8K validation and test and on NutritionVerse-Real.
python3 -m nutrition5k unified-eval --run outputs/plain_vit/full/dinov2_s/<run-name> --full

# Train with the other datasets in the mix: --unified adds OmniFood8K, --nvreal also the NV-Real train photos.
python3 -m nutrition5k train --backbone dinov2_l --unfreeze 6 --pooling cls+mean --augment d4 --schedule cosine \
    --epochs 80 --unified --nvreal --full
```

`data/unified/` takes 1.4 GB: `images/`, a `manifest.csv` with one row per sample and the five targets in
Nutrition5k units, and `nvreal_split.csv` (NutritionVerse-Real's own split by dish: 624 train and 265 validation
photos). The best epoch is always chosen on the Nutrition5k validation, so the Nutrition5k test stays comparable.
`unified-eval` writes to `outputs/unified/<split>/external/`, and the runs trained with `--unified` go to
`outputs/unified/` or `outputs/unified_nvreal/`.

The external scores are optimistic for the models trained on those datasets: the official OmniFood8K test shares
weighed servings with its train split, and the NutritionVerse-Real validation dishes recombine servings that appear
in train dishes.

## Adaptation: LoRA and federated learning

Every run starts from a model trained on Nutrition5k (seed 0 of the recipe; `BASE_RUNS` in `federated.py`), so
those two run folders must exist under `outputs/`.

```bash
# Cache the 224 px inputs of the three datasets (2.6 GB).
python3 -m nutrition5k federated-cache --output outputs/federated/cache

# The recommended recipe: FedAvg of a LoRA adapter and the head, averaged four times per epoch, eight users.
python3 -m nutrition5k federated --cache outputs/federated/cache --scenario users --model dinov2_s \
    --method fedavg --trainable lora --lora-lr 3e-3 --rounds 80 --local-fraction 0.25 --eval-every 20

# The same for MobileNetV2, which needs rank 32.
python3 -m nutrition5k federated --cache outputs/federated/cache --scenario users --model v2 \
    --method fedavg --trainable lora --lora-lr 3e-3 --rank 32 --rounds 80 --local-fraction 0.25 --eval-every 20

# Cost of one training step on this machine's CPU.
python3 -m nutrition5k federated-cost --model v2 --trainable lora
```

- `--scenario`: `silos` (the three datasets as three sites, each scored on its own held-out set), `users` (the
  NutritionVerse-Real train dishes dealt out to eight users, scored on its validation photos) or `users_n5k` (the
  eight users plus the Nutrition5k site).
- `--method`: `local` (each client alone), `central` (all photos pooled, the reference), `fedavg`, `fedprox`,
  `fedper`, `fedbn`, `ffa` (FFA-LoRA), `scaffold`, `fednova`, `fedavgm`, `fedadam` and `dp` (user-level DP-FedAvg
  with `--noise z`). The module docstring of `federated.py` defines each one and cites its paper.
- `--trainable`: `head`, `lora` (adapter plus head; `--rank`, default 8) or `full` (what the recipe trains).
- `--rounds` and `--local-fraction`: a round is each client's share of one epoch of the pooled mix. 20 rounds with
  fraction 1 and 80 rounds with fraction 0.25 see the same samples; the second averages four times as often.
- `--participation`: share of the clients sampled each round. `--bits 8`: updates quantised to 8 bits both ways.

Runs go to `outputs/federated/full/<scenario>/<model>/<run-name>/`: `config.json`, `history.csv`, the predictions
and `evaluation_*.json` of the global model on every held-out set (and of each client's model where there is one),
and `summary.json`, which also records the largest difference between the model with its adapter and the merged
model. No round is picked: the last one is reported. `notebooks/federated/experiments.ipynb` holds the 174 runs of
the report by phase, and `notebooks/federated/results.ipynb` reads them.

## Figures and analyses of the report

`notebooks/results_memoria.ipynb` trains nothing. Each `figure_*` function of `src/nutrition5k/memoria.py` writes
one PDF to `outputs/memoria/figures/` and returns the table it draws, so the notebook shows every number the report
quotes. The activation statistics behind the quantisation analysis are cached in `outputs/memoria/activations/`;
without the cache, compute the large models one at a time.

## Python use and tests

```python
from pathlib import Path
from nutrition5k import load_dataset

dataset = load_dataset(Path("data/nutrition5k"))
for dish in dataset.train:
    print(dish.dish_id, dish.image, dish.targets)
```

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

The tests use small synthetic data and mocked services (the AI Hub client is simulated), so they need neither the
dataset nor an account. Those that build a model are skipped without the `train` extra.
