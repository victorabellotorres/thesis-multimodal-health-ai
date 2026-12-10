# Nutrition from one food photo: error against cost on edge devices

From one overhead photo of a dish, the models in this repository estimate its mass, calories, fat, carbohydrate
and protein. Trained under one protocol on Nutrition5k, they cut the mean percentage error from 73.3 % (always
answering the training mean) to 22.4 % with a MobileNetV2 that takes 3.5 MB once quantised, and to 17.0 % with
DINOv2-L, on 507 test dishes and three seeds. The same models were quantised and timed on four Snapdragon devices
and on an Arduino UNO Q, with the error measured on the device: MobileNetV2 answers in 0.25 ms on a Galaxy S25 and
in 68 ms on the board.

This is the code of the bachelor's thesis *Estimación nutricional de alimentos mediante visión artificial:
benchmarking de modelos de aprendizaje profundo y evaluación de su eficiencia en dispositivos Edge* (Grau en
Enginyeria Informàtica, Facultat d'Informàtica de Barcelona, UPC). The report, in Spanish, is in
[memoria-tfg](https://github.com/victorabellotorres/memoria-tfg).

![Test error against latency on three devices](docs/pareto-devices.png)

*Mean PMAE on test (three seeds) against the latency of the fastest variant that keeps the accuracy, on a high-end
phone, a mid-range phone and the board. Figure of the report, with its labels in Spanish.*

## Results

| Model | Test mean PMAE | Variant that keeps the accuracy on the phone's NPU | Size | Galaxy S25, NPU | Arduino UNO Q, CPU |
|---|---|---|---|---|---|
| Training mean (baseline) | 73.27 % | | | | |
| **MobileNetV2** | 22.37 ± 0.48 % | int8, min-max range | 3.5 MB | 0.25 ms | 68 ms |
| MobileNetV4-Conv-M | 21.23 ± 0.19 % | int8, min-max range | 10.2 MB | 0.31 ms | 144 ms |
| MobileNetV4-Hybrid-M | 20.88 ± 0.52 % | mixed: a tenth of the layers with 16-bit activations | 13.3 MB | 0.55 ms | 173 ms |
| DeiT-Tiny | 21.33 ± 0.07 % | int8, min-max range | 7.0 MB | 0.91 ms | 193 ms |
| **DINOv2-S** | 19.15 ± 0.52 % | 8-bit weights, 16-bit activations | 24.3 MB | 2.03 ms | 779 ms |
| Swin-T | 19.87 ± 0.39 % | float, 16-bit weights | 58.7 MB | 4.74 ms | 701 ms |
| **DINOv2-L** | 17.02 ± 0.20 % | float | 1,217.7 MB | 17.1 ms | 9.4 s |

- PMAE is the mean absolute error divided by the mean true value of a target. The mean PMAE averages the five
  targets. The table gives the mean and standard deviation over seeds 0, 1 and 2 on the official overhead test split
  of Nutrition5k (507 dishes). Models were chosen on validation; test is only reported.
- Size and phone latency belong to the variant named in the table, compiled by Qualcomm AI Hub and run on the NPU
  of a Galaxy S25 (100 inferences). Each variant ran the validation and test dishes on the phone, and it counts as
  accurate when its validation error grows by less than 0.73 points, the threshold used in the whole project.
- The board runs the float ONNX file on four Cortex-A53 cores with ONNX Runtime (median of 30 runs). Its predictions
  on the 507 test dishes match the laptop's: the largest difference is 0.0024 % of the mean.
- In bold, the three models the thesis keeps: the light one, the balanced one and the most accurate one.
- [docs/results.md](docs/results.md) has the full tables: error per target and per dish with confidence intervals,
  every quantised variant, the other datasets and the federated runs.

![What each model needs on each device](docs/compatibility.png)

*Latency per photo of the fastest variant that keeps the accuracy on each device. The colour is the numeric
precision the NPU needs. Grey cells run on the CPU, and a dash means that no accurate variant was measured.*

## What the measurements say

1. **The error falls slowly and the cost rises fast.** From MobileNetV2 to DINOv2-S the error drops 3.2 points for
   about 8 times the latency and 7 times the size. From DINOv2-S to DINOv2-L it drops another 2.1 points for 8 times
   the latency and 50 times the size.
2. **The frontier depends on the device.** On the Galaxy S25 all seven models answer in under 20 ms. On a Galaxy A73
   only the models that survive int8 use the NPU (MobileNetV2 takes 1.03 ms there), and no accurate variant of
   DINOv2-S was measured, because the 16-bit ones fail to load. On the board every latency is more than a hundred
   times that of the S25.
3. **Surviving quantisation depends on the range of the activations, not on the family.** DeiT-Tiny is a transformer
   and keeps its accuracy in int8; MobileNetV4-Hybrid-M is mostly convolutional and loses 3.7 points. One number
   measured on the laptop, the int8 levels left to the worst-treated activation, ranks the eight models as the loss
   measured on the phone does.
4. **The error that remains belongs to the dish.** Which dish it is explains 80 to 85 % of the variance of the
   per-dish error, and which model predicts it explains under 1 %. Of the 51 worst test dishes, 18 are among the
   worst for all seven models. In five of the six worst, the heaviest ingredient is covered by leaves or cannot be
   made out in the photo.
5. **Most of the gain comes from pretraining.** On validation, a linear head on frozen pretrained features gives
   28.7 of the 42.9 points gained over the baseline. Of 38 recipe changes tried on the finalists, 29 fall inside
   the seed noise and one improves.
6. **The models do not carry over to another camera.** Outside Nutrition5k they score 61 to 68 % on OmniFood8K and
   78 to 86 % on NutritionVerse-Real, worse than a constant, because they read mass from the apparent size of the
   plate. A LoRA adapter trained on photos of the new camera recovers them, and it can be federated when each user
   has few photos (see [Beyond the benchmark](#beyond-the-benchmark)).

## What is in the repository

One Python package, `nutrition5k`, with one command per step:

```mermaid
flowchart LR
    data["fetch, prepare, preprocess<br>Nutrition5k overhead photos"] --> train["train<br>pretrained backbone, regression head"]
    train --> export["export<br>ONNX, checked against PyTorch"]
    export --> edge["edge<br>quantised, on Snapdragon phones"]
    export --> demo["demo/<br>Arduino UNO Q, CPU only"]
    train --> adapt["unified-build, federated<br>other cameras, LoRA"]
```

```text
src/nutrition5k/
  cli.py                 the commands of `python -m nutrition5k`
  dataset.py             dish records, the fixed plate crop, the official overhead split, validation by scan groups
  fetch.py, download.py  resumable download of the metadata, the split files and the overhead images
  preprocess.py          label checks (excluded dishes) and the scans that belong to one physical plate
  evaluation.py          MAE, PMAE, RMSE and R² per target; mean and SD across seeds
  models/                nutrition_net.py (timm backbone and regression head), families.py (the backbones by
                         design family), average.py (the baseline)
  training/              regression.py (the common recipe: training loop, seeds, prediction of one photo),
                         heads.py (heads on cached features of a frozen backbone), extras.py (losses used only
                         while training: distillation, ingredient and depth heads), baseline.py
  edge.py                ONNX export checked against PyTorch; compile, quantise and measure on Snapdragon phones
  unified.py             Nutrition5k, OmniFood8K and NutritionVerse-Real in one format; scores on the external sets
  federated.py           LoRA adapters and federated fine-tuning (FedAvg, eight variants and differential
                         privacy) against local and pooled training
  extra_info.py          upper bound of what depth or the ingredient list could add, from saved predictions
  vlm.py, published.py   reference models: zero-shot vision-language models, published models with their weights
  results.py             tables and charts read from outputs/, shared by the results notebooks
  memoria.py             analyses and figures of the report, from saved runs only
  exploration.py         the three datasets explored: labels, ingredients, splits and what the photos look like
tests/                   unit tests on synthetic data and mocked services
notebooks/               entry points of the experiments and their results (below)
demo/                    web demonstrator that runs on the Arduino UNO Q: see demo/README.md
docs/                    result tables, command reference, pod workflow, pilot manifest
```

Experiments are launched from `notebooks/<family>/experiments.ipynb`, on the laptop or on a rented GPU pod. Those
notebooks hold no model or training code: they call the package, in most cases through `python -m nutrition5k ...`,
so a run made from a notebook and one typed in a terminal are the same run. The analysis of each family is in its
`results.ipynb`, which trains nothing. The notebooks are written in Spanish.

| Notebooks | Content |
|---|---|
| `data_preprocess/nutrition5k/` | the dataset, the incremental scans and the choice of the crop |
| `mobilenet/`, `hybrid_mobile/`, `plain_vit/`, `hierarchical/` | stage 1 (heads) and stage 2 (fine-tuning depth) of one family, and its results |
| `finalists/` | seeds 1 and 2 of the six finalists, and the recipe changes |
| `reference/` | DINOv2-L and DINOv3-L, vision-language models, published models (`qwen.ipynb` was prepared and not run) |
| `edge/` | export and the staged measurements on phones |
| `training_extras/`, `extra_info/` | distillation and auxiliary heads; upper bound with depth and ingredients |
| `unified/` | exploration of the three datasets; training and scoring with the other two |
| `federated/` | the LoRA and federated runs, and their results |
| `results_general.ipynb`, `results_summary.ipynb` | the finalists side by side; the three chosen models on test |
| `results_memoria.ipynb` | every figure and analysis of the report |
| `smoke_test.ipynb` | metadata, pilot baseline and tests, without a GPU |

## Protocol

- **Same path for every model.** All backbones go through the same training function, loss, crop, validation split
  and metrics (`training/regression.py`, `evaluation.py`). Only what comes with each pretrained checkpoint changes:
  its own resize and normalisation.
- **Splits by physical plate.** Nutrition5k scans a plate again after each added ingredient. Validation holds out whole groups
  of scans of the same physical plate, and 21 dishes with broken labels or images are left out of train and
  validation.
- **Three seeds and a threshold.** Final configurations run with three seeds. A change is adopted when it improves
  validation by more than 0.73 points, twice the standard deviation of the difference between two three-seed means;
  otherwise the simpler option stays.
- **Traceable runs.** A run is named after its configuration, is skipped when finished and resumes when
  interrupted. Its `config.json` records the git commit, the GPU and the library versions.
- **Error measured on the device.** An ONNX export is rejected when its error differs from the PyTorch run's by
  more than 0.05 points, and every quantised variant is scored on the phone that runs it.

## Reproducing the results

Python 3.10 or newer. Data, outputs and weights stay out of Git (`data/`, `outputs/`); the commands below rebuild
them.

```bash
python3 -m pip install -e .[train,edge]

# 1. Data: the metadata, the official overhead split (2,758 train and 507 test dishes) and its images, about 1.9 GB.
python3 -m nutrition5k fetch
python3 -m nutrition5k prepare --full      # resumable; ends with the label checks and the scan groups
python3 -m nutrition5k baseline --full     # the training mean: 73.27 % on test

# 2. Train a finalist with the common recipe, three seeds (GPU).
python3 -m nutrition5k train --backbone v2 --augment d4 --schedule cosine --epochs 80 --all-seeds --full

# 3. Export to ONNX. The file is scored on validation and test and must reproduce the run's error.
python3 -m nutrition5k export --run outputs/mobilenet/full/v2/v2-ft_all-single-h512-224-d4-cosine-full-s0

# 4. Compile, quantise and run it on a phone (needs a free Qualcomm AI Hub token).
python3 -m nutrition5k edge --run outputs/mobilenet/full/v2/v2-ft_all-single-h512-224-d4-cosine-full-s0 \
    --precision int8_minmax --unit npu --accuracy
```

- **Where the results land.** A run writes to `outputs/<family>/full/<backbone>/<run-name>/`: `config.json` (every
  hyperparameter, the git commit, the GPU and the library versions), `history.csv`, `best.pt`, and the predictions
  and metrics on validation (`evaluation_val.json`) and test (`evaluation.json`). The tables of the report are
  computed from those saved predictions, without training again.
- **What a run costs.** 80 epochs took 5 to 12 minutes for each of the six small finalists (RTX 4090 or RTX PRO
  4500) and 30 to 33 minutes for DINOv2-L (RTX 4090), from `seconds` in each `history.csv`. The small ones used at
  most 4.0 GB of GPU memory and DINOv2-L 9.6 GB.
- **The other backbones.** The same command trains the twelve backbones and the two large references. The plain
  ViTs add `--pooling cls+mean`, and the DINOv2 models `--unfreeze 6`. [docs/commands.md](docs/commands.md) lists
  every command and option, and [docs/runpod.md](docs/runpod.md) the pod workflow.
- **One photo.** `python3 -m nutrition5k predict --run <run folder> <rgb.png>` estimates one dish on the CPU from
  its 640x480 overhead photo.
- **Without a GPU.** `prepare` without `--full` downloads a fixed pilot of 32 train and 8 test dishes
  ([docs/nutrition5k-pilot.md](docs/nutrition5k-pilot.md)); it checks the code and gives no results. The tests
  need no data: `PYTHONPATH=src python3 -m unittest discover -s tests`.

Datasets and their licences: [Nutrition5k](https://github.com/google-research-datasets/Nutrition5k), CC BY 4.0,
downloaded by `fetch` and `prepare`; [OmniFood8K](https://github.com/yudongjian/OmniFood8K-food), CC BY-NC 4.0, and
[NutritionVerse-Real](https://www.kaggle.com/datasets/nutritionverse/nutritionverse-real), CC BY-NC-SA 4.0, both
downloaded by hand and used for research only.

## Beyond the benchmark

**Other cameras** (`unified.py`, `notebooks/unified/`). Cropping the centre of a Nutrition5k photo so that the
plate looks 25 % larger makes DINOv2-S predict 1.5 times the mass. Enlarging the photos of the other datasets until
the plate fills the frame corrects the scale without training (NutritionVerse-Real from 83.0 to 56.0 %), but not
the order of the dishes: the rank correlation of the predicted mass stays at 0.42, against 0.97 on Nutrition5k.
A rule that only reads the share of the frame covered by food, fitted on Nutrition5k, predicts nearly the same
share of the true mass as the trained DINOv2-S on each dataset (0.50 against 0.42 on OmniFood8K, 0.17 against
0.22 on NutritionVerse-Real; `exploration.py`).

**LoRA and federated adaptation** (`federated.py`, `notebooks/federated/`, 174 runs). A model learns a new
camera once it sees labelled photos from it, but those photos are weighed meals in a hospital, a research kitchen
or someone's phone, and they do not travel well. Federated learning trains on them where they are and moves only
weights, and a LoRA adapter keeps small what has to be stored and sent. A LoRA adapter plus the head matches
fine-tuning the whole model, at most 1.2 points behind, and sends 3 to 13 times less per round. With hundreds of
photos per site, one adapter per site is enough and nothing has to be federated. With about 80 photos per user, an
adapter trained alone stays at 51 to 54 %, and FedAvg of the adapter, averaged four times per epoch, reaches
23.1 % with DINOv2-S and 28.0 % with MobileNetV2 at rank 32 (three seeds). On the board, one LoRA training step
of 8 photos takes 5.95 s with MobileNetV2 and 17.0 s with DINOv2-S, with about 1 GB of memory, so the recipe costs
a user about 80 minutes and 4 hours of computation there (`notebooks/federated/board_cost.sh`).

**Distillation** (`training/extras.py`, `notebooks/training_extras/`). Pulling the features of DINOv2-S towards
those of DINOv2-L while training lowers its test error from 19.15 to 18.33 % (three seeds) at the same inference
cost. MobileNetV2 does not change (0.06 points).

**Demonstrator on an Arduino UNO Q** ([demo/](demo/README.md)). The board serves a web page over its own WiFi and
runs the exported models on its CPU, DINOv2-L included: its 1.2 GB file loads in 12 s and takes 2.0 GB of the
board's 4 GB.

**Reference models** (`vlm.py`, `published.py`, `notebooks/reference/`). A large vision-language model asked
zero-shot (GPT-6 Luna) scores 42.8 % on the same test dishes. CalorieK, a published model trained on side-angle
frames of Nutrition5k, scores 37.9 % on the overhead test.

### What did not work

- **Recipe changes.** Learning rate, head size, weight decay, drop path and 256 px: 29 of the 38 changes stay
  inside the seed noise and 8 are worse. The one that improves, 256 px on MobileNetV4-Conv-M (1.19 points), was
  dropped because it costs 30 % more pixels.
- **More information.** An auxiliary ingredient or depth head improves validation by at most 0.28 points. Correcting
  the predictions with the sensor's volume or the true list of ingredients gives at most 0.40.
- **Averaging eight symmetries at inference.** Between 0.34 better and 0.23 worse on validation, for eight
  inferences per photo.
- **int8 with the default range of AI Hub.** It clips the large dishes: every model loses 10 to 60 points.
- **DINOv3-L.** It gave no valid outputs on the NPU with any variant and was dropped as the large reference.
- **Federated optimisers.** FedProx, FFA-LoRA and FedBN give no clear gain over FedAvg; FedAvgM and FedAdam are
  worse; SCAFFOLD helps MobileNetV2 and collapses elsewhere.
- **Differential privacy with eight users.** A noise level that does not yet protect (ε ≈ 1215) costs 7 to 40
  points.
- **A small vision-language model on the board.** SmolVLM-500M gives no quantities and takes 36 to 39 s per photo.

## Scope and limits

- The outputs are experimental estimates. They are not medical or dietary advice.
- The main results come from one dataset: cafeteria dishes under one overhead camera, with 507 test dishes that
  are scans of 206 physical plates. The official split is kept to compare with published work, and it lets a final
  re-scan of a plate fall on the other side.
- Validation is 2.3 to 3.3 points worse than test in every model. Re-scans and the mix of dishes do not explain
  it, and a bootstrap over physical plates puts it within chance: validation holds only 104 physical plates, and
  the 95 % interval of the gap contains 0 for the three chosen models.
- Where each number was measured: the error of the float models in PyTorch on a GPU, three seeds; the error of each
  quantised variant on the phone, seed 0; phone latency on devices hosted by Qualcomm AI Hub, with random inputs;
  board latency on the board itself; the cost of one training step on the laptop's CPU and on the board.
- The federated clients are public datasets dealt out, not real sites or users, and no real device takes part in
  the training loop.
- The scores on OmniFood8K and NutritionVerse-Real after training on them are optimistic: their held-out dishes
  share weighed servings with their training dishes.

## Documentation

- [docs/results.md](docs/results.md): the result tables of the report, in English
- [docs/commands.md](docs/commands.md): every command, its options and what it writes
- [docs/runpod.md](docs/runpod.md): training on a rented GPU pod
- [demo/README.md](demo/README.md): the demonstrator on the Arduino UNO Q (in Spanish)
- [docs/nutrition5k-pilot.md](docs/nutrition5k-pilot.md): the 40 dishes of the pilot
