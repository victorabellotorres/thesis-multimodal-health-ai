# Results

The main tables of the report, in English. Every number is computed from the runs saved under `outputs/`; the
notebooks named in each section print them. The [README](../README.md) has the short version.

Protocol, in short:

- **Data.** The official overhead split of Nutrition5k: 2,475 train dishes, 278 validation dishes held out by whole
  scan groups, 507 test dishes. Every model sees the same fixed plate crop at 224 px.
- **Metric.** PMAE: the mean absolute error divided by the mean true value of the target, in percent. The mean
  PMAE averages mass, calories, fat, carbohydrate and protein.
- **Seeds and threshold.** Final configurations are trained with seeds 0, 1 and 2. A difference counts when it
  exceeds 0.73 points of mean PMAE, twice the standard deviation of the difference between two three-seed means.
- **Selection.** Every choice is made on validation. Test is only reported.

## The finalists on Nutrition5k

`notebooks/results_general.ipynb`, `notebooks/results_summary.ipynb`

| Model | Validation | Test | Mass | Calories | Fat | Carbohydrate | Protein |
|---|---|---|---|---|---|---|---|
| Training mean (baseline) | 67.32 | 73.27 | 61.3 | 65.9 | 83.2 | 69.5 | 86.6 |
| **MobileNetV2** | 25.03 ± 0.47 | 22.37 ± 0.48 | 14.9 | 18.1 | 26.6 | 26.3 | 25.9 |
| MobileNetV4-Conv-M | 24.55 ± 0.05 | 21.23 ± 0.19 | 14.4 | 17.2 | 26.1 | 24.8 | 23.6 |
| MobileNetV4-Hybrid-M | 24.09 ± 0.70 | 20.88 ± 0.52 | 14.4 | 17.0 | 25.7 | 23.9 | 23.4 |
| DeiT-Tiny | 24.53 ± 0.61 | 21.33 ± 0.07 | 14.5 | 17.4 | 26.0 | 25.1 | 23.7 |
| **DINOv2-S** | 22.24 ± 0.21 | 19.15 ± 0.52 | 12.1 | 15.8 | 24.7 | 22.0 | 21.2 |
| Swin-T | 22.74 ± 0.26 | 19.87 ± 0.39 | 13.1 | 16.6 | 23.9 | 22.5 | 23.2 |
| **DINOv2-L** | 19.37 ± 0.09 | 17.02 ± 0.20 | 11.1 | 14.3 | 21.8 | 19.0 | 18.8 |

Mean PMAE (%) on validation and test, mean and standard deviation over three seeds, and the PMAE of each target on
test. In bold, the three models the thesis keeps.

### Error per dish of the three chosen models

| Target (true mean) | MobileNetV2 | DINOv2-S | DINOv2-L |
|---|---|---|---|
| Mass (198.5 g) | 29.6 [26.0, 33.8] | 24.0 [20.8, 27.6] | 22.0 [18.9, 25.9] |
| Calories (255.5 kcal) | 46.3 [40.0, 52.9] | 40.3 [34.8, 46.2] | 36.6 [31.1, 42.5] |
| Fat (12.8 g) | 3.4 [3.0, 3.9] | 3.2 [2.7, 3.7] | 2.8 [2.4, 3.3] |
| Carbohydrate (19.7 g) | 5.2 [4.3, 6.1] | 4.3 [3.6, 5.1] | 3.7 [3.1, 4.5] |
| Protein (17.5 g) | 4.5 [3.7, 5.4] | 3.7 [3.0, 4.6] | 3.3 [2.6, 4.1] |

Mean absolute error per test dish, in g or kcal, with its 95 % confidence interval: a percentile bootstrap over
physical plates (the 507 test dishes are scans of 206 plates), 10,000 resamples.

| | MobileNetV2 | DINOv2-S | DINOv2-L |
|---|---|---|---|
| Mass: median error | 19.1 g | 15.0 g | 13.7 g |
| Mass: dishes with an error under 20 % | 69.8 % | 78.1 % | 80.1 % |
| Calories: median error | 25.2 kcal | 21.0 kcal | 19.4 kcal |
| Calories: dishes with an error under 20 % | 60.2 % | 66.9 % | 71.9 % |

Most dishes fail by little and a few by a lot: with DINOv2-L the 95th percentile of the calorie error is 133.8 kcal,
against a mean of 36.6 kcal.

## On the phone

`notebooks/edge/experiments.ipynb`. Seed 0 of each model, measured with Qualcomm AI Hub.

### Compute unit

| Model | NPU | GPU | CPU | Layers that run on the GPU |
|---|---|---|---|---|
| MobileNetV2 | 0.33 | 1.91 | 2.47 | 74 of 74 |
| MobileNetV4-Conv-M | 0.49 | 4.48 | 6.02 | 107 of 107 |
| MobileNetV4-Hybrid-M | 0.70 | 6.35 | 7.42 | 275 of 275 |
| DeiT-Tiny | 1.61 | 10.88 | 10.12 | 19 of 517 |
| DINOv2-S | 4.62 | 49.91 | 47.08 | 20 of 518 |
| Swin-T | 5.00 | 35.95 | 36.18 | 0 of 720 |
| DINOv2-L | 17.13 | 604.98 | 628.28 | 20 of 1,010 |

Latency per image (ms) in floating point with LiteRT on a Galaxy S25. On the GPU the transformers place about 20
layers and the rest falls back to the CPU.

### Quantisation

| Model | Float | int8, default range | int8, min-max range | 8-bit weights, 16-bit activations | Mixed |
|---|---|---|---|---|---|
| MobileNetV2 | 0.00 | 11.02 | **−0.10** | | |
| MobileNetV4-Conv-M | 0.00 | 11.56 | **0.04** | | |
| MobileNetV4-Hybrid-M | 0.00 | 14.12 | 3.68 | **0.02** | **0.18** |
| DeiT-Tiny | 0.00 | 10.62 | **0.12** | | |
| DINOv2-S | 0.01 | 49.74 | 65.07 | **0.03** | 63.85 |
| Swin-T | 4.39 | 16.25 | 8.48 | **0.06** | 26.57 |
| DINOv2-L | 0.05 | 59.64 | 102.80 | **0.03** | 50.15 |

Change of the mean PMAE on validation (points) when each variant runs on the NPU of the Galaxy S25, against the
float ONNX model. In bold, the quantised variants that keep the accuracy (under 0.73). The 16-bit and mixed variants
were only tried on the models that lose accuracy with int8. Swin-T loses 4.39 points in float only with 32-bit
weights on LiteRT; with 16-bit weights it loses nothing.

### What each model needs on each device

![What each model needs on each device](compatibility.png)

Latency per photo of the fastest variant that keeps the accuracy. The colour is the numeric precision the NPU
needs; grey cells run on the CPU, and a dash means that no accurate variant was measured. The last column is the
Arduino UNO Q, which runs the float ONNX model on its CPU (`demo/bench.py`).

## Outside Nutrition5k

`notebooks/unified/`, `notebooks/reference/published.ipynb`

| Model | Nutrition5k test | NutritionVerse-Real validation | OmniFood8K test |
|---|---|---|---|
| Training mean of Nutrition5k | 73.3 | 72.6 | 55.1 |
| MobileNetV2 | 22.4 | 86.4 | 61.2 |
| DINOv2-S | 19.2 | 84.2 | 67.9 |
| DINOv2-L | 17.0 | 77.9 | 64.4 |
| GPT-6 Luna, zero-shot | 42.8 | 58.4 | not run |
| CalorieK, published weights | 37.9 | 72.2 | 53.5 |

Mean PMAE (%). The three models of this work are trained on Nutrition5k only (mean of three seeds).

| Training data of DINOv2-L | Nutrition5k test | OmniFood8K test | NutritionVerse-Real validation |
|---|---|---|---|
| Nutrition5k | 17.20 | 62.6 | 78.5 |
| + OmniFood8K | 16.40 | 7.0 | 74.1 |
| + OmniFood8K + NutritionVerse-Real | 16.87 | 7.2 | 14.1 |

Mean PMAE (%), seed 0. The scores on the two external datasets are optimistic once the model has trained on them:
their held-out dishes share weighed servings with their training dishes.

## Adapting to another camera

`notebooks/federated/results.ipynb`. Every run starts from the model trained on Nutrition5k. The clients are the
three datasets as three sites, or eight simulated users who share the NutritionVerse-Real train dishes (about 80
photos each).

### Sites with hundreds or thousands of photos

| Model | Method | Trains | Nutrition5k | OmniFood8K | NutritionVerse-Real | Mean | MB per round |
|---|---|---|---|---|---|---|---|
| DINOv2-S | Start | | 19.1 | 67.0 | 83.0 | 56.4 | |
| | Pooled | whole model | 19.5 | 12.1 | 16.9 | **16.2** | |
| | Pooled | LoRA | 19.4 | 14.8 | 18.1 | 17.4 | |
| | Local | LoRA | 19.1 | 12.2 | 18.3 | 16.5 | 0 |
| | Local | head | 19.2 | 23.4 | 29.5 | 24.0 | 0 |
| | FedAvg | whole model | 30.2 | 14.1 | 35.4 | 26.6 | 89.4 |
| | FedAvg | LoRA | 27.6 | 15.6 | 34.2 | 25.8 | 6.6 |
| | FedAvg, four averages per epoch | LoRA | 20.7 | 13.7 | 20.6 | 18.3 | 6.6 |
| MobileNetV2 | Start | | 22.3 | 60.6 | 85.5 | 56.1 | |
| | Pooled | whole model | 22.4 | 20.2 | 23.8 | 22.1 | |
| | Pooled | LoRA | 23.2 | 19.3 | 23.6 | 22.0 | |
| | Local | LoRA | 22.3 | 16.2 | 23.3 | **20.6** | 0 |
| | Local | head | 22.2 | 24.9 | 37.6 | 28.2 | 0 |
| | FedAvg | whole model | 40.8 | 22.7 | 51.9 | 38.5 | 24.1 |
| | FedAvg | LoRA | 34.5 | 21.6 | 49.0 | 35.0 | 7.5 |
| | FedAvg, four averages per epoch | LoRA | 24.9 | 20.0 | 30.4 | 25.1 | 7.5 |

Mean PMAE (%) of each site on its own held-out set, seed 0, last round. "Whole model" is what the common recipe
trains. In the local rows each site uses its own model; elsewhere, the global one. LoRA uses a learning rate of
3e-3, except the pooled DINOv2-S run, which uses 1e-3. MB per round is what each client sends and receives, in
32-bit floats.

### Users with about 80 photos

| Method | Trains | DINOv2-S | MobileNetV2 |
|---|---|---|---|
| Start | | 83.0 | 85.5 |
| Local, each user alone | LoRA | 51.1 (36.7 to 66.0) | 53.7 (39.9 to 67.4) |
| FedAvg | head | 43.0 | 45.7 |
| FedAvg | whole model | 26.7 | 34.5 |
| FedAvg | LoRA | 23.0 | 32.6 |
| Pooled, the photos of the eight together | LoRA | **19.0** | **22.7** |

Mean PMAE (%) on the NutritionVerse-Real validation photos, seed 0, last round. The local row gives the mean of the
eight models and, in brackets, the best and the worst user.

### The recommended recipe, three seeds

| Scenario | DINOv2-S, rank 8 | MobileNetV2, rank 32 | MobileNetV2, rank 8 |
|---|---|---|---|
| Sites (mean of the three) | 18.17 ± 0.18 | 22.74 ± 0.11 | 25.22 ± 0.22 |
| Users (NutritionVerse-Real) | 23.12 ± 0.63 | 27.99 ± 0.12 | 32.38 ± 0.32 |
| Pooled with LoRA: sites | 17.52 | 22.07 | |
| Pooled with LoRA: users | 19.73 | 22.50 | |

FedAvg of a LoRA adapter and the head, averaged four times per epoch: mean and standard deviation of the mean PMAE
(%) over three seeds, against pooled training with LoRA (mean of two seeds).

### Cost of training on the device

| Model | Trains | Laptop, per step | Arduino UNO Q, per step | Peak memory on the board |
|---|---|---|---|---|
| MobileNetV2 | head | 145 ms | 2.03 s | 572 MB |
| | LoRA and head | 469 ms | 5.95 s | 1,006 MB |
| | whole model | 399 ms | 5.30 s | 1,079 MB |
| DINOv2-S | head | 499 ms | 10.8 s | 573 MB |
| | LoRA and head | 1,152 ms | 17.0 s | 875 MB |
| | last 6 blocks and head | 1,057 ms | 19.6 s | 1,017 MB |

One training step with a batch of 8 on four threads (AdamW, median of 10 steps): on a laptop CPU
(`python -m nutrition5k federated-cost`) and on the board, where PyTorch for CPU was installed in a private folder
(`notebooks/federated/board_cost.sh`). Not measured on a phone. LoRA saves communication and storage, not on-device
compute: the backward pass crosses the same layers. With about 80 photos seen four times per epoch over 20 epochs,
the recommended recipe costs a user about 6,400 images: some 80 minutes with MobileNetV2 and 4 hours with DINOv2-S on
the board.

## Published results on Nutrition5k

| Method | Input at inference | Split | Mean PMAE |
|---|---|---|---|
| Thames et al. (2021), RGB-D | RGB-D | official overhead | 20.1 % |
| DPF-Nutrition (Han et al., 2023) | RGB | predefined 5:1 | 17.8 % |
| Zhao et al. (2024) | RGB | random 8:2 | 17.06 % |
| RDINet (Kuang et al., 2026) | RGB-D and ingredients | own 70/10/20 | 16.8 % |
| IGSMNet (Zhang et al., 2025) | RGB-D and ingredients | 5:1 | 15.0 % |
| MobileNetV2 (this work) | RGB | official overhead | 22.37 % |
| DINOv2-S (this work) | RGB | official overhead | 19.15 % |
| DINOv2-L (this work) | RGB | official overhead | 17.02 % |

As each paper reports it; the value of Thames et al. is the one quoted in Table 1 of IGSMNet. This is not a
ranking: each work uses another split, and the protocol alone moves the numbers (RDINet measures 22.7 % for
DPF-Nutrition against the 17.8 % it publishes). The only published result on the same images and split is the RGB-D
model of Thames et al., and none of these works reports latency on a device.
