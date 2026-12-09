"""Published Nutrition5k models, run as released on the project's photos: CalorieK and CalorieCLIP.

Both fine-tune an image encoder to regress nutrition from one RGB photo, the same strategy as the trained models here,
and both are released on Hugging Face under the MIT licence (model cards read 2026-12-04):

- CalorieK (Alkharji, 2026, ``Dralkh/CalorieK``): SigLIP2-base vision tower and an MLP head, the five targets.
  Trained on side-angle video frames of official Nutrition5k *train* dishes only, so the overhead test dishes are
  unseen (from another camera).
- CalorieCLIP (Haplo LLC, 2024, ``jc-builds/CalorieCLIP``): OpenAI CLIP ViT-B/32 and an MLP head, calories only.
  Trained on 5,006 Nutrition5k images and a Food-101 subset (11,053 train / 1,951 validation), without saying which
  dishes, so the Nutrition5k test dishes may have been in its training. Only the external sets are clean for it.

Each model sees the plate crop of the VLMs (``vlm.plate_crop``) through its own preprocessing. The weights are pinned
to a commit and read with ``torch.load(weights_only=True)``: tensors and numbers only, no pickled code.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from .dataset import TARGET_NAMES, Dataset, split_validation
from .evaluation import evaluate_predictions, write_json, write_predictions
from .models.average import AverageBaseline
from .vlm import plate_crop, split_records

# name → (Hugging Face repo, commit, checkpoint file)
MODELS = {
    "caloriek": ("Dralkh/CalorieK", "9049a8f95e55334bcbecbc0de82d04cb21668a39", "caloriek.pt"),
    "calorieclip": ("jc-builds/CalorieCLIP", "26b9bd644f65323fcddb68a86a2c0c5505c4bc81", "calorie_clip.pt"),
}


def load(name: str):
    """A function from a list of PIL images to an array (images × TARGET_NAMES); NaN where the model has no output."""
    import torch
    from huggingface_hub import hf_hub_download
    from torch import nn

    repo, commit, filename = MODELS[name]
    path = hf_hub_download(repo, filename, revision=commit)
    torch.set_grad_enabled(False)
    if name == "caloriek":
        from transformers import AutoImageProcessor, SiglipVisionConfig, SiglipVisionModel

        state = torch.load(path, map_location="cpu", weights_only=True)
        base = state["training"]["model_id"]  # google/siglip2-base-patch16-224: only its config and preprocessing
        processor = AutoImageProcessor.from_pretrained(base)
        vision = SiglipVisionModel(SiglipVisionConfig.from_pretrained(base))
        vision.load_state_dict(state["vision_state"])
        head = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, 768), nn.GELU(), nn.Dropout(0.15), nn.Linear(768, 256),
                             nn.GELU(), nn.Dropout(0.1), nn.Linear(256, 5))
        head.load_state_dict({key.removeprefix("net."): value for key, value in state["head_state"].items()})
        vision.eval(), head.eval()

        def predict(images):
            features = vision(pixel_values=processor(images=images, return_tensors="pt").pixel_values).pooler_output
            kcal, mass, protein, carb, fat = nn.functional.softplus(head(features.float())).T  # the card's order
            return torch.stack([mass, kcal, fat, carb, protein], 1).numpy()

        return predict

    import open_clip

    # numpy scalars and dtypes are the only non-tensor objects in this checkpoint (checked with pickletools).
    with torch.serialization.safe_globals([np._core.multiarray.scalar, np.dtype, np.dtypes.Float32DType,
                                           np.dtypes.Float64DType]):
        state = torch.load(path, map_location="cpu", weights_only=True)
    # OpenAI's ViT-B/32 (QuickGELU, as open_clip builds it for pretrained="openai"); every weight comes from the file.
    clip, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32-quickgelu")
    clip.load_state_dict(state["clip_state"])
    head = nn.Sequential(nn.Linear(512, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(0.4), nn.Linear(512, 256),
                         nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.3), nn.Linear(256, 64), nn.ReLU(), nn.Linear(64, 1))
    head.load_state_dict({key.removeprefix("net."): value for key, value in state["regressor_state"].items()})
    clip.eval(), head.eval()

    def predict(images):
        kcal = head(clip.encode_image(torch.stack([preprocess(image) for image in images])).float())[:, 0].numpy()
        values = np.full((len(images), len(TARGET_NAMES)), np.nan)
        values[:, TARGET_NAMES.index("total_calories")] = kcal
        return values

    return predict


def run_published(name: str, dataset: Dataset, split: str, output_root: Path, batch: int = 16) -> Path:
    """Predict every photo of ``split`` (as in ``vlm.split_records``) and write predictions and evaluation like a
    trained run, with the milliseconds per photo on this machine. Targets the model does not predict get the training
    means in ``predictions.csv`` and are left out of ``evaluation.json`` (so its mean PMAE is null)."""
    output = output_root / dataset.mode / f"{name}-{split}-{dataset.mode}"
    records = split_records(dataset, split)
    predict = load(name)
    rows, seconds = [], 0.0
    for start in range(0, len(records), batch):
        images = [plate_crop(record.image) for record in records[start:start + batch]]
        began = time.perf_counter()
        rows.append(predict(images))
        seconds += time.perf_counter() - began
    values = np.concatenate(rows)
    missing = [i for i, _ in enumerate(TARGET_NAMES) if np.isnan(values[:, i]).all()]
    means = AverageBaseline.fit(split_validation(dataset.train, 0.1, dataset.groups)[0]).means
    values[:, missing] = np.array(means)[missing]
    predictions = {record.dish_id: tuple(map(float, row)) for record, row in zip(records, values)}
    write_predictions(output / "predictions.csv", predictions)
    evaluation = evaluate_predictions(records, predictions)
    if missing:
        evaluation["metrics"] = {k: v for i, (k, v) in enumerate(evaluation["metrics"].items()) if i not in missing}
        evaluation["mean_pmae"] = None
    write_json(output / "evaluation.json", evaluation)
    repo, commit, filename = MODELS[name]
    write_json(output / "config.json", {"model": name, "repo": repo, "commit": commit, "checkpoint": filename,
                                        "split": split, "photos": len(records), "batch": batch,
                                        "ms_per_photo": seconds / len(records) * 1000,
                                        "targets": [t for i, t in enumerate(TARGET_NAMES) if i not in missing]})
    return output
