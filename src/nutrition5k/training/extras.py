"""Information used only while training (2026-11-26; notes/decisions_and_concepts/training-extras.md).

None of it reaches the phone: best.pt keeps only the NutritionNet, so `export` and `edge` do not change.

- Feature distillation (``distill="features"``): a frozen teacher run (DINOv2-L) sees the same batch, and a linear
  projection of the student's pooled features is pulled towards the teacher's: β · (1 − cosine).
- Out-of-fold teacher (``distill="oof"``, plan B): the loss mixes the labels with the predictions of teachers that
  never saw the dish: (1 − α) · L1(labels) + α · L1(teacher). The teachers are ``train --fold k`` runs.
- Ingredient head: a linear layer on the pooled features predicts which frequent ingredients the dish holds
  (presence only, multi-label BCE), weight λ.
- Depth head: a 1×1 convolution on the spatial map predicts the height above the table of each cell, from the
  overhead depth sensor (masked L1 over the train mean height), weight λ.
"""

from __future__ import annotations

import csv
import hashlib
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from timm.data import resolve_model_data_config
from torch import Tensor, nn
from torch.nn import functional

from ..dataset import CROP_BOX, OVERHEAD_DIR, PILOT_SEED, TARGET_NAMES
from ..extra_info import ingredient_features, read_depth, read_ingredients
from .regression import DISTILL_WEIGHTS, DishImages, crop_plate, dihedral, load_run, record_image

# Ingredients held by at least this many training dishes get a column (128 on the full split). The pilot has 29
# training dishes, where 20 leaves none, so it uses 2: the pilot only checks that the code runs.
INGREDIENT_MIN_DISHES = {"full": 20, "pilot": 2}
TABLE_PERCENTILE = 95  # the farthest part of the crop is the table (as in extra_info.dish_volume)
MIN_VALID = 0.5  # a grid cell needs depth on at least half of its pixels, otherwise it is masked


class AugmentedDishImages(DishImages):
    """``DishImages`` for training with extras: it draws the D4 variant itself and also returns it, with the index
    of the dish, so per-dish targets can be looked up and the height grid turned like the image.

    The variant is drawn with ``random.choice`` at the same point as ``RandomDihedral``, so the augmentation is the
    same as without extras. ``transform`` is the backbone's own resize and normalisation only.
    """

    def __init__(self, records, transform, scale, variants: tuple[int, ...]) -> None:
        super().__init__(records, transform, scale)
        self.variants = variants

    def __getitem__(self, index: int):
        record = self.records[index]
        variant = random.choice(self.variants)
        image = dihedral(crop_plate(record_image(record)), variant)
        return self.transform(image), torch.tensor(record.targets) / self.scale, index, variant


def dihedral_grid(grids: Tensor, variants: Tensor) -> Tensor:
    """Each grid (…, H, W) turned like ``dihedral`` turns its image: flipped left-right if ``variant >= 4``, then
    ``variant % 4`` quarter turns counter-clockwise (PIL's ROTATE_90)."""
    turned = grids.clone()
    for variant in variants.unique().tolist():
        chosen = variants == variant
        grid = grids[chosen].flip(-1) if variant >= 4 else grids[chosen]
        turned[chosen] = torch.rot90(grid, variant % 4, dims=(-2, -1))
    return turned


def height_grid(depth: np.ndarray, side: int) -> tuple[np.ndarray, np.ndarray]:
    """Mean height above the table (cm) of each cell of a ``side`` × ``side`` grid over the plate crop, and which
    cells have enough depth readings.

    ``depth`` is in metres (0: no reading), already rescaled by ``read_depth``. The table is the 95th percentile of
    the crop's depth; heights below it are clipped to 0. Pixels without depth are left out of each cell's mean.
    """
    x0, y0, crop = CROP_BOX
    depth = depth[y0:y0 + crop, x0:x0 + crop]
    valid = depth > 0
    if not valid.any():
        return np.zeros((side, side), np.float32), np.zeros((side, side), bool)
    table = np.percentile(depth[valid], TABLE_PERCENTILE)
    height = np.where(valid, (table - depth).clip(min=0) * 100, 0)
    block = crop // side
    cells = (side, block, side, block)
    total = height.reshape(cells).sum(axis=(1, 3))
    count = valid.reshape(cells).sum(axis=(1, 3))
    enough = count >= MIN_VALID * block * block
    return np.where(enough, total / np.maximum(count, 1), 0).astype(np.float32), enough


def height_grids(root: Path, side: int) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """``height_grid`` of every overhead dish with a depth image, cached in ``root/derived/heights_<side>.npz``."""
    cache = root / "derived" / f"heights_{side}.npz"
    if not cache.is_file():
        ids, grids, masks = [], [], []
        for folder in sorted((root / OVERHEAD_DIR).iterdir()):
            if (folder / "depth_raw.png").is_file():
                grid, mask = height_grid(read_depth(folder / "depth_raw.png")[0], side)
                ids.append(folder.name)
                grids.append(grid)
                masks.append(mask)
        cache.parent.mkdir(parents=True, exist_ok=True)
        partial = cache.with_suffix(f".{os.getpid()}.npz")  # two queues may build it at once
        np.savez_compressed(partial, ids=np.array(ids), grids=np.stack(grids), masks=np.stack(masks))
        os.replace(partial, cache)
    stored = np.load(cache)
    return {dish: (grid, mask) for dish, grid, mask in zip(stored["ids"], stored["grids"], stored["masks"])}


def fold_split(records, folds: int, fold: int, groups) -> tuple[tuple, tuple]:
    """Training records without fold ``fold`` of ``folds``, and that fold. Whole scan groups go to one fold, in
    sha256 order of the group id (like ``split_validation``), so no plate has scans on both sides."""
    members: dict[str, list] = {}
    for record in records:
        members.setdefault(groups.get(record.dish_id, record.dish_id), []).append(record.dish_id)
    ranked = sorted(members, key=lambda group: hashlib.sha256(f"{PILOT_SEED}:fold:{group}".encode()).digest())
    held = {dish for position, group in enumerate(ranked) if position % folds == fold for dish in members[group]}
    return (tuple(record for record in records if record.dish_id not in held),
            tuple(record for record in records if record.dish_id in held))


def collect_out_of_fold(runs: list[Path], output: Path) -> Path:
    """Join the held-out predictions of the ``train --fold k`` runs into one CSV, one row per training dish."""
    tables = [pd.read_csv(run / "predictions_heldout.csv", index_col="dish_id") for run in runs]
    joined = pd.concat(tables)
    if joined.index.duplicated().any():
        raise ValueError("a dish is held out by more than one fold")
    output.parent.mkdir(parents=True, exist_ok=True)
    joined.to_csv(output)
    return output


class Extras:
    """The extra losses of one run and the layers they train. The layers are dropped after training."""

    def __init__(self, config, dataset, train, model, scale, device) -> None:
        self.config = config
        self.layers = nn.ModuleDict()
        self.teacher = None
        self.summary: dict = {}
        ids = [record.dish_id for record in train]
        scale = torch.tensor(scale)
        if config.distill == "features":
            self.teacher, teacher_config = load_run(Path(config.teacher))
            _same_input(model, self.teacher)
            self.teacher.to(device).requires_grad_(False)
            self.layers["projection"] = nn.Linear(model.feature_size, self.teacher.feature_size)
            self.summary["teacher"] = {"run": config.teacher, "features": self.teacher.feature_size,
                                       "backbone": teacher_config["backbone"]}
        if config.distill == "oof":
            table = pd.read_csv(config.teacher, index_col="dish_id")
            missing = sorted(set(ids) - set(table.index))
            if missing:
                raise ValueError(f"{len(missing)} training dishes have no out-of-fold prediction, e.g. {missing[0]}")
            self.oof = torch.tensor(table.loc[ids, list(TARGET_NAMES)].to_numpy(), dtype=torch.float32) / scale
            self.oof = self.oof.to(device)
            self.summary["teacher"] = {"out_of_fold": config.teacher}
        if config.ingredient_weight:
            presence = ingredient_features(read_ingredients(dataset.root), ids, ids,
                                           INGREDIENT_MIN_DISHES[dataset.mode])["presence"]
            if presence.shape[1] == 0:
                raise ValueError("no ingredient is frequent enough for the ingredient head")
            self.ingredients = torch.tensor(presence.loc[ids].to_numpy(), dtype=torch.float32, device=device)
            self.layers["ingredients"] = nn.Linear(model.feature_size, presence.shape[1])
            self.summary["ingredients"] = list(presence.columns)
        if config.depth_weight:
            with torch.no_grad():
                size = config.image_size
                _, _, spatial = model.forward_parts(torch.zeros(1, 3, size, size, device=device))
            channels, side = spatial.shape[1], spatial.shape[-1]
            grids = height_grids(dataset.root, side)
            empty = (np.zeros((side, side), np.float32), np.zeros((side, side), bool))
            heights = np.stack([grids.get(dish, empty)[0] for dish in ids])
            masks = np.stack([grids.get(dish, empty)[1] for dish in ids])
            self.height_scale = float(heights[masks].mean())  # cm; the target is divided by it, like the labels
            self.heights = torch.tensor(heights / self.height_scale, device=device)
            self.height_masks = torch.tensor(masks, dtype=torch.float32, device=device)
            self.layers["depth"] = nn.Conv2d(channels, 1, kernel_size=1)
            self.summary["depth"] = {"grid": side, "mean_height_cm": self.height_scale,
                                     "dishes_without_depth": int(sum(dish not in grids for dish in ids))}
        self.layers.to(device)
        self._totals: dict[str, float] = {}
        self._count = 0

    def loss(self, model, images: Tensor, targets: Tensor, index: Tensor, variant: Tensor) -> tuple[Tensor, Tensor]:
        """The total loss to minimise, and the plain L1 on the labels (logged as ``train_loss``)."""
        config = self.config
        outputs, pooled, spatial = model.forward_parts(images)
        main = functional.l1_loss(outputs, targets)
        terms = {}
        total = main
        if config.distill == "oof":
            alpha = config.distill_strength
            terms["oof"] = functional.l1_loss(outputs, self.oof[index])
            total = (1 - alpha) * main + alpha * terms["oof"]
        if config.distill == "features":
            with torch.no_grad():
                teacher = self.teacher.features(images)
            student = self.layers["projection"](pooled)
            terms["features"] = (1 - functional.cosine_similarity(student, teacher, dim=1)).mean()
            total = total + config.distill_strength * terms["features"]
        if config.ingredient_weight:
            logits = self.layers["ingredients"](pooled)
            terms["ingredients"] = functional.binary_cross_entropy_with_logits(logits, self.ingredients[index])
            total = total + config.ingredient_weight * terms["ingredients"]
        if config.depth_weight:
            target = dihedral_grid(self.heights[index], variant)
            mask = dihedral_grid(self.height_masks[index], variant)
            predicted = self.layers["depth"](spatial)[:, 0]
            terms["depth"] = ((predicted - target).abs() * mask).sum() / mask.sum().clamp(min=1)
            total = total + config.depth_weight * terms["depth"]
        for name, value in terms.items():
            self._totals[name] = self._totals.get(name, 0.0) + value.item() * len(images)
        self._count += len(images)
        return total, main

    def end_epoch(self, path: Path, epoch: int) -> None:
        """Append the epoch's mean of each extra loss to ``extras_history.csv`` and start again."""
        new = not path.is_file()
        with path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            if new:
                writer.writerow(("epoch", *self._totals))
            writer.writerow((epoch, *(total / self._count for total in self._totals.values())))
        self._totals, self._count = {}, 0


def _same_input(student, teacher) -> None:
    """The teacher reads the student's batch, so both must expect the same normalisation and resize."""
    keys = ("mean", "std", "interpolation")
    first, second = resolve_model_data_config(student.backbone), resolve_model_data_config(teacher.backbone)
    if any(first[key] != second[key] for key in keys):
        raise ValueError(f"teacher and student normalise differently: {[first[k] for k in keys]} vs "
                         f"{[second[k] for k in keys]}")
