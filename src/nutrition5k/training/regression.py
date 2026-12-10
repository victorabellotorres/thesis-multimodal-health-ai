"""Training of a ``NutritionNet`` with the project's protocol; every family and experiment goes through here.

``run_training`` trains one configuration (``TrainConfig``), keeps the epoch with the best validation mean
PMAE, evaluates it on test and writes the run folder: configuration and environment, history, weights,
predictions and metrics. ``run_seeds`` repeats it over ``SEEDS`` and summarises them; ``load_run`` and
``predict_image`` read a finished run back.
"""

from __future__ import annotations

import copy
import csv
import json
import os
import random
import subprocess
import time
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from pathlib import Path

import timm
import torch
from PIL import Image
from timm.data import create_transform, resolve_model_data_config
from torch.utils.data import DataLoader
from torchvision.transforms import Compose

from ..dataset import CROP_BOX, TARGET_NAMES, Dataset, DishRecord, TargetValues, split_validation
from ..evaluation import evaluate_predictions, summarize_seeds, write_json, write_predictions
from ..models import AverageBaseline
from ..models.nutrition_net import BACKBONES, HEAD_WIDTH, NutritionNet


# Fixed seeds for repeated runs; their spread gives the run-to-run SD.
SEEDS = (0, 1, 2)
DEFAULT_BACKBONE_LR = 1e-4
DEFAULT_WEIGHT_DECAY = 0.01  # the AdamW default of PyTorch
HISTORY_COLUMNS = (
    "epoch",
    "train_loss",
    "val_loss",
    "val_mean_pmae",
    *(f"val_{name}_pmae" for name in TARGET_NAMES),
    "seconds",
    "gpu_memory_gb",
)
# Training-only extras (training/extras.py): the default β of feature distillation and α of the out-of-fold
# teacher, fixed before any result (notes/decisions_and_concepts/training-extras.md).
DISTILL_WEIGHTS = {"features": 1.0, "oof": 0.5}
EXTRA_FIELDS = ("distill", "teacher", "distill_weight", "ingredient_weight", "depth_weight", "fold", "folds")


@dataclass(frozen=True)
class TrainConfig:
    backbone: str = "v4s"
    unfreeze: int | None = None  # None trains the whole backbone
    heads: str = "single"
    hidden: tuple[int, ...] = (512,)
    image_size: int = 224
    epochs: int = 30
    batch_size: int = 32
    num_workers: int = 4
    seed: int = 0
    head_lr: float = 1e-3
    backbone_lr: float = DEFAULT_BACKBONE_LR
    validation_fraction: float = 0.1
    head_width: int = HEAD_WIDTH  # hidden layer of each head; 0 makes the heads linear
    pooling: str | None = None  # plain ViTs only; None keeps timm's CLS token
    augment: str = "flip"  # "flip": random horizontal flip; "d4": random rotation by 90° and flip
    schedule: str = "constant"  # "cosine": both learning rates decay to 0 over the epochs
    weight_decay: float = DEFAULT_WEIGHT_DECAY  # AdamW, on every parameter
    drop_path_rate: float = 0.0  # stochastic depth of the backbone
    # Training-only extras; off by default, so earlier runs keep their names and configs.
    distill: str | None = None  # "features" (frozen teacher run) or "oof" (out-of-fold predictions CSV)
    teacher: str | None = None  # the teacher run directory, or the out-of-fold CSV
    distill_weight: float | None = None  # None: DISTILL_WEIGHTS[distill]
    ingredient_weight: float = 0.0  # ingredient-presence head
    depth_weight: float = 0.0  # height-grid head
    fold: int | None = None  # train without this fold of the train split and predict it (out-of-fold teacher)
    folds: int = 5

    @property
    def distill_strength(self) -> float:
        return DISTILL_WEIGHTS[self.distill] if self.distill_weight is None else self.distill_weight

    @property
    def extra_losses(self) -> bool:
        """Whether the loss has a teacher or an auxiliary head (training/extras.py)."""
        return bool(self.distill or self.ingredient_weight or self.depth_weight)

    @property
    def uses_extras(self) -> bool:
        """Extra losses or a fold run; these runs go to outputs/training_extras/."""
        return self.extra_losses or self.fold is not None

    def base_name(self, dataset_mode: str) -> str:
        """Run name without the seed, shared by every seed of one configuration."""
        unfreeze = "all" if self.unfreeze is None else str(self.unfreeze)
        hidden = "x".join(map(str, self.hidden)) or "0"
        # Non-default values add a suffix, so the default names stay short and unchanged.
        extra = "".join(
            (
                "" if self.head_width == HEAD_WIDTH else f"-hw{self.head_width}",
                f"-{self.pooling}" if self.pooling else "",
                "" if self.augment == "flip" else f"-{self.augment}",
                "" if self.backbone_lr == DEFAULT_BACKBONE_LR else f"-blr{self.backbone_lr:g}",
                "" if self.schedule == "constant" else f"-{self.schedule}",
                "" if self.weight_decay == DEFAULT_WEIGHT_DECAY else f"-wd{self.weight_decay:g}",
                "" if not self.drop_path_rate else f"-dp{self.drop_path_rate:g}",
                self._extras_suffix(),
            )
        )
        return f"{self.backbone}-ft_{unfreeze}-{self.heads}-h{hidden}-{self.image_size}{extra}-{dataset_mode}"

    def run_name(self, dataset_mode: str) -> str:
        return f"{self.base_name(dataset_mode)}-s{self.seed}"

    def _extras_suffix(self) -> str:
        """-kdfeat, -kdoof, -ing, -depth (with the weight when it is not the default) and -fold<k>of<n>."""
        parts = []
        if self.distill:
            weight = "" if self.distill_strength == DISTILL_WEIGHTS[self.distill] else f"{self.distill_strength:g}"
            parts.append(f"-kd{'feat' if self.distill == 'features' else 'oof'}{weight}")
        for name, weight in (("ing", self.ingredient_weight), ("depth", self.depth_weight)):
            if weight:
                parts.append(f"-{name}" + ("" if weight == 1 else f"{weight:g}"))
        if self.fold is not None:
            parts.append(f"-fold{self.fold}of{self.folds}")
        return "".join(parts)


class DishImages(torch.utils.data.Dataset):
    """The overhead image of each dish, with its targets divided by the training means."""

    def __init__(self, records, transform, scale: TargetValues) -> None:
        self.records = records
        self.transform = transform
        self.scale = torch.tensor(scale)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        record = self.records[index]
        return self.transform(record_image(record)), torch.tensor(record.targets) / self.scale


def record_image(record: DishRecord) -> Image.Image:
    """The record's RGB image: one of its ``views`` at random if it has them (unified training), else ``image``."""
    return Image.open(random.choice(record.views) if record.views else record.image).convert("RGB")


def run_training(dataset: Dataset, output_root: Path, config: TrainConfig) -> Path:
    """Train, select by validation, evaluate on test, and persist every artifact."""
    name = config.run_name(dataset.mode)
    output = output_root / dataset.mode / config.backbone / name
    if (output / "evaluation.json").is_file():
        print(f"already done: {output}")
        return output
    output.mkdir(parents=True, exist_ok=True)
    random.seed(config.seed)
    torch.manual_seed(config.seed)
    device = _device()

    train, validation, test, dropped = splits(dataset, config.validation_fraction)
    held_out = ()
    if config.uses_extras:
        from . import extras  # imported here: extras builds on this module

        if config.fold is not None:
            train, held_out = extras.fold_split(train, config.folds, config.fold, dataset.groups)
    scale = AverageBaseline.fit(train).means

    model = NutritionNet(
        config.backbone,
        config.heads,
        config.hidden,
        head_width=config.head_width,
        pooling=config.pooling,
        drop_path_rate=config.drop_path_rate,
    )
    model.freeze_backbone(config.unfreeze)
    model.to(device)
    eval_transform = _transform(model, config.image_size)
    train_transform = _transform(model, config.image_size, augment=config.augment)

    extra = extras.Extras(config, dataset, train, model, scale, device) if config.extra_losses else None
    backbone_parameters = [p for p in model.backbone.parameters() if p.requires_grad]
    head_parameters = list(model.head.parameters()) + (list(extra.layers.parameters()) if extra else [])
    groups = [{"params": head_parameters, "lr": config.head_lr}]
    if backbone_parameters:
        groups.append({"params": backbone_parameters, "lr": config.backbone_lr})
    optimizer = torch.optim.AdamW(groups, weight_decay=config.weight_decay)
    scheduler = lr_scheduler(optimizer, config.schedule, config.epochs)

    run_config = {
        **asdict(config),
        "backbone_id": BACKBONES[config.backbone],
        "dataset_mode": dataset.mode,
        "crop_box": list(CROP_BOX),  # (x0, y0, side) of the overhead image, resized to image_size
        "batchnorm": "frozen",  # backbone BatchNorm statistics stay at their ImageNet values
        "drop_rate": 0.0,  # dropout is off for every backbone
        "device": str(device),
        "parameters": sum(p.numel() for p in model.parameters()),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "backbone_parameters": sum(p.numel() for p in model.backbone.parameters()),
        "trainable_backbone_parameters": sum(p.numel() for p in backbone_parameters),
        "counts": {"train": len(train), "validation": len(validation), "test": len(test),
                   **({"held_out": len(held_out)} if held_out else {})},
        "dropped_without_image": dropped,
        "excluded_dishes": sorted(dataset.excluded),  # label errors, out of train and validation
        "validation_split": "scan groups" if dataset.groups else "dishes",
        "target_scale": scale,
        "environment": {
            "gpu": torch.cuda.get_device_name() if device.type == "cuda" else None,
            "torch": torch.__version__,
            "timm": timm.__version__,
            "git_commit": _git_commit(),
            "started_at": datetime.now().isoformat(timespec="seconds"),  # latest (re)start
        },
    }
    if dataset.validation is not None:
        run_config["dataset"] = {"root": str(dataset.root), "validation": "fixed by the dataset (unified.py)"}
    if extra:
        run_config["extras"] = extra.summary
    elif not config.uses_extras:  # runs without extras keep the config.json of earlier runs
        for key in EXTRA_FIELDS:
            run_config.pop(key)
    write_json(output / "config.json", run_config)
    tracker = _wandb_run(output.name, run_config)

    images = (
        extras.AugmentedDishImages(train, _backbone_transform(model, config.image_size), scale,
                                   AUGMENT_VARIANTS[config.augment])
        if extra
        else DishImages(train, train_transform, scale)
    )
    loader = DataLoader(
        images,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=device.type == "cuda",
        drop_last=len(train) > config.batch_size,
    )
    start, best = 0, float("inf")
    # The global volume is eventually consistent: reading best.pt back right after writing it
    # can return an older version, so the best weights are also kept in memory.
    best_state = None
    if (output / "last.pt").is_file():
        state = torch.load(output / "last.pt", map_location=device)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        if "scheduler" in state:
            scheduler.load_state_dict(state["scheduler"])
        if extra:
            extra.layers.load_state_dict(state["extras"])
        start, best = state["epoch"] + 1, state["best"]
        print(f"resuming {output.name} at epoch {start}")

    for epoch in range(start, config.epochs):
        began = time.perf_counter()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        model.train()
        total, count = 0.0, 0
        for batch in loader:
            images, targets = batch[0].to(device), batch[1].to(device)
            if extra:  # the extra losses; `main` is the plain L1 on the labels, logged as train_loss
                loss, main = extra.loss(model, images, targets, batch[2].to(device), batch[3].to(device))
            else:
                loss = main = torch.nn.functional.l1_loss(model(images), targets)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += main.item() * len(images)
            count += len(images)
        scheduler.step()
        if extra:
            extra.end_epoch(output / "extras_history.csv", epoch)

        predictions = _predict(model, validation, eval_transform, scale, config, device)
        evaluation = evaluate_predictions(validation, predictions)
        val_pmae = evaluation["mean_pmae"]
        target_pmaes = [evaluation["metrics"][name]["pmae"] for name in TARGET_NAMES]
        seconds = time.perf_counter() - began
        memory = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else None
        row = (
            epoch,
            total / count,
            _scaled_l1(validation, predictions, scale),
            val_pmae,
            *target_pmaes,
            seconds,
            memory,
        )
        _append_history(output / "history.csv", row)
        if tracker:
            tracker.log({k: v for k, v in zip(HISTORY_COLUMNS, row) if v is not None}, step=epoch)
        print(f"epoch {epoch}: train loss {total / count:.4f}, val mean PMAE {val_pmae:.2f}%")
        if val_pmae < best:
            best = val_pmae
            best_state = copy.deepcopy(model.state_dict())
            torch.save(best_state, output / "best.pt")
        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "epoch": epoch,
                "best": best,
                **({"extras": extra.layers.state_dict()} if extra else {}),
            },
            output / "last.pt",
        )

    # best.pt is read only when no epoch improved after a resume.
    if best_state is None:
        best_state = torch.load(output / "best.pt", map_location=device)
    model.load_state_dict(best_state)
    for name, records in (("_val", validation), ("", test)):
        predictions = _predict(model, records, eval_transform, scale, config, device)
        write_predictions(output / f"predictions{name}.csv", predictions)
        evaluation = evaluate_predictions(records, predictions)
        write_json(output / f"evaluation{name}.json", evaluation)
        if tracker:
            split = "val" if name else "test"
            tracker.summary[f"{split}_mean_pmae"] = evaluation["mean_pmae"]
            for target in TARGET_NAMES:
                tracker.summary[f"{split}_{target}_pmae"] = evaluation["metrics"][target]["pmae"]
    if dataset.excluded:
        # The official test again, without the excluded dishes; reported, never used to choose.
        clean = tuple(record for record in test if record.dish_id not in dataset.excluded)
        write_json(
            output / "evaluation_clean.json",
            evaluate_predictions(clean, {record.dish_id: predictions[record.dish_id] for record in clean}),
        )
    if held_out:  # the out-of-fold teacher's predictions on the dishes this fold never saw
        write_predictions(output / "predictions_heldout.csv",
                          _predict(model, held_out, eval_transform, scale, config, device))
    if tracker:
        tracker.finish()
    return output


def load_run(run: Path) -> tuple[NutritionNet, dict]:
    """A run's model with its best checkpoint, on the CPU in evaluation mode, and its ``config.json``."""
    config = json.loads((run / "config.json").read_text())
    model = NutritionNet(
        config["backbone"],
        config["heads"],
        tuple(config["hidden"]),
        pretrained=False,
        head_width=config.get("head_width", HEAD_WIDTH),
        pooling=config.get("pooling"),
    )
    model.load_state_dict(torch.load(run / "best.pt", map_location="cpu"))
    return model.eval(), config


@torch.no_grad()
def predict_image(run: Path, image: Path) -> TargetValues:
    """Predict one dish from its overhead image with a run's best checkpoint."""
    model, config = load_run(run)
    transform = _transform(model, config["image_size"])
    output = model(transform(Image.open(image).convert("RGB")).unsqueeze(0))[0]
    return tuple((output * torch.tensor(config["target_scale"])).tolist())


def run_seeds(dataset: Dataset, output_root: Path, config: TrainConfig) -> Path:
    """Run one configuration with every fixed seed and write mean ± SD across them."""
    runs = [run_training(dataset, output_root, replace(config, seed=seed)) for seed in SEEDS]
    name = config.base_name(dataset.mode)
    output = output_root / dataset.mode / "seeds" / f"{name}.json"
    write_json(
        output,
        {
            "seeds": list(SEEDS),
            "runs": [run.name for run in runs],
            **{
                split: summarize_seeds(
                    [json.loads((run / f"evaluation{suffix}.json").read_text()) for run in runs]
                )
                for split, suffix in (("validation", "_val"), ("test", ""), ("test_clean", "_clean"))
                if (runs[0] / f"evaluation{suffix}.json").is_file()
            },
        },
    )
    return output


@torch.no_grad()
def _predict(
    model, records: tuple[DishRecord, ...], transform, scale, config: TrainConfig, device
) -> dict[str, TargetValues]:
    """One prediction per dish, from its overhead image, in target units."""
    model.eval()
    loader = DataLoader(
        DishImages(records, transform, scale),
        batch_size=config.batch_size * 2,
        num_workers=config.num_workers,
    )
    outputs = torch.cat([model(images.to(device)).cpu() for images, _ in loader])
    outputs = outputs * torch.tensor(scale)
    return {record.dish_id: tuple(row.tolist()) for record, row in zip(records, outputs)}


def splits(dataset: Dataset, validation_fraction: float):
    """Train, validation and test records with an image, and how many each split lost without one."""
    if dataset.validation is not None:  # fixed by the dataset (unified.py)
        train, validation = dataset.train, dataset.validation
    else:
        train, validation = split_validation(dataset.train, validation_fraction, dataset.groups)
    records = {"train": train, "validation": validation, "test": dataset.test}
    dropped = {split: sum(not record.image for record in rows) for split, rows in records.items()}
    kept = (tuple(record for record in rows if record.image) for rows in records.values())
    return (*kept, dropped)


def lr_scheduler(optimizer: torch.optim.Optimizer, schedule: str, epochs: int):
    """Per-epoch schedule: "constant", or "cosine" from each group's initial lr to 0 after the last epoch."""
    if schedule == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lambda epoch: 1.0)


def dihedral(image: Image.Image, variant: int) -> Image.Image:
    """One of the 8 symmetries of the square crop: ``variant % 4`` quarter turns, flipped if ``>= 4``.

    A top-down plate stays a valid image under all of them, and the portion size does not change.
    """
    if variant >= 4:
        image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    turns = (None, Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_180, Image.Transpose.ROTATE_270)
    return image.transpose(turns[variant % 4]) if variant % 4 else image


# Variants each augmentation draws from: identity and horizontal flip, or all 8 symmetries.
AUGMENT_VARIANTS = {"flip": (0, 4), "d4": tuple(range(8))}


class RandomDihedral:
    """Apply one of ``variants`` at random (a class, not a lambda, so DataLoader workers can pickle it)."""

    def __init__(self, variants: tuple[int, ...]) -> None:
        self.variants = variants

    def __call__(self, image: Image.Image) -> Image.Image:
        return dihedral(image, random.choice(self.variants))


def crop_plate(image: Image.Image) -> Image.Image:
    """The fixed square of the overhead image that holds the plate (``CROP_BOX``).

    A square image is taken as already cropped: the unified dataset stores its crops (unified.py). Nutrition5k
    frames are 640×480, so they are always cropped.
    """
    if image.width == image.height:
        return image
    x0, y0, side = CROP_BOX
    return image.crop((x0, y0, x0 + side, y0 + side))


def _transform(model: NutritionNet, image_size: int, augment: str | None = None):
    """Crop the plate, then the backbone's own resize and normalisation at ``image_size``.

    Training (``augment`` set) applies a random variant from ``AUGMENT_VARIANTS`` after the crop,
    so the plate stays inside it.
    """
    steps = [crop_plate]
    if augment:
        steps.append(RandomDihedral(AUGMENT_VARIANTS[augment]))
    return Compose([*steps, _backbone_transform(model, image_size)])


def _backbone_transform(model: NutritionNet, image_size: int):
    """The backbone's own resize and normalisation of the square plate crop at ``image_size``."""
    data_config = resolve_model_data_config(model.backbone)
    data_config["input_size"] = (3, image_size, image_size)
    data_config["crop_pct"] = 1.0  # resize the whole square, without a second centre crop
    return create_transform(**data_config)


def _scaled_l1(records, predictions, scale) -> float:
    """The training loss on dish-level predictions: mean |error| / training mean."""
    errors = [
        abs(estimate - truth) / mean
        for record in records
        for estimate, truth, mean in zip(predictions[record.dish_id], record.targets, scale)
    ]
    return sum(errors) / len(errors)


def _append_history(path: Path, row: tuple) -> None:
    new = not path.is_file()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        if new:
            writer.writerow(HISTORY_COLUMNS)
        writer.writerow(row)


def _git_commit() -> str | None:
    try:
        result = subprocess.run(
            ("git", "rev-parse", "HEAD"), capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()


def _wandb_run(name: str, config: dict):
    """Mirror the run to Weights & Biases only when WANDB_API_KEY is set.

    The run name doubles as the W&B id, so a resumed run continues the same
    curves. Local files remain the record of the results.
    """
    if not os.environ.get("WANDB_API_KEY"):
        return None
    import wandb

    return wandb.init(project="nutrition5k", name=name, id=name, resume="allow", config=config)


def _device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
