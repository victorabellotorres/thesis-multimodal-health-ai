"""Federated fine-tuning of the Nutrition5k models, against local and pooled fine-tuning (notes: federated-learning.md).

Every run starts from a model trained on Nutrition5k (seed 0 of the recipe) and fine-tunes it on clients that keep
their photos:

- ``silos``: three sites with their own camera and food, one per dataset: Nutrition5k (overhead, US cafeteria),
  OmniFood8K (overhead, Chinese dishes, two cameras) and NV-Real (phone, oblique). Each is scored on its own
  held-out set: the Nutrition5k test, the OmniFood8K test and the NV-Real validation photos.
- ``users``: eight users of one phone camera, the NV-Real train dishes dealt out by dish (about 20 dishes each),
  all scored on the NV-Real validation photos (dishes none of them has).
- ``users_n5k``: the eight users plus the Nutrition5k site (the server's own data kept in the federation), to see
  whether that stops the users' model from forgetting Nutrition5k.

What is trained (``trainable``): ``head`` (the regression head on a frozen backbone), ``lora`` (low-rank adapters on
the backbone's 1×1 convolutions or linear layers, plus the head) or ``full`` (what the recipe trains: all of
MobileNetV2, the last 6 blocks of DINOv2-S). How (``method``):

- ``local``: each client alone, one model per client;
- ``central``: the clients' photos pooled on one machine (the reference that federated learning tries to reach);
- ``fedavg``: McMahan et al. (2017): each round every client trains from the global model, then the server
  averages the trained weights, weighted by the samples each client used;
- ``fedprox``: FedAvg with a proximal term μ/2·||w − w_global||² in the local loss (Li et al., 2020);
- ``fedper``: FedAvg of everything but the head, which stays on each client (Arivazhagan et al., 2019);
- ``fedbn``: FedAvg of everything but the BatchNorm scale and shift, which stay local (Li et al., 2021);
- ``ffa``: FedAvg of LoRA with the random matrix A frozen and shared, so only B is trained and averaged (Sun et al.,
  2024): averaging B alone is exact, averaging A and B separately is not;
- ``scaffold``: FedAvg with control variates against client drift (Karimireddy et al., 2020): each local gradient is
  corrected by c − c_i, the server's average gradient minus the client's. c_i is the mean raw gradient of the
  client's last round, which is SCAFFOLD's option II for SGD; here the corrected gradient goes into AdamW;
- ``fednova``: the averaged updates are each divided by the client's local steps and the sum multiplied by the mean
  number of steps (Wang et al., 2020, the plain-SGD case; here the local optimiser is AdamW): a client with many
  steps no longer pulls the average towards its own optimum;
- ``fedavgm``: server momentum over the averaged update Δ: v ← βv + Δ, w ← w + η_s·v (Hsu et al., 2019);
- ``fedadam``: Adam on the server over Δ, without bias correction (Reddi et al., 2021, Algorithm 2);
- ``dp``: user-level DP-FedAvg (McMahan et al., 2018): each client's update clipped to norm S, equal weights, and
  Gaussian noise of standard deviation z·S/n added to the mean of the n updates. S is the median of the round's
  update norms, which is not private and so optimistic: the accuracy is an upper bound for that z.

``participation`` below 1 samples that share of the clients each round (cross-device: not every phone is online).
``bits`` 8 sends every update quantised to 8 bits (symmetric, one scale per tensor), up and down.
After training, a model with one global model is also scored at ``WISE_ALPHAS``: the starting weights plus α times
what training changed (WiSE-FT, Wortsman et al., 2022). With LoRA that is W + α·B·A, the trained adapter scaled
down, so α trades what the clients gained against what Nutrition5k lost.

A round is one pass of each client over its share of one epoch of the pooled mix: its photos once, NV-Real's 4
times (``NVREAL_REPEAT``, as in the unified training). So ``central`` with R rounds sees the same samples as
``fedavg`` with R rounds; they differ only in where the steps happen and in the averaging. Clients keep their AdamW
state across rounds (cross-silo clients are stateful). The learning rate follows the recipe's cosine over rounds.

Images come from a cache (``build_cache``): the plate crop resized to 224 px by the backbones' own transform, as
uint8. Training applies D4 and the normalisation on the GPU. The cache gives the recipe's inputs exactly: both
models share the transform, and D4 commutes with resizing a square.
"""

from __future__ import annotations

import copy
import csv
import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .dataset import TARGET_NAMES, DishRecord
from .evaluation import evaluate_predictions, write_json, write_predictions
from .unified import NVREAL_REPEAT, UNIFIED_ROOT, _manifest, _nvreal_split

# The Nutrition5k models every run starts from: seed 0 of the recipe (DINOv2-S without distillation: a 300 M
# teacher on every client is not realistic).
BASE_RUNS = {
    "v2": "outputs/mobilenet/full/v2/v2-ft_all-single-h512-224-d4-cosine-full-s0",
    "dinov2_s": "outputs/plain_vit/full/dinov2_s/dinov2_s-ft_6-single-h512-224-cls+mean-d4-cosine-full-s0",
}
RECIPE_UNFREEZE = {"v2": None, "dinov2_s": 6}
HEAD_LR, BACKBONE_LR, WEIGHT_DECAY, BATCH = 1e-3, 1e-4, 0.01, 32  # the recipe
LORA_RANK = 8  # Hugging Face PEFT's default (LoraConfig); alpha = rank, so the scale is 1 as PEFT's 8/8
FEDPROX_MU = 0.01  # one of the values of Li et al. (2020), not tuned
USERS = 8
SERVER_MOMENTUM = 0.9  # FedAvgM's β: one of the values of Hsu et al. (2019), not tuned
ADAM_BETAS, ADAM_TAU = (0.9, 0.99), 1e-3  # FedAdam: Adam's usual β1, a β2 and τ chosen here, not tuned
WISE_ALPHAS = (0.25, 0.5, 0.75)
METHODS = ("local", "central", "fedavg", "fedprox", "fedper", "fedbn", "ffa", "scaffold", "fednova", "fedavgm",
           "fedadam", "dp")
SCENARIOS = ("silos", "users", "users_n5k")
TRAINABLE = ("head", "lora", "full")
SILOS = ("nutrition5k", "omni", "nvreal")
# Cache sets: name → (manifest source, split). Omni train keeps both cameras; every other set has one image.
CACHE_SETS = {
    "nutrition5k_train": ("nutrition5k", "train"),
    "nutrition5k_test": ("nutrition5k", "test"),
    "omni_train": ("omni", "train"),
    "omni_validation": ("omni", "validation"),
    "omni_test": ("omni", "test"),
    "nvreal_train": ("nvreal", "train"),
    "nvreal_validation": ("nvreal", "validation"),
}
EVAL_SETS = ("nutrition5k_test", "omni_test", "nvreal_validation")
OWN_SET = {"nutrition5k": "nutrition5k_test", "omni": "omni_test", "nvreal": "nvreal_validation"}
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


# --- data ---------------------------------------------------------------------------------------------------------


def cache_records(root: Path = UNIFIED_ROOT) -> dict[str, tuple[DishRecord, ...]]:
    """The records of every cache set, in manifest order (NV-Real split by its own dish split)."""
    root = root.expanduser().resolve()
    rows = _manifest(root)
    nvreal = _nvreal_split(root)
    sets = {}
    for name, (source, split) in CACHE_SETS.items():
        if source == "nvreal":
            sets[name] = tuple(r for r, row in rows if row["source"] == source and nvreal[r.dish_id] == split)
        else:
            sets[name] = tuple(r for r, row in rows if row["source"] == source and row["split"] == split)
    return sets


def build_cache(output: Path, root: Path = UNIFIED_ROOT, limit: int | None = None, workers: int = 8) -> Path:
    """Write ``images.npy`` (uint8, N×3×224×224) and ``index.json`` (set → dish ids, targets and image rows).

    Each image is the plate crop through the backbones' own resize (``_backbone_transform`` without its
    normalisation), so ``x / 255`` is exactly what ``ToTensor`` gives. ``limit`` keeps the first images of each set
    (the laptop pilot)."""
    from concurrent.futures import ProcessPoolExecutor

    sets = cache_records(root)
    paths, index = [], {}
    for name, records in sets.items():
        records = records[:limit] if limit else records
        entries = []
        for record in records:
            views = record.views if name == "omni_train" and record.views else (record.image,)
            rows = list(range(len(paths), len(paths) + len(views)))
            paths += [str(view) for view in views]
            entries.append({"id": record.dish_id, "targets": list(record.targets), "rows": rows,
                            "group": _group(record)})
        index[name] = entries
    output.mkdir(parents=True, exist_ok=True)
    images = np.lib.format.open_memmap(output / "images.npy", mode="w+", dtype=np.uint8,
                                       shape=(len(paths), 3, 224, 224))
    with ProcessPoolExecutor(workers) as pool:
        for row, array in enumerate(pool.map(_cached_image, paths, chunksize=32)):
            images[row] = array
    images.flush()
    write_json(output / "index.json", index)
    return output


_GROUPS: dict[str, str] = {}


def _group(record: DishRecord) -> str:
    """The dish of an NV-Real photo (its manifest group), used to deal dishes out to users."""
    if not _GROUPS:
        _GROUPS.update({r.dish_id: row["group"] for r, row in _manifest(UNIFIED_ROOT.expanduser().resolve())})
    return _GROUPS.get(record.dish_id, record.dish_id)


def _cached_image(path: str) -> np.ndarray:
    from PIL import Image

    from .training.regression import crop_plate

    with Image.open(path) as image:
        crop = crop_plate(image.convert("RGB"))
    # torchvision's Resize(224, bicubic) of a square, as in the backbones' transform (both share it).
    resized = crop.resize((224, 224), Image.Resampling.BICUBIC)
    return np.asarray(resized, dtype=np.uint8).transpose(2, 0, 1).copy()


@dataclass
class Part:
    """Photos of one client or one evaluation set: image rows (N×2, two views or the same row twice) and targets."""

    ids: list[str]
    rows: torch.Tensor
    targets: torch.Tensor  # in target units
    groups: list[str]

    def subset(self, keep: list[int]) -> "Part":
        return Part([self.ids[i] for i in keep], self.rows[keep], self.targets[keep], [self.groups[i] for i in keep])


def load_cache(folder: Path, device) -> tuple[torch.Tensor, dict[str, Part]]:
    """The cached images on ``device`` (uint8) and every set as a ``Part``."""
    images = torch.from_numpy(np.load(folder / "images.npy")).to(device)
    index = json.loads((folder / "index.json").read_text())
    parts = {}
    for name, entries in index.items():
        rows = torch.tensor([(e["rows"] * 2)[:2] for e in entries], dtype=torch.long)
        parts[name] = Part([e["id"] for e in entries], rows, torch.tensor([e["targets"] for e in entries]),
                           [e["group"] for e in entries])
    return images, parts


def users(part: Part, count: int = USERS) -> list[Part]:
    """Deal the dishes of ``part`` out to ``count`` users, in the sha256 order of the dish (all its photos together)."""
    dishes = sorted(set(part.groups), key=lambda g: hashlib.sha256(g.encode()).hexdigest())
    owner = {dish: i % count for i, dish in enumerate(dishes)}
    return [part.subset([i for i, g in enumerate(part.groups) if owner[g] == user]) for user in range(count)]


def batch_images(images: torch.Tensor, rows: torch.Tensor, train: bool) -> torch.Tensor:
    """Normalised float images of ``rows``: in training, one view at random and one of the 8 D4 symmetries."""
    if train:
        rows = rows[torch.arange(len(rows)), torch.randint(0, 2, (len(rows),))]
    else:
        rows = rows[:, 0]
    x = images[rows.to(images.device)].float() / 255
    if train:
        flip = torch.rand(len(x), device=x.device) < 0.5
        x = torch.where(flip.view(-1, 1, 1, 1), x.flip(3), x)
        turns = torch.randint(0, 4, (len(x),), device=x.device)
        for k in (1, 2, 3):  # the same rotations as one image at a time, without a GPU sync per image
            x[turns == k] = torch.rot90(x[turns == k], k, (2, 3))
    return (x - MEAN.to(x.device)) / STD.to(x.device)


# --- LoRA ---------------------------------------------------------------------------------------------------------


class LoRA(nn.Module):
    """A frozen Linear or 1×1 Conv2d plus (alpha / rank)·B·A, with A random and B zero (Hu et al., 2021).

    A starts like ``nn.Linear``'s weight (Kaiming uniform, as LoRA's reference code), so the wrapped model starts
    equal to the base model."""

    def __init__(self, base: nn.Module, rank: int = LORA_RANK, alpha: float = LORA_RANK) -> None:
        super().__init__()
        self.base = base.requires_grad_(False)
        self.conv = isinstance(base, nn.Conv2d)
        if self.conv and (base.kernel_size != (1, 1) or base.groups != 1 or base.stride != (1, 1)):
            raise ValueError("LoRA wraps 1×1 convolutions with stride 1 and no groups only")
        fan_in, fan_out = (base.in_channels, base.out_channels) if self.conv else (base.in_features, base.out_features)
        self.lora_a = nn.Parameter(torch.empty(rank, fan_in))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        self.lora_b = nn.Parameter(torch.zeros(fan_out, rank))
        self.scale = alpha / rank

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.conv:
            delta = F.conv2d(F.conv2d(x, self.lora_a[:, :, None, None]), self.lora_b[:, :, None, None])
        else:
            delta = F.linear(F.linear(x, self.lora_a), self.lora_b)
        return self.base(x) + self.scale * delta

    def merged(self) -> nn.Module:
        """The base layer with B·A folded into its weight: the same cost as the base model on a device."""
        layer = copy.deepcopy(self.base)
        delta = self.scale * (self.lora_b @ self.lora_a)
        layer.weight.data += delta.view_as(layer.weight) if self.conv else delta
        return layer


def add_lora(model: nn.Module, rank: int = LORA_RANK, alpha: float = LORA_RANK, last_blocks: int | None = None) -> int:
    """Wrap the backbone's 1×1 convolutions (CNN) or the linear layers of its blocks (ViT), only in the last
    ``last_blocks`` transformer blocks if given; returns how many layers."""
    first = len(model.backbone.blocks) - last_blocks if last_blocks and hasattr(model.backbone, "blocks") else 0

    def wanted(name: str, module: nn.Module) -> bool:
        if isinstance(module, nn.Conv2d):
            return module.kernel_size == (1, 1) and module.groups == 1
        return isinstance(module, nn.Linear) and name.startswith("blocks.") and int(name.split(".")[1]) >= first

    targets = [(name, module) for name, module in model.backbone.named_modules() if wanted(name, module)]
    for name, module in targets:
        parent_name, _, child = name.rpartition(".")
        parent = model.backbone.get_submodule(parent_name) if parent_name else model.backbone
        setattr(parent, child, LoRA(module, rank, alpha))
    return len(targets)


def merge_lora(model: nn.Module) -> nn.Module:
    """A copy of ``model`` with every LoRA folded into its base layer."""
    model = copy.deepcopy(model)
    for name, module in list(model.named_modules()):
        if isinstance(module, LoRA):
            parent_name, _, child = name.rpartition(".")
            setattr(model.get_submodule(parent_name) if parent_name else model, child, module.merged())
    return model


# --- training -----------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class FedConfig:
    scenario: str = "silos"  # silos, users or users_n5k
    model: str = "v2"  # v2 or dinov2_s
    method: str = "fedavg"
    trainable: str = "lora"
    rounds: int = 20
    seed: int = 0
    lora_lr: float = 1e-3
    personal_rounds: int = 2  # FedAvg + fine-tuning: local rounds on each client after the last round
    eval_every: int = 5
    clients: tuple[str, ...] = ()  # local runs of a few clients only (the lr check: omni)
    validation: bool = False  # also score omni_validation (the lr check)
    local_fraction: float = 1.0  # share of a client's round trained per round: 0.25 with 4x the rounds averages 4x as often
    rank: int = LORA_RANK
    participation: float = 1.0  # share of the clients that train in each round (federated methods)
    server_lr: float = 1.0  # η_s of fedavgm and fedadam
    noise: float = 0.0  # dp: the noise multiplier z (0: clipping only)
    bits: int = 32  # 8: updates quantised to 8 bits both ways

    def name(self) -> str:
        lr = "" if self.trainable != "lora" or self.lora_lr == 1e-3 else f"-lr{self.lora_lr:g}"
        rank = "" if self.trainable != "lora" or self.rank == LORA_RANK else f"-rk{self.rank}"
        only = "" if not self.clients else "-only_" + "_".join(self.clients)
        local = "" if self.local_fraction == 1 else f"-e{self.local_fraction:g}"
        part = "" if self.participation == 1 else f"-p{self.participation:g}"
        server = f"-slr{self.server_lr:g}" if self.method in ("fedavgm", "fedadam") else ""
        noise = f"-z{self.noise:g}" if self.method == "dp" else ""
        bits = "" if self.bits == 32 else f"-q{self.bits}"
        return (f"{self.method}-{self.trainable}{lr}{rank}{only}{local}{part}{server}{noise}{bits}"
                f"-r{self.rounds}-s{self.seed}")


def build_model(config: FedConfig, device) -> nn.Module:
    """The Nutrition5k model of ``config.model`` with what ``config.trainable`` trains set to require gradients."""
    from .training.regression import load_run

    model, _ = load_run(Path(BASE_RUNS[config.model]))
    model.requires_grad_(False)
    if config.trainable == "full":
        model.requires_grad_(True)
        model.freeze_backbone(RECIPE_UNFREEZE[config.model])
    elif config.trainable == "lora":
        # In the blocks the recipe fine-tunes (all of MobileNetV2, the last 6 of DINOv2-S): LoRA and full then adapt
        # the same layers and differ only in the rank of the update, and the backward pass stops at the same block.
        add_lora(model, config.rank, config.rank, last_blocks=RECIPE_UNFREEZE[config.model])
        if config.method == "ffa":
            for module in model.modules():
                if isinstance(module, LoRA):
                    module.lora_a.requires_grad_(False)
    model.head.requires_grad_(True)
    return model.to(device)


def shared_names(model: nn.Module, method: str) -> list[str]:
    """The trained parameters the server averages: all of them, minus the head (FedPer) or BatchNorm (FedBN)."""
    names = [n for n, p in model.named_parameters() if p.requires_grad]
    if method == "fedper":
        names = [n for n in names if not n.startswith("head.")]
    if method == "fedbn":
        batchnorm = {f"{m}.{p}" for m, module in model.named_modules()
                     if isinstance(module, nn.modules.batchnorm._BatchNorm) for p in ("weight", "bias")}
        names = [n for n in names if n not in batchnorm]
    return names


class Client:
    """One client's photos, its share of a round and its own trained state (weights and AdamW moments)."""

    def __init__(self, name: str, part: Part, repeat: int) -> None:
        self.name, self.part, self.repeat = name, part, repeat
        self.state: dict[str, torch.Tensor] | None = None  # its trained parameters after the last round
        self.optimizer_state = None
        self.control: dict[str, torch.Tensor] = {}  # SCAFFOLD: its mean gradient in its last round
        self.steps = 0  # optimiser steps in its last round (FedNova)

    @property
    def samples(self) -> int:
        return len(self.part.ids) * self.repeat


def train_round(model, client: Client, images, scale, lr_factor: float, config: FedConfig,
                anchor: dict[str, torch.Tensor] | None = None,
                correction: dict[str, torch.Tensor] | None = None) -> float:
    """One local round: ``client.repeat`` shuffled passes over its photos; returns the mean L1 loss.

    ``anchor``: FedProx's global weights. ``correction``: SCAFFOLD's c − c_i, added to each gradient; the client's
    mean raw gradient of the round becomes its new ``control``."""
    params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    groups = [
        {"params": [p for n, p in params if n.startswith("head.")], "lr": HEAD_LR * lr_factor},
        {"params": [p for n, p in params if not n.startswith("head.")],
         "lr": (config.lora_lr if config.trainable == "lora" else BACKBONE_LR) * lr_factor},
    ]
    optimizer = torch.optim.AdamW([g for g in groups if g["params"]], weight_decay=WEIGHT_DECAY)
    if client.optimizer_state is not None:
        optimizer.load_state_dict(client.optimizer_state)
        for group, base in zip(optimizer.param_groups, [g for g in groups if g["params"]]):
            group["lr"] = base["lr"]
    order = torch.cat([torch.randperm(len(client.part.ids)) for _ in range(client.repeat)])
    if config.local_fraction < 1:  # a random part of the round's samples: more rounds, the same samples overall
        order = order[torch.randperm(len(order))[:max(BATCH, round(len(order) * config.local_fraction))]]
    targets = client.part.targets / scale
    model.train()
    total, count, steps = 0.0, 0, 0
    gradients = {n: torch.zeros_like(p) for n, p in params if n in correction} if correction else {}
    batches = range(0, len(order) - (BATCH - 1 if len(order) > BATCH else 0), BATCH)  # drop_last, as the recipe
    for start in batches:
        index = order[start:start + BATCH]
        x = batch_images(images, client.part.rows[index], train=True)
        y = targets[index].to(x.device)
        loss = F.l1_loss(model(x), y)
        total += loss.item() * len(index)
        count += len(index)
        if anchor is not None:
            loss = loss + FEDPROX_MU / 2 * sum(((p - anchor[n]) ** 2).sum() for n, p in params if n in anchor)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        for n, p in params:
            if n in gradients:
                gradients[n] += p.grad
                p.grad += correction[n]
        optimizer.step()
        steps += 1
    client.optimizer_state = optimizer.state_dict()
    client.steps = steps
    if correction:
        client.control = {n: g / max(steps, 1) for n, g in gradients.items()}
    return total / max(count, 1)


def quantize(x: torch.Tensor, bits: int) -> torch.Tensor:
    """``x`` as it arrives after being sent with ``bits`` bits: symmetric, one scale per tensor."""
    if bits >= 32:
        return x
    step = x.abs().max().clamp_min(1e-12) / (2 ** (bits - 1) - 1)
    return torch.round(x / step) * step


def server_update(config: FedConfig, deltas: list[dict], weights: list[float], chosen: list[Client],
                  server: dict) -> dict[str, torch.Tensor]:
    """The step the server adds to the global weights, from the clients' updates (trained minus global).
    ``server`` keeps FedAvgM's and FedAdam's state across rounds."""
    deltas = [{n: quantize(d, config.bits) for n, d in delta.items()} for delta in deltas]
    if config.method == "dp":  # flat clipping, equal weights; the noise goes on the mean below
        norms = [float(torch.sqrt(sum((d ** 2).sum() for d in delta.values()))) for delta in deltas]
        clip = float(np.median(norms))
        deltas = [{n: d * min(1.0, clip / norm) for n, d in delta.items()} for delta, norm in zip(deltas, norms)]
        weights = [1.0] * len(deltas)
    total = sum(weights)
    if config.method == "fednova":  # per local step, then the weighted mean number of steps
        steps = sum(w / total * c.steps for w, c in zip(weights, chosen))
        deltas = [{n: d * steps / c.steps for n, d in delta.items()} for delta, c in zip(deltas, chosen)]
    step = {n: sum(w / total * delta[n] for delta, w in zip(deltas, weights)) for n in deltas[0]}
    if config.method == "dp":
        step = {n: s + torch.randn_like(s) * config.noise * clip / len(deltas) for n, s in step.items()}
    if config.method == "fedavgm":
        server.update({n: SERVER_MOMENTUM * server.get(n, 0) + s for n, s in step.items()})
        step = {n: config.server_lr * server[n] for n in step}
    if config.method == "fedadam":
        beta1, beta2 = ADAM_BETAS
        for n, s in step.items():
            server[n, "m"] = beta1 * server.get((n, "m"), 0) + (1 - beta1) * s
            server[n, "v"] = beta2 * server.get((n, "v"), ADAM_TAU ** 2) + (1 - beta2) * s ** 2
        step = {n: config.server_lr * server[n, "m"] / (server[n, "v"].sqrt() + ADAM_TAU) for n in step}
    return {n: quantize(s, config.bits) for n, s in step.items()}  # what the server sends back


@torch.no_grad()
def predict(model, images, part: Part, scale) -> dict[str, tuple[float, ...]]:
    model.eval()
    outputs = torch.cat([model(batch_images(images, part.rows[i:i + 128], train=False)).cpu()
                         for i in range(0, len(part.ids), 128)])
    return {dish: tuple(row.tolist()) for dish, row in zip(part.ids, outputs * scale)}


def score(model, images, parts: dict[str, Part], sets, scale) -> dict[str, tuple[dict, dict]]:
    """{set: (predictions, evaluation)}."""
    results = {}
    for name in sets:
        part = parts[name]
        predictions = predict(model, images, part, scale)
        records = [DishRecord(i, *t) for i, t in zip(part.ids, part.targets.tolist())]
        results[name] = (predictions, evaluate_predictions(records, predictions))
    return results


def run_federated(config: FedConfig, cache: Path, output_root: Path) -> Path:
    """Run one configuration; writes per-model predictions and evaluations, history.csv and config.json."""
    output = output_root / config.scenario / config.model / config.name()
    if (output / "summary.json").is_file():
        print(f"already done: {output}")
        return output
    output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # TF32 matmuls (PyTorch already uses TF32 for convolutions by default): ~2x faster ViTs on the GPU. Every method
    # and the round-0 score of the starting model share it.
    torch.backends.cuda.matmul.allow_tf32 = True
    images, parts = load_cache(cache, device)
    base_config = json.loads((Path(BASE_RUNS[config.model]) / "config.json").read_text())
    scale = torch.tensor(base_config["target_scale"])  # the Nutrition5k train means, for every client
    sets = EVAL_SETS + (("omni_validation",) if config.validation else ())

    if config.scenario == "silos":
        clients = [Client(name, parts[f"{name}_train"], NVREAL_REPEAT if name == "nvreal" else 1)
                   for name in SILOS if not config.clients or name in config.clients]
    else:
        clients = [Client(f"user{i}", part, NVREAL_REPEAT) for i, part in enumerate(users(parts["nvreal_train"]))]
        if config.scenario == "users_n5k":
            clients.append(Client("nutrition5k", parts["nutrition5k_train"], 1))
    if config.method == "central":  # one client holding every photo, each with its own repeat
        pooled = Part(sum((c.part.ids * c.repeat for c in clients), []),
                      torch.cat([c.part.rows.repeat(c.repeat, 1) for c in clients]),
                      torch.cat([c.part.targets.repeat(c.repeat, 1) for c in clients]),
                      sum((c.part.groups * c.repeat for c in clients), []))
        clients = [Client("pooled", pooled, 1)]

    model = build_model(config, device)  # LoRA's A is drawn here once, so every client shares it
    global_state = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
    initial = dict(global_state)  # the starting weights (WiSE-FT)
    server: dict = {}  # FedAvgM's momentum, FedAdam's moments
    federated = config.method not in ("local", "central")
    shared = shared_names(model, config.method) if federated else []
    control = {n: torch.zeros_like(global_state[n]) for n in shared}  # SCAFFOLD's server control c
    sampler = torch.Generator().manual_seed(config.seed)  # which clients train in each round
    history, began = [{"round": 0, "seconds": 0.0}], time.perf_counter()
    for name, (_, evaluation) in score(model, images, parts, sets, scale).items():  # the starting model
        history[0][f"start:{name}"] = round(evaluation["mean_pmae"], 3)
    print(history[0], flush=True)

    def models_now():
        """The model(s) to score: the global one, or each client's own (local and personalised methods)."""
        if config.method == "local":
            return {c.name: c.state or global_state for c in clients}
        if config.method in ("fedper", "fedbn"):  # the client's own layers with the global shared ones
            return {c.name: {**(c.state or global_state), **{n: global_state[n] for n in shared}} for c in clients}
        return {"global": global_state}

    for round_ in range(config.rounds):
        factor = 0.5 * (1 + math.cos(math.pi * round_ / config.rounds))  # CosineAnnealingLR at this epoch
        states, weights, losses = [], [], {}
        chosen = clients
        if federated and config.participation < 1:
            count = max(1, round(config.participation * len(clients)))
            chosen = [clients[i] for i in sorted(torch.randperm(len(clients), generator=sampler)[:count].tolist())]
        for client in chosen:
            start = global_state if federated or client.state is None else client.state
            local = {} if not federated or client.state is None else {n: client.state[n] for n in client.state
                                                                       if n not in shared}
            model.load_state_dict({**start, **local}, strict=False)
            anchor = {n: global_state[n] for n in shared} if config.method == "fedprox" else None
            correction = None
            if config.method == "scaffold":
                correction = {n: control[n] - client.control.get(n, 0) for n in shared}
            losses[client.name] = train_round(model, client, images, scale, factor, config, anchor, correction)
            client.state = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
            states.append(client.state)
            weights.append(client.samples)
        if federated:
            deltas = [{n: s[n] - global_state[n] for n in shared} for s in states]
            step = server_update(config, deltas, weights, chosen, server)
            global_state = {**global_state, **{n: global_state[n] + step[n] for n in shared}}
            if config.method == "scaffold":  # c: the clients' mean gradients, weighted like the average
                every = sum(c.samples for c in clients)
                control = {n: sum(c.samples / every * c.control.get(n, 0) for c in clients) for n in shared}
        elif config.method == "central":
            global_state = clients[0].state
        row = {"round": round_ + 1, "seconds": round(time.perf_counter() - began, 1),
               **{f"loss_{k}": round(v, 5) for k, v in losses.items()}}
        if (round_ + 1) % config.eval_every == 0 or round_ + 1 == config.rounds:
            for key, state in models_now().items():
                model.load_state_dict(state, strict=False)
                for name, (_, evaluation) in score(model, images, parts, sets, scale).items():
                    row[f"{key}:{name}"] = round(evaluation["mean_pmae"], 3)
        history.append(row)
        print(row, flush=True)

    summary = {"final": {}, "personal": {}}
    for key, state in models_now().items():
        model.load_state_dict(state, strict=False)
        for name, (predictions, evaluation) in score(model, images, parts, sets, scale).items():
            write_predictions(output / f"predictions_{key}_{name}.csv", predictions)
            write_json(output / f"evaluation_{key}_{name}.json", evaluation)
            summary["final"].setdefault(key, {})[name] = evaluation["mean_pmae"]
    if set(models_now()) == {"global"}:  # WiSE-FT: the start plus α times the change (LoRA: B scaled, A as trained)
        summary["interpolation"] = {}
        for alpha in WISE_ALPHAS:
            model.load_state_dict({n: v if n.endswith("lora_a") else initial[n] + alpha * (v - initial[n])
                                   for n, v in global_state.items()}, strict=False)
            summary["interpolation"][f"{alpha:g}"] = {
                name: evaluation["mean_pmae"] for name, (_, evaluation) in score(model, images, parts, sets, scale).items()}
    if config.method in ("fedavg", "ffa", "fedprox", "scaffold") and config.personal_rounds:
        # FedAvg + fine-tuning: each client adapts the final global model alone for a few rounds.
        for client in clients:
            model.load_state_dict(global_state, strict=False)
            client.optimizer_state = None
            for r in range(config.personal_rounds):
                train_round(model, client, images, scale, 0.5 * (1 + math.cos(math.pi * r / config.personal_rounds)),
                            config)
            own = [OWN_SET.get(client.name, "nvreal_validation")]  # a silo's own set; a user's NV-Real
            for name, (predictions, evaluation) in score(model, images, parts, own, scale).items():
                write_predictions(output / f"predictions_{client.name}-ft_{name}.csv", predictions)
                write_json(output / f"evaluation_{client.name}-ft_{name}.json", evaluation)
                summary["personal"][client.name] = {name: evaluation["mean_pmae"]}

    trained = sum(p.numel() for p in global_state.values())
    sent = sum(global_state[n].numel() for n in shared)
    write_json(output / "config.json", {
        **asdict(config), "base_run": BASE_RUNS[config.model], "target_scale": scale.tolist(),
        "clients": {c.name: {"photos": len(set(c.part.ids)), "samples_per_round": c.samples} for c in clients},
        "trained_parameters": trained, "shared_parameters": sent,
        # sent to the server and back at `bits` bits; SCAFFOLD also sends c_i up and c down
        "MB_per_client_per_round": round((4 if config.method == "scaffold" else 2) * sent * config.bits / 8 / 1e6, 3),
        "server": {"momentum": SERVER_MOMENTUM} if config.method == "fedavgm" else
                  {"betas": ADAM_BETAS, "tau": ADAM_TAU} if config.method == "fedadam" else None,
        "lora": {"rank": config.rank, "alpha": config.rank} if config.trainable == "lora" else None,
        "fedprox_mu": FEDPROX_MU if config.method == "fedprox" else None,
        "recipe": {"head_lr": HEAD_LR, "backbone_lr": BACKBONE_LR, "weight_decay": WEIGHT_DECAY, "batch": BATCH,
                   "augment": "d4", "schedule": "cosine over rounds"},
        "device": torch.cuda.get_device_name() if device.type == "cuda" else "cpu", "matmul": "tf32",
        "torch": torch.__version__,
        "seconds": round(time.perf_counter() - began, 1),
    })
    with (output / "history.csv").open("w", newline="") as handle:
        columns = list(dict.fromkeys(k for row in history for k in row))
        writer = csv.DictWriter(handle, columns)
        writer.writeheader()
        writer.writerows(history)
    if config.trainable == "lora":  # the folded model must give the same outputs (what a device would run)
        model.load_state_dict(next(iter(models_now().values())), strict=False)
        x = batch_images(images, parts["nutrition5k_test"].rows[:4], train=False)
        model.eval()
        with torch.no_grad():
            summary["merge_max_difference"] = float((model(x) - merge_lora(model)(x)).abs().max())
    write_json(output / "summary.json", summary)
    return output


def train_step_cost(model_name: str, trainable: str, batch: int = 8, steps: int = 10) -> dict:
    """Milliseconds per training step (forward, backward, AdamW) on this machine's CPU and the process's peak memory:
    what a client device would pay to train ``trainable``. Random 224 px inputs; the cost does not depend on them."""
    import resource

    torch.manual_seed(0)
    model = build_model(FedConfig(model=model_name, trainable=trainable, method="fedavg"), torch.device("cpu"))
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=1e-4)
    x, y = torch.randn(batch, 3, 224, 224), torch.rand(batch, 5)
    with torch.no_grad():  # one inference pass first: the memory a device needs anyway to run the model
        model.eval()(x)
    loaded = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    model.train()
    times = []
    for step in range(steps + 3):  # 3 warm-up steps
        began = time.perf_counter()
        loss = F.l1_loss(model(x), y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step >= 3:
            times.append(time.perf_counter() - began)
    return {"model": model_name, "trainable": trainable, "batch": batch, "threads": torch.get_num_threads(),
            "ms_per_step": round(1000 * float(np.median(times)), 1),
            "peak_rss_MB": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
            "inference_peak_rss_MB": round(loaded, 1),
            "trained_parameters": sum(p.numel() for p in params)}
