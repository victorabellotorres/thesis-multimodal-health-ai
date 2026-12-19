"""Export what the demonstrator needs: its models, their facts, example dishes and the bench set (laptop, from code/).

    .venv/bin/python demo/export_models.py                # MobileNetV2 and DINOv2-S (distilled)
    .venv/bin/python demo/export_models.py --large        # also both DINOv2-L (1.2 GB each; ~6 GB of free RAM)

Writes, under ``demo/assets/`` (out of Git: it holds weights and dataset images):

- ``models/<key>.onnx``: input ``image`` (1×3×224×224, RGB in [0, 1]) and two outputs:
  - ``targets``: the five scaled outputs, those of the trained model (checked against PyTorch here);
  - ``map``: where the model looks, on its own grid. For the ViTs it is the last-layer attention of the CLS token
    over the 16 × 16 patches; for the CNN, the mean activation of the last feature map (7 × 7).
- ``models.json``: what the web shows about each model (size, grid, error on Nutrition5k).
- ``dishes/``: 12 test dishes (plate crop at 448 px, PNG), with their true values and the laptop's predictions.
- ``occlusion/``: for those dishes, how much each model's calories and mass drop when a 32 px square is covered.
- ``bench/``: the 507 test dishes as 224 px inputs, the truth and the laptop's predictions, so ``bench.py`` can check
  on the board that its predictions are the laptop's.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
import onnxruntime
import torch
from PIL import Image
from timm.data import resolve_model_data_config

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline import TARGETS, input_array  # noqa: E402  (the board's own preprocessing)

from nutrition5k.dataset import load_dataset  # noqa: E402
from nutrition5k.models.families import BACKBONES  # noqa: E402
from nutrition5k.models.nutrition_net import pool_tokens  # noqa: E402
from nutrition5k.training.regression import crop_plate, load_run  # noqa: E402

ASSETS = Path(__file__).resolve().parent / "assets"
DATA = Path("data/nutrition5k")
N5K, OMNI, NVREAL = "Nutrition5k", "Nutrition5k + OmniFood8K", "Nutrition5k + OmniFood8K + NV-Real"
O = "outputs/{family}/full/{backbone}/{backbone}-{level}-single-h512-224{pool}-d4-cosine{extra}-full-s0"


def run_path(family, backbone, level="ft_all", vit=False, extra=""):
    return O.format(family=family, backbone=backbone, level=level, pool="-cls+mean" if vit else "", extra=extra)


# key → (name, run, training data, role). Seed 0 of every run (the seed measured on the phones); each model with the
# recipe's fine-tuning depth. Finalists first (notes: final-experiments.md, training-extras.md, unified-dataset.md),
# then the other stage-2 backbones, then the runs with more data. Both DINOv2-L are exported only with --large.
MODELS = {
    "mobilenetv2": ("MobileNetV2", run_path("mobilenet", "v2"), N5K, "finalista"),
    "dinov2_s": ("DINOv2-S destilado", run_path("training_extras", "dinov2_s", "ft_6", True, "-kdfeat"), N5K, "finalista"),
    "dinov2_s_plain": ("DINOv2-S", run_path("plain_vit", "dinov2_s", "ft_6", True), N5K, "finalista"),
    "v4m": ("MobileNetV4-Conv-M", run_path("mobilenet", "v4m"), N5K, "finalista"),
    "v4hm": ("MobileNetV4-Hybrid-M", run_path("hybrid_mobile", "v4hm"), N5K, "finalista"),
    "deit_t": ("DeiT-Tiny", run_path("plain_vit", "deit_t", vit=True), N5K, "finalista"),
    "swin_t": ("Swin-T", run_path("hierarchical", "swin_t"), N5K, "finalista"),
    "v3": ("MobileNetV3-Large", run_path("mobilenet", "v3"), N5K, "etapa 2"),
    "v4s": ("MobileNetV4-Conv-S", run_path("mobilenet", "v4s"), N5K, "etapa 2"),
    "fastvit_s12": ("FastViT-S12", run_path("hybrid_mobile", "fastvit_s12"), N5K, "etapa 2"),
    "fastvit_sa12": ("FastViT-SA12", run_path("hybrid_mobile", "fastvit_sa12"), N5K, "etapa 2"),
    "deit_s": ("DeiT-S", run_path("plain_vit", "deit_s", vit=True), N5K, "etapa 2"),
    "convnext_t": ("ConvNeXt-T", run_path("hierarchical", "convnext_t"), N5K, "etapa 2"),
    "mobilenetv2_omni": ("MobileNetV2", run_path("unified", "v2"), OMNI, "más datos"),
    "dinov2_s_omni": ("DINOv2-S destilado", run_path("unified", "dinov2_s", "ft_6", True, "-kdfeat"), OMNI, "más datos"),
    "dinov2_s_nvreal": ("DINOv2-S destilado", run_path("unified_nvreal", "dinov2_s", "ft_6", True, "-kdfeat"), NVREAL,
                        "más datos"),
    "dinov2_l": ("DINOv2-L", run_path("plain_vit", "dinov2_l", "ft_6", True), N5K, "finalista"),
    "dinov2_l_nvreal": ("DINOv2-L", run_path("unified_nvreal", "dinov2_l", "ft_6", True), NVREAL, "más datos"),
}
# What the web says about how each backbone reads the 224 px input (architecture facts of the timm models).
HOW = {
    "v2": ("CNN móvil", ["Convoluciones separables por canal en bloques residuales invertidos.",
                         "Reduce la imagen a 7 × 7 zonas de 32 píxeles, cada una descrita por 1.280 números, y hace "
                         "la media de las 49."]),
    "v3": ("CNN móvil", ["Como MobileNetV2, con atención por canales (squeeze-and-excitation) y activación h-swish.",
                         "Termina en 7 × 7 zonas de 32 píxeles que se promedian."]),
    "v4s": ("CNN móvil", ["Bloques Universal Inverted Bottleneck de MobileNetV4, la versión pequeña.",
                          "Termina en 7 × 7 zonas de 32 píxeles que se promedian."]),
    "v4m": ("CNN móvil", ["Bloques Universal Inverted Bottleneck de MobileNetV4, la versión mediana.",
                          "Termina en 7 × 7 zonas de 32 píxeles que se promedian."]),
    "v4hm": ("Híbrido móvil", ["Convoluciones de MobileNetV4 y, en las últimas etapas, atención (Mobile MQA).",
                               "Termina en 7 × 7 zonas de 32 píxeles que se promedian."]),
    "fastvit_s12": ("Híbrido móvil", ["FastViT: mezcla de zonas con convoluciones reparametrizables (RepMixer).",
                                      "Termina en 7 × 7 zonas de 32 píxeles que se promedian."]),
    "fastvit_sa12": ("Híbrido móvil", ["FastViT con atención en la última etapa.",
                                       "Termina en 7 × 7 zonas de 32 píxeles que se promedian."]),
    "deit_t": ("Transformer de visión", ["Corta la imagen en 14 × 14 parches de 16 píxeles, vectores de 192 números.",
                                         "En cada una de sus 12 capas, la atención deja que cada parche mire a todos.",
                                         "Un token resumen (CLS) y la media de los parches van a la cabeza."]),
    "deit_s": ("Transformer de visión", ["Corta la imagen en 14 × 14 parches de 16 píxeles, vectores de 384 números.",
                                         "En cada una de sus 12 capas, la atención deja que cada parche mire a todos.",
                                         "Un token resumen (CLS) y la media de los parches van a la cabeza."]),
    "dinov2_s": ("Transformer de visión", ["Corta la imagen en 16 × 16 parches de 14 píxeles, vectores de 384 números.",
                                           "12 capas de atención; preentrenado sin etiquetas (DINOv2), con 4 registros.",
                                           "Un token resumen (CLS) y la media de los parches van a la cabeza."]),
    "dinov2_l": ("Transformer de visión", ["Corta la imagen en 16 × 16 parches de 14 píxeles, vectores de 1.024 números.",
                                           "24 capas de atención; preentrenado sin etiquetas (DINOv2), con 4 registros.",
                                           "Un token resumen (CLS) y la media de los parches van a la cabeza."]),
    "swin_t": ("Transformer jerárquico", ["Atención dentro de ventanas locales que se desplazan de una capa a otra.",
                                          "Junta parches en 4 etapas hasta 7 × 7 zonas de 32 píxeles."]),
    "convnext_t": ("CNN moderna", ["Convoluciones de 7 × 7 por canal y normalización al estilo de los transformers.",
                                   "Termina en 7 × 7 zonas de 32 píxeles que se promedian."]),
}
EXAMPLES = 12
OCCLUSION = (32, 16)  # side and stride, in pixels of the 224 input: 13 × 13 positions


class ExplainNet(torch.nn.Module):
    """RGB in [0, 1] → (scaled targets, map). The targets are those of ``net``; the map is computed on the way."""

    def __init__(self, net: torch.nn.Module, mean, std) -> None:
        super().__init__()
        self.net = net
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))

    def forward(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = (image - self.mean) / self.std
        backbone = self.net.backbone
        if not self.net.pooling:  # CNN, hybrid or Swin: timm's own pooling on the last feature map
            features = backbone.forward_features(x)
            channels = -1 if getattr(backbone, "output_fmt", "NCHW") == "NHWC" else 1  # Swin is channels-last
            return self.net.head(backbone.forward_head(features)), features.mean(dim=channels)
        x = backbone.norm_pre(backbone.patch_drop(backbone._pos_embed(backbone.patch_embed(x))))
        for block in backbone.blocks[:-1]:
            x = block(x)
        x, weights = _block_with_attention(backbone.blocks[-1], x)
        prefix = backbone.num_prefix_tokens
        targets = self.net.head(pool_tokens(backbone.norm(x), prefix, self.net.pooling))
        cls = weights[:, :, 0, prefix:].mean(dim=1)  # CLS → patches, mean over heads (registers left out)
        side = int(cls.shape[1] ** 0.5)
        return targets, cls.reshape(-1, side, side)


def _block_with_attention(block, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """timm 1.0's ``Block.forward`` with ``Attention.forward`` written out, to keep the attention weights."""
    attention = block.attn
    h = block.norm1(x)
    batch, tokens, _ = h.shape
    qkv = attention.qkv(h).reshape(batch, tokens, 3, attention.num_heads, attention.head_dim).permute(2, 0, 3, 1, 4)
    q, k, v = qkv.unbind(0)
    q, k = attention.q_norm(q), attention.k_norm(k)
    weights = ((q * attention.scale) @ k.transpose(-2, -1)).softmax(dim=-1)
    out = (weights @ v).transpose(1, 2).reshape(batch, tokens, attention.attn_dim)
    out = attention.proj(attention.norm(out))
    x = x + block.drop_path1(block.ls1(out))
    x = x + block.drop_path2(block.ls2(block.mlp(block.norm2(x))))
    return x, weights


def export(key: str, name: str, run: Path, trained_on: str, role: str, test, examples) -> dict:
    """Export one model, check it against PyTorch, and return its entry of ``models.json``."""
    net, config = load_run(run)
    data = resolve_model_data_config(net.backbone)
    model = ExplainNet(net, data["mean"], data["std"]).eval()
    sample = torch.from_numpy(input_array(_crop(examples[0])))
    with torch.no_grad():
        plain = net((sample - model.mean) / model.std)
        targets, grid = model(sample)
    if not torch.allclose(plain, targets, atol=1e-4):
        raise RuntimeError(f"{key}: the map path changes the outputs ({(plain - targets).abs().max():.2e})")
    path = ASSETS / "models" / f"{key}.onnx"
    path.parent.mkdir(parents=True, exist_ok=True)
    program = torch.onnx.export(model, (torch.rand(1, 3, 224, 224),), dynamo=True, input_names=["image"],
                                output_names=["targets", "map"], verbose=False)
    program.save(str(path), external_data=False)
    parameters = sum(p.numel() for p in net.parameters())
    net_is_vit = bool(net.pooling)  # plain ViTs (CLS token): the map is attention
    del program, net, model

    options = onnxruntime.SessionOptions()  # threads from OMP_NUM_THREADS: a pod's container reports the host's cores
    options.intra_op_num_threads = int(os.environ.get("OMP_NUM_THREADS", "0"))
    session = onnxruntime.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    onnx_targets, onnx_grid = session.run(None, {"image": sample.numpy()})
    if not np.allclose(onnx_targets, targets.numpy(), atol=1e-3):
        raise RuntimeError(f"{key}: ONNX and PyTorch differ ({np.abs(onnx_targets - targets.numpy()).max():.2e})")
    scale = np.array(config["target_scale"])
    truth = {record.dish_id: record.targets for record in test}
    predicted = _predict(session, test, scale)
    errors = np.abs(np.array([predicted[d] for d in truth]) - np.array(list(truth.values())))
    vit = net_is_vit
    return {
        "key": key,
        "name": name,
        "kind": "vit" if vit else "cnn",
        "family": HOW[config["backbone"]][0],
        "how": HOW[config["backbone"]][1] + (["Entrenado además para copiar la representación interna de DINOv2-L: "
                                              "el mismo coste en la placa."] if "kdfeat" in run.name else []),
        "data": trained_on,
        "role": role,
        "timm": BACKBONES[config["backbone"]],
        "backbone": config["backbone"],
        "run": str(run),
        "seed": 0,
        "distilled": "kdfeat" in run.name,
        "onnx": f"models/{key}.onnx",
        "onnx_MB": round(path.stat().st_size / 1e6, 1),
        "parameters_M": round(parameters / 1e6, 2),
        "input": 224,
        "grid": int(grid.shape[-1]),
        "cell_px": 224 // int(grid.shape[-1]),
        "map": ("atención del token CLS en la última capa, media de las cabezas" if vit
                else "activación media del último mapa de características"),
        "scale": scale.round(4).tolist(),
        "results": {**_seed_means(run), **_external(run), "test_mae": dict(zip(TARGETS, errors.mean(0).round(1).tolist())),
                    "test_median": dict(zip(TARGETS, np.median(errors, 0).round(1).tolist()))},
        "_session": session,  # dropped before writing
        "_predicted": predicted,
    }


def _seed_means(run: Path) -> dict:
    """Mean PMAE of the exported seed and the mean over the run's seeds, validation and test."""
    def mean_pmae(folder, file):
        return json.loads((folder / file).read_text())["mean_pmae"]
    seeds = sorted(run.parent.glob(run.name[:-1] + "[0-9]"))
    return {
        "val_s0": round(mean_pmae(run, "evaluation_val.json"), 2),
        "test_s0": round(mean_pmae(run, "evaluation.json"), 2),
        "seeds": len(seeds),
        "val_mean": round(float(np.mean([mean_pmae(s, "evaluation_val.json") for s in seeds])), 2),
        "test_mean": round(float(np.mean([mean_pmae(s, "evaluation.json") for s in seeds])), 2),
    }


def _external(run: Path) -> dict:
    """The NV-Real validation score of the run, if ``unified-eval`` scored it (notes: unified-dataset.md)."""
    path = Path("outputs/unified/full/external") / run.parents[2].name / run.name / "evaluation_nvreal_validation.json"
    return {"nvreal_val": round(json.loads(path.read_text())["mean_pmae"], 2)} if path.is_file() else {}


def _crop(record) -> Image.Image:
    with Image.open(record.image) as image:
        return crop_plate(image.convert("RGB"))


def _predict(session, records, scale) -> dict[str, list[float]]:
    return {record.dish_id: (session.run(None, {"image": input_array(_crop(record))})[0][0] * scale).tolist()
            for record in records}


def write_examples(models: list[dict], examples) -> None:
    """The example dishes: crop at 448 px, truth, and each model's laptop prediction and occlusion maps."""
    folder = ASSETS / "dishes"
    folder.mkdir(parents=True, exist_ok=True)
    path = ASSETS / "dishes.json"
    known = {row["id"]: row for row in json.loads(path.read_text())} if path.is_file() else {}  # earlier models
    rows = []
    for record in examples:
        crop = _crop(record)
        crop.save(folder / f"{record.dish_id}.png")  # lossless: MobileNetV2 moves ~6 % on a JPEG at quality 92
        row = known.get(record.dish_id, {"laptop": {}, "occlusion": {}})
        row.update({"id": record.dish_id, "image": f"dishes/{record.dish_id}.png",
                    "truth": dict(zip(TARGETS, [round(v, 1) for v in record.targets]))})
        for m in models:
            row["laptop"][m["key"]] = dict(zip(TARGETS, [round(v, 1) for v in m["_predicted"][record.dish_id]]))
            row["occlusion"][m["key"]] = _occlusion(m, crop)
        rows.append(row)
    path.write_text(json.dumps(rows, ensure_ascii=False, indent=1) + "\n")


def write_other_examples(hard: int = 6) -> None:
    """Add to ``dishes.json`` examples that show the limits measured in the project, each with its ``source``: the
    test dishes every finalist gets most wrong, and photos of the two external datasets that no model trained on, for
    the page to choose from: one per run of the OmniFood8K test (the photos of a run follow one another and look
    alike) and one per dish of the NutritionVerse-Real validation, the middle one by calories. Each is the dataset's
    own JPEG, copied as it is. Only the photo and the truth: no model is run here.

    Every example also gets ``box``, the model's square in the photo the scanner shows, and, when that photo is not
    the square itself, ``full``: the whole camera frame (``full/``), for display only. Nutrition5k and OmniFood8K are
    cropped at a fixed square of their 640 × 480 frame (``CROP_BOX``, ``OMNI_CROP``); NV-Real photos are not cropped
    but padded to a square, so their stored square is what the scanner shows."""
    import shutil

    import pandas as pd

    from nutrition5k import memoria
    from nutrition5k.dataset import CROP_BOX
    from nutrition5k.unified import OMNI_CROP, OMNI_EVAL_CAMERA, OMNI_ROOT

    folder = ASSETS / "dishes"
    (folder / "full").mkdir(exist_ok=True)
    path = ASSETS / "dishes.json"
    rows = [row for row in json.loads(path.read_text()) if row.get("source", N5K) == N5K]  # the 12 of write_examples
    true, _ = memoria.metadata()
    _, shared = memoria.error_agreement(memoria.predictions(), true)
    for dish in shared[:hard]:
        with Image.open(DATA / "imagery/realsense_overhead" / dish / "rgb.png") as image:
            crop_plate(image.convert("RGB")).save(folder / f"{dish}.png")
        rows.append({"id": dish, "image": f"dishes/{dish}.png", "source": "difíciles",
                     "truth": {t: round(float(true.loc[dish, f"total_{t}"]), 1) for t in TARGETS}})
    manifest = pd.read_csv(memoria.UNIFIED / "manifest.csv", index_col="sample_id")
    split = pd.read_csv(memoria.UNIFIED / "nvreal_split.csv")
    validation = set("nvreal_" + split.file_name[split.category == "Val"].str.removesuffix(".jpg"))
    sets = {"OmniFood8K": manifest[(manifest.source == "omni") & (manifest.split == "test")],
            "NutritionVerse-Real": manifest[manifest.index.isin(validation)]}
    for source, photos in sets.items():
        photos = photos.sort_values("total_calories", kind="stable")
        groups = photos.groupby("group")
        photos = photos[groups.cumcount() == groups["group"].transform("size") // 2]
        for sample in photos.index:
            name = sample + Path(photos.image[sample]).suffix
            shutil.copyfile(memoria.UNIFIED / photos.image[sample], folder / name)
            rows.append({"id": sample, "image": f"dishes/{name}", "source": source,
                         "truth": {t: round(float(photos.loc[sample, f"total_{t}"]), 1) for t in TARGETS}})
    for row in rows:
        if row["id"].startswith("dish_"):  # Nutrition5k: the overhead frame, as JPEG (the model reads the PNG crop)
            with Image.open(DATA / "imagery/realsense_overhead" / row["id"] / "rgb.png") as image:
                image.convert("RGB").save(folder / "full" / f"{row['id']}.jpg", quality=90)
            row.update(full=f"dishes/full/{row['id']}.jpg", box=list(CROP_BOX))
        elif row["id"].startswith("omni_"):
            frame = OMNI_ROOT / "8036" / row["id"].removeprefix("omni_") / f"camera_{OMNI_EVAL_CAMERA}.jpg"
            shutil.copyfile(frame, folder / "full" / f"{row['id']}.jpg")
            row.update(full=f"dishes/full/{row['id']}.jpg", box=list(OMNI_CROP))
        else:
            with Image.open(ASSETS / row["image"]) as image:
                row["box"] = [0, 0, image.width]
    path.write_text(json.dumps(rows, ensure_ascii=False, indent=1) + "\n")
    print(len(rows), "example dishes:", {source: sum(row.get("source", N5K) == source for row in rows)
                                         for source in (N5K, "difíciles", *sets)})


def _occlusion(model: dict, crop: Image.Image) -> dict:
    """How much the calories and the mass drop when a grey square covers each place (positive: the place adds).

    The square has the ImageNet mean colour, so after the normalisation it is zero. Same method for every model, so
    the maps can be compared; it is computed here, not on the board (13 × 13 = 169 inferences per dish)."""
    session, scale = model["_session"], np.array(model["scale"])
    image = input_array(crop)
    full = session.run(None, {"image": image})[0][0] * scale
    side, stride = OCCLUSION
    positions = range(0, 224 - side + 1, stride)
    grey = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
    drop = np.zeros((len(positions), len(positions), len(TARGETS)), dtype=np.float32)
    for i, y in enumerate(positions):
        for j, x in enumerate(positions):
            covered = image.copy()
            covered[:, :, y:y + side, x:x + side] = grey
            drop[i, j] = full - session.run(None, {"image": covered})[0][0] * scale
    return {target: drop[:, :, TARGETS.index(target)].round(2).tolist() for target in ("mass", "calories")}


def write_bench(models: list[dict], test) -> None:
    """The 507 test dishes as the exact 224 px model input (lossless), the truth and the laptop's predictions."""
    folder = ASSETS / "bench"
    (folder / "images").mkdir(parents=True, exist_ok=True)
    for record in test:
        target = folder / "images" / f"{record.dish_id}.png"
        if not target.is_file():
            _crop(record).resize((224, 224), Image.Resampling.BICUBIC).save(target)
    with (folder / "truth.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["dish_id", *TARGETS])
        writer.writerows([record.dish_id, *record.targets] for record in test)
    for model in models:
        with (folder / f"laptop_{model['key']}.csv").open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["dish_id", *TARGETS])
            writer.writerows([dish, *values] for dish, values in model["_predicted"].items())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--large", action="store_true", help="also both DINOv2-L (1.2 GB each)")
    parser.add_argument("--only", nargs="+", choices=list(MODELS), help="export only these models")
    parser.add_argument("--other-examples", action="store_true",
                        help="only add the hard dishes and the photos of the other datasets to dishes.json")
    args = parser.parse_args()
    if args.other_examples:
        write_other_examples()
        return
    keys = args.only or [key for key in MODELS if args.large or not key.startswith("dinov2_l")]
    test = sorted(load_dataset(DATA, full=True).test, key=lambda record: record.targets[1])
    # Evenly spaced by calories over the test set, so the examples go from a few bites to a full plate.
    examples = [test[round(i * (len(test) - 1) / (EXAMPLES - 1))] for i in range(EXAMPLES)]
    models = []
    for key in keys:
        name, run, data, role = MODELS[key]
        if not (Path(run) / "best.pt").is_file():
            print(f"{key}: no best.pt in {run}, skipped")
            continue
        models.append(export(key, name, Path(run), data, role, test, examples))
    for model in models:
        print(model["key"], model["onnx_MB"], "MB", model["results"])
    write_examples(models, examples)
    write_bench(models, test)
    known = {}
    if (ASSETS / "models.json").is_file():  # keep models exported in an earlier call
        known = {m["key"]: m for m in json.loads((ASSETS / "models.json").read_text())}
    known.update({m["key"]: {k: v for k, v in m.items() if not k.startswith("_")} for m in models})
    ordered = [known[key] for key in MODELS if key in known]
    (ASSETS / "models.json").write_text(json.dumps(ordered, ensure_ascii=False, indent=1) + "\n")


if __name__ == "__main__":
    main()
