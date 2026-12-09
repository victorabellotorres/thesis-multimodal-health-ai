"""Unified dataset: Nutrition5k overhead + OmniFood8K overhead views, and NutritionVerse-Real as an external test.

Decisions and their reasons: notes/decisions_and_concepts/unified-dataset.md.

`python -m nutrition5k unified-build` writes, once, ``data/unified/``:

- ``images/n5k/<dish_id>.png``: the Nutrition5k plate crop (``CROP_BOX``), lossless, so training sees the same pixels
  as on Nutrition5k alone;
- ``images/omni/<id>_cam<k>.jpg``: the crop ``OMNI_CROP`` of the two overhead cameras, JPEG quality 95;
- ``images/nvreal/<file>.jpg``: each NV-Real photo padded to a square with black (its table is black), at 448 px;
- ``manifest.csv``: one row per sample, with the five targets in Nutrition5k units and order;
- ``nvreal_split.csv``: NV-Real's own split by dish (Train 624 / Val 265 photos), copied as it is.

Every stored image is already square, and ``crop_plate`` leaves square images as they are. ``load_unified`` gives the
training set (Nutrition5k train + OmniFood8K train), the Nutrition5k validation (the best epoch is chosen on it, as on
Nutrition5k alone) and the Nutrition5k test; with ``nvreal=True`` the training set also holds the NV-Real train photos,
each ``NVREAL_REPEAT`` times. ``evaluate_external`` scores any run on the OmniFood8K validation and test, on all of
NV-Real and on the NV-Real validation photos.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import zipfile
import xml.etree.ElementTree as ET
from dataclasses import replace
from pathlib import Path

from PIL import Image

from .dataset import CROP_BOX, PILOT_SEED, TARGET_NAMES, Dataset, DishRecord, load_dataset, split_validation
from .errors import Nutrition5kError

UNIFIED_ROOT = Path("data/unified")
OMNI_ROOT = Path("data/omnifood8k/raw/0-OminiFood8k")
NVREAL_ROOT = Path("data/nutritionverse_real/raw")
MANIFEST = "manifest.csv"
MANIFEST_COLUMNS = ("source", "sample_id", "split", "group", "image", "views", *TARGET_NAMES)

# OmniFood8K: six cameras at 50 cm; 1 and 4 look straight down (checked on sample images). Camera 1 is used for
# validation and test: its food lies inside the crop for every crop offset tried (99.7 % of 300 scenes).
OMNI_CAMERAS = (1, 4)
OMNI_EVAL_CAMERA = 1
OMNI_CROP = (60, 0, 480)  # (x0, y0, side) of the 640×480 frames; food fully inside in 99.7 % of scenes, both cameras
OMNI_SPLIT_FILES = {"train": "train_new333.txt", "test": "test_new333.txt"}
KJ_PER_KCAL = 4.184  # OmniFood8K energy is in kJ (energy / Atwater kcal has a median of 4.157)
OMNI_JPEG_QUALITY = 95
NVREAL_SIZE = 448
NVREAL_SPLIT = "nvreal_split.csv"
# The NV-Real train photos (624) are repeated 4 times per epoch, so they weigh about as much as Nutrition5k (2,475).
NVREAL_REPEAT = 4
EXTERNAL_SETS = ("omni_validation", "omni_test", "nvreal_test", "nvreal_validation")
PILOT_SIZES = {"train": 32, "validation": 8, "test": 8}


def build_unified(
    n5k_root: Path = Path("data/nutrition5k"),
    omni_root: Path = OMNI_ROOT,
    nvreal_root: Path = NVREAL_ROOT,
    out_root: Path = UNIFIED_ROOT,
    validation_fraction: float = 0.1,
) -> dict:
    """Write the cropped images and ``manifest.csv``; return counts and label checks (also in ``summary.json``)."""
    rows: list[dict] = []
    summary: dict = {}
    rows += _nutrition5k_rows(n5k_root, out_root, validation_fraction, summary)
    rows += _omni_rows(omni_root, out_root, validation_fraction, summary)
    rows += _nvreal_rows(nvreal_root, out_root, summary)
    write_nvreal_split(nvreal_root, out_root)
    with (out_root / MANIFEST).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    summary["counts"] = {}
    for row in rows:
        key = f"{row['source']}/{row['split']}"
        summary["counts"][key] = summary["counts"].get(key, 0) + 1
    summary["label_medians"] = _medians(rows)
    (out_root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def load_unified(root: Path = UNIFIED_ROOT, full: bool = True, nvreal: bool = False) -> Dataset:
    """Nutrition5k + OmniFood8K train, the Nutrition5k validation (fixed) and the Nutrition5k test.

    ``nvreal=True`` adds the NV-Real train photos to train, each ``NVREAL_REPEAT`` times. ``full=False`` keeps a fixed
    small subset of each split (the laptop pilot).
    """
    root = root.expanduser().resolve()
    records = _manifest(root)
    pick = (lambda rows, split: rows) if full else _pilot

    def part(source: str, split: str) -> tuple[DishRecord, ...]:
        return pick(tuple(record for record, row in records if row["source"] == source and row["split"] == split), split)

    train = part("nutrition5k", "train") + part("omni", "train")
    if nvreal:
        split = _nvreal_split(root)
        photos = tuple(record for record, row in records if row["source"] == "nvreal" and split[record.dish_id] == "train")
        train += pick(photos, "train") * NVREAL_REPEAT
    excluded = root / "n5k_excluded.txt"
    groups = {record.dish_id: row["group"] for record, row in records}
    return Dataset(
        root=root,
        mode="full" if full else "pilot",
        train=train,
        test=part("nutrition5k", "test"),
        excluded=frozenset(excluded.read_text().split()) if excluded.is_file() else frozenset(),
        groups=groups,
        validation=part("nutrition5k", "validation"),
    )


def load_external(name: str, root: Path = UNIFIED_ROOT, full: bool = True) -> tuple[DishRecord, ...]:
    """One of ``EXTERNAL_SETS``: the OmniFood8K validation or test (camera 1), all of NV-Real, or the NV-Real
    validation photos (its own split, never in training)."""
    root = root.expanduser().resolve()
    if name == "nvreal_validation":
        split = _nvreal_split(root)
        rows = tuple(record for record, row in _manifest(root)
                     if row["source"] == "nvreal" and split[record.dish_id] == "validation")
        return rows if full else _pilot(rows, "test")
    source, split = {"omni_validation": ("omni", "validation"), "omni_test": ("omni", "test"),
                     "nvreal_test": ("nvreal", "test")}[name]
    rows = tuple(record for record, row in _manifest(root) if row["source"] == source and row["split"] == split)
    return rows if full else _pilot(rows, "test")


def evaluate_external(run: Path, output_root: Path, sets=EXTERNAL_SETS, full: bool = True,
                      root: Path = UNIFIED_ROOT, batch_size: int = 64, num_workers: int = 4) -> dict:
    """Score one run (Nutrition5k-only or unified) on the external sets.

    Writes ``predictions_<set>.csv`` and ``evaluation_<set>.json`` to ``output_root/<family>/<run name>/``, so the
    old run directories stay untouched. ``<family>`` is the run's top folder under ``outputs/`` (``mobilenet``,
    ``plain_vit``, ``training_extras``, ``unified``): Nutrition5k-only and unified runs share run names. Returns
    {set: mean PMAE}.
    """
    import torch
    from torch.utils.data import DataLoader

    from .evaluation import evaluate_predictions, write_json, write_predictions
    from .training.regression import DishImages, _transform, load_run

    model, config = load_run(run)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    transform = _transform(model, config["image_size"])
    scale = tuple(config["target_scale"])
    output = external_dir(run, output_root)
    output.mkdir(parents=True, exist_ok=True)
    results = {}
    for name in sets:
        records = load_external(name, root, full)
        loader = DataLoader(DishImages(records, transform, scale), batch_size=batch_size, num_workers=num_workers)
        with torch.no_grad():
            outputs = torch.cat([model(images.to(device)).cpu() for images, _ in loader]) * torch.tensor(scale)
        predictions = {record.dish_id: tuple(row.tolist()) for record, row in zip(records, outputs)}
        write_predictions(output / f"predictions_{name}.csv", predictions)
        evaluation = evaluate_predictions(records, predictions)
        write_json(output / f"evaluation_{name}.json", {**evaluation, "run": str(run)})
        results[name] = evaluation["mean_pmae"]
    return results


def external_dir(run: Path, output_root: Path) -> Path:
    """Where ``evaluate_external`` writes a run's scores: ``<output_root>/<family>/<run name>``."""
    return output_root / run.parents[2].name / run.name


# --- building -----------------------------------------------------------------------------------------------------


def _row(source, sample_id, split, group, image: str, views: tuple[str, ...], targets) -> dict:
    return {"source": source, "sample_id": sample_id, "split": split, "group": group, "image": image,
            "views": ";".join(views), **{name: f"{value:.6g}" for name, value in zip(TARGET_NAMES, targets)}}


def _nutrition5k_rows(n5k_root: Path, out_root: Path, fraction: float, summary: dict) -> list[dict]:
    """The current Nutrition5k splits, exactly: the official overhead test, and train split into train and validation
    by whole scan groups (``split_validation``), without the excluded dishes."""
    dataset = load_dataset(n5k_root, full=True)
    train, validation = split_validation(dataset.train, fraction, dataset.groups)
    folder = out_root / "images" / "n5k"
    folder.mkdir(parents=True, exist_ok=True)
    # The excluded dishes (label errors) are already out of train; test is also reported without them.
    (out_root / "n5k_excluded.txt").write_text("".join(f"{dish}\n" for dish in sorted(dataset.excluded)))
    rows, missing = [], 0
    for split, records in (("train", train), ("validation", validation), ("test", dataset.test)):
        for record in records:
            if record.image is None:
                missing += 1
                continue
            x0, y0, side = CROP_BOX
            target = folder / f"{record.dish_id}.png"
            if not target.is_file():
                Image.open(record.image).convert("RGB").crop((x0, y0, x0 + side, y0 + side)).save(target)
            rows.append(_row("nutrition5k", record.dish_id, split, dataset.groups.get(record.dish_id, record.dish_id),
                             str(target.relative_to(out_root)), (), record.targets))
    summary["nutrition5k"] = {"without_image": missing, "excluded_from_train": len(dataset.excluded)}
    return rows


def _omni_rows(omni_root: Path, out_root: Path, fraction: float, summary: dict) -> list[dict]:
    """OmniFood8K with its official train/test; 10 % of train held out as validation by consecutive-run groups."""
    labels = {split: _omni_split(omni_root / name) for split, name in OMNI_SPLIT_FILES.items()}
    groups = _omni_run_groups(omni_root / "8k-result.xlsx")
    train = tuple(DishRecord(f"omni_{i}", *targets) for i, targets in labels["train"].items())
    train, validation = split_validation(train, fraction, {f"omni_{i}": f"omni_run_{g}" for i, g in groups.items()})
    held_out = {record.dish_id for record in validation}
    folder = out_root / "images" / "omni"
    folder.mkdir(parents=True, exist_ok=True)
    rows, broken = [], []
    for split_file, table in labels.items():
        for sample, targets in table.items():
            dish_id = f"omni_{sample}"
            split = "validation" if dish_id in held_out else split_file
            cameras = OMNI_CAMERAS if split == "train" else (OMNI_EVAL_CAMERA,)
            try:
                views = tuple(_omni_crop(omni_root, folder, sample, camera, out_root) for camera in cameras)
            except (OSError, ValueError) as error:
                broken.append(f"{sample}: {error}")
                continue
            rows.append(_row("omni", dish_id, split, f"omni_run_{groups.get(sample, sample)}", views[0],
                             views if split == "train" else (), targets))
    summary["omni"] = {"broken_or_missing": broken, "run_groups": len(set(groups.values())),
                       "atwater_ratio_median": _atwater(rows)}
    return rows


def _omni_split(path: Path) -> dict[str, tuple[float, ...]]:
    """ID → (mass g, kcal, fat, carb, protein) from a split file (ID, weight, energy kJ, protein, fat, carbohydrate)."""
    table = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        sample, mass, energy, protein, fat, carb = line.split()
        table[sample] = (float(mass), float(energy) / KJ_PER_KCAL, float(fat), float(carb), float(protein))
    return table


def _omni_run_groups(xlsx: Path) -> dict[str, int]:
    """Consecutive IDs that share a weighed serving (the same dish at the same weight) form one group.

    OmniFood8K builds plates step by step, like the Nutrition5k scan groups: a serving reappears in the next samples
    with one dish added or swapped. Linking every pair of samples that share any serving chains 6,134 samples into one
    group, so only consecutive runs are grouped (734 groups; the largest has 86 samples).
    """
    servings: dict[int, set] = {}
    for row in _read_xlsx(xlsx):
        if not row["ID"].strip():
            continue
        servings[int(row["ID"])] = {(row[f"Ingredient {k}"], round(float(row[f"Weight {k}"]), 1))
                                    for k in range(1, 9) if row.get(f"Ingredient {k}") and row.get(f"Weight {k}")}
    groups, group, previous = {}, 0, set()
    for sample in sorted(servings):
        if not servings[sample] & previous:
            group += 1
        groups[str(sample)] = group
        previous = servings[sample]
    return groups


def _omni_crop(omni_root: Path, folder: Path, sample: str, camera: int, out_root: Path) -> str:
    target = folder / f"{sample}_cam{camera}.jpg"
    if not target.is_file():
        image = Image.open(omni_root / "8036" / sample / f"camera_{camera}.jpg").convert("RGB")
        if image.size != (640, 480):
            raise ValueError(f"camera {camera} is {image.size}, not 640×480")
        x0, y0, side = OMNI_CROP
        image.crop((x0, y0, x0 + side, y0 + side)).save(target, quality=OMNI_JPEG_QUALITY, subsampling=0)
    return str(target.relative_to(out_root))


def _nvreal_rows(nvreal_root: Path, out_root: Path, summary: dict) -> list[dict]:
    """Every NV-Real photo with its dish labels, as one external test grouped by dish."""
    metadata = {}
    with (nvreal_root / "nutritionverse_dish_metadata3.csv").open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            metadata[row["dish_id"]] = tuple(float(row[name]) for name in (
                "total_food_weight", "total_calories", "total_fats", "total_carbohydrates", "total_protein"))
    manual = nvreal_root / "nutritionverse-manual" / "nutritionverse-manual"
    folder = out_root / "images" / "nvreal"
    folder.mkdir(parents=True, exist_ok=True)
    rows, without_labels = [], 0
    with (manual / "updated-manual-dataset-splits.csv").open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            dish = re.match(r"dish_(\d+)_", row["file_name"]).group(1)
            if dish not in metadata:
                without_labels += 1
                continue
            target = folder / row["file_name"]
            if not target.is_file():
                image = Image.open(manual / "images" / row["file_name"]).convert("RGB")
                side = max(image.size)
                square = Image.new("RGB", (side, side))
                square.paste(image, ((side - image.width) // 2, (side - image.height) // 2))
                square.resize((NVREAL_SIZE, NVREAL_SIZE), Image.Resampling.BICUBIC).save(
                    target, quality=OMNI_JPEG_QUALITY, subsampling=0)
            rows.append(_row("nvreal", f"nvreal_{Path(row['file_name']).stem}", "test", f"nvreal_dish_{dish}",
                             str(target.relative_to(out_root)), (), metadata[dish]))
    summary["nvreal"] = {"dishes_with_images": len({row["group"] for row in rows}), "without_labels": without_labels,
                         "dishes_in_metadata": len(metadata), "atwater_ratio_median": _atwater(rows)}
    return rows


def write_nvreal_split(nvreal_root: Path = NVREAL_ROOT, out_root: Path = UNIFIED_ROOT) -> Path:
    """Copy NV-Real's own split file (``file_name``, ``category`` Train/Val) to ``out_root/nvreal_split.csv``."""
    source = nvreal_root / "nutritionverse-manual" / "nutritionverse-manual" / "updated-manual-dataset-splits.csv"
    target = out_root / NVREAL_SPLIT
    target.write_bytes(source.read_bytes())
    return target


def _read_xlsx(path: Path) -> list[dict[str, str]]:
    """The first sheet of an .xlsx file as rows of {header: text}, with the standard library only."""
    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    tag = "{%s}" % ns["m"]
    archive = zipfile.ZipFile(path)
    strings = ["".join(t.text or "" for t in si.iter(tag + "t"))
               for si in ET.fromstring(archive.read("xl/sharedStrings.xml")).findall("m:si", ns)]
    table = []
    for row in ET.fromstring(archive.read("xl/worksheets/sheet1.xml")).iter(tag + "row"):
        values = {}
        for cell in row.findall("m:c", ns):
            value = cell.find("m:v", ns)
            if value is not None:
                column = re.match(r"[A-Z]+", cell.get("r")).group()
                values[column] = strings[int(value.text)] if cell.get("t") == "s" else value.text
        table.append(values)
    header = table[0]
    columns = sorted(header, key=lambda column: (len(column), column))
    return [{header[column]: row.get(column, "") for column in columns} for row in table[1:]]


def _atwater(rows: list[dict]) -> float:
    """Median of kcal / (9·fat + 4·carb + 4·protein): close to 1 when the energy is in kcal."""
    ratios = sorted(float(r["total_calories"]) / atwater for r in rows
                    if (atwater := 9 * float(r["total_fat"]) + 4 * float(r["total_carb"]) + 4 * float(r["total_protein"])) > 1)
    return round(ratios[len(ratios) // 2], 3) if ratios else float("nan")


def _medians(rows: list[dict]) -> dict:
    out = {}
    for source in sorted({row["source"] for row in rows}):
        values = [row for row in rows if row["source"] == source]
        out[source] = {name: round(sorted(float(r[name]) for r in values)[len(values) // 2], 1) for name in TARGET_NAMES}
    return out


# --- loading ------------------------------------------------------------------------------------------------------


def _manifest(root: Path) -> list[tuple[DishRecord, dict]]:
    path = root / MANIFEST
    if not path.is_file():
        raise Nutrition5kError(f"{path} is missing; run `nutrition5k unified-build`")
    records = []
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            record = DishRecord(row["sample_id"], *(float(row[name]) for name in TARGET_NAMES), image=root / row["image"])
            if row["views"]:
                record = replace(record, views=tuple(root / view for view in row["views"].split(";")))
            records.append((record, row))
    return records


def _nvreal_split(root: Path) -> dict[str, str]:
    """NV-Real sample id → "train" or "validation", from its own split by dish."""
    path = root / NVREAL_SPLIT
    if not path.is_file():
        raise Nutrition5kError(f"{path} is missing; run `nutrition5k unified-build`")
    with path.open(newline="", encoding="utf-8") as handle:
        return {f"nvreal_{Path(row['file_name']).stem}": {"Train": "train", "Val": "validation"}[row["category"]]
                for row in csv.DictReader(handle)}


def _pilot(records: tuple[DishRecord, ...], split: str) -> tuple[DishRecord, ...]:
    """A fixed small subset, ranked by sha256 like the Nutrition5k pilot."""
    ranked = sorted(records, key=lambda r: hashlib.sha256(f"{PILOT_SEED}:unified:{split}:{r.dish_id}".encode()).digest())
    return tuple(sorted(ranked[:PILOT_SIZES.get(split, 8)], key=lambda r: r.dish_id))
