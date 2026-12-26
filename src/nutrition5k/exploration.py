"""Exploration of the three datasets of the report: Nutrition5k (overhead), OmniFood8K and NutritionVerse-Real.

Labels, ingredients, splits and what the photos look like, computed from the files under ``data/``; nothing is
trained. Each ``figure_*`` writes one PDF under ``outputs/memoria/figures`` and returns the numbers it draws, so
that ``notebooks/unified/exploration.ipynb`` shows every number the report quotes. Figure text is in Spanish.
The look of the figures (``style``, colours, ``save``) is the report's, taken from ``memoria``.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from . import memoria as M
from .dataset import METADATA_FILES
from .results import OUTPUTS, TARGETS
from .unified import NVREAL_ROOT

CACHE = OUTPUTS / "memoria"
SATURATION, DARK = 0.2, 0.35  # a pixel is coloured above this HSV saturation or below this value (extra_info.py)
WHITE = 0.6  # a pixel without colour at least this bright is plate (or white table)
BELOW_PLATE = 0.01  # m under the plate's white surface that still counts as plate: its centre is lower than its rim
SIZE = 224  # the photos are measured at the size the models receive
BACKBONE = "vit_small_patch14_reg4_dinov2.lvd142m"  # DINOv2-S as published, before any training on food
ENERGY = {"total_fat": 9.0, "total_carb": 4.0, "total_protein": 4.0}  # kcal per gram (Atwater general factors)


# ---------------------------------------------------------------------------------------------------------------
# Labels
# ---------------------------------------------------------------------------------------------------------------

def labels(root: Path = M.UNIFIED) -> pd.DataFrame:
    """One row per photo: the manifest, NutritionVerse-Real with its own split (train/validation) instead of
    ``test``, kcal per gram, the share of the 9-4-4 energy that comes from each macronutrient and the declared
    energy divided by that 9-4-4 energy."""
    table = pd.read_csv(root / "manifest.csv", index_col="sample_id")
    split = pd.read_csv(root / "nvreal_split.csv")
    split.index = "nvreal_" + split.file_name.str.removesuffix(".jpg")
    nvreal = table.source == "nvreal"
    table.loc[nvreal, "split"] = split.category.loc[table.index[nvreal]].map(
        {"Train": "train", "Val": "validation"}).to_numpy()
    atwater = sum(factor * table[name] for name, factor in ENERGY.items())
    table["kcal/g"] = table.total_calories / table.total_mass
    table["atwater"] = table.total_calories / atwater.where(atwater > 0)
    for name, factor in ENERGY.items():
        table[name.replace("total_", "share_")] = factor * table[name] / atwater.where(atwater > 0)
    return table


def dishes(table: pd.DataFrame) -> pd.DataFrame:
    """One row per labelled dish: NutritionVerse-Real has several photos of each dish with the same labels, the
    other two datasets one label per photo."""
    nvreal = table.source == "nvreal"
    return pd.concat([table[~nvreal], table[nvreal].drop_duplicates("group")])


def quantile_table(table: pd.DataFrame) -> pd.DataFrame:
    """Per dataset, over dishes: how many, and the median, quartiles and 5th-95th percentiles of the five targets
    and of the energy density; the share of dishes with no fat, no carbohydrate or no protein."""
    rows = {}
    for source, part in dishes(table).groupby("source"):
        row = {"fotos": int((table.source == source).sum()), "platos": len(part),
               "grupos": part.group.nunique()}
        for name in (*TARGETS, "kcal/g"):
            q = part[name].quantile([0.05, 0.25, 0.5, 0.75, 0.95])
            label = M.SPANISH.get(name, name)
            row |= {f"{label} p5": q[0.05], f"{label} p25": q[0.25], f"{label} mediana": q[0.5],
                    f"{label} p75": q[0.75], f"{label} p95": q[0.95]}
        row |= {f"% sin {M.SPANISH[name]}": 100 * float((part[name] == 0).mean()) for name in ENERGY}
        rows[M.DATASETS[source]] = row
    return pd.DataFrame(rows)[list(M.DATASETS.values())]


def composition(table: pd.DataFrame) -> pd.DataFrame:
    """Per dataset, over dishes: mean share (%) of the 9-4-4 energy from fat, carbohydrate and protein, the share
    of dishes dominated by one macronutrient (more than half of the energy) and how spread the mix is (mean
    distance of a dish to the dataset's mean mix, in share points)."""
    shares = ["share_fat", "share_carb", "share_protein"]
    rows = {}
    for source, part in dishes(table).groupby("source"):
        mix = part[shares].dropna()
        centre = mix.mean()
        rows[M.DATASETS[source]] = {
            "% kcal grasa": 100 * centre.share_fat, "% kcal carbohidratos": 100 * centre.share_carb,
            "% kcal proteína": 100 * centre.share_protein,
            "% platos > 50 % grasa": 100 * float((mix.share_fat > 0.5).mean()),
            "% platos > 50 % carbohidratos": 100 * float((mix.share_carb > 0.5).mean()),
            "% platos > 50 % proteína": 100 * float((mix.share_protein > 0.5).mean()),
            "dispersión (puntos)": 100 * float(np.sqrt(((mix - centre) ** 2).sum(axis=1)).mean())}
    return pd.DataFrame(rows)[list(M.DATASETS.values())]


def consistency(table: pd.DataFrame) -> pd.DataFrame:
    """Declared energy against 9·fat + 4·carbohydrate + 4·protein, per dataset over dishes with at least 20 kcal:
    median and 5th-95th percentiles of the ratio and the share of dishes within 10 % and outside 25 %."""
    rows = {}
    for source, part in dishes(table).groupby("source"):
        ratio = part.atwater[part.total_calories >= 20].dropna()
        rows[M.DATASETS[source]] = {"platos": len(ratio), "mediana": ratio.median(), "p5": ratio.quantile(0.05),
                                    "p95": ratio.quantile(0.95),
                                    "% dentro del ±10 %": 100 * float(((ratio - 1).abs() <= 0.10).mean()),
                                    "% fuera del ±25 %": 100 * float(((ratio - 1).abs() > 0.25).mean())}
    return pd.DataFrame(rows)[list(M.DATASETS.values())]


def split_balance(table: pd.DataFrame) -> pd.DataFrame:
    """Are the parts of each dataset alike? Per dataset and part: photos, groups, median mass and calories, and the
    Kolmogorov-Smirnov distance of its mass and calories to the dataset's training part (0: same distribution)."""
    rows = []
    for source, name in M.DATASETS.items():
        whole = table[table.source == source]
        train = whole[whole.split == "train"]
        for split in ("train", "validation", "test"):
            part = whole[whole.split == split]
            if part.empty:
                continue
            rows.append({"conjunto": name, "parte": split, "fotos": len(part), "grupos": part.group.nunique(),
                         "masa mediana": part.total_mass.median(), "kcal mediana": part.total_calories.median(),
                         "KS masa": ks(part.total_mass, train.total_mass),
                         "KS kcal": ks(part.total_calories, train.total_calories)})
    return pd.DataFrame(rows).set_index(["conjunto", "parte"])


def nvreal_foods(raw: Path = NVREAL_ROOT) -> pd.DataFrame:
    """The foods of every photographed NutritionVerse-Real dish with their weight, one row per food, from its
    metadata."""
    metadata = pd.read_csv(raw / "nutritionverse_dish_metadata3.csv", index_col="dish_id")
    metadata.index = "nvreal_dish_" + metadata.index.astype(str)
    photographed = labels().query("source == 'nvreal'")["group"].unique()
    return pd.concat([metadata.loc[photographed, [f"food_item_type_{slot}", f"food_weight_g_{slot}"]].set_axis(
        ["alimento", "gramos"], axis=1) for slot in range(1, 8)]).dropna()


def nvreal_servings(raw: Path = NVREAL_ROOT) -> pd.Series:
    """What NutritionVerse-Real is made of: how many different foods and servings (food and weight) its photographed
    dishes combine, and how many of the servings of validation are in no train dish."""
    servings = nvreal_foods(raw)
    dishes = labels().query("source == 'nvreal'").drop_duplicates("group").set_index("group")
    mass = servings.groupby(level=0)["gramos"].sum()
    train, validation = ({tuple(row) for row in servings[servings.index.map(dishes["split"]) == part].to_numpy()}
                         for part in ("train", "validation"))
    return pd.Series({
        "platos con foto": len(dishes), "alimentos distintos": servings["alimento"].nunique(),
        "raciones distintas (alimento y peso)": len(servings.drop_duplicates()),
        "raciones de validación que no están en entrenamiento": len(validation - train),
        "platos cuya masa es la suma de sus raciones": int((mass - dishes["total_mass"]).abs().lt(0.6).sum())})


def ks(a, b) -> float:
    """Kolmogorov-Smirnov distance: the largest gap between the two empirical distribution functions."""
    a, b = np.sort(np.asarray(a, dtype=float)), np.sort(np.asarray(b, dtype=float))
    grid = np.concatenate([a, b])
    return float(np.abs(np.searchsorted(a, grid, side="right") / len(a)
                        - np.searchsorted(b, grid, side="right") / len(b)).max())


# ---------------------------------------------------------------------------------------------------------------
# Nutrition5k: every metadata dish, the excluded ones and the ingredients
# ---------------------------------------------------------------------------------------------------------------

def ingredient_table(data: Path = M.DATA) -> pd.DataFrame:
    """Every ingredient of every Nutrition5k metadata dish: dish, name, grams, kcal, fat, carbohydrate, protein."""
    rows = []
    for file in METADATA_FILES:
        with (data / file).open(newline="", encoding="utf-8") as handle:
            for row in csv.reader(handle):
                for i in range(6, len(row) - 6, 7):
                    rows.append((row[0], row[i + 1], *map(float, row[i + 2:i + 7])))
    return pd.DataFrame(rows, columns=["dish_id", "ingrediente", "gramos", "kcal", "grasa", "carbohidratos",
                                       "proteína"])


def metadata_labels(data: Path = M.DATA) -> pd.DataFrame:
    """The five targets of the 5,006 metadata dishes, the declared / 9-4-4 energy ratio, the sum of ingredient
    grams over the dish mass and why a dish is excluded (empty when it is kept)."""
    targets, _ = M.metadata(data)
    grams = ingredient_table(data).groupby("dish_id").gramos.sum()
    atwater = sum(factor * targets[name] for name, factor in ENERGY.items())
    reasons = pd.read_csv(data / "excluded_dishes.csv", index_col="dish_id").reasons
    return targets.assign(atwater=targets.total_calories / atwater.where(atwater > 0),
                          gramos=grams.reindex(targets.index) / targets.total_mass.where(targets.total_mass > 0),
                          **{"kcal/g": targets.total_calories / targets.total_mass.where(targets.total_mass > 0)},
                          motivo=reasons.reindex(targets.index).fillna(""))


def ingredient_summary(table: pd.DataFrame, used: pd.Index) -> dict:
    """Ingredients of the dishes the report uses (``used``): how many per dish, how long the tail is, which carry
    the mass and which the calories, and in how many dishes the calories come from an ingredient that weighs little.
    """
    table = table[table.dish_id.isin(used)]
    per_dish = table.groupby("dish_id")
    count = per_dish.size()
    totals = table.groupby("ingrediente")[["gramos", "kcal"]].sum()
    shares = 100 * totals / totals.sum()
    shares["platos"] = table.groupby("ingrediente").dish_id.nunique()
    shares["kcal/g"] = totals.kcal / totals.gramos
    by_kcal = shares.sort_values("kcal", ascending=False)
    heaviest = table.loc[per_dish.gramos.idxmax()].set_index("dish_id")
    richest = table.loc[per_dish.kcal.idxmax()].set_index("dish_id")
    dish = per_dish[["gramos", "kcal"]].sum()
    light = table.merge(dish, left_on="dish_id", right_index=True, suffixes=("", "_plato"))
    light = light[light.gramos < 0.10 * light.gramos_plato]
    hidden = (light.groupby("dish_id").kcal.sum() / dish.kcal.where(dish.kcal > 0)).reindex(dish.index).fillna(0)
    return {
        "platos": len(count), "ingredientes distintos": len(shares),
        "ingredientes por plato (mediana)": float(count.median()),
        "ingredientes por plato (p95)": float(count.quantile(0.95)),
        "% platos con un solo ingrediente": 100 * float((count == 1).mean()),
        "ingredientes en menos de 10 platos": int((shares.platos < 10).sum()),
        "ingredientes que suman el 80 % de las kcal": int((by_kcal.kcal.cumsum() < 80).sum() + 1),
        "ingredientes que suman el 80 % de la masa": int(
            (shares.sort_values("gramos", ascending=False).gramos.cumsum() < 80).sum() + 1),
        "% platos donde el que más calorías da no es el que más pesa": 100 * float(
            (heaviest.ingrediente != richest.ingrediente.reindex(heaviest.index)).mean()),
        "% kcal de ingredientes que pesan < 10 % del plato (mediana)": 100 * float(hidden.median()),
        "% platos con > 25 % de kcal en ingredientes que pesan < 10 %": 100 * float((hidden > 0.25).mean()),
        "tabla": shares, "por plato": count, "ocultas": hidden}


def _weighted_pmae(frames: list[pd.DataFrame], true: pd.DataFrame, weights=None) -> float:
    """Mean PMAE (%) over the five targets, mean of the seeds, with a weight per dish."""
    weights = np.ones(len(true)) if weights is None else np.asarray(weights, dtype=float)
    return float(np.mean([[100 * (weights * (frame.loc[true.index, target] - true[target]).abs()).sum()
                           / (weights * true[target]).sum() for target in TARGETS] for frame in frames]))


def split_difficulty(model: str = "dinov2_l", edges=(0, 1, 4, 9, 14, 100)) -> pd.DataFrame:
    """Does the make-up of the Nutrition5k validation and test explain that test scores better? Dishes by their
    number of ingredients: share of each part in every band and the model's mean PMAE there (mean of three seeds).
    The last row gives the validation error with its bands reweighted to the shares of the test."""
    table = labels().query("source == 'nutrition5k'")
    count = ingredient_table().groupby("dish_id").size()
    parts = {}
    for split, name in (("val", "validación"), ("test", "prueba")):
        frames = M.predictions(split, [model])[model]
        true = table.loc[frames[0].index]
        parts[name] = (frames, true, pd.cut(count.reindex(true.index), list(edges)))
    rows = {}
    for band in parts["prueba"][2].cat.categories:
        label = f"{band.left + 1}" if band.right == band.left + 1 else (
            f"{band.left + 1} o más" if band.right >= 100 else f"{band.left + 1}–{band.right}")
        rows[label] = {}
        for name, (frames, true, bands) in parts.items():
            inside = (bands == band).to_numpy()
            rows[label] |= {f"% {name}": 100 * float(inside.mean()), f"PMAE {name}": _weighted_pmae(frames, true[inside])}
    out = pd.DataFrame(rows).T
    frames, true, bands = parts["validación"]
    shares = pd.Series((out["% prueba"] / out["% validación"]).to_numpy(), index=bands.cat.categories)
    out.loc["todos"] = {"% validación": 100.0, "% prueba": 100.0, "PMAE validación": _weighted_pmae(frames, true),
                        "PMAE prueba": _weighted_pmae(*parts["prueba"][:2])}
    out.loc["validación con el reparto de la prueba", "PMAE validación"] = _weighted_pmae(
        frames, true, shares.reindex(bands).to_numpy())
    return out


def split_gap(models=("v2", "dinov2_s", "dinov2_l"), draws: int = 10000, seed: int = 0) -> pd.DataFrame:
    """Is the gap between the Nutrition5k validation and test errors more than chance? Bootstrap of the difference
    of mean PMAE (validation minus test), resampling whole physical plates in each part; errors are the per-dish
    absolute errors averaged over the three seeds, as in the report's intervals."""
    table = labels().query("source == 'nutrition5k'")
    rng = np.random.default_rng(seed)
    rows = {}
    for model in models:
        sums = {}
        for split in ("val", "test"):
            frames = M.predictions(split, [model])[model]
            true = table.loc[frames[0].index]
            errors = sum((frame.loc[true.index] - true[list(TARGETS)]).abs() for frame in frames) / len(frames)
            sums[split] = (errors.groupby(true.group).sum().to_numpy(), true.groupby("group")[list(TARGETS)].sum().to_numpy())

        def pmae(split, picks):
            errors, truth = sums[split]
            return (100 * errors[picks].sum(-2) / truth[picks].sum(-2)).mean(-1)

        gap = np.array([pmae("val", rng.integers(0, len(sums["val"][0]), len(sums["val"][0])))
                        - pmae("test", rng.integers(0, len(sums["test"][0]), len(sums["test"][0])))
                        for _ in range(draws)])
        rows[M.NAMES[model]] = {"platos físicos en validación": len(sums["val"][0]),
                                "platos físicos en prueba": len(sums["test"][0]),
                                "validación": float(pmae("val", slice(None))), "prueba": float(pmae("test", slice(None))),
                                "diferencia": float(pmae("val", slice(None)) - pmae("test", slice(None))),
                                "IC 95 % inferior": float(np.percentile(gap, 2.5)),
                                "IC 95 % superior": float(np.percentile(gap, 97.5))}
    return pd.DataFrame(rows)


def oil_effect(models=("v2", "dinov2_s", "dinov2_l"), share: float = 0.15) -> pd.DataFrame:
    """Olive oil is the ingredient that gives most calories in Nutrition5k and a photo barely shows it. Per model
    (mean of three seeds, test): PMAE of fat and of calories in the dishes with and without oil, and the fat the
    model predicts over the real one where oil gives more than ``share`` of the calories. An association: the
    dishes with oil also have more ingredients."""
    table = labels().query("source == 'nutrition5k'")
    oil = ingredient_table().query("ingrediente == 'olive oil'").groupby("dish_id").kcal.sum()
    rows = {}
    for model in models:
        predicted = M.seed_mean(M.predictions("test", [model])[model])
        true = table.loc[predicted.index]
        kcal = oil.reindex(true.index).fillna(0)
        groups = {"sin aceite": (kcal == 0).to_numpy(), "con aceite": (kcal > 0).to_numpy(),
                  "aceite > 15 % kcal": (kcal > share * true.total_calories).to_numpy()}
        row = {}
        for name, inside in groups.items():
            row[f"platos · {name}"] = int(inside.sum())
            for target in ("total_fat", "total_calories"):
                row[f"PMAE {M.SPANISH[target]} · {name}"] = float(
                    100 * (predicted[target][inside] - true[target][inside]).abs().sum() / true[target][inside].sum())
            row[f"grasa predicha / real · {name}"] = float(predicted.total_fat[inside].sum() / true.total_fat[inside].sum())
        rows[M.NAMES[model]] = row
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------
# The photos: apparent size of the food, brightness, and where a pretrained model places them
# ---------------------------------------------------------------------------------------------------------------

def coloured(hsv: np.ndarray, saturation: float = SATURATION) -> np.ndarray:
    """Pixels that are not white plate, table or grey shadow: saturated, or dark."""
    return (hsv[..., 1] > saturation) | (hsv[..., 2] < DARK)


def white_region(hsv: np.ndarray) -> np.ndarray:
    """The plate of a photo taken on a dark table: the convex hull of the largest connected group of bright
    pixels without colour."""
    from scipy import ndimage
    from scipy.spatial import ConvexHull, QhullError

    groups, count = ndimage.label((hsv[..., 1] <= SATURATION) & (hsv[..., 2] >= WHITE))
    if count == 0:
        return np.zeros(hsv.shape[:2], dtype=bool)
    plate = groups == 1 + np.bincount(groups.ravel())[1:].argmax()
    rows, columns = np.nonzero(plate & ~ndimage.binary_erosion(plate))
    try:
        hull = ConvexHull(np.column_stack([columns, rows]))
    except (QhullError, ValueError):
        return plate
    canvas = Image.new("L", plate.shape[::-1])
    ImageDraw.Draw(canvas).polygon([tuple(point) for point in hull.points[hull.vertices]], fill=1)
    return np.asarray(canvas, dtype=bool) | plate


def depth_region(folder: Path, hsv: np.ndarray) -> np.ndarray | None:
    """The plate and what lies on it in a Nutrition5k photo, from its depth map: the pixels no lower than
    ``BELOW_PLATE`` under the plate's white surface, which drops the tray, the scale and the table.

    As in ``extra_info.dish_volume``, the plate can only be at least 1 cm above the support (the farthest 5 % of
    the crop), and its surface is the median depth of the white pixels there. At the size the models receive;
    ``None`` when the dish has no depth map."""
    from .dataset import CROP_BOX
    from .extra_info import fill_holes, read_depth

    if not (folder / "depth_raw.png").is_file():
        return None
    x0, y0, side = CROP_BOX
    step = side // SIZE
    depth = fill_holes(read_depth(folder / "depth_raw.png")[0][y0:y0 + side, x0:x0 + side])[::step, ::step]
    valid = depth > 0
    raised = valid & (depth < np.percentile(depth[valid], 95) - 0.01)
    white = raised & (hsv[..., 1] <= SATURATION) & (hsv[..., 2] >= WHITE)
    if white.mean() < 0.02:  # the food hides the plate
        return raised
    return valid & (depth < np.median(depth[white]) + BELOW_PLATE)


def food_share(hsv: np.ndarray, region: np.ndarray, saturation: float = SATURATION) -> float:
    """Share of the frame that is food: the coloured pixels inside the plate region. No dataset has a food
    segmentation, so white food (rice, egg white) is missed in the three alike, and a patterned plate counts."""
    return float((coloured(hsv, saturation) & region).mean())


def photo_measures(root: Path = M.UNIFIED, data: Path = M.DATA, saturation: float = SATURATION) -> pd.DataFrame:
    """Per photo of the manifest, at the size the models receive: share of the frame that is food and that is plate
    region, and the mean brightness, saturation, red, green and blue of the frame.

    The plate region is found with what each camera gives: the depth map in Nutrition5k (``depth_region``), the
    white plate on the dark table in NutritionVerse-Real (``white_region``), and the whole frame in OmniFood8K,
    whose table is white and empty. ``comida (solo color)`` is the food share with ``white_region`` in every
    dataset, to check the colour-only region against the depth one on Nutrition5k. Cached under
    ``outputs/memoria``; a ``saturation`` other than the default gets its own cache (``mask_sensitivity``)."""
    from .dataset import OVERHEAD_DIR

    cache = CACHE / ("exploration-photos.csv" if saturation == SATURATION else f"exploration-photos-s{saturation:g}.csv")
    if cache.is_file():
        return pd.read_csv(cache, index_col="sample_id")
    manifest = pd.read_csv(root / "manifest.csv", index_col="sample_id")
    rows = {}
    for sample, source, path in zip(manifest.index, manifest.source, manifest.image):
        with Image.open(root / path) as image:
            image = image.convert("RGB").resize((SIZE, SIZE), Image.Resampling.BICUBIC)
        rgb = np.asarray(image, dtype=np.float32) / 255
        hsv = np.asarray(image.convert("HSV"), dtype=np.float32) / 255
        colour_only = white_region(hsv)
        region = {"nutrition5k": lambda: depth_region(data / OVERHEAD_DIR / sample, hsv),
                  "omni": lambda: np.ones((SIZE, SIZE), dtype=bool), "nvreal": lambda: colour_only}[source]()
        if region is None:  # four Nutrition5k dishes have no depth map
            continue
        rows[sample] = {"comida": food_share(hsv, region, saturation), "plato": float(region.mean()),
                        "comida (solo color)": food_share(hsv, colour_only, saturation),
                        "brillo": float(hsv[..., 2].mean()), "saturación": float(hsv[..., 1].mean()),
                        "rojo": float(rgb[..., 0].mean()), "verde": float(rgb[..., 1].mean()),
                        "azul": float(rgb[..., 2].mean())}
    table = pd.DataFrame.from_dict(rows, orient="index").rename_axis("sample_id")
    CACHE.mkdir(parents=True, exist_ok=True)
    table.to_csv(cache)
    return table


def camera_features(count: int = 3000, root: Path = M.UNIFIED) -> dict:
    """Features of DINOv2-S as published (no training on food) for at most ``count`` photos of each dataset (seeded
    draw): the class token and the mean patch token, as the report's ViT heads read them. Returns the sample ids
    and a 768-column array. Cached under ``outputs/memoria``; the only step here that needs torch."""
    cache = CACHE / f"exploration-dinov2_s-{count}.npz"
    if cache.is_file():
        return dict(np.load(cache, allow_pickle=False))
    import timm
    import torch
    from timm.data import resolve_model_data_config

    torch.set_num_threads(6)
    net = timm.create_model(BACKBONE, pretrained=True, num_classes=0, img_size=SIZE).eval()
    data = resolve_model_data_config(net)
    mean, std = (torch.tensor(data[key]).view(1, 3, 1, 1) for key in ("mean", "std"))
    manifest = pd.read_csv(root / "manifest.csv", index_col="sample_id")
    photos = pd.concat([part.sample(min(count, len(part)), random_state=0)
                        for _, part in manifest.groupby("source")])
    features = []
    for start in range(0, len(photos), 32):
        batch = np.stack([np.asarray(Image.open(root / path).convert("RGB").resize(
            (SIZE, SIZE), Image.Resampling.BICUBIC), dtype=np.float32) / 255
            for path in photos.image.iloc[start:start + 32]]).transpose(0, 3, 1, 2)
        with torch.no_grad():
            tokens = net.forward_features((torch.from_numpy(batch) - mean) / std)
        features.append(torch.cat([tokens[:, 0], tokens[:, net.num_prefix_tokens:].mean(1)], dim=1).numpy())
    out = {"sample_id": photos.index.to_numpy(dtype=str), "features": np.concatenate(features)}
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **out)
    return out


# ---------------------------------------------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------------------------------------------

HEIGHT = np.sqrt(3) / 2


def _triangle(axis) -> None:
    """An empty ternary plot: fat on top, carbohydrate at the left corner, protein at the right one; dashed lines
    where a macronutrient gives half of the energy."""
    axis.plot([0, 1, 0.5, 0], [0, 0, HEIGHT, 0], color=M.MUTED, linewidth=0.7)
    for level in (0.25, 0.5, 0.75):
        for start, end in (((level / 2, level * HEIGHT), (1 - level / 2, level * HEIGHT)),
                           ((1 - level, 0), ((1 - level) / 2, (1 - level) * HEIGHT)),
                           ((level, 0), (0.5 + level / 2, (1 - level) * HEIGHT))):
            axis.plot(*zip(start, end), color=M.MUTED if level == 0.5 else M.GRID,
                      linewidth=0.5, linestyle=(0, (3, 2)) if level == 0.5 else "-", zorder=1)
    axis.set(xlim=(-0.08, 1.08), ylim=(-0.2, HEIGHT + 0.1), aspect="equal")
    axis.axis("off")


def figure_composition() -> pd.DataFrame:
    """What kind of food each dataset holds: every dish placed by the share of its energy (9-4-4) that comes from
    fat, carbohydrate and protein, with the dataset's mean mix (white dot). Next to each corner, the share of dishes
    that take more than half of their energy from that macronutrient."""
    M.style()
    table = dishes(labels()).dropna(subset=["share_fat"])
    summary = composition(table)
    figure, axes = plt.subplots(1, 3, figsize=(M.WIDTH, 2.35))
    for axis, (source, name) in zip(axes, M.DATASETS.items()):
        part = table[table.source == source]
        many = len(part) > 1000
        _triangle(axis)
        axis.scatter(part.share_protein + part.share_fat / 2, part.share_fat * HEIGHT, s=2 if many else 7,
                     color=M.DATASET_COLOURS[source], alpha=0.18 if many else 0.6, linewidth=0, rasterized=True,
                     zorder=2)
        centre = part[["share_fat", "share_carb", "share_protein"]].mean()
        axis.scatter(centre.share_protein + centre.share_fat / 2, centre.share_fat * HEIGHT, s=32, color="white",
                     edgecolor=M.INK, linewidth=1.1, zorder=4)
        axis.set_title(f"{name}\n{M.thousands(len(part))} platos", loc="center", linespacing=1.2)
        for x, y, align, vertical, label, column in (
                (0.5, HEIGHT + 0.02, "center", "bottom", "grasa", "% platos > 50 % grasa"),
                (-0.06, -0.035, "left", "top", "carboh.", "% platos > 50 % carbohidratos"),
                (1.06, -0.035, "right", "top", "proteína", "% platos > 50 % proteína")):
            axis.text(x, y, f"{label} {M.comma(summary.loc[column, name], 0)} %", ha=align, va=vertical, fontsize=8.5)
    figure.subplots_adjust(wspace=0.02, left=0.0, right=1.0)
    M.save(figure, "composicion-conjuntos")
    return summary


def figure_ingredients(count: int = 9) -> dict:
    """Nutrition5k, the dishes of the overhead split: how many ingredients a dish has, and every ingredient by its
    share of all the mass and of all the calories, with the ones that give most calories named."""
    M.style()
    summary = ingredient_summary(ingredient_table(), labels().query("source == 'nutrition5k'").index)
    per_dish, table = summary["por plato"], summary["tabla"].sort_values("kcal", ascending=False)
    figure, (left, right) = plt.subplots(1, 2, figsize=(M.WIDTH, 2.9), layout="constrained",
                                         gridspec_kw={"width_ratios": [1, 1.35], "wspace": 0.06})
    colour = M.DATASET_COLOURS["nutrition5k"]
    counts = per_dish.clip(upper=25).value_counts().sort_index()
    left.bar(counts.index, 100 * counts / len(per_dish), width=0.8, color=colour)
    left.set(xlabel="ingredientes en el plato", ylabel="platos (%)", title="(a) Ingredientes por plato")
    left.set_xticks([1, 5, 10, 15, 20, 25], ["1", "5", "10", "15", "20", "25+"])
    left.grid(axis="x", visible=False)
    limit = 8.6
    for density, x in ((9, 0.72), (2, 4.6), (0.5, 4.8)):  # kcal per gram: a constant density is a straight line
        slope = density * table.gramos.sum() / (table["kcal/g"] * table.gramos).sum()
        right.plot([0, limit], [0, slope * limit], color=M.GRID, linewidth=0.9, zorder=1)
        right.text(x, slope * x + 0.12, f"{M.comma(density, 1 if density < 1 else 0)} kcal/g", fontsize=8, color=M.MUTED,
                   ha="right" if density == 9 else "center", va="bottom",
                   rotation=np.degrees(np.arctan(slope * 0.83)) if density != 9 else 78, rotation_mode="anchor")
    named = [*table.head(count).index, "egg whites", "broccoli"]
    rest = table.drop(index=named)
    right.scatter(rest.gramos, rest.kcal, s=9, color=M.GREY, linewidth=0, zorder=2)
    right.scatter(table.loc[named].gramos, table.loc[named].kcal, s=24, color=colour, edgecolor="white", linewidth=0.6,
                  zorder=3)
    for name in named:
        below = name in ("sausage", "salmon", "beef")
        side = "right" if name == "egg whites" else "left"
        right.annotate(M.INGREDIENTES.get(name, name), (table.gramos[name], table.kcal[name]),
                       xytext=(5 if side == "left" else 0, (-5 if below else 1) if side == "left" else 8),
                       textcoords="offset points", fontsize=8.5, va="center", ha="left" if side == "left" else "center")
    right.set(xlim=(0, 7), ylim=(0, limit), xlabel="parte de la masa total (%)", ylabel="parte de las calorías totales (%)",
              title="(b) Masa y calorías de cada ingrediente")
    right.grid(visible=False)
    M.save(figure, "ingredientes-calorias")
    return {key: value for key, value in summary.items() if key not in ("por plato", "ocultas")}


def figure_label_quality() -> dict:
    """Are the labels coherent? (a) Declared energy over 9·fat + 4·carbohydrate + 4·protein in each dataset.
    (b) The 5,006 Nutrition5k dishes by the sum of their ingredient grams over their mass and by their mass, with the
    21 excluded ones marked by the rule that catches them."""
    M.style()
    table, meta = dishes(labels()), metadata_labels()
    figure = plt.figure(figsize=(M.WIDTH, 2.75), layout="constrained")
    grid = figure.add_gridspec(3, 2, width_ratios=[1, 1.25], wspace=0.07)
    bins = np.linspace(0.7, 1.2, 41)
    axis = None
    for row, (source, name) in enumerate(M.DATASETS.items()):
        axis = figure.add_subplot(grid[row, 0], sharex=axis)
        ratio = table.atwater[(table.source == source) & (table.total_calories >= 20)].dropna()
        share, edges = np.histogram(ratio.clip(0.7, 1.2), bins=bins)
        axis.axvspan(0.9, 1.1, color=M.BAND, linewidth=0)
        axis.bar(edges[:-1], 100 * share / share.sum(), width=np.diff(edges), align="edge",
                 color=M.DATASET_COLOURS[source], linewidth=0)
        axis.text(0.705, 0.94, name, transform=axis.get_xaxis_transform(), va="top", fontsize=8.5)
        axis.set(xlim=(0.7, 1.2), yticks=[])
        axis.spines["left"].set_visible(False)
        axis.grid(visible=False)
        axis.tick_params(axis="x", labelbottom=row == 2)
        axis.xaxis.set_major_formatter(lambda value, _: M.comma(value))
        if row == 0:
            axis.set_title("(a) Calorías declaradas y calculadas")
    axis.set_xlabel("kcal declaradas / kcal calculadas")
    right = figure.add_subplot(grid[:, 1])
    kept = meta[meta.motivo == ""]
    manual = meta.motivo.str.startswith("images")
    heavy = meta.motivo.str.contains("an ingredient over 1500 g") & ~meta.motivo.str.contains("differ")
    sums = (meta.motivo != "") & ~manual & ~heavy
    right.scatter(kept.gramos, kept.total_mass, s=3, color=M.GREY, alpha=0.35, linewidth=0, rasterized=True)
    for mask, marker, label in ((sums, "x", "la suma no cuadra"), (heavy, "^", "un ingrediente de más de 1.500 g"),
                                (manual, "o", "a mano (la foto no es comida)")):
        part = meta[mask]
        face = {} if marker == "x" else {"facecolor": "white"}
        right.scatter(part.gramos, part.total_mass, s=26, marker=marker, zorder=3, linewidth=1.2, label=f"{label}: {len(part)}",
                      **({"color": M.INK} if marker == "x" else {"edgecolor": M.INK, **face}))
    right.set(xscale="log", yscale="log", xlabel="suma de los ingredientes / masa del plato",
              ylabel="masa del plato (g)", title="(b) Platos excluidos de Nutrition5k", xlim=(0.008, 200), ylim=(0.7, 200000))
    right.set_xticks([0.01, 0.1, 1, 10, 100], ["0,01", "0,1", "1", "10", "100"])
    right.set_yticks([1, 10, 100, 1000, 10000], ["1", "10", "100", "1.000", "10.000"])
    right.minorticks_off()
    right.legend(loc="upper left", handletextpad=0.1, borderaxespad=0.1, labelspacing=0.3, fontsize=8.5)
    M.save(figure, "calidad-etiquetas")
    return {"coherencia": consistency(labels()), "excluidos": meta[meta.motivo != ""]}


# ---------------------------------------------------------------------------------------------------------------
# Apparent size, simple cues and the map of the three cameras
# ---------------------------------------------------------------------------------------------------------------

REPORT_PARTS = {"nutrition5k": "test", "omni": "test", "nvreal": "validation"}  # where each dataset is reported


def sized_photos(saturation: float = SATURATION) -> pd.DataFrame:
    """Labels and photo measures of the photos with some food found (at least 0.5 % of the frame)."""
    photos = labels().join(photo_measures(saturation=saturation), how="inner")
    return photos[(photos.comida >= 0.005) & (photos.total_mass > 0)]


def _log_fit(x, y) -> tuple[float, float, float]:
    """Slope, intercept and R² of log y against log x."""
    x, y = np.log(np.asarray(x, dtype=float)), np.log(np.asarray(y, dtype=float))
    slope, intercept = np.polyfit(x, y, 1)
    return float(slope), float(intercept), float(1 - ((y - slope * x - intercept) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def apparent_size(model: str = "dinov2_s", saturation: float = SATURATION) -> pd.DataFrame:
    """What the frame says about the mass in each dataset, from the photos alone.

    Per dataset: the median share of the frame that is food, the grams behind each 1 % of the frame, and the power
    law mass = a · area^b fitted on its training photos. Then the question the report asks of the trained model:
    a rule that only looks at the area, fitted on the Nutrition5k training photos, predicts what share of the true
    mass on the reporting part of each dataset (``regla del área``), next to what the trained Nutrition5k model
    predicts there (``modelo``, the ``zoom_sweep`` of the report at zoom 1) and the zoom that would undo the rule's
    bias, next to the zoom the report chose by trying."""
    photos = sized_photos(saturation)
    train = photos[(photos.source == "nutrition5k") & (photos.split == "train")]
    slope, intercept, _ = _log_fit(train.comida, train.total_mass)
    sweep, chosen = M.zoom_sweep(model), M.reframed(model)
    sweep = sweep[(sweep.parte == "informa") & (sweep.zoom == 1.0)].set_index("conjunto")
    rows = {}
    for source, name in M.DATASETS.items():
        whole = photos[photos.source == source]
        fit = _log_fit(whole.comida[whole.split == "train"], whole.total_mass[whole.split == "train"])
        report = whole[whole.split == REPORT_PARTS[source]]
        rule = float(np.exp(intercept + slope * np.log(report.comida)).sum() / report.total_mass.sum())
        rows[name] = {"fotos": len(whole), "% del encuadre que es comida (mediana)": 100 * whole.comida.median(),
                      "g por cada 1 % de encuadre (mediana)": float((whole.total_mass / (100 * whole.comida)).median()),
                      "exponente": fit[0], "R² (log)": fit[2],
                      "rho": M.spearman(whole.comida, whole.total_mass),
                      "regla del área: masa predicha / real": rule,
                      "modelo: masa predicha / real": float(sweep.loc[name, "masa predicha / real"]),
                      "aumento que pide la regla": rule ** (-1 / (2 * slope)),
                      "aumento elegido en la memoria": 1 / float(chosen.loc[name, "zoom elegido"])}
    table = pd.DataFrame(rows)
    table.attrs["regla"] = {"exponente": slope, "a": float(np.exp(intercept))}
    return table


def mask_check() -> dict:
    """The colour-only plate region against the depth one on Nutrition5k: rank correlation of the two food shares
    and the median of their ratio."""
    photos = sized_photos().query("source == 'nutrition5k'")
    both = photos[photos["comida (solo color)"] > 0]
    return {"fotos": len(both), "rho": M.spearman(both.comida, both["comida (solo color)"]),
            "solo color / profundidad (mediana)": float((both["comida (solo color)"] / both.comida).median())}


def simple_cues() -> pd.DataFrame:
    """How far simple cues go: R² of the logarithm of the mass, and PMAE of the mass, on the reporting part of each
    dataset (Nutrition5k test, OmniFood8K test, NutritionVerse-Real validation), from cues fitted on its training
    photos: the food area alone, the area and the frame's mean colour, and the features of DINOv2-S as published
    (ridge), next to always predicting the mean training mass. Only photos with features count. The ``entrenado``
    rows are the trained DINOv2-S (mean of three seeds) on the same Nutrition5k test dishes."""
    from sklearn.linear_model import LinearRegression, RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    def r2(real, predicted) -> float:
        return float(1 - ((real - predicted) ** 2).sum() / ((real - real.mean()) ** 2).sum())

    def pmae(real, predicted) -> float:
        return float(100 * np.abs(predicted - real).sum() / real.sum())

    cached = camera_features()
    features = pd.DataFrame(cached["features"], index=cached["sample_id"])
    photos = sized_photos()
    photos = photos[photos.index.isin(features.index)]
    colour = ["brillo", "saturación", "rojo", "verde", "azul"]
    rows = {}
    for source, name in M.DATASETS.items():
        fit = photos[(photos.source == source) & (photos.split == "train")]
        score = photos[(photos.source == source) & (photos.split == REPORT_PARTS[source])]
        row = {"fotos para ajustar": len(fit), "fotos evaluadas": len(score),
               "PMAE de masa · media de entrenamiento": pmae(score.total_mass.to_numpy(), fit.total_mass.mean())}
        for label, columns in (("área de comida", lambda part: np.log(part[["comida"]].to_numpy())),
                               ("área y color medio", lambda part: np.column_stack([np.log(part.comida), part[colour]])),
                               ("DINOv2-S sin entrenar (ridge)", lambda part: features.loc[part.index].to_numpy())):
            model = (make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 4, 11)))
                     if label.startswith("DINO") else LinearRegression())
            model.fit(columns(fit), np.log(fit.total_mass))
            predicted = model.predict(columns(score))
            row[f"R² · {label}"] = r2(np.log(score.total_mass.to_numpy()), predicted)
            row[f"PMAE de masa · {label}"] = pmae(score.total_mass.to_numpy(), np.exp(predicted))
        rows[name] = row
    table = pd.DataFrame(rows)
    test = photos[(photos.source == "nutrition5k") & (photos.split == "test")]
    trained = M.seed_mean(M.predictions("test", ["dinov2_s"])["dinov2_s"]).total_mass.loc[test.index].to_numpy()
    table.loc["R² · DINOv2-S entrenado", "Nutrition5k"] = r2(np.log(test.total_mass.to_numpy()), np.log(trained.clip(1)))
    table.loc["PMAE de masa · DINOv2-S entrenado", "Nutrition5k"] = pmae(test.total_mass.to_numpy(), trained)
    return table.sort_index(key=lambda index: index.str.startswith("PMAE"), kind="stable")


def figure_apparent_size(points: int = 1200) -> pd.DataFrame:
    """The same share of the frame is not the same food in the three cameras: (a) true mass against the share of the
    frame that is food; (b) predicted over true mass as the centre of the photo is cropped, for DINOv2-S, and what a
    rule that only reads the food area (fitted on Nutrition5k) predicts on the uncropped photos."""
    M.style()
    photos, table = sized_photos(), apparent_size()
    figure, (left, right) = plt.subplots(1, 2, figsize=(M.WIDTH, 2.95), layout="constrained",
                                         gridspec_kw={"width_ratios": [1.25, 1], "wspace": 0.05})
    for source, name in M.DATASETS.items():
        part, colour = photos[photos.source == source], M.DATASET_COLOURS[source]
        drawn = part.sample(min(points, len(part)), random_state=0)
        left.scatter(100 * drawn.comida, drawn.total_mass, s=3.5, color=colour, alpha=0.28, linewidth=0, rasterized=True)
        slope, intercept, _ = _log_fit(part.comida, part.total_mass)
        x = np.quantile(part.comida, [0.02, 0.98])
        left.plot(100 * x, np.exp(intercept + slope * np.log(x)), color="white", linewidth=3.6, zorder=3)
        left.plot(100 * x, np.exp(intercept + slope * np.log(x)), color=colour, linewidth=1.8, zorder=4, label=name)
    left.set(xscale="log", yscale="log", xlabel="parte de la foto ocupada por la comida (%)", ylabel="masa real (g)",
             title="(a) Tamaño en la foto y masa real", xlim=(0.5, 100), ylim=(8, 6500))
    left.set_xticks([1, 3, 10, 30, 100], ["1", "3", "10", "30", "100"])
    left.set_yticks([10, 30, 100, 300, 1000, 3000], ["10", "30", "100", "300", "1.000", "3.000"])
    left.minorticks_off()
    left.legend(loc="upper left", handlelength=1.4, borderaxespad=0.1, labelspacing=0.3)

    sweep, chosen = M.zoom_sweep(), M.reframed()
    sweep = sweep[sweep.parte == "informa"]
    right.axhline(1, color=M.INK, linewidth=0.7)
    for source, name in M.DATASETS.items():
        part, colour = sweep[sweep.conjunto == name], M.DATASET_COLOURS[source]
        right.plot(1 / part.zoom, part["masa predicha / real"], color=colour, marker="o", markersize=3.4, zorder=2)
        best = part[part.zoom == chosen.loc[name, "zoom elegido"]]
        right.scatter(1 / best.zoom, best["masa predicha / real"], s=75, facecolor="none", edgecolor=M.INK, linewidth=0.9,
                      zorder=3)
        right.scatter(0.93, table.loc["regla del área: masa predicha / real", name], s=26, marker="D", color="white",
                      edgecolor=colour, linewidth=1.3, zorder=3)
    right.set(xscale="log", yscale="log", xlabel="aumento de la foto (recorte central)", ylabel="masa predicha / masa real",
              title="(b) Masa predicha al ampliar", xlim=(0.86, 3.7), ylim=(0.13, 3.2))
    right.set_xticks([1, 1.54, 2, 2.5, 3.33], ["×1", "×1,5", "×2", "×2,5", "×3,3"])
    right.set_yticks([0.25, 0.5, 1, 2], ["0,25", "0,5", "1", "2"])
    right.minorticks_off()
    handles = [plt.Line2D([], [], marker="o", markersize=3.4, color=M.MUTED),
               plt.Line2D([], [], marker="D", linestyle="", markersize=4.6, color="white", markeredgecolor=M.MUTED,
                          markeredgewidth=1.3),
               plt.Line2D([], [], marker="o", linestyle="", markersize=8, color="none", markeredgecolor=M.INK,
                          markeredgewidth=0.9)]
    right.legend(handles, ["DINOv2-S", "regla del área", "aumento elegido"], loc="lower right", handlelength=1.4,
                 borderaxespad=0.1, labelspacing=0.3)
    M.save(figure, "tamano-aparente")
    return table


def camera_map(perplexity: float = 30.0) -> pd.DataFrame:
    """Two coordinates per photo with features: t-SNE of the 50 main components of the standardised DINOv2-S
    features. Cached under ``outputs/memoria``."""
    cache = CACHE / "exploration-map.csv"
    if cache.is_file():
        return pd.read_csv(cache, index_col="sample_id")
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    from sklearn.preprocessing import StandardScaler

    cached = camera_features()
    reduced = PCA(50, random_state=0).fit_transform(StandardScaler().fit_transform(cached["features"]))
    points = TSNE(perplexity=perplexity, init="pca", random_state=0).fit_transform(reduced)
    table = pd.DataFrame(points, index=pd.Index(cached["sample_id"], name="sample_id"), columns=["x", "y"])
    table.to_csv(cache)
    return table


def camera_separation(neighbours: int = 10, folds: int = 5) -> dict:
    """How apart the three cameras are for a model that has never seen these photos: accuracy of guessing the
    dataset of a photo from its nearest neighbours in the DINOv2-S features, across folds of whole groups."""
    from sklearn.model_selection import GroupKFold, cross_val_predict
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    cached = camera_features()
    table = labels().loc[cached["sample_id"]]
    guessed = cross_val_predict(make_pipeline(StandardScaler(), KNeighborsClassifier(neighbours)), cached["features"],
                                table.source, groups=table.group, cv=GroupKFold(folds))
    confusion = pd.crosstab(table.source.map(M.DATASETS), pd.Series(guessed, index=table.index).map(M.DATASETS),
                            rownames=["real"], colnames=["adivinado"])
    return {"fotos": len(table), "acierto": float((guessed == table.source).mean()), "confusión": confusion}


OMNI_FRUIT = 6632  # OmniFood8K: the scenes from this ID on are plates of whole fruit (see ``omni_blocks``)


def omni_blocks(table: pd.DataFrame) -> pd.DataFrame:
    """OmniFood8K holds two kinds of scene: cooked dishes and, from ID ``OMNI_FRUIT`` on, plates of fruit."""
    omni = table[table.source == "omni"]
    fruit = omni.index.str.removeprefix("omni_").astype(int) >= OMNI_FRUIT
    rows = {}
    for name, part in (("platos cocinados", omni[~fruit]), ("fruta", omni[fruit])):
        rows[name] = {"escenas": len(part), "% del conjunto": 100 * len(part) / len(omni),
                      "masa mediana": part.total_mass.median(), "kcal/g mediana": part["kcal/g"].median(),
                      "% kcal de grasa (mediana)": 100 * part.share_fat.median(),
                      "% kcal de carbohidratos (mediana)": 100 * part.share_carb.median(),
                      "% con más del 75 % de carbohidratos": 100 * float((part.share_carb > 0.75).mean()),
                      **{f"% de {split}": 100 * float((part.split == split).sum() / (omni.split == split).sum())
                         for split in ("train", "validation", "test")}}
    return pd.DataFrame(rows)


def figure_camera_map() -> dict:
    """Where DINOv2-S, before any training on food, places the photos of the three datasets: the same map coloured
    by dataset and by true mass."""
    from matplotlib.colors import LinearSegmentedColormap

    M.style()
    points = camera_map().join(labels())
    fruit = (points.source == "omni") & (points.index.str.removeprefix("omni_").str.isdigit()) & (
        pd.to_numeric(points.index.str.removeprefix("omni_"), errors="coerce") >= OMNI_FRUIT)
    figure, (left, right) = plt.subplots(1, 2, figsize=(M.WIDTH, 2.9), layout="constrained")
    order = points.sample(frac=1, random_state=0)
    left.scatter(order.x, order.y, s=2.2, c=order.source.map(M.DATASET_COLOURS), alpha=0.55, linewidth=0, rasterized=True)
    span = points.y.max() - points.y.min()
    places = {"Nutrition5k": (points[points.source == "nutrition5k"], "left", "bottom"),
              "OmniFood8K": (points[(points.source == "omni") & ~fruit], "right", "top"),
              "NutritionVerse-Real": (points[points.source == "nvreal"], "right", "bottom"),
              "fruta de OmniFood8K": (points[fruit], "left", "bottom")}
    for name, (part, horizontal, vertical) in places.items():
        x = part.x.quantile(0.02) if horizontal == "left" else part.x.quantile(0.98)
        y = part.y.max() + 0.02 * span if vertical == "bottom" else part.y.min() - 0.02 * span
        left.text(x, y, name, ha=horizontal, va=vertical, fontsize=8.5)
    left.set_title("(a) Por conjunto de datos")
    ramp = LinearSegmentedColormap.from_list("masa", ["#dcdcdc", "#8c8c8c", M.INK])
    shade = right.scatter(order.x, order.y, s=2.2, c=np.log10(order.total_mass.clip(20, 1500)), cmap=ramp,
                          linewidth=0, rasterized=True)
    right.set_title("(b) Por masa real del plato")
    bar = figure.colorbar(shade, ax=right, shrink=0.6, pad=0.02, aspect=18, ticks=np.log10([20, 50, 150, 500, 1500]))
    bar.ax.set_yticklabels(["20 g", "50 g", "150 g", "500 g", "1.500 g"])
    bar.ax.tick_params(length=0)
    bar.outline.set_visible(False)
    for axis in (left, right):
        axis.set(xticks=[], yticks=[], aspect="equal")
        axis.margins(0.04)
        axis.grid(visible=False)
        for spine in axis.spines.values():
            spine.set_visible(False)
    M.save(figure, "mapa-camaras")
    return camera_separation() | {"fruta de OmniFood8K": omni_blocks(labels())}
