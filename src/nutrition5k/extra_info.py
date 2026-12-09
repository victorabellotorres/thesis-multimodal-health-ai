"""Upper bound of what depth and ingredient recognition could add to a trained RGB model, without training again.

The saved predictions of an RGB model are combined with exact (oracle) information in a small ridge regression,
fitted on the validation dishes with grouped cross-validation and then applied once to test:

- volume: the food volume measured with the overhead depth sensor and a simple colour mask (``depth_volumes``);
- ingredients: which ingredients the dish holds, from the metadata, as presence only (their grams add up to the
  labels, so they would leak them): one column per frequent ingredient, or the mean and maximum per-gram
  nutrients of the ingredients present (what a perfect classifier plus a nutrition table would give).

The ridge only learns a multiplicative correction of each RGB prediction from the extra information (log1p(y) =
log1p(prediction) + ridge(extra)); the gain is measured against the same correction with no extra information (a
constant per target), so it is what the extra information adds through this late fusion, not a recalibration.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from .dataset import CROP_BOX, METADATA_FILES, OVERHEAD_DIR, TARGET_NAMES

DEPTH_SCALE = 1e-4  # metres per unit of depth_raw.png (Thames et al. 2021, §3.5)
CAMERA_DISTANCE = 0.359  # m from the camera to the capture plane (Thames et al. 2021, §4.4, p.7)
PIXEL_AREA = 5.957e-3  # cm² covered by one pixel at that distance (ibid.)
DARK = 0.35  # HSV value below which a pixel counts as coloured (dark food), not as a white plate
SATURATIONS = (0.15, 0.2, 0.3)  # HSV saturation above which a pixel counts as food colour
RISES = (0.015, 0.02)  # m above the plate's surface from which a pixel counts as food whatever its colour
SLABS = (0.0, 0.01, 0.02)  # m added to each food pixel's height, so flat food still has some volume
NUTRIENTS = ("calories", "fat", "carb", "protein")
ALPHAS = np.logspace(-2, 4, 13)


def read_depth(path: Path) -> tuple[np.ndarray, bool]:
    """Depth in metres (0: no reading). Four dishes are stored about ten times too small; they are multiplied
    by 10 and flagged, and ``rescale_check`` decides whether to keep them."""
    depth = np.asarray(Image.open(path), dtype=np.float32) * DEPTH_SCALE
    rescaled = bool(np.median(depth[depth > 0]) < 0.1)
    return (depth * 10 if rescaled else depth), rescaled


def fill_holes(depth: np.ndarray, steps: int = 50) -> np.ndarray:
    """Give each pixel without depth the mean of its valid 4-neighbours, growing inwards for ``steps`` rounds."""
    depth = depth.copy()
    for _ in range(steps):
        empty = depth == 0
        if not empty.any():
            break
        padded = np.pad(depth, 1)
        neighbours = np.stack([padded[:-2, 1:-1], padded[2:, 1:-1], padded[1:-1, :-2], padded[1:-1, 2:]])
        count = (neighbours > 0).sum(0)
        fill = empty & (count > 0)
        depth[fill] = neighbours.sum(0)[fill] / count[fill]
    return depth


def _mode(values: np.ndarray, width: float = 0.005) -> float:
    """Centre of the most populated bin of ``width`` metres."""
    counts, edges = np.histogram(values, bins=np.arange(values.min(), values.max() + width, width))
    return float(edges[counts.argmax()] + width / 2)


def dish_volume(depth: np.ndarray, hsv: np.ndarray) -> dict[str, float]:
    """Food volume (cm³) and area (cm²) in the plate crop, for each setting of a simple food mask.

    There is no food segmentation, so the mask comes from the same photo and the depth:

    - the support is the farthest part of the crop (95th percentile of depth); only pixels at least 1 cm
      above it can be plate or food (this drops the tray and the scale around the plate);
    - a pixel is coloured when its HSV saturation is above a threshold or it is dark; the plates are white;
    - the plate's surface is the median depth of the pixels that are not coloured (the most common depth
      when they are fewer than 2 % of the crop);
    - food = coloured pixels, plus any pixel rising more than ``rise`` above the plate (white food);
    - volume = sum over food pixels of (height above the plate + ``slab``) × the pixel's area, which grows
      with the square of its distance to the camera.

    Holes without depth are left out (``ignore``) or filled from their neighbours (``fill``).
    """
    x0, y0, side = CROP_BOX
    crop = depth[y0:y0 + side, x0:x0 + side]
    hsv = hsv[y0:y0 + side, x0:x0 + side]
    row = {"no_depth_pct": 100 * float((crop == 0).mean()), "median_depth_m": float(np.median(crop[crop > 0]))}
    for holes, values in (("ignore", crop), ("fill", fill_holes(crop))):
        valid = values > 0
        on_plate = valid & (values < np.percentile(values[valid], 95) - 0.01)
        area = PIXEL_AREA * (values / CAMERA_DISTANCE) ** 2
        for saturation in SATURATIONS:
            coloured = (hsv[..., 1] > saturation) | (hsv[..., 2] < DARK)
            white = on_plate & ~coloured
            surface = np.median(values[white]) if white.mean() > 0.02 else _mode(values[valid])
            height = np.where(valid, surface - values, 0).clip(min=0)
            for rise in RISES:
                food = (coloured & on_plate) | (height > rise)
                key = f"{holes} s{saturation:g} r{rise * 100:g}cm"
                row[f"area {key}"] = float(area[food].sum())
                for slab in SLABS:
                    row[f"volume {key} slab{slab * 100:g}cm"] = float(((height + slab) * 100 * area)[food].sum())
    return row


def depth_volumes(root: Path, dish_ids, cache: Path) -> pd.DataFrame:
    """One row per dish with every volume variant; read from ``cache`` when it exists."""
    if cache.is_file():
        return pd.read_csv(cache, index_col="dish_id")
    rows = {}
    for dish_id in sorted(dish_ids):
        folder = root / OVERHEAD_DIR / dish_id
        if not (folder / "depth_raw.png").is_file():  # 4 training dishes have no depth image
            continue
        depth, rescaled = read_depth(folder / "depth_raw.png")
        hsv = np.asarray(Image.open(folder / "rgb.png").convert("HSV"), dtype=np.float32) / 255
        rows[dish_id] = {"rescaled": rescaled, **dish_volume(depth, hsv)}
    table = pd.DataFrame.from_dict(rows, orient="index").rename_axis("dish_id")
    cache.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(cache)
    return table


def _usable(volumes: pd.DataFrame, ids) -> list:
    """The dishes of ``ids`` with a depth image that was not rescaled."""
    return [dish for dish in ids if dish in volumes.index and not volumes.loc[dish, "rescaled"]]


def _log_fit(x: pd.Series, y: pd.Series) -> np.ndarray:
    return np.polyfit(np.log1p(x), np.log(y), 1)


def volume_correlations(volumes: pd.DataFrame, truth: pd.DataFrame, fit_ids) -> pd.DataFrame:
    """Pearson correlation of log volume with log mass and log calories on the dishes ``fit_ids`` (training
    dishes outside validation, without the rescaled ones), for every variant, best first."""
    ids = _usable(volumes, fit_ids)
    rows = {}
    for column in [c for c in volumes.columns if c.startswith("volume ")]:
        logged = np.log1p(volumes.loc[ids, column])
        rows[column.removeprefix("volume ")] = {
            target.removeprefix("total_"): np.corrcoef(logged, np.log(truth.loc[ids, target].clip(lower=1)))[0, 1]
            for target in ("total_mass", "total_calories")}
    return pd.DataFrame.from_dict(rows, orient="index").sort_values("mass", ascending=False)


def rescale_check(volumes: pd.DataFrame, truth: pd.DataFrame, fit_ids, variant: str) -> pd.DataFrame:
    """For the rescaled dishes: the residual of log mass against log volume (fit on ``fit_ids``) and its
    percentile among the training residuals. A percentile between 2.5 and 97.5 means the volume is as
    plausible as any other dish's, so the dish is kept."""
    column = f"volume {variant}"
    ids = _usable(volumes, fit_ids)
    slope, intercept = _log_fit(volumes.loc[ids, column], truth.loc[ids, "total_mass"])

    def residual(dishes):
        return np.log(truth.loc[dishes, "total_mass"]) - (intercept + slope * np.log1p(volumes.loc[dishes, column]))

    reference = residual(ids)
    flagged = volumes.index[volumes["rescaled"].astype(bool)]
    table = pd.DataFrame({"median_depth_m": volumes.loc[flagged, "median_depth_m"],
                          "volume_cm3": volumes.loc[flagged, column], "mass_g": truth.loc[flagged, "total_mass"],
                          "residual": residual(flagged)})
    table["percentile"] = [100 * (reference < value).mean() for value in table["residual"]]
    table["keep"] = table["percentile"].between(2.5, 97.5)
    return table


def volume_only_mass(volumes: pd.DataFrame, truth: pd.DataFrame, fit_ids, val_ids, variant: str) -> float:
    """Mass PMAE on validation of mass = exp(a) · (1 + volume)^b fitted on ``fit_ids`` (no image)."""
    column = f"volume {variant}"
    fit = _usable(volumes, fit_ids)
    slope, intercept = _log_fit(volumes.loc[fit, column], truth.loc[fit, "total_mass"])
    predicted = np.exp(intercept + slope * np.log1p(volumes.loc[val_ids, column]))
    true = truth.loc[val_ids, "total_mass"]
    return float((predicted - true).abs().sum() / true.sum() * 100)


def read_ingredients(root: Path) -> dict[str, list[tuple]]:
    """Dish id → [(ingredient id, grams, calories, fat, carb, protein), ...] from the metadata files."""
    dishes = {}
    for relative in METADATA_FILES:
        with (root / relative).open(newline="", encoding="utf-8") as handle:
            for row in csv.reader(handle):
                if not row or not row[0].startswith("dish_"):
                    continue
                start = 6 if len(row) > 6 and row[6].startswith("ingr_") else 7
                dishes[row[0]] = [(row[i], *map(float, row[i + 2:i + 7])) for i in range(start, len(row), 7)]
    return dishes


def ingredient_features(ingredients: dict, dish_ids, fit_ids, min_dishes: int = 20) -> dict[str, pd.DataFrame]:
    """Two encodings of which ingredients each dish holds (never their grams):

    - ``presence``: one 0/1 column per ingredient found in at least ``min_dishes`` of the ``fit_ids`` dishes;
    - ``nutrients``: the mean and maximum per-gram calories, fat, carbohydrate and protein of the ingredients
      present, and their number. Per-gram values come from the ``fit_ids`` dishes (total nutrient / total grams).
    """
    counts, sums = {}, {}
    for dish in fit_ids:
        for ingredient, grams, *values in ingredients[dish]:
            counts[ingredient] = counts.get(ingredient, 0) + 1
            total = sums.setdefault(ingredient, np.zeros(5))
            total += [grams, *values]
    vocabulary = sorted(name for name, count in counts.items() if count >= min_dishes)
    density = {name: total[1:] / total[0] for name, total in sums.items() if total[0] > 0}
    presence, nutrients = {}, {}
    for dish in dish_ids:
        held = {ingredient for ingredient, *_ in ingredients[dish]}
        presence[dish] = [float(name in held) for name in vocabulary]
        known = np.array([density[name] for name in held if name in density]).reshape(-1, 4)
        nutrients[dish] = [*(known.mean(0) if len(known) else np.zeros(4)),
                           *(known.max(0) if len(known) else np.zeros(4)), len(held)]
    columns = [f"{stat} {name}/g" for stat in ("mean", "max") for name in NUTRIENTS] + ["ingredients"]
    return {"presence": pd.DataFrame.from_dict(presence, orient="index", columns=vocabulary),
            "nutrients": pd.DataFrame.from_dict(nutrients, orient="index", columns=columns)}


def _ridge(train_x, train_y, test_x, alphas=ALPHAS) -> np.ndarray:
    """Ridge on standardised features, one fit per alpha: predictions of shape (alphas, test, targets). With no
    feature it predicts the training mean. Predictions are clipped to the training range of each target, so a
    rare feature cannot extrapolate one dish to an absurd value."""
    centre = train_y.mean(0)
    if train_x.shape[1] == 0:
        predicted = np.broadcast_to(centre, (len(alphas), len(test_x), train_y.shape[1]))
    else:
        mean, std = train_x.mean(0), train_x.std(0)
        std[std == 0] = 1
        a, b = (train_x - mean) / std, (test_x - mean) / std
        gram, cross, eye = a.T @ a, a.T @ (train_y - centre), np.eye(a.shape[1])
        predicted = np.stack([b @ np.linalg.solve(gram + alpha * eye, cross) + centre for alpha in alphas])
    return predicted.clip(train_y.min(0), train_y.max(0))


def _pmae(correction: np.ndarray, offset: np.ndarray, true: np.ndarray) -> np.ndarray:
    """PMAE per target of the RGB prediction (``offset``, log1p) corrected by ``correction`` (log ratio)."""
    return np.abs(np.expm1(offset + correction) - true).sum(0) / true.sum(0) * 100


def _folds(groups: np.ndarray, count: int, rng) -> np.ndarray:
    unique = rng.permutation(np.unique(groups))
    return pd.Series(np.arange(len(unique)) % count, index=unique).loc[groups].to_numpy()


def _fit_predict(x, offset, y, groups, test_x, rng, folds=5) -> np.ndarray:
    """Choose alpha per target by grouped cross-validation on (x, y), refit on all of it, predict the correction
    of ``test_x``."""
    residual = np.log1p(y) - offset
    fold = _folds(groups, folds, rng)
    inner = np.zeros((len(ALPHAS), *y.shape))
    for k in range(folds):
        inner[:, fold == k] = _ridge(x[fold != k], residual[fold != k], x[fold == k])
    scores = np.array([_pmae(inner[i], offset, y) for i in range(len(ALPHAS))])  # (alphas, targets)
    every = _ridge(x, residual, test_x)
    return np.stack([every[best, :, t] for t, best in enumerate(scores.argmin(0))], axis=1)


def stack(val: dict, test: dict, groups: np.ndarray, repeats: int = 10, folds: int = 5, seed: int = 0) -> dict:
    """``val`` and ``test``: {"x": extra features, "offset": log1p of the RGB predictions, "y": true targets}.

    A ridge learns a multiplicative correction of the RGB prediction from the extra features: log1p(y) =
    log1p(prediction) + ridge(x). With no feature it is one constant per target. Returns the PMAE per target in
    grouped cross-validation on validation (mean over ``repeats`` fold assignments, each with its own inner alpha
    choice) and on test (fitted on all of validation)."""
    rng = np.random.default_rng(seed)
    scores = []
    for _ in range(repeats):
        fold = _folds(groups, folds, rng)
        correction = np.zeros_like(val["offset"])
        for k in range(folds):
            inside = fold != k
            correction[fold == k] = _fit_predict(val["x"][inside], val["offset"][inside], val["y"][inside],
                                                 groups[inside], val["x"][fold == k], rng, folds)
        scores.append(_pmae(correction, val["offset"], val["y"]))
    test_correction = _fit_predict(val["x"], val["offset"], val["y"], groups, test["x"], rng, folds)
    scores = np.array(scores)
    return {"cv": scores.mean(0), "cv_sd": scores.mean(1).std(ddof=1),
            "test": _pmae(test_correction, test["offset"], test["y"])}


def upper_bound(models: dict, extras: dict, feature_sets: dict, truth: pd.DataFrame, groups: pd.Series,
                val_ids, test_ids) -> pd.DataFrame:
    """One row per model, seed and feature set: the PMAE per target and mean of the corrected RGB prediction
    (``val``: grouped cross-validation on validation; ``test``: fitted on all of validation), and of the RGB model
    alone on the same dishes (``feature_set`` "model alone").

    ``models``: label → run folders (one per seed). ``extras``: name → DataFrame indexed by dish id.
    ``feature_sets``: label → list of extras names the correction may use (empty: a constant per target).
    """
    targets = list(TARGET_NAMES)
    ids = {"val": val_ids, "test": test_ids}
    y = {split: truth.loc[ids[split], targets].to_numpy() for split in ids}
    rows = []
    for model, runs in models.items():
        for run in runs:
            predicted = {split: pd.read_csv(Path(run) / file, index_col="dish_id").loc[ids[split], targets]
                         .to_numpy() for split, file in (("val", "predictions_val.csv"), ("test", "predictions.csv"))}
            common = {"model": model, "seed": int(str(run)[-1])}
            for split in ids:
                scores = np.abs(predicted[split] - y[split]).sum(0) / y[split].sum(0) * 100
                rows.append({**common, "feature_set": "model alone", "split": split,
                             **dict(zip(targets, scores)), "mean_pmae": scores.mean()})
            for label, names in feature_sets.items():
                data = {split: {"x": np.column_stack([np.zeros((len(ids[split]), 0))]
                                                     + [extras[name].loc[ids[split]].to_numpy() for name in names]),
                                "offset": np.log1p(predicted[split]), "y": y[split]} for split in ids}
                result = stack(data["val"], data["test"], groups.loc[val_ids].to_numpy())
                for split, key in (("val", "cv"), ("test", "test")):
                    rows.append({**common, "feature_set": label, "split": split,
                                 **dict(zip(targets, result[key])), "mean_pmae": result[key].mean(),
                                 "cv_sd": result["cv_sd"] if split == "val" else None})
    return pd.DataFrame(rows)


def gains(results: pd.DataFrame, baseline="RGB") -> pd.DataFrame:
    """Mean over seeds of the mean PMAE per model, feature set and split, and its gain over ``baseline``
    (positive: the extra information lowers the error)."""
    table = results.groupby(["model", "split", "feature_set"], sort=False).agg(
        seeds=("seed", "nunique"), mean_pmae=("mean_pmae", "mean"),
        **{target.removeprefix("total_"): (target, "mean") for target in TARGET_NAMES})
    base = table.xs(baseline, level="feature_set")["mean_pmae"]
    table["gain"] = base.reindex(table.index.droplevel("feature_set")).to_numpy() - table["mean_pmae"]
    return table.round(2)


def pooled_cv(models: dict, extras: dict, feature_sets: dict, truth: pd.DataFrame, groups: pd.Series, ids,
              repeats: int = 5) -> pd.DataFrame:
    """Sensitivity check: the same correction in grouped cross-validation over ``ids`` (validation and test
    together), so it is fitted on about three times more dishes. Every dish is still predicted by a correction
    not fitted on it, but test is no longer held out, so this is not the reported result. One row per model,
    seed and feature set, with the PMAE per target and mean."""
    targets = list(TARGET_NAMES)
    y = truth.loc[ids, targets].to_numpy()
    rows = []
    for model, runs in models.items():
        for run in runs:
            predicted = pd.concat([pd.read_csv(Path(run) / file, index_col="dish_id")
                                   for file in ("predictions_val.csv", "predictions.csv")]).loc[ids, targets]
            for label, names in feature_sets.items():
                data = {"x": np.column_stack([np.zeros((len(ids), 0))] + [extras[n].loc[ids].to_numpy() for n in names]),
                        "offset": np.log1p(predicted.to_numpy()), "y": y}
                scores = stack(data, data, groups.loc[ids].to_numpy(), repeats=repeats)["cv"]
                rows.append({"model": model, "seed": int(str(run)[-1]), "feature_set": label, "split": "val+test",
                             **dict(zip(targets, scores)), "mean_pmae": scores.mean()})
    return pd.DataFrame(rows)


def ingredient_names(root: Path) -> dict[str, str]:
    """Ingredient id → name, from the metadata files."""
    names = {}
    for relative in METADATA_FILES:
        with (root / relative).open(newline="", encoding="utf-8") as handle:
            for row in csv.reader(handle):
                if row and row[0].startswith("dish_"):
                    start = 6 if len(row) > 6 and row[6].startswith("ingr_") else 7
                    names.update({row[i]: row[i + 1] for i in range(start, len(row), 7)})
    return names


def ingredient_bias(runs, presence: pd.DataFrame, truth: pd.DataFrame, names: dict, target: str,
                    min_dishes: int = 25, top: int = 6) -> pd.DataFrame:
    """Descriptive: the signed error (prediction − truth, mean over ``runs``' seeds) of ``target`` on the dishes of
    ``presence`` (validation and test) that hold each ingredient against those that do not; the ``top`` most
    underestimated ingredients among those in at least ``min_dishes`` dishes."""
    ids = list(presence.index)
    predicted = sum(pd.concat([pd.read_csv(Path(run) / file, index_col="dish_id")
                               for file in ("predictions_val.csv", "predictions.csv")]).loc[ids, target]
                    for run in runs) / len(runs)
    error = predicted - truth.loc[ids, target]
    rows = [{"ingredient": names.get(column, column), "dishes": int(has.sum()), "bias_with": error[has].mean(),
             "bias_without": error[~has].mean(), "mae_with": error[has].abs().mean(),
             "mae_without": error[~has].abs().mean()}
            for column in presence.columns if (has := presence[column] == 1).sum() >= min_dishes]
    return pd.DataFrame(rows).sort_values("bias_with").head(top).set_index("ingredient").round(1)
