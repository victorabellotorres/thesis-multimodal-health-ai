"""Analyses and figures of the thesis report, computed from saved runs only: nothing is trained here.

Each ``figure_*`` writes one PDF under ``outputs/memoria/figures`` and returns the table it draws, so that
``notebooks/results_memoria.ipynb`` shows every number the report quotes. Figure text is in Spanish, like the report.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from .dataset import CROP_BOX, METADATA_FILES, SPLIT_FILES
from .results import OUTPUTS, TARGETS, finalists, load_edge, load_heads, load_runs, recipe_changes

DATA = Path("data/nutrition5k")
UNIFIED = Path("data/unified")
FIGURES = OUTPUTS / "memoria" / "figures"
FEDERATED = OUTPUTS / "federated" / "full"
EXTERNAL = OUTPUTS / "unified" / "full" / "external"
BOARD = Path("demo/assets/bench/results_uno-q.json")
THRESHOLD = 0.73  # tie threshold of the report, points of mean PMAE

# Run folder of each finalist without the seed suffix, and its name in the report.
RUNS = {
    "v2": "mobilenet/full/v2/v2-ft_all-single-h512-224-d4-cosine-full",
    "v4m": "mobilenet/full/v4m/v4m-ft_all-single-h512-224-d4-cosine-full",
    "v4hm": "hybrid_mobile/full/v4hm/v4hm-ft_all-single-h512-224-d4-cosine-full",
    "deit_t": "plain_vit/full/deit_t/deit_t-ft_all-single-h512-224-cls+mean-d4-cosine-full",
    "dinov2_s": "plain_vit/full/dinov2_s/dinov2_s-ft_6-single-h512-224-cls+mean-d4-cosine-full",
    "swin_t": "hierarchical/full/swin_t/swin_t-ft_all-single-h512-224-d4-cosine-full",
    "dinov2_l": "plain_vit/full/dinov2_l/dinov2_l-ft_6-single-h512-224-cls+mean-d4-cosine-full",
}
DINOV3 = "plain_vit/full/dinov3_l/dinov3_l-ft_6-single-h512-224-cls+mean-d4-cosine-full"
NAMES = {"v2": "MobileNetV2", "v4m": "MobileNetV4-Conv-M", "v4hm": "MobileNetV4-Hybrid-M", "deit_t": "DeiT-Tiny",
         "dinov2_s": "DINOv2-S", "swin_t": "Swin-T", "dinov2_l": "DINOv2-L", "dinov3_l": "DINOv3-L"}
SPANISH = {"total_mass": "masa", "total_calories": "calorías", "total_fat": "grasa", "total_carb": "carbohidratos",
           "total_protein": "proteína"}
PHONES = {"Samsung Galaxy S25 (Family)": "Galaxy S25", "Samsung Galaxy S23 (Family)": "Galaxy S23",
          "Snapdragon 7 Gen 4 QRD": "Snapdragon 7 Gen 4", "Samsung Galaxy A73 5G": "Galaxy A73"}
BOARD_KEYS = {"v2": "mobilenetv2", "v4m": "v4m", "v4hm": "v4hm", "deit_t": "deit_t", "dinov2_s": "dinov2_s_plain",
              "swin_t": "swin_t", "dinov2_l": "dinov2_l"}

# Colours: three categorical hues (the three chosen models keep theirs in every figure), greys for the rest.
INK, MUTED, GRID, GREY = "#191919", "#666666", "#e6e6e6", "#a8a8a8"
BLUE, ORANGE, AQUA, RED = "#257de0", "#f47230", "#00b894", "#dc3c3d"
CHOSEN = {"v2": BLUE, "dinov2_s": ORANGE, "dinov2_l": AQUA}


def style() -> None:
    """Report look: small sans text, hairline grid, no top or right spine, fonts embedded in the PDF."""
    plt.rcParams.update({
        "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
        "legend.frameon": False, "lines.linewidth": 1.4, "pdf.fonttype": 42, "figure.dpi": 150,
    })


def save(figure, name: str) -> Path:
    FIGURES.mkdir(parents=True, exist_ok=True)
    path = FIGURES / f"{name}.pdf"
    figure.savefig(path, bbox_inches="tight", pad_inches=0.03)
    return path


def comma(value: float, digits: int = 1) -> str:
    """A number as the report writes it: decimal comma."""
    return f"{value:.{digits}f}".replace(".", ",")


def spearman(a, b) -> float:
    return float(np.corrcoef(pd.Series(np.asarray(a)).rank(), pd.Series(np.asarray(b)).rank())[0, 1])


def mean_pmae(predicted: pd.DataFrame, true: pd.DataFrame) -> float:
    """Mean over the five targets of sum |error| / sum truth, in %: the report's metric."""
    return float(np.mean([100 * (predicted[t] - true[t]).abs().sum() / true[t].sum() for t in TARGETS]))


# ---------------------------------------------------------------------------------------------------------------
# Saved predictions and labels
# ---------------------------------------------------------------------------------------------------------------

def metadata(data: Path = DATA) -> tuple[pd.DataFrame, dict[str, list[tuple[str, float]]]]:
    """True targets of every Nutrition5k dish and its ingredients as (name, grams)."""
    targets, ingredients = {}, {}
    for file in METADATA_FILES:
        with (data / file).open(newline="") as handle:
            for row in csv.reader(handle):
                targets[row[0]] = dict(zip(("total_calories", "total_mass", "total_fat", "total_carb", "total_protein"),
                                           map(float, row[1:6])))
                ingredients[row[0]] = [(row[i + 1], float(row[i + 2])) for i in range(6, len(row) - 6, 7)]
    return pd.DataFrame(targets).T[list(TARGETS)], ingredients


def predictions(split: str = "test", models=RUNS) -> dict[str, list[pd.DataFrame]]:
    """Per-dish predictions of each model, one frame per seed (0, 1, 2)."""
    file = "predictions_val.csv" if split == "val" else "predictions.csv"
    return {model: [pd.read_csv(OUTPUTS / f"{RUNS[model]}-s{seed}" / file, index_col="dish_id")[list(TARGETS)]
                    for seed in range(3)] for model in models}


def test_pmae() -> pd.Series:
    """Mean PMAE on test of each finalist, mean of its three seeds."""
    return pd.Series({model: np.mean([json.loads((OUTPUTS / f"{run}-s{seed}" / "evaluation.json").read_text())
                                      ["mean_pmae"] for seed in range(3)]) for model, run in RUNS.items()})


def seed_mean(frames: list[pd.DataFrame]) -> pd.DataFrame:
    return sum(frames) / len(frames)


# ---------------------------------------------------------------------------------------------------------------
# Error analysis on the Nutrition5k test set
# ---------------------------------------------------------------------------------------------------------------

def error_sources(predicted: dict[str, list[pd.DataFrame]], true: pd.DataFrame) -> pd.DataFrame:
    """Share (%) of the variance of the per-dish absolute error explained by the dish, the model, their interaction
    and the seed: a two-way decomposition over models x seeds x dishes, per target."""
    dishes = next(iter(predicted.values()))[0].index
    rows = {}
    for target in TARGETS:
        errors = np.stack([[(frame[target] - true.loc[dishes, target]).abs().to_numpy() for frame in seeds]
                           for seeds in predicted.values()])  # model, seed, dish
        grand, dish, model, cell = errors.mean(), errors.mean((0, 1)), errors.mean((1, 2)), errors.mean(1)
        parts = {"plato": ((dish - grand) ** 2).mean(),
                 "plato × modelo": ((cell - dish[None] - model[:, None] + grand) ** 2).mean(),
                 "semilla": ((errors - cell[:, None]) ** 2).mean(),
                 "modelo": ((model - grand) ** 2).mean()}
        rows[SPANISH[target]] = {name: 100 * value / ((errors - grand) ** 2).mean() for name, value in parts.items()}
    return pd.DataFrame(rows).T


def error_agreement(predicted, true, target="total_calories", share=0.1) -> tuple[pd.DataFrame, list[str]]:
    """Spearman correlation between models of the per-dish absolute error, and the dishes that are in the worst
    ``share`` of every model, hardest first."""
    dishes = next(iter(predicted.values()))[0].index
    errors = pd.DataFrame({model: (seed_mean(seeds)[target] - true.loc[dishes, target]).abs()
                           for model, seeds in predicted.items()})
    worst = [set(errors[model].nlargest(round(share * len(dishes))).index) for model in errors]
    shared = sorted(set.intersection(*worst), key=lambda dish: -errors.loc[dish].mean())
    return errors.rank().corr(), shared


def size_calibration(predicted, true, target="total_mass", bins=5) -> pd.DataFrame:
    """Sum predicted / sum true of ``target`` in each quantile bin of its true value: 1 is a calibrated model."""
    dishes = next(iter(predicted.values()))[0].index
    truth = true.loc[dishes, target]
    group = pd.qcut(truth, bins, labels=False)
    table = pd.DataFrame({model: seed_mean(seeds)[target].groupby(group).sum() / truth.groupby(group).sum()
                          for model, seeds in predicted.items()})
    table.insert(0, "media real", truth.groupby(group).mean())
    return table


def calorie_split(predicted, true, model="dinov2_l") -> pd.DataFrame:
    """Calories = mass x density: predicted / true ratio of the mass, of the density (kcal/g) and of the calories
    of each dish, for dishes with more than 5 g and 5 kcal."""
    mean = seed_mean(predicted[model])
    truth = true.loc[mean.index]
    keep = (truth.total_mass > 5) & (truth.total_calories > 5)
    mass = (mean.total_mass / truth.total_mass)[keep]
    calories = (mean.total_calories.clip(lower=1e-3) / truth.total_calories)[keep]
    return pd.DataFrame({"masa": mass, "densidad": calories / mass, "calorías": calories})


def calorie_shares(predicted, true, model: str) -> dict[str, float]:
    """How much of the calorie error comes with the mass error: correlation between the two log ratios, the share
    of the calorie error's variance it explains (r squared) and the three variances."""
    logs = np.log(calorie_split(predicted, true, model))
    r = float(np.corrcoef(logs["masa"], logs["calorías"])[0, 1])
    return {"r": r, "explicado por la masa (%)": 100 * r * r, "var masa": logs["masa"].var(),
            "var densidad": logs["densidad"].var(), "var calorías": logs["calorías"].var()}


def figure_error_anatomy() -> dict:
    """Three views of where the test error comes from: who owns it, the size bias, and portion against composition."""
    style()
    true, _ = metadata()
    predicted = predictions()
    sources = error_sources(predicted, true)
    chosen = {model: predicted[model] for model in CHOSEN}
    calibration = size_calibration(chosen, true)
    split = calorie_split(predicted, true)
    figure, (left, middle, right) = plt.subplots(1, 3, figsize=(7.3, 2.75), layout="constrained",
                                                 gridspec_kw={"width_ratios": [1.1, 1, 1]})

    shades = {"plato": BLUE, "plato × modelo": "#9dc8f7", "semilla": "#d0d0d0", "modelo": INK}
    start = np.zeros(len(sources))
    for name, colour in shades.items():
        left.barh(sources.index, sources[name], left=start, color=colour, height=0.62, edgecolor="white", linewidth=1,
                  label=name if name != "modelo" else "modelo (< 1 %)")
        start += sources[name].to_numpy()
    for row, value in enumerate(sources["plato"]):
        left.text(value / 2, row, f"{value:.0f} %", color="white", ha="center", va="center", fontweight="bold")
    left.invert_yaxis()
    left.set(xlim=(0, 100), xlabel="% de la varianza del error por plato", title="(a) Origen del error")
    left.grid(axis="y", visible=False)
    left.legend(loc="upper center", bbox_to_anchor=(0.42, -0.26), ncol=2, handlelength=1, columnspacing=1)

    for model, colour in CHOSEN.items():
        middle.plot(range(1, 6), calibration[model], color=colour, marker="o", markersize=4, label=NAMES[model])
    middle.axhline(1, color=INK, linewidth=0.7)
    middle.set(xticks=range(1, 6), xticklabels=[f"{value:.0f} g" for value in calibration["media real"]],
               xlabel="masa real del plato (quintiles)", ylabel="masa predicha / real",
               title="(b) Sesgo por tamaño")
    middle.legend(loc="upper right", handlelength=1.2)

    right.scatter(split["masa"], split["calorías"], s=5, color=AQUA, alpha=0.45, linewidths=0)
    line = np.array([0.45, 2.2])
    right.plot(line, line, color=INK, linewidth=0.7)
    right.set(xscale="log", yscale="log", xlim=(0.45, 2.2), ylim=(0.45, 2.2), xlabel="masa predicha / real",
              ylabel="calorías predichas / reales", title="(c) Ración frente a composición")
    ticks = [0.5, 0.7, 1, 1.4, 2]
    for axis in (right.xaxis, right.yaxis):
        axis.set_ticks(ticks, [comma(tick) for tick in ticks])
        axis.set_ticks([], minor=True)
    right.text(0.52, 0.47, "solo falla\nla ración", fontsize=6.5, color=MUTED, ha="left", va="bottom")
    shares = pd.DataFrame({model: calorie_shares(predicted, true, model) for model in CHOSEN}).T
    right.text(0.04, 0.95, f"DINOv2-L · r = {comma(shares.loc['dinov2_l', 'r'], 2)}", transform=right.transAxes,
               va="top", fontsize=7, color=MUTED)
    save(figure, "anatomia-error")
    return {"fuentes": sources.round(1), "calibración masa": calibration.round(3),
            "calibración calorías": size_calibration(chosen, true, "total_calories").round(3),
            "ración y composición": shares.round(3)}


def twins(data: Path = DATA) -> pd.DataFrame:
    """Mean PMAE of the dishes that have a training dish with the same ingredient list and a mass within 10 %
    ("con gemelo") and of the rest, on test and on validation, for the three chosen models."""
    true, ingredients = metadata(data)
    train = [line.strip() for line in (data / SPLIT_FILES["train"]).read_text().splitlines() if line.strip() in true.index]

    def names(dish):
        return frozenset(name for name, _ in ingredients[dish])

    rows = {}
    for split in ("test", "val"):
        predicted = predictions(split, CHOSEN)
        dishes = predicted["v2"][0].index
        by_names: dict[frozenset, list[float]] = {}
        for dish in set(train) - set(dishes):  # validation dishes come out of the training list
            by_names.setdefault(names(dish), []).append(true.loc[dish, "total_mass"])
        twin = pd.Series([any(abs(mass - true.loc[dish, "total_mass"]) <= 0.1 * max(true.loc[dish, "total_mass"], 1)
                              for mass in by_names.get(names(dish), [])) for dish in dishes], index=dishes)
        for label, mask in (("con gemelo", twin), ("sin gemelo", ~twin), ("todos", twin | True)):
            rows[(split, label)] = {"platos": int(mask.sum())} | {
                NAMES[model]: np.mean([mean_pmae(frame[mask], true.loc[dishes][mask]) for frame in seeds])
                for model, seeds in predicted.items()}
    return pd.DataFrame(rows).T


def figure_hard_dishes(count: int = 6) -> pd.DataFrame:
    """The test dishes every one of the seven models gets most wrong in calories (worst tenth of each), with the
    real and predicted calories of DINOv2-L and the heaviest ingredient of the label."""
    style()
    true, ingredients = metadata()
    predicted = predictions()
    _, shared = error_agreement(predicted, true)
    large = seed_mean(predicted["dinov2_l"])
    rows = []
    figure, axes = plt.subplots(1, count, figsize=(7.3, 1.75))
    for axis, dish in zip(axes, shared[:count]):
        left, top, side = CROP_BOX
        with Image.open(DATA / "imagery/realsense_overhead" / dish / "rgb.png") as image:
            axis.imshow(image.convert("RGB").crop((left, top, left + side, top + side)))
        name, grams = max(ingredients[dish], key=lambda item: item[1])
        axis.set_axis_off()
        axis.text(0.5, -0.05, f"{true.loc[dish, 'total_calories']:.0f} kcal reales\n"
                              f"{large.loc[dish, 'total_calories']:.0f} predichas\n{name}: {grams:.0f} g",
                  transform=axis.transAxes, ha="center", va="top", fontsize=6.8, linespacing=1.25)
        rows.append({"plato": dish, "kcal reales": true.loc[dish, "total_calories"],
                     "kcal predichas": large.loc[dish, "total_calories"], "ingrediente mayor": name, "gramos": grams})
    figure.subplots_adjust(wspace=0.04, left=0, right=1, top=1, bottom=0.27)
    save(figure, "platos-dificiles")
    table = pd.DataFrame(rows).set_index("plato").round(0)
    table.attrs["compartidos"] = len(shared)
    return table


# ---------------------------------------------------------------------------------------------------------------
# Outside Nutrition5k
# ---------------------------------------------------------------------------------------------------------------

def external(model: str, seed: int = 0) -> dict[str, tuple[pd.DataFrame, pd.DataFrame]]:
    """(predicted, true) of a Nutrition5k-only model on the Nutrition5k test set, the OmniFood8K test set and the
    NutritionVerse-Real train and validation photos."""
    true, _ = metadata()
    manifest = pd.read_csv(UNIFIED / "manifest.csv", index_col="sample_id")[list(TARGETS)]
    run = Path(f"{RUNS[model]}-s{seed}")
    folder = EXTERNAL / run.parts[0] / run.name
    own = pd.read_csv(OUTPUTS / run / "predictions.csv", index_col=0)[list(TARGETS)]
    omni = pd.read_csv(folder / "predictions_omni_test.csv", index_col=0)[list(TARGETS)]
    nvreal = pd.read_csv(folder / "predictions_nvreal_test.csv", index_col=0)[list(TARGETS)]
    split = pd.read_csv(UNIFIED / "nvreal_split.csv")
    split.index = "nvreal_" + split.file_name.str.removesuffix(".jpg")
    part = split.category.loc[nvreal.index]
    return {"Nutrition5k": (own, true.loc[own.index]), "OmniFood8K": (omni, manifest.loc[omni.index]),
            "NV-Real train": (nvreal[part == "Train"], manifest.loc[nvreal.index][part == "Train"]),
            "NutritionVerse-Real": (nvreal[part == "Val"], manifest.loc[nvreal.index][part == "Val"])}


def rescaled(model: str, seed: int = 0) -> dict[str, float]:
    """NutritionVerse-Real validation mean PMAE of a Nutrition5k-only model as it is, with each output multiplied by
    one factor fitted on the NV-Real train photos, and of the constant that predicts the NV-Real train median."""
    sets = external(model, seed)
    train, train_true = sets["NV-Real train"]
    predicted, true = sets["NutritionVerse-Real"]
    constant = pd.DataFrame({target: train_true[target].median() for target in TARGETS}, index=true.index)
    return {"sin adaptar": mean_pmae(predicted, true),
            "escala": mean_pmae(predicted * (train_true.sum() / train.sum()), true),
            "constante": mean_pmae(constant, true)}


def figure_external(model: str = "dinov2_l") -> pd.DataFrame:
    """Predicted against true mass of one Nutrition5k-only model on its own test set and on the two external
    sets: outside Nutrition5k the order of the dishes is lost, not only the scale."""
    style()
    sets = external(model)
    figure, axes = plt.subplots(1, 3, figsize=(7.3, 2.5), sharex=True, sharey=True)
    rows = {}
    for axis, name in zip(axes, ("Nutrition5k", "OmniFood8K", "NutritionVerse-Real")):
        predicted, true = sets[name]
        rho = spearman(predicted.total_mass, true.total_mass)
        ratio = predicted.total_mass.sum() / true.total_mass.sum()
        rows[name] = {"fotos": len(true), "PMAE medio": mean_pmae(predicted, true), "rho masa": rho,
                      "rho calorías": spearman(predicted.total_calories, true.total_calories),
                      "masa predicha / real": ratio}
        axis.scatter(true.total_mass, predicted.total_mass.clip(lower=8), s=4, color=CHOSEN[model], alpha=0.35,
                     linewidths=0)
        axis.plot([8, 4000], [8, 4000], color=INK, linewidth=0.7)
        axis.set(xscale="log", yscale="log", xlim=(8, 4000), ylim=(8, 4000), title=name, xlabel="masa real (g)")
        axis.text(0.04, 0.96, f"ρ = {comma(rho, 2)}\npredice el {100 * ratio:.0f} % de la masa\n"
                              f"PMAE medio {comma(rows[name]['PMAE medio'])} %",
                  transform=axis.transAxes, va="top", fontsize=7, linespacing=1.3)
        axis.set_xticks([10, 100, 1000], ["10", "100", "1.000"])
        axis.set_yticks([10, 100, 1000], ["10", "100", "1.000"])
        axis.minorticks_off()
    axes[0].set_ylabel(f"masa predicha (g) · {NAMES[model]}")
    figure.tight_layout(w_pad=0.8)
    save(figure, "fuera-de-dominio")
    return pd.DataFrame(rows).T


# ---------------------------------------------------------------------------------------------------------------
# Selection stages
# ---------------------------------------------------------------------------------------------------------------

def cascade() -> pd.DataFrame:
    """Validation mean PMAE (seed 0) of the twelve backbones after each design decision: mean, best and worst."""
    heads, runs = load_heads(), load_runs()
    heads = heads[heads.seed == 0]
    plain = heads[(heads.pooling == "default") & (heads.schedule == "constant")]
    full = runs[(runs.unfreeze == "all") & (runs.seed == 0) & (runs.heads == "single") & (runs.hidden == "512")
                & (runs.head_width == 256) & (runs.image_size == 224) & (runs.backbone_lr == 1e-4)
                & (runs.weight_decay == 0.01) & (runs.drop_path_rate == 0) & ~runs.backbone.str.contains("r256|_l")]
    steps = {
        "cabeza lineal": plain[(plain["head"] == "0 · linear") & (plain.augment == "flip")],
        "cabeza con\ncapas ocultas": plain[(plain["head"] == "512 · single 256") & (plain.augment == "flip")],
        "8 simetrías": plain[(plain["head"] == "512 · single 256") & (plain.augment == "d4")],
        "ajuste fino\ndel backbone": full,
    }
    table = pd.DataFrame({name: frame.groupby("backbone").val_mean_pmae.min().agg(["mean", "min", "max", "count"])
                          for name, frame in steps.items()}).T
    baseline = json.loads((OUTPUTS / "average-baseline/full/evaluation_val.json").read_text())["mean_pmae"]
    table.loc["línea base\n(media)"] = [baseline, baseline, baseline, 1]
    return table.loc[["línea base\n(media)", *steps]]


def figure_cascade() -> pd.DataFrame:
    """Where the improvement comes from: the validation error after each decision, averaged over the backbones,
    with the spread between backbones and the three chosen models at the end."""
    style()
    table = cascade()
    large = json.loads((OUTPUTS / f"{RUNS['dinov2_l']}-s0" / "evaluation_val.json").read_text())["mean_pmae"]
    figure, axis = plt.subplots(figsize=(6.2, 2.5))
    positions = np.arange(len(table))
    axis.bar(positions, table["mean"], width=0.56, color=[GREY] + [BLUE] * (len(table) - 1))
    axis.vlines(positions[1:], table["min"].iloc[1:], table["max"].iloc[1:], color=INK, linewidth=0.9)
    for x, (previous, current) in enumerate(zip(table["mean"], table["mean"].iloc[1:]), start=1):
        axis.text(x, table["max"].iloc[x] + 1.5, f"−{comma(previous - current)}", ha="center", fontsize=7.5,
                  fontweight="bold")
    axis.text(0, table["mean"].iloc[0] + 1.5, comma(table["mean"].iloc[0]), ha="center", fontsize=7.5)
    for x in positions[1:]:
        axis.text(x, table["mean"].iloc[x] / 2, comma(table["mean"].iloc[x]), ha="center", color="white",
                  fontsize=7.5)
    axis.bar(len(table), large, width=0.56, color=AQUA)
    axis.text(len(table), large / 2, comma(large), ha="center", color="white", fontsize=7.5)
    axis.text(len(table), large + 1.5, f"−{comma(table['mean'].iloc[-1] - large)}", ha="center", fontsize=7.5,
              fontweight="bold")
    axis.set_xticks([*positions, len(table)], [*table.index, "modelo 14×\nmayor"])
    axis.set(ylabel="PMAE medio en validación (%)", ylim=(0, 75))
    axis.grid(axis="x", visible=False)
    axis.text(0.99, 0.97, "barra: media de los 12 backbones (semilla 0)\nlínea: del mejor al peor backbone",
              transform=axis.transAxes, ha="right", va="top", fontsize=7, color=MUTED)
    save(figure, "cascada-decisiones")
    return table.round(2)


def figure_recipe() -> pd.DataFrame:
    """Every recipe change tried on the six finalists (seed 0) against the noise between seeds."""
    style()
    runs = load_runs()
    final = finalists(runs, [Path(run).name for model, run in RUNS.items() if model != "dinov2_l"])
    changes = recipe_changes(runs, final)
    labels = {"backbone_lr 3e-05": "tasa del backbone ÷ 3", "backbone_lr 0.0003": "tasa del backbone × 3",
              "hidden 0 · head_width 0": "cabeza lineal", "hidden 1024x1024": "cabeza más grande",
              "r256 weights · image_size 256": "256 píxeles", "weight_decay 0.05": "weight decay 0,05",
              "drop_path_rate 0.1": "drop path 0,1"}
    screen = 2 * 0.446 * np.sqrt(4 / 3)  # one run against a 3-seed mean (see the report, section "umbral")
    figure, axis = plt.subplots(figsize=(6.2, 2.3))
    axis.axvspan(-screen, screen, color="#efefef", linewidth=0)
    axis.axvline(0, color=INK, linewidth=0.7)
    limit = 6.0
    for row, (change, label) in enumerate(labels.items()):
        part = changes[changes.change == change]
        for _, run in part.iterrows():
            colour = CHOSEN.get(run.backbone, GREY)
            axis.scatter(min(run.delta, limit), row, s=22, color=colour, edgecolor="white", linewidth=0.6,
                         zorder=3 if run.backbone in CHOSEN else 2)
            if run.delta > limit:
                axis.annotate(f"+{comma(run.delta)} →", (limit, row), (limit - 0.15, row - 0.32), fontsize=6.5,
                              ha="right", color=MUTED)
    axis.set_yticks(range(len(labels)), labels.values())
    axis.invert_yaxis()
    axis.set(xlim=(-2.2, limit + 0.3),
             xlabel="← mejora      cambio del PMAE medio en validación frente a la receta común (puntos)      empeora →")
    axis.grid(axis="y", visible=False)
    axis.text(0, -0.85, "banda gris: ruido entre semillas (±1,03)", ha="center", fontsize=7, color=MUTED)
    for model in ("v2", "dinov2_s"):
        axis.scatter([], [], s=22, color=CHOSEN[model], label=NAMES[model])
    axis.scatter([], [], s=22, color=GREY, label="otros finalistas")
    axis.legend(loc="center right", bbox_to_anchor=(1.0, 0.62), handletextpad=0.2)
    save(figure, "receta-frente-al-ruido")
    return changes[["backbone", "change", "delta"]].round(2)


# ---------------------------------------------------------------------------------------------------------------
# Deployment
# ---------------------------------------------------------------------------------------------------------------

def precision(variant: str) -> str:
    return "int8" if variant.startswith("int8") else "16 bits" if variant.startswith(("w8a16", "mixed")) else "flotante"


def compatibility() -> pd.DataFrame:
    """For each model and phone, the fastest variant that keeps the accuracy (validation change below the tie
    threshold, measured on that phone) and runs wholly on the NPU; without one, the fastest accurate variant of
    any kind, which in practice runs on the CPU."""
    edge = load_edge()
    edge = edge[edge.backbone.isin(RUNS) & edge.device.isin(PHONES) & (edge.val_delta < THRESHOLD)]
    rows = []
    for (model, device), part in edge.groupby(["backbone", "device"]):
        npu = part[(part.unit == "npu") & (part.npu_pct >= 99)]
        best = (npu if len(npu) else part).sort_values("latency_ms").iloc[0]
        rows.append({"modelo": model, "dispositivo": PHONES[device], "variante": best.variant,
                     "precisión": precision(best.variant) if len(npu) else "CPU", "ms": best.latency_ms,
                     "MB": best.model_MB, "cambio en validación": best.val_delta})
    return pd.DataFrame(rows)


def board() -> pd.DataFrame:
    """Median latency (ms) and test mean PMAE of the seven models on the Arduino UNO Q (float, CPU, seed 0)."""
    measured = json.loads(BOARD.read_text())["models"]
    return pd.DataFrame({model: {"ms": measured[key]["latency_ms"]["median"], "PMAE": measured[key]["test_pmae"]["mean"]}
                         for model, key in BOARD_KEYS.items() if key in measured}).T


def figure_compatibility() -> pd.DataFrame:
    """Model x device grid: what precision each model needs to run accurately on each NPU, and how long it takes."""
    style()
    table = compatibility()
    devices = [*PHONES.values(), "Arduino UNO Q"]
    colours = {"int8": BLUE, "16 bits": ORANGE, "flotante": AQUA, "CPU": "#d9d9d9", "nada": "white"}
    onboard = board()
    figure, axis = plt.subplots(figsize=(6.9, 2.75))
    for row, model in enumerate(RUNS):
        for column, device in enumerate(devices):
            if device == "Arduino UNO Q":
                kind, value = ("CPU", onboard.ms.get(model)) if model in onboard.index else ("nada", None)
            else:
                cell = table[(table.modelo == model) & (table.dispositivo == device)]
                kind, value = (cell.iloc[0]["precisión"], cell.iloc[0]["ms"]) if len(cell) else ("nada", None)
            axis.add_patch(plt.Rectangle((column + 0.04, row + 0.08), 0.92, 0.84, color=colours[kind], linewidth=0))
            text = "—" if value is None else f"{comma(value, 2 if value < 10 else 1 if value < 100 else 0)} ms"
            if value is not None and value >= 1000:
                text = f"{comma(value / 1000, 1)} s"
            axis.text(column + 0.5, row + 0.5, text, ha="center", va="center", fontsize=7.5,
                      color="white" if kind in ("int8", "16 bits", "flotante") else INK,
                      fontweight="bold" if kind != "nada" else "normal")
    axis.set(xlim=(0, len(devices)), ylim=(len(RUNS), 0))
    axis.set_xticks(np.arange(len(devices)) + 0.5, ["Galaxy S25\ngama alta", "Galaxy S23\ngama alta, 2023",
                                                   "Snapdragon 7 Gen 4\ngama media", "Galaxy A73\ngama media, 2022",
                                                   "Arduino UNO Q\nsin acelerador"])
    axis.set_yticks(np.arange(len(RUNS)) + 0.5, [NAMES[model] for model in RUNS])
    axis.xaxis.tick_top()
    axis.tick_params(length=0)
    axis.grid(visible=False)
    for spine in axis.spines.values():
        spine.set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=colours[kind]) for kind in ("int8", "16 bits", "flotante", "CPU")]
    axis.legend(handles, ["NPU, int8", "NPU, activaciones de 16 bits", "NPU, coma flotante", "solo CPU"],
                loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=4, handlelength=1, columnspacing=1.2)
    save(figure, "compatibilidad")
    return table.pivot(index="modelo", columns="dispositivo", values="ms").loc[list(RUNS), list(PHONES.values())].round(2)


def figure_pareto() -> pd.DataFrame:
    """Test error against latency on three devices, with the frontier of each: the frontier depends on the device."""
    style()
    table = compatibility()
    error = test_pmae()
    onboard = board()
    panels = {"Galaxy S25 (gama alta)": table[table.dispositivo == "Galaxy S25"].set_index("modelo"),
              "Galaxy A73 (gama media, 2022)": table[table.dispositivo == "Galaxy A73"].set_index("modelo"),
              "Arduino UNO Q (solo CPU)": onboard.assign(**{"precisión": "CPU"})}
    short = {"v2": "MobileNetV2", "v4m": "V4-Conv", "v4hm": "V4-Hybrid", "deit_t": "DeiT-Tiny", "dinov2_s": "DINOv2-S",
             "swin_t": "Swin-T", "dinov2_l": "DINOv2-L"}
    place = {"v2": (5, 0, "left"), "v4m": (-5, -4, "right"), "v4hm": (2, -11, "left"), "deit_t": (5, 3, "left"),
             "dinov2_s": (-5, -8, "right"), "swin_t": (5, 3, "left"), "dinov2_l": (-6, 0, "right")}
    ticks = [0.3, 1, 3, 10, 30, 100, 300, 1000, 3000, 10000]
    figure, axes = plt.subplots(1, 3, figsize=(7.3, 2.7), sharey=True, layout="constrained")
    rows = {}
    for axis, (title, part) in zip(axes, panels.items()):
        points = pd.DataFrame({"ms": part.ms, "PMAE": error, "npu": part["precisión"] != "CPU"}).dropna()
        if "Arduino" in title:
            points["npu"] = True  # one unit only: no hollow markers
        ordered = points.sort_values("ms")
        frontier = ordered[ordered.PMAE.cummin() == ordered.PMAE]
        axis.plot(frontier.ms, frontier.PMAE, color=INK, linewidth=0.7, zorder=1)
        for model, point in points.iterrows():
            colour = CHOSEN.get(model, GREY)
            axis.scatter(point.ms, point.PMAE, s=30, zorder=3, linewidth=1.1, edgecolor=colour,
                         color=colour if point.npu else "white")
            dx, dy, align = place[model]
            axis.annotate(short[model], (point.ms, point.PMAE), textcoords="offset points", xytext=(dx, dy),
                          fontsize=6.5, color=INK if model in CHOSEN else MUTED, ha=align, va="center")
        low, high = points.ms.min() / 3.6, points.ms.max() * 1.6
        axis.set(xscale="log", title=title, xlabel="latencia por foto (ms)", xlim=(low, high))
        shown = [tick for tick in ticks if low < tick < high]
        axis.set_xticks(shown, [comma(tick, 1) if tick < 1 else f"{tick:,}".replace(",", ".") for tick in shown])
        axis.minorticks_off()
        rows[title] = points.assign(frontera=points.index.isin(frontier.index))
    axes[0].set_ylabel("PMAE medio en prueba (%)")
    axes[1].text(0.97, 0.97, "hueco: no usa la NPU", transform=axes[1].transAxes, ha="right", va="top", fontsize=6.8,
                 color=MUTED)
    save(figure, "pareto-dispositivos")
    return pd.concat(rows)


def activation_levels(model: str, plates: int = 16, data: Path = DATA) -> pd.DataFrame:
    """Range and central 99 % of every activation tensor (module outputs) of a trained model on ``plates``
    validation dishes, in float PyTorch. Cached under ``outputs/memoria/activations``: the large models take minutes
    and several GB, so run them one at a time."""
    cache = OUTPUTS / "memoria" / "activations" / f"{model}.json"
    if cache.is_file():
        return pd.read_json(cache)
    import torch
    from timm.data import resolve_model_data_config

    from .dataset import load_dataset
    from .edge import EdgeModel, load_run, plate_array
    from .training.regression import splits

    net, config = load_run(OUTPUTS / f"{RUNS.get(model, DINOV3)}-s0")
    model_data = resolve_model_data_config(net.backbone)
    wrapped = EdgeModel(net, model_data["mean"], model_data["std"]).eval()
    _, validation, _, _ = splits(load_dataset(data, full=True), config["validation_fraction"])
    images = torch.from_numpy(np.concatenate([plate_array(record.image, config["image_size"])
                                              for record in validation[:plates]]))
    rows = []

    def record(name, module):
        def hook(_, __, output):
            if not torch.is_tensor(output) or output.numel() < 64 or isinstance(module, (torch.nn.Identity,
                                                                                        torch.nn.Dropout)):
                return
            values = output.detach().float().flatten()
            sample = values[torch.randint(0, values.numel(), (min(values.numel(), 400_000),),
                                          generator=torch.Generator().manual_seed(0))]
            low, high = torch.quantile(sample, torch.tensor([0.005, 0.995])).tolist()
            rows.append({"tensor": name, "tipo": type(module).__name__, "min": values.min().item(),
                         "max": values.max().item(), "p0.5": low, "p99.5": high,
                         "muestra": sample[:4000].tolist()})
        return hook

    hooks = [module.register_forward_hook(record(name, module)) for name, module in wrapped.named_modules() if name]
    with torch.no_grad():
        wrapped(images)
    for hook in hooks:
        hook.remove()
    table = pd.DataFrame(rows)
    table = table[(table["max"] > table["min"]) & (table["p99.5"] > table["p0.5"])].reset_index(drop=True)
    worst = useful_levels(table).idxmin()
    table.loc[table.index != worst, "muestra"] = None  # keep one sample, for the histogram of the report
    cache.parent.mkdir(parents=True, exist_ok=True)
    table.to_json(cache)
    return table


def useful_levels(tensors: pd.DataFrame, bits: int = 8) -> pd.Series:
    """Quantization levels that the central 99 % of each tensor's values spans when the tensor's whole range
    (min to max) is cut into 2^bits - 1 equal steps."""
    return (tensors["p99.5"] - tensors["p0.5"]) / ((tensors["max"] - tensors["min"]) / (2 ** bits - 1))


def quantization() -> pd.DataFrame:
    """Per model: the useful levels of its worst-treated activation with 8 and 16 bits, and the accuracy change
    measured on the Galaxy S25 NPU with int8 (min-max) and with 16-bit activations."""
    edge = load_edge()
    edge = edge[(edge.device == "Samsung Galaxy S25 (Family)") & (edge.unit == "npu")]
    rows = {}
    for model in [*RUNS, "dinov3_l"]:
        tensors = activation_levels(model)
        levels = useful_levels(tensors)
        part = edge[edge.backbone == model].set_index("variant").val_delta
        rows[model] = {"niveles int8": levels.min(), "niveles int16": useful_levels(tensors, 16).min(),
                       "tensor": tensors.tensor[levels.idxmin()], "tensores < 16 niveles": int((levels < 16).sum()),
                       "tensores": len(tensors), "cambio int8": part.get("int8_minmax LiteRT"),
                       "cambio int16": part.get("w8a16 QNN")}
    return pd.DataFrame(rows).T


def figure_quantization() -> pd.DataFrame:
    """Why int8 breaks some models: (a) the values of the worst-treated activation of MobileNetV2 and DINOv2-S on
    the 255 levels of int8; (b) useful levels against the accuracy change measured on the phone, 8 and 16 bits."""
    style()
    table = quantization()
    figure = plt.figure(figsize=(7.3, 2.7))
    grid = figure.add_gridspec(2, 2, width_ratios=[1, 1.25], hspace=0.75, wspace=0.28)
    for row, model in enumerate(("v2", "dinov2_s")):
        axis = figure.add_subplot(grid[row, 0])
        tensors = activation_levels(model)
        worst = tensors.loc[useful_levels(tensors).idxmin()]
        levels = (np.asarray(worst["muestra"]) - worst["min"]) / (worst["max"] - worst["min"]) * 255
        axis.hist(levels, bins=np.arange(0, 256, 2.5), color=CHOSEN[model], linewidth=0)
        axis.set(xlim=(0, 255), yticks=[],
                 title=f"{'(a) ' if row == 0 else ''}{NAMES[model]}: {comma(table.loc[model, 'niveles int8'])} niveles útiles")
        axis.set_xticks([0, 64, 128, 192, 255])
        axis.grid(visible=False)
        axis.spines["left"].set_visible(False)
        if row == 1:
            axis.set_xlabel("nivel de int8 (0 = mínimo del tensor, 255 = máximo)")
    axis = figure.add_subplot(grid[:, 1])
    axis.axhspan(-1, THRESHOLD, color="#efefef", linewidth=0)
    shift = {"v2": (3, -11), "deit_t": (-2, 6), "v4m": (-5, -10), "v4hm": (6, 1), "swin_t": (6, 1),
             "dinov2_s": (-6, -8), "dinov2_l": (-6, 4), "dinov3_l": (6, -2)}
    below = {"dinov3_l": (0, -11)}  # the 16-bit point of DINOv3-L, the only labelled square
    for model, row in table.iterrows():
        for bits, marker in ((8, "o"), (16, "s")):
            change = row[f"cambio int{bits}"]
            if pd.isna(change):
                continue
            colour = CHOSEN.get(model, GREY)
            axis.scatter(row[f"niveles int{bits}"], max(change, 0), s=30, marker=marker, zorder=3, linewidth=1.1,
                         edgecolor=colour, color=colour if bits == 8 else "white")
            if bits == 8 or model == "dinov3_l":
                axis.annotate(NAMES[model].replace("MobileNetV4-", "V4-") + (" (16 bits)" if bits == 16 else ""),
                              (row[f"niveles int{bits}"], max(change, 0)), textcoords="offset points",
                              xytext=shift[model] if bits == 8 else below[model], fontsize=6.5,
                              color=INK if model in CHOSEN else MUTED,
                              ha="center" if bits == 16 else "left" if shift[model][0] > 0 else "right")
    axis.set(xscale="log", xlabel="niveles útiles de la activación peor tratada",
             ylabel="pérdida de PMAE en el móvil (puntos)", title="(b) Niveles útiles y pérdida medida en el móvil")
    axis.set_yscale("symlog", linthresh=1, linscale=0.6)
    axis.set_ylim(-0.3, 150)
    axis.set_yticks([0, 1, 10, 100], ["0", "1", "10", "100"])
    axis.set_xticks([0.01, 0.1, 1, 10, 100, 1000], ["0,01", "0,1", "1", "10", "100", "1.000"])
    axis.minorticks_off()
    axis.scatter([], [], s=30, marker="o", color=MUTED, label="8 bits")
    axis.scatter([], [], s=30, marker="s", color="white", edgecolor=MUTED, linewidth=1.1, label="activaciones de 16 bits")
    axis.legend(loc="upper right", handletextpad=0.2)
    axis.text(0.015, 0.105, "conserva la precisión", transform=axis.transAxes, fontsize=6.8, color=MUTED)
    save(figure, "niveles-cuantizacion")
    return table


def cost_proxies() -> pd.DataFrame:
    """Does a cheap proxy predict latency? Spearman correlation over the six finalists of the backbone's parameters
    and MACs with the float latency on each unit of the Galaxy S25 and with the latency on the board."""
    from .results import backbone_costs

    runs = load_runs()
    final = finalists(runs, [Path(run).name for model, run in RUNS.items() if model != "dinov2_l"])
    costs = backbone_costs(final, level=None, repeats=1).loc[[model for model in RUNS if model != "dinov2_l"]]
    edge = load_edge()
    edge = edge[(edge.device == "Samsung Galaxy S25 (Family)") & (edge.variant == "fp32 LiteRT")]
    latency = edge.pivot(index="backbone", columns="unit", values="latency_ms").loc[costs.index]
    latency["placa"] = board().ms
    costs = costs[["params_M", "MMACs"]].join(latency)
    return pd.DataFrame({proxy: {unit: spearman(costs[proxy], costs[unit]) for unit in latency}
                         for proxy in ("params_M", "MMACs")}).round(2), costs.round(2)


# ---------------------------------------------------------------------------------------------------------------
# LoRA and federated learning
# ---------------------------------------------------------------------------------------------------------------

def federated_runs(scenario: str) -> pd.DataFrame:
    """One row per federated run of a scenario: its configuration and the global model's scores."""
    rows = []
    for folder in sorted((FEDERATED / scenario).glob("*/*")):
        if not (folder / "summary.json").is_file():
            continue
        config = json.loads((folder / "config.json").read_text())
        summary = json.loads((folder / "summary.json").read_text())
        scores = summary["final"].get("global", {})
        rows.append({"run": folder.name, "modelo": config["model"], "método": config["method"],
                     "entrena": config["trainable"], "rango": (config.get("lora") or {}).get("rank"),
                     "lr": config["lora_lr"], "rondas": config["rounds"], "fracción": config.get("local_fraction", 1),
                     "participación": config.get("participation", 1), "bits": config.get("bits", 32),
                     "semilla": config["seed"], "MB/ronda": config["MB_per_client_per_round"],
                     "parámetros": config["trained_parameters"], "N5k": scores.get("nutrition5k_test"),
                     "NV-Real": scores.get("nvreal_validation"), "resumen": summary})
    return pd.DataFrame(rows)


def adaptation_ladder() -> pd.DataFrame:
    """NutritionVerse-Real validation mean PMAE of the Nutrition5k model after adapting more and more of it with
    that site's own photos (no exchange): nothing, one scale per output, one central crop of the input (chosen on
    the train photos), the head, LoRA and the trained layers."""
    silos = federated_runs("silos")
    local = silos[(silos["método"] == "local") & (silos.semilla == 0)]
    rows = {}
    for model in ("v2", "dinov2_s"):
        part = local[local.modelo == model]
        scale = rescaled(model)

        def site(run):
            row = part[part.run == run].iloc[0]
            return row.resumen["final"]["nvreal"]["nvreal_validation"], row.parámetros

        head, lora, full = site("local-head-r20-s0"), site("local-lora-lr0.003-r20-s0"), site("local-full-r20-s0")
        frame = reframed(model).loc["NutritionVerse-Real", "PMAE reencuadrado"]
        rows[model] = {"sin adaptar": scale["sin adaptar"], "escala": scale["escala"], "encuadre": frame,
                       "cabeza": head[0],
                       "LoRA y cabeza": lora[0], "capas de\nla receta": full[0], "constante": scale["constante"],
                       "parámetros cabeza": head[1], "parámetros LoRA": lora[1], "parámetros completo": full[1]}
    return pd.DataFrame(rows).T


def figure_ladder() -> pd.DataFrame:
    """How much has to be adapted to learn a new camera."""
    style()
    table = adaptation_ladder()
    steps = ["sin adaptar", "escala", "encuadre", "cabeza", "LoRA y cabeza", "capas de\nla receta"]
    figure, axis = plt.subplots(figsize=(6.4, 2.5))
    constant = table["constante"].iloc[0]
    axis.axhline(constant, color=MUTED, linewidth=0.7)
    axis.text(5.35, constant + 1.5, f"predecir siempre la mediana: {comma(constant)} %", ha="right", fontsize=7,
              color=MUTED)
    for model, colour in (("v2", BLUE), ("dinov2_s", ORANGE)):
        values = table.loc[model, steps].astype(float)
        axis.plot(range(len(steps)), values, color=colour, marker="o", markersize=4.5, label=NAMES[model])
        for x, value in enumerate(values):
            above = model == "v2"  # MobileNetV2 is the upper line at every step
            axis.text(x, value + (3 if above else -3), comma(value), ha="center", va="bottom" if above else "top",
                      fontsize=7, color=INK)
    trained = ["0", "5 factores", "1 recorte"] + [
        " / ".join(comma(table.loc[model, column] / 1e6, 2) for model in ("v2", "dinov2_s")) + " M"
        for column in ("parámetros cabeza", "parámetros LoRA", "parámetros completo")]
    axis.set_xticks(range(len(steps)), [f"{step}\n{count}" for step, count in zip(steps, trained)])
    axis.set(ylim=(0, 95), xlim=(-0.35, 5.4), ylabel="PMAE medio en NutritionVerse-Real (%)")
    axis.grid(axis="x", visible=False)
    axis.legend(loc="lower left", handlelength=1.4)
    save(figure, "escalera-adaptacion")
    return table.drop(columns=[c for c in table if c.startswith("parámetros")]).astype(float).round(1).join(
        table[[c for c in table if c.startswith("parámetros")]])


def two_cameras() -> pd.DataFrame:
    """Error on Nutrition5k and on NutritionVerse-Real of every way of serving both cameras (mean over the seeds
    that ran, at the recommended recipe: LoRA rank 8 for DINOv2-S and 32 for MobileNetV2, averaging every 1/4)."""
    users, both = federated_runs("users"), federated_runs("users_n5k")
    rows = []
    for model, rank in (("dinov2_s", 8), ("v2", 32)):
        recipe = users[(users.modelo == model) & (users["método"] == "fedavg") & (users.entrena == "lora")
                       & (users.rango == rank) & (users.fracción == 0.25) & (users.bits == 32) & (users.lr == 0.003)]
        start = json.loads((OUTPUTS / f"{RUNS[model]}-s0" / "evaluation.json").read_text())["mean_pmae"]
        start_nvreal = rescaled(model)["sin adaptar"]
        rows.append({"modelo": model, "opción": "modelo de partida", "N5k": start, "NV-Real": start_nvreal, "n": 1})
        rows.append({"modelo": model, "opción": "solo usuarios", "N5k": recipe.N5k.mean(),
                     "NV-Real": recipe["NV-Real"].mean(), "n": len(recipe)})
        rows.append({"modelo": model, "opción": "adaptador aparte", "N5k": start, "NV-Real": recipe["NV-Real"].mean(),
                     "n": len(recipe)})
        path = next(row.resumen["interpolation"] for _, row in recipe.iterrows() if "interpolation" in row.resumen)
        for alpha, scores in sorted(path.items()):
            rows.append({"modelo": model, "opción": f"interpolar {alpha}", "N5k": scores["nutrition5k_test"],
                         "NV-Real": scores["nvreal_validation"], "n": 1})
        part = both[(both.modelo == model) & (both.entrena == "lora") & (both.fracción == 0.25)]
        fedavg = part[(part["método"] == "fedavg") & (part.rango == 8)]
        nova = part[(part["método"] == "fednova") & (part.lr == 0.001) & (part.rango == rank)]
        central = both[(both.modelo == model) & (both["método"] == "central") & (both.semilla == 0)]
        for option, frame in (("FedAvg con Nutrition5k", fedavg), ("FedNova con Nutrition5k", nova),
                              ("fotos juntas", central)):
            rows.append({"modelo": model, "opción": option, "N5k": frame.N5k.mean(), "NV-Real": frame["NV-Real"].mean(),
                         "n": len(frame)})
    return pd.DataFrame(rows)


def figure_two_cameras() -> pd.DataFrame:
    """The plane of the two cameras: the ideal is the bottom-left corner."""
    style()
    table = two_cameras()
    figure, axes = plt.subplots(1, 2, figsize=(7.3, 2.9), sharey=True)
    offsets = {"modelo de partida": (6, -2), "solo usuarios": (-2, -14), "adaptador aparte": (-7, 1),
               "FedAvg con Nutrition5k": (7, -1), "FedNova con Nutrition5k": (7, 0), "fotos juntas": (7, -7)}
    labels = {"modelo de partida": "modelo de partida", "solo usuarios": "federado solo\nentre usuarios",
              "adaptador aparte": "dos adaptadores\n(uno por cámara)", "FedAvg con Nutrition5k": "FedAvg + Nutrition5k",
              "FedNova con Nutrition5k": "FedNova + Nutrition5k", "fotos juntas": "fotos juntas\n(sin federar)"}
    for axis, model in zip(axes, ("dinov2_s", "v2")):
        part = table[table.modelo == model].set_index("opción")
        path = part.loc[["modelo de partida", *[o for o in part.index if o.startswith("interpolar")], "solo usuarios"]]
        axis.plot(path.N5k, path["NV-Real"], color=GREY, linewidth=1, marker="o", markersize=3, zorder=1)
        middle = path.iloc[2]
        axis.annotate("escalar el\nadaptador", (middle.N5k, middle["NV-Real"]), textcoords="offset points",
                      xytext=(6, 4), fontsize=6.5, color=MUTED)
        for option, label in labels.items():
            point = part.loc[option]
            hollow = option == "adaptador aparte"
            colour = {"fotos juntas": INK, "modelo de partida": GREY, "solo usuarios": GREY}.get(option, CHOSEN[model])
            axis.scatter(point.N5k, point["NV-Real"], s=34, zorder=3, edgecolor=colour, linewidth=1.2,
                         color="white" if hollow else colour)
            dx, dy = offsets[option]
            axis.annotate(label, (point.N5k, point["NV-Real"]), textcoords="offset points", xytext=(dx, dy),
                          fontsize=6.8, ha="left" if dx > 0 else "right", va="center", linespacing=1.1)
        axis.set(xscale="log", yscale="log", xlim=(7.5, 190), ylim=(15, 110), title=NAMES[model],
                 xlabel="error en Nutrition5k (PMAE medio, %)")
        axis.set_xticks([20, 40, 80, 160], ["20", "40", "80", "160"])
        axis.set_yticks([20, 40, 80], ["20", "40", "80"])
        axis.minorticks_off()
        axis.text(0.03, 0.04, "↙ mejor en las dos", transform=axis.transAxes, fontsize=6.8, color=MUTED)
    axes[0].set_ylabel("error en NutritionVerse-Real (%)")
    figure.tight_layout(w_pad=0.8)
    save(figure, "dos-camaras")
    return table.round(1)


def traffic() -> pd.DataFrame:
    """Users scenario, FedAvg with every user in every round, seed 0: what each user sends and receives in the whole
    training (MB) against the NutritionVerse-Real validation error."""
    users = federated_runs("users")
    part = users[(users["método"] == "fedavg") & (users.semilla == 0) & (users.participación == 1)
                 & ((users.entrena != "lora") | (users.lr == 0.003))].copy()
    part["MB"] = part["MB/ronda"] * part.rondas
    part["etiqueta"] = np.where(part.entrena == "lora", "LoRA r" + part.rango.fillna(0).astype(int).astype(str),
                                part.entrena.map({"head": "cabeza", "full": "completo"}))
    part.loc[part.bits < 32, "etiqueta"] += ", 8 bits"
    part.loc[part.fracción < 1, "etiqueta"] += " (¼)"
    return part[["modelo", "etiqueta", "entrena", "rango", "bits", "rondas", "MB", "NV-Real"]].sort_values(
        ["modelo", "MB"]).reset_index(drop=True)


# ---------------------------------------------------------------------------------------------------------------
# The three datasets
# ---------------------------------------------------------------------------------------------------------------

DATASETS = {"nutrition5k": "Nutrition5k", "omni": "OmniFood8K", "nvreal": "NutritionVerse-Real"}
DATASET_COLOURS = {"nutrition5k": BLUE, "omni": ORANGE, "nvreal": AQUA}


def dataset_table(root: Path = UNIFIED) -> pd.DataFrame:
    """Size and label statistics of the three datasets as they are used here (medians over photos)."""
    manifest = pd.read_csv(root / "manifest.csv")
    energy = manifest.total_calories
    manifest = manifest.assign(**{"kcal/g": energy / manifest.total_mass, "% kcal grasa": 900 * manifest.total_fat / energy,
                                  "% kcal carbohidratos": 400 * manifest.total_carb / energy,
                                  "% kcal proteína": 400 * manifest.total_protein / energy})
    groups = manifest.groupby("source")
    table = groups[["total_mass", "total_calories", "kcal/g", "% kcal grasa", "% kcal carbohidratos",
                    "% kcal proteína"]].median()
    table.insert(0, "platos o tandas", groups.group.nunique())
    table.insert(0, "fotos", groups.size())
    table["masa p5"], table["masa p95"] = groups.total_mass.quantile(0.05), groups.total_mass.quantile(0.95)
    return table.rename(index=DATASETS, columns={"total_mass": "masa (g)", "total_calories": "kcal"}).loc[
        list(DATASETS.values())]


def dataset_features(count: int = 300, model: str = "dinov2_s", root: Path = UNIFIED) -> dict:
    """``count`` photos of each dataset (seeded draw): their 224 px inputs' mean image, three examples, their true
    mass and the features the Nutrition5k model (seed 0) computes for them. Cached under ``outputs/memoria``."""
    cache = OUTPUTS / "memoria" / f"datasets-{model}-{count}.npz"
    if cache.is_file():
        return dict(np.load(cache, allow_pickle=False))
    import torch
    from timm.data import resolve_model_data_config

    from .edge import load_run, plate_array

    net, config = load_run(OUTPUTS / f"{RUNS[model]}-s0")
    data = resolve_model_data_config(net.backbone)
    mean, std = (torch.tensor(data[key]).view(1, 3, 1, 1) for key in ("mean", "std"))
    manifest = pd.read_csv(root / "manifest.csv")
    out = {}
    for source in DATASETS:
        rows = manifest[manifest.source == source].sample(count, random_state=0)
        images = np.concatenate([plate_array(root / image, config["image_size"]) for image in rows.image])
        with torch.no_grad():
            features = torch.cat([net.eval().features((torch.from_numpy(batch) - mean) / std)
                                  for batch in np.array_split(images, max(1, count // 25))])
        out[f"{source}_features"] = features.numpy()
        out[f"{source}_mean"] = images.mean(0).transpose(1, 2, 0)
        out[f"{source}_examples"] = images[:3].transpose(0, 2, 3, 1)
        out[f"{source}_mass"] = rows.total_mass.to_numpy()
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **out)
    return out


def dataset_separation(samples: dict) -> tuple[float, pd.DataFrame]:
    """How apart the three datasets are in the model's feature space: accuracy of a nearest-centroid classifier of
    the dataset (centroids from half of the photos, scored on the other half), and the distance between centroids
    in units of the mean distance of a photo to its own centroid."""
    features = {source: samples[f"{source}_features"] for source in DATASETS}
    half = {source: len(values) // 2 for source, values in features.items()}
    centroids = np.stack([features[source][:half[source]].mean(0) for source in DATASETS])
    hits = [np.argmin(((features[source][half[source]:, None] - centroids[None]) ** 2).sum(-1), axis=1) == index
            for index, source in enumerate(DATASETS)]
    spread = np.mean([np.linalg.norm(features[source] - features[source].mean(0), axis=1).mean() for source in DATASETS])
    full = np.stack([features[source].mean(0) for source in DATASETS])
    distance = pd.DataFrame(np.linalg.norm(full[:, None] - full[None], axis=-1) / spread,
                            index=DATASETS.values(), columns=DATASETS.values())
    return float(np.concatenate(hits).mean()), distance


def figure_datasets() -> dict:
    """The three datasets side by side: what their photos look like (the mean photo and three examples), how
    their portions are distributed, and where the Nutrition5k model places them in its feature space."""
    style()
    samples = dataset_features()
    accuracy, distance = dataset_separation(samples)
    figure = plt.figure(figsize=(7.3, 3.4))
    grid = figure.add_gridspec(3, 6, width_ratios=[1, 1, 1, 1, 0.85, 3.1], wspace=0.04, hspace=0.08)
    for row, (source, name) in enumerate(DATASETS.items()):
        for column, image in enumerate([samples[f"{source}_mean"], *samples[f"{source}_examples"]]):
            axis = figure.add_subplot(grid[row, column])
            axis.imshow(np.clip(image, 0, 1))
            axis.set_xticks([])
            axis.set_yticks([])
            axis.grid(visible=False)
            for spine in axis.spines.values():
                spine.set_visible(column == 0)
                spine.set_color(DATASET_COLOURS[source])
                spine.set_linewidth(1.6)
            if row == 0 and column == 0:
                axis.set_title("(a) Foto media y tres ejemplos")
            if column == 0:
                axis.set_ylabel(name.replace("NutritionVerse-Real", "NutritionVerse-\nReal"), fontsize=7)
    right = grid[:, 5].subgridspec(2, 1, hspace=0.62)
    masses = figure.add_subplot(right[0])
    bins = np.geomspace(15, 2500, 28)
    for source, name in DATASETS.items():
        counts, edges = np.histogram(samples[f"{source}_mass"], bins=bins)
        masses.step(edges[:-1], counts / counts.sum() * 100, where="post", color=DATASET_COLOURS[source], label=name)
    masses.set(xscale="log", xlabel="masa real del plato (g)", ylabel="% de las fotos", title="(b) Tamaño de las raciones")
    masses.set_xticks([20, 50, 100, 200, 500, 1000, 2000], ["20", "50", "100", "200", "500", "1.000", "2.000"])
    masses.minorticks_off()
    masses.legend(loc="upper left", handlelength=1.2, fontsize=6.8, borderaxespad=0.1)
    space = figure.add_subplot(right[1])
    sweep, chosen = zoom_sweep(), reframed()
    sweep = sweep[sweep.parte == "informa"]
    for source, name in DATASETS.items():
        part = sweep[sweep.conjunto == name]
        space.plot(1 / part.zoom, part["masa predicha / real"], color=DATASET_COLOURS[source], marker="o", markersize=3)
        best = part[part.zoom == chosen.loc[name, "zoom elegido"]]
        space.scatter(1 / best.zoom, best["masa predicha / real"], s=70, facecolor="none",
                      edgecolor=DATASET_COLOURS[source], linewidth=1.2, zorder=3)
    space.axhline(1, color=INK, linewidth=0.7)
    space.set(xscale="log", yscale="log", xlabel="plato ampliado en el encuadre (recorte central)",
              ylabel="masa predicha / real", title="(c) El modelo lee el tamaño aparente")
    space.set_xticks([1, 1.25, 1.54, 2, 2.5, 3.33], ["×1", "×1,25", "×1,5", "×2", "×2,5", "×3,3"])
    space.set_yticks([0.25, 0.5, 1, 2], ["0,25", "0,5", "1", "2"])
    space.minorticks_off()
    save(figure, "tres-conjuntos")
    return {"etiquetas": dataset_table().round(2), "acierto al adivinar el conjunto": accuracy,
            "distancia entre centroides": distance.round(2), "reencuadre": chosen.round(2),
            "barrido": sweep.round(2)}


ZOOMS = (1.0, 0.8, 0.65, 0.5, 0.4, 0.3)


def zoom_sweep(model: str = "dinov2_s", count: int = 300, root: Path = UNIFIED) -> pd.DataFrame:
    """Apparent size against predicted mass, inference only: the exported Nutrition5k model (seed 0) on photos whose
    central ``zoom`` fraction is cut and resized to 224 px, so the plate fills more of the frame as ``zoom`` falls.

    Each dataset has a part to choose the zoom on (``elige``) and a part to report (``informa``): Nutrition5k
    validation and test, OmniFood8K validation and test, NutritionVerse-Real train and validation; at most ``count``
    photos of each (seeded draw). Cached under ``outputs/memoria``."""
    cache = OUTPUTS / "memoria" / f"zoom-{model}-{count}.csv"
    if cache.is_file():
        return pd.read_csv(cache)
    import onnxruntime

    run = OUTPUTS / "edge" / "full" / f"{Path(RUNS[model]).name}-s0"
    scale = np.array(json.loads((run / "export.json").read_text())["output"]["scale"])
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 4
    session = onnxruntime.InferenceSession(str(run / "model.onnx"), options, providers=["CPUExecutionProvider"])
    name = session.get_inputs()[0].name
    manifest = pd.read_csv(root / "manifest.csv", index_col="sample_id")
    split = pd.read_csv(root / "nvreal_split.csv")
    split.index = "nvreal_" + split.file_name.str.removesuffix(".jpg")
    nvreal = manifest[manifest.source == "nvreal"]
    parts = {("Nutrition5k", "elige"): manifest[(manifest.source == "nutrition5k") & (manifest.split == "validation")],
             ("Nutrition5k", "informa"): manifest[(manifest.source == "nutrition5k") & (manifest.split == "test")],
             ("OmniFood8K", "elige"): manifest[(manifest.source == "omni") & (manifest.split == "validation")],
             ("OmniFood8K", "informa"): manifest[(manifest.source == "omni") & (manifest.split == "test")],
             ("NutritionVerse-Real", "elige"): nvreal[split.category.loc[nvreal.index] == "Train"],
             ("NutritionVerse-Real", "informa"): nvreal[split.category.loc[nvreal.index] == "Val"]}
    rows = []
    for (dataset, part), photos in parts.items():
        photos = photos.sample(min(count, len(photos)), random_state=0)
        for zoom in ZOOMS:
            predicted = []
            for path in photos.image:
                with Image.open(root / path) as image:
                    image = image.convert("RGB")
                    side = round(min(image.size) * zoom)
                    left, top = (image.width - side) // 2, (image.height - side) // 2
                    crop = image.crop((left, top, left + side, top + side)).resize((224, 224), Image.Resampling.BICUBIC)
                array = np.asarray(crop, dtype=np.float32).transpose(2, 0, 1)[None] / 255
                predicted.append(session.run(None, {name: array})[0][0] * scale)
            predicted = pd.DataFrame(predicted, columns=list(TARGETS), index=photos.index)
            rows.append({"conjunto": dataset, "parte": part, "zoom": zoom, "fotos": len(photos),
                         "PMAE medio": mean_pmae(predicted, photos), "rho masa": spearman(predicted.total_mass,
                                                                                          photos.total_mass),
                         "masa predicha / real": predicted.total_mass.sum() / photos.total_mass.sum()})
    table = pd.DataFrame(rows)
    cache.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(cache, index=False)
    return table


def reframed(model: str = "dinov2_s") -> pd.DataFrame:
    """Per dataset: the zoom with the lowest mean PMAE on the choosing part, and the reporting part's scores as the
    photos come (zoom 1) and at that zoom."""
    sweep = zoom_sweep(model)
    rows = {}
    for dataset, part in sweep.groupby("conjunto"):
        choose = part[part.parte == "elige"].set_index("zoom")
        report = part[part.parte == "informa"].set_index("zoom")
        best = choose["PMAE medio"].idxmin()
        rows[dataset] = {"zoom elegido": best, "PMAE sin reencuadrar": report.loc[1.0, "PMAE medio"],
                         "PMAE reencuadrado": report.loc[best, "PMAE medio"],
                         "masa sin reencuadrar": report.loc[1.0, "masa predicha / real"],
                         "masa reencuadrada": report.loc[best, "masa predicha / real"],
                         "rho sin reencuadrar": report.loc[1.0, "rho masa"], "rho reencuadrado": report.loc[best, "rho masa"]}
    return pd.DataFrame(rows).T.loc[list(DATASETS.values())]
