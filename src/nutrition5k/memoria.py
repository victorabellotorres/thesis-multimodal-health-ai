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
INK, MUTED, GRID, GREY = "#191919", "#5c5c5c", "#e4e4e4", "#a3a3a3"
BLUE, ORANGE, AQUA, RED = "#257de0", "#f47230", "#00b894", "#dc3c3d"
PALE = {BLUE: "#a9cdf5", ORANGE: "#fbc7ab", AQUA: "#99e2d2", GREY: "#dedede"}  # the light step of each hue
BAND = "#f0f0f0"  # background of a "no real difference" band
CHOSEN = {"v2": BLUE, "dinov2_s": ORANGE, "dinov2_l": AQUA}
SHORT = {"v2": "MobileNetV2", "v4m": "V4-Conv-M", "v4hm": "V4-Hybrid-M", "deit_t": "DeiT-Tiny", "dinov2_s": "DINOv2-S",
         "swin_t": "Swin-T", "dinov2_l": "DINOv2-L", "dinov3_l": "DINOv3-L"}

# Width of the report's text block in inches (A4 with 2.8 cm margins). Figures are drawn at the size they are
# printed, so 9 pt here is 9 pt on paper: a figure included at 0.86\textwidth is drawn 0.86 * WIDTH wide.
WIDTH = 6.06


def style() -> None:
    """Report look: the text's own typeface (Latin Modern) at its printed size, hairline grid, no top or right
    spine, fonts embedded in the PDF."""
    plt.rcParams.update({
        "font.family": ["Latin Modern Roman", "DejaVu Serif"], "mathtext.fontset": "cm",
        "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
        "legend.fontsize": 8.5, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 4,
        "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED,
        "xtick.labelcolor": INK, "ytick.labelcolor": INK, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.5,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
        "legend.frameon": False, "lines.linewidth": 1.4, "pdf.fonttype": 3, "figure.dpi": 150,
    })


def save(figure, name: str) -> Path:
    FIGURES.mkdir(parents=True, exist_ok=True)
    path = FIGURES / f"{name}.pdf"
    figure.savefig(path, bbox_inches="tight", pad_inches=0.02)
    return path


def thousands(value: float) -> str:
    """An integer as the report writes it: 1.000, not 1,000."""
    return f"{value:,.0f}".replace(",", ".")


def duration(milliseconds: float) -> str:
    """A latency with three significant figures at most: 0,25 ms, 17,1 ms, 144 ms, 9,4 s."""
    if milliseconds >= 1000:
        return f"{comma(milliseconds / 1000, 1)} s"
    return f"{comma(milliseconds, 2 if milliseconds < 10 else 1 if milliseconds < 100 else 0)} ms"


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
    figure, (left, middle, right) = plt.subplots(1, 3, figsize=(WIDTH, 2.75), layout="constrained",
                                                 gridspec_kw={"width_ratios": [1.12, 1, 1]})

    shades = {"plato": "#4d4d4d", "plato × modelo": "#a6a6a6", "semilla": "#d9d9d9", "modelo": RED}
    start = np.zeros(len(sources))
    for name, colour in shades.items():
        left.barh(sources.index, sources[name], left=start, color=colour, height=0.64, edgecolor="white", linewidth=0.8,
                  label=name if name != "modelo" else "modelo (< 1 %)")
        start += sources[name].to_numpy()
    for row, value in enumerate(sources["plato"]):
        left.text(value / 2, row, f"{value:.0f} %", color="white", ha="center", va="center", fontsize=8.5)
    left.invert_yaxis()
    left.set(xlim=(0, 100), xlabel="% de la varianza del error", title="(a) De quién es el error")
    left.set_xticks([0, 25, 50, 75, 100])
    left.grid(axis="y", visible=False)
    left.tick_params(axis="y", length=0)
    left.legend(loc="upper center", bbox_to_anchor=(0.36, -0.3), ncol=2, handlelength=0.9, handleheight=0.9,
                columnspacing=0.9, handletextpad=0.4, labelspacing=0.3, fontsize=8)

    for model, colour in CHOSEN.items():
        middle.plot(range(1, 6), calibration[model], color=colour, marker="o", markersize=3.5, label=NAMES[model])
    middle.axhline(1, color=INK, linewidth=0.6)
    middle.set(xticks=range(1, 6), xticklabels=[f"{value:.0f}" for value in calibration["media real"]],
               xlabel="masa real (g), por quintiles", ylabel="masa predicha / real", title="(b) Sesgo por tamaño")
    middle.yaxis.set_major_formatter(lambda value, _: comma(value))
    middle.legend(loc="upper right", handlelength=1.1, borderaxespad=0.1, labelspacing=0.25, fontsize=8)

    right.scatter(split["masa"], split["calorías"], s=4, color=AQUA, alpha=0.45, linewidths=0)
    line = np.array([0.45, 2.2])
    right.plot(line, line, color=INK, linewidth=0.6)
    right.set(xscale="log", yscale="log", xlim=(0.45, 2.2), ylim=(0.45, 2.2), xlabel="masa predicha / real",
              ylabel="calorías predichas / reales", title="(c) Ración y composición")
    ticks = [0.5, 0.7, 1, 1.4, 2]
    for axis in (right.xaxis, right.yaxis):
        axis.set_ticks(ticks, [comma(tick) for tick in ticks])
        axis.set_ticks([], minor=True)
    shares = pd.DataFrame({model: calorie_shares(predicted, true, model) for model in CHOSEN}).T
    right.text(0.04, 0.97, f"DINOv2-L\n$r$ = {comma(shares.loc['dinov2_l', 'r'], 2)}", transform=right.transAxes,
               va="top", fontsize=8, linespacing=1.2)
    right.text(0.97, 0.04, "en la diagonal\nsolo falla la ración", transform=right.transAxes, ha="right", va="bottom",
               fontsize=8, color=MUTED, linespacing=1.15)
    save(figure, "anatomia-error")
    return {"fuentes": sources.round(1), "calibración masa": calibration.round(3),
            "calibración calorías": size_calibration(chosen, true, "total_calories").round(3),
            "ración y composición": shares.round(3)}


def dish_error_shares(target: str, limits=np.arange(0, 100.5, 0.5)) -> pd.DataFrame:
    """Share (%) of the test dishes whose absolute error on ``target`` is under each percentage of their true value:
    the three chosen models (mean of their three seeds) and the baseline that always predicts the training mean."""
    true, _ = metadata()
    predicted = predictions(models=CHOSEN)
    baseline = pd.read_csv(OUTPUTS / "average-baseline/full/predictions.csv", index_col="dish_id")
    series = {NAMES[model]: seeds for model, seeds in predicted.items()} | {"línea base": [baseline]}
    truth = true.loc[baseline.index, target]
    shares = {}
    for name, frames in series.items():
        relative = [100 * (frame.loc[truth.index, target] - truth).abs() / truth for frame in frames]
        shares[name] = [np.mean([(values < limit).mean() for values in relative]) * 100 for limit in limits]
    return pd.DataFrame(shares, index=pd.Index(limits, name="error (% del valor real)"))


def figure_dish_errors() -> pd.DataFrame:
    """How many dishes are estimated within each relative error: cumulative share of the test dishes for mass and
    for calories. The dots mark the share under 20 %, the figure the report's table quotes."""
    style()
    colours = {NAMES[model]: colour for model, colour in CHOSEN.items()} | {"línea base": GREY}
    order = [NAMES["dinov2_l"], NAMES["dinov2_s"], NAMES["v2"], "línea base"]
    figure, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.85), sharey=True, layout="constrained")
    rows = {}
    for axis, (target, title) in zip(axes, (("total_mass", "(a) Masa"), ("total_calories", "(b) Calorías"))):
        shares = dish_error_shares(target)
        axis.axvline(20, color=MUTED, linewidth=0.6, linestyle=(0, (4, 2)), zorder=1)
        for name in reversed(order):
            axis.plot(shares.index, shares[name], color=colours[name], linewidth=1.5 if name != "línea base" else 1.2)
            axis.scatter(20, shares.loc[20.0, name], s=16, color=colours[name], zorder=3, edgecolor="white",
                         linewidth=0.5)
        dots = [plt.Line2D([], [], marker="o", linestyle="", markersize=4, color=colours[name]) for name in order[:3]]
        axis.legend(dots, [f"{comma(shares.loc[20.0, name])} %" for name in order[:3]], loc="upper left",
                    bbox_to_anchor=(0.36, 0.66), handletextpad=0.1, borderaxespad=0, labelspacing=0.3)
        axis.annotate(f"{comma(shares.loc[20.0, 'línea base'])} %", (20, shares.loc[20.0, "línea base"]),
                      xytext=(7, -7), textcoords="offset points", va="center", color=MUTED)
        axis.set(xlim=(0, 60), ylim=(0, 100), title=title, xlabel="error del plato (% de su valor real)")
        axis.set_xticks([0, 10, 20, 30, 40, 50, 60])
        rows[SPANISH[target]] = shares.loc[[10.0, 20.0, 30.0, 50.0]].T
    axes[0].set_ylabel("% de los platos de prueba\ncon un error menor")
    lines = [plt.Line2D([], [], color=colours[name], linewidth=1.5) for name in order]
    figure.legend(lines, [*order[:3], "predecir siempre la media"], loc="outside lower center", ncol=4, handlelength=1.4,
                  columnspacing=1.6)
    save(figure, "error-por-plato")
    return pd.concat(rows).round(1)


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
    import textwrap

    style()
    true, ingredients = metadata()
    predicted = predictions()
    _, shared = error_agreement(predicted, true)
    large = seed_mean(predicted["dinov2_l"])
    rows = []
    figure, axes = plt.subplots(1, count, figsize=(WIDTH, 1.83))
    for axis, dish in zip(axes, shared[:count]):
        left, top, side = CROP_BOX
        with Image.open(DATA / "imagery/realsense_overhead" / dish / "rgb.png") as image:
            axis.imshow(image.convert("RGB").crop((left, top, left + side, top + side)))
        name, grams = max(ingredients[dish], key=lambda item: item[1])
        axis.set_axis_off()
        axis.text(0.5, -0.06, f"{true.loc[dish, 'total_calories']:.0f} kcal reales\n"
                              f"{large.loc[dish, 'total_calories']:.0f} predichas", transform=axis.transAxes,
                  ha="center", va="top", fontsize=8.5, linespacing=1.2)
        axis.text(0.5, -0.36, textwrap.fill(f"{name}, {grams:.0f} g", 17), transform=axis.transAxes, ha="center",
                  va="top", fontsize=8, color=MUTED, linespacing=1.1)
        rows.append({"plato": dish, "kcal reales": true.loc[dish, "total_calories"],
                     "kcal predichas": large.loc[dish, "total_calories"], "ingrediente mayor": name, "gramos": grams})
    figure.subplots_adjust(wspace=0.05, left=0, right=1, top=1, bottom=0.36)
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
    figure, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.45), sharex=True, sharey=True, layout="constrained")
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
        axis.plot([8, 4000], [8, 4000], color=INK, linewidth=0.6)
        axis.set(xscale="log", yscale="log", xlim=(8, 4000), ylim=(8, 4000), title=name, xlabel="masa real (g)")
        axis.text(0.04, 0.97, f"$\\rho$ = {comma(rho, 2)}\npredice el {100 * ratio:.0f} %\nPMAE {comma(rows[name]['PMAE medio'])} %",
                  transform=axis.transAxes, va="top", fontsize=8, linespacing=1.25)
        axis.set_xticks([10, 100, 1000], ["10", "100", "1.000"])
        axis.set_yticks([10, 100, 1000], ["10", "100", "1.000"])
        axis.minorticks_off()
    axes[0].set_ylabel(f"masa predicha (g), {NAMES[model]}")
    save(figure, "fuera-de-dominio")
    return pd.DataFrame(rows).T


EXTERNAL_FILES = {"Nutrition5k": None, "OmniFood8K": "omni_test", "NutritionVerse-Real": "nvreal_validation"}


def external_errors() -> pd.DataFrame:
    """Mean PMAE of the three chosen Nutrition5k-only models (mean, lowest and highest of their three seeds) on the
    Nutrition5k test set, the OmniFood8K test set and the NutritionVerse-Real validation photos, and of the report's
    baseline, the constant that always predicts the Nutrition5k training mean."""
    rows = {}
    for model in CHOSEN:
        for name, file in EXTERNAL_FILES.items():
            scores = []
            for seed in range(3):
                run = Path(f"{RUNS[model]}-s{seed}")
                path = (OUTPUTS / run / "evaluation.json" if file is None
                        else EXTERNAL / run.parts[0] / run.name / f"evaluation_{file}.json")
                scores.append(json.loads(path.read_text())["mean_pmae"])
            rows[(NAMES[model], name)] = {"PMAE medio": np.mean(scores), "mínimo": min(scores), "máximo": max(scores)}
    means = json.loads((OUTPUTS / "average-baseline/full/model.json").read_text())["means"]
    sets = external("v2")
    for name in EXTERNAL_FILES:
        true = sets[name][1]
        constant = pd.DataFrame({target: means[target] for target in TARGETS}, index=true.index)
        score = mean_pmae(constant, true)
        rows[("Predecir siempre la media", name)] = {"PMAE medio": score, "mínimo": score, "máximo": score}
    return pd.DataFrame(rows).T


def figure_other_cameras() -> pd.DataFrame:
    """Mean PMAE of the three chosen models on each dataset, with the spread of the seeds and the baseline: outside
    Nutrition5k every model errs more than always predicting the mean."""
    style()
    table = external_errors()
    figure, axis = plt.subplots(figsize=(0.8 * WIDTH, 2.3), layout="constrained")
    width = 0.26
    for column, name in enumerate(EXTERNAL_FILES):
        for offset, model in zip((-1, 0, 1), CHOSEN):
            row = table.loc[(NAMES[model], name)]
            x = column + offset * (width + 0.02)
            axis.bar(x, row["PMAE medio"], width, color=CHOSEN[model], label=NAMES[model] if column == 0 else None)
            axis.plot([x, x], [row["mínimo"], row["máximo"]], color=INK, linewidth=0.8)
            axis.text(x, row["máximo"] + 1.5, f"{row['PMAE medio']:.0f}", ha="center", va="bottom", fontsize=7.5)
        baseline = table.loc[("Predecir siempre la media", name), "PMAE medio"]
        axis.plot([column - 0.46, column + 0.46], [baseline] * 2, color=INK, linewidth=1.2, linestyle=(0, (4, 2)),
                  label="predecir siempre la media" if column == 0 else None)
    axis.set_xticks(range(len(EXTERNAL_FILES)), ["Nutrition5k\n(prueba)", "OmniFood8K\n(prueba)",
                                                 "NutritionVerse-Real\n(validación)"])
    axis.set(ylabel="PMAE medio (%)", ylim=(0, 100))
    axis.grid(axis="x", visible=False)
    axis.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=4, fontsize=8, handlelength=1.6, columnspacing=1.0)
    save(figure, "error-por-conjunto")
    return table


def nutrient_errors(model: str = "dinov2_s", resamples: int = 10_000, seed: int = 0) -> pd.DataFrame:
    """PMAE of each target on the Nutrition5k test set with a 95 % bootstrap interval over whole physical plates, and
    the MAE in the target's unit. Each dish's absolute error is first averaged over the three seeds, as in the MAE
    table of the report, so the mean of the five PMAE is the model's mean PMAE."""
    true, _ = metadata()
    frames = predictions("test", [model])[model]
    error = sum((frame - true.loc[frame.index]).abs() for frame in frames) / len(frames)
    truth = true.loc[error.index]
    groups = pd.read_csv(DATA / "dish_groups.csv", index_col="dish_id")["group"].loc[error.index]
    codes, names = pd.factorize(groups)
    draws = np.random.default_rng(seed).integers(0, len(names), size=(resamples, len(names)))
    rows = {}
    for target in TARGETS:
        errors = np.bincount(codes, weights=error[target].to_numpy())[draws].sum(axis=1)
        totals = np.bincount(codes, weights=truth[target].to_numpy())[draws].sum(axis=1)
        low, high = np.quantile(100 * errors / totals, [0.025, 0.975])
        rows[SPANISH[target]] = {"PMAE": 100 * error[target].sum() / truth[target].sum(), "bajo": low, "alto": high,
                                 "MAE": error[target].mean(), "media real": truth[target].mean(),
                                 "unidad": "kcal" if target == "total_calories" else "g"}
    return pd.DataFrame(rows).T


def figure_nutrient_errors(model: str = "dinov2_s") -> pd.DataFrame:
    """PMAE of each target of one model with its 95 % interval, and the MAE in grams or kcal beside it."""
    style()
    table = nutrient_errors(model)
    figure, axis = plt.subplots(figsize=(WIDTH, 1.95))
    figure.subplots_adjust(left=0.15, right=0.6, bottom=0.24, top=0.86)
    for y, (name, row) in enumerate(table.iterrows()):
        axis.plot([row["bajo"], row["alto"]], [y, y], color=CHOSEN[model], linewidth=2.2, solid_capstyle="round")
        axis.plot(row["PMAE"], y, "o", color=CHOSEN[model], markersize=6, markeredgecolor="white", markeredgewidth=1)
        axis.text(1.03, y, f"{comma(row['PMAE'])} % ({comma(row['bajo'])}–{comma(row['alto'])})   "
                  f"{comma(row['MAE'])} {row['unidad']} de {comma(row['media real'])} {row['unidad']}",
                  transform=axis.get_yaxis_transform(), va="center", fontsize=7.5)
    axis.text(1.03, -0.95, "PMAE (IC 95 %)   error medio por plato", transform=axis.get_yaxis_transform(),
              va="center", fontsize=7.5, color=MUTED)
    mean = table["PMAE"].mean()
    axis.axvline(mean, color=MUTED, linewidth=0.8, linestyle=(0, (4, 2)))
    axis.text(mean, -0.95, f"media {comma(mean)} %", ha="center", va="center", fontsize=7.5, color=MUTED)
    axis.set_yticks(range(len(table)), [name.capitalize() for name in table.index])
    axis.set(xlim=(0, 30), ylim=(len(table) - 0.5, -1.3), xlabel=f"PMAE en la prueba de Nutrition5k (%), {NAMES[model]}")
    axis.grid(axis="y", visible=False)
    save(figure, "error-por-nutriente")
    return table


# ---------------------------------------------------------------------------------------------------------------
# Selection stages
# ---------------------------------------------------------------------------------------------------------------

def cascade_backbones() -> pd.DataFrame:
    """Validation mean PMAE (seed 0) of each of the twelve backbones after each design decision."""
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
    return pd.DataFrame({name: frame.groupby("backbone").val_mean_pmae.min() for name, frame in steps.items()})


def cascade() -> pd.DataFrame:
    """Validation mean PMAE (seed 0) of the twelve backbones after each design decision: mean, best and worst."""
    table = cascade_backbones().agg(["mean", "min", "max", "count"]).T
    baseline = json.loads((OUTPUTS / "average-baseline/full/evaluation_val.json").read_text())["mean_pmae"]
    table.loc["línea base\n(media)"] = [baseline, baseline, baseline, 1]
    return table.loc[["línea base\n(media)", *table.index[:-1]]]


def figure_cascade() -> pd.DataFrame:
    """Where the improvement comes from: the validation error after each decision. One dot per backbone, the bar is
    their mean; the two small chosen models keep their colour, and the last bar is the large reference."""
    style()
    table, backbones = cascade(), cascade_backbones()
    large = json.loads((OUTPUTS / f"{RUNS['dinov2_l']}-s0" / "evaluation_val.json").read_text())["mean_pmae"]
    figure, axis = plt.subplots(figsize=(0.86 * WIDTH, 2.75), layout="constrained")
    positions = np.arange(len(table))
    axis.bar(positions, table["mean"], width=0.62, color=["#cfcfcf"] + [PALE[GREY]] * (len(table) - 1))
    axis.bar(len(table), large, width=0.62, color=PALE[AQUA])
    spread = np.linspace(-0.2, 0.2, len(backbones))
    for x, step in enumerate(backbones.columns, start=1):
        values = backbones[step].sort_values()
        for offset, (backbone, value) in zip(spread, values.items()):
            chosen = backbone in CHOSEN
            axis.scatter(x + offset, value, s=16 if chosen else 9, color=CHOSEN.get(backbone, MUTED), zorder=3 if chosen else 2,
                         linewidths=0)
    axis.scatter(len(table), large, s=16, color=AQUA, zorder=3, linewidths=0)
    means = [*table["mean"], large]
    for x, (previous, current) in enumerate(zip(means, means[1:]), start=1):
        top = table["max"].iloc[x] if x < len(table) else large
        axis.text(x, top + 2.2, f"−{comma(previous - current)}", ha="center", fontsize=9, fontweight="bold")
        axis.text(x, 2.5, comma(current), ha="center", fontsize=8.5, color=INK)
    axis.text(0, means[0] + 2.2, comma(means[0]), ha="center", fontsize=8.5)
    axis.set_xticks([*positions, len(table)], [*table.index, "DINOv2-L\n(14 veces mayor)"])
    axis.set(ylabel="PMAE medio en validación (%)", ylim=(0, 76), xlim=(-0.55, len(table) + 0.55))
    axis.grid(axis="x", visible=False)
    axis.tick_params(axis="x", length=0)
    for model in ("v2", "dinov2_s"):
        axis.scatter([], [], s=16, color=CHOSEN[model], linewidths=0, label=NAMES[model])
    axis.scatter([], [], s=9, color=MUTED, linewidths=0, label="los otros diez backbones")
    axis.bar(0, 0, color=PALE[GREY], label="media de los doce")
    axis.legend(loc="upper right", handletextpad=0.3, borderaxespad=0.2, labelspacing=0.3)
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
    figure, axis = plt.subplots(figsize=(0.86 * WIDTH, 2.6), layout="constrained")
    axis.axvspan(-screen, screen, color=BAND, linewidth=0)
    axis.axvline(0, color=INK, linewidth=0.6)
    limit = 6.0
    for row, (change, label) in enumerate(labels.items()):
        part = changes[changes.change == change]
        for _, run in part.iterrows():
            chosen = run.backbone in CHOSEN
            axis.scatter(min(run.delta, limit), row, s=30 if chosen else 22, color=CHOSEN.get(run.backbone, GREY),
                         edgecolor="white", linewidth=0.6, zorder=3 if chosen else 2)
            if run.delta > limit:
                axis.annotate(f"+{comma(run.delta)} →", (limit, row), (limit - 0.1, row - 0.42), fontsize=8, ha="right",
                              color=MUTED)
    axis.set_yticks(range(len(labels)), labels.values())
    axis.invert_yaxis()
    axis.set(xlim=(-2.2, limit + 0.3), ylim=(len(labels) - 0.45, -1.15),
             xlabel="cambio del PMAE medio en validación (puntos): a la izquierda mejora")
    axis.grid(axis="y", visible=False)
    axis.tick_params(axis="y", length=0)
    axis.text(0, -0.78, f"ruido entre semillas (±{comma(screen, 2)})", ha="center", fontsize=8, color=MUTED,
              bbox={"facecolor": BAND, "edgecolor": "none", "pad": 1.5})
    for model in ("v2", "dinov2_s"):
        axis.scatter([], [], s=30, color=CHOSEN[model], label=NAMES[model])
    axis.scatter([], [], s=22, color=GREY, label="otros finalistas")
    axis.legend(loc="lower right", handletextpad=0.2, borderaxespad=0.3, labelspacing=0.3)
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
    """Model x device grid: the test error of each model, what precision it needs to run accurately on each NPU and
    how long it takes. The shade grows with the precision the NPU needs; grey cells run on the CPU."""
    style()
    table = compatibility()
    error = test_pmae()
    onboard = board()
    devices = [*PHONES.values(), "Arduino UNO Q"]
    heads = ["Galaxy S25\ngama alta", "Galaxy S23\ngama alta\n(2023)", "Snapdragon\n7 Gen 4\ngama media",
             "Galaxy A73\ngama media\n(2022)", "Arduino\nUNO Q\nsolo CPU"]
    shades = {"int8": ("#d5cdf8", INK), "16 bits": ("#9887ef", "white"), "flotante": ("#553bc9", "white"),
              "CPU": ("#e2e2e2", INK), "nada": ("white", MUTED)}
    figure, axis = plt.subplots(figsize=(0.97 * WIDTH, 3.2), layout="constrained")
    for row, model in enumerate(RUNS):
        axis.text(-0.42, row + 0.5, comma(error[model]), ha="center", va="center", fontsize=9)
        for column, device in enumerate(devices):
            if device == "Arduino UNO Q":
                kind, value = ("CPU", onboard.ms.get(model)) if model in onboard.index else ("nada", None)
            else:
                cell = table[(table.modelo == model) & (table.dispositivo == device)]
                kind, value = (cell.iloc[0]["precisión"], cell.iloc[0]["ms"]) if len(cell) else ("nada", None)
            fill, ink = shades[kind]
            axis.add_patch(plt.Rectangle((column + 0.03, row + 0.07), 0.94, 0.86, color=fill, linewidth=0))
            axis.text(column + 0.5, row + 0.5, "—" if value is None else duration(value), ha="center", va="center",
                      fontsize=9, color=ink)
    axis.set(xlim=(-0.84, len(devices)), ylim=(len(RUNS), 0))
    axis.set_xticks([-0.42, *(np.arange(len(devices)) + 0.5)], ["PMAE en\nprueba (%)", *heads], fontsize=8.5,
                    linespacing=1.15)
    axis.set_yticks(np.arange(len(RUNS)) + 0.5, [NAMES[model] for model in RUNS], fontsize=9)
    axis.xaxis.tick_top()
    axis.tick_params(length=0, pad=3)
    axis.grid(visible=False)
    for spine in axis.spines.values():
        spine.set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=shades[kind][0]) for kind in ("int8", "16 bits", "flotante", "CPU")]
    figure.legend(handles, ["NPU con int8", "NPU con activaciones de 16 bits", "NPU en coma flotante", "solo CPU"],
                  loc="outside lower center", ncol=4, handlelength=1.1, handleheight=1.1, columnspacing=1.3,
                  handletextpad=0.5, fontsize=8.5)
    save(figure, "compatibilidad")
    return table.pivot(index="modelo", columns="dispositivo", values="ms").loc[list(RUNS), list(PHONES.values())].round(2)


def figure_pareto() -> pd.DataFrame:
    """Test error against latency on three devices in one plane. The error of a model does not depend on the
    device, so each model is a row and each device a frontier: the frontier depends on the device."""
    style()
    table = compatibility()
    error = test_pmae()
    devices = {"Galaxy S25": ("o", table[table.dispositivo == "Galaxy S25"].set_index("modelo")),
               "Galaxy A73": ("s", table[table.dispositivo == "Galaxy A73"].set_index("modelo")),
               "Arduino UNO Q": ("^", board().assign(**{"precisión": "placa"}))}
    figure, axis = plt.subplots(figsize=(WIDTH, 3.9), layout="constrained")
    nudge = {"deit_t": 4, "v4m": -3.5, "v4hm": -3}  # points: three rows closer than a line of text
    for model, value in error.items():
        axis.axhline(value, color=GRID, linewidth=0.6, zorder=0)
        axis.annotate(f"{SHORT[model]}  {comma(value)}", (1, value), xycoords=("axes fraction", "data"),
                      xytext=(5, nudge.get(model, 0)), textcoords="offset points", va="center", fontsize=8.5,
                      fontweight="bold" if model in CHOSEN else "normal", color=INK if model in CHOSEN else MUTED)
    rows = {}
    for device, (marker, part) in devices.items():
        points = pd.DataFrame({"ms": part.ms, "PMAE": error, "cpu": part["precisión"] == "CPU"}).dropna()
        ordered = points.sort_values("ms")
        frontier = ordered[ordered.PMAE.cummin() == ordered.PMAE]
        axis.plot(frontier.ms, frontier.PMAE, color=INK, linewidth=0.8, zorder=1)
        for model, point in points.iterrows():
            colour = CHOSEN.get(model, GREY)
            axis.scatter(point.ms, point.PMAE, s=44 if marker != "s" else 36, marker=marker, zorder=3, linewidth=1.2,
                         edgecolor=colour, color="white" if point.cpu else colour)
        rows[device] = points.assign(frontera=points.index.isin(frontier.index))
    top, bottom = error.max(), error.min()
    names = {"Galaxy S25": "Galaxy S25\ngama alta, NPU", "Galaxy A73": "Galaxy A73\ngama media de 2022",
             "Arduino UNO Q": "Arduino UNO Q\nplaca, solo CPU"}
    for device, points in rows.items():  # the two ends of each frontier, with their latency
        light, heavy = points.loc["v2"], points.loc["dinov2_l"]
        axis.annotate(duration(light.ms), (light.ms, top), xytext=(0, 6), textcoords="offset points", ha="center",
                      va="bottom", fontsize=8, color=MUTED)
        axis.annotate(duration(heavy.ms), (heavy.ms, bottom), xytext=(0, -7), textcoords="offset points", ha="center",
                      va="top", fontsize=8, color=MUTED)
        if device == "Galaxy A73":
            axis.annotate(names[device], (heavy.ms, bottom), xytext=(14, -19), textcoords="offset points", ha="right",
                          va="top", fontsize=8.5, linespacing=1.15)
        else:
            axis.annotate(names[device], (light.ms, top), xytext=(-8, 18), textcoords="offset points", ha="left",
                          va="bottom", fontsize=8.5, linespacing=1.15)
    hollow = rows["Galaxy A73"][rows["Galaxy A73"].cpu].sort_values("ms").iloc[0]
    axis.annotate("hueco: sin NPU,\ncorre en la CPU", (hollow.ms, hollow.PMAE), xytext=(-9, -5),
                  textcoords="offset points", ha="right", va="top", fontsize=8, color=MUTED, linespacing=1.15)
    axis.set(xscale="log", xlim=(0.14, 16000), ylim=(bottom - 1.55, top + 1.5),
             xlabel="latencia por foto (escala logarítmica)", ylabel="PMAE medio en prueba (%)")
    axis.set_xticks([1, 10, 100, 1000, 10000], ["1 ms", "10 ms", "100 ms", "1 s", "10 s"])
    axis.set_yticks(range(17, 23))
    axis.grid(axis="y", visible=False)
    axis.tick_params(axis="x", which="minor", length=1.5, width=0.4)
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
    the 255 levels of int8; (b) useful levels against the accuracy change measured on the phone, with 8 bits and,
    following the arrow, with 16-bit activations."""
    style()
    table = quantization()
    figure = plt.figure(figsize=(WIDTH, 3.0), layout="constrained")
    grid = figure.add_gridspec(2, 2, width_ratios=[1, 1.5])
    for row, model in enumerate(("v2", "dinov2_s")):
        axis = figure.add_subplot(grid[row, 0])
        tensors = activation_levels(model)
        worst = tensors.loc[useful_levels(tensors).idxmin()]
        levels = (np.asarray(worst["muestra"]) - worst["min"]) / (worst["max"] - worst["min"]) * 255
        axis.hist(levels, bins=np.arange(0, 256, 2.5), color=CHOSEN[model], linewidth=0)
        axis.set(xlim=(0, 255), yticks=[], title="(a) La activación peor tratada" if row == 0 else "")
        axis.set_xticks([0, 64, 128, 192, 255])
        axis.grid(visible=False)
        axis.spines["left"].set_visible(False)
        axis.text(0.02, 0.93, f"{NAMES[model]}\n{comma(table.loc[model, 'niveles int8'])} niveles útiles",
                  transform=axis.transAxes, va="top", fontsize=8.5, linespacing=1.2)
        if row == 1:
            axis.set_xlabel("nivel de int8 (0 = mínimo, 255 = máximo)")
    axis = figure.add_subplot(grid[:, 1])
    order = table["niveles int8"].astype(float).sort_values(ascending=False).index
    dark = "#4d4d4d"

    def loss(value: float) -> str:
        return ("+" if value >= 0.05 else "−" if value <= -0.05 else "") + comma(abs(value))

    for row, model in enumerate(order):
        values = table.loc[model]
        before = values["cambio int8"]
        axis.scatter(values["niveles int8"], row, s=36, zorder=3, color=RED if before >= THRESHOLD else dark,
                     edgecolor="white", linewidth=0.6)
        axis.annotate(loss(before), (values["niveles int8"], row), xytext=(-6, 0), textcoords="offset points",
                      ha="right", va="center", fontsize=8.5)
        after = values["cambio int16"]
        if pd.notna(after):
            axis.plot([values["niveles int8"], values["niveles int16"]], [row, row], color=GREY, linewidth=1, zorder=1)
            axis.scatter(values["niveles int16"], row, s=30, marker="s", zorder=3, linewidth=1.3, color="white",
                         edgecolor=RED if after >= THRESHOLD else dark)
            axis.annotate(loss(after), (values["niveles int16"], row), xytext=(6, 0), textcoords="offset points",
                          ha="left", va="center", fontsize=8.5)
    axis.set_yticks(range(len(order)), [SHORT[model] for model in order])
    axis.set(xscale="log", xlim=(0.0004, 40000), ylim=(len(order) - 0.4, -0.6),
             xlabel="niveles útiles de la activación peor tratada", title="(b) Niveles útiles y pérdida en el móvil")
    axis.set_xticks([0.01, 1, 100, 10000], ["0,01", "1", "100", "10.000"])
    axis.minorticks_off()
    axis.grid(axis="y", visible=False)
    axis.tick_params(axis="y", length=0)
    handles = [plt.Line2D([], [], marker="o", linestyle="", markersize=5.5, color=MUTED, markeredgecolor="white"),
               plt.Line2D([], [], marker="s", linestyle="", markersize=5, color="white", markeredgecolor=MUTED,
                          markeredgewidth=1.3),
               plt.Line2D([], [], marker="o", linestyle="", markersize=5.5, color=RED, markeredgecolor="white"),
               plt.Line2D([], [], marker="o", linestyle="", markersize=5.5, color=dark, markeredgecolor="white")]
    axis.legend(handles, ["int8", "activaciones de 16 bits", "pierde precisión", "la conserva"], loc="upper left",
                handletextpad=0.1, borderaxespad=0.2, labelspacing=0.25, fontsize=8)
    save(figure, "niveles-cuantizacion")
    return table


VARIANTS = {"fp32 LiteRT": "flotante\npesos fp32", "fp16 LiteRT": "flotante\npesos fp16", "int8 LiteRT": "int8\npor defecto",
            "int8_minmax LiteRT": "int8\nmin–max", "mixed QNN": "precisión\nmixta", "w8a16 QNN": "w8a16"}


def variants(models=(*RUNS, "dinov3_l")) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Model x variant on the Galaxy S25 NPU: the change of the validation mean PMAE against the float ONNX model
    (points) and the latency (ms). A missing loss with a latency is a variant that ran and gave invalid outputs."""
    edge = load_edge()
    edge = edge[(edge.device == "Samsung Galaxy S25 (Family)") & (edge.unit == "npu") & edge.variant.isin(VARIANTS)]
    loss = edge.pivot(index="backbone", columns="variant", values="val_delta").reindex(index=models, columns=VARIANTS)
    latency = edge.pivot(index="backbone", columns="variant", values="latency_ms").reindex(index=models, columns=VARIANTS)
    return loss, latency


def figure_variants() -> pd.DataFrame:
    """What each numerical variant costs each model on the phone: accuracy lost (the number and the shade) and
    latency. White cells keep the accuracy; the redder, the more is lost."""
    style()
    loss, latency = variants()
    steps = [(THRESHOLD, "white", INK), (5, "#f9d4d3", INK), (20, "#ee9190", INK), (60, "#dc3c3d", "white"),
             (np.inf, "#9e1c1d", "white")]
    figure, axis = plt.subplots(figsize=(WIDTH, 3.55), layout="constrained")
    for row, model in enumerate(loss.index):
        row += 0.3 * (model == "dinov3_l")  # the discarded model, apart
        for column, variant in enumerate(loss.columns):
            lost, time = loss.loc[model, variant], latency.loc[model, variant]
            box = {"xy": (column + 0.03, row + 0.06), "width": 0.94, "height": 0.88}
            if pd.isna(time):
                axis.text(column + 0.5, row + 0.5, "—", ha="center", va="center", color=MUTED)
                continue
            if pd.isna(lost):
                axis.add_patch(plt.Rectangle(**box, facecolor="white", edgecolor=GREY, hatch="////", linewidth=0))
                axis.text(column + 0.5, row + 0.5, "salida\nno válida", ha="center", va="center", fontsize=8,
                          linespacing=1.05, bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
                continue
            fill, ink = next((fill, ink) for limit, fill, ink in steps if lost < limit)
            axis.add_patch(plt.Rectangle(**box, facecolor=fill, edgecolor=GRID if fill == "white" else fill,
                                         linewidth=0.6 if fill == "white" else 0))
            sign = "+" if lost >= 0.005 else "−" if lost <= -0.005 else ""
            axis.text(column + 0.5, row + 0.36, sign + comma(abs(lost), 2 if abs(lost) < 10 else 1), ha="center",
                      va="center", fontsize=9, color=ink, fontweight="bold" if lost < THRESHOLD else "normal")
            axis.text(column + 0.5, row + 0.72, duration(time), ha="center", va="center", fontsize=7.5, color=ink)
    axis.set(xlim=(0, len(loss.columns)), ylim=(len(loss) + 0.36, 0))
    axis.set_xticks(np.arange(len(loss.columns)) + 0.5, VARIANTS.values(), fontsize=8.5, linespacing=1.15)
    axis.set_yticks([row + 0.5 + 0.3 * (model == "dinov3_l") for row, model in enumerate(loss.index)],
                    [NAMES[model] + ("\n(descartado)" if model == "dinov3_l" else "") for model in loss.index],
                    linespacing=1.1)
    axis.xaxis.tick_top()
    axis.tick_params(length=0, pad=3)
    axis.grid(visible=False)
    for spine in axis.spines.values():
        spine.set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=fill, edgecolor=GREY if fill == "white" else fill, linewidth=0.6)
               for _, fill, _ in steps]
    figure.legend(handles, ["conserva la precisión (< 0,73)", "pierde menos de 5 puntos", "menos de 20", "menos de 60",
                            "60 o más"], loc="outside lower center", ncol=5, handlelength=1.1, handleheight=1.1,
                  columnspacing=1.1, handletextpad=0.5, fontsize=8)
    save(figure, "cuantizacion-variantes")
    return pd.concat({"pérdida": loss.round(2), "ms": latency.round(2)})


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
    """How much has to be adapted to learn a new camera: one row per rung, from nothing to the trained layers."""
    style()
    table = adaptation_ladder()
    steps = ["sin adaptar", "escala", "encuadre", "cabeza", "LoRA y cabeza", "capas de\nla receta"]
    trained = ["nada", "5 factores", "1 recorte"] + [
        " / ".join(comma(table.loc[model, column] / 1e6, 2) for model in ("v2", "dinov2_s")) + " M"
        for column in ("parámetros cabeza", "parámetros LoRA", "parámetros completo")]
    figure, axis = plt.subplots(figsize=(0.8 * WIDTH, 2.75), layout="constrained")
    constant = table["constante"].iloc[0]
    axis.axvline(constant, color=MUTED, linewidth=0.7, linestyle=(0, (4, 2)))
    axis.text(constant + 1.2, len(steps) - 0.62, f"predecir siempre\nla mediana: {comma(constant)}", fontsize=8, color=MUTED,
              va="center", linespacing=1.15)
    for row, step in enumerate(steps):
        small, large = table.loc["dinov2_s", step], table.loc["v2", step]
        axis.plot([small, large], [row, row], color=GREY, linewidth=1.2, zorder=1)
        for model, value, side in (("dinov2_s", small, "right"), ("v2", large, "left")):
            axis.scatter(value, row, s=34, color=CHOSEN[model], zorder=3, edgecolor="white", linewidth=0.6)
            axis.annotate(comma(value), (value, row), xytext=(6 if side == "left" else -6, 0),
                          textcoords="offset points", ha=side, va="center", fontsize=8.5,
                          bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.6})
    axis.set_yticks(range(len(steps)), [f"{step.replace(chr(10), ' ')}\n" for step in steps])
    for row, count in enumerate(trained):
        axis.annotate(count, (0, row), xycoords=("axes fraction", "data"), xytext=(-6, -6), textcoords="offset points",
                      ha="right", va="center", fontsize=8, color=MUTED)
    axis.invert_yaxis()
    axis.set(xlim=(0, 99), ylim=(len(steps) - 0.25, -0.75), xlabel="PMAE medio en NutritionVerse-Real (%)")
    axis.grid(axis="y", visible=False)
    axis.tick_params(axis="y", length=0)
    first = table.loc["dinov2_s", steps[0]], table.loc["v2", steps[0]]
    axis.annotate(NAMES["dinov2_s"], (first[0], 0), xytext=(-4, 9), textcoords="offset points", ha="right", fontsize=8.5,
                  fontweight="bold")
    axis.annotate(NAMES["v2"], (first[1], 0), xytext=(-2, 9), textcoords="offset points", ha="left", fontsize=8.5,
                  fontweight="bold")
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
    """Serving two cameras with one model: the error of every option on Nutrition5k and on NutritionVerse-Real.
    The first five rows scale the users' adapter from 0 to 100 %; the last four are the real options."""
    style()
    table = two_cameras()
    rows = {"modelo de partida": "modelo de partida", "interpolar 0.25": "adaptador al 25 %",
            "interpolar 0.5": "adaptador al 50 %", "interpolar 0.75": "adaptador al 75 %",
            "solo usuarios": "federado entre usuarios", "FedAvg con Nutrition5k": "FedAvg con Nutrition5k",
            "FedNova con Nutrition5k": "FedNova con Nutrition5k", "adaptador aparte": "dos adaptadores",
            "fotos juntas": "fotos juntas, sin federar"}
    figure, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.15), sharey=True, layout="constrained")
    for axis, model in zip(axes, ("dinov2_s", "v2")):
        part = table[table.modelo == model].set_index("opción")
        for row, option in enumerate(rows):
            row += 0.5 * (row > 4)  # a gap between the scaled adapter and the real options
            own, other = part.loc[option, "N5k"], part.loc[option, "NV-Real"]
            axis.plot([own, other], [row, row], color=GREY, linewidth=1, zorder=1)
            axis.scatter(own, row, s=34, zorder=3, color="white", edgecolor=INK, linewidth=1.2)
            axis.scatter(other, row, s=34, marker="D", zorder=4, color=CHOSEN[model], edgecolor="white", linewidth=0.6)
            for value, side in ((min(own, other), "right"), (max(own, other), "left")):
                axis.annotate(comma(value), (value, row), xytext=(6 if side == "left" else -6, 0),
                              textcoords="offset points", ha=side, va="center", fontsize=8.5)
        axis.set(xscale="log", xlim=(11.5, 235), title=NAMES[model], xlabel="PMAE medio (%)")
        axis.set_xticks([20, 40, 80, 160], ["20", "40", "80", "160"])
        axis.minorticks_off()
        axis.grid(axis="y", visible=False)
        axis.tick_params(axis="y", length=0)
    axes[0].set_yticks([row + 0.5 * (row > 4) for row in range(len(rows))], rows.values())
    axes[0].set_ylim(len(rows) + 0.1, -0.6)
    handles = [plt.Line2D([], [], marker="o", linestyle="", markersize=5.5, color="white", markeredgecolor=INK,
                          markeredgewidth=1.2),
               plt.Line2D([], [], marker="D", linestyle="", markersize=5.5, color=MUTED, markeredgecolor="white")]
    figure.legend(handles, ["en la prueba de Nutrition5k", "en la validación de NutritionVerse-Real"],
                  loc="outside lower center", ncol=2, handletextpad=0.2, columnspacing=2)
    save(figure, "dos-camaras")
    return table.round(1)


STAGES = {"partida": "sin\nadaptar", "local": "cada cliente\nsolo", "fedavg": "federado,\n1 media\npor época",
          "fedavg ¼": "federado,\n4 medias\npor época", "central": "fotos\njuntas"}


def collaboration() -> pd.DataFrame:
    """Error of the two small models as the clients collaborate more, seed 0 and LoRA of rank 8: nobody adapts, each
    client trains its own adapter, FedAvg averaging once and four times per epoch, and every photo pooled.

    Centres: mean of the three held-out sets (with local models, each centre on its own set). Users: validation
    of NutritionVerse-Real (with local models, the mean of the eight, plus the best and the worst user). The pooled
    runs are those of the report's tables: LoRA at 3e-3, except DINOv2-S between centres, at 1e-3. ``rango 32`` is
    MobileNetV2 with the recommended rank, averaging four times per epoch."""
    sets = ("nutrition5k_test", "omni_test", "nvreal_validation")
    names = {"local": "local-lora-lr0.003-r20-s0", "fedavg": "fedavg-lora-lr0.003-r20-s0",
             "fedavg ¼": "fedavg-lora-lr0.003-e0.25-r80-s0", "central": "central-lora-lr0.003-r20-s0",
             "rango 32": "fedavg-lora-lr0.003-rk32-e0.25-r80-s0"}
    rows = []
    for scenario in ("silos", "users"):
        runs = federated_runs(scenario)
        for model in ("dinov2_s", "v2"):
            part = runs[runs.modelo == model].set_index("run")
            history = pd.read_csv(FEDERATED / scenario / model / names["fedavg"] / "history.csv").iloc[0]
            start = [history[f"start:{name}"] for name in sets]
            rows.append({"escenario": scenario, "modelo": model, "etapa": "partida",
                         "PMAE": np.mean(start) if scenario == "silos" else start[2]})
            for stage, run in names.items():
                if stage == "central" and (scenario, model) == ("silos", "dinov2_s"):
                    run = "central-lora-r20-s0"
                if run not in part.index:
                    continue
                final = part.loc[run, "resumen"]["final"]
                if "global" in final:
                    scores = [final["global"][name] for name in sets] if scenario == "silos" else [
                        final["global"]["nvreal_validation"]]
                elif scenario == "silos":
                    scores = [final["nutrition5k"][sets[0]], final["omni"][sets[1]], final["nvreal"][sets[2]]]
                else:
                    scores = [client["nvreal_validation"] for client in final.values()]
                row = {"escenario": scenario, "modelo": model, "etapa": stage, "PMAE": np.mean(scores)}
                if stage == "local" and scenario == "users":
                    row |= {"mínimo": min(scores), "máximo": max(scores), "clientes": scores}
                rows.append(row)
    return pd.DataFrame(rows)


def figure_why_federate() -> pd.DataFrame:
    """When federating is needed: with hundreds of photos each centre adapts alone as well as with every photo
    pooled; with about 80 photos a user alone stays half-way, and federating closes most of the gap."""
    style()
    table = collaboration()
    stages = list(STAGES)
    panels = {"silos": ("(a) Tres centros", "cientos o miles de fotos cada uno"),
              "users": ("(b) Ocho usuarios", "unas 80 fotos cada uno")}
    figure, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.25), sharey=True, layout="constrained")
    for axis, (scenario, (title, photos)) in zip(axes, panels.items()):
        axis.axvspan(1.5, 3.5, color=BAND, linewidth=0)
        for model in ("v2", "dinov2_s"):
            part = table[(table.escenario == scenario) & (table.modelo == model)].set_index("etapa")
            values = part.loc[stages, "PMAE"]
            axis.plot(range(len(stages)), values, color=CHOSEN[model], marker="o", markersize=4.5, zorder=3,
                      label=NAMES[model])
            above = model == "v2"
            clients = part.loc["local", "clientes"] if scenario == "users" else []
            axis.scatter(np.full(len(clients), 1 + (0.14 if above else -0.14)), clients, s=7, color=CHOSEN[model],
                         alpha=0.6, linewidths=0, zorder=2)
            for x, value in enumerate(values):
                if x == 0 and scenario == "silos" and not above:
                    continue  # the two start points coincide (56,1 and 56,4): one label is enough
                if x == 0 and not above:  # under the start point, clear of the line that leaves it
                    axis.annotate(comma(value), (x, value), xytext=(6, -9), textcoords="offset points", ha="right",
                                  va="top", fontsize=8.5)
                    continue
                if x == 1 and scenario == "users":  # beside the users' dots, not over them
                    axis.annotate(comma(value), (x, value), xytext=(15 if above else -15, 0), textcoords="offset points",
                                  ha="left" if above else "right", va="center", fontsize=8.5)
                    continue
                axis.annotate(comma(value), (x, value), xytext=(0, 6 if above else -6), textcoords="offset points",
                              ha="center", va="bottom" if above else "top", fontsize=8.5)
        axis.set_xticks(range(len(stages)), STAGES.values(), fontsize=8, linespacing=1.1)
        axis.set(title=title, xlim=(-0.45, len(stages) - 0.5), ylim=(0, 97))
        axis.grid(axis="x", visible=False)
        axis.tick_params(axis="x", length=0)
        axis.text(0.985, 0.975, photos, transform=axis.transAxes, ha="right", va="top", fontsize=8.5, color=MUTED)
    axes[0].set_ylabel("PMAE medio (%)")
    axes[0].legend(loc="upper right", bbox_to_anchor=(1.0, 0.92), handlelength=1.3, borderaxespad=0.2, labelspacing=0.25)
    save(figure, "por-que-federar")
    return table.drop(columns="clientes").round(1)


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
    figure = plt.figure(figsize=(WIDTH, 3.25))
    grid = figure.add_gridspec(3, 6, width_ratios=[1, 1, 1, 1, 1.0, 3.3], wspace=0.04, hspace=0.08)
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
                axis.set_ylabel(name.replace("NutritionVerse-Real", "NutritionVerse-\nReal"), fontsize=8)
    right = grid[:, 5].subgridspec(2, 1, hspace=0.78)
    masses = figure.add_subplot(right[0])
    bins = np.geomspace(15, 2500, 28)
    for source, name in DATASETS.items():
        counts, edges = np.histogram(samples[f"{source}_mass"], bins=bins)
        masses.step(edges[:-1], counts / counts.sum() * 100, where="post", color=DATASET_COLOURS[source], label=name)
    masses.set(xscale="log", xlabel="masa real del plato (g)", ylabel="% de las fotos", title="(b) Tamaño de las raciones")
    masses.set_xticks([20, 50, 100, 200, 500, 2000], ["20", "50", "100", "200", "500", "2.000"])
    masses.minorticks_off()
    for name, x, y, align in (("Nutrition5k", 17, 8.5, "left"), ("OmniFood8K", 150, 19.5, "right"),
                              ("NutritionVerse-\nReal", 800, 17, "left")):
        masses.text(x, y, name, fontsize=8, ha=align, va="center", linespacing=1.1)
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
    space.set(xscale="log", yscale="log", xlabel="aumento del plato (recorte central)",
              ylabel="masa predicha / real", title="(c) Masa según el encuadre")
    space.set_xticks([1, 1.54, 2, 2.5, 3.33], ["×1", "×1,5", "×2", "×2,5", "×3,3"])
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
