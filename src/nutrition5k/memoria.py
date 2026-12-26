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

from .dataset import CROP_BOX, GROUPS_FILE, METADATA_FILES, SPLIT_FILES
from .results import (OUTPUTS, TARGETS, _bootstrap, finalists, load_edge, load_heads, load_runs, paired_error_ci,
                      recipe_changes)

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

# Colours. A model keeps its hue in every figure (the two DINOv2 share a warm one, light and dark) and a dataset has
# its own, so that a colour never stands for a model in one figure and for a dataset in another. Both sets pass the
# all-pairs checks for colour-blind readers on white.
INK, MUTED, GRID, GREY = "#1c1c1c", "#5f5f5f", "#e6e6e6", "#a8a8a8"
BLUE, ORANGE, RED = "#2b67a8", "#cf7a33", "#932b1a"
BAND = "#efefef"  # background of a "no real difference" band
CHOSEN = {"v2": BLUE, "dinov2_s": ORANGE, "dinov2_l": RED}
SHORT = {"v2": "MobileNetV2", "v4m": "V4-Conv-M", "v4hm": "V4-Hybrid-M", "deit_t": "DeiT-Tiny", "dinov2_s": "DINOv2-S",
         "swin_t": "Swin-T", "dinov2_l": "DINOv2-L", "dinov3_l": "DINOv3-L"}

INGREDIENTES = {"olive oil": "aceite de oliva", "chicken": "pollo", "cheese pizza": "pizza de queso",
                "almonds": "almendras", "scrambled eggs": "huevos revueltos", "pork": "cerdo", "beef": "ternera",
                "bacon": "beicon", "sausage": "salchicha", "salmon": "salmón", "egg whites": "claras de huevo",
                "pizza": "pizza", "steak": "filete", "fish": "pescado", "roasted potatoes": "patatas asadas",
                "grilled chicken": "pollo a la plancha", "broccoli": "brócoli", "berries": "frutos rojos"}

# Width of the report's text block in inches (A4 with 2.8 cm margins). Figures are drawn at the size they are
# printed, so 9 pt here is 9 pt on paper: a figure included at 0.86\textwidth is drawn 0.86 * WIDTH wide.
WIDTH = 6.06


def style() -> None:
    """Report look: the text's own typeface (Latin Modern) at its printed size, hairline grid, no top or right
    spine, fonts embedded in the PDF."""
    plt.rcParams.update({
        "font.family": ["Latin Modern Roman", "DejaVu Serif"], "mathtext.fontset": "cm",
        "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
        "legend.fontsize": 8.5, "axes.titlelocation": "left", "axes.titlepad": 5,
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
    """Where the test error comes from: every model fails on the same dishes, the bias with the size of the portion,
    and the error of the calories against the error of the mass."""
    from matplotlib.colors import LinearSegmentedColormap

    style()
    true, _ = metadata()
    predicted = predictions()
    chosen = {model: predicted[model] for model in CHOSEN}
    calibration = size_calibration(chosen, true)
    split = calorie_split(predicted, true)
    errors = pd.DataFrame({model: np.mean([(frame.total_calories - true.total_calories.loc[frame.index]).abs()
                                           for frame in seeds], axis=0) for model, seeds in predicted.items()},
                          index=predicted["v2"][0].index)
    figure = plt.figure(figsize=(WIDTH, 4.15), layout="constrained")
    top, bottom = figure.add_gridspec(2, 1, height_ratios=[1, 1.45], hspace=0.09)
    strip = figure.add_subplot(top)
    rows = ["dinov2_l", *[model for model in reversed(RUNS) if model != "dinov2_l"]]
    ranks = errors.sort_values("dinov2_l")[rows].rank(pct=True) * 100
    image = strip.imshow(ranks.T, aspect="auto", interpolation="nearest", vmin=0, vmax=100, rasterized=True,
                         cmap=LinearSegmentedColormap.from_list("error", ["#f7f2ee", "#dba98c", "#8a2716"]))
    for row in range(1, len(rows)):
        strip.axhline(row - 0.5, color="white", linewidth=1.6)
        strip.annotate(comma(spearman(errors.dinov2_l, errors[rows[row]]), 2), (1, row),
                       xycoords=("axes fraction", "data"), xytext=(5, 0), textcoords="offset points", va="center",
                       fontsize=8.5)
    strip.annotate("$\\rho$", (1, 0), xycoords=("axes fraction", "data"), xytext=(9, 0), textcoords="offset points",
                   va="center", fontsize=9)
    strip.set_yticks(range(len(rows)), [NAMES[model] for model in rows])
    strip.set(xticks=[], title="(a) Los 507 platos de prueba, ordenados por el error de calorías de DINOv2-L")
    strip.grid(visible=False)
    strip.tick_params(length=0)
    for spine in strip.spines.values():
        spine.set_visible(False)
    bar = figure.colorbar(image, ax=strip, location="bottom", shrink=0.42, aspect=32, pad=0.03, ticks=[0, 100])
    bar.ax.set_xticklabels(["menos error", "más error"], fontsize=8.5)
    bar.ax.tick_params(length=0)
    bar.outline.set_visible(False)

    left, right = [figure.add_subplot(cell) for cell in bottom.subgridspec(1, 2, width_ratios=[1.2, 1], wspace=0.07)]
    for model, colour in CHOSEN.items():
        left.plot(calibration["media real"], calibration[model], color=colour, marker="o", markersize=4, label=NAMES[model])
    left.axhline(1, color=INK, linewidth=0.7)
    left.set(xscale="log", xlabel="masa real, media de cada quintil (g)", ylabel="masa predicha / masa real",
             title="(b) Sesgo según el peso del plato", xlim=(36, 500), ylim=(0.88, 1.37))
    left.set_xticks(calibration["media real"], [f"{value:.0f}" for value in calibration["media real"]])
    left.minorticks_off()
    left.yaxis.set_major_formatter(lambda value, _: comma(value))
    left.legend(loc="upper right", handlelength=1.4, borderaxespad=0.1, labelspacing=0.3)

    right.scatter(split["masa"], split["calorías"], s=6, color=CHOSEN["dinov2_l"], alpha=0.35, linewidths=0)
    line = np.array([0.45, 2.2])
    right.plot(line, line, color=INK, linewidth=0.7)
    right.set(xscale="log", yscale="log", xlim=(0.45, 2.2), ylim=(0.45, 2.2), xlabel="masa predicha / masa real",
              ylabel="kcal predichas / kcal reales", title="(c) Error de masa y de calorías")
    ticks = [0.5, 0.7, 1, 1.4, 2]
    for axis in (right.xaxis, right.yaxis):
        axis.set_ticks(ticks, [comma(tick) for tick in ticks])
        axis.set_ticks([], minor=True)
    shares = pd.DataFrame({model: calorie_shares(predicted, true, model) for model in CHOSEN}).T
    save(figure, "anatomia-error")
    return {"fuentes": error_sources(predicted, true).round(1), "calibración masa": calibration.round(3),
            "calibración calorías": size_calibration(chosen, true, "total_calories").round(3),
            "ración y composición": shares.round(3),
            "correlación de rangos entre modelos": errors.corr("spearman").round(2)}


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


def relative_errors(target: str = "total_mass", least: float = 0) -> pd.DataFrame:
    """Mean over the test dishes of the absolute error as a percentage of the true value, for the three chosen models
    (mean of their three seeds). It explodes on the tiny dishes: ``least`` leaves out those under that value."""
    true, _ = metadata()
    rows = {}
    for model, seeds in predictions(models=CHOSEN).items():
        truth = true.loc[seeds[0].index, target]
        truth = truth[truth >= least]
        rows[NAMES[model]] = {"platos": len(truth), "error medio (%)": np.mean(
            [100 * ((frame.loc[truth.index, target] - truth).abs() / truth).mean() for frame in seeds])}
    return pd.DataFrame(rows).T


def figure_dish_errors() -> pd.DataFrame:
    """How many dishes are estimated within each relative error: cumulative share of the test dishes for mass and
    for calories, with the share under 20 % written next to each name."""
    style()
    colours = {NAMES[model]: colour for model, colour in CHOSEN.items()} | {"línea base": GREY}
    order = [NAMES["dinov2_l"], NAMES["dinov2_s"], NAMES["v2"], "línea base"]
    figure, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.7), sharey=True, layout="constrained")
    rows = {}
    for axis, (target, title) in zip(axes, (("total_mass", "(a) Masa"), ("total_calories", "(b) Calorías"))):
        shares = dish_error_shares(target)
        axis.axvline(20, color=MUTED, linewidth=0.7, linestyle=(0, (5, 3)), zorder=1)
        for name in reversed(order):
            axis.plot(shares.index, shares[name], color=colours[name], linewidth=1.6)
            axis.scatter(20, shares.loc[20.0, name], s=18, color=colours[name], zorder=3, edgecolor="white", linewidth=0.7)
        lines = [plt.Line2D([], [], color=colours[name], linewidth=1.6) for name in order]
        axis.legend(lines, [f"{name}: {comma(shares.loc[20.0, name])} %" for name in order], loc="lower right",
                    title="platos con error < 20 %", title_fontsize=8.5, alignment="left", handlelength=1.3,
                    labelspacing=0.25, borderaxespad=0.1, fontsize=8.5, frameon=True, facecolor="white", edgecolor="none",
                    framealpha=0.9, borderpad=0.2)
        axis.set(xlim=(0, 100), ylim=(0, 100), title=title, xlabel="error del plato (% de su valor real)")
        axis.set_xticks([0, 20, 40, 60, 80, 100])
        rows[SPANISH[target]] = shares.loc[[10.0, 20.0, 30.0, 50.0]].T
    axes[0].set_ylabel("platos con un error menor (%)")
    save(figure, "error-por-plato")
    return pd.concat(rows).round(1)


def figure_pairs() -> pd.DataFrame:
    """Per-dish difference of absolute error between the three chosen models, with its 95 % interval over physical
    plates (``results.paired_error_ci``), in points of PMAE: grams or kcal over the mean true value of the target."""
    style()
    runs = load_runs(["mobilenet", "plain_vit"], "full")
    models = finalists(runs, [Path(RUNS[model]).name for model in CHOSEN])
    label = {row.backbone: f"{row.backbone} (ft_{row.unfreeze})" for row in models.itertuples()}
    pairs = [("v2", "dinov2_s"), ("dinov2_s", "dinov2_l"), ("v2", "dinov2_l")]
    table = paired_error_ci(models, [(label[first], label[second]) for first, second in pairs], "test")
    true, _ = metadata()
    means = true.loc[predictions(models=["v2"])["v2"][0].index, list(TARGETS)].mean()
    figure, axes = plt.subplots(1, 3, figsize=(WIDTH, 1.95), sharex=True, sharey=True, layout="constrained")
    for axis, (first, second) in zip(axes, pairs):
        values = table.loc[f"{label[first]} − {label[second]}"]
        axis.axvline(0, color=INK, linewidth=0.7)
        for row, (target, column) in enumerate(zip(TARGETS, table.columns.unique(level=0))):
            middle, low, high = 100 * values[column] / means[target]
            axis.plot([low, high], [row, row], color=MUTED, linewidth=1.4, solid_capstyle="butt")
            axis.scatter(middle, row, s=26, color=INK, zorder=3, edgecolor="white", linewidth=0.6)
        axis.set(title=f"{NAMES[first]}\nmenos {NAMES[second]}", ylim=(len(TARGETS) - 0.5, -0.5))
        axis.grid(axis="y", visible=False)
        axis.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(len(TARGETS)), [SPANISH[target] for target in TARGETS])
    axes[1].set_xlabel("diferencia de error (puntos de PMAE), con su intervalo del 95 %")
    save(figure, "diferencias-por-pares")
    return table.round(2)


def mean_pmae_gap(first: str, second: str) -> pd.DataFrame:
    """Mean PMAE of ``first`` minus the one of ``second`` on the same dishes, in points, with its 95 % interval over
    physical plates, on validation and on test."""
    true, _ = metadata()
    groups = pd.read_csv(DATA / GROUPS_FILE, index_col="dish_id")["group"]
    rows = {}
    for split in ("val", "test"):
        predicted = predictions(split, (first, second))
        real = true.loc[predicted[first][0].index]
        error = {model: sum((frame - real).abs() for frame in seeds) / len(seeds) for model, seeds in predicted.items()}
        gap = (100 * (error[first] - error[second]) / real.mean()).mean(axis=1).to_frame("gap")
        rows[split] = {"difference": gap["gap"].mean()} | _bootstrap(gap, groups)["gap"].to_dict()
    return pd.DataFrame(rows).T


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
    figure, axes = plt.subplots(2, count // 2, figsize=(0.84 * WIDTH, 4.2))
    for axis, dish in zip(axes.flat, shared[:count]):
        left, top, side = CROP_BOX
        with Image.open(DATA / "imagery/realsense_overhead" / dish / "rgb.png") as image:
            axis.imshow(image.convert("RGB").crop((left, top, left + side, top + side)))
        name, grams = max(ingredients[dish], key=lambda item: item[1])
        real, guess = true.loc[dish, "total_calories"], large.loc[dish, "total_calories"]
        axis.set_axis_off()
        axis.text(0, -0.04, f"{real:.0f} kcal, predice {guess:.0f}\n{grams:.0f} g de {INGREDIENTES.get(name, name)}",
                  transform=axis.transAxes, va="top", fontsize=8.5, linespacing=1.3)
        rows.append({"plato": dish, "kcal reales": real, "kcal predichas": guess, "ingrediente mayor": name, "gramos": grams})
    figure.subplots_adjust(wspace=0.05, hspace=0.27, left=0, right=1, top=1, bottom=0.1)
    save(figure, "platos-dificiles")
    table = pd.DataFrame(rows).set_index("plato").round(0)
    calories = true.loc[large.index, "total_calories"]
    table.attrs |= {"compartidos": len(shared),
                    "en el quintil con más calorías": int((calories.rank(pct=True) > 0.8)[shared].sum()),
                    "DINOv2-L se queda corto": int((large["total_calories"] < calories)[shared].sum())}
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
    """Where the improvement comes from: the validation error of each of the twelve backbones after each decision
    (one line per backbone, from the common baseline), their mean and the large reference."""
    style()
    table, backbones = cascade(), cascade_backbones()
    large = json.loads((OUTPUTS / f"{RUNS['dinov2_l']}-s0" / "evaluation_val.json").read_text())["mean_pmae"]
    figure, axis = plt.subplots(figsize=(0.92 * WIDTH, 2.95), layout="constrained")
    steps, base = np.arange(len(table)), table["mean"].iloc[0]
    for backbone, values in backbones.iterrows():
        chosen = backbone in CHOSEN
        axis.plot(steps, [base, *values], color=CHOSEN.get(backbone, GREY), linewidth=1.5 if chosen else 0.8,
                  marker="o", markersize=3.6 if chosen else 2.4, zorder=3 if chosen else 2)
    axis.plot(steps, table["mean"], color=INK, linewidth=1.1, linestyle=(0, (4, 2)), zorder=4)
    axis.scatter(len(table), large, s=30, color=CHOSEN["dinov2_l"], zorder=5)
    means = [*table["mean"], large]
    for x, (previous, current) in enumerate(zip(means, means[1:]), start=1):
        highest = table["max"].iloc[x] if x < len(table) else large
        axis.text(x, highest + 2.6, f"{comma(current)}", ha="center", fontsize=9)
        axis.text(x, highest + 6.6, f"(−{comma(previous - current)})", ha="center", fontsize=8.5, color=MUTED)
    axis.text(0.08, base + 0.8, comma(base), ha="left", va="bottom", fontsize=9)
    axis.set_xticks([*steps, len(table)], [*table.index, "DINOv2-L\n(6 bloques)"])
    axis.set(ylabel="PMAE medio en validación (%)", ylim=(12, 72), xlim=(-0.3, len(table) + 0.4))
    axis.grid(axis="x", visible=False)
    axis.tick_params(axis="x", length=0)
    handles = [plt.Line2D([], [], color=CHOSEN[model], marker="o", markersize=3.6, linewidth=1.5) for model in ("v2", "dinov2_s")]
    handles += [plt.Line2D([], [], color=GREY, marker="o", markersize=2.4, linewidth=0.8),
                plt.Line2D([], [], color=INK, linewidth=1.1, linestyle=(0, (4, 2)))]
    axis.legend(handles, [NAMES["v2"], NAMES["dinov2_s"], "los otros diez", "media de los doce"], loc="upper right",
                handlelength=1.8, borderaxespad=0.1, labelspacing=0.3)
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
              "r256 weights · image_size 256": "entrada de 256 píxeles", "weight_decay 0.05": "weight decay de 0,05",
              "drop_path_rate 0.1": "drop path de 0,1"}
    screen = 2 * 0.446 * np.sqrt(4 / 3)  # one run against a 3-seed mean (see the report, section "umbral")
    figure, axis = plt.subplots(figsize=(0.9 * WIDTH, 2.55), layout="constrained")
    axis.axvspan(-screen, screen, color=BAND, linewidth=0)
    axis.axvline(0, color=INK, linewidth=0.7)
    limit = 6.0
    for row, (change, label) in enumerate(labels.items()):
        part = changes[changes.change == change].sort_values("delta")
        previous, level = -np.inf, 0
        for _, run in part.iterrows():
            chosen = run.backbone in CHOSEN
            x = min(run.delta, limit)
            level = (level + 1) % 3 if x - previous < 0.13 else 0  # points that would overlap go one above the other
            previous = x
            axis.scatter(x, row - 0.22 * level, s=26, color=CHOSEN.get(run.backbone, GREY), edgecolor="white",
                         linewidth=0.6, zorder=3 if chosen else 2)
            if run.delta > limit:
                axis.annotate(f"+{comma(run.delta)}", (limit, row), xytext=(6, 0), textcoords="offset points",
                              fontsize=8.5, va="center")
    axis.set_yticks(range(len(labels)), labels.values())
    axis.set(xlim=(-2.1, limit + 0.75), ylim=(len(labels) - 0.5, -0.7),
             xlabel="cambio del PMAE medio en validación (puntos; negativo = mejora)")
    axis.grid(axis="y", visible=False)
    axis.tick_params(axis="y", length=0)
    handles = [plt.Line2D([], [], marker="o", linestyle="", markersize=5, color=colour)
               for colour in (CHOSEN["v2"], CHOSEN["dinov2_s"], GREY)] + [plt.Rectangle((0, 0), 1, 1, color=BAND)]
    axis.legend(handles, [NAMES["v2"], NAMES["dinov2_s"], "otros finalistas", f"ruido entre semillas (±{comma(screen, 2)})"],
                loc="lower right", handletextpad=0.5, handlelength=1.1, borderaxespad=0.2, labelspacing=0.3)
    save(figure, "receta-frente-al-ruido")
    return changes[["backbone", "change", "delta"]].round(2)


# ---------------------------------------------------------------------------------------------------------------
# Deployment
# ---------------------------------------------------------------------------------------------------------------

def edge_runs() -> pd.DataFrame:
    """The device measurements of the models trained with the common recipe. The distilled DINOv2-S is the same
    ``backbone`` in ``load_edge`` and the report gives its latency apart."""
    edge = load_edge()
    return edge[~edge.run.str.contains("kdfeat")]


def precision(variant: str) -> str:
    return "int8" if variant.startswith("int8") else "16 bits" if variant.startswith(("w8a16", "mixed")) else "flotante"


def compatibility() -> pd.DataFrame:
    """For each model and phone, the fastest variant that keeps the accuracy (validation change below the tie
    threshold, measured on that phone) and runs wholly on the NPU; without one, the fastest accurate variant of
    any kind, which in practice runs on the CPU."""
    edge = edge_runs()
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
    """Model x device grid: what precision each model needs to run accurately on each NPU and how long it takes. The
    shade grows with the precision the NPU needs; white cells run on the CPU."""
    style()
    table = compatibility()
    onboard = board()
    devices = [*PHONES.values(), "Arduino UNO Q"]
    heads = ["Galaxy S25\n(gama alta)", "Galaxy S23\n(gama alta, 2023)", "Snapdragon 7 Gen 4\n(gama media)",
             "Galaxy A73\n(gama media, 2022)", "Arduino UNO Q\n(placa)"]
    shades = {"int8": ("#d5e0ea", INK), "16 bits": ("#94b1cb", INK), "flotante": ("#4a769e", "white"),
              "CPU": ("white", INK), "nada": ("white", MUTED)}
    figure, axis = plt.subplots(figsize=(0.99 * WIDTH, 2.75), layout="constrained")
    for row, model in enumerate(RUNS):
        for column, device in enumerate(devices):
            if device == "Arduino UNO Q":
                kind, value = ("CPU", onboard.ms.get(model)) if model in onboard.index else ("nada", None)
            else:
                cell = table[(table.modelo == model) & (table.dispositivo == device)]
                kind, value = (cell.iloc[0]["precisión"], cell.iloc[0]["ms"]) if len(cell) else ("nada", None)
            fill, ink = shades[kind]
            axis.add_patch(plt.Rectangle((column, row), 1, 1, facecolor=fill, edgecolor="white", linewidth=1.2))
            axis.text(column + 0.5, row + 0.52, "—" if value is None else duration(value), ha="center", va="center",
                      fontsize=9, color=ink)
    axis.set(xlim=(0, len(devices)), ylim=(len(RUNS), 0))
    axis.set_xticks(np.arange(len(devices)) + 0.5, heads, fontsize=8, linespacing=1.2)
    axis.set_yticks(np.arange(len(RUNS)) + 0.5, [NAMES[model] for model in RUNS], fontsize=9)
    axis.xaxis.tick_top()
    axis.tick_params(length=0, pad=4)
    axis.grid(visible=False)
    for side, spine in axis.spines.items():  # the rules of the report's tables
        spine.set_visible(side in ("top", "bottom"))
        spine.set_color(INK)
        spine.set_linewidth(0.7)
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=shades[kind][0], edgecolor=GREY if kind == "CPU" else "none",
                             linewidth=0.6) for kind in ("int8", "16 bits", "flotante", "CPU")]
    figure.legend(handles, ["NPU, int8", "NPU, activaciones de 16 bits", "NPU, coma flotante", "CPU"],
                  loc="outside lower center", ncol=4, handlelength=1.1, handleheight=1.0, columnspacing=1.6,
                  handletextpad=0.5)
    save(figure, "compatibilidad")
    return table.pivot(index="modelo", columns="dispositivo", values="ms").loc[list(RUNS), list(PHONES.values())].round(2)


def figure_pareto() -> pd.DataFrame:
    """Test error against latency on three devices, one panel each. The error of a model is the same on the three, so
    each model keeps its height and only moves sideways; the staircase is the frontier of the device."""
    style()
    table = compatibility()
    error = test_pmae()
    devices = {"Galaxy S25": ("(a) Galaxy S25", table[table.dispositivo == "Galaxy S25"].set_index("modelo")),
               "Galaxy A73": ("(b) Galaxy A73", table[table.dispositivo == "Galaxy A73"].set_index("modelo")),
               "Arduino UNO Q": ("(c) Arduino UNO Q", board().assign(**{"precisión": "CPU"}))}
    limits = {"Galaxy S25": (0.1, 60), "Galaxy A73": (0.25, 9000), "Arduino UNO Q": (25, 30000)}
    figure, axes = plt.subplots(1, 3, figsize=(WIDTH, 3.0), sharey=True, layout="constrained")
    rows = {}
    for axis, (device, (title, part)) in zip(axes, devices.items()):
        points = pd.DataFrame({"ms": part.ms, "PMAE": error, "cpu": part["precisión"] == "CPU"}).dropna()
        ordered = points.sort_values("ms")
        frontier = ordered[ordered.PMAE.cummin() == ordered.PMAE]
        low, high = limits[device]
        axis.step([*frontier.ms, high], [*frontier.PMAE, frontier.PMAE.iloc[-1]], where="post", color=INK, linewidth=0.8,
                  zorder=1)
        for model, point in points.iterrows():
            colour = CHOSEN.get(model, "#7d7d7d")
            axis.scatter(point.ms, point.PMAE, s=30, zorder=3, linewidth=1.3, edgecolor=colour,
                         color="white" if point.cpu else colour)
            if model in CHOSEN:
                axis.annotate(duration(point.ms), (point.ms, point.PMAE), xytext=(0, 6 if model == "v2" else -7),
                              textcoords="offset points", ha="center", va="bottom" if model == "v2" else "top", fontsize=8.5)
        ticks = [tick for tick in (1, 10, 100, 1000, 10000) if low <= tick <= high]
        axis.set(xscale="log", xlim=(low, high), title=title, xlabel="latencia por foto")
        axis.set_xticks(ticks, [f"{tick / 1000:.0f} s" if tick >= 1000 else f"{tick} ms" if len(ticks) < 4 or tick != 10 else ""
                                for tick in ticks])
        axis.minorticks_off()
        rows[device] = points.assign(frontera=points.index.isin(frontier.index))
    axes[0].set(ylabel="PMAE medio en prueba (%)", ylim=(16.1, 23.2))
    axes[0].set_yticks(range(17, 23))
    nudge = {"deit_t": 5.5, "v4m": -3.5, "v4hm": -5}  # points: three rows closer than a line of text
    for model, value in error.items():
        axes[-1].annotate(SHORT[model], (1, value), xycoords=("axes fraction", "data"), xytext=(4, nudge.get(model, 0)),
                          textcoords="offset points", va="center", fontsize=8.5, color=INK if model in CHOSEN else MUTED)
    handles = [plt.Line2D([], [], marker="o", linestyle="", markersize=5.5, color=MUTED),
               plt.Line2D([], [], marker="o", linestyle="", markersize=5.2, color="white", markeredgecolor=MUTED,
                          markeredgewidth=1.3), plt.Line2D([], [], color=INK, linewidth=0.8)]
    figure.legend(handles, ["en la NPU", "en la CPU", "frontera"], loc="outside lower center", ncol=3, handletextpad=0.4,
                  columnspacing=2)
    save(figure, "frontera-dispositivos")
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
    edge = edge_runs()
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
    the 255 levels of int8; (b) accuracy lost on the phone against the useful levels of that activation, with 8 bits
    and, following the line, with 16-bit activations."""
    style()
    table = quantization()
    figure = plt.figure(figsize=(WIDTH, 3.05), layout="constrained")
    grid = figure.add_gridspec(2, 2, width_ratios=[1, 1.75], wspace=0.05)
    for row, model in enumerate(("v2", "dinov2_s")):
        axis = figure.add_subplot(grid[row, 0])
        tensors = activation_levels(model)
        worst = tensors.loc[useful_levels(tensors).idxmin()]
        levels = (np.asarray(worst["muestra"]) - worst["min"]) / (worst["max"] - worst["min"]) * 255
        axis.hist(levels, bins=np.arange(0, 256, 2.5), color=CHOSEN[model], linewidth=0)
        axis.set(xlim=(0, 255), yticks=[], title="(a) Valores en los niveles de int8" if row == 0 else "")
        axis.set_xticks([0, 64, 128, 192, 255])
        axis.grid(visible=False)
        axis.spines["left"].set_visible(False)
        axis.text(0.0, 0.95, f"{NAMES[model]}:\n{comma(table.loc[model, 'niveles int8'])} niveles",
                  transform=axis.transAxes, va="top", fontsize=8.5, linespacing=1.25)
        if row == 1:
            axis.set_xlabel("nivel (0 = mínimo, 255 = máximo)")
    axis = figure.add_subplot(grid[:, 1])
    axis.axhspan(-0.75, THRESHOLD, color=BAND, linewidth=0)
    places = {"v2": (0, -10, "center"), "deit_t": (0, 9, "center"), "v4m": (-7, -4, "right"), "v4hm": (-7, 2, "right"),
              "swin_t": (-7, 2, "right"), "dinov2_s": (-3, -14, "right"), "dinov2_l": (-7, 3, "right"), "dinov3_l": (3, -11, "center")}
    for model, values in table.iterrows():
        colour, before, after = CHOSEN.get(model, "#7d7d7d"), values["cambio int8"], values["cambio int16"]
        axis.scatter(values["niveles int8"], before, s=34, zorder=3, color=colour, edgecolor="white", linewidth=0.7)
        x, y, align = places[model]
        axis.annotate(SHORT[model], (values["niveles int8"], before), xytext=(x, y), textcoords="offset points", ha=align,
                      va="center", fontsize=8.5)
        if pd.notna(after):
            axis.plot([values["niveles int8"], values["niveles int16"]], [before, after], color=colour, linewidth=0.8,
                      alpha=0.65, zorder=1)
            axis.scatter(values["niveles int16"], after, s=26, marker="s", zorder=3, linewidth=1.3, color="white",
                         edgecolor=colour)
    axis.set_xscale("log")
    axis.set_yscale("symlog", linthresh=2, linscale=0.7)
    axis.set(xlim=(0.002, 9000), ylim=(-0.75, 190), xlabel="niveles útiles de la activación peor tratada",
             ylabel="pérdida de PMAE medio (puntos)", title="(b) Pérdida medida en el Galaxy S25")
    axis.set_xticks([0.01, 0.1, 1, 10, 100, 1000], ["0,01", "0,1", "1", "10", "100", "1.000"])
    axis.set_yticks([0, 1, 5, 10, 50, 100], ["0", "1", "5", "10", "50", "100"])
    axis.minorticks_off()
    handles = [plt.Line2D([], [], marker="o", linestyle="", markersize=5.5, color=MUTED),
               plt.Line2D([], [], marker="s", linestyle="", markersize=4.8, color="white", markeredgecolor=MUTED,
                          markeredgewidth=1.3), plt.Rectangle((0, 0), 1, 1, color=BAND)]
    axis.legend(handles, ["int8 min–max", "activaciones de 16 bits", "conserva la precisión"], loc="upper right",
                handletextpad=0.5, handlelength=1.0, borderaxespad=0.1, labelspacing=0.3)
    save(figure, "niveles-cuantizacion")
    return table


VARIANTS = {"fp32 LiteRT": "flotante\npesos fp32", "fp16 LiteRT": "flotante\npesos fp16", "int8 LiteRT": "int8\npor defecto",
            "int8_minmax LiteRT": "int8\nmin–max", "mixed QNN": "precisión\nmixta", "w8a16 QNN": "w8a16"}


def variants(models=(*RUNS, "dinov3_l")) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Model x variant on the Galaxy S25 NPU: the change of the validation mean PMAE against the float ONNX model
    (points) and the latency (ms). A missing loss with a latency is a variant that ran and gave invalid outputs."""
    edge = edge_runs()
    edge = edge[(edge.device == "Samsung Galaxy S25 (Family)") & (edge.unit == "npu") & edge.variant.isin(VARIANTS)]
    loss = edge.pivot(index="backbone", columns="variant", values="val_delta").reindex(index=models, columns=VARIANTS)
    latency = edge.pivot(index="backbone", columns="variant", values="latency_ms").reindex(index=models, columns=VARIANTS)
    return loss, latency


def figure_variants() -> pd.DataFrame:
    """What each numerical variant costs each model on the phone: accuracy lost (the number and the shade) and
    latency. White cells keep the accuracy; the darker, the more is lost."""
    style()
    loss, latency = variants()
    steps = [(THRESHOLD, "white", INK), (5, "#f6e3da", INK), (20, "#e9bfaa", INK), (60, "#cf8064", INK),
             (np.inf, "#a5452e", "white")]
    figure, axis = plt.subplots(figsize=(0.97 * WIDTH, 3.45), layout="constrained")
    for row, model in enumerate(loss.index):
        for column, variant in enumerate(loss.columns):
            lost, time = loss.loc[model, variant], latency.loc[model, variant]
            if pd.isna(time):
                axis.text(column + 0.5, row + 0.5, "—", ha="center", va="center", color=MUTED)
                continue
            if pd.isna(lost):
                axis.text(column + 0.5, row + 0.5, "salida\nno válida", ha="center", va="center", fontsize=8.5,
                          linespacing=1.05)
                continue
            fill, ink = next((fill, ink) for limit, fill, ink in steps if lost < limit)
            axis.add_patch(plt.Rectangle((column, row), 1, 1, facecolor=fill, edgecolor="white", linewidth=1.2))
            sign = "+" if lost >= 0.005 else "−" if lost <= -0.005 else ""
            axis.text(column + 0.5, row + 0.36, sign + comma(abs(lost), 2 if abs(lost) < 10 else 1), ha="center",
                      va="center", fontsize=9.5, color=ink, fontweight="bold" if lost < THRESHOLD else "normal")
            axis.text(column + 0.5, row + 0.75, duration(time), ha="center", va="center", fontsize=8, color=ink)
    axis.set(xlim=(0, len(loss.columns)), ylim=(len(loss), 0))
    axis.set_xticks(np.arange(len(loss.columns)) + 0.5, VARIANTS.values(), fontsize=8.5, linespacing=1.2)
    axis.set_yticks(np.arange(len(loss)) + 0.5, [NAMES[model] for model in loss.index])
    axis.xaxis.tick_top()
    axis.tick_params(length=0, pad=4)
    axis.grid(visible=False)
    for side, spine in axis.spines.items():
        spine.set_visible(side in ("top", "bottom"))
        spine.set_color(INK)
        spine.set_linewidth(0.7)
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=fill, edgecolor=GREY if fill == "white" else "none", linewidth=0.6)
               for _, fill, _ in steps]
    figure.legend(handles, ["menos de 0,73 puntos", "hasta 5", "hasta 20", "hasta 60", "más de 60"],
                  loc="outside lower center", ncol=5, handlelength=1.1, handleheight=1.0, columnspacing=1.5,
                  handletextpad=0.5)
    save(figure, "cuantizacion-variantes")
    return pd.concat({"pérdida": loss.round(2), "ms": latency.round(2)})


def cost_proxies() -> pd.DataFrame:
    """Does a cheap proxy predict latency? Spearman correlation over the six finalists of the backbone's parameters
    and MACs with the float latency on each unit of the Galaxy S25 and with the latency on the board."""
    from .results import backbone_costs

    runs = load_runs()
    final = finalists(runs, [Path(run).name for model, run in RUNS.items() if model != "dinov2_l"])
    costs = backbone_costs(final, level=None, repeats=1).loc[[model for model in RUNS if model != "dinov2_l"]]
    edge = edge_runs()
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
    """How much has to be adapted to learn a new camera: the error after each option, from nothing to the trained
    layers, with the parameters each one trains."""
    style()
    table = adaptation_ladder()
    steps = {"sin adaptar": None, "escala": None, "encuadre": None, "cabeza": "parámetros cabeza",
             "LoRA y cabeza": "parámetros LoRA", "capas de\nla receta": "parámetros completo"}
    figure, axis = plt.subplots(figsize=(0.92 * WIDTH, 2.95), layout="constrained")
    constant = table["constante"].iloc[0]
    axis.axvline(constant, color=MUTED, linewidth=0.8, linestyle=(0, (5, 3)), zorder=1)
    axis.annotate(f"predecir siempre\nla mediana: {comma(constant)}", (constant, len(steps) - 0.5), xytext=(4, 2),
                  textcoords="offset points", fontsize=8.5, color=MUTED, va="bottom", linespacing=1.2)
    for row, (step, count) in enumerate(steps.items()):
        for shift, model in ((-0.19, "v2"), (0.19, "dinov2_s")):
            value = table.loc[model, step]
            axis.barh(row + shift, value, height=0.34, color=CHOSEN[model], zorder=2)
            inside = step == "encuadre"  # there the line of the constant prediction runs next to the bar
            axis.annotate(comma(value), (value, row + shift), xytext=(-3 if inside else 3, -0.5), va="center",
                          textcoords="offset points", ha="right" if inside else "left", fontsize=8.5,
                          color="white" if inside else INK, zorder=3)
            trained = "0" if count is None else comma(table.loc[model, count] / 1e6, 2)
            axis.annotate(trained, (1, row + shift), xycoords=("axes fraction", "data"), xytext=(38, 0),
                          textcoords="offset points", ha="right", va="center", fontsize=8.5)
    axis.annotate("millones de\nparámetros\nentrenados", (1, -0.62), xycoords=("axes fraction", "data"), xytext=(38, 0),
                  textcoords="offset points", ha="right", va="bottom", fontsize=8.5, linespacing=1.15)
    axis.set_yticks(range(len(steps)), [step.replace("\n", " ") for step in steps])
    axis.set(xlim=(0, 97), ylim=(len(steps) - 0.45, -0.6), xlabel="PMAE medio en NutritionVerse-Real (%)")
    axis.grid(axis="y", visible=False)
    axis.tick_params(axis="y", length=0)
    handles = [plt.Rectangle((0, 0), 1, 1, color=CHOSEN[model]) for model in ("v2", "dinov2_s")]
    axis.legend(handles, [NAMES["v2"], NAMES["dinov2_s"]], loc="lower left", bbox_to_anchor=(-0.01, 1.0), ncol=2,
                handlelength=1.0, handleheight=0.9, handletextpad=0.5, columnspacing=1.5, borderaxespad=0.2)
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
    """Serving two cameras: each option placed by its error on Nutrition5k and on NutritionVerse-Real. The line joins
    the starting model and the one federated among users, with the adapter at 25, 50 and 75 %."""
    style()
    table = two_cameras()
    names = {"modelo de partida": "partida", "solo usuarios": "solo usuarios",
             "FedAvg con Nutrition5k": "FedAvg", "FedNova con Nutrition5k": "FedNova",
             "adaptador aparte": "dos adaptadores", "fotos juntas": "fotos juntas"}
    places = {"modelo de partida": (7, 3, "left"), "solo usuarios": (0, -8, "center"), "FedAvg con Nutrition5k": (8, 0, "left"),
              "FedNova con Nutrition5k": (8, 2, "left"), "adaptador aparte": (-6, -1, "right"), "fotos juntas": (8, -5, "left")}
    path = ["modelo de partida", "interpolar 0.25", "interpolar 0.5", "interpolar 0.75", "solo usuarios"]
    figure, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.2), sharex=True, sharey=True, layout="constrained")
    for axis, (title, model) in zip(axes, (("(a) DINOv2-S", "dinov2_s"), ("(b) MobileNetV2", "v2"))):
        part = table[table.modelo == model].set_index("opción")
        axis.plot(part.loc[path, "N5k"], part.loc[path, "NV-Real"], color=GREY, linewidth=1, marker="o", markersize=3,
                  zorder=1)
        for option, name in names.items():
            x, y = part.loc[option, "N5k"], part.loc[option, "NV-Real"]
            hollow = option == "adaptador aparte"
            axis.scatter(x, y, s=34, zorder=3, linewidth=1.4, edgecolor=CHOSEN[model],
                         color="white" if hollow else CHOSEN[model])
            dx, dy, align = places[option]
            axis.annotate(name, (x, y), xytext=(dx, dy), textcoords="offset points", ha=align,
                          va="top" if option == "solo usuarios" else "center", fontsize=8.5, linespacing=1.1)
        for option, share in zip(path[1:4], ("25 %", "50 %", "75 %")):
            axis.annotate(share, (part.loc[option, "N5k"], part.loc[option, "NV-Real"]), xytext=(5, 4),
                          textcoords="offset points", fontsize=8, color=MUTED)
        axis.set(xscale="log", yscale="log", xlim=(7, 210), ylim=(16.5, 112), title=title,
                 xlabel="PMAE medio en Nutrition5k (%)")
        axis.set_xticks([10, 20, 40, 80, 160], ["10", "20", "40", "80", "160"])
        axis.set_yticks([20, 40, 80], ["20", "40", "80"])
        axis.minorticks_off()
    axes[0].set_ylabel("PMAE medio en NutritionVerse-Real (%)")
    save(figure, "dos-camaras")
    return table.round(1)


STAGES = {"partida": "sin\nadaptar", "local": "cada uno\nsolo", "fedavg": "federado,\n1 media\npor época",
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
    panels = {"silos": "(a) Tres centros, cientos o miles de fotos", "users": "(b) Ocho usuarios, unas 80 fotos cada uno"}
    figure, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.95), sharey=True, layout="constrained")
    for axis, (scenario, title) in zip(axes, panels.items()):
        for shift, model in ((-0.2, "v2"), (0.2, "dinov2_s")):
            part = table[(table.escenario == scenario) & (table.modelo == model)].set_index("etapa")
            values = part.loc[stages, "PMAE"]
            axis.bar(np.arange(len(stages)) + shift, values, width=0.36, color=CHOSEN[model], label=NAMES[model], zorder=2)
            clients = part.loc["local", "clientes"] if scenario == "users" else []
            axis.scatter(np.full(len(clients), 1 + shift), clients, s=9, color="white", edgecolor=INK, linewidth=0.7, zorder=3)
            for x, value in enumerate(values):
                top = max([value, *clients]) if x == 1 else value
                axis.annotate(f"{value:.0f}", (x + shift, top), xytext=(0, 2.5), textcoords="offset points", ha="center",
                              fontsize=8.5)
        axis.set_xticks(range(len(stages)), STAGES.values(), fontsize=8.5, linespacing=1.15)
        axis.set(title=title, xlim=(-0.5, len(stages) - 0.5), ylim=(0, 95))
        axis.grid(axis="x", visible=False)
        axis.tick_params(axis="x", length=0)
    axes[0].set_ylabel("PMAE medio (%)")
    axes[0].legend(loc="upper right", handlelength=1.0, handleheight=0.9, handletextpad=0.5, borderaxespad=0.1,
                   labelspacing=0.3)
    save(figure, "formas-de-federar")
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
DATASET_COLOURS = {"nutrition5k": "#1f7d4d", "omni": "#bd8a14", "nvreal": "#7d459e"}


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
    """The three datasets side by side, one row each: the mean of 300 photos as the model receives them, three
    examples and how much the dishes of all its photos weigh."""
    style()
    samples = dataset_features()
    accuracy, distance = dataset_separation(samples)
    weights = pd.read_csv(UNIFIED / "manifest.csv").groupby("source")["total_mass"]
    figure = plt.figure(figsize=(WIDTH, 3.15))
    grid = figure.add_gridspec(3, 6, width_ratios=[1, 1, 1, 1, 0.12, 2.1], wspace=0.05, hspace=0.12)
    bins = np.geomspace(15, 2500, 28)
    masses = None
    for row, (source, name) in enumerate(DATASETS.items()):
        for column, image in enumerate([samples[f"{source}_mean"], *samples[f"{source}_examples"]]):
            axis = figure.add_subplot(grid[row, column])
            axis.imshow(np.clip(image, 0, 1))
            axis.set(xticks=[], yticks=[])
            axis.grid(visible=False)
            for spine in axis.spines.values():
                spine.set_visible(False)
            if column == 0:
                axis.set_ylabel(name.replace("NutritionVerse-Real", "NutritionVerse-\nReal"), fontsize=8.5)
            if row == 0 and column < 2:
                axis.set_title("(a) Media" if column == 0 else "Ejemplos")
        masses = figure.add_subplot(grid[row, 5], sharex=masses, sharey=masses)
        mass = weights.get_group(source)
        counts, edges = np.histogram(mass, bins=bins)
        masses.bar(edges[:-1], counts / counts.sum() * 100, width=np.diff(edges), align="edge",
                   color=DATASET_COLOURS[source], edgecolor="white", linewidth=0.3)
        median = float(np.median(mass))
        masses.axvline(median, color=INK, linewidth=0.8)
        masses.annotate(f"mediana {median:.0f} g", (median, 23), xytext=(-4 if row == 2 else 4, 0),
                        textcoords="offset points", ha="right" if row == 2 else "left", va="center", fontsize=8.5)
        masses.set(xscale="log", ylim=(0, 26), yticks=[0, 10, 20])
        masses.yaxis.tick_right()
        masses.spines["left"].set_visible(False)
        masses.tick_params(axis="y", length=0)
        masses.set_xticks([20, 50, 200, 500, 2000], ["20", "50", "200", "500", "2.000"])
        masses.minorticks_off()
        masses.grid(axis="x", visible=False)
        masses.tick_params(axis="x", labelbottom=row == 2)
        if row == 0:
            masses.set_title("(b) Masa del plato (% de las fotos)")
    masses.set_xlabel("masa real (g)")
    save(figure, "fotos-tres-conjuntos")
    return {"etiquetas": dataset_table().round(2), "acierto al adivinar el conjunto": accuracy,
            "distancia entre centroides": distance.round(2), "reencuadre": reframed().round(2),
            "barrido": zoom_sweep().query("parte == 'informa'").round(2)}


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
