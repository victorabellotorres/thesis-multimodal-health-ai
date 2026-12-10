"""Command line of the project: ``python -m nutrition5k <command>``.

Each command parses its options and calls the module that does the work: data preparation, the baseline,
training, ONNX export and measurements on phones, the unified dataset and federated fine-tuning. Modules that
need the training extra are imported inside their command, so the data commands run without PyTorch.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PIL import Image

from .clear import clear_preparation
from .dataset import IMAGE_SIZE, OVERHEAD_DIR, OVERHEAD_FILES, TARGET_NAMES, load_dataset
from .download import download_overhead
from .errors import Nutrition5kError
from .evaluation import TARGET_UNITS
from .fetch import fetch_dataset_index
from .models.families import BACKBONES, FAMILY, FIXED_SIZE
from .preprocess import write_preprocess
from .training import run_average_baseline

DATA_ROOT = Path("data/nutrition5k")
OUTPUT_ROOT = Path("outputs/average-baseline")
# Trained runs go to outputs/<family>/<split>/<backbone>/<run>/.
RUNS_ROOT = Path("outputs")
# Dishes per download batch; `prepare` reports its progress after each one.
PREPARE_BATCH = 100


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Nutrition5k thesis experiments")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("clear", help="remove local Nutrition5k data preparation")
    commands.add_parser("fetch", help="download required metadata and overhead splits")
    check = commands.add_parser("check", help="check the local dataset")
    check.add_argument("--all", action="store_true", help="list every affected dish")
    commands.add_parser("prepare", help="download the overhead images, then preprocess")
    commands.add_parser(
        "preprocess",
        help="list dishes with impossible labels (left out of train and validation) and scan groups",
    )
    commands.add_parser("baseline", help="run the average baseline")
    train = commands.add_parser("train", help="train a regressor on a backbone of any family")
    train.add_argument("--backbone", choices=BACKBONES, default="v4s")
    train.add_argument(
        "--unfreeze",
        default="all",
        help="backbone stages to train from the end: 0 (frozen), N, or all",
    )
    train.add_argument(
        "--heads", choices=("single", "grouped", "per-target"), default="single"
    )
    train.add_argument(
        "--hidden",
        type=int,
        action="append",
        help="shared FC layer size, repeatable; 0 for none (default: 512)",
    )
    train.add_argument("--image-size", type=int, default=224)
    train.add_argument("--epochs", type=int, default=30)
    train.add_argument("--batch-size", type=int, default=32)
    train.add_argument("--num-workers", type=int, default=4)
    train.add_argument("--seed", type=int, default=0)
    train.add_argument("--backbone-lr", type=float, default=1e-4)
    train.add_argument("--head-width", type=int, default=256, help="hidden layer of each head; 0: linear")
    train.add_argument("--pooling", choices=("cls", "mean", "cls+mean"), help="plain ViTs only")
    train.add_argument("--augment", choices=("flip", "d4"), default="flip")
    train.add_argument("--schedule", choices=("constant", "cosine"), default="constant", help="lr schedule")
    train.add_argument("--weight-decay", type=float, default=0.01, help="AdamW, on every parameter")
    train.add_argument("--drop-path", type=float, default=0.0, help="stochastic depth rate of the backbone")
    # Training-only extras (training/extras.py); runs that use them go to outputs/training_extras/.
    train.add_argument("--distill", choices=("features", "oof"), help="distil from a teacher (needs --teacher)")
    train.add_argument("--teacher", help="teacher run directory (features) or out-of-fold predictions CSV (oof)")
    train.add_argument("--distill-weight", type=float, help="β (features, default 1.0) or α (oof, default 0.5)")
    train.add_argument("--ingredient-weight", type=float, default=0.0, help="ingredient-presence head; 0: off")
    train.add_argument("--depth-weight", type=float, default=0.0, help="height-grid head; 0: off")
    train.add_argument("--fold", type=int, help="leave this fold of the train split out and predict it")
    train.add_argument("--folds", type=int, default=5)
    train.add_argument("--unified", action="store_true",
                       help="train on data/unified (Nutrition5k + OmniFood8K, unified.py); runs go to outputs/unified/")
    train.add_argument("--nvreal", action="store_true",
                       help="with --unified: also the NV-Real train photos (×4); runs go to outputs/unified_nvreal/")
    train.add_argument(
        "--all-seeds",
        action="store_true",
        help="run every fixed seed (0, 1, 2) and write mean ± SD across them",
    )
    heads = commands.add_parser(
        "heads",
        help="stage 1: train regression heads on a frozen backbone, from cached features",
    )
    heads.add_argument("--backbone", choices=BACKBONES, required=True)
    heads.add_argument(
        "--grid", action="store_true", help="the 9 heads of the reduced grid (ignores the head options)"
    )
    heads.add_argument("--heads", choices=("single", "grouped", "per-target"), default="single")
    heads.add_argument(
        "--hidden", type=int, action="append", help="shared FC layer size, repeatable; 0 for none (default: 512)"
    )
    heads.add_argument("--head-width", type=int, default=256, help="hidden layer of each head; 0: linear")
    heads.add_argument("--pooling", choices=("cls", "mean", "cls+mean"), help="plain ViTs only (default: cls, as timm)")
    heads.add_argument("--augment", choices=("flip", "d4"), default="flip")
    heads.add_argument("--schedule", choices=("constant", "cosine"), default="constant", help="lr schedule")
    heads.add_argument("--epochs", type=int, default=80)
    heads.add_argument("--seed", type=int, default=0)
    heads.add_argument("--num-workers", type=int, default=4, help="for the one-off feature extraction")
    vlm = commands.add_parser("vlm", help="zero-shot estimates from a vision-language model (reference)")
    vlm.add_argument("--model", required=True, help="model id at the provider, e.g. gemini-3.8-flash")
    vlm.add_argument("--provider", choices=("gemini", "local", "codex"), required=True,
                     help="codex: OpenAI models through the Codex CLI signed in with ChatGPT (use --workers 1)")
    vlm.add_argument("--split", choices=("test", "val", "omni_validation", "omni_test", "nvreal_test", "nvreal_validation"),
                     default="test", help="Nutrition5k test or validation, or an external set of data/unified")
    vlm.add_argument("--limit", type=int, help="only the first N dishes (prompt check on val)")
    vlm.add_argument("--workers", type=int, default=8, help="parallel requests")
    export = commands.add_parser(
        "export", help="export a trained run to ONNX and check it on validation and test (edge, no account)"
    )
    edge = commands.add_parser(
        "edge", help="measure an exported run on a Snapdragon phone with Qualcomm AI Hub"
    )
    for command in (export, edge):
        command.add_argument("--run", type=Path, required=True, help="run directory, e.g. outputs/mobilenet/full/v2/<run>")
    edge.add_argument("--precision", choices=("fp32", "fp16", "int8", "int8_minmax", "w8a16", "mixed"), default="fp32")
    edge.add_argument("--runtime", choices=("tflite", "qnn_dlc"), default="tflite", help="LiteRT or Qualcomm AI Engine Direct")
    edge.add_argument("--device", default="Samsung Galaxy S25 (Family)", help="a name from `qai-hub list-devices`")
    edge.add_argument("--unit", choices=("npu", "gpu", "cpu"), default="npu", help="compute unit asked for")
    edge.add_argument("--accuracy", action="store_true", help="also run the validation and test dishes on the phone")
    edge.add_argument("--calibration", type=int, default=500, help="training dishes for the quantize job")
    edge.add_argument("--no-wait", action="store_true", help="submit the jobs and return; a later call collects them")
    commands.add_parser("unified-build", help="write data/unified: Nutrition5k + OmniFood8K crops and NV-Real")
    unified_eval = commands.add_parser(
        "unified-eval", help="score runs on the OmniFood8K validation/test and NV-Real (outputs/unified/<split>/external/)"
    )
    unified_eval.add_argument("--run", type=Path, action="append", required=True, help="run directory, repeatable")
    unified_eval.add_argument("--sets", nargs="+", default=None,
                              help="omni_validation omni_test nvreal_test nvreal_validation")
    unified_eval.add_argument("--num-workers", type=int, default=4)
    cache = commands.add_parser("federated-cache", help="cache the 224 px inputs of the federated runs")
    cache.add_argument("--output", type=Path, required=True)
    cache.add_argument("--limit", type=int, default=None, help="first images of each set only (pilot)")
    cache.add_argument("--workers", type=int, default=8)
    federated = commands.add_parser("federated", help="federated, local or pooled fine-tuning of a Nutrition5k model")
    federated.add_argument("--cache", type=Path, required=True, help="folder written by federated-cache")
    federated.add_argument("--output", type=Path, default=Path("outputs/federated/full"))
    federated.add_argument("--scenario", choices=("silos", "users", "users_n5k"), default="silos")
    federated.add_argument("--model", choices=("v2", "dinov2_s"), default="v2")
    federated.add_argument("--method", choices=("local", "central", "fedavg", "fedprox", "fedper", "fedbn", "ffa",
                                                "scaffold", "fednova", "fedavgm", "fedadam", "dp"),
                           default="fedavg")
    federated.add_argument("--trainable", choices=("head", "lora", "full"), default="lora")
    federated.add_argument("--rounds", type=int, default=20)
    federated.add_argument("--seed", type=int, default=0)
    federated.add_argument("--lora-lr", type=float, default=1e-3)
    federated.add_argument("--eval-every", type=int, default=5)
    federated.add_argument("--clients", nargs="+", default=(), help="local runs of these silos only")
    federated.add_argument("--validation", action="store_true", help="also score the OmniFood8K validation")
    federated.add_argument("--local-fraction", type=float, default=1.0,
                           help="share of each client's round trained per round (more rounds: more frequent averaging)")
    federated.add_argument("--rank", type=int, default=8, help="LoRA rank (alpha = rank)")
    federated.add_argument("--participation", type=float, default=1.0, help="share of the clients in each round")
    federated.add_argument("--server-lr", type=float, default=1.0, help="server learning rate of fedavgm and fedadam")
    federated.add_argument("--noise", type=float, default=0.0, help="dp: noise multiplier z")
    federated.add_argument("--bits", type=int, default=32, help="8: updates quantised to 8 bits both ways")
    cost = commands.add_parser("federated-cost", help="CPU cost of one training step of a federated client")
    cost.add_argument("--model", choices=("v2", "dinov2_s"), required=True)
    cost.add_argument("--trainable", choices=("head", "lora", "full"), required=True)
    cost.add_argument("--batch", type=int, default=8)
    predict = commands.add_parser(
        "predict", help="estimate one dish from its overhead image with a trained run"
    )
    predict.add_argument(
        "--run", type=Path, required=True, help="run directory, e.g. outputs/mobilenet/full/v3/<run>"
    )
    predict.add_argument("image", type=Path, help="overhead rgb.png of one dish (640x480)")
    for name in ("check", "prepare", "baseline", "train", "heads", "vlm", "unified-eval"):
        commands.choices[name].add_argument(
            "--full", action="store_true", help="use the full split instead of the pilot"
        )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "clear":
            return _clear()
        if args.command == "fetch":
            return _fetch()
        if args.command == "prepare":
            return _prepare(args.full)
        if args.command == "preprocess":
            return _preprocess(DATA_ROOT)

        if args.command == "check":
            return _check(args.full, args.all)

        if args.command == "train":
            return _train(args)
        if args.command == "heads":
            return _heads(args)
        if args.command == "predict":
            return _predict(args.run, args.image)
        if args.command == "vlm":
            return _vlm(args)
        if args.command in ("export", "edge"):
            return _edge(args)
        if args.command == "unified-build":
            return _unified_build()
        if args.command == "unified-eval":
            return _unified_eval(args)
        if args.command == "federated-cache":
            from .federated import build_cache

            print(build_cache(args.output, limit=args.limit, workers=args.workers))
            return 0
        if args.command == "federated":
            return _federated(args)
        if args.command == "federated-cost":
            import json

            from .federated import train_step_cost

            print(json.dumps(train_step_cost(args.model, args.trainable, args.batch)))
            return 0

        dataset = load_dataset(DATA_ROOT, full=args.full)
        output = run_average_baseline(dataset, OUTPUT_ROOT)
        print(f"results written to {output}")
        return 0
    except Nutrition5kError as exc:
        print(f"nutrition5k: {exc}", file=sys.stderr)
        return 2


def _clear() -> int:
    summary = clear_preparation(DATA_ROOT)
    print(
        f"Nutrition5k preparation cleared: {summary.removed} directories removed, "
        f"{summary.absent} already absent"
    )
    return 0


def _fetch() -> int:
    summary = fetch_dataset_index(
        DATA_ROOT, progress=lambda message: print(message, file=sys.stderr)
    )
    print(
        f"dataset index ready: {summary.downloaded} files downloaded, "
        f"{summary.skipped} already present"
    )
    return 0


def _check(full: bool, show_all: bool = False) -> int:
    """Report overhead image coverage; return 1 if any dish has no RGB image or an unexpected size."""
    dataset = load_dataset(DATA_ROOT, full=full)
    print(f"{dataset.mode}: {len(dataset.train)} train, {len(dataset.test)} test")
    without_image: list[str] = []
    without_depth: list[str] = []
    wrong_size: list[str] = []
    for split, records in (("train", dataset.train), ("test", dataset.test)):
        with_image = [record for record in records if record.image]
        print(f"  {split}: {len(with_image)}/{len(records)} dishes with an overhead image")
        without_image += [record.dish_id for record in records if not record.image]
        for record in with_image:
            if not (record.image.parent / OVERHEAD_FILES[1]).is_file():
                without_depth.append(record.dish_id)
            with Image.open(record.image) as image:
                if image.size != IMAGE_SIZE:
                    wrong_size.append(f"{record.dish_id} ({image.size[0]}x{image.size[1]})")
    size = "x".join(map(str, IMAGE_SIZE))
    if without_depth:
        print(f"{len(without_depth)} dishes have no depth image (unused by the models): " + _dishes(without_depth, show_all))
    if wrong_size:
        print(f"{len(wrong_size)} images are not {size}, as CROP_BOX assumes: " + _dishes(wrong_size, show_all))
    if without_image:
        print(f"{len(without_image)} dishes have no overhead image: " + _dishes(without_image, show_all))
    if not (without_image or wrong_size):
        print(f"all {len(dataset.train) + len(dataset.test)} dishes have a {size} overhead image")
        return 0
    return 1


def _dishes(dish_ids: list[str], show_all: bool, shown: int = 5) -> str:
    if show_all or len(dish_ids) <= shown:
        return ", ".join(dish_ids)
    return ", ".join(dish_ids[:shown]) + f", ... ({len(dish_ids) - shown} more, see --all)"


def _preprocess(root: Path) -> int:
    excluded, groups = write_preprocess(root)
    print(
        f"preprocess: {excluded} excluded dishes (left out of train and validation), "
        f"{groups} scan groups (validation holds out whole groups), written to {root}"
    )
    return 0


def _prepare(full: bool) -> int:
    """Download the overhead images of the dishes that lack them, then preprocess."""
    dataset = load_dataset(DATA_ROOT, full=full)
    pending = [
        record
        for record in dataset.train + dataset.test
        if not all(
            (dataset.root / OVERHEAD_DIR / record.dish_id / name).is_file() for name in OVERHEAD_FILES
        )
    ]
    downloaded = skipped = missing = 0
    failed: list[str] = []
    for start in range(0, len(pending), PREPARE_BATCH):
        batch = tuple(pending[start : start + PREPARE_BATCH])
        summary = download_overhead(
            batch, dataset.root, progress=lambda message: print(message, file=sys.stderr)
        )
        downloaded += summary.downloaded
        skipped += summary.skipped
        missing += summary.missing
        failed += summary.failed
        print(f"prepared {start + len(batch)}/{len(pending)} dishes", file=sys.stderr)
    print(
        f"{dataset.mode} ready: {len(pending) - len(failed)} dishes prepared, "
        f"{downloaded} files downloaded, {skipped} already present, {missing} unavailable"
    )
    _preprocess(dataset.root)
    if failed:
        print(
            f"{len(failed)} dishes failed and will be retried by the next prepare: "
            + ", ".join(failed),
            file=sys.stderr,
        )
        return 1
    return 0


def _train(args: argparse.Namespace) -> int:
    # Imported here so the data commands work without the optional training extra.
    from .training.regression import TrainConfig, run_seeds, run_training

    family = FAMILY[args.backbone]
    fixed = FIXED_SIZE.get(family)
    if fixed and args.image_size != fixed:
        raise Nutrition5kError(f"{family} backbones run at {fixed} px, not {args.image_size}")
    hidden = tuple(size for size in args.hidden or [512] if size)
    config = TrainConfig(
        backbone=args.backbone,
        unfreeze=None if args.unfreeze == "all" else int(args.unfreeze),
        heads=args.heads,
        hidden=hidden,
        image_size=args.image_size,
        epochs=args.epochs,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
        backbone_lr=args.backbone_lr,
        head_width=args.head_width,
        pooling=args.pooling,
        augment=args.augment,
        schedule=args.schedule,
        weight_decay=args.weight_decay,
        drop_path_rate=args.drop_path,
        distill=args.distill,
        teacher=args.teacher,
        distill_weight=args.distill_weight,
        ingredient_weight=args.ingredient_weight,
        depth_weight=args.depth_weight,
        fold=args.fold,
        folds=args.folds,
    )
    if bool(args.distill) != bool(args.teacher):
        raise Nutrition5kError("--distill and --teacher go together")
    if args.nvreal and not args.unified:
        raise Nutrition5kError("--nvreal needs --unified")
    if args.unified:
        from .unified import load_unified

        dataset = load_unified(full=args.full, nvreal=args.nvreal)
        root = RUNS_ROOT / ("unified_nvreal" if args.nvreal else "unified")
    else:
        dataset, root = load_dataset(DATA_ROOT, full=args.full), RUNS_ROOT / ("training_extras" if config.uses_extras else family)
    if not dataset.excluded:
        raise Nutrition5kError(
            "run `nutrition5k preprocess` first: train leaves out the excluded dishes "
            "and validates on whole scan groups"
        )
    run = run_seeds if args.all_seeds else run_training
    output = run(dataset, root, config)
    print(f"results written to {output}")
    return 0


def _unified_build() -> int:
    import json

    from .unified import UNIFIED_ROOT, build_unified

    UNIFIED_ROOT.mkdir(parents=True, exist_ok=True)
    summary = build_unified(DATA_ROOT, out_root=UNIFIED_ROOT)
    print(json.dumps({key: summary[key] for key in ("counts", "label_medians")}, indent=2))
    return 0


def _federated(args: argparse.Namespace) -> int:
    from .federated import FedConfig, run_federated

    config = FedConfig(scenario=args.scenario, model=args.model, method=args.method, trainable=args.trainable,
                       rounds=args.rounds, seed=args.seed, lora_lr=args.lora_lr, eval_every=args.eval_every,
                       clients=tuple(args.clients), validation=args.validation, local_fraction=args.local_fraction,
                       rank=args.rank, participation=args.participation, server_lr=args.server_lr,
                       noise=args.noise, bits=args.bits)
    print(run_federated(config, args.cache, args.output))
    return 0


def _unified_eval(args: argparse.Namespace) -> int:
    from .unified import EXTERNAL_SETS, evaluate_external

    output = RUNS_ROOT / "unified" / ("full" if args.full else "pilot") / "external"
    for run in args.run:
        results = evaluate_external(run, output, tuple(args.sets or EXTERNAL_SETS), full=args.full,
                                    num_workers=args.num_workers)
        print(run.name, {name: round(value, 2) for name, value in results.items()})
    return 0


def _heads(args: argparse.Namespace) -> int:
    from .training.heads import GRID, HeadConfig, extract_features, train_head

    dataset = load_dataset(DATA_ROOT, full=args.full)
    if not dataset.excluded:
        raise Nutrition5kError("run `nutrition5k preprocess` first")
    folder = RUNS_ROOT / FAMILY[args.backbone] / dataset.mode / "heads" / args.backbone
    extract_features(dataset, args.backbone, folder, num_workers=args.num_workers)
    common = dict(backbone=args.backbone, epochs=args.epochs, seed=args.seed)
    if args.grid:
        configs = [HeadConfig(**common, heads=h, hidden=hidden, head_width=w) for hidden, h, w in GRID]
    else:
        hidden = tuple(size for size in args.hidden or [512] if size)
        configs = [
            HeadConfig(
                **common,
                heads=args.heads,
                hidden=hidden,
                head_width=args.head_width,
                pooling=args.pooling,
                augment=args.augment,
                schedule=args.schedule,
            )
        ]
    for config in configs:
        train_head(dataset, folder, config)
    print(f"results written to {folder}")
    return 0


def _vlm(args: argparse.Namespace) -> int:
    from .vlm import VLMConfig, run_vlm

    dataset = load_dataset(DATA_ROOT, full=args.full)
    if not dataset.excluded:
        raise Nutrition5kError("run `nutrition5k preprocess` first: validation holds out whole scan groups")
    config = VLMConfig(args.model, args.provider, args.split, args.limit, workers=args.workers)
    print(f"results written to {run_vlm(dataset, RUNS_ROOT / 'vlm', config)}")
    return 0


def _edge(args: argparse.Namespace) -> int:
    """`export`: ONNX file and local check. `edge`: one measurement on AI Hub (exports first if needed)."""
    import json

    for path in (args.run / "config.json", args.run / "best.pt"):
        if not path.is_file():
            raise Nutrition5kError(f"missing file: {path}")
    from .edge import EdgeConfig, run_edge, run_export

    # The run knows its split, so there is no --full here.
    full = json.loads((args.run / "config.json").read_text())["dataset_mode"] == "full"
    dataset = load_dataset(DATA_ROOT, full=full)
    if args.command == "export":
        output = run_export(dataset, args.run)
        scores = json.loads((output / "export.json").read_text())["mean_pmae"]
        for split, score in scores.items():
            print(f"  {split} mean PMAE: ONNX {score['onnx']:.2f}%, PyTorch {score['pytorch']:.2f}%")
    else:
        config = EdgeConfig(args.precision, args.runtime, args.device, args.unit, args.accuracy, args.calibration)
        output = run_edge(dataset, args.run, config, wait=not args.no_wait)
        if args.no_wait and not (output / "summary.json").is_file():
            print(f"jobs submitted for {output}")
            return 0
        summary = json.loads((output / "summary.json").read_text())
        print(f"  {summary['latency_ms']:.2f} ms, layers per unit: {summary['layers']}")
    print(f"results written to {output}")
    return 0


def _predict(run: Path, image: Path) -> int:
    for path in (run / "config.json", run / "best.pt", image):
        if not path.is_file():
            raise Nutrition5kError(f"missing file: {path}")
    with Image.open(image) as opened:
        if opened.size != IMAGE_SIZE:
            raise Nutrition5kError(
                f"{image} is {opened.size[0]}x{opened.size[1]}; the fixed crop needs a "
                f"{IMAGE_SIZE[0]}x{IMAGE_SIZE[1]} overhead image"
            )
    from .training.regression import predict_image

    estimate = predict_image(run, image)
    print(f"{run.name}, {image}:")
    for name, value in zip(TARGET_NAMES, estimate):
        print(f"  {name}: {value:.1f} {TARGET_UNITS[name]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
