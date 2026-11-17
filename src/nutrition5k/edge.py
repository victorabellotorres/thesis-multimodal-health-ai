"""Edge deployment: export a trained run to ONNX, then measure it on Snapdragon phones with Qualcomm AI Hub.

The exported model takes the plate crop as RGB in [0, 1] and returns the five targets divided by the training means
(``target_scale`` in ``export.json``). The ImageNet normalisation is inside the model, so a phone only crops, resizes
and divides by 255. The outputs stay scaled so that one int8 range fits the five of them: in grams and kcal, fat
would get about 1/20 of the range of the calories.

``run_export`` needs no account: it writes ``model.onnx`` and scores it with onnxruntime on validation and test,
which must reproduce the run's own PMAE. ``run_edge`` sends that file to AI Hub (``qai-hub configure --api_token
...`` once): it compiles it for a runtime, quantizes it if asked, and runs it on a real phone in Qualcomm's cloud for
latency and memory and, with ``accuracy``, for the predictions of the validation and test dishes.
"""

from __future__ import annotations

import json
import random
import re
import statistics
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import onnxruntime
import torch
from PIL import Image
from timm.data import resolve_model_data_config

from .dataset import CROP_BOX, TARGET_NAMES, Dataset, TargetValues
from .errors import Nutrition5kError
from .evaluation import evaluate_predictions, write_json, write_predictions
from .training.regression import crop_plate, load_run, splits

EDGE_ROOT = Path("outputs/edge")
INPUT = "image"  # name of the model input, and so of the feature in the AI Hub datasets
# Float precisions → extra compile options. fp16 stores the weights in float16 (LiteRT only, half the file); the NPU
# and the GPU compute a float model in fp16 either way.
FLOAT = {"fp32": "", "fp16": " --quantize_weight_type float16"}
# Quantized precisions → (weights, activations, options of the quantize job).
QUANTIZED = {
    "int8": ("INT8", "INT8", ""),
    # The default range (mse_minimizer) clips outliers, which cuts the predictions of large dishes; min_max does not.
    "int8_minmax": ("INT8", "INT8", "--range_scheme min_max"),
    # int16 activations: Qualcomm AI Engine Direct only, LiteRT has no support. min_max, as in int8_minmax.
    "w8a16": ("INT8", "INT16", "--range_scheme min_max"),
    # AI Hub's "lite mixed precision" (beta): the 10% of layers most sensitive to int8 run in int16.
    "mixed": ("INT8", "INT8", "--range_scheme min_max --lite_mp percentage=10;override_qtype=int16"),
}
RUNTIMES = ("tflite", "qnn_dlc")  # LiteRT, Qualcomm AI Engine Direct
UNITS = ("npu", "gpu", "cpu")
CALIBRATION = 500  # training dishes for the quantize job (AI Hub recommends 500-1000)


@dataclass(frozen=True)
class EdgeConfig:
    precision: str = "fp32"  # key of FLOAT or QUANTIZED
    runtime: str = "tflite"  # one of RUNTIMES
    device: str = "Samsung Galaxy S25 (Family)"  # a name from `qai-hub list-devices`
    unit: str = "npu"  # compute unit asked for; LiteRT falls back to the CPU for the layers it cannot place
    accuracy: bool = False  # also run the validation and test dishes on the phone
    calibration: int = CALIBRATION

    @property
    def variant(self) -> str:
        """The compiled model: precision (with a non-default calibration size) and runtime."""
        calibration = self.precision in QUANTIZED and self.calibration != CALIBRATION
        return f"{self.precision}{f'-n{self.calibration}' if calibration else ''}-{self.runtime}"

    @property
    def target(self) -> str:
        """Where it runs, as a folder name: device and compute unit."""
        return f"{re.sub(r'[^a-z0-9]+', '-', self.device.lower()).strip('-')}-{self.unit}"


class EdgeModel(torch.nn.Module):
    """RGB in [0, 1] in, scaled targets out: the backbone's normalisation, then the trained ``NutritionNet``."""

    def __init__(self, net: torch.nn.Module, mean: tuple[float, ...], std: tuple[float, ...]) -> None:
        super().__init__()
        self.net = net
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.net((image - self.mean) / self.std)


def run_export(dataset: Dataset, run: Path, output_root: Path = EDGE_ROOT) -> Path:
    """Export ``run`` to ``model.onnx`` and score that file with onnxruntime on validation and test.

    The scores must equal the run's own (PyTorch), which checks the export and the preprocessing of ``plate_array``
    together; a difference above 0.05 points of mean PMAE is an error.
    """
    folder = output_root / dataset.mode / run.name
    if (folder / "export.json").is_file():
        return folder
    folder.mkdir(parents=True, exist_ok=True)
    net, config = load_run(run)
    data = resolve_model_data_config(net.backbone)
    size = config["image_size"]
    program = torch.onnx.export(
        EdgeModel(net, data["mean"], data["std"]).eval(), (torch.rand(1, 3, size, size),),
        dynamo=True, input_names=[INPUT], output_names=["targets"], verbose=False,
    )
    program.save(str(folder / "model.onnx"), external_data=False)  # one file: every model is under ONNX's 2 GB
    opset, parameters = program.model.opset_imports[""], sum(p.numel() for p in net.parameters())
    del program, net  # a ~300M model takes several GB here; free them before onnxruntime loads the file

    _, validation, test, _ = splits(dataset, config["validation_fraction"])
    mean_pmae = {}
    for split, suffix, records in (("val", "_val", validation), ("test", "", test)):
        predictions = predict_onnx(folder / "model.onnx", records, config["target_scale"], size)
        write_predictions(folder / f"predictions{suffix}.csv", predictions)
        evaluation = evaluate_predictions(records, predictions)
        write_json(folder / f"evaluation{suffix}.json", evaluation)
        pytorch = json.loads((run / f"evaluation{suffix}.json").read_text())["mean_pmae"]
        mean_pmae[split] = {"onnx": evaluation["mean_pmae"], "pytorch": pytorch}
        if abs(evaluation["mean_pmae"] - pytorch) > 0.05:
            raise Nutrition5kError(
                f"{run.name}: the ONNX model scores {evaluation['mean_pmae']:.2f}% on {split}, PyTorch {pytorch:.2f}%"
            )
    write_json(folder / "export.json", {
        "run": str(run),
        "backbone": config["backbone"],
        "input": {"name": INPUT, "shape": [1, 3, size, size], "layout": "NCHW, RGB in [0, 1]"},
        "preprocessing": {"crop_box": list(CROP_BOX), "resize": "bicubic", "mean": data["mean"], "std": data["std"]},
        "output": {"names": list(TARGET_NAMES), "scale": config["target_scale"]},  # value = output x scale
        "opset": opset,
        "onnx_MB": (folder / "model.onnx").stat().st_size / 1e6,
        "parameters": parameters,
        "mean_pmae": mean_pmae,
        "versions": {"torch": torch.__version__, "onnxruntime": onnxruntime.__version__},
        "exported_at": datetime.now().isoformat(timespec="seconds"),
    })
    return folder


def plate_array(path: Path, size: int) -> np.ndarray:
    """What a phone must feed the model: the plate crop resized (bicubic) to ``size``, RGB in [0, 1], 1x3xSxS."""
    with Image.open(path) as image:
        crop = crop_plate(image.convert("RGB")).resize((size, size), Image.Resampling.BICUBIC)
    return np.asarray(crop, dtype=np.float32).transpose(2, 0, 1)[None] / 255


def predict_onnx(model: Path, records, scale, size: int) -> dict[str, TargetValues]:
    """One prediction per dish in target units, from an ONNX model run on this machine's CPU."""
    session = onnxruntime.InferenceSession(str(model), providers=["CPUExecutionProvider"])
    outputs = [session.run(None, {INPUT: plate_array(record.image, size)})[0] for record in records]
    return _predictions(records, outputs, scale)


def d4_views(array: np.ndarray) -> list[np.ndarray]:
    """The 8 symmetries of a 1x3xSxS plate crop (quarter turns, then the same flipped), as in the "d4" augmentation."""
    flips = (array, array[..., ::-1])
    return [np.ascontiguousarray(np.rot90(image, turns, axes=(2, 3))) for image in flips for turns in range(4)]


def run_tta(dataset: Dataset, run: Path, output_root: Path = EDGE_ROOT) -> Path:
    """Test-time augmentation of the exported model, on this machine's CPU: the mean of its predictions over the 8
    symmetries of the plate against the plain crop, on validation and test (``tta.json`` and
    ``predictions_tta[_val].csv``). On a phone it costs 8 inferences per photo."""
    folder = run_export(dataset, run, output_root)
    if (folder / "tta.json").is_file():
        return folder
    config = json.loads((run / "config.json").read_text())
    session = onnxruntime.InferenceSession(str(folder / "model.onnx"), providers=["CPUExecutionProvider"])
    _, validation, test, _ = splits(dataset, config["validation_fraction"])
    scores = {}
    for split, suffix, records in (("val", "_val", validation), ("test", "", test)):
        views = [[session.run(None, {INPUT: view})[0] for view in d4_views(plate_array(record.image, config["image_size"]))]
                 for record in records]
        plain = _predictions(records, [outputs[0] for outputs in views], config["target_scale"])
        mean = _predictions(records, [np.mean(outputs, axis=0) for outputs in views], config["target_scale"])
        write_predictions(folder / f"predictions_tta{suffix}.csv", mean)
        scores[split] = {"plain": evaluate_predictions(records, plain)["mean_pmae"],
                         "tta": evaluate_predictions(records, mean)["mean_pmae"]}
    write_json(folder / "tta.json", {"run": str(run), "views": 8, "mean_pmae": scores,
                                     "finished_at": datetime.now().isoformat(timespec="seconds")})
    return folder


def run_edge(
    dataset: Dataset, run: Path, config: EdgeConfig, wait: bool = True, output_root: Path = EDGE_ROOT
) -> Path:
    """Measure one compiled variant of ``run`` on one device and compute unit with AI Hub.

    The chain is: upload ``model.onnx``; for a quantized precision, compile to ONNX and quantize with training
    dishes; compile for the runtime; one job on the phone with random inputs for latency and memory (100
    inferences) and, with ``accuracy``, one per split with the real dishes. Each job id is kept in ``jobs.json``,
    so jobs are shared between calls (one compile serves every device and unit) and a repeated call submits only
    what is missing. With ``wait=False`` the call returns after submitting; a later call collects the results.
    A failed job is forgotten, so the next call submits it again.
    """
    import qai_hub as hub  # needs the API token, so only this function imports it

    # fp16 weights exist only in LiteRT; int16 activations (w8a16, mixed) only outside it.
    lite = config.runtime == "tflite"
    if (config.precision == "fp16" and not lite) or (config.precision in ("w8a16", "mixed") and lite):
        raise Nutrition5kError(f"{config.precision} is not available for {config.runtime}")
    root = output_root / dataset.mode
    folder = run_export(dataset, run, output_root)
    output = folder / config.variant / config.target
    if (output / "summary.json").is_file() and (not config.accuracy or (output / "evaluation.json").is_file()):
        return output
    size = json.loads((folder / "export.json").read_text())["input"]["shape"][-1]
    scale = json.loads((run / "config.json").read_text())["target_scale"]
    client, device = hub.Client(), hub.Device(config.device)
    jobs = json.loads((folder / "jobs.json").read_text()) if (folder / "jobs.json").is_file() else {}
    chain = []  # keys of this call's jobs, in order

    def job(key: str, submit):
        if key not in jobs:
            jobs[key] = submit().job_id
            write_json(folder / "jobs.json", jobs)
        chain.append(key)
        return client.get_job(jobs[key])

    if "model" not in jobs:
        jobs["model"] = client.upload_model(str(folder / "model.onnx"), name=run.name).model_id
        write_json(folder / "jobs.json", jobs)
    source, options = client.get_model(jobs["model"]), f"--target_runtime {config.runtime}"
    if config.precision in QUANTIZED:
        weights, activations, quantize_options = QUANTIZED[config.precision]
        # AI Hub's guide: compile to ONNX first, so the quantizer sees the graph after AI Hub's optimisations.
        optimized = job("compile/onnx", lambda: client.submit_compile_job(
            source, device, name=f"{run.name} onnx", options="--target_runtime onnx"))
        quantized = job(f"quantize/{config.variant.rsplit('-', 1)[0]}", lambda: client.submit_quantize_job(
            optimized.get_target_model(), _hub_dataset(client, dataset, root, "calibration", size, config.calibration),
            weights_dtype=hub.QuantizeDtype[weights], activations_dtype=hub.QuantizeDtype[activations],
            name=f"{run.name} {config.precision}", options=quantize_options))
        source = quantized.get_target_model()
    else:
        options += FLOAT[config.precision]
    # Inputs and outputs stay float32 (no --quantize_io), so every variant takes the same images.
    compiled = job(f"compile/{config.variant}", lambda: client.submit_compile_job(
        source, device, name=f"{run.name} {config.variant}", options=options))
    target, unit = compiled.get_target_model(), f"--compute_unit {config.unit}"
    where = f"{config.variant}/{config.device}/{config.unit}"
    name = f"{run.name} {config.variant} {config.unit}"
    profile = job(f"profile/{where}", lambda: client.submit_inference_job(target, device, name=name, options=unit))
    inferences = {
        split: job(f"{split}/{where}", lambda: client.submit_inference_job(
            target, device, inputs=_hub_dataset(client, dataset, root, split, size),
            name=f"{name} {split}", options=unit, profile=False))
        for split in (("val", "test") if config.accuracy else ())
    }
    if not wait:
        return output

    failures = []
    for key in chain:
        finished = client.get_job(jobs[key])
        status = finished.wait()
        if not status.success:
            failures.append(f"{key}: {status.message} ({finished.url})")
            del jobs[key]
    if failures:
        write_json(folder / "jobs.json", jobs)
        raise Nutrition5kError(f"{run.name}: AI Hub jobs failed:\n  " + "\n  ".join(failures))

    output.mkdir(parents=True, exist_ok=True)
    compiled = client.get_job(jobs[f"compile/{config.variant}"])  # again: the size is known once it has finished
    _, validation, test, _ = splits(dataset, 0.1)
    for split, suffix, records in (("val", "_val", validation), ("test", "", test)):
        if split in inferences:
            outputs = next(iter(inferences[split].download_output_data().values()))  # the only output
            if len(outputs) != len(records):
                raise Nutrition5kError(f"{run.name} {split}: {len(outputs)} outputs for {len(records)} dishes")
            predictions = _predictions(records, outputs, scale)
            write_predictions(output / f"predictions{suffix}.csv", predictions)
            write_json(output / f"evaluation{suffix}.json", evaluate_predictions(records, predictions))
    detail = profile.download_profile()
    write_json(output / "profile.json", detail)  # AI Hub's full answer, with the time of every layer
    summary = detail["execution_summary"]
    times = summary.get("all_inference_times") or [summary["estimated_inference_time"]]
    write_json(output / "summary.json", {
        **asdict(config),
        "run": run.name,
        "variant": config.variant,
        # AI Hub reports microseconds and bytes.
        "latency_ms": summary["estimated_inference_time"] / 1000,  # AI Hub's own estimate
        "latency_median_ms": statistics.median(times) / 1000,
        "latency_min_ms": min(times) / 1000,
        "inferences": len(times),
        "memory_peak_MB": [value / 1e6 for value in summary.get("inference_memory_peak_range") or ()] or None,
        "first_load_ms": summary["first_load_time"] / 1000,
        "warm_load_ms": summary["warm_load_time"] / 1000,
        # Layers per compute unit that ran them: a model asked for the NPU can still run partly on the CPU.
        "layers": dict(Counter(layer["compute_unit"] for layer in detail["execution_detail"])),
        "model_MB": (compiled.get_target_model().file_size or 0) / 1e6 or None,
        "jobs": {key: jobs[key] for key in chain},
        "qai_hub": str(hub.__version__),
        "measured_at": datetime.now().isoformat(timespec="seconds"),
    })
    return output


def _hub_dataset(client, dataset: Dataset, root: Path, split: str, size: int, count: int | None = None):
    """The images of one split as an AI Hub dataset, uploaded once (AI Hub deletes datasets after 30 days).

    ``calibration`` is a fixed random sample of ``count`` training dishes; ``val`` and ``test`` are whole splits.
    """
    key = f"{split}-{size}" + (f"-n{count}" if count else "")
    path = root / "datasets.json"
    ids = json.loads(path.read_text()) if path.is_file() else {}
    if key in ids and not (stored := client.get_dataset(ids[key])).is_expired():
        return stored
    train, validation, test, _ = splits(dataset, 0.1)
    records = {"val": validation, "test": test}.get(split) or random.Random(0).sample(train, min(count, len(train)))
    print(f"uploading {len(records)} {split} images to AI Hub")
    uploaded = client.upload_dataset(
        {INPUT: [plate_array(record.image, size) for record in records]}, name=f"nutrition5k-{dataset.mode}-{key}"
    )
    write_json(path, ids | {key: uploaded.dataset_id})
    return uploaded


def _predictions(records, outputs, scale) -> dict[str, TargetValues]:
    """Model outputs (1x5 each, in ``records`` order) to target units per dish."""
    return {
        record.dish_id: tuple((np.asarray(output, dtype=np.float64).reshape(-1) * scale).tolist())
        for record, output in zip(records, outputs)
    }
