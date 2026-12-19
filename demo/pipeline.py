"""From a photo to the five values, as on the board: crop, resize, model, and the pictures of each step.

Only numpy, Pillow and onnxruntime, so it runs on the Arduino UNO Q without PyTorch. The preprocessing is the one of
training (``nutrition5k.edge.plate_array``): the square crop of the plate, resized to 224 px with bicubic
interpolation, RGB in [0, 1]. The ImageNet normalisation is inside each ONNX model.
"""

from __future__ import annotations

import base64
import ctypes
import io
import json
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

TARGETS = ("mass", "calories", "fat", "carb", "protein")
UNITS = {"mass": "g", "calories": "kcal", "fat": "g", "carb": "g", "protein": "g"}
SIZE = 224
MEAN = (0.485, 0.456, 0.406)  # inside the models; used here only to draw what the network receives
STD = (0.229, 0.224, 0.225)
INK = (20, 17, 13)  # the web's display colour (css --tube), for the drawings


def input_array(square: Image.Image) -> np.ndarray:
    """The model input: the square crop resized (bicubic) to 224 px, RGB in [0, 1], 1×3×224×224."""
    image = square.convert("RGB").resize((SIZE, SIZE), Image.Resampling.BICUBIC)
    return np.asarray(image, dtype=np.float32).transpose(2, 0, 1)[None] / 255


def square_box(width: int, height: int, crop: dict) -> tuple[int, int, int]:
    """(x0, y0, side) of the crop: a square of ``crop["size"]`` × the short side, centred at ``crop["x"]``,
    ``crop["y"]`` (fractions of the image). The defaults take the centred square of the whole short side."""
    side = round(min(width, height) * crop.get("size", 1.0))
    x0 = round(width * crop.get("x", 0.5) - side / 2)
    y0 = round(height * crop.get("y", 0.5) - side / 2)
    return min(max(x0, 0), width - side), min(max(y0, 0), height - side), side


def open_photo(data: bytes) -> Image.Image:
    """A photo as RGB, turned upright with its EXIF orientation (phone photos)."""
    return ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")


@dataclass
class Model:
    """One exported model (``export_models.py``): its ONNX session and its entry of ``models.json``."""

    info: dict
    session: object

    @classmethod
    def load(cls, assets: Path, info: dict, threads: int | None = None) -> "Model":
        import onnxruntime

        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = threads or os.cpu_count() or 1
        session = onnxruntime.InferenceSession(str(assets / info["onnx"]), options, providers=["CPUExecutionProvider"])
        return cls(info, session)

    def run(self, array: np.ndarray) -> tuple[dict[str, float], np.ndarray, float]:
        """Values in their units, the map (grid × grid) and the inference time in ms."""
        start = time.perf_counter()
        targets, grid = self.session.run(None, {"image": array})
        ms = (time.perf_counter() - start) * 1000
        values = targets[0] * np.array(self.info["scale"])
        return {name: max(0.0, float(v)) for name, v in zip(TARGETS, values)}, grid[0], ms


class ModelStore:
    """The exported models (``assets/models.json``) whose ONNX file is present. Each is loaded the first time it is
    used and then kept, so the board's RAM only holds the models someone has tried. With ``max_MB``, the models
    used longest ago are unloaded while the loaded ONNX files add up to more than that (DINOv2-L alone is 1.2 GB)."""

    def __init__(self, assets: Path, keys: list[str] | None = None, threads: int | None = None,
                 max_MB: float | None = None) -> None:
        infos = json.loads((assets / "models.json").read_text())
        self.assets, self.threads, self.max_MB = assets, threads, max_MB
        self.infos = {info["key"]: info for info in infos
                      if (assets / info["onnx"]).is_file() and (keys is None or info["key"] in keys)}
        self.loaded: dict[str, Model] = {}  # oldest use first
        self._lock = threading.RLock()

    def make_room(self, key: str) -> list[str]:
        """Unload the models used longest ago until ``key`` fits in ``max_MB``; returns their keys."""
        with self._lock:
            unloaded = []
            while self.max_MB and self.loaded and key not in self.loaded and \
                    sum(self.infos[k]["onnx_MB"] for k in [*self.loaded, key]) > self.max_MB:
                unloaded.append(next(iter(self.loaded)))
                del self.loaded[unloaded[-1]]
            if unloaded:
                free_memory()
            return unloaded

    def get(self, key: str) -> Model:
        with self._lock:
            model = self.loaded.pop(key, None)
            if model is None:
                self.make_room(key)
                info = self.infos[key]
                # Loading peaks at ~1.5× the ONNX file (DINOv2-L: 1.9 GB). On the board, running out of memory also
                # stops adbd (the server runs in its cgroup), so the board drops off USB until it is unplugged.
                needed, free = 1.6 * info["onnx_MB"] + 150, available_MB()
                if free < needed:
                    raise MemoryError(f"no hay memoria libre para cargar {info['name']}: "
                                      f"{free:.0f} MB libres y necesita unos {needed:.0f}")
                model = Model.load(self.assets, info, self.threads)
            self.loaded[key] = model
            return model


def free_memory() -> None:
    """Give the memory of unloaded models back to the system: glibc keeps it otherwise (1.4 GB after DINOv2-L)."""
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except OSError:  # not glibc
        pass


def available_MB() -> float:
    """The system's MemAvailable in MB (Linux); infinite where there is no /proc/meminfo."""
    try:
        line = next(l for l in Path("/proc/meminfo").read_text().splitlines() if l.startswith("MemAvailable"))
    except (OSError, StopIteration):
        return float("inf")
    return int(line.split()[1]) / 1024


def prepare(photo: Image.Image, crop: dict | None = None, pictures: bool = True,
            shown: tuple[Image.Image, tuple[int, int, int]] | None = None) -> tuple[dict, np.ndarray, Image.Image]:
    """The crop and model input of one photo. Returns the crop box, sizes and time (and, with ``pictures``, the steps
    of the preprocessing as images, data URLs for the web), the input array and the 224 px image. With ``shown``
    (whole photo, box), ``photo`` is the square already cut from it, and the box and first picture refer to it."""
    start = time.perf_counter()
    if photo.width == photo.height:  # already a plate crop (the example dishes)
        box = (0, 0, photo.width)
    else:
        box = square_box(photo.width, photo.height, crop or {})
    x0, y0, side = box
    square = photo.crop((x0, y0, x0 + side, y0 + side))
    array = input_array(square)
    preprocess_ms = (time.perf_counter() - start) * 1000
    whole, box = shown or (photo, box)
    result = {"box": list(box), "photo_size": [whole.width, whole.height], "preprocess_ms": round(preprocess_ms, 1)}
    resized = Image.fromarray((array[0].transpose(1, 2, 0) * 255).round().astype(np.uint8))
    if pictures:
        result["steps"] = {
            "photo": data_url(framed(whole, box), quality=80, max_side=960),
            "crop": data_url(square, quality=85, max_side=448),
            "input": data_url(resized, png=True),
            "channels": [data_url(channel(array, c), png=True) for c in range(3)],
        }
    return result, array, resized


def predict(model: Model, array: np.ndarray, resized: Image.Image, pictures: bool = True) -> dict:
    """One model on a prepared photo: its values, inference time and map (with ``pictures``, drawn on the input)."""
    values, grid, ms = model.run(array)
    entry = {"values": {k: round(v, 1) for k, v in values.items()}, "ms": round(ms, 1),
             "grid": np.round(grid / (grid.max() or 1), 3).tolist()}
    if pictures:
        entry["map_image"] = data_url(spotlight(resized, grid))
    return entry


def framed(photo: Image.Image, box) -> Image.Image:
    """The photo with the outside of the crop dimmed and the square drawn, as the scanner shows it."""
    x0, y0, side = box
    dim = Image.blend(photo, Image.new("RGB", photo.size, INK), 0.55)
    dim.paste(photo.crop((x0, y0, x0 + side, y0 + side)), (x0, y0))
    draw = ImageDraw.Draw(dim)
    width = max(2, side // 150)
    draw.rectangle((x0, y0, x0 + side - 1, y0 + side - 1), outline=(255, 253, 249), width=width)
    return dim


def channel(array: np.ndarray, index: int) -> Image.Image:
    """One normalised input channel ((value − mean) / std) as grey: −2.5 black, 0 mid grey, +2.5 white."""
    values = (array[0, index] - MEAN[index]) / STD[index]
    return Image.fromarray(np.clip((values / 5 + 0.5) * 255, 0, 255).astype(np.uint8), "L")


def spotlight(image: Image.Image, grid: np.ndarray) -> Image.Image:
    """The input lit where the map is high and dimmed toward the ink colour where it is low."""
    weight = grid / (grid.max() or 1)
    mask = Image.fromarray((weight * 255).astype(np.uint8), "L").resize(image.size, Image.Resampling.BICUBIC)
    alpha = np.asarray(mask, dtype=np.float32)[..., None] / 255
    lit = np.asarray(image, dtype=np.float32) * (0.18 + 0.82 * alpha) + np.array(INK) * 0.82 * (1 - alpha)
    return Image.fromarray(np.clip(lit, 0, 255).astype(np.uint8))


def data_url(image: Image.Image, png: bool = False, quality: int = 85, max_side: int | None = None) -> str:
    if max_side and max(image.size) > max_side:
        image = image.copy()
        image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    image.save(buffer, "PNG" if png else "JPEG", **({} if png else {"quality": quality}))
    kind = "png" if png else "jpeg"
    return f"data:image/{kind};base64,{base64.b64encode(buffer.getvalue()).decode()}"
