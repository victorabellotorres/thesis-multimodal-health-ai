"""The demonstrator's web server: the web page, the camera preview and the analysis of each photo.

    python server.py                     # on the board (or the laptop), from code/demo/; then open http://<ip>:8000
    DEMO_MODELS=mobilenetv2 python server.py   # only some of the exported models
    DEMO_CAMERA=off python server.py            # without the webcam

Settings are in ``config.json`` (crop of the camera frame, camera index, threads). The models and example dishes
come from ``assets/`` (``export_models.py``); each model is loaded the first time someone uses it, and the
``default_models`` of ``config.json`` at start. One analysis runs at a time, so the times shown are those of the board
alone even when several people use the page. Each analysis answers as a stream of JSON lines (the photo's steps, then
each model as it is unloaded, loaded and run), so the page shows the times as they happen.
"""

from __future__ import annotations

import json
import os
import queue
import socket
import threading
import time
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

from camera import Camera
from device import describe
from pipeline import ModelStore, open_photo, predict, prepare

HERE = Path(__file__).resolve().parent
ASSETS = HERE / "assets"
CONFIG = json.loads((HERE / "config.json").read_text())
keys = os.environ.get("DEMO_MODELS")
MODELS = ModelStore(ASSETS, keys.split(",") if keys else CONFIG.get("models"), CONFIG.get("threads"),
                    CONFIG.get("max_models_MB"))
DEFAULT = [key for key in CONFIG.get("default_models", []) if key in MODELS.infos] or list(MODELS.infos)[:1]
for key in DEFAULT:  # loaded now, so the first scan is not slowed by loading them
    MODELS.get(key)
# DEMO_CAMERA=off starts without the webcam (e.g. to try the page on a laptop without opening its camera).
CAMERA = Camera(-1 if os.environ.get("DEMO_CAMERA") == "off" else CONFIG.get("camera", 0),
                *CONFIG.get("camera_size", (1280, 720)))
DISHES = {row["id"]: row for row in json.loads((ASSETS / "dishes.json").read_text())}
LOCK = threading.Lock()

app = FastAPI(title="Nutrición desde una foto")
app.mount("/static", StaticFiles(directory=HERE / "web"), name="static")
app.mount("/dishes", StaticFiles(directory=ASSETS / "dishes"), name="dishes")


@app.get("/")
def index():
    return FileResponse(HERE / "web" / "index.html")


@app.get("/api/info")
def info():
    """The models (with the board's own measurements, if ``bench.py`` ran here), the camera and the device."""
    benches = {}
    for path in sorted((ASSETS / "bench").glob("results_*.json")):
        result = json.loads(path.read_text())
        if result["device"]["hostname"] == socket.gethostname():
            benches = result["models"]
    return {
        "models": [{**info, "bench": benches.get(key), "loaded": key in MODELS.loaded}
                   for key, info in MODELS.infos.items()],
        "default_models": DEFAULT,
        "camera": CAMERA.available,
        "crop": CONFIG.get("crop", {}),
        "crop_cm": CONFIG.get("crop_cm"),
        "device": describe(CONFIG),
    }


@app.get("/api/dishes")
def dishes():
    return list(DISHES.values())


@app.get("/api/stream")
def stream():
    if not CAMERA.available:
        raise HTTPException(404, "no camera on this device")
    return StreamingResponse(CAMERA.mjpeg(), media_type="multipart/x-mixed-replace; boundary=frame")


@app.post("/api/scan")
def scan(models: str = Form("")):
    """Take the camera's current frame and analyse it."""
    frame = CAMERA.snapshot() if CAMERA.available else None
    if frame is None:
        raise HTTPException(404, "no camera frame")
    return run(frame, models)


@app.post("/api/analyse")
def analyse_upload(photo: UploadFile = File(...), models: str = Form("")):
    """Analyse a photo sent from the page (a phone camera or a file)."""
    try:
        image = open_photo(photo.file.read())
    except Exception as exc:  # not an image Pillow can open
        raise HTTPException(400, f"not an image: {exc}") from exc
    return run(image, models)


@app.post("/api/dish/{dish_id}")
def analyse_dish(dish_id: str, models: str = Form(""), zoom: float = Form(1.0)):
    """Analyse one example dish; the answer also carries its true values. ``zoom`` below 1 keeps only that central
    fraction of the photo, as if the camera were closer: the plate looks larger and the predicted mass rises."""
    if dish_id not in DISHES:
        raise HTTPException(404, "unknown dish")
    with Image.open(ASSETS / DISHES[dish_id]["image"]) as image:
        image = image.convert("RGB")
    if 0.3 <= zoom < 1:
        side = round(min(image.size) * zoom)
        left, top = (image.width - side) // 2, (image.height - side) // 2
        image = image.crop((left, top, left + side, top + side))
    return run(image, models, truth=DISHES[dish_id]["truth"], zoom=zoom)


def run(image: Image.Image, models: str, **extra) -> StreamingResponse:
    """Analyse ``image`` with the models named in ``models`` (comma-separated; empty: the default ones). Answers JSON
    lines: ``photo`` (the steps, the order of the models and ``extra``); for each model ``loading`` (with the models
    unloaded to make room), ``running`` and ``done`` (values, times, map); and ``end`` (the models left in memory).
    The models already in memory go first, so they are not unloaded before their turn."""
    keys = [key for key in models.split(",") if key in MODELS.infos] or DEFAULT
    keys = sorted(keys, key=lambda k: k not in MODELS.loaded)
    events = queue.Queue()

    def work():  # in its own thread, so it finishes (and frees LOCK) even if the page goes away
        with LOCK:
            try:
                result, array, resized = prepare(image, CONFIG.get("crop"))
                events.put({"stage": "photo", **result, **extra, "keys": keys})
                for key in keys:
                    load_ms = None
                    if key not in MODELS.loaded:
                        events.put({"key": key, "stage": "loading", "unloaded": MODELS.make_room(key)})
                        start = time.perf_counter()
                        MODELS.get(key)
                        load_ms = round((time.perf_counter() - start) * 1000)
                    events.put({"key": key, "stage": "running", "load_ms": load_ms})
                    events.put({"key": key, "stage": "done", "load_ms": load_ms,
                                **predict(MODELS.get(key), array, resized)})
                events.put({"stage": "end", "loaded": list(MODELS.loaded)})
            except Exception as exc:  # e.g. not enough free memory for a model
                events.put({"stage": "error", "detail": str(exc)})
            finally:
                events.put(None)

    threading.Thread(target=work, daemon=True).start()
    return StreamingResponse((json.dumps(event) + "\n" for event in iter(events.get, None)),
                             media_type="application/x-ndjson")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 8000)))
