"""The demonstrator's web server: the web page, the camera preview and the analysis of each photo.

    python server.py                     # on the board (or the laptop), from code/demo/; then open http://<ip>:8000
    DEMO_MODELS=mobilenetv2 python server.py   # only some of the exported models
    DEMO_CAMERA=off python server.py            # without the webcam

Settings are in ``config.json`` (crop of the camera frame, camera index, threads). The models and example dishes
come from ``assets/`` (``export_models.py``); each model is loaded the first time someone uses it, and the
``default_models`` of ``config.json`` at start. One analysis runs at a time, so the times shown are those of the board
alone even when several people use the page. Each analysis answers as a stream of JSON lines (the photo's steps, then
each model as it is unloaded, loaded and run), so the page shows the times as they happen. ``/api/board`` gives the
live readings of the machine (``device.Monitor``) and of this server, which the page asks for every few seconds.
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
from device import Monitor, describe, identity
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
PORT = int(os.environ.get("PORT", 8000))
IDENTITY = identity(CONFIG, PORT)  # read once: it does not change while the server runs
MONITOR = Monitor()
STARTED = time.time()
ACTIVITY = {"analyses": 0, "last": None, "now": None}  # what the server has done, for /api/board

app = FastAPI(title="Nutrición desde una foto")
app.mount("/static", StaticFiles(directory=HERE / "web"), name="static")
app.mount("/dishes", StaticFiles(directory=ASSETS / "dishes"), name="dishes")


@app.middleware("http")
async def fresh_page(request, call_next):
    """The page's own files are always checked against the board (they are small), so a phone that opened the page
    before an update does not keep the old script. The fonts and the example photos can be cached."""
    response = await call_next(request)
    path = request.url.path
    if path == "/" or path.startswith(("/static/css", "/static/js")):
        response.headers["Cache-Control"] = "no-cache"
    return response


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
        "identity": IDENTITY,
    }


@app.get("/api/board")
def board():
    """What the machine is doing now: temperature, load, cores, memory (``device.Monitor``) and this server's own
    state (models in memory, whether it is analysing, the last inference)."""
    loaded = list(MODELS.loaded)
    return {
        **MONITOR.read(),
        "clock": round(time.time()),  # the board's own clock (not synchronised): only to tell how long ago things were
        "server": {
            "uptime_s": round(time.time() - STARTED),
            "busy": LOCK.locked(),
            "now": ACTIVITY["now"],
            "analyses": ACTIVITY["analyses"],
            "last": ACTIVITY["last"],
            "loaded": loaded,
            "loaded_MB": round(sum(MODELS.infos[key]["onnx_MB"] for key in loaded if key in MODELS.infos), 1),
        },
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
    dish = DISHES[dish_id]
    with Image.open(ASSETS / dish["image"]) as image:  # the model's square, exactly as in its dataset
        image = image.convert("RGB")
    with Image.open(ASSETS / dish.get("full", dish["image"])) as full:  # what the scanner shows (export_models.py)
        full = full.convert("RGB")
    x0, y0, side = dish.get("box", (0, 0, image.width))
    if 0.3 <= zoom < 1:
        side = round(min(image.size) * zoom)
        left, top = (image.width - side) // 2, (image.height - side) // 2
        image = image.crop((left, top, left + side, top + side))
        x0, y0 = x0 + left, y0 + top  # the square is the same size in the frame (one pixel each)
    return run(image, models, shown=(full, (x0, y0, side)), truth=dish["truth"], zoom=zoom)


def run(image: Image.Image, models: str, shown=None, **extra) -> StreamingResponse:
    """Analyse ``image`` with the models named in ``models`` (comma-separated; empty: the default ones). ``shown`` is
    (whole photo, box) when ``image`` is already the model's square cut from that photo. Answers JSON
    lines: ``photo`` (the steps, the order of the models and ``extra``); for each model ``loading`` (with the models
    unloaded to make room), ``running`` and ``done`` (values, times, map); and ``end`` (the models left in memory).
    The models already in memory go first, so they are not unloaded before their turn."""
    keys = [key for key in models.split(",") if key in MODELS.infos] or DEFAULT
    keys = sorted(keys, key=lambda k: k not in MODELS.loaded)
    events = queue.Queue()

    def work():  # in its own thread, so it finishes (and frees LOCK) even if the page goes away
        with LOCK:
            try:
                result, array, resized = prepare(image, CONFIG.get("crop"), shown=shown)
                events.put({"stage": "photo", **result, **extra, "keys": keys})
                for key in keys:
                    load_ms = None
                    if key not in MODELS.loaded:
                        ACTIVITY["now"] = {"key": key, "stage": "loading"}
                        events.put({"key": key, "stage": "loading", "unloaded": MODELS.make_room(key)})
                        start = time.perf_counter()
                        MODELS.get(key)
                        load_ms = round((time.perf_counter() - start) * 1000)
                    ACTIVITY["now"] = {"key": key, "stage": "running"}
                    events.put({"key": key, "stage": "running", "load_ms": load_ms})
                    entry = predict(MODELS.get(key), array, resized)
                    ACTIVITY["last"] = {"key": key, "ms": entry["ms"], "load_ms": load_ms, "at": round(time.time())}
                    events.put({"key": key, "stage": "done", "load_ms": load_ms, **entry})
                ACTIVITY["analyses"] += 1
                events.put({"stage": "end", "loaded": list(MODELS.loaded)})
            except Exception as exc:  # e.g. not enough free memory for a model
                events.put({"stage": "error", "detail": str(exc)})
            finally:
                ACTIVITY["now"] = None
                events.put(None)

    threading.Thread(target=work, daemon=True).start()
    return StreamingResponse((json.dumps(event) + "\n" for event in iter(events.get, None)),
                             media_type="application/x-ndjson")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=PORT)
