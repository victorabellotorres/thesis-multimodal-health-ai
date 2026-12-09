"""Zero-shot estimates from vision-language models (VLMs), as a reference for the trained models.

The VLMs see the same plate crop and are scored with the same metrics, but they are never trained on Nutrition5k.
Every model is reached through an OpenAI-compatible chat API: Gemini in the cloud, and llama.cpp's
``llama-server`` for a local model (Qwen3-VL on a pod). OpenAI's models are reached through the Codex CLI signed in
with a ChatGPT plan (``provider="codex"``): the plan's allowance instead of API billing, but the model answers as the
Codex agent, with its own system prompt. Only the standard library is used, so no SDK is needed.
"""

from __future__ import annotations

import base64
import io
import json
import os
import re
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

from PIL import Image

from .dataset import CROP_BOX, TARGET_NAMES, Dataset, split_validation
from .evaluation import evaluate_predictions, write_json, write_predictions
from .models.average import AverageBaseline

# Provider → (OpenAI-compatible base URL, environment variable with the API key).
PROVIDERS = {
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai", "GEMINI_API_KEY"),
    "local": ("http://127.0.0.1:8080/v1", None),  # llama-server
    "codex": ("codex exec (ChatGPT sign-in)", None),  # the Codex CLI, not an HTTP API
}
# One zero-shot prompt for every model, without hints about the camera or Nutrition5k. Fixed before the test call.
PROMPT = (
    "This is a top-down photo of one dish of food on a plate. Estimate the totals for all the food on the plate: "
    "mass in grams, energy in kilocalories, and fat, carbohydrate and protein in grams. Answer with only a JSON "
    'object with numbers: {"mass_g": 0, "calories_kcal": 0, "fat_g": 0, "carbohydrate_g": 0, "protein_g": 0}'
)
# JSON key → target, in TARGET_NAMES order.
FIELDS = dict(zip(("mass_g", "calories_kcal", "fat_g", "carbohydrate_g", "protein_g"), TARGET_NAMES))


@dataclass(frozen=True)
class VLMConfig:
    model: str  # model id at the provider, e.g. "gemini-3.8-flash"
    provider: str  # key of PROVIDERS
    split: str = "test"  # "test", "val" (to check the prompt before the test call) or an external set (unified.py)
    limit: int | None = None  # only the first N dishes
    image_size: int = 448  # side of the plate crop sent (448 = native, no resize)
    workers: int = 8  # parallel requests
    tries: int = 3  # per dish, for HTTP errors and unparseable answers

    def name(self, dataset_mode: str) -> str:
        limit = f"-n{self.limit}" if self.limit else ""
        return f"{self.model.replace('/', '_')}-{self.split}{limit}-{dataset_mode}"


def run_vlm(dataset: Dataset, output_root: Path, config: VLMConfig) -> Path:
    """Ask the VLM about every dish once, then write predictions and evaluation like a trained run.

    Answers go to ``responses.jsonl`` as they arrive, so an interrupted run resumes with the missing dishes. A
    dish whose answer still cannot be parsed after ``tries`` gets the training means (the average baseline) and
    is counted in ``parse_failures``.
    """
    base_url, key_variable = PROVIDERS[config.provider]
    key = os.environ.get(key_variable) if key_variable else None
    if key_variable and not key:
        raise RuntimeError(f"set {key_variable} to use {config.provider}")
    output = output_root / dataset.mode / config.name(dataset.mode)
    output.mkdir(parents=True, exist_ok=True)
    train, _ = split_validation(dataset.train, 0.1, dataset.groups)
    records = split_records(dataset, config.split, config.limit)
    write_json(output / "config.json", {
        **asdict(config), "base_url": base_url, "prompt": PROMPT, "crop_box": list(CROP_BOX),
        "dishes": len(records), "started_at": datetime.now().isoformat(timespec="seconds"),
    })

    log = output / "responses.jsonl"
    answers = {row["dish_id"]: row for row in _read_jsonl(log) if row["values"]}
    lock = threading.Lock()

    def ask(record):
        row = _ask_dish(base_url, key, config, record)
        with lock, log.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")
        return row

    missing = [record for record in records if record.dish_id not in answers]
    print(f"{output.name}: {len(records) - len(missing)} done, {len(missing)} to ask")
    with ThreadPoolExecutor(config.workers) as pool:
        try:
            for count, row in enumerate(pool.map(ask, missing), 1):
                answers[row["dish_id"]] = row
                if count % 50 == 0 or count == len(missing):
                    print(f"  {count}/{len(missing)}")
        except BaseException:
            pool.shutdown(cancel_futures=True)  # do not send the queued dishes after a fatal error
            raise

    means = AverageBaseline.fit(train).means
    predictions = {r.dish_id: tuple(answers[r.dish_id]["values"] or means) for r in records}
    suffix = "_val" if config.split == "val" else ""
    write_predictions(output / f"predictions{suffix}.csv", predictions)
    write_json(output / f"evaluation{suffix}.json", evaluate_predictions(tuple(records), predictions))
    rows = [answers[r.dish_id] for r in records]
    write_json(output / "summary.json", {
        "dishes": len(records),
        "parse_failures": sum(not row["values"] for row in rows),
        "prompt_tokens": sum(row["usage"].get("prompt_tokens", 0) for row in rows),
        "completion_tokens": sum(row["usage"].get("completion_tokens", 0) for row in rows),
        # Some providers leave the thinking tokens out of completion_tokens; total - prompt counts them.
        "total_tokens": sum(row["usage"].get("total_tokens", 0) for row in rows),
        "mean_seconds": sum(row["seconds"] for row in rows) / len(rows),  # per request, incl. network and queue
        # Every usage field as the provider names it (Codex: input_tokens, cached_input_tokens, output_tokens, ...).
        "usage": {key: sum(row["usage"].get(key, 0) for row in rows)
                  for key in sorted({key for row in rows for key, value in row["usage"].items() if isinstance(value, int)})},
    })
    return output


def parse_answer(text: str) -> tuple[float, ...] | None:
    """The five targets from the last JSON object in ``text``, or None if one is missing or not a number ≥ 0."""
    for candidate in reversed(re.findall(r"\{[^{}]*\}", text or "")):
        try:
            values = json.loads(candidate)
            numbers = tuple(float(values[field]) for field in FIELDS)
        except (ValueError, KeyError, TypeError):
            continue
        if all(number >= 0 for number in numbers):
            return numbers
    return None


def split_records(dataset: Dataset, split: str, limit: int | None = None) -> list:
    """The photos of ``split``: "test", "val" (the training validation split) or an external set (unified.py)."""
    if split in ("test", "val"):
        validation = split_validation(dataset.train, 0.1, dataset.groups)[1]
        records = [record for record in (validation if split == "val" else dataset.test) if record.image]
    else:  # e.g. the NV-Real validation photos, stored square in data/unified
        from .unified import load_external

        records = list(load_external(split, full=dataset.mode == "full"))
    return records[:limit] if limit else records


def plate_crop(path: Path) -> Image.Image:
    """The plate crop (``CROP_BOX``) of a photo, in RGB. A square image is already a crop (unified.py)."""
    x0, y0, side = CROP_BOX
    with Image.open(path) as image:
        crop = image.convert("RGB")
    return crop if crop.width == crop.height else crop.crop((x0, y0, x0 + side, y0 + side))


def plate_jpeg(path: Path, size: int) -> str:
    """The plate crop at ``size`` px, as base64 JPEG."""
    crop = plate_crop(path)
    if size != crop.width:
        crop = crop.resize((size, size), Image.Resampling.BICUBIC)
    buffer = io.BytesIO()
    crop.save(buffer, format="JPEG", quality=95)
    return base64.b64encode(buffer.getvalue()).decode()


def _ask_dish(base_url: str, key: str | None, config: VLMConfig, record) -> dict:
    """One dish: up to ``tries`` requests until the answer parses. Keeps the last answer and the summed usage."""
    image = plate_jpeg(record.image, config.image_size)
    usage, text, error, began = {}, None, None, time.perf_counter()
    for attempt in range(config.tries):
        try:
            ask = _codex if config.provider == "codex" else _chat
            text, call_usage = ask(base_url, key, config.model, image)
            error = None
        except urllib.error.HTTPError as exc:
            if exc.code in (400, 401, 403, 404):  # wrong key, model or request: stop at the first dish
                raise RuntimeError(f"{exc.code} from {base_url}: {exc.read().decode(errors='replace')[:500]}")
            text, call_usage, error = None, {}, repr(exc)
            time.sleep(2 ** (attempt + 2))
        except (urllib.error.URLError, TimeoutError, KeyError, ValueError, subprocess.TimeoutExpired) as exc:
            text, call_usage, error = None, {}, repr(exc)
            time.sleep(2 ** (attempt + 2))  # 4, 8, 16 s: rate limits and transient server errors
        for name, value in call_usage.items():
            if isinstance(value, int):
                usage[name] = usage.get(name, 0) + value
        values = parse_answer(text)
        if values:
            break
    return {"dish_id": record.dish_id, "values": values, "text": text, "error": error, "tries": attempt + 1,
            "usage": usage, "seconds": time.perf_counter() - began}


def _chat(base_url: str, key: str | None, model: str, image: str, timeout=600, prompt: str = PROMPT,
          response_format: dict | None = None) -> tuple[str, dict]:
    """One chat completion with the prompt and the image; the provider's default sampling and thinking."""
    body = {"model": model, "messages": [{"role": "user", "content": [
        {"type": "text", "text": prompt},
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image}"}},
    ]}], **({"response_format": response_format} if response_format else {})}
    headers = {"Content-Type": "application/json", **({"Authorization": f"Bearer {key}"} if key else {})}
    request = urllib.request.Request(f"{base_url}/chat/completions", json.dumps(body).encode(), headers)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        data = json.load(response)
    return data["choices"][0]["message"]["content"], data.get("usage") or {}


def _codex(_url, _key, model: str, image: str, timeout=600) -> tuple[str, dict]:
    """One answer from ``codex exec``: the same prompt and image, in an empty read-only folder, without the user's
    config, rules or a saved session. Token usage comes from the ``--json`` events. A usage-limit error stops the run
    (``RuntimeError``), so no dish is sent after the plan's allowance is spent."""
    with tempfile.TemporaryDirectory() as folder:
        photo, answer = Path(folder) / "dish.jpg", Path(folder) / "answer.txt"
        photo.write_bytes(base64.b64decode(image))
        command = ["codex", "exec", "--ephemeral", "--skip-git-repo-check", "--ignore-user-config", "--ignore-rules",
                   "--sandbox", "read-only", "--cd", folder, "--model", model, "--image", str(photo),
                   "--output-last-message", str(answer), "--json", "--color", "never", "-"]
        result = subprocess.run(command, input=PROMPT, capture_output=True, text=True, timeout=timeout)
        if result.returncode:
            raise RuntimeError(f"codex exec failed: {(result.stderr or result.stdout)[-800:]}")
        usage = {}
        for line in result.stdout.splitlines():
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if isinstance(event, dict) and isinstance(event.get("usage"), dict):
                usage = event["usage"]
        return answer.read_text(encoding="utf-8") if answer.is_file() else "", usage


# Which ingredients a small local VLM sees, answering only with names from a fixed list (the frequent Nutrition5k
# ingredients): llama-server constrains the answer to that JSON, so it can be scored and used as features.
INGREDIENT_PROMPT = "Which foods are on this plate?"


def run_ingredients(records, names: list[str], output: Path, base_url: str = PROVIDERS["local"][0],
                    model: str = "local") -> dict[str, list[str]]:
    """Ask the VLM which of ``names`` each dish holds, once per dish (``ingredients.jsonl`` resumes a stopped run).
    Returns dish id → the names it gave, without repeats."""
    schema = {"type": "object", "required": ["foods"], "properties": {
        "foods": {"type": "array", "items": {"enum": names}, "maxItems": 8, "uniqueItems": True}}}
    output.mkdir(parents=True, exist_ok=True)
    log = output / "ingredients.jsonl"
    answers = {row["dish_id"]: row for row in _read_jsonl(log)}
    for record in records:
        if record.dish_id in answers:
            continue
        began = time.perf_counter()
        text, _ = _chat(base_url, None, model, plate_jpeg(record.image, 448), prompt=INGREDIENT_PROMPT,
                        response_format={"type": "json_schema", "json_schema": {"name": "foods", "schema": schema}})
        try:
            foods = list(dict.fromkeys(json.loads(text)["foods"]))
        except (ValueError, KeyError, TypeError):
            foods = []
        answers[record.dish_id] = {"dish_id": record.dish_id, "foods": foods, "text": text,
                                   "seconds": time.perf_counter() - began}
        with log.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(answers[record.dish_id]) + "\n")
    return {record.dish_id: answers[record.dish_id]["foods"] for record in records}


def _read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
