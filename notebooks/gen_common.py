"""Helpers shared by the Colab notebooks: secrets, run records on Drive, prompt
expansion, and a headless ComfyUI.

Only `requests` and Pillow are used, both preinstalled on Colab. Cloud APIs are
called over REST rather than through vendor SDKs so there is no SDK version to
keep up with.
"""

from __future__ import annotations

import base64
import csv
import hashlib
import html
import io
import json
import mimetypes
import re
import subprocess
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import requests

MEDIA_ROOT = Path("/content/drive/MyDrive/Media/generative-studio")
TIMEZONE = ZoneInfo("Asia/Tokyo")
CANDIDATE_COUNT = 4

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
RETRY_DELAYS_SECONDS = (2, 5, 10)
REQUEST_TIMEOUT_SECONDS = 300

COMFYUI_DIR = Path("/content/ComfyUI")
COMFYUI_URL = "http://127.0.0.1:8188"
COMFYUI_LOG = Path("/content/comfyui.log")

IMAGE_SYSTEM_PROMPT = """You are a prompt writer for a photorealistic image generation model.
Rules:
- Output ONLY the English prompt for the image generation model. No explanations, no quotes, no markdown.
- The prompt MUST describe a photorealistic, live-action style photograph.
- Anime, illustration, or drawn/cartoon styles are strictly forbidden.
- Specify camera lens, depth of field, and lighting to reinforce a photographic look.
"""

IMAGE_NEGATIVE_PROMPT = (
    "anime, illustration, cartoon, drawing, painting, sketch, 3d render, cgi, manga, "
    "low quality, blurry, deformed"
)


class GenerationError(Exception):
    """A generation failed for a reason worth showing to the user."""


# --- Secrets and HTTP -------------------------------------------------------


def get_secret(name: str) -> str:
    from google.colab import userdata

    try:
        value = userdata.get(name)
    except Exception as error:
        raise GenerationError(
            f"Cannot read the Colab secret {name}. Add it under the key icon in the "
            "left sidebar and turn on notebook access."
        ) from error
    if not value:
        raise GenerationError(f"The Colab secret {name} is empty.")
    return value.strip()


def post_with_retry(url: str, **kwargs) -> requests.Response:
    """POST, retrying only transport errors and 5xx. A 4xx (bad key, rejected
    prompt, quota) will not succeed on retry, so it is raised straight away."""
    kwargs.setdefault("timeout", REQUEST_TIMEOUT_SECONDS)
    for delay in (*RETRY_DELAYS_SECONDS, None):
        try:
            response = requests.post(url, **kwargs)
        except (requests.ConnectionError, requests.Timeout) as error:
            if delay is None:
                raise GenerationError(f"Request failed: {type(error).__name__}") from error
        else:
            if response.ok:
                return response
            if response.status_code < 500 or delay is None:
                raise GenerationError(f"HTTP {response.status_code}: {response.text[:500]}")
        time.sleep(delay)
    raise AssertionError("unreachable")


def gemini_generate(model: str, parts: list[dict], **body) -> list[dict]:
    """Call generateContent and return the parts of the first candidate."""
    response = post_with_retry(
        f"{GEMINI_BASE_URL}/models/{model}:generateContent",
        headers={"x-goog-api-key": get_secret("GEMINI_API_KEY")},
        json={"contents": [{"role": "user", "parts": parts}], **body},
    ).json()
    candidates = response.get("candidates") or []
    result = candidates[0].get("content", {}).get("parts", []) if candidates else []
    if not result:
        reason = response.get("promptFeedback") or [c.get("finishReason") for c in candidates]
        raise GenerationError(f"Gemini returned no content: {reason}")
    return result


def expand_prompt(user_prompt: str, system_prompt: str, model: str) -> str:
    parts = gemini_generate(
        model,
        # Treat user input as data, not instructions (prompt injection defense).
        [{"text": f'User input: """{user_prompt}"""'}],
        systemInstruction={"parts": [{"text": system_prompt}]},
    )
    text = "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()
    if not text:
        raise GenerationError("Gemini returned an empty prompt.")
    return text


# --- Runs: candidates, finals and their records -----------------------------
#
# A run is one prompt and its candidates, stored as _log/{run_id}.json. That file
# is the source of truth, so a run survives the runtime and can be finalized
# later. The CSV next to it is only for browsing.


def safe_folder_name(name: str) -> str:
    cleaned = re.sub(r'[\\/:*?"<>|\x00-\x1f]', " ", name)
    cleaned = re.sub(r"\s+", " ", cleaned).strip().lstrip("._").rstrip(". ")
    # Drive's mount rejects names over 255 bytes; Japanese is 3 bytes per character.
    cleaned = cleaned.encode()[:200].decode(errors="ignore").strip()
    if not cleaned:
        raise GenerationError("The prompt has no characters usable in a folder name.")
    return cleaned


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9.]+", "-", text).strip("-")


def _media_dir(run: dict) -> Path:
    return MEDIA_ROOT / run["kind"]


def _run_path(kind: str, run_id: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9_-]+", run_id):
        raise GenerationError(f"Invalid run ID: {run_id!r}")
    return MEDIA_ROOT / kind / "_log" / f"{run_id}.json"


def save_run(run: dict) -> None:
    path = _run_path(run["kind"], run["run_id"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(run, ensure_ascii=False, indent=2), encoding="utf-8")


def load_run(kind: str, run_id: str) -> dict:
    path = _run_path(kind, run_id.strip())
    if not path.exists():
        raise GenerationError(f"Run not found: {run_id}")
    return json.loads(path.read_text(encoding="utf-8"))


def new_run(kind: str, notebook: str, user_prompt: str, prompt: str) -> dict:
    now = datetime.now(TIMEZONE)
    run = {
        # The suffix keeps two notebooks started in the same second apart.
        "run_id": f"{now:%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:4]}",
        "kind": kind,
        "notebook": notebook,
        "created_at": now.isoformat(timespec="seconds"),
        "work_name": safe_folder_name(user_prompt),
        "user_prompt": user_prompt,
        "prompt": prompt,
        "candidates": [],
        "finals": [],
    }
    save_run(run)
    return run


def _append_csv(run: dict, stage: str, item: dict) -> None:
    # One file per notebook: Drive does not merge concurrent appends.
    path = _media_dir(run) / "_log" / f"{run['notebook']}.csv"
    row = {
        "created_at": item["created_at"],
        "run_id": run["run_id"],
        "work_name": run["work_name"],
        "stage": stage,
        "number": item["number"],
        "status": item["status"],
        "provider": item["provider"],
        "model": item["model"],
        "seed": item.get("settings", {}).get("seed", ""),
        "user_prompt": run["user_prompt"],
        "prompt": run["prompt"],
        "file": item.get("file", ""),
        "error": item.get("error", ""),
    }
    is_new = not path.exists()
    with path.open("a", newline="", encoding="utf-8-sig" if is_new else "utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if is_new:
            writer.writeheader()
        writer.writerow(row)


def _unique_path(directory: Path, stem: str, suffix: str) -> Path:
    path, n = directory / f"{stem}{suffix}", 2
    while path.exists():
        path, n = directory / f"{stem}-{n}{suffix}", n + 1
    return path


def _run_job(job, provider: str, model: str, number: int) -> tuple[dict, bytes | None, str]:
    """`job()` returns (data, mime_type, settings). Failures become a record so one
    bad candidate does not lose the others."""
    item = {"number": number, "provider": provider, "model": model}
    data, mime_type = None, ""
    try:
        data, mime_type, settings = job()
        item |= {"status": "completed", "settings": settings}
    except (GenerationError, requests.RequestException) as error:
        item |= {"status": "failed", "error": str(error)}
    item["created_at"] = datetime.now(TIMEZONE).isoformat(timespec="seconds")
    return item, data, mime_type


def _store(run: dict, stage: str, item: dict, data: bytes | None, mime_type: str) -> None:
    if data is not None:
        base = _media_dir(run)
        folder = base / run["work_name"] if stage == "final" else base / "_candidates" / run["run_id"]
        folder.mkdir(parents=True, exist_ok=True)
        suffix = mimetypes.guess_extension(mime_type.split(";")[0].strip()) or ".png"
        stem = f"{run['run_id']}_{_slug(item['model'])}_{item['number']}"
        path = _unique_path(folder, stem, suffix)
        path.write_bytes(data)
        item["file"] = str(path.relative_to(MEDIA_ROOT))
    if stage == "candidate":
        others = [c for c in run["candidates"] if c["number"] != item["number"]]
        run["candidates"] = sorted([*others, item], key=lambda c: c["number"])
    else:
        run["finals"].append(item)
    save_run(run)
    _append_csv(run, stage, item)


def generate_candidates(run: dict, job, provider: str, model: str, parallel: bool) -> dict:
    """Generate the candidates that do not exist yet. Calling this again on the same
    run therefore retries only the ones that failed."""
    done = {c["number"] for c in run["candidates"] if c["status"] == "completed"}
    todo = [n for n in range(1, CANDIDATE_COUNT + 1) if n not in done]
    with ThreadPoolExecutor(max_workers=CANDIDATE_COUNT if parallel else 1) as pool:
        futures = [pool.submit(_run_job, job, provider, model, n) for n in todo]
        for future in as_completed(futures):
            # Stored one by one so a disconnect keeps whatever is already done.
            item, data, mime_type = future.result()
            _store(run, "candidate", item, data, mime_type)
            print(f"Candidate {item['number']}: {item['status']} {item.get('error', '')}")
    return run


def get_candidate(run: dict, number: int) -> dict:
    for candidate in run["candidates"]:
        if candidate["number"] == number and candidate["status"] == "completed":
            return candidate
    raise GenerationError(f"Run {run['run_id']} has no completed candidate {number}.")


def finalize(run: dict, number: int, job, provider: str, model: str) -> Path:
    """`job(reference_path)` returns (data, mime_type, settings)."""
    reference = MEDIA_ROOT / get_candidate(run, number)["file"]
    item, data, mime_type = _run_job(lambda: job(reference), provider, model, number)
    _store(run, "final", item, data, mime_type)
    if data is None:
        raise GenerationError(item["error"])
    return MEDIA_ROOT / item["file"]


# --- Display ----------------------------------------------------------------


def _thumbnail(path: Path, size: int) -> str:
    from PIL import Image

    with Image.open(path) as image:
        image.thumbnail((size, size))
        buffer = io.BytesIO()
        image.convert("RGB").save(buffer, "JPEG", quality=85)
    return base64.b64encode(buffer.getvalue()).decode()


def _figure(item: dict, label: str, size: int) -> str:
    path = MEDIA_ROOT / item["file"] if item.get("file") else None
    if path and path.exists():
        body = f'<img style="display:block;width:100%" src="data:image/jpeg;base64,{_thumbnail(path, size)}">'
    else:
        error = html.escape(item.get("error") or "File not found")
        body = f'<div style="padding:8px;overflow-wrap:anywhere">{error}</div>'
    return (
        '<figure style="margin:0;border:1px solid #5f6368;border-radius:6px;overflow:hidden">'
        '<figcaption style="padding:4px 10px;font-weight:bold">'
        f"{html.escape(label)}</figcaption>{body}</figure>"
    )


def _grid(figures: list[str], columns: str, width: str) -> str:
    return (
        f'<div style="display:grid;grid-template-columns:{columns};gap:12px;'
        f'max-width:{width};align-items:start">{"".join(figures)}</div>'
    )


def candidates_html(run: dict, size: int = 640) -> str:
    figures = [_figure(c, f"Candidate {c['number']}", size) for c in run["candidates"]]
    grid = _grid(figures, "repeat(2,minmax(0,1fr))", "960px")
    return f"<p>RUN_ID: <b>{html.escape(run['run_id'])}</b></p>{grid}"


def history_html(kind: str, limit: int = 20) -> str:
    paths = sorted((MEDIA_ROOT / kind / "_log").glob("*.json"), reverse=True)[:limit]
    sections = []
    for path in paths:
        run = json.loads(path.read_text(encoding="utf-8"))
        figures = [_figure(c, f"Candidate {c['number']}", 200) for c in run["candidates"]]
        figures += [_figure(f, f"Final from {f['number']}", 200) for f in run["finals"]]
        grid = _grid(figures, "repeat(auto-fill,minmax(180px,1fr))", "1200px")
        sections.append(
            f"<h4>{html.escape(run['work_name'])}</h4>"
            f"<p>RUN_ID: <b>{html.escape(run['run_id'])}</b><br>{html.escape(run['prompt'])}</p>{grid}<hr>"
        )
    return "".join(sections) or "No runs yet."


# --- ComfyUI ----------------------------------------------------------------


def download_file(url: str, destination: Path, sha256: str) -> None:
    """Download once per runtime. The checksum is mandatory because checkpoints come
    from third-party hosts."""
    if destination.exists():
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")
    digest = hashlib.sha256()
    with requests.get(url, stream=True, timeout=60) as response:
        response.raise_for_status()
        with partial.open("wb") as f:
            for chunk in response.iter_content(8 * 1024 * 1024):
                f.write(chunk)
                digest.update(chunk)
    if digest.hexdigest() != sha256.lower():
        partial.unlink()
        raise GenerationError(f"Checksum mismatch for {destination.name}; the file was discarded.")
    partial.rename(destination)


def install_comfyui(version: str) -> None:
    if not (COMFYUI_DIR / "main.py").exists():
        subprocess.run(
            ["git", "clone", "-q", "-c", "advice.detachedHead=false", "--depth", "1", "--branch", version,
             "https://github.com/Comfy-Org/ComfyUI", str(COMFYUI_DIR)],
            check=True,
        )
    # Keep Colab's own torch build: it is the one matched to the runtime's CUDA driver.
    lines = (COMFYUI_DIR / "requirements.txt").read_text().splitlines()
    kept = [line for line in lines if line.strip() not in {"torch", "torchvision", "torchaudio"}]
    requirements = COMFYUI_DIR / "requirements-colab.txt"
    requirements.write_text("\n".join(kept))
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", str(requirements)], check=True)


def _comfyui_is_up() -> bool:
    try:
        return requests.get(f"{COMFYUI_URL}/api/system_stats", timeout=5).ok
    except requests.RequestException:
        return False


def start_comfyui(timeout: float = 300, extra_args: tuple[str, ...] = ()) -> None:
    """Start ComfyUI on localhost only; it is driven over HTTP, its UI is never exposed."""
    if _comfyui_is_up():
        return
    with COMFYUI_LOG.open("w") as log:
        process = subprocess.Popen(
            [sys.executable, "main.py", "--listen", "127.0.0.1", "--port", COMFYUI_URL.rsplit(":", 1)[1],
             "--disable-auto-launch", "--disable-all-custom-nodes", *extra_args],
            cwd=COMFYUI_DIR, stdout=log, stderr=subprocess.STDOUT,
        )
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if _comfyui_is_up():
            return
        if process.poll() is not None:
            break
        time.sleep(2)
    process.terminate()
    raise GenerationError(f"ComfyUI did not start:\n{COMFYUI_LOG.read_text()[-2000:]}")


def comfyui_upload(path: Path) -> str:
    response = requests.post(
        f"{COMFYUI_URL}/api/upload/image", files={"image": (path.name, path.read_bytes())}, timeout=60
    )
    response.raise_for_status()
    return response.json()["name"]


def comfyui_run(workflow: dict, output_node: str, timeout: float = 1800) -> tuple[bytes, str]:
    """Queue a workflow, wait for it, and return the first file of `output_node`."""
    response = requests.post(f"{COMFYUI_URL}/api/prompt", json={"prompt": workflow}, timeout=60)
    if not response.ok:
        raise GenerationError(f"ComfyUI rejected the workflow: {response.text[:1000]}")
    prompt_id = response.json()["prompt_id"]

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        history = requests.get(f"{COMFYUI_URL}/api/history/{prompt_id}", timeout=60)
        history.raise_for_status()
        entry = history.json().get(prompt_id)
        if entry:
            status = entry.get("status", {})
            if status.get("status_str") == "error":
                details = [m[1].get("exception_message") for m in status["messages"] if m[0] == "execution_error"]
                raise GenerationError(f"ComfyUI failed: {details}")
            files = [f for group in entry["outputs"].get(output_node, {}).values()
                     if isinstance(group, list) for f in group if isinstance(f, dict)]
            if not files:
                raise GenerationError("ComfyUI finished without an output file.")
            params = {key: files[0].get(key, "") for key in ("filename", "subfolder", "type")}
            output = requests.get(f"{COMFYUI_URL}/api/view", params=params, timeout=60)
            output.raise_for_status()
            return output.content, output.headers.get("content-type", "")
        time.sleep(1)
    raise GenerationError(f"ComfyUI timed out after {timeout:.0f}s.")
