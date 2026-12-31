"""Runs the notebooks' own cells against fake Colab modules and fake HTTP, so no
API key, GPU or cost is involved."""

import base64
import io
import json
import re
import sys
import types
from pathlib import Path

import pytest
from PIL import Image

NOTEBOOKS = Path(__file__).parent.parent
sys.path.insert(0, str(NOTEBOOKS))
import gen_common as gen  # noqa: E402


def png(color="red"):
    buffer = io.BytesIO()
    Image.new("RGB", (32, 32), color).save(buffer, "PNG")
    return buffer.getvalue()


class FakeResponse:
    def __init__(self, status=200, body=None, content=b"", headers=None):
        self.status_code, self.body, self.content = status, body, content
        self.ok = status < 400
        self.headers = headers or {}
        self.text = json.dumps(body)

    def json(self):
        return self.body


def gemini_reply(*parts):
    return FakeResponse(body={"candidates": [{"content": {"parts": list(parts)}}]})


@pytest.fixture(autouse=True)
def environment(tmp_path, monkeypatch):
    monkeypatch.setattr(gen, "MEDIA_ROOT", tmp_path)
    monkeypatch.setattr(gen, "RETRY_DELAYS_SECONDS", (0, 0))
    monkeypatch.setattr(gen, "get_secret", lambda name: f"test-{name}")
    return tmp_path


@pytest.fixture
def http(monkeypatch):
    """Route POSTs to fake provider replies and record them."""
    calls = []

    def post(url, **kwargs):
        calls.append((url, kwargs))
        if "generateContent" in url:
            if "generationConfig" not in kwargs["json"]:
                return gemini_reply({"text": "A photo of a lake"})
            draft = {"thought": True, "inlineData": {"data": base64.b64encode(b"draft").decode()}}
            image = {"mimeType": "image/png", "data": base64.b64encode(png()).decode()}
            return gemini_reply(draft, {"inlineData": image})
        return FakeResponse(body={"data": [{"b64_json": base64.b64encode(png()).decode()}]})

    monkeypatch.setattr(gen.requests, "post", post)
    return calls


def cells(name):
    notebook = json.loads((NOTEBOOKS / name).read_text())
    return {c["id"]: "".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"}


def run_cells(source, scope, *names, **params):
    for name in names:
        text = source[name]
        for key, value in params.items():
            lines = [f"{key} = {value!r}" if l.startswith(f"{key} = ") else l for l in text.splitlines()]
            text = "\n".join(lines)
        exec(compile(text, name, "exec"), scope)


def new_scope():
    shown = []
    # A real reload would undo the monkeypatching.
    importlib = types.SimpleNamespace(reload=lambda module: module)
    return {"importlib": importlib, "gen": gen, "display": shown.append, "HTML": str, "Image": lambda p, **k: p, "shown": shown}


@pytest.mark.parametrize("path", sorted(NOTEBOOKS.glob("*.ipynb")), ids=lambda p: p.name)
def test_notebook_is_clean_and_compiles(path):
    for cell in json.loads(path.read_text())["cells"]:
        if cell["cell_type"] == "code":
            # The repository is public: outputs would publish prompts and images.
            assert cell["outputs"] == [] and cell["execution_count"] is None
            compile("".join(cell["source"]), cell["id"], "exec")


@pytest.mark.parametrize("name", ["audio_ambient_api", "audio_ambient_comfyui", "image_comfyui"])
def test_disconnect_waits_for_uploads(name, monkeypatch):
    done = []
    drive = types.SimpleNamespace(flush_and_unmount=lambda: done.append("flush"))
    runtime = types.SimpleNamespace(unassign=lambda: done.append("unassign"))
    monkeypatch.setitem(sys.modules, "google.colab", types.SimpleNamespace(drive=drive, runtime=runtime))
    source = cells(f"{name}.ipynb")
    run_cells(source, new_scope(), "disconnect")
    with pytest.raises(gen.GenerationError, match="NOT DISCONNECTED"):
        run_cells(source, new_scope(), "disconnect", DISCONNECT=True)
    assert done == []

    monkeypatch.setattr(gen.os.path, "ismount", lambda path: str(path) == "/content/drive")
    run_cells(source, new_scope(), "disconnect", DISCONNECT=True)
    assert done == ["flush", "unassign"]


@pytest.mark.parametrize("provider", ["gemini", "openai"])
def test_image_api_flow(provider, http, environment):
    source, scope = cells("image_api.ipynb"), new_scope()
    run_cells(source, scope, "settings", "prompt", "candidates", "final", "history",
              USER_PROMPT="湖 / 朝", PROVIDER=provider)
    # Running every cell must never reach the paid final step by itself.
    assert scope["run"]["finals"] == []
    assert [c["status"] for c in scope["run"]["candidates"]] == ["completed"] * 4

    run_cells(source, scope, "final", CANDIDATE=2, RUN_ID=scope["run"]["run_id"])
    assert gen.load_run("image", scope["run"]["run_id"])["finals"][0]["provider"] == provider
    finals = list((environment / "image" / "湖 朝").iterdir())
    assert len(finals) == 1 and finals[0].read_bytes() == png()
    log = (environment / "image" / "_log" / "image_api.csv").read_text(encoding="utf-8-sig")
    assert len(log.splitlines()) == 6


def test_gemini_final_request(http):
    source, scope = cells("image_api.ipynb"), new_scope()
    run_cells(source, scope, "settings", "prompt", "candidates", USER_PROMPT="lake")
    run_cells(source, scope, "final", CANDIDATE=1)
    body = http[-1][1]["json"]
    assert body["generationConfig"]["imageConfig"] == {"imageSize": "4K", "aspectRatio": "16:9"}
    assert "inlineData" in body["contents"][0]["parts"][0]


def test_image_api_refuses_comfyui_runs(http):
    source, scope = cells("image_api.ipynb"), new_scope()
    run_cells(source, scope, "settings")
    run = gen.new_run("image", "image_comfyui", "lake", "A lake")
    gen.generate_candidates(run, lambda: (png(), "image/png", {}), "comfyui", "m", parallel=False)
    with pytest.raises(ValueError, match="image_comfyui"):
        run_cells(source, scope, "final", CANDIDATE=1, RUN_ID=run["run_id"])
    assert http == []


def test_only_failed_candidates_are_retried(environment):
    run = gen.new_run("image", "image_api", "lake", "A lake")
    outcomes = iter([True, False, True, True])

    def flaky():
        if not next(outcomes):
            raise gen.GenerationError("HTTP 400: rejected")
        return png(), "image/png", {}

    gen.generate_candidates(run, flaky, "gemini", "m", parallel=False)
    assert [c["status"] for c in run["candidates"]] == ["completed", "failed", "completed", "completed"]
    with pytest.raises(gen.GenerationError):
        gen.get_candidate(run, 2)

    calls = []
    gen.generate_candidates(run, lambda: calls.append(1) or (png(), "image/png", {}), "gemini", "m", parallel=False)
    assert len(calls) == 1
    assert gen.load_run("image", run["run_id"])["candidates"][1]["status"] == "completed"


def test_finals_are_never_overwritten():
    run = gen.new_run("image", "image_api", "lake", "A lake")
    gen.generate_candidates(run, lambda: (png(), "image/png", {}), "gemini", "m", parallel=False)
    first = gen.finalize(run, 1, lambda ref: (png("blue"), "image/png", {}), "gemini", "m")
    second = gen.finalize(run, 1, lambda ref: (png("green"), "image/png", {}), "gemini", "m")
    assert first != second and first.read_bytes() == png("blue")


def test_post_retries_5xx_but_not_4xx(monkeypatch):
    statuses = [503, 200]
    monkeypatch.setattr(gen.requests, "post", lambda url, **k: FakeResponse(statuses.pop(0), {}))
    assert gen.post_with_retry("https://example.test").ok

    calls = []
    monkeypatch.setattr(gen.requests, "post", lambda url, **k: calls.append(1) or FakeResponse(401, {}))
    with pytest.raises(gen.GenerationError, match="401"):
        gen.post_with_retry("https://example.test")
    assert len(calls) == 1


@pytest.mark.parametrize("name", ["", "...", "///"])
def test_unusable_work_names_are_rejected(name):
    with pytest.raises(gen.GenerationError):
        gen.safe_folder_name(name)


def test_work_names_stay_inside_the_media_folder():
    assert "/" not in gen.safe_folder_name("../../etc/passwd")
    # A leading underscore would collide with _log and _candidates.
    assert not gen.safe_folder_name("_log").startswith("_")
    assert len(gen.safe_folder_name("湖" * 300).encode()) <= 200
    with pytest.raises(gen.GenerationError):
        gen.load_run("image", "../secrets")


def test_history_escapes_prompts():
    gen.new_run("image", "image_api", "x", "<script>alert(1)</script>")
    assert "<script>" not in gen.history_html("image")


def test_download_rejects_a_wrong_checksum(tmp_path, monkeypatch):
    class Stream(FakeResponse):
        def __enter__(self): return self
        def __exit__(self, *args): return False
        def raise_for_status(self): pass
        def iter_content(self, size): yield b"tampered"

    monkeypatch.setattr(gen.requests, "get", lambda url, **k: Stream())
    target = tmp_path / "models" / "model.safetensors"
    with pytest.raises(gen.GenerationError, match="Checksum"):
        gen.download_file("https://example.test", target, "0" * 64)
    assert list(target.parent.iterdir()) == []


def test_comfyui_workflow_links_resolve():
    source, scope = cells("image_comfyui.ipynb"), new_scope()
    scope["CHECKPOINT"] = "model.safetensors"
    run_cells(source, scope, "settings")
    for reference in (None, "reference.png"):
        workflow = scope["build_workflow"]("A lake", 1, reference)
        for node in workflow.values():
            for value in node["inputs"].values():
                if isinstance(value, list):
                    assert value[0] in workflow
        assert workflow["3"]["inputs"]["denoise"] == (0.35 if reference else 1.0)


def test_size_choices_are_valid():
    source = "".join(cells("image_api.ipynb")["settings"] + cells("image_comfyui.ipynb")["settings"])
    choices = {
        name: json.loads(options)
        for name, options in re.findall(r'^(\w+_SIZE) = .*#@param (\[.*\])$', source, re.MULTILINE)
    }
    # Limits documented for gpt-image-2.
    for size in choices["OPENAI_CANDIDATE_SIZE"] + choices["OPENAI_FINAL_SIZE"]:
        width, height = map(int, size.split("x"))
        assert width % 16 == height % 16 == 0 and max(width, height) <= 3840
        assert 655_360 <= width * height <= 8_294_400
    # SDXL latents are 1/8 scale.
    for size in choices["CANDIDATE_SIZE"] + choices["FINAL_SIZE"]:
        assert all(int(edge) % 8 == 0 for edge in size.split("x"))
