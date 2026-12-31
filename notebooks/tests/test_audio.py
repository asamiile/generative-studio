"""Audio notebooks, run with real ffmpeg on short synthetic clips."""

import subprocess

import numpy as np
import pytest
from test_notebooks import FakeResponse, cells, environment, gemini_reply, gen, new_scope, run_cells  # noqa: F401


def ffmpeg(*args):
    subprocess.run(["ffmpeg", "-v", "error", "-y", *map(str, args)], check=True)


def noise_wav(seconds, level=0.1, seed=0):
    samples = np.random.default_rng(seed).normal(0, level, (int(seconds * gen.SAMPLE_RATE), 2))
    return gen.wav_bytes(samples.astype(np.float32))


def probe(path, entries, stream="v:0"):
    return subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", stream, "-show_entries", entries, "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True,
    ).stdout.strip().strip(",")


@pytest.fixture
def lake(tmp_path, monkeypatch):
    monkeypatch.setattr(gen, "DRIVE_ROOT", tmp_path)
    monkeypatch.setattr(gen, "VIDEO_ROOT", tmp_path / "ue")
    monkeypatch.setattr(gen, "WORK_DIR", tmp_path / "work")
    path = tmp_path / "ue" / "lake01" / "loop_2160p.mp4"
    path.parent.mkdir(parents=True)
    ffmpeg("-f", "lavfi", "-i", "testsrc2=s=320x180:r=30:d=4", "-c:v", "libx264", "-pix_fmt", "yuv420p", path)
    return path


@pytest.fixture
def stability(monkeypatch):
    posts, polls = [], []

    def post(url, **kwargs):
        posts.append((url, kwargs))
        if "generateContent" in url:
            return gemini_reply({"text": "TrackType: SFX, calm lake"})
        return FakeResponse(202, {"id": f"generation-{len(posts)}"})

    def get(url, **kwargs):
        polls.append(url)
        if polls.count(url) == 1:
            return FakeResponse(202, {"status": "in-progress"})
        return FakeResponse(content=noise_wav(6, seed=len(polls)))

    monkeypatch.setattr(gen.requests, "post", post)
    monkeypatch.setattr(gen.requests, "get", get)
    monkeypatch.setattr(gen.time, "sleep", lambda seconds: None)
    return posts


def test_audio_ambient_api_flow(lake, stability, environment):  # noqa: F811
    source, scope = cells("audio_ambient_api.ipynb"), new_scope()
    run_cells(source, scope, "settings", "prompt", "candidates", "sound", "video", "history",
              VIDEO_OR_IMAGE="lake01", NOTES="few birds")
    run = scope["run"]
    assert [c["status"] for c in run["candidates"]] == ["completed"] * 4
    # Running every cell must neither pick a sound nor write a 20 GB video.
    assert run["finals"] == [] and "mix" not in run and "videos" not in run

    video_part, notes = stability[0][1]["json"]["contents"][0]["parts"]
    assert video_part["inlineData"]["mimeType"] == "video/mp4" and "few birds" in notes["text"]
    requests = [kwargs["data"] for url, kwargs in stability if "text-to-audio" in url]
    assert len(requests) == 4 and len({r["seed"] for r in requests}) == 4
    assert all(r["duration"] == 380 and r["output_format"] == "wav" for r in requests)

    # Adjusting leaves no files behind; only the last mix is exported.
    joins = {"CROSSFADE_SECONDS": 1, "TRIM_SECONDS": 0.5}
    run_cells(source, scope, "sound", CANDIDATES="2", **joins)
    run_cells(source, scope, "sound", CANDIDATES="1, 3", VOLUME=-30, LOW=-6, QUIET_SECONDS=1,
              SOUND_SECONDS=5, FADE_SECONDS=0.5, **joins)
    assert not (environment / "audio" / "lake01").exists()

    # A new runtime can finish the run from its ID alone.
    scope = new_scope() | {"run": None}
    for _ in range(2):
        run_cells(source, scope, "video", EXPORT="sound and video", LENGTH_MINUTES=0.15, RUN_ID=run["run_id"])
    saved = gen.load_run("audio", run["run_id"])
    assert len(saved["finals"]) == 1 and len(saved["videos"]) == 2
    sound = environment / saved["finals"][0]["file"]
    assert sound.parent == environment / "audio" / "lake01" and sound.suffix == ".wav"
    # Two 6 s clips, each trimmed to 5 s and sharing 1 s with the next.
    assert float(probe(sound, "stream=duration", "a:0")) == pytest.approx(8, abs=0.01)
    assert gen._loudness(sound, "anull")[0] == pytest.approx(-30, abs=1.5)
    # The export holds the same quiet moment as the preview.
    start, length = gen.quiet_moments(8, 5, 1, 0.5)[0]
    levels = np.abs(gen._read_audio(sound, "anull")).mean(axis=1)
    middle = round((start + length / 2) * gen.SAMPLE_RATE)
    assert levels[middle - 4410:middle + 4410].mean() < 0.2 * levels[:44100].mean()

    video = environment / saved["videos"][0]["file"]
    assert video.parent == environment / "video" / "lake01"
    # 9 seconds round up to three whole loops, with every frame kept as it was.
    assert probe(video, "stream=codec_name,nb_frames") == "h264,360"
    assert float(probe(video, "stream=duration", "a:0")) == pytest.approx(12, abs=0.05)


def test_changes_revise_the_current_prompt(lake, stability, monkeypatch):
    source, scope = cells("audio_ambient_api.ipynb"), new_scope()
    run_cells(source, scope, "settings", "prompt", "candidates", VIDEO_OR_IMAGE="lake01")
    first, sent = scope["run"], len(stability)
    monkeypatch.setattr(gen, "gemini_generate", lambda model, parts, **body: stability.append(("revise", parts)) or [{"text": "new prompt"}])
    run_cells(source, scope, "candidates", CHANGES="weaker wind")
    assert [p["text"] for p in stability[sent][1]] == [
        f'User input: """Current prompt: {first["prompt"]}\nChanges: weaker wind"""']
    second = scope["run"]
    assert second["run_id"] != first["run_id"] and second["prompt"] == "new prompt"
    assert (second["video"], second["work_name"], second["changes"]) == (first["video"], "lake01", "weaker wind")

    # An older run opened in step 5 becomes the one that is changed.
    run_cells(source, scope, "sound", CANDIDATES="1", RUN_ID=first["run_id"], CROSSFADE_SECONDS=1, TRIM_SECONDS=0)
    run_cells(source, scope, "candidates")
    assert scope["run"]["prompt"] == first["prompt"]


def test_old_candidates_can_be_heard_again_for_free(lake, stability):
    source, scope = cells("audio_ambient_api.ipynb"), new_scope()
    run_cells(source, scope, "settings", "prompt", "candidates", VIDEO_OR_IMAGE="lake01")
    run_id, sent = scope["run"]["run_id"], len(stability)
    run_cells(source, scope, "sound", CANDIDATES="2", VOLUME=-35, CROSSFADE_SECONDS=1, TRIM_SECONDS=0)

    scope = new_scope() | {"run": None}
    run_cells(source, scope, "sound", RUN_ID=run_id)
    assert scope["shown"][-1].count("<audio") == 4
    assert len(stability) == sent and scope["run"]["mix"]["candidates"] == [2]
    assert "candidates [2], volume -35" in gen.history_html("audio")


def test_sound_made_from_an_image_is_exported_with_the_later_video(lake, stability, environment):  # noqa: F811
    image = lake.parents[2] / "shots" / "Lake Shot.PNG"
    image.parent.mkdir()
    ffmpeg("-f", "lavfi", "-i", "testsrc2=s=2560x1440:d=1", "-frames:v", "1", image)
    source, scope = cells("audio_ambient_api.ipynb"), new_scope()
    run_cells(source, scope, "settings", "prompt", "candidates", VIDEO_OR_IMAGE="shots/Lake Shot.PNG")
    assert stability[0][1]["json"]["contents"][0]["parts"][0]["inlineData"]["mimeType"] == "image/jpeg"
    run_cells(source, scope, "sound", CANDIDATES="2", CROSSFADE_SECONDS=1, TRIM_SECONDS=0)
    assert "<img" in scope["shown"][-1] and "<video" not in scope["shown"][-1]
    run = scope["run"]
    assert run["work_name"] == "Lake Shot"
    with pytest.raises(gen.GenerationError, match="VIDEO of step 5"):
        gen.export_video(run, 0.05)
    with pytest.raises(gen.GenerationError, match="is an image"):
        gen.attach_video(run, str(image))

    run_cells(source, scope, "video", EXPORT="sound")
    [final] = scope["run"]["finals"]
    assert (environment / final["file"]).parent == environment / "audio" / "Lake Shot"
    assert not (environment / "video").exists()

    # Once the video exists, the run is finished without generating or adjusting again.
    sent, scope = len(stability), new_scope() | {"run": None}
    run_cells(source, scope, "sound", RUN_ID=run["run_id"], VIDEO="lake01")
    assert "<video" in scope["shown"][-1] and scope["shown"][-1].count("<audio") == 4
    run_cells(source, scope, "video", EXPORT="sound and video", LENGTH_MINUTES=0.05, RUN_ID=run["run_id"])
    saved = gen.load_run("audio", run["run_id"])
    assert len(stability) == sent and saved["mix"] == run["mix"]
    assert (environment / saved["videos"][0]["file"]).parent == environment / "video" / "lake01"
    # The sound exported before the video is used, not saved a second time.
    assert saved["finals"] == [final] and saved["videos"][0]["sound"] == final["file"]


def test_runs_made_before_mixes_were_recorded_can_be_exported(lake, environment):  # noqa: F811
    run = gen.new_run("audio", "audio_ambient_api", "", "p", work_name="lake01", video="lake01")
    item, data, mime_type = gen._run_job(lambda: (noise_wav(3), "audio/wav", {"candidates": [2]}), "stability", "m", "2")
    gen._store(run, "final", item, data, mime_type)
    sound, video = gen.export_video(run, 0.05)
    assert sound == environment / run["finals"][0]["file"] and video.exists()


def test_export_needs_a_sound(lake):
    run = gen.new_run("audio", "audio_ambient_api", "", "p", work_name="lake01", video="lake01")
    with pytest.raises(gen.GenerationError, match="step 5"):
        gen.export_video(run, 0.05)


def test_failed_candidates_are_listed_without_a_player(lake):
    run = gen.new_run("audio", "audio_ambient_api", "", "p", work_name="lake01", video="lake01")

    def fail():
        raise gen.GenerationError("<b>rejected</b>")

    gen.generate_candidates(run, fail, "stability", "m", parallel=False)
    page = gen.audio_candidates_html(run)
    assert "&lt;b&gt;rejected" in page and "<video" not in page


def test_a_failed_result_is_reported_without_paying_again(lake, stability, monkeypatch):
    monkeypatch.setattr(gen.requests, "get", lambda url, **k: FakeResponse(403, {"name": "content_moderation"}))
    source, scope = cells("audio_ambient_api.ipynb"), new_scope()
    run_cells(source, scope, "settings", "prompt", "candidates", VIDEO_OR_IMAGE="lake01")
    assert all("content_moderation" in c["error"] for c in scope["run"]["candidates"])
    assert sum("text-to-audio" in url for url, _ in stability) == 4


@pytest.mark.parametrize("count", [1, 3])
def test_sound_cycle_has_no_seam(tmp_path, count):
    paths = []
    for index in range(count):
        path = tmp_path / f"{index}.wav"
        # Different levels, as different generations have.
        path.write_bytes(noise_wav(8, level=0.02 * (index + 1), seed=index))
        paths.append(path)
    samples, joins, _ = gen.build_sound_cycle(paths, volume=-20, crossfade=2, trim=0)
    assert len(samples) == count * 6 * gen.SAMPLE_RATE and joins == [6 * i for i in range(count)]

    # The level stays even through every join, including the wrap from end to start.
    window = gen.SAMPLE_RATE // 2
    levels = [np.sqrt(np.mean(np.roll(samples, window // 2, axis=0)[i:i + window] ** 2))
              for i in range(0, len(samples), window)]
    assert max(levels) / min(levels) < 1.1


@pytest.mark.parametrize("level, expected", [(-20, 0.1), (gen.SILENCE_DB, 0)])
def test_quiet_moments(tmp_path, level, expected):
    path = tmp_path / "noise.wav"
    path.write_bytes(noise_wav(62))
    timing = {"sound_seconds": 8, "quiet_seconds": 4, "quiet_fade": 1}
    plain, _, _ = gen.build_sound_cycle([path], volume=-20, crossfade=2, trim=0)
    samples, _, _ = gen.build_sound_cycle([path], volume=-20, crossfade=2, trim=0, quiet_level=level, **timing)
    moments = gen.quiet_moments(60, 8, 4, 1)
    assert len(moments) == 4 and len({round(length, 2) for _, length in moments}) == 4

    changed = np.zeros(len(samples), dtype=bool)
    for start, length in moments:
        first, last = round(start * gen.SAMPLE_RATE), round((start + length) * gen.SAMPLE_RATE)
        np.testing.assert_allclose(samples[first:last], plain[first:last] * expected, atol=1e-6)
        changed[first - gen.SAMPLE_RATE:last + gen.SAMPLE_RATE] = True
    # Between the quiet moments, and where the cycle wraps, nothing is touched.
    np.testing.assert_array_equal(samples[~changed], plain[~changed])
    np.testing.assert_allclose(samples[[0, -1]], plain[[0, -1]], atol=1e-6)


def test_quiet_moments_that_do_not_fit_are_reported():
    assert gen.quiet_moments(60, 40, 0, 6) == []
    with pytest.raises(gen.GenerationError, match="do not fit"):
        gen.quiet_moments(60, 100, 60, 6)


def test_sound_cycle_is_continuous_where_it_wraps(tmp_path):
    path = tmp_path / "tone.wav"
    time = np.arange(8 * gen.SAMPLE_RATE) / gen.SAMPLE_RATE
    path.write_bytes(gen.wav_bytes(np.repeat(0.1 * np.sin(2 * np.pi * 110.3 * time)[:, None], 2, axis=1)))
    samples, _, _ = gen.build_sound_cycle([path], volume=-20, crossfade=2, trim=0)
    assert abs(samples[0] - samples[-1]).max() <= 1.5 * abs(np.diff(samples, axis=0)).max()


def test_peaks_do_not_clip(tmp_path):
    path = tmp_path / "peaky.wav"
    samples = np.random.default_rng(0).normal(0, 0.005, (8 * gen.SAMPLE_RATE, 2)).astype(np.float32)
    samples[::gen.SAMPLE_RATE] = 0.9
    path.write_bytes(gen.wav_bytes(samples))
    cycle, _, loudness = gen.build_sound_cycle([path], volume=-10, low_db=12, high_db=12, crossfade=2, trim=0)
    assert abs(cycle).max() < 1 and loudness < -10


def test_silent_candidates_are_reported(tmp_path):
    path = tmp_path / "silent.wav"
    path.write_bytes(gen.wav_bytes(np.zeros((8 * gen.SAMPLE_RATE, 2), dtype=np.float32)))
    with pytest.raises(gen.GenerationError, match="silent"):
        gen.build_sound_cycle([path], volume=-20, crossfade=2, trim=0)


def test_the_finished_video_is_refused_as_input(lake, monkeypatch):
    monkeypatch.setattr(gen, "MAX_LOOP_SECONDS", 3)
    with pytest.raises(gen.GenerationError, match="short loop"):
        gen.fetch_video(lake)


@pytest.mark.parametrize("text", [
    "lake01", " 'My Drive/ue/lake01/loop_2160p.mp4' ", "MyDrive/ue/lake01", "ue/lake01/loop_2160p.mp4", "ABSOLUTE",
])
def test_video_can_be_given_in_several_ways(lake, text):
    assert gen.find_video(str(lake) if text == "ABSOLUTE" else text) == lake
    assert gen.video_name(lake) == "lake01"
    assert gen.video_name(lake.with_name("misty valley.mp4")) == "misty valley"


def test_unusable_videos_are_explained(lake, tmp_path):
    for text, message in [("", "Enter the path"), ("beach", "Copy path"), ("ue/none.mp4", "Copy path"), ("ue/", "exactly one")]:
        with pytest.raises(gen.GenerationError, match=message):
            gen.find_video(text)
    (lake.parent / "loop_1080p.mp4").write_bytes(b"")
    with pytest.raises(gen.GenerationError, match="loop_1080p.mp4, loop_2160p.mp4"):
        gen.find_video("lake01")
    other = tmp_path / "old.mp4"
    ffmpeg("-f", "lavfi", "-i", "testsrc2=s=64x64:r=30:d=1", "-c:v", "mpeg4", other)
    with pytest.raises(gen.GenerationError, match="H.264 or HEVC"):
        gen.fetch_video(other)


def test_a_reexported_video_gets_a_new_preview(lake):
    first = gen.preview_video(gen.fetch_video(lake))
    assert probe(first, "stream=codec_name,width") == "h264,854"
    ffmpeg("-f", "lavfi", "-i", "testsrc2=s=180x320:r=30:d=2", "-c:v", "libx264", "-pix_fmt", "yuv420p", lake)
    second = gen.preview_video(gen.fetch_video(lake))
    assert second != first and probe(second, "stream=height") == "854"


def test_comfyui_audio_workflow_links_resolve():
    source, scope = cells("audio_ambient_comfyui.ipynb"), new_scope()
    scope |= {"CHECKPOINT": "model.safetensors", "TEXT_ENCODER": "encoder.safetensors"}
    run_cells(source, scope, "settings")
    workflow = scope["build_workflow"]("A lake", 1)
    links = [v for node in workflow.values() for v in node["inputs"].values() if isinstance(v, list)]
    assert links and all(link[0] in workflow for link in links)
