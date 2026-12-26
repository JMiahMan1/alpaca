"""The music queue: songs as jobs, one at a time, falling back to the CPU."""
import asyncio
import base64
import sys
import types
from pathlib import Path
from typing import ClassVar
from unittest.mock import AsyncMock, Mock, patch

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient

import audio_server as audio

SR = 1000


class _Arr:
    def __init__(self, a):
        self._a = a

    def __getitem__(self, i):
        return _Arr(self._a[i])

    def float(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return np.asarray(self._a)

    def astype(self, dtype):
        return np.asarray(self._a).astype(dtype)


def _torch(cuda=True):
    mod = types.ModuleType("torch")

    class _NoGrad:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    mod.no_grad = _NoGrad
    mod.manual_seed = Mock()
    mod.cuda = types.SimpleNamespace(is_available=lambda: cuda)
    return mod


def _bundle(device="cuda", oom=False, calls=None):
    model = Mock()
    model.config.audio_encoder.sampling_rate = SR

    prompt_audio = {"n": 0}

    def generate(**kwargs):
        if calls is not None:
            calls.append((device, kwargs["max_new_tokens"]))
        if oom:
            raise RuntimeError("CUDA out of memory. Tried to allocate 94.00 MiB")
        # Like MusicGen: a continuation's output starts with the prompt audio.
        n = prompt_audio["n"] + kwargs["max_new_tokens"] * SR // 50
        return _Arr(np.full((1, 1, n), 0.1, dtype=np.float32))

    def processor(**kwargs):
        prompt_audio["n"] = len(kwargs["audio"][0]) if "audio" in kwargs else 0
        out = Mock()
        out.to.return_value = {}
        return out

    model.generate.side_effect = generate
    proc = Mock(side_effect=processor)
    return {"model": model, "processor": proc, "device": device}


@pytest.fixture(autouse=True)
def _clean():
    audio._music_jobs.clear()
    audio._music_order.clear()
    audio._state["music_busy"] = False
    yield
    audio._music_jobs.clear()
    audio._music_order.clear()


def _run(coro):
    return asyncio.run(coro)


async def _wait_done(job_id, timeout=5.0):
    for _ in range(int(timeout / 0.01)):
        if audio._music_jobs[job_id]["status"] in ("done", "error"):
            return audio._music_jobs[job_id]
        await asyncio.sleep(0.01)
    raise AssertionError("job did not finish")


def test_a_song_job_runs_through_the_queue_and_reports_its_sections():
    calls = []
    bundle = _bundle(calls=calls)

    async def go():
        with patch.object(audio, "_music_bundle", AsyncMock(return_value=(bundle, "cuda"))), patch.dict(sys.modules, {"torch": _torch()}):
            req = audio._parse_music_request({"prompt": "folk", "duration_s": 60, "structure": "short"}, song=True)
            job = audio._enqueue_music(req)
            return await _wait_done(job["id"])

    job = _run(go())
    assert job["status"] == "done", job.get("error")
    assert job["sections"] == ["intro", "verse", "chorus", "outro"]
    assert job["meta"]["kind"] == "song" and job["meta"]["device"] == "cuda"
    assert abs(job["meta"]["duration_s"] - 60) < 6
    assert len(calls) == 4
    view = audio._music_job_view(job)
    assert view["audio_b64"] and "request" not in view


def test_running_out_of_gpu_memory_mid_song_finishes_on_the_cpu():
    gpu = _bundle(device="cuda", oom=True)
    cpu_calls = []
    cpu = _bundle(device="cpu", calls=cpu_calls)

    async def fake_bundle(force_cpu=False):
        return (cpu, "cpu") if force_cpu else (gpu, "cuda")

    async def go():
        with patch.object(audio, "_music_bundle", side_effect=fake_bundle), patch.dict(sys.modules, {"torch": _torch()}):
            job = audio._enqueue_music(audio._parse_music_request({"prompt": "folk", "duration_s": 30, "structure": "short"}, song=True))
            return await _wait_done(job["id"])

    job = _run(go())
    assert job["status"] == "done", job.get("error")
    assert job["meta"]["fell_back_to_cpu"] is True and job["meta"]["device"] == "cpu+cuda"
    assert len(cpu_calls) == 4


def test_jobs_run_one_at_a_time_in_order():
    order = []

    async def slow_job(job):
        order.append(("start", job["id"]))
        await asyncio.sleep(0.05)
        order.append(("end", job["id"]))
        job["audio_b64"], job["meta"] = "AA", {}

    async def go():
        with patch.object(audio, "_run_music_job", side_effect=slow_job):
            a = audio._enqueue_music({"kind": "clip"})
            b = audio._enqueue_music({"kind": "clip"})
            assert audio._music_job_view(b)["position"] == 2
            await _wait_done(b["id"])
            return a["id"], b["id"]

    a, b = _run(go())
    assert order == [("start", a), ("end", a), ("start", b), ("end", b)]


def test_tts_does_not_evict_the_music_model_while_a_song_is_written():
    audio._state["music"] = object()
    audio._state["music_busy"] = True
    try:
        assert _run(audio._unload_model("music")) is False
        assert audio._state["music"] is not None
    finally:
        audio._state["music"] = None
        audio._state["music_busy"] = False


def test_no_room_on_the_gpu_means_the_cpu_model():
    cpu = _bundle(device="cpu")
    with (
        patch.dict(sys.modules, {"torch": _torch(cuda=True)}),
        patch.object(audio, "DEVICE", "cuda"),
        patch.object(audio, "_free_vram_mb", return_value=(87, 8188)),
        patch.object(audio, "_ensure_model", AsyncMock()) as gpu_load,
        patch.object(audio, "_ensure_music_cpu", AsyncMock(return_value=cpu)),
    ):
        audio._state["music"] = None
        bundle, device = _run(audio._music_bundle())
    assert device == "cpu" and bundle is cpu and gpu_load.call_count == 0


def test_song_requests_are_validated_before_queueing():
    client = TestClient(audio.app)
    assert client.post("/api/music/jobs", json={"prompt": ""}).status_code == 400
    too_long = client.post("/api/music/jobs", json={"prompt": "x", "duration_s": audio.MAX_SONG_SECONDS + 1})
    assert too_long.status_code == 400 and "duration_s" in too_long.json()["error"]
    bad = client.post("/api/music/jobs", json={"prompt": "x", "structure": "polka-rap"})
    assert bad.status_code == 400 and "unknown structure" in bad.json()["error"]
    assert audio._music_order == []


def test_an_unknown_job_is_404_and_a_queued_one_can_be_cancelled():
    client = TestClient(audio.app)
    assert client.get("/api/music/jobs/nope").status_code == 404
    audio._music_jobs["j1"] = {"id": "j1", "status": "queued", "request": {}, "progress": {}}
    audio._music_order.append("j1")
    assert client.delete("/api/music/jobs/j1").json()["status"] == "cancelled"
    assert audio._music_order == []


def test_a_full_queue_is_a_clear_503():
    client = TestClient(audio.app)
    audio._music_order.extend(f"x{i}" for i in range(audio.MAX_QUEUED_MUSIC_JOBS))
    resp = client.post("/api/music/jobs", json={"prompt": "x", "duration_s": 30})
    assert resp.status_code == 503 and "already waiting" in resp.json()["error"]


def _pulse_clip(bpm=122.0, seconds=23.4, rate=16000):
    x = np.zeros(int(seconds * rate), dtype=np.float32)
    beat = 60.0 * rate / bpm
    k = 0
    while k * beat + 2000 < x.size:
        i = round(k * beat + 2000)
        n = min(x.size - i, int(0.08 * rate))
        env = np.exp(-np.arange(n) / (0.015 * rate))
        x[i : i + n] += (1.0 if k % 4 == 0 else 0.6) * env * np.sin(2 * np.pi * 90 * np.arange(n) / rate)
        k += 1
    return x


def _run_clip(body, clip, rate=16000):
    def fake_generate(bundle, prompt, seconds, context, knobs):
        return clip, rate, int(seconds * 50)

    async def go():
        with patch.object(audio, "_music_bundle", AsyncMock(return_value=(_bundle(), "cuda"))), \
                patch.object(audio, "_generate_clip", side_effect=fake_generate), \
                patch.dict(sys.modules, {"torch": _torch()}):
            job = audio._enqueue_music(audio._parse_music_request(body, song=False))
            return await _wait_done(job["id"])

    return _run(go())


def test_a_looped_clip_comes_back_cut_to_whole_bars():
    job = _run_clip({"prompt": "game show", "duration_s": 24, "loop": True}, _pulse_clip())
    assert job["status"] == "done", job.get("error")
    meta = job["meta"]
    assert meta["loop"] is True and meta["bars"] >= 2 and abs(meta["bpm"] - 122) < 0.2
    bar_s = 4 * 60 / 122
    assert abs(meta["loop_s"] / bar_s - meta["bars"]) < 0.02
    assert meta["duration_s"] == pytest.approx(meta["loop_s"], abs=0.01)


def test_a_clip_without_loop_is_unchanged():
    clip = _pulse_clip()
    job = _run_clip({"prompt": "game show", "duration_s": 24}, clip)
    meta = job["meta"]
    assert "bars" not in meta and "loop" not in meta
    assert meta["duration_s"] == pytest.approx(clip.size / 16000, abs=0.01)


def test_a_looped_clip_without_a_beat_is_only_crossfaded():
    clip = (0.3 * np.sin(2 * np.pi * 440 * np.arange(16000 * 10) / 16000)).astype(np.float32)
    meta = _run_clip({"prompt": "drone", "duration_s": 10, "loop": True}, clip)["meta"]
    assert meta["loop"] is True and meta["bars"] is None and meta["bpm"] is None
    assert meta["loop_s"] == pytest.approx(10 - 0.5, abs=0.01)


def test_loop_must_be_a_boolean():
    client = TestClient(audio.app)
    bad = client.post("/api/music", json={"prompt": "x", "loop": "yes"})
    assert bad.status_code == 400 and "loop" in bad.json()["error"]
    assert audio._music_order == []


def _old_song(seconds=20):
    import base64

    return base64.b64encode(audio._wav_bytes(np.full(SR * seconds, 0.1, dtype=np.float32), SR)).decode()


@pytest.fixture
def desk(monkeypatch):
    monkeypatch.setattr(audio, "SONG_ENGINE_URL", "http://engine")
    monkeypatch.setattr("audio_edit.seconds_of_bytes", lambda sound: len(sound) // (2 * SR))
    return lambda **data: audio._parse_song_change({"source_b64": _old_song(), "prompt": "folk", **data})


def test_the_changes_of_a_song_reach_the_engine_in_its_words(desk):
    assert desk(change="style")["task_type"] == "cover-nofsq"
    part = desk(change="section", from_s=5, to_s=9, lyrics="[Verse]\nHome")
    assert (part["repainting_start"], part["repainting_end"], part["lyrics"]) == (5, 9, "[Verse]\nHome")
    more = desk(change="longer", seconds=30)
    assert (more["repainting_start"], more["repainting_end"], more["duration_s"]) == (20, 50, 50)
    front = desk(change="longer", seconds=5, at="start")
    assert (front["repainting_start"], front["repainting_end"]) == (-5, 0)
    assert desk(change="add", track="Strings")["track"] == "strings"
    assert desk(change="separate", track="Instruments", prompt="")["track"] == "instruments"


@pytest.mark.parametrize("wrong,why", [
    ({"change": "eat"}, "change must"), ({"change": "style", "prompt": ""}, "prompt is required"),
    ({"change": "section"}, "from_s is required"), ({"change": "section", "from_s": 5, "to_s": 90}, "within the song"),
    ({"change": "longer", "seconds": 500}, "seconds must"), ({"change": "add", "track": "spoons"}, "track must"),
    ({"change": "separate", "track": "vocals|drums"}, "track must"),
    ({"change": "separate", "track": "strings"}, "track must be one of vocals"), ({"change": "style", "closeness": 3}, "closeness"),
])
def test_a_wrong_change_is_refused_before_it_waits(desk, wrong, why):
    with pytest.raises(ValueError, match=why):
        desk(**wrong)


def test_a_change_is_asked_of_the_engine_without_a_length_and_is_kept_whole(desk, monkeypatch):
    asked = []

    class Answer:
        def __init__(self):
            self.headers = {"X-Song": ""}

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self):
            return audio._wav_bytes(np.full(SR * 3, 0.1, dtype=np.float32), SR)

    import json as _json
    import urllib.request

    monkeypatch.setattr(urllib.request, "urlopen", lambda call, timeout: asked.append(_json.loads(call.data)) or Answer())
    samples, rate, _details = audio._song_as_long_as_asked(desk(change="add", track="strings"))
    assert len(asked) == 1 and "duration" not in asked[0] and asked[0]["task_type"] == "lego"
    assert asked[0]["source_b64"] and len(samples) == 3 * rate, "a quiet or short result of a change is not composed again"


@pytest.mark.parametrize("loud", [0.02, 0.97])
def test_a_part_of_a_song_stays_as_loud_as_it_is_in_the_song(desk, monkeypatch, loud):
    import asyncio
    import base64
    import io
    import urllib.request
    import wave

    class Answer(io.BytesIO):
        headers: ClassVar[dict] = {"X-Song": base64.b64encode(b'{"engine": "demucs", "cards": ["one", "two"]}').decode()}

    sound = np.full(SR * 3, loud, dtype=np.float32)
    monkeypatch.setattr(urllib.request, "urlopen", lambda call, timeout: Answer(audio._wav_bytes(sound, SR, False)))
    job = {"request": desk(change="separate", track="vocals", prompt="")}
    asyncio.run(audio._run_music_job(job))
    assert job["meta"]["engine"] == "demucs" and job["meta"]["device"] == "one + two"
    with wave.open(io.BytesIO(base64.b64decode(job["audio_b64"])), "rb") as part:
        got = np.frombuffer(part.readframes(part.getnframes()), dtype="<i2")
    assert np.abs(got).max() / 32767 == pytest.approx(loud, abs=0.002)


@pytest.fixture
def scissors(monkeypatch, tmp_path):
    """The audio server's door for the proxy, with a stand-in for the program that takes songs apart."""
    import music_parts

    def program(text):
        (tmp_path / "parts.py").write_text("import sys, time\n" + text)
        monkeypatch.setattr(music_parts, "__file__", str(tmp_path / "parts.py"))
        return TestClient(audio.app)

    return program


def _part(client, track="vocals"):
    import base64

    return client.post("/song", json={"source_b64": base64.b64encode(b"a song").decode(), "track": track})


def test_the_proxy_gets_a_part_in_the_words_of_the_song_engine(scissors):
    import base64
    import json as _json

    answer = _part(scissors("open(sys.argv[3], 'wb').write(open(sys.argv[1], 'rb').read() + sys.argv[2].encode())\nprint('{\"cards\": [1]}')"))
    assert (answer.status_code, answer.content) == (200, b"a songvocals")
    assert _json.loads(base64.b64decode(answer.headers["X-Song"])) == {"cards": [1]}
    assert _part(scissors(""), "spoons").status_code == 400


def test_a_failed_part_says_why_and_the_next_one_works(scissors):
    client = scissors("sys.exit('no such song')")
    for _ in range(2):
        answer = _part(client)
        assert answer.status_code == 503 and "no such song" in answer.json()["detail"]


def test_taking_apart_can_be_stopped(scissors):
    import threading
    import time

    client = scissors("time.sleep(20)")
    assert client.delete("/song").json() == {"stopped": False}
    answers = []
    asking = threading.Thread(target=lambda: answers.append(_part(client)))
    started = time.monotonic()
    asking.start()
    while not client.delete("/song").json()["stopped"]:
        assert time.monotonic() - started < 10
        time.sleep(0.05)
    asking.join(10)
    assert answers[0].status_code == 503 and audio._state["parting"] is None


# --- chords and sheet music of a song ---


@pytest.fixture
def writer(monkeypatch, tmp_path, desk):
    """A song order for sheets, with stand-ins for the engine and for the program that writes the notes."""
    import asyncio
    import base64
    import io
    import urllib.request

    import music_sheets

    class Answer(io.BytesIO):
        headers: ClassVar[dict] = {"X-Song": base64.b64encode(b'{"engine": "demucs", "cards": ["one", "two"]}').decode()}

    def order(program, **data):
        import json as _json

        asked = []
        (tmp_path / "sheets.py").write_text("import json, os, sys\nfrom pathlib import Path\nhere = Path(sys.argv[1])\n" + program)
        monkeypatch.setattr(music_sheets, "__file__", str(tmp_path / "sheets.py"))
        monkeypatch.setattr("audio_edit.samples_of_bytes", lambda sound: (np.full((SR, 2), .1, dtype=np.float32), SR))
        monkeypatch.setattr(urllib.request, "urlopen", lambda call, timeout: asked.append(_json.loads(call.data)) or Answer(audio._wav_bytes(np.full(SR, .1, dtype=np.float32), SR, False)))
        job = {"id": "one", "status": "done", "request": desk(change="sheets", prompt="", **data)}
        asyncio.run(audio._run_music_job(job))
        return job, asked

    return order


def test_the_sheets_come_as_files_with_a_report(writer):
    import base64

    job, asked = writer(
        "order = json.loads((here / 'order.json').read_text())\nassert (here / 'song.wav').stat().st_size and (here / 'voice.wav').stat().st_size\n"
        "for name in ('song.musicxml', 'song.mid', 'song.chordpro', 'sheet.html', 'chords.html', 'song.json'):\n    (here / name).write_text(name + order['title'] + order['lyrics'])\n"
        "(here / 'report.json').write_text(json.dumps({'cards': os.environ['CUDA_VISIBLE_DEVICES']}))",
        title="Home", lyrics="[Verse]\nHome", bpm=82)
    assert [(one["task_type"], one["track"]) for one in asked] == [("separate", "vocals")], "the voice is taken out once, on every card"
    assert base64.b64decode(job["files"]["sheet.html"]) == b"sheet.htmlHome[Verse]\nHome" and len(job["files"]) == 6
    assert job["meta"]["report"] == {"cards": ""}, "writing notes holds no memory of a card"
    assert audio._music_job_view(job)["files"] == job["files"] and "files" not in audio._music_job_view(job, with_audio=False)


def test_a_song_without_chords_says_so(writer):
    with pytest.raises(RuntimeError, match="could not be written: no steady beat is heard"):
        writer("raise ValueError('no steady beat is heard in the song')")


@pytest.mark.parametrize("wrong", [{"bpm": 900}, {"bpm": "fast"}])
def test_sheets_refuse_an_impossible_tempo(desk, wrong):
    with pytest.raises(ValueError, match="bpm must"):
        desk(change="sheets", **wrong)


# --- a conversation as an order ---

TALK = {"speakers": {"Ann": {"how": "a warm woman"}, "Ben": {"ref_b64": "UklGRg==", "ref_text": "I am Ben."}},
        "lines": [{"speaker": "Ann", "text": "Hello."}, {"speaker": "Ben", "text": "(laugh) Hello."}]}


def _tone(hz, seconds=1.0):
    return np.sin(np.arange(int(24000 * seconds)) * hz * 2 * np.pi / 24000).astype(np.float32) * .3


@pytest.fixture
def speaking(monkeypatch):
    """Runs an order for a conversation with a pretend proxy; every take hums at its seed. (job, what the voices were asked)."""
    import asyncio
    import base64
    import io
    import json
    import urllib.request

    asked = []

    def run(talk, source="", away=0, listener=None):
        def proxy(call, timeout):
            asked.append(json.loads(call.data))
            assert call.full_url == "http://proxy/v1/audio/talk"
            if len(asked) <= away:
                raise OSError("the cards were needed")
            lines = [{"audio_b64": base64.b64encode(audio._wav_bytes(_tone(line["seed"]), 24000, False)).decode()} for line in asked[-1]["lines"]]
            voices = {name: base64.b64encode(audio._wav_bytes(_tone(50, 2), 24000, False)).decode() for name, voice in asked[-1]["speakers"].items() if not voice.get("ref_b64")}
            return io.BytesIO(json.dumps({"lines": lines, "voices": voices, "details": {"engine": "breeze-tts-2", "cards": ["one", "two"]}}).encode())

        async def chosen(order, said, voices):
            return listener(order, said, voices)

        monkeypatch.setattr(audio, "SONG_ENGINE_URL", "http://proxy")
        monkeypatch.setattr(audio, "SONG_ENGINE_AGAIN_S", 0)
        monkeypatch.setattr(urllib.request, "urlopen", proxy)
        if listener:
            monkeypatch.setattr(audio, "_best_takes", chosen)
        job = {"id": "t", "status": "running", "request": audio._parse_talk(talk, source)}
        asyncio.run(audio._run_music_job(job))
        return job

    run.asked = asked
    return run


def _best(take):
    return lambda order, said, voices: {"lines": {at: {"take": min(take, len(one) - 1), "takes": len(one), "words": 1, "heard": 1, "missing": []}
                                                  for at, one in enumerate(said) if one}, "warnings": []}


def _hum(job, line):
    """How high the sound is in the middle of a line of the finished recording."""
    import base64

    import audio_edit

    sound, rate = audio_edit.samples_of_bytes(base64.b64decode(job["audio_b64"]), 48000)
    when = job["meta"]["lines"][line]
    piece = sound[int((when["start_s"] + .2) * rate):int((when["end_s"] - .2) * rate)].mean(axis=1)
    return round(float(np.fft.rfftfreq(len(piece), 1 / rate)[np.abs(np.fft.rfft(piece * np.hanning(len(piece)))).argmax()]))


BEN = base64.b64encode(audio._wav_bytes(_tone(80, 2), 24000, False)).decode()
TALK_WITH_SEEDS = {**TALK, "speakers": {"Ann": {"how": "a warm woman", "seed": 200}, "Ben": {"ref_b64": BEN, "ref_text": "I am Ben.", "seed": 300}}}


def test_a_conversation_waits_in_the_same_queue_and_comes_as_one_sound(speaking):
    import base64

    job = speaking(TALK_WITH_SEEDS, away=1, listener=_best(0))
    assert len(speaking.asked) == 2 and speaking.asked[0] == speaking.asked[1], "asked again, it goes on where it was"
    assert speaking.asked[0]["speakers"]["Ben"] == {"ref_b64": BEN, "ref_text": "I am Ben."}
    assert job["meta"]["device"] == "one + two" and [one["speaker"] for one in job["meta"]["lines"]] == ["Ann", "Ben"]
    assert base64.b64decode(job["audio_b64"])[:4] == b"RIFF" and job["meta"]["duration_s"] == pytest.approx(2.32, abs=.1)
    assert job["meta"]["lufs"] == pytest.approx(audio.TALK_LUFS, abs=1)


def test_every_line_is_spoken_several_times_and_the_best_take_is_used(speaking):
    job = speaking({**TALK_WITH_SEEDS, "takes": 3}, listener=_best(1))
    assert [line["seed"] for line in speaking.asked[0]["lines"]] == [200, 301, 402, 300, 401, 502]
    assert [_hum(job, 0), _hum(job, 1)] == [pytest.approx(301, abs=3), pytest.approx(401, abs=3)]
    assert job["meta"]["lines"][0]["takes"] == 3 and job["meta"]["lines"][0]["heard"] == 1


def test_a_long_conversation_leaves_room_for_others_and_keeps_its_voices(speaking, monkeypatch):
    monkeypatch.setattr(audio, "TALK_PIECE_CHARS", 8)
    speaking({"speakers": {"Ann": {"how": "warm"}}, "lines": [{"speaker": "Ann", "text": "Hello."}, {"speaker": "Ann", "text": "Again."}]}, listener=_best(0))
    first, second = speaking.asked
    assert "ref_b64" not in first["speakers"]["Ann"] and second["speakers"]["Ann"]["ref_b64"], "the voice made for the first piece speaks the second"


def test_only_what_was_changed_is_spoken_again(speaking):
    first = speaking(TALK_WITH_SEEDS, listener=_best(0))
    speaking.asked.clear()
    lines, voices = first["meta"]["lines"], first["meta"]["voices"]
    again = speaking({"speakers": {name: {"how": "x", "kept": voices[name]} for name in ("Ann", "Ben")},
                      "lines": [{"speaker": "Ben", "text": "New words.", "seed": 440}, {"speaker": "Ann", "text": "Hello.", "kept": lines[0]["kept"]}]},
                     source=first["files"]["voices.flac"], listener=_best(0))
    assert [line["text"] for one in speaking.asked for line in one["lines"]] == ["New words."]
    assert [_hum(again, 0), _hum(again, 1)] == [pytest.approx(440, abs=3), pytest.approx(200, abs=3)]
    assert set(again["meta"]["voices"]) == {"Ann", "Ben"} and again["meta"]["lines"][1]["kept"], "it can be changed once more"
    speaking.asked.clear()
    third = speaking({"speakers": {"Ann": {"how": "x", "kept": again["meta"]["voices"]["Ann"]}}, "lines": [{"speaker": "Ann", "text": "Hello.", "kept": again["meta"]["lines"][1]["kept"]}]},
                     source=again["files"]["voices.flac"], listener=_best(0))
    assert not speaking.asked and _hum(third, 0) == pytest.approx(200, abs=3), "nothing new to say needs no card"


def test_a_recording_that_is_no_sound_is_told_before_anybody_speaks(speaking):
    with pytest.raises(RuntimeError, match="Ben: the recording"):
        speaking(TALK, listener=_best(0))
    assert not speaking.asked


def test_music_opens_a_show_and_stands_between_lines(speaking):
    import base64

    tune = base64.b64encode(audio._wav_bytes(_tone(600, 12), 24000, False)).decode()
    music = {"music": "song.wav", "from_s": 0, "to_s": 10}
    job = speaking({**TALK_WITH_SEEDS, "sounds": {"song.wav": tune}, "lines": [{**music, "under": True}, TALK["lines"][0], {**music, "to_s": 3}, TALK["lines"][1]]}, listener=_best(0))
    opening, ann, between, ben = job["meta"]["lines"]
    assert opening["music"] == "song.wav" and opening["end_s"] > ann["end_s"] > ann["start_s"] > 5, "it goes on softly under the first words"
    assert between["start_s"] > ann["end_s"] and ben["start_s"] >= between["end_s"]
    assert _hum(job, 1) == pytest.approx(200, abs=3) and _hum(job, 2) == pytest.approx(600, abs=3)


@pytest.mark.parametrize(("change", "says"), [
    ({"lines": [{"music": "a.wav"}, *TALK["lines"]]}, "did not come with the order"),
    ({"lines": [{"music": "a.wav", "from_s": 9, "to_s": 3}, *TALK["lines"]], "sounds": {"a.wav": "x"}}, "end after it begins"),
    ({"lines": [{**TALK["lines"][0], "kept": [0, 2]}]}, "source_b64"),
])
def test_a_conversation_with_something_missing_says_what(monkeypatch, change, says):
    monkeypatch.setattr(audio, "SONG_ENGINE_URL", "http://proxy")
    with pytest.raises(ValueError, match=says):
        audio._parse_talk({**TALK, **change})


@pytest.mark.parametrize("wrong", ["hello", {"speakers": {"Ann": {}}, "lines": TALK["lines"]}, {**TALK, "lines": []}, {**TALK, "speakers": {"Ann": "warm"}}])
def test_a_wrong_conversation_is_refused_before_it_waits(monkeypatch, wrong):
    monkeypatch.setattr(audio, "SONG_ENGINE_URL", "http://proxy")
    with pytest.raises(ValueError):
        audio._parse_talk(wrong)
