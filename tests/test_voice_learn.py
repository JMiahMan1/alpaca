"""Tests for POST /api/voices/learn: clip quality gates, profile build/refresh,
and the Breeze reference stored in meta.json.

The OpenVoice encoder is faked (the same stand-in `test_voice_clone_identity`
uses) because the converter model is not available offline; the audio work
uses synthetic WAV fixtures built from generated speech-like tones.
"""
from __future__ import annotations

import base64
import importlib.util
import sys
from pathlib import Path

# The worktree's own .venv carries numpy; make it importable when plain pytest
# runs without PYTHONPATH (as the supervisor does).
if importlib.util.find_spec("numpy") is None:
    _venv_sp = (
        Path(__file__).resolve().parents[1]
        / ".venv"
        / "lib"
        / f"python{sys.version_info.major}.{sys.version_info.minor}"
        / "site-packages"
    )
    if _venv_sp.is_dir():
        sys.path.insert(0, str(_venv_sp))

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import test_voice_clone_identity as base

import audio_server as audio
import voice_clone as vc

fastapi_testclient = pytest.importorskip("fastapi.testclient")
TestClient = fastapi_testclient.TestClient


# --------------------------------------------------------------------------- #
# Synthetic clip fixtures
# --------------------------------------------------------------------------- #


def _wav_clip(seconds, f0=180.0, seed=0, cid="c1", text=None, **overrides):
    """A learn_profile clip: raw WAV bytes under "audio"."""
    speech = base._speech(seconds, f0, seed=seed)
    clip = {"id": cid, "audio": base._raw(speech),
            "transcript": text if text is not None else f"words of {cid}",
            "duration_s": float(seconds), "source": "talk"}
    clip.update(overrides)
    return clip


def _wav_clip_json(seconds, f0=180.0, seed=0, cid="c1", **overrides):
    """The same clip as the endpoint receives it: base64 audio, wav mime."""
    clip = _wav_clip(seconds, f0=f0, seed=seed, cid=cid)
    out = {"id": cid, "audio_b64": base64.b64encode(clip["audio"]).decode(),
           "mime": "audio/wav", "transcript": clip["transcript"],
           "duration_s": clip["duration_s"]}
    out.update(overrides)
    return out


def _silent_clip(cid="s1", seconds=4.0):
    n = int(seconds * vc.SR)
    return {"id": cid, "audio": base._raw(np.zeros(n, dtype=np.float32)),
            "transcript": "quiet clip", "duration_s": float(seconds)}


def _noisy_clip(cid="n1", seconds=4.0):
    """Speech on top of a loud noise floor: passes the speech gates, fails SNR."""
    rng = np.random.default_rng(11)
    n = int(seconds * vc.SR)
    arr = base._speech(seconds, 180.0, seed=3) + 0.05 * rng.standard_normal(n)
    return {"id": cid, "audio": base._raw(np.clip(arr, -1, 1).astype(np.float32)),
            "transcript": "noisy speech", "duration_s": float(seconds)}


def _clipped_clip(cid="cl1", seconds=4.0):
    speech = base._speech(seconds, 180.0, seed=2)
    arr = np.clip(speech * 8.0, -1.0, 1.0).astype(np.float32)
    return {"id": cid, "audio": base._raw(arr), "transcript": "clipped", "duration_s": float(seconds)}


def _ratio_clip(cid="r1", seconds=6.0, speech_s=2.0):
    n = int(seconds * vc.SR)
    arr = np.zeros(n, dtype=np.float32)
    arr[: int(speech_s * vc.SR)] = base._speech(speech_s, 180.0, seed=5)
    return {"id": cid, "audio": base._raw(arr), "transcript": "mostly silent", "duration_s": float(seconds)}


def _good_clips(count=4, seconds=8.0):
    return [_wav_clip(seconds, f0=180.0 + 10 * i, seed=i, cid=f"c{i}") for i in range(count)]


@pytest.fixture
def learn_env(monkeypatch, tmp_path):
    """Voice storage in a temp dir, plus the fake encoder/torch the profile
    build needs (the OpenVoice converter model is not available offline)."""
    d = tmp_path / "voices"
    d.mkdir()
    monkeypatch.setattr(vc, "VOICES_DIR", str(d))
    fake = base._FakeTorch()
    monkeypatch.setitem(sys.modules, "torch", fake)
    monkeypatch.setattr(vc, "_converter", lambda: base._FakeConv())
    monkeypatch.setattr(vc, "_spec", lambda conv, audio_22k: base._T(np.asarray(audio_22k).reshape(1, 1, -1)))
    return d


@pytest.fixture
def client():
    return TestClient(audio.app)


# --------------------------------------------------------------------------- #
# Clip quality gates
# --------------------------------------------------------------------------- #


def test_inspect_rejects_non_wav():
    info = vc.inspect_learn_clip({"id": "x", "audio": b"not a wav", "transcript": "hi"})
    assert not info["ok"]
    assert "WAV" in info["reason"]


def test_inspect_rejects_missing_transcript():
    clip = _wav_clip(2.0, cid="x")
    clip["transcript"] = "   "
    info = vc.inspect_learn_clip(clip)
    assert not info["ok"]
    assert info["reason"] == "missing or empty transcript"


def test_inspect_rejects_short_clip():
    info = vc.inspect_learn_clip(_silent_clip(cid="short", seconds=0.5))
    assert not info["ok"]
    assert "too short" in info["reason"]


def test_inspect_rejects_silent_clip():
    info = vc.inspect_learn_clip(_silent_clip())
    assert not info["ok"]
    assert "silent" in info["reason"]


def test_inspect_rejects_low_speech_ratio():
    info = vc.inspect_learn_clip(_ratio_clip())
    assert not info["ok"]
    assert "speech ratio" in info["reason"]


def test_inspect_rejects_clipping():
    info = vc.inspect_learn_clip(_clipped_clip())
    assert not info["ok"]
    assert "clipping" in info["reason"]


def test_inspect_rejects_low_snr():
    info = vc.inspect_learn_clip(_noisy_clip())
    assert not info["ok"]
    assert "SNR" in info["reason"]


def test_inspect_accepts_a_good_clip():
    info = vc.inspect_learn_clip(_wav_clip(2.0, cid="ok"))
    assert info["ok"]
    assert info["id"] == "ok"
    assert info["transcript"] == "words of ok"
    assert info["duration_s"] >= 1.0
    assert info["report"]["speech_s"] > 0


# --------------------------------------------------------------------------- #
# learn_profile: skipping, duplicates, insufficient speech
# --------------------------------------------------------------------------- #


def test_learn_profile_skips_unusable_clips():
    clips = [*_good_clips(1), _silent_clip(cid="s"), _noisy_clip(cid="t"), {"id": "z", "audio": b"nope", "transcript": "x"}]
    result = vc.learn_profile(None, None, clips)
    assert result["ready_for_clone"] is False
    assert result["usable_s"] < 30.0
    reasons = {r["id"]: r["reason"] for r in result["clips_rejected"]}
    assert "s" in reasons and "t" in reasons and "z" in reasons


def test_learn_profile_not_enough_speech_creates_nothing(learn_env):
    result = vc.learn_profile(None, None, [_wav_clip(8.0, cid="only")])
    assert result["ready_for_clone"] is False
    assert result["profile_id"] is None
    assert result["clips_used"] == []
    assert any("30" in w for w in result["warnings"])
    assert list(learn_env.iterdir()) == []


def test_learn_profile_rejects_duplicate_clips(learn_env):
    clips = _good_clips(4)
    dup = dict(clips[0])
    dup["id"] = "copy"
    result = vc.learn_profile(None, None, [*clips, dup])
    assert result["ready_for_clone"] is True
    dup_rejects = [r for r in result["clips_rejected"] if r["id"] == "copy"]
    assert dup_rejects and dup_rejects[0]["reason"] == "duplicate clip"


def test_learn_profile_duplicate_id_rejected(learn_env):
    clips = _good_clips(4)
    copy = dict(clips[1])
    copy["transcript"] = "another words"
    result = vc.learn_profile(None, None, [*clips, copy])
    assert result["ready_for_clone"] is True
    dup_ids = [r for r in result["clips_rejected"] if r["id"] == "c1"]
    assert dup_ids and dup_ids[0]["reason"] == "duplicate clip id"


# --------------------------------------------------------------------------- #
# learn_profile: building and refreshing a profile
# --------------------------------------------------------------------------- #


def test_learn_profile_creates_profile(learn_env):
    result = vc.learn_profile(None, None, _good_clips())
    assert result["ready_for_clone"] is True
    pid = result["profile_id"]
    assert pid
    assert result["usable_s"] >= 30.0
    assert result["clips_used"] == ["c0", "c1", "c2", "c3"]
    assert result["clips_rejected"] == []
    profiles = vc.list_profiles()
    assert [p["id"] for p in profiles] == [pid]
    meta = vc.get_profile(pid)
    assert meta["engine"] == "openvoice-v2"
    assert meta["ref_text"] == "words of c0"
    assert meta["ref_b64"]
    import base64 as b64mod

    ref = b64mod.b64decode(meta["ref_b64"])
    assert ref[:4] == b"RIFF"
    assert meta["take_count"] == 4
    d = learn_env / pid
    assert (d / "recordings" / "01.wav").is_file()
    assert (d / "se.pt").is_file() or (d / "se.pt.npy").is_file()
    # the reference summary does not dump the audio or the transcript
    assert "words of c0" not in str(result["reference"])
    assert "RIFF" not in str(result["reference"])


def test_learn_profile_update_preserves_identity(learn_env):
    first = vc.learn_profile(None, None, _good_clips())
    pid = first["profile_id"]
    old = vc.get_profile(pid)
    second = vc.learn_profile(pid, None, [_wav_clip(8.0, f0=300.0 + 10 * i, seed=42 + i, cid=f"n{i}") for i in range(4)])
    assert second["profile_id"] == pid
    new = vc.get_profile(pid)
    assert new["name"] == old["name"]
    assert new["created"] == old["created"]
    assert new["ref_text"] == "words of n0"
    assert [r["prompt_id"] for r in new["recordings"]] == [f"n{i}" for i in range(4)]


def test_learn_profile_unknown_profile_id(learn_env):
    with pytest.raises(KeyError):
        vc.learn_profile("missing-abc", None, _good_clips())


# --------------------------------------------------------------------------- #
# Endpoint validation
# --------------------------------------------------------------------------- #


def test_learn_requires_consent(client):
    r = client.post("/api/voices/learn", json={"clips": [_wav_clip_json(2.0)]})
    assert r.status_code == 400


def test_learn_requires_clips(client):
    r = client.post("/api/voices/learn", json={"consent": True})
    assert r.status_code == 400


def test_learn_rejects_empty_clips(client):
    r = client.post("/api/voices/learn", json={"consent": True, "clips": []})
    assert r.status_code == 400


def test_learn_rejects_too_many_clips(client):
    clips = [{"id": f"c{i}"} for i in range(21)]
    r = client.post("/api/voices/learn", json={"consent": True, "clips": clips})
    assert r.status_code == 400
    assert "20" in r.json()["error"]


def test_learn_rejects_bad_mime(client):
    r = client.post("/api/voices/learn", json={"consent": True,
                                               "clips": [{"audio_b64": "AAAA", "mime": "audio/mp3", "transcript": "x"}]})
    assert r.status_code == 400


def test_learn_rejects_missing_audio_b64(client):
    r = client.post("/api/voices/learn", json={"consent": True, "clips": [{"transcript": "x"}]})
    assert r.status_code == 400


def test_learn_rejects_invalid_base64(client):
    r = client.post("/api/voices/learn", json={"consent": True,
                                               "clips": [{"audio_b64": "!!", "transcript": "x"}]})
    assert r.status_code == 400


def test_learn_rejects_bad_duration_s(client):
    r = client.post("/api/voices/learn", json={"consent": True,
                                               "clips": [{"audio_b64": "AAAA", "duration_s": "x", "transcript": "t"}]})
    assert r.status_code == 400


def test_learn_rejects_declared_total_over_budget(client):
    r = client.post("/api/voices/learn", json={"consent": True,
                                               "clips": [{"audio_b64": "AAAA", "duration_s": 61, "transcript": "t"},
                                                         {"audio_b64": "AAAA", "duration_s": 61, "transcript": "t"}]})
    assert r.status_code == 400


def test_learn_unknown_profile_id_is_404(client):
    r = client.post("/api/voices/learn", json={"consent": True, "profile_id": "missing-abc", "clips": [_wav_clip_json(8.0, cid=f"c{i}", seed=i) for i in range(4)]})
    assert r.status_code == 404


def test_learn_creates_profile_end_to_end(client, learn_env):
    r = client.post("/api/voices/learn", json={"consent": True, "clips": [_wav_clip_json(8.0, cid=f"c{i}", seed=i) for i in range(4)]})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["ready_for_clone"] is True
    pid = body["profile_id"]
    listing = client.get("/api/voices").json()
    assert any(p["id"] == pid for p in listing["voices"])


def test_learn_profile_is_usable_by_api_tts_clone(client, learn_env):
    """A profile built from learned clips must re-timbres through the existing
    /api/tts clone path: get_profile and target_se read the real profile dir
    (meta.json and se.pt written by the learn build); only the synthesis side
    (Kokoro pipeline, source embedding, converter, pitch) is faked."""
    from unittest.mock import AsyncMock, Mock, patch

    import test_audio_server_unit as unit

    r = client.post("/api/voices/learn", json={"consent": True, "clips": [_wav_clip_json(8.0, cid=f"c{i}", seed=i) for i in range(4)]})
    assert r.status_code == 200, r.text
    pid = r.json()["profile_id"]

    with (
        patch.object(audio, "_ensure_model", AsyncMock(return_value=unit._pipe(seconds=0.3))),
        patch.object(audio.voice_clone, "converted_voice_f0", lambda *a, **k: {}),
        patch.object(audio.voice_clone, "source_se", Mock(return_value=object())),
        patch.object(audio.voice_clone, "convert", Mock(side_effect=lambda a, *rest: a)),
        patch.object(audio.voice_clone, "correct_pitch", Mock(side_effect=lambda a, s, t: (a, {"corrected": False}))),
        patch.object(audio.voice_clone, "clone_similarity", Mock(return_value=None)),
    ):
        resp = client.post("/api/tts", json={"text": "One. Two.", "clone": pid, "sentence_pause_s": 0.0})
    assert resp.status_code == 200, resp.text
    clone_meta = resp.json()["meta"]["clone"]
    assert clone_meta["id"] == pid
    assert clone_meta["tau"] == audio.voice_clone.DEFAULT_TAU

    # The Breeze TTS 2 reference rides along in the voice listing, so a /talk
    # caller can pass the learned profile's reference audio and exact words on.
    entry = next(p for p in client.get("/api/voices").json()["voices"] if p["id"] == pid)
    assert entry["ref_b64"] and entry["ref_text"]


# --------------------------------------------------------------------------- #
# Privacy and atomicity
# --------------------------------------------------------------------------- #


def test_learn_does_not_log_clip_content(learn_env, caplog):
    import logging

    clips = _good_clips(4)
    clips[0]["transcript"] = "SECRET TRANSCRIPT TEXT"
    with caplog.at_level(logging.INFO, logger="voice_clone"):
        vc.learn_profile(None, None, clips)
    assert "SECRET TRANSCRIPT TEXT" not in caplog.text
    leaked = base64.b64encode(clips[0]["audio"]).decode()
    assert leaked[:40] not in caplog.text


def test_learn_failure_leaves_no_profile(learn_env, monkeypatch):
    def boom(audio):
        raise RuntimeError("disk full")

    monkeypatch.setattr(vc, "_wav_bytes", boom)
    with pytest.raises(RuntimeError):
        vc.learn_profile(None, None, _good_clips())
    assert list(learn_env.iterdir()) == []


def test_learn_profile_is_deletable_via_the_endpoint(client, learn_env):
    clips = [_wav_clip_json(8.0, cid=f"c{i}", seed=i) for i in range(4)]
    r = client.post("/api/voices/learn", json={"consent": True, "clips": clips})
    assert r.status_code == 200, r.text
    pid = r.json()["profile_id"]
    assert (learn_env / pid).is_dir()
    r = client.delete(f"/api/voices/{pid}")
    assert r.status_code == 200
    assert not (learn_env / pid).exists()
