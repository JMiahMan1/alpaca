"""Tests for the web layer's /api/audio/* bridge to the audio-server.

Every one of these routes is a thin forwarder: request -> audio-server -> response,
with the upstream status code and JSON body handed straight back. The behaviour
worth pinning is therefore not "does it return JSON" but:

  * the exact upstream path and HTTP verb each route chooses,
  * the timeout each route allows (a cold Kokoro load is minutes, an unload is not),
  * that an upstream status code is *propagated* rather than collapsed to 200,
  * and that a dead audio-server is reported as 502 instead of a stack trace.

The whole Audio Studio feature group (7 routes) had zero coverage before this file.
"""

import base64
import json
import shutil
import subprocess
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import Mock, patch

import httpx
import pytest

from web.app import app

ROOT = Path(__file__).resolve().parents[1]
HTML = (ROOT / "web" / "templates" / "index.html").read_text(encoding="utf-8")
JS = (ROOT / "web" / "static" / "js" / "dashboard.js").read_text(encoding="utf-8")


@pytest.fixture
def client():
    app.config["TESTING"] = True
    with app.test_client() as test_client:
        yield test_client


class _Rec:
    """What the route handed to httpx.Client: the timeout it asked for."""

    def __init__(self):
        self.timeout = None


class _Ctx:
    def __init__(self, http):
        self._http = http

    def __enter__(self):
        return self._http

    def __exit__(self, *exc):
        return False


def _upstream(payload, status_code=200):
    """A mock client whose every verb returns `payload` with `status_code`."""
    resp = Mock()
    resp.status_code = status_code
    resp.json.return_value = payload
    http = Mock()
    for verb in ("get", "post", "patch", "delete", "put"):
        getattr(http, verb).return_value = resp
    return http


def _song_upstream(wav=b"RIFFxxxx", headers=None, status_code=200, payload=None):
    """A mock client for /api/audio/song: the song engine answers with WAV bytes,
    not JSON, so the response also carries .content and .headers (X-Song, Content-Type)."""
    resp = Mock()
    resp.status_code = status_code
    resp.content = wav
    resp.headers = headers if headers is not None else {}
    resp.json.return_value = payload if payload is not None else {}
    http = Mock()
    for verb in ("get", "post", "patch", "delete", "put"):
        getattr(http, verb).return_value = resp
    return http


def _dead(side_effect):
    """A mock client whose every verb raises, simulating an unreachable service."""
    http = Mock()
    for verb in ("get", "post", "patch", "delete", "put"):
        getattr(http, verb).side_effect = side_effect
    return http


@contextmanager
def _patched(http):
    """Patch httpx.Client so `with httpx.Client(timeout=...) as c` yields `http`."""
    rec = _Rec()

    def _ctor(*args, **kwargs):
        rec.timeout = kwargs.get("timeout", args[0] if args else None)
        return _Ctx(http)

    with patch("web.app.httpx.Client", side_effect=_ctor):
        yield rec


# --- GET /api/audio/status ----------------------------------------------------


def test_audio_status_forwards_health_and_passes_status_through(client):
    payload = {"status": "ok", "tts": {"loaded": True}, "vram_free_mb": 512}
    http = _upstream(payload)
    with _patched(http), patch("web.app._find_proxy_url", return_value=None):
        res = client.get("/api/audio/status")

    assert res.status_code == 200
    body = res.get_json()
    # The audio-server's own body survives untouched: Kokoro under tts,
    # MusicGen under music, the VRAM figures at the top level.
    assert body["status"] == "ok"
    assert body["tts"] == {"loaded": True}
    assert body["vram_free_mb"] == 512
    # Health is a GET, and it must not be addressed to the proxy.
    assert http.get.call_args.args[0] == "http://audio-server:8082/health"


# --- GET /api/audio/status: Breeze TTS 2 and ACE-Step availability ------------


def test_audio_status_reports_breeze_online_when_health_and_proxy_are_up(client):
    """Breeze is online only when the health body is real AND a proxy fronts /v1/audio/talk."""
    payload = {"status": "ok", "tts": {"loaded": False}, "music": {"sings": True}}
    with _patched(_upstream(payload)), patch("web.app._find_proxy_url", return_value="http://proxy:11434"):
        res = client.get("/api/audio/status")

    breeze = res.get_json()["breeze"]
    assert breeze["online"] is True
    assert breeze["engine"] == "breeze-tts-2"
    assert breeze["via"] == "http://proxy:11434/v1/audio/talk"
    assert breeze["max_lines"] == 200
    assert breeze["max_chars"] == 900
    assert breeze["reason"] is None


def test_audio_status_breeze_offline_when_no_proxy_is_reachable(client):
    payload = {"status": "ok"}
    with _patched(_upstream(payload)), patch("web.app._find_proxy_url", return_value=None):
        res = client.get("/api/audio/status")

    breeze = res.get_json()["breeze"]
    assert breeze["online"] is False
    assert breeze["via"] is None
    assert "proxy" in breeze["reason"]


def test_audio_status_breeze_offline_when_health_is_not_ok(client):
    """A 200 from something that is not the audio-server health body is not health."""
    payload = {"status": "starting"}
    with _patched(_upstream(payload)), patch("web.app._find_proxy_url", return_value="http://proxy:11434"):
        res = client.get("/api/audio/status")

    assert res.get_json()["breeze"]["online"] is False


def test_audio_status_keeps_the_song_engine_flag_for_ace_step(client):
    """ACE-Step availability is the audio-server's own music.sings, passed through."""
    payload = {"status": "ok", "music": {"sings": True, "max_song_s": 240}}
    with _patched(_upstream(payload)), patch("web.app._find_proxy_url", return_value=None):
        res = client.get("/api/audio/status")

    music = res.get_json()["music"]
    assert music["sings"] is True
    assert music["max_song_s"] == 240


def test_audio_status_uses_a_short_timeout(client):
    """Status is polled by the dashboard, so it must not hang the UI."""
    http = _upstream({"status": "ok"})
    # The proxy probe is a separate concern (its own tests cover it); here only
    # the health call's timeout is under test.
    with _patched(http) as rec, patch("web.app._find_proxy_url", return_value=None):
        client.get("/api/audio/status")

    assert rec.timeout == 2.0


def test_audio_status_propagates_a_bad_upstream_status(client):
    """A 503 from a still-booting audio-server must reach the dashboard as 503."""
    http = _upstream({"status": "starting"}, status_code=503)
    with _patched(http):
        res = client.get("/api/audio/status")

    assert res.status_code == 503
    assert res.get_json()["status"] == "starting"


def test_audio_status_reports_offline_when_unreachable(client):
    with _patched(_dead(OSError("no route to host"))):
        res = client.get("/api/audio/status")

    # The Audio Studio renders this as "offline", so the payload must say so.
    assert res.status_code == 200
    body = res.get_json()
    assert body["status"] == "offline"
    assert "no route to host" in body["error"]


# --- POST /api/audio/tts ------------------------------------------------------


def test_audio_tts_forwards_body_and_metadata(client):
    payload = {"audio_b64": "UklGRg==", "meta": {"duration_s": 2.4, "voice": "af_heart"}}
    http = _upstream(payload)
    with _patched(http):
        res = client.post("/api/audio/tts", json={"text": "hello", "voice": "af_heart"})

    assert res.status_code == 200
    assert res.get_json()["meta"]["duration_s"] == 2.4
    assert http.post.call_args.args[0] == "http://audio-server:8082/api/tts"
    assert http.post.call_args.kwargs["json"] == {"text": "hello", "voice": "af_heart"}


def test_audio_tts_allows_a_cold_model_load(client):
    """The first Kokoro synthesis loads the model; 600s is the deliberate budget."""
    http = _upstream({"audio_b64": "x"})
    with _patched(http) as rec:
        client.post("/api/audio/tts", json={"text": "hi"})

    assert rec.timeout == 600.0


def test_audio_tts_propagates_the_text_cap_400(client):
    """audio-server rejects >MAX_TTS_CHARS with 400; the dashboard must not launder it."""
    http = _upstream({"error": "text exceeds 4000 chars"}, status_code=400)
    with _patched(http):
        res = client.post("/api/audio/tts", json={"text": "x" * 5000})

    assert res.status_code == 400
    assert "4000" in res.get_json()["error"]


def test_audio_tts_tolerates_an_empty_json_body(client):
    """A frontend bug that posts `{}` should reach the audio-server's own validation
    (400 "text is required"), not blow up in the bridge. A bodyless POST is a 415 from
    Flask itself, which is the convention the other 33 `get_json() or {}` routes share."""
    http = _upstream({"error": "text is required"}, status_code=400)
    with _patched(http):
        res = client.post("/api/audio/tts", json={})

    assert res.status_code == 400
    assert http.post.call_args.kwargs["json"] == {}


def test_audio_tts_rejects_a_bodyless_post_rather_than_crashing(client):
    """`request.get_json()` raises on a bodyless POST; the route must not 500."""
    http = _upstream({})
    with _patched(http):
        res = client.post("/api/audio/tts")

    assert res.status_code == 415


def test_audio_tts_reports_502_when_unreachable(client):
    with _patched(_dead(OSError("audio-server down"))):
        res = client.post("/api/audio/tts", json={"text": "hi"})

    assert res.status_code == 502
    assert "audio-server down" in res.get_json()["error"]


# --- POST /api/audio/music ----------------------------------------------------


def test_audio_music_forwards_to_the_music_endpoint(client):
    payload = {"audio_b64": "UklGRg==", "meta": {"duration_s": 8.0}}
    http = _upstream(payload)
    with _patched(http):
        res = client.post("/api/audio/music", json={"prompt": "lo-fi beat", "duration_s": 8})

    assert res.status_code == 200
    assert http.post.call_args.args[0] == "http://audio-server:8082/api/music"
    assert http.post.call_args.kwargs["json"]["duration_s"] == 8


def test_audio_music_allows_the_generous_generation_budget(client):
    http = _upstream({"audio_b64": "x"})
    with _patched(http) as rec:
        client.post("/api/audio/music", json={"prompt": "x"})

    assert rec.timeout == 900.0


def test_audio_music_propagates_the_30_second_ceiling(client):
    """MusicGen cannot exceed 30s; the 400 naming that must survive the hop."""
    http = _upstream({"error": "duration_s must be between 2 and 30"}, status_code=400)
    with _patched(http):
        res = client.post("/api/audio/music", json={"prompt": "x", "duration_s": 120})

    assert res.status_code == 400
    assert "30" in res.get_json()["error"]


def test_audio_music_reports_502_when_unreachable(client):
    with _patched(_dead(OSError("nope"))):
        res = client.post("/api/audio/music", json={"prompt": "x"})

    assert res.status_code == 502


# --- POST /api/audio/unload ---------------------------------------------------


def test_audio_unload_posts_with_no_body(client):
    http = _upstream({"status": "unloaded"})
    with _patched(http) as rec:
        res = client.post("/api/audio/unload")

    assert res.status_code == 200
    assert http.post.call_args.args[0] == "http://audio-server:8082/api/unload"
    # Freeing VRAM is quick; it must not hold a 600s socket open.
    assert rec.timeout == 30.0


def test_audio_unload_reports_502_when_unreachable(client):
    with _patched(_dead(OSError("nope"))):
        res = client.post("/api/audio/unload")

    assert res.status_code == 502


# --- GET /api/audio/voices/prompts ---------------------------------------------


def test_audio_voice_prompts_forwards_the_read_aloud_scripts(client):
    payload = {"prompts": [{"id": "1", "title": "Rainbow Passage", "min_s": 20}], "min_total_speech_s": 30.0}
    http = _upstream(payload)
    with _patched(http):
        res = client.get("/api/audio/voices/prompts")

    assert res.status_code == 200
    assert res.get_json()["prompts"][0]["id"] == "1"
    assert http.get.call_args.args[0] == "http://audio-server:8082/api/voices/prompts"


def test_audio_voice_prompts_reports_502_when_unreachable(client):
    with _patched(_dead(OSError("nope"))):
        res = client.get("/api/audio/voices/prompts")

    assert res.status_code == 502


# --- GET|POST /api/audio/voices -----------------------------------------------


def test_audio_voices_get_lists_profiles(client):
    payload = {"voices": [{"id": "ada-a1b2c3", "name": "Ada"}]}
    http = _upstream(payload)
    with _patched(http):
        res = client.get("/api/audio/voices")

    assert res.status_code == 200
    assert res.get_json()["voices"][0]["name"] == "Ada"
    assert http.get.call_args.args[0] == "http://audio-server:8082/api/voices"


def test_audio_voices_post_enrols_and_keeps_the_consent_gate_visible(client):
    """Enrolment requires explicit consent; the 400 must not be swallowed."""
    body = {"name": "Ada", "consent": False, "recordings": []}
    http = _upstream({"error": "consent is required"}, status_code=400)
    with _patched(http):
        res = client.post("/api/audio/voices", json=body)

    assert res.status_code == 400
    assert res.get_json()["error"] == "consent is required"
    # The whole body, including the consent flag, must reach the audio-server.
    assert http.post.call_args.kwargs["json"] == body


def test_audio_voices_post_returns_the_quality_report(client):
    payload = {"voice": {"id": "ada-a1b2c3", "speech_s": 96.0, "warnings": []}}
    http = _upstream(payload, status_code=200)
    with _patched(http) as rec:
        res = client.post("/api/audio/voices", json={"name": "Ada", "consent": True, "recordings": [{}]})

    assert res.status_code == 200
    assert res.get_json()["voice"]["speech_s"] == 96.0
    # Enrolment loads the converter, so it gets the long timeout.
    assert rec.timeout == 600.0


def test_audio_voices_reports_502_when_unreachable(client):
    with _patched(_dead(OSError("nope"))):
        res = client.get("/api/audio/voices")

    assert res.status_code == 502


# --- PATCH|DELETE /api/audio/voices/<pid> --------------------------------------


def test_audio_voice_rename_uses_patch_and_path_interpolates_pid(client):
    http = _upstream({"voice": {"id": "ada-a1b2c3", "name": "Ada L."}})
    with _patched(http):
        res = client.patch("/api/audio/voices/ada-a1b2c3", json={"name": "Ada L."})

    assert res.status_code == 200
    assert http.patch.call_args.args[0] == "http://audio-server:8082/api/voices/ada-a1b2c3"
    assert http.patch.call_args.kwargs["json"] == {"name": "Ada L."}


def test_audio_voice_delete_uses_delete_and_sends_no_body(client):
    http = _upstream({"deleted": "ada-a1b2c3"})
    with _patched(http):
        res = client.delete("/api/audio/voices/ada-a1b2c3")

    assert res.status_code == 200
    assert http.delete.call_args.args[0] == "http://audio-server:8082/api/voices/ada-a1b2c3"
    assert "json" not in http.delete.call_args.kwargs


def test_audio_voice_rename_propagates_duplicate_name_conflict(client):
    http = _upstream({"error": "name already in use"}, status_code=409)
    with _patched(http):
        res = client.patch("/api/audio/voices/ada-a1b2c3", json={"name": "Grace"})

    assert res.status_code == 409


def test_audio_voice_delete_propagates_unknown_voice(client):
    http = _upstream({"error": "unknown voice"}, status_code=404)
    with _patched(http):
        res = client.delete("/api/audio/voices/nope")

    assert res.status_code == 404


def test_audio_voice_item_reports_502_when_unreachable(client):
    with _patched(_dead(OSError("nope"))):
        res = client.patch("/api/audio/voices/ada-a1b2c3", json={"name": "x"})

    assert res.status_code == 502


# --- POST /api/audio/talk (Breeze TTS 2 through the proxy) ---------------------


def _talk_response(lines=None, details=None):
    return {
        "lines": lines if lines is not None else [{"audio_b64": "UklGRg=="}],
        "voices": {},
        "details": details if details is not None else {"engine": "breeze-tts-2", "took_s": 3.2},
    }


def test_audio_talk_single_line_targets_the_proxy_with_an_order(client):
    http = _upstream(_talk_response())
    with _patched(http) as rec, patch("web.app._find_proxy_url", return_value="http://proxy:11434"):
        res = client.post(
            "/api/audio/talk",
            json={"text": "Good morning.", "how": "A warm woman in her thirties"},
        )

    assert res.status_code == 200
    assert http.post.call_args.args[0] == "http://proxy:11434/v1/audio/talk"
    assert http.post.call_args.kwargs["json"] == {
        "speakers": {"Narrator": {"how": "A warm woman in her thirties"}},
        "lines": [{"speaker": "Narrator", "text": "Good morning."}],
    }
    # A spoken line can take minutes on a cold engine; the budget matches the proxy's own.
    assert rec.timeout == 1800.0


def test_audio_talk_single_line_returns_the_player_shape(client):
    http = _upstream(_talk_response(details={"engine": "breeze-tts-2", "took_s": 4.0, "cards": ["cuda:0", "cuda:1"]}))
    with _patched(http), patch("web.app._find_proxy_url", return_value="http://proxy:11434"):
        res = client.post("/api/audio/talk", json={"text": "hi", "how": "a calm man", "speaker": "Ada"})

    body = res.get_json()
    assert body["audio_b64"] == "UklGRg=="
    assert body["mime"] == "audio/wav"
    assert body["meta"]["engine"] == "breeze-tts-2"
    assert body["meta"]["speaker"] == "Ada"
    assert body["meta"]["lines"] == 1
    assert body["meta"]["took_s"] == 4.0


def test_audio_talk_accepts_a_saved_voice_reference(client):
    http = _upstream(_talk_response())
    with _patched(http), patch("web.app._find_proxy_url", return_value="http://proxy:11434"):
        res = client.post(
            "/api/audio/talk",
            json={"text": "hi", "ref_b64": "UklGRg==", "ref_text": "the exact words"},
        )

    assert res.status_code == 200
    assert http.post.call_args.kwargs["json"]["speakers"]["Narrator"] == {
        "ref_b64": "UklGRg==",
        "ref_text": "the exact words",
    }


def test_audio_talk_resolves_a_profile_id_against_the_saved_voices(client):
    http = _upstream(_talk_response())
    saved = {"ada-a1b2c3": {"ref_b64": "REFB64", "ref_text": "her words"}}
    with (
        _patched(http),
        patch("web.app._find_proxy_url", return_value="http://proxy:11434"),
        patch("web.app._podcast_saved_refs_by_id", return_value=saved),
    ):
        res = client.post("/api/audio/talk", json={"text": "hi", "profile_id": "ada-a1b2c3"})

    assert res.status_code == 200
    assert http.post.call_args.kwargs["json"]["speakers"]["Narrator"] == saved["ada-a1b2c3"]


def test_audio_talk_rejects_an_unknown_profile_id(client):
    http = _upstream(_talk_response())
    with _patched(http), patch("web.app._find_proxy_url", return_value="http://proxy:11434"), patch(
        "web.app._podcast_saved_refs_by_id", return_value={}
    ):
        res = client.post("/api/audio/talk", json={"text": "hi", "profile_id": "nope"})

    assert res.status_code == 400
    assert "nope" in res.get_json()["error"]
    http.post.assert_not_called()


def test_audio_talk_rejects_a_reference_without_its_words(client):
    http = _upstream(_talk_response())
    with _patched(http), patch("web.app._find_proxy_url", return_value="http://proxy:11434"):
        res = client.post("/api/audio/talk", json={"text": "hi", "ref_b64": "UklGRg=="})

    assert res.status_code == 400
    assert "ref_text" in res.get_json()["error"]
    http.post.assert_not_called()


def test_audio_talk_rejects_a_request_with_no_voice(client):
    http = _upstream(_talk_response())
    with _patched(http), patch("web.app._find_proxy_url", return_value="http://proxy:11434"):
        res = client.post("/api/audio/talk", json={"text": "hi"})

    assert res.status_code == 400
    assert "how" in res.get_json()["error"]
    http.post.assert_not_called()


def test_audio_talk_rejects_an_empty_text(client):
    http = _upstream(_talk_response())
    with _patched(http), patch("web.app._find_proxy_url", return_value="http://proxy:11434"):
        res = client.post("/api/audio/talk", json={"text": "  ", "how": "a warm woman"})

    assert res.status_code == 400
    http.post.assert_not_called()


def test_audio_talk_passes_a_conversation_through_untouched(client):
    order = {
        "speakers": {"Ann": {"how": "a warm woman"}, "Bo": {"how": "a calm man"}},
        "lines": [
            {"speaker": "Ann", "text": "(laugh) Good morning."},
            {"speaker": "Bo", "text": "Morning, Ann."},
        ],
    }
    body = _talk_response(lines=[{"audio_b64": "QQ=="}, {"audio_b64": "QQ=="}])
    http = _upstream(body)
    with _patched(http), patch("web.app._find_proxy_url", return_value="http://proxy:11434"):
        res = client.post("/api/audio/talk", json=order)

    assert res.status_code == 200
    assert http.post.call_args.kwargs["json"] == order
    # A conversation comes back as the engine answered it: one WAV per line.
    assert res.get_json()["lines"] == body["lines"]


def test_audio_talk_reports_503_when_no_proxy_is_reachable(client):
    http = _upstream(_talk_response())
    with _patched(http), patch("web.app._find_proxy_url", return_value=None):
        res = client.post("/api/audio/talk", json={"text": "hi", "how": "a warm woman"})

    assert res.status_code == 503
    assert "proxy" in res.get_json()["error"]
    http.post.assert_not_called()


def test_audio_talk_reports_502_when_unreachable(client):
    with _patched(_dead(OSError("connection refused"))), patch(
        "web.app._find_proxy_url", return_value="http://proxy:11434"
    ):
        res = client.post("/api/audio/talk", json={"text": "hi", "how": "a warm woman"})

    assert res.status_code == 502
    assert "connection refused" in res.get_json()["error"]


def test_audio_talk_propagates_an_upstream_rejection(client):
    http = _upstream({"detail": "line 1: nothing to say"}, status_code=400)
    with _patched(http), patch("web.app._find_proxy_url", return_value="http://proxy:11434"):
        res = client.post("/api/audio/talk", json={"text": "hi", "how": "a warm woman"})

    assert res.status_code == 400
    assert "nothing to say" in res.get_json()["error"]


def test_audio_talk_reports_502_when_the_line_has_no_audio(client):
    http = _upstream({"lines": [], "voices": {}, "details": {}})
    with _patched(http), patch("web.app._find_proxy_url", return_value="http://proxy:11434"):
        res = client.post("/api/audio/talk", json={"text": "hi", "how": "a warm woman"})

    assert res.status_code == 502
    assert "no audio" in res.get_json()["error"]


def test_audio_talk_reports_502_on_a_non_json_answer(client):
    resp = Mock()
    resp.status_code = 200
    resp.json.side_effect = ValueError("Expecting value")
    http = Mock()
    http.post.return_value = resp
    with _patched(http), patch("web.app._find_proxy_url", return_value="http://proxy:11434"):
        res = client.post("/api/audio/talk", json={"text": "hi", "how": "a warm woman"})

    assert res.status_code == 502


# --- POST /api/audio/song (ACE-Step through the proxy) -------------------------


def _x_song_header(details):
    return {"X-Song": base64.b64encode(json.dumps(details).encode()).decode("ascii")}


def test_audio_song_maps_the_request_to_the_song_engine_fields(client):
    wav = b"RIFFsong"
    details = {"engine": "ace-step-1.5", "duration": 60.0, "seed": 7, "keyscale": "Am", "bpm": 90}
    http = _song_upstream(wav=wav, headers={**_x_song_header(details), "Content-Type": "audio/wav"})
    with _patched(http) as rec, patch("web.app._find_proxy_url", return_value="http://proxy:11434"):
        res = client.post(
            "/api/audio/song",
            json={
                "prompt": "lo-fi beat",
                "lyrics": "[Verse]\nwalking home",
                "duration": 60,
                "bpm": 90,
                "key": "Am",
                "seed": 7,
            },
        )

    assert res.status_code == 200
    assert http.post.call_args.args[0] == "http://proxy:11434/v1/audio/music"
    assert http.post.call_args.kwargs["json"] == {
        "caption": "lo-fi beat",
        "lyrics": "[Verse]\nwalking home",
        "duration": 60.0,
        "bpm": 90,
        "keyscale": "Am",
        "seed": 7,
    }
    assert rec.timeout == 1800.0
    body = res.get_json()
    assert body["audio_b64"] == base64.b64encode(wav).decode("ascii")
    assert body["mime"] == "audio/wav"
    assert body["meta"]["engine"] == "ace-step-1.5"
    assert body["meta"]["seed"] == 7


def test_audio_song_defaults_to_instrumental_without_lyrics(client):
    http = _song_upstream()
    with _patched(http), patch("web.app._find_proxy_url", return_value="http://proxy:11434"):
        client.post("/api/audio/song", json={"caption": "calm piano"})

    assert http.post.call_args.kwargs["json"]["lyrics"] == "[Instrumental]"


def test_audio_song_instrumental_flag_wins_over_lyrics(client):
    http = _song_upstream()
    with _patched(http), patch("web.app._find_proxy_url", return_value="http://proxy:11434"):
        client.post("/api/audio/song", json={"caption": "calm piano", "lyrics": "[Verse] hi", "instrumental": True})

    assert http.post.call_args.kwargs["json"]["lyrics"] == "[Instrumental]"


def test_audio_song_auto_lyrics_asks_the_engine_to_write(client):
    http = _song_upstream()
    with _patched(http), patch("web.app._find_proxy_url", return_value="http://proxy:11434"):
        client.post("/api/audio/song", json={"caption": "a folk song", "lyrics": "auto"})

    assert http.post.call_args.kwargs["json"]["lyrics"] == ""


def test_audio_song_accepts_duration_s_as_an_alias(client):
    http = _song_upstream()
    with _patched(http), patch("web.app._find_proxy_url", return_value="http://proxy:11434"):
        client.post("/api/audio/song", json={"caption": "x", "duration_s": 45})

    assert http.post.call_args.kwargs["json"]["duration"] == 45.0


def test_audio_song_takes_a_stem_out_of_a_song(client):
    wav = b"RIFFstem"
    details = {"engine": "demucs", "synth_model": "htdemucs_ft", "cards": ["cuda:0"]}
    http = _song_upstream(wav=wav, headers=_x_song_header(details))
    with _patched(http), patch("web.app._find_proxy_url", return_value="http://proxy:11434"):
        res = client.post(
            "/api/audio/song",
            json={"task_type": "separate", "source_b64": "UklGRg==", "track": "Vocals"},
        )

    assert res.status_code == 200
    assert http.post.call_args.args[0] == "http://proxy:11434/v1/audio/music"
    assert http.post.call_args.kwargs["json"] == {
        "task_type": "separate",
        "source_b64": "UklGRg==",
        "track": "vocals",
    }
    assert res.get_json()["meta"]["engine"] == "demucs"


def test_audio_song_stem_also_triggers_on_source_and_track_alone(client):
    http = _song_upstream()
    with _patched(http), patch("web.app._find_proxy_url", return_value="http://proxy:11434"):
        client.post("/api/audio/song", json={"source_b64": "UklGRg==", "track": "drums"})

    assert http.post.call_args.kwargs["json"] == {
        "task_type": "separate",
        "source_b64": "UklGRg==",
        "track": "drums",
    }


def test_audio_song_rejects_a_stem_without_a_source(client):
    http = _song_upstream()
    with _patched(http), patch("web.app._find_proxy_url", return_value="http://proxy:11434"):
        res = client.post("/api/audio/song", json={"task_type": "separate", "track": "vocals"})

    assert res.status_code == 400
    assert "source_b64" in res.get_json()["error"]
    http.post.assert_not_called()


def test_audio_song_rejects_a_stem_without_a_track(client):
    http = _song_upstream()
    with _patched(http), patch("web.app._find_proxy_url", return_value="http://proxy:11434"):
        res = client.post("/api/audio/song", json={"task_type": "separate", "source_b64": "UklGRg=="})

    assert res.status_code == 400
    assert "track" in res.get_json()["error"]
    http.post.assert_not_called()


def test_audio_song_rejects_a_missing_caption(client):
    http = _song_upstream()
    with _patched(http), patch("web.app._find_proxy_url", return_value="http://proxy:11434"):
        res = client.post("/api/audio/song", json={"lyrics": "[Verse] hi"})

    assert res.status_code == 400
    assert "caption" in res.get_json()["error"]
    http.post.assert_not_called()


@pytest.mark.parametrize(
    "body, fragment",
    [
        ({"caption": "x", "duration": "soon"}, "number"),
        ({"caption": "x", "duration": 5}, "10..240"),
        ({"caption": "x", "duration": 300}, "10..240"),
        ({"caption": "x", "bpm": "fast"}, "whole number"),
        ({"caption": "x", "bpm": 12.5}, "whole number"),
        ({"caption": "x", "bpm": 10}, "30..300"),
        ({"caption": "x", "seed": 1.5}, "whole number"),
    ],
)
def test_audio_song_rejects_bad_knobs_with_a_named_field(client, body, fragment):
    http = _song_upstream()
    with _patched(http), patch("web.app._find_proxy_url", return_value="http://proxy:11434"):
        res = client.post("/api/audio/song", json=body)

    assert res.status_code == 400
    assert fragment in res.get_json()["error"]
    http.post.assert_not_called()


def test_audio_song_reports_503_when_no_proxy_is_reachable(client):
    http = _song_upstream()
    with _patched(http), patch("web.app._find_proxy_url", return_value=None):
        res = client.post("/api/audio/song", json={"caption": "x"})

    assert res.status_code == 503
    assert "proxy" in res.get_json()["error"]
    http.post.assert_not_called()


def test_audio_song_reports_502_when_unreachable(client):
    with _patched(_dead(OSError("connection refused"))), patch(
        "web.app._find_proxy_url", return_value="http://proxy:11434"
    ):
        res = client.post("/api/audio/song", json={"caption": "x"})

    assert res.status_code == 502
    assert "connection refused" in res.get_json()["error"]


def test_audio_song_propagates_an_upstream_error(client):
    http = _song_upstream(wav=b"", status_code=400, payload={"detail": "caption is required"})
    with _patched(http), patch("web.app._find_proxy_url", return_value="http://proxy:11434"):
        res = client.post("/api/audio/song", json={"caption": "x"})

    assert res.status_code == 400
    assert "caption is required" in res.get_json()["error"]


def test_audio_song_reports_502_on_an_empty_answer(client):
    http = _song_upstream(wav=b"")
    with _patched(http), patch("web.app._find_proxy_url", return_value="http://proxy:11434"):
        res = client.post("/api/audio/song", json={"caption": "x"})

    assert res.status_code == 502
    assert "no audio" in res.get_json()["error"]


def test_audio_song_tolerates_a_broken_song_header(client):
    http = _song_upstream(wav=b"RIFF", headers={"X-Song": "not-base64!!"})
    with _patched(http), patch("web.app._find_proxy_url", return_value="http://proxy:11434"):
        res = client.post("/api/audio/song", json={"caption": "x"})

    assert res.status_code == 200
    assert res.get_json()["meta"] == {}
    assert res.get_json()["audio_b64"] == base64.b64encode(b"RIFF").decode("ascii")


# --- POST /api/audio/music/sheets and /mix (already existed; now covered) ------


def test_audio_music_sheets_forwards_the_raw_body(client):
    payload = {"files": {"sheet.html": "ZA=="}, "report": {"key": "Am"}}
    http = _upstream(payload)
    body = json.dumps({"score": {"title": "Song"}, "changes": {"bpm": 90}}).encode()
    with _patched(http) as rec:
        res = client.post("/api/audio/music/sheets", data=body, content_type="application/json")

    assert res.status_code == 200
    assert res.get_json() == payload
    assert http.post.call_args.args[0] == "http://audio-server:8082/api/music/sheets"
    assert http.post.call_args.kwargs["content"] == body
    assert rec.timeout == 900.0


def test_audio_music_mix_forwards_the_raw_body(client):
    payload = {"audio_b64": "UklGRg==", "mime": "audio/wav", "meta": {}}
    http = _upstream(payload)
    body = json.dumps({"tracks": [{"audio_b64": "UklGRg=="}]}).encode()
    with _patched(http):
        res = client.post("/api/audio/music/mix", data=body, content_type="application/json")

    assert res.status_code == 200
    assert http.post.call_args.args[0] == "http://audio-server:8082/api/music/mix"
    assert http.post.call_args.kwargs["content"] == body


def test_audio_music_work_reports_503_when_unreachable(client):
    with _patched(_dead(httpx.ConnectError("no route to host"))):
        res = client.post("/api/audio/music/sheets", data=b"{}", content_type="application/json")

    assert res.status_code == 503
    assert "audio-server unreachable" in res.get_json()["error"]


def test_audio_music_work_propagates_a_bad_upstream_status(client):
    http = _upstream({"error": "score and changes are needed"}, status_code=400)
    with _patched(http):
        res = client.post("/api/audio/music/mix", data=b"{}", content_type="application/json")

    assert res.status_code == 400


# --- cross-route invariants ---------------------------------------------------


AUDIO_ROUTE_METHODS = [
    ("post", "/api/audio/tts", "post", "/api/tts"),
    ("post", "/api/audio/music", "post", "/api/music"),
    ("post", "/api/audio/unload", "post", "/api/unload"),
    ("get", "/api/audio/voices/prompts", "get", "/api/voices/prompts"),
    ("get", "/api/audio/voices", "get", "/api/voices"),
    ("post", "/api/audio/voices", "post", "/api/voices"),
]


@pytest.mark.parametrize("caller_verb,route,upstream_verb,upstream_path", AUDIO_ROUTE_METHODS)
def test_every_audio_route_targets_the_audio_server(client, caller_verb, route, upstream_verb, upstream_path):
    """A mis-typed AUDIO_SERVER_URL prefix or a proxy path would silently break a feature."""
    http = _upstream({})
    with _patched(http):
        getattr(client, caller_verb)(route, json={})

    getattr(http, upstream_verb).assert_called_once()
    assert getattr(http, upstream_verb).call_args.args[0] == f"http://audio-server:8082{upstream_path}"


def test_audio_routes_do_not_send_the_proxy_api_key(client):
    """The audio-server is a sibling service, not behind proxy auth; sending the
    key would leak a secret to a container that does not need it."""
    http = _upstream({})
    with _patched(http), patch.dict("os.environ", {"ALPACA_API_KEY": "secret-key"}):
        client.post("/api/audio/tts", json={"text": "hi"})

    assert "headers" not in http.post.call_args.kwargs


def test_audio_voice_routes_reject_wrong_methods(client):
    """Only the documented verbs are accepted, so a stray GET cannot rename a voice."""
    assert client.get("/api/audio/tts").status_code == 405
    assert client.get("/api/audio/unload").status_code == 405
    assert client.post("/api/audio/voices/prompts").status_code == 405
    assert client.put("/api/audio/voices/ada-a1b2c3").status_code == 405


def test_talk_and_song_reject_wrong_methods(client):
    """The Breeze and ACE-Step bridges are POST-only, like every other generation route."""
    assert client.get("/api/audio/talk").status_code == 405
    assert client.get("/api/audio/song").status_code == 405
    assert client.delete("/api/audio/talk").status_code == 405
    assert client.delete("/api/audio/song").status_code == 405


def test_audio_routes_return_json_even_on_upstream_json_failure(client):
    """A non-JSON body from the audio-server must become a 502, not an HTML 500 page."""
    resp = Mock()
    resp.status_code = 200
    resp.json.side_effect = ValueError("Expecting value: line 1 column 1")
    http = Mock()
    http.get.return_value = resp
    with _patched(http):
        res = client.get("/api/audio/status")

    assert res.status_code == 200
    assert res.get_json()["status"] == "offline"


def test_audio_status_body_is_json_serialisable(client):
    """Guards against a float/NaN sneaking into the passthrough payload."""
    http = _upstream({"vram_free_mb": 512.5, "rtf": 0.12})
    with _patched(http):
        res = client.get("/api/audio/status")

    assert json.loads(res.data)["vram_free_mb"] == 512.5


# --- Audio Studio HTML/JS controls (Breeze TTS 2 and ACE-Step) -----------------
#
# The panel is the only place the talk and song bridges are driven: it decides
# which engine speaks or sings, which saved voice (if any) Breeze imitates, and
# which stem is taken out of a finished song. A mismatch between what this sends
# and what the routes accept is invisible until a user clicks and gets a 400 or,
# worse, audio from the wrong engine. So these slice the shipped source and run
# it in node, plus structural checks tying the ids the JS reads to the template.


def _js_slice(start_marker: str, end_marker: str) -> str:
    start = JS.index(start_marker)
    end = JS.index(end_marker)
    assert start < end, f"{start_marker!r} must precede {end_marker!r}"
    return JS[start:end]


SLICE_AUDIO = _js_slice(
    "// ═══════════════════════════ AUDIO STUDIO ═══════════════════════════",
    "function wireAudioStudio() {",
)

# A minimal DOM stand-in, the same technique tests/test_podcast_frontend.py uses:
# happy-dom/jsdom are not dependencies, and pulling one in to assert a dozen ids
# would be a heavier test than the code it covers.
_AUDIO_DOM = """
const _els = {};
const mk = (id) => ({ id, value: '', textContent: '', title: '', style: {}, dataset: {},
    innerHTML: '', hidden: false, disabled: false, children: [], options: [],
    appendChild(c) { this.children.push(c); return c; },
    addEventListener() {} });
for (const id of %s) _els[id] = mk(id);
globalThis.document = {
    getElementById: id => _els[id] || null,
    createElement: () => mk('tmp'),
};
"""

_AUDIO_IDS = [
    "tts-engine", "tts-engine-note", "tts-breeze-controls", "tts-kokoro-controls",
    "tts-how", "tts-ref", "music-engine-select", "music-acestep-controls",
    "music-bpm", "music-key", "music-stem-row", "music-stem-track",
    "music-stem-meta", "btn-stem-run", "music-voice", "music-duration",
]


def audio_js(body: str) -> str:
    """The shipped Audio Studio source over a scripted DOM, then `body`."""
    return SLICE_AUDIO + (_AUDIO_DOM % json.dumps(_AUDIO_IDS)) + body


def run_js(code: str) -> str:
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js required for dashboard frontend behavior tests")
    script = """
const assert = require('node:assert/strict');
const log = [];
""" + code + """
process.stdout.write(log.join('\\n'));
"""
    result = subprocess.run([node, "-e", script], capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


# The template declares every control the JS reads, and keeps the Kokoro and
# MusicGen ones the brief says must not break.
NEW_AUDIO_HTML_IDS = [
    "tts-engine", "tts-engine-note", "tts-breeze-controls", "tts-kokoro-controls",
    "tts-how", "tts-ref", "music-engine-select", "music-acestep-controls",
    "music-bpm", "music-key", "music-stem-row", "music-stem-track",
    "music-stem-meta", "btn-stem-run",
]
KEPT_AUDIO_HTML_IDS = [
    "tts-text", "tts-voice", "tts-speed", "tts-speed-val", "tts-clone", "btn-tts-run", "tts-meta",
    "music-prompt", "music-presets", "music-duration", "music-voice", "music-seed",
    "music-lyrics", "btn-music-run", "music-meta", "music-words", "music-engine",
    "audio-status-chip", "audio-player", "audio-download", "btn-audio-unload",
]


@pytest.mark.parametrize("el_id", NEW_AUDIO_HTML_IDS)
def test_the_template_declares_each_new_audio_control(el_id):
    assert f'id="{el_id}"' in HTML


@pytest.mark.parametrize("el_id", KEPT_AUDIO_HTML_IDS)
def test_the_template_keeps_every_existing_audio_control(el_id):
    """Kokoro, OpenVoice and MusicGen keep their controls; the brief forbids removing them."""
    assert f'id="{el_id}"' in HTML


def test_the_js_reads_the_new_audio_controls():
    for el_id in ["tts-engine", "tts-how", "tts-ref", "tts-breeze-controls", "tts-kokoro-controls",
                  "music-engine-select", "music-acestep-controls", "music-bpm", "music-key",
                  "music-stem-row", "music-stem-track", "btn-stem-run", "music-stem-meta"]:
        assert f"getElementById('{el_id}')" in JS, f"dashboard.js never reads #{el_id}"


def test_the_stem_picker_offers_the_four_stems_the_route_takes():
    # music_parts.PARTS on the audio-server: vocals, drums, bass, and
    # instruments (the song without its voice, labelled "Other" in the panel).
    for track in ("vocals", "drums", "bass", "instruments"):
        assert f'<option value="{track}"' in HTML


def test_the_tts_engine_defaults_to_kokoro_when_breeze_is_unavailable():
    out = run_js(audio_js("""
_audioStatus = { breeze: { online: false } };
fillTtsEngineSelect();
log.push(JSON.stringify({
    engine: _els['tts-engine'].value,
    breezeHidden: _els['tts-breeze-controls'].hidden,
    kokoroHidden: _els['tts-kokoro-controls'].hidden,
    note: _els['tts-engine-note'].textContent,
}));
"""))
    assert json.loads(out) == {
        "engine": "kokoro",
        "breezeHidden": True,
        "kokoroHidden": False,
        "note": "Kokoro-82M · 24 kHz",
    }


def test_the_tts_engine_defaults_to_breeze_when_it_is_available():
    out = run_js(audio_js("""
_audioStatus = { breeze: { online: true } };
fillTtsEngineSelect();
log.push(JSON.stringify({
    engine: _els['tts-engine'].value,
    breezeHidden: _els['tts-breeze-controls'].hidden,
    kokoroHidden: _els['tts-kokoro-controls'].hidden,
    note: _els['tts-engine-note'].textContent,
}));
"""))
    assert json.loads(out) == {
        "engine": "breeze",
        "breezeHidden": False,
        "kokoroHidden": True,
        "note": "Breeze TTS 2 · lifelike",
    }


def test_a_chosen_tts_engine_survives_a_status_refresh():
    out = run_js(audio_js("""
_audioStatus = { breeze: { online: true } };
fillTtsEngineSelect();
_els['tts-engine'].value = 'kokoro';
fillTtsEngineSelect();
log.push(_els['tts-engine'].value);
"""))
    assert out == "kokoro"


def test_the_music_engine_defaults_to_musicgen_without_the_song_engine():
    out = run_js(audio_js("""
songEngine = false;
fillMusicEngineSelect();
log.push(JSON.stringify({
    engine: _els['music-engine-select'].value,
    aceHidden: _els['music-acestep-controls'].hidden,
    voiceDisabled: _els['music-voice'].disabled,
}));
"""))
    assert json.loads(out) == {"engine": "musicgen", "aceHidden": True, "voiceDisabled": True}


def test_the_music_engine_defaults_to_ace_step_with_the_song_engine():
    out = run_js(audio_js("""
songEngine = true;
fillMusicEngineSelect();
log.push(JSON.stringify({
    engine: _els['music-engine-select'].value,
    aceHidden: _els['music-acestep-controls'].hidden,
    voiceDisabled: _els['music-voice'].disabled,
}));
"""))
    assert json.loads(out) == {"engine": "ace-step", "aceHidden": False, "voiceDisabled": False}


def test_musicgen_caps_the_duration_at_thirty_seconds():
    """MusicGen is a 30-second-window model; a longer pick must not reach it."""
    out = run_js(audio_js("""
songEngine = true;
fillMusicEngineSelect();
_els['music-engine-select'].value = 'musicgen';
_els['music-duration'].options = [
    { value: '10', disabled: false }, { value: '30', disabled: false },
    { value: '60', disabled: false }, { value: '240', disabled: false },
];
_els['music-duration'].value = '120';
applyMusicEngine();
log.push(JSON.stringify({
    duration: _els['music-duration'].value,
    disabled: _els['music-duration'].options.map(o => o.disabled),
}));
"""))
    assert json.loads(out) == {"duration": "30", "disabled": [False, False, True, True]}


def test_the_stem_row_only_shows_once_a_song_is_in_the_player():
    out = run_js(audio_js("""
_lastSongB64 = '';
applyStemVisibility();
const before = _els['music-stem-row'].hidden;
_lastSongB64 = 'UklGRg==';
applyStemVisibility();
log.push(JSON.stringify({ before, after: _els['music-stem-row'].hidden }));
"""))
    assert json.loads(out) == {"before": True, "after": False}
