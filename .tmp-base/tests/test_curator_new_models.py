"""New and stealth free models: found by the sweep, used once they prove tool calls."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from curator.api import CuratorAPI
from curator.policy import NOT_A_CHAT_MODEL
from curator.probes import RouteProbeState
from curator.scoring import rank_candidates
from curator.server import create_app
from curator.store import Store
from tests.curator_fakes import FakeHarness, seed_route


def route(route_id: str, native_id: str) -> dict:
    return {"id": route_id, "model_id": f"m_{route_id}", "native_id": native_id, "free": 1}


def test_a_proven_new_model_ranks_with_the_strong_ones():
    routes = [
        route("strong", "opencode/deepseek-v4.1-flash-free"),
        route("weak_known", "nvidia/nvidia/nemotron-3.5-lightning-30b-a3b"),
        route("stealth", "opencode/seaglass-alpha-free"),
        route("untested", "opencode/brand-new-free"),
    ]
    proven = {"strong", "weak_known", "stealth"}
    ranked = [c.route["id"] for c in rank_candidates(routes, {}, kind="frontend_ui", proven=proven)]
    # Proven first; the stealth model, unknown to the strength order, ranks
    # above a weak known family; a never-probed model comes last.
    assert ranked == ["strong", "stealth", "weak_known", "untested"]


def test_without_probe_evidence_the_order_is_unchanged():
    routes = [route("a", "opencode/seaglass-alpha-free"), route("b", "opencode/deepseek-v4.1-flash-free")]
    ranked = [c.route["id"] for c in rank_candidates(routes, {}, kind="frontend_ui")]
    assert ranked == ["b", "a"]


@pytest.mark.parametrize(
    "native, excluded",
    [
        ("nvidia/nvidia/nemotron-3.5-content-safety", True),
        ("nvidia/nvidia/llama-3.1-nemotron-safety-guard-8b-v3", True),
        ("openrouter/meta/llama-guard-4-12b:free", True),
        ("nvidia/nvidia/nv-embedqa-e5-v5", True),
        ("nvidia/nvidia/llama-3.2-nv-rerankqa-1b-v2", True),
        ("opencode/seaglass-alpha-free", False),
        ("opencode/deepseek-v4.1-flash-free", False),
        ("nvidia/nvidia/nemotron-3.5-lightning-30b-a3b", False),
        ("qwen-image-edit-2511:q3_k_s", True),
        ("qwen-image-edit-rapid-aio:q4_k", True),
        ("Qwen-Image-2.1-GGUF/qwen_image_2.1-Q4_K", True),
        ("nvidia/nvidia/riva-translate-4b-instruct-v2", True),
        ("cohere/north-small-translate-1.0", True),
        ("nvidia/google/google-paligemma", True),
        ("cohere/c4ai-aya-vision-32b", True),
        ("nvidia/nvidia/ising-calibration-1.5-31b", True),
        ("nvidia/nvidia/nemotron-3.5-super-vl-120b-a12b", False),
        ("qwen2.5-vl:7b", False),
        ("nvidia/z-ai/glm-5.3-flash", False),
        ("cohere/north-mini-code-1.0", False),
    ],
)
def test_classifiers_and_embedders_are_never_coding_models(native, excluded):
    assert bool(NOT_A_CHAT_MODEL.search(native)) is excluded


@pytest.fixture
def store(tmp_path):
    store = Store(tmp_path / "curator.db")
    yield store
    store.close()


def test_the_sweep_probes_untried_free_models_first(store, tmp_path, monkeypatch):
    monkeypatch.delenv("CURATOR_SWEEP_S", raising=False)
    monkeypatch.delenv("CURATOR_TOKEN", raising=False)
    api = CuratorAPI(store, harness=FakeHarness(worktree=str(tmp_path)))
    seed_route(store, "new", native_id="opencode/tinsel-alpha-free", free=1)
    seed_route(store, "strong", native_id="openrouter/deepseek/deepseek-v4.1-flash:free", provider_id="openrouter", free=1)
    seed_route(store, "tried", native_id="opencode/deepseek-v4.1-flash-free", free=1)
    seed_route(store, "safety", native_id="nvidia/nvidia/nemotron-3.5-content-safety", provider_id="nvidia", free=1)
    seed_route(store, "paid", native_id="openrouter/vendor/big-model", provider_id="openrouter", free=0)
    seed_route(store, "off", native_id="opencode/retired-free", free=1, enabled=0)
    states = {"tried": RouteProbeState("tried", tool_state="ok", tool_at=1.0)}
    monkeypatch.setattr(api.probes, "state_for", lambda rid: states.get(rid, RouteProbeState(rid)))
    monkeypatch.setattr(api.probes, "due", lambda rid, tier, now=None, idle=False: False)
    monkeypatch.setattr(api, "refresh_catalog", lambda: SimpleNamespace(routes=5, new_routes=[], new_free_routes=[]))
    probed: list[str] = []

    def fake_probe(route_id, tier):
        assert tier == "tool_call"
        probed.append(route_id)
        return {"state": "ok"}

    monkeypatch.setattr(api, "probe_route", fake_probe)
    app = create_app(api, brief_dir=tmp_path / "briefs")
    with TestClient(app):
        result = app.state.sweep_once()
    # The strongest known family is probed before an unknown new one.
    assert probed == ["strong", "new"]
    assert result["probed"]["opencode/tinsel-alpha-free"] == "ok"


def test_a_song_model_that_also_writes_text_gets_no_job():
    """Lyria (2026-12-25): token price 0, answers "text and audio", paid per song, and was picked for coding."""
    from curator.policy import Constraints, eligible_free_routes

    def route(native, writes):
        card = {"architecture": {"input_modalities": ["text", "image"], "output_modalities": writes}}
        return {"id": native, "native_id": native, "provider_id": "openrouter", "free": 1, "enabled": 1,
                "card_json": json.dumps(card)}

    asked = [route("openrouter/google/lyria-4", ["text", "audio"]), route("openrouter/some/new-model:free", ["text"]),
             {**route("openrouter/no/card:free", []), "card_json": "null"}]
    _, excluded = eligible_free_routes(asked, {}, Constraints(), purpose="chat")
    why = {one.native_id: one.reason for one in excluded}
    assert why.get("openrouter/google/lyria-4") == "not_a_chat_model"
    assert "not_a_chat_model" not in {why.get("openrouter/some/new-model:free"), why.get("openrouter/no/card:free")}


def test_a_model_that_only_picks_tools_gets_no_jobs():
    """2026-12-25: 103 turns of a model that never writes a word; it called the same tool until it was stopped."""
    from curator.policy import is_chat_model

    for name in ("openrouter/scaledown/toolcall:free", "openrouter/scaledown/toolcall-fast:free", "openrouter/scaledown/extract"):
        assert not is_chat_model({"native_id": name})
    for name in ("openrouter/some/toolcaller-70b", "openrouter/some/extractor-chat", "nvidia/qwen/qwen4-35b-a3b"):
        assert is_chat_model({"native_id": name})
