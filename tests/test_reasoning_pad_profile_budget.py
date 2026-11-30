"""Reasoning headroom in the proxy comes from the model's own budget.

When thinking stays on, the proxy pads a bounded ``n_predict`` so the thinking
phase cannot eat the whole request and leave an empty answer. The cap comes
from the caller's ``reasoning_budget``, else the model's profile
``reasoning-budget`` (the value its engine enforces), else the server-wide
``LLAMA_REASONING_BUDGET``. Padding by the whole cap keeps the caller's original
n_predict available for the answer; a request that already carries a full
thinking budget is not padded twice.
"""

import importlib.util
import json
import os
import pathlib
import tempfile

import pytest

with tempfile.TemporaryDirectory() as _tmp:
    os.environ.setdefault("GRAMMAR_REGISTRY_DIR", os.path.join(_tmp, "grammars"))
    os.environ.setdefault("SCHEMA_REGISTRY_DIR", os.path.join(_tmp, "schemas"))

_ROOT = pathlib.Path(__file__).resolve().parent.parent
_PROXY_SPEC = importlib.util.spec_from_file_location("alpaca_proxy_profile_budget", _ROOT / "alpaca-proxy.py")
alpaca_proxy = importlib.util.module_from_spec(_PROXY_SPEC)
_PROXY_SPEC.loader.exec_module(alpaca_proxy)


@pytest.fixture
def routers(tmp_path, monkeypatch):
    """Isolate both engines' router dirs so no profile leaks across them."""
    main = tmp_path / "main-router"
    prism = tmp_path / "prism-router"
    main.mkdir()
    prism.mkdir()
    monkeypatch.setattr(alpaca_proxy, "ROUTER_MODELS_DIR", str(main))
    monkeypatch.setattr(alpaca_proxy, "PRISM_ROUTER_MODELS_DIR", str(prism))
    monkeypatch.delenv("LLAMA_REASONING_BUDGET", raising=False)
    return main, prism


def write_profile(router_dir, alias, data):
    (router_dir / f"{alias}.profile.json").write_text(json.dumps(data), encoding="utf-8")


def pad_request(body, n_predict, backend="demo--latest"):
    payload = {"model": backend, "n_predict": n_predict}
    alpaca_proxy.apply_thinking_override(payload, {"model": "demo:latest", **body})
    return payload


def test_profile_budget_pads_a_request_smaller_than_it(routers):
    main, _ = routers
    write_profile(main, "demo", {"reasoning-budget": 8192})

    payload = pad_request({"think": True}, 3072)

    assert payload["n_predict"] == 3072 + 8192
    assert payload["thinking"] is True
    # A profile budget is a server setting mirrored into the overlay, not a
    # per-request field the proxy should forward.
    assert "reasoning_budget" not in payload


def test_numeric_string_profile_budget_is_accepted(routers):
    main, _ = routers
    write_profile(main, "demo", {"reasoning-budget": "8192"})

    assert pad_request({"think": True}, 3072)["n_predict"] == 11264


def test_no_profile_budget_uses_env_value_as_today(routers, monkeypatch):
    main, _ = routers
    write_profile(main, "demo", {"ctx-size": "8192"})
    monkeypatch.setenv("LLAMA_REASONING_BUDGET", "2048")

    assert pad_request({"think": True}, 200)["n_predict"] == 200 + 2048
    # A request already holding a full thinking budget keeps its shape.
    assert pad_request({"think": True}, 3072)["n_predict"] == 3072

    monkeypatch.delenv("LLAMA_REASONING_BUDGET", raising=False)
    assert pad_request({"think": True}, 200)["n_predict"] == 200


def test_caller_budget_wins_over_profile_and_env(routers, monkeypatch):
    main, _ = routers
    write_profile(main, "demo", {"reasoning-budget": 8192})
    monkeypatch.setenv("LLAMA_REASONING_BUDGET", "2048")

    assert pad_request({"think": True, "reasoning_budget": 512}, 200)["n_predict"] == 200 + 512
    assert pad_request({"think": True, "options": {"reasoning_budget": 512}}, 200)["n_predict"] == 200 + 512
    # The same shape applies to the caller's cap: a request within it is padded,
    # one already larger than it is not.
    assert pad_request({"think": True, "reasoning_budget": 512}, 3072)["n_predict"] == 3072
    assert pad_request({"think": True, "reasoning_budget": 12000}, 3072)["n_predict"] == 3072 + 12000


def test_thinking_off_leaves_n_predict_untouched(routers):
    main, _ = routers
    write_profile(main, "demo", {"reasoning-budget": 8192})

    payload = pad_request({"think": False}, 200)

    assert payload["n_predict"] == 200
    assert payload["thinking"] is False


def test_thinking_off_effort_profile_still_gets_headroom(routers):
    main, _ = routers
    write_profile(main, "demo", {"reasoning-budget": 8192, "thinking-off-effort": 0.2})

    payload = pad_request({"think": False}, 3072)

    # This profile keeps the reasoning channel open at a reduced effort, so
    # there is still a thinking phase to reserve room for.
    assert payload["thinking"] is True
    assert payload["n_predict"] == 11264


def test_profile_budget_is_read_from_the_models_own_engine(routers):
    main, prism = routers
    write_profile(main, "demo", {"reasoning-budget": 1024})
    write_profile(prism, "demo", {"engine": "prism", "reasoning-budget": 8192})

    assert pad_request({"think": True}, 3072)["n_predict"] == 11264

    # The reverse cannot borrow main's larger budget for a main-engine model.
    write_profile(main, "demo", {"reasoning-budget": 8192})
    write_profile(prism, "demo", {"engine": "prism", "reasoning-budget": 1024})
    assert pad_request({"think": True}, 3072)["n_predict"] == 3072


def test_unbounded_request_is_untouched(routers):
    main, _ = routers
    write_profile(main, "demo", {"reasoning-budget": 8192})

    assert pad_request({"think": True}, -1)["n_predict"] == -1
