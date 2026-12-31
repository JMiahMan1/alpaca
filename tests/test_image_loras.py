"""LoRAs: small add-ons for the picture models, chosen by name and checked against the model."""

import asyncio
import json

import httpx
import pytest
from fastapi.testclient import TestClient

import image_loras
from tests.test_proxy_edit_recipes import proxy

EDITOR = "qwen-image-edit-2511:q3_k_s"
HEAD = json.dumps({"blocks.0.lora_A.weight": {"dtype": "F16", "shape": [1], "data_offsets": [0, 2]}}).encode()
FILE = len(HEAD).to_bytes(8, "little") + HEAD + b"\0\0"


@pytest.fixture
def folder(tmp_path, monkeypatch):
    monkeypatch.setattr(proxy, "ROUTER_MODELS_DIR", str(tmp_path))
    monkeypatch.setattr(proxy, "find_local_model_file", lambda name: None)
    place = tmp_path / "companions" / "lora"
    place.mkdir(parents=True)
    (place / "fast.safetensors").write_bytes(FILE)
    (place / "fast.json").write_text(
        json.dumps({"label": "Fast", "models": ["edit-2511"], "image_defaults": {"steps": 8, "cfg_scale": 1}})
    )
    (place / "head.safetensors").write_bytes(FILE)
    (place / "head.json").write_text(json.dumps({"words": "head_swap:", "strength": 0.9}))
    return place


def test_a_request_may_name_loras_in_every_usual_way(folder):
    for wish in (
        "fast:0.5, head",
        [{"name": "fast", "strength": 0.5}, "head"],
        '[{"name":"fast","strength":"0.5"},"head"]',
    ):
        chosen = image_loras.for_the_engine(image_loras.choose(wish, folder, EDITOR))
        assert chosen == [
            {"path": "/router-models/companions/lora/fast.safetensors", "multiplier": 0.5},
            {"path": "/router-models/companions/lora/head.safetensors", "multiplier": 0.9},
        ]


@pytest.mark.parametrize(
    ("wish", "model", "said"),
    [
        ("nothere", EDITOR, "Installed: fast, head"),
        ("../../secret", EDITOR, "There is no LoRA"),
        ("fast", "sdxl", "was made for edit-2511"),
        ("fast:9", EDITOR, "between"),
        ("fast:much", EDITOR, "must be a number"),
        ('{"name"', EDITOR, "must be a list"),
    ],
)
def test_a_wrong_wish_is_answered_with_the_reason(folder, wish, model, said):
    with pytest.raises(ValueError, match=said):
        image_loras.choose(wish, folder, model)


def test_it_brings_its_steps_and_words_but_what_the_caller_set_stands(folder):
    data = {"prompt": "swap them", "lora": "fast,head"}
    assert len(proxy.settle_loras(data, EDITOR)) == 2
    assert data == {"prompt": "head_swap: swap them", "steps": 8, "cfg_scale": 1}
    data = {"prompt": "x", "lora": "fast", "steps": "12"}
    proxy.settle_loras(data, EDITOR, as_text=True)
    assert data == {"prompt": "x", "steps": "12", "cfg_scale": "1"}


def test_one_brings_another_along_unless_it_is_set_or_missing(folder):
    notes = json.loads((folder / "head.json").read_text())
    (folder / "head.json").write_text(json.dumps({**notes, "with": ["fast", "gone"]}))

    def names(wish):
        return {lora["name"]: lora["strength"] for lora in image_loras.choose(wish, folder, EDITOR)}

    assert set(names("head")) == {"head", "fast"}
    assert names("head, fast:0.5")["fast"] == 0.5
    assert set(names("head:0")) == {"head"}


def test_a_models_own_ones_join_in_unless_the_caller_wants_none(folder, monkeypatch):
    monkeypatch.setattr(proxy, "find_local_model_file", lambda name: "/m")
    monkeypatch.setattr(proxy, "get_model_profile", lambda path: {"image_loras": ["fast", "gone"]})
    assert proxy.settle_loras({"prompt": ""}, EDITOR) == [
        {"path": "/router-models/companions/lora/fast.safetensors", "multiplier": 1.0}
    ]
    assert proxy.settle_loras({"prompt": "", "lora": "none"}, EDITOR) == []
    assert proxy.settle_loras({"prompt": "", "lora": "fast:0"}, EDITOR) == []


def test_the_engine_gets_them(folder, monkeypatch):
    sent = {}

    async def nothing(*_a, **_k):
        return None

    async def capabilities(*_a, **_k):
        return {"loras": []}

    class Engine:
        async def post(self, url, **kwargs):
            sent.update(kwargs)
            return httpx.Response(200, json={"data": [{"b64_json": "AA=="}]})

    monkeypatch.setattr(proxy, "ensure_sd_model_loaded", nothing)
    monkeypatch.setattr(proxy, "get_sd_capabilities", capabilities)
    monkeypatch.setattr(proxy, "client_sd_httpx", Engine())
    client = TestClient(proxy.app)
    body = {"model": EDITOR, "prompt": "a cat", "size": "512x512", "n": 1, "lora": ["fast"]}
    assert client.post("/v1/images/generations", json=body).status_code == 200
    assert (
        '"lora":[{"path":"/router-models/companions/lora/fast.safetensors","multiplier":1.0}]' in sent["json"]["prompt"]
    )
    assert "lora" not in sent["json"]
    answer = client.post(
        "/v1/images/edits",
        data={"model": EDITOR, "prompt": "a cat", "size": "512x512", "lora": "fast:0.7"},
        files={"image": ("a.png", b"x", "image/png")},
    )
    assert answer.status_code == 200
    assert (
        '"lora":[{"path":"/router-models/companions/lora/fast.safetensors","multiplier":0.7}]' in sent["data"]["prompt"]
    )
    assert "lora" not in sent["data"]
    refused = client.post("/v1/images/generations", json={**body, "lora": "nothere"})
    assert refused.status_code == 400
    assert "Installed" in refused.json()["detail"]


def test_the_list_says_what_fits(folder):
    listed = TestClient(proxy.app).get("/v1/images/loras", params={"model": "sdxl"}).json()["loras"]
    assert [(one["name"], one["label"], one["fits"]) for one in listed] == [
        ("fast", "Fast", False),
        ("head", "head", True),
    ]


@pytest.mark.parametrize(
    "link",
    [
        "http://huggingface.co/a/b/resolve/main/x.safetensors",
        "https://huggingface.co.evil.example/a/b/resolve/main/x.safetensors",
        "https://huggingface.co/a/b/resolve/main/x.ckpt",
        "https://127.0.0.1/a/b/resolve/main/x.safetensors",
        "https://huggingface.co/a/b",
    ],
)
def test_only_a_file_on_hugging_face_is_downloaded(folder, link):
    answer = TestClient(proxy.app).post("/v1/images/loras", json={"link": link})
    assert answer.status_code == 400
    assert sorted(p.name for p in folder.iterdir()) == [
        "fast.json",
        "fast.safetensors",
        "head.json",
        "head.safetensors",
    ]


@pytest.mark.parametrize(("content", "status"), [(FILE, 201), (b"\x10" + b"\0" * 40, 400)])
def test_a_download_is_kept_only_when_it_is_a_lora(folder, monkeypatch, content, status):
    monkeypatch.setattr(
        proxy, "router_transport", lambda: httpx.MockTransport(lambda request: httpx.Response(200, content=content))
    )
    monkeypatch.setattr(image_loras, "KEEP_FREE", 0)
    body = {"link": "https://huggingface.co/a/b/blob/main/new.safetensors", "label": "New", "steps": "4"}
    client = TestClient(proxy.app)
    assert client.post("/v1/images/loras", json=body).status_code == status
    left = {p.name for p in folder.iterdir()} - {"fast.json", "fast.safetensors", "head.json", "head.safetensors"}
    assert left == ({"new.json", "new.safetensors"} if status == 201 else set())
    if status == 201:
        assert client.post("/v1/images/loras", json=body).status_code == 409
        assert image_loras.installed(folder)[-1]["image_defaults"] == {"steps": 4}


def test_unloading_lets_a_waiting_picture_go_first(monkeypatch):
    """It held the lock the picture needed while it waited for that picture: nothing worked any more."""
    done = []

    async def unload():
        done.append("unload")
        return True

    async def picture():
        async with proxy.backend_swap_lock:
            done.append("picture")
        async with proxy.active_sd_requests_lock:
            proxy.active_sd_requests = 0
            proxy.active_sd_requests_lock.notify_all()

    async def both():
        monkeypatch.setattr(proxy, "backend_swap_lock", asyncio.Lock())
        monkeypatch.setattr(proxy, "active_sd_requests_lock", asyncio.Condition())
        monkeypatch.setattr(proxy, "active_sd_requests", 1)
        monkeypatch.setattr(proxy, "_unload_sd_now", unload)
        wish = asyncio.create_task(proxy.admin_sd_unload())
        await asyncio.sleep(0.01)
        await asyncio.wait_for(asyncio.gather(picture(), wish), 5)

    asyncio.run(both())
    assert done == ["picture", "unload"]


def test_corrupt_lora_files_are_ignored(folder):
    (folder / "broken.safetensors").write_bytes(b"<html>not a safetensors file</html>")
    assert [entry["name"] for entry in image_loras.installed(folder)] == ["fast", "head"]
