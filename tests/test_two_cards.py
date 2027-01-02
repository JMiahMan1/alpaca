"""Two cards: models on different cards leave each other alone; a shared or unknown card swaps."""

import asyncio
import json
import re
import subprocess
from pathlib import Path
from unittest.mock import AsyncMock

import httpx
import pytest
import yaml

from tests.test_cpu_vision_engine import proxy, proxy_env, resident_entry  # noqa: F401

ROOT = Path(__file__).resolve().parent.parent
BIG, SMALL = "GPU-big", "GPU-small"


@pytest.fixture
def two_cards(proxy_env, monkeypatch):  # noqa: F811
    cards = {
        "main": f"{BIG}", "prism": f"{BIG},{SMALL}", "vision": f"{SMALL}", "sd": f"{SMALL}",
    }
    names = {proxy.container_for_engine(e): cards[e] for e in ("main", "prism", "vision")}
    names[proxy._SD_CONTAINER] = cards["sd"]

    async def environ(container):
        value = names.get(container)
        return None if value is None else f"A=1\0CUDA_VISIBLE_DEVICES={value}\0B=2"

    monkeypatch.setattr(proxy, "_read_container_environ", environ)
    monkeypatch.setattr(proxy, "_container_cards_cache", {})
    return names


def test_card_list_is_read_from_the_environment():
    assert proxy.parse_visible_cards("X=1\0CUDA_VISIBLE_DEVICES=GPU-a,GPU-b\0") == {"GPU-a", "GPU-b"}
    assert proxy.parse_visible_cards("CUDA_VISIBLE_DEVICES=") == frozenset()
    assert proxy.parse_visible_cards("CUDA_VISIBLE_DEVICES=0,1") is None  # indexes differ per container
    assert proxy.parse_visible_cards("X=1") is None


def test_memory_is_summed_only_for_the_engines_cards():
    output = f"{BIG}, 700\n{SMALL}, 7600\n"
    assert proxy._sum_for_cards(output, frozenset({SMALL})) == 7600
    assert proxy._sum_for_cards(output, frozenset({BIG, SMALL})) == 8300
    assert proxy._sum_for_cards(output, None) == 8300
    assert proxy._sum_for_cards("", None) is None


@pytest.mark.asyncio
async def test_who_shares_a_card(two_cards):
    share = proxy.engines_share_a_card
    assert not await share("main", "vision")
    assert not await share("main", proxy.SD_ENGINE)
    assert await share("prism", "main") and await share("prism", "vision")
    assert await share("vision", proxy.SD_ENGINE)
    two_cards[proxy.container_for_engine("vision")] = None
    proxy._container_cards_cache.clear()
    assert await share("main", "vision")  # unknown keeps the one-card rule


@pytest.mark.asyncio
@pytest.mark.parametrize("busy_engine, expected", [("main", "gpu"), ("prism", "cpu")])
async def test_vision_uses_its_own_card_beside_a_loaded_model(two_cards, monkeypatch, busy_engine, expected):
    monkeypatch.setenv("VISION_GPU_MODE", "auto")
    free = AsyncMock(return_value=7600)
    monkeypatch.setattr(proxy, "_gpu_engine_residents", AsyncMock(return_value=[resident_entry("busy", busy_engine)]))
    monkeypatch.setattr(proxy, "_get_available_vram_mib", free)
    monkeypatch.setattr(proxy, "_vision_model_file_mib", lambda *a, **k: 4000)
    monkeypatch.setattr(proxy, "cpu_is_busy", lambda now=None: False)

    variant, _ = await proxy._choose_vision_variant("eye", proxy.ENGINE_VISION, {})

    assert variant == expected
    if expected == "gpu":
        free.assert_awaited_once_with(proxy.ENGINE_VISION)


@pytest.mark.asyncio
async def test_a_picture_evicts_only_models_on_its_card(two_cards, monkeypatch):
    unload = AsyncMock()
    monkeypatch.setattr(proxy, "_gpu_engine_residents", AsyncMock(side_effect=[
        [resident_entry("big-model", "main"), resident_entry("eye", "vision")],
        [resident_entry("big-model", "main")],
    ]))
    monkeypatch.setattr(proxy, "post_router_model_action", unload)
    monkeypatch.setattr(proxy, "record_model_unloaded_by_backend_id", AsyncMock())
    monkeypatch.setattr(proxy, "_wait_for_requests_to_finish", AsyncMock())
    monkeypatch.setattr(proxy, "_wait_release_for_engine", AsyncMock(return_value=True))

    await proxy._evict_models_sharing_sd_card()

    unload.assert_awaited_once_with("unload", "eye", engine="vision")


@pytest.mark.asyncio
async def test_a_model_that_came_back_is_unloaded_again_before_the_picture(two_cards, monkeypatch):
    unload = AsyncMock()
    eye = [resident_entry("eye", "vision")]
    monkeypatch.setattr(proxy, "_gpu_engine_residents", AsyncMock(side_effect=[eye, eye, []]))
    monkeypatch.setattr(proxy, "post_router_model_action", unload)
    monkeypatch.setattr(proxy, "record_model_unloaded_by_backend_id", AsyncMock())
    monkeypatch.setattr(proxy, "_wait_for_requests_to_finish", AsyncMock())
    monkeypatch.setattr(proxy, "_wait_release_for_engine", AsyncMock(return_value=True))

    await proxy._evict_models_sharing_sd_card()

    assert unload.await_count == 2


@pytest.mark.asyncio
async def test_a_song_and_the_chats_queued_behind_it_do_not_wait_for_each_other(monkeypatch):
    """24 December 2026: the song waited for every queued chat, and those waited for the song."""
    unload = AsyncMock()
    monkeypatch.setattr(proxy, "PROXY_CO_RESIDENT_SD", False)
    monkeypatch.setattr(proxy, "active_llama_model", "chat")
    monkeypatch.setattr(proxy, "queued_requests", {"another-model": 2})
    monkeypatch.setattr(proxy, "engine_cards", AsyncMock(return_value=None))  # cards unreadable at that moment
    monkeypatch.setattr(proxy, "_gpu_engine_residents", AsyncMock(side_effect=[[resident_entry("chat", "main")], []]))
    monkeypatch.setattr(proxy, "post_router_model_action", unload)
    monkeypatch.setattr(proxy, "record_model_unloaded_by_backend_id", AsyncMock())
    monkeypatch.setattr(proxy, "_wait_release_for_engine", AsyncMock(return_value=True))

    await asyncio.wait_for(proxy._clear_the_cards_of_language_models(), timeout=5)

    unload.assert_awaited_once_with("unload", "chat", engine="main")


@pytest.mark.asyncio
async def test_an_engine_that_keeps_its_model_is_restarted_before_the_picture(two_cards, monkeypatch):
    restart = AsyncMock()
    eye = [resident_entry("eye", "vision")]
    monkeypatch.setattr(proxy, "_gpu_engine_residents", AsyncMock(return_value=eye))
    monkeypatch.setattr(proxy, "post_router_model_action", AsyncMock())
    monkeypatch.setattr(proxy, "record_model_unloaded_by_backend_id", AsyncMock())
    monkeypatch.setattr(proxy, "_wait_for_requests_to_finish", AsyncMock())
    monkeypatch.setattr(proxy, "_wait_release_for_engine", AsyncMock(return_value=True))
    monkeypatch.setattr(proxy, "_evict_llama_vram", restart)

    await proxy._evict_models_sharing_sd_card()

    restart.assert_awaited_once_with()


@pytest.mark.asyncio
@pytest.mark.parametrize("engine, unloads", [("main", 0), ("vision", 1), (None, 1)])
async def test_a_language_model_keeps_a_picture_model_on_another_card(two_cards, monkeypatch, engine, unloads):
    unload = AsyncMock()
    monkeypatch.setattr(proxy, "PROXY_CO_RESIDENT_SD", False)
    monkeypatch.setattr(proxy, "active_sd_model", "picture")
    monkeypatch.setattr(proxy, "active_sd_requests", 0)
    monkeypatch.setattr(proxy, "_unload_sd_now", unload)

    await proxy.ensure_sd_unloaded(engine)

    assert unload.await_count == unloads


@pytest.fixture
def vision_router(proxy_env, monkeypatch):  # noqa: F811
    """A real client over a fake router that lists the processor copy and its ``@gpu`` twin."""
    seen, state = [], {"eye": "unloaded", "eye@gpu": "unloaded"}

    async def answer(request):
        seen.append((request.method, str(request.url), request.content.decode()))
        if request.method == "GET":
            return httpx.Response(200, json={"data": [{"id": k, "status": {"value": v}} for k, v in state.items()]})
        return httpx.Response(200, json={"success": True})

    monkeypatch.setattr(proxy, "_vision_gpu_residents", set())
    monkeypatch.setattr(proxy, "_vision_gpu_sections", {})
    monkeypatch.setattr(proxy, "_vision_choice_made", True)
    client = httpx.AsyncClient(transport=proxy.VisionVariantTransport(httpx.MockTransport(answer)))
    return client, seen, state


@pytest.mark.asyncio
@pytest.mark.parametrize("on_card, sent", [(True, "eye@gpu"), (False, "eye")])
async def test_the_router_is_asked_for_the_copy_in_use(vision_router, on_card, sent):
    client, seen, _ = vision_router
    if on_card:
        proxy._vision_gpu_residents.add("eye")
    base = proxy.VISION_LLAMA_SERVER_URL

    await client.post(f"{base}/models/load", json={"model": "eye", "n_ctx": 5})
    await client.post(f"{base}/slots/0", params={"action": "save", "model": "eye"})
    await client.post("http://other-router:1/v1/chat/completions", json={"model": "eye"})

    assert json.loads(seen[0][2]) == {"model": sent, "n_ctx": 5}
    assert httpx.URL(seen[1][1]).params["model"] == sent
    assert json.loads(seen[2][2]) == {"model": "eye"}


@pytest.mark.asyncio
async def test_the_list_shows_one_model_with_the_state_of_the_copy_in_use(vision_router):
    client, _, state = vision_router
    state["eye@gpu"] = "loaded"
    url = f"{proxy.VISION_LLAMA_SERVER_URL}/v1/models"

    assert (await client.get(url)).json()["data"] == [{"id": "eye", "status": {"value": "unloaded"}}]
    proxy._vision_gpu_residents.add("eye")
    assert (await client.get(url)).json()["data"] == [{"id": "eye", "status": {"value": "loaded"}}]


@pytest.mark.asyncio
async def test_a_restarted_proxy_finds_the_copy_on_the_card(vision_router, monkeypatch):
    client, _, state = vision_router
    monkeypatch.setattr(proxy, "_vision_choice_made", False)
    state["eye@gpu"] = "loaded"

    entries = (await client.get(f"{proxy.VISION_LLAMA_SERVER_URL}/v1/models")).json()["data"]

    assert entries[0]["status"]["value"] == "loaded"
    assert proxy.vision_variant_for("eye") == "gpu"


@pytest.mark.asyncio
async def test_free_slots_are_read_from_the_copy_in_use(vision_router, monkeypatch):
    asked = []

    async def answer(request):
        asked.append(request.url.params["model"])
        return httpx.Response(200, json=[{"id": 0, "is_processing": False}])

    monkeypatch.setattr(proxy, "router_transport", lambda **_: proxy.VisionVariantTransport(httpx.MockTransport(answer)))
    proxy._vision_gpu_residents.add("eye")

    assert await proxy._fetch_model_slots("eye", proxy.ENGINE_VISION) == [{"id": 0, "is_processing": False}]
    assert asked == ["eye@gpu"]


def test_no_client_skips_the_router_transport():
    """A client of its own would ask the vision router for the copy that is not loaded."""
    calls = re.findall(r"httpx\.AsyncClient\((.*)", Path(proxy.__file__).read_text())
    single_line = [call for call in calls if call.strip()]
    assert single_line and all("transport=" in call for call in single_line)


OLD_BIG = "  Device 0: Big card, compute capability 6.0, VMM: yes, VRAM: 1000 MiB"
NEW_SMALL = "  Device 1: Small card, compute capability 8.9, VMM: yes, VRAM: 500 MiB"
BOTH = f"{OLD_BIG}\\n{NEW_SMALL}\\nCUDA0\\tBig card\\nCUDA1\\tSmall card\\nCPU\\tProcessor"


def _from_the_start_script(name, *arguments):
    script = (Path(proxy.__file__).parent / "sd-entrypoint.sh").read_text()
    function = script[script.index(f"{name}() {{") :]
    function = function[: function.index("\n}\n") + 3]
    return subprocess.run(
        ["bash", "-c", f'{function}\n{name} "$@"', "test", *arguments],
        capture_output=True, text=True, timeout=10, check=True,
    ).stdout.strip()


@pytest.mark.parametrize("devices, expected", [
    (BOTH, "--backend diffusion=CUDA1&CUDA0,te=CUDA1&CUDA0,vae=CUDA0 --params-backend te=cpu"),
    ("CUDA0\\tBig card\\nCUDA1\\tSmall card\\nCUDA2\\tThird\\nCPU\\tProcessor",
     "--backend diffusion=CUDA0&CUDA1&CUDA2,te=CUDA0&CUDA1&CUDA2,vae=CUDA0 --params-backend te=cpu"),
    ("CUDA0\\tOnly card\\nCPU\\tProcessor", ""),
    ("", ""),
])
def test_every_picture_is_drawn_on_every_card_at_once(tmp_path, devices, expected):
    server = tmp_path / "sd-server"
    server.write_text(f"#!/bin/sh\nprintf '{devices}\\n'\n")
    server.chmod(0o755)
    assert _from_the_start_script("all_cards_backend", str(server)) == expected


@pytest.mark.parametrize("asked, kept", [
    ("--vae-tiling --backend diffusion=CUDA1 --steps 8", "--vae-tiling --steps 8"),
    ("--params-backend=diffusion=CUDA0 --offload-to-cpu --cfg-scale 1", "--cfg-scale 1"),
    ("--split-mode row --main-gpu 0", ""),
    ("--llm_vision /a.gguf --model-args qwen_image_zero_cond_t=true", "--llm_vision /a.gguf --model-args qwen_image_zero_cond_t=true"),
])
def test_a_model_cannot_ask_for_fewer_cards(asked, kept):
    assert _from_the_start_script("without_card_options", asked) == kept


@pytest.mark.parametrize("work", ["idle 10", "sleep 60 & SD_PID=$!; wait $SD_PID"])
def test_the_image_server_stops_at_once(work):
    """It ignored the stop signal, so every change of model took thirty seconds longer."""
    script = (Path(proxy.__file__).parent / "sd-entrypoint.sh").read_text()
    start = script.index('SD_PID=""\nstop_now() {')
    part = script[start : script.index("\n", script.index("\nidle() {") + 1)]
    process = subprocess.Popen(["bash", "-c", f"set -e\n{part}\necho ready\n{work}"], stdout=subprocess.PIPE)
    assert process.stdout.readline() == b"ready\n"
    process.terminate()
    assert process.wait(timeout=5) == 0


class _MusicServer:
    """Answers /health and /song; notes what was already out of the way when the song came."""

    def __init__(self, done, there=True):
        self.done, self.there, self.sent = done, there, None

    def __call__(self, request):
        if request.url.path == "/health":
            return httpx.Response(200 if self.there else 502, json={"status": "ok"})
        assert self.done == ["language models", "picture model"], "the cards are cleared before the song"
        assert proxy.active_sd_requests == 1, "language models wait while the song is made"
        assert proxy.cards_busy_with() == ("conversation" if request.url.path == "/talk" else "song")
        self.sent, self.host, self.path = json.loads(request.content), request.url.host, request.url.path
        return httpx.Response(200, content=b"RIFFsong", headers={"X-Song": "e30=", "Content-Type": "audio/wav"})


@pytest.fixture
def music(monkeypatch):
    done = []

    async def clear():
        done.append("language models")

    async def unload():
        done.append("picture model")

    server = _MusicServer(done)
    monkeypatch.setenv("MUSIC_SERVER_URL", "http://music")
    monkeypatch.delenv("AUDIO_SERVER_URL", raising=False)
    monkeypatch.setattr(proxy, "PROXY_CO_RESIDENT_SD", False)
    monkeypatch.setattr(proxy, "active_sd_model", "picture")
    monkeypatch.setattr(proxy, "active_sd_requests", 0)
    monkeypatch.setattr(proxy, "_clear_the_cards_of_language_models", clear)
    monkeypatch.setattr(proxy, "_unload_sd_now", unload)
    monkeypatch.setattr(proxy, "router_transport", lambda **_k: httpx.MockTransport(server))
    return server


async def _ask_for_a_song(**order):
    transport = httpx.ASGITransport(app=proxy.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://proxy") as client:
        return await client.post("/v1/audio/music", json={"caption": "calm piano", **order})


@pytest.mark.asyncio
async def test_a_song_is_taken_apart_by_the_audio_server_with_both_cards_free(music, monkeypatch):
    monkeypatch.setenv("AUDIO_SERVER_URL", "http://audio")
    for order, host in (({"task_type": "separate"}, "audio"), ({"task_type": "lego"}, "music"), ({}, "music")):
        music.done.clear()
        assert (await _ask_for_a_song(**order)).status_code == 200
        assert music.host == host


@pytest.mark.asyncio
async def test_a_conversation_is_spoken_by_the_audio_server_with_both_cards_free(music, monkeypatch):
    transport = httpx.ASGITransport(app=proxy.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://proxy") as client:
        assert (await client.post("/v1/audio/talk", json={"lines": []})).status_code == 503, "no audio server is set up"
        monkeypatch.setenv("AUDIO_SERVER_URL", "http://audio")
        assert (await client.post("/v1/audio/talk", json={"lines": []})).status_code == 200
    assert (music.host, music.path) == ("audio", "/talk")
    assert proxy.active_sd_requests == 0


@pytest.mark.asyncio
async def test_a_song_gets_the_cards_to_itself_and_gives_them_back(music):
    answer = await _ask_for_a_song()
    assert (answer.status_code, answer.content, answer.headers["X-Song"]) == (200, b"RIFFsong", "e30=")
    assert music.sent == {"caption": "calm piano"}
    assert proxy.active_sd_requests == 0 and not proxy.sd_execution_lock.locked()


@pytest.mark.asyncio
async def test_nobody_leaves_the_cards_for_a_music_server_that_is_away(music):
    music.there = False
    answer = await _ask_for_a_song()
    assert answer.status_code == 503 and music.done == []
    assert proxy.active_sd_requests == 0 and not proxy.sd_execution_lock.locked()


@pytest.fixture
def drawing(monkeypatch):
    """A picture that is being drawn until ``finish`` is set, and what happened to it."""
    monkeypatch.setattr(proxy, "VOICE_QUIET_S", 0.05)
    monkeypatch.setattr(proxy, "PROXY_CO_RESIDENT_SD", False)
    monkeypatch.setattr(proxy, "active_sd_model", None)
    monkeypatch.setattr(proxy, "active_sd_requests", 1)
    monkeypatch.setattr(proxy, "active_sd_requests_lock", asyncio.Condition())
    monkeypatch.setattr(proxy, "backend_swap_lock", asyncio.Lock())
    monkeypatch.setattr(proxy, "_voice_heard", asyncio.Event())
    monkeypatch.setattr(proxy, "_voices_waiting", 0)
    monkeypatch.setattr(proxy, "_last_voice_at", float("-inf"))
    monkeypatch.setattr(proxy, "_people_waiting", 0)
    monkeypatch.setattr(proxy, "_last_person_at", float("-inf"))
    monkeypatch.setattr(proxy, "active_requests", {})
    done, finish = [], asyncio.Event()

    def step(name):
        async def do():
            done.append(name)
            if name == "draw":
                await finish.wait()
            return name
        return do

    return done, finish, lambda: proxy.make_on_the_cards(step("prepare"), step("draw"), step("leave"))


async def _ask_the_model(priority):
    token = proxy._CURRENT_REQUEST_PRIORITY.set(priority)
    try:
        await proxy.ensure_sd_unloaded()
    finally:
        proxy._CURRENT_REQUEST_PRIORITY.reset(token)


@pytest.mark.asyncio
async def test_a_voice_does_not_wait_for_a_picture_which_is_drawn_again(drawing):
    done, finish, draw = drawing
    picture = asyncio.create_task(draw())
    await asyncio.sleep(0.01)
    background = asyncio.create_task(_ask_the_model(proxy.PRIORITY_LOW))
    await asyncio.sleep(0.01)
    assert done == ["draw"] and not background.done(), "background work waits for the picture"

    await asyncio.wait_for(_ask_the_model(proxy.PRIORITY_HIGH), timeout=2)

    assert done == ["draw", "leave"] and not picture.done()
    finish.set()
    assert await asyncio.wait_for(picture, timeout=2) == "draw"
    assert done == ["draw", "leave", "prepare", "draw"]
    assert not background.done(), "it waits until the picture is finished"
    background.cancel()


@pytest.mark.asyncio
async def test_a_picture_is_finished_after_a_few_interruptions(drawing):
    done, finish, draw = drawing
    picture = asyncio.create_task(draw())
    for _ in range(proxy.VOICE_BREAKS):
        await asyncio.wait_for(_ask_the_model(proxy.PRIORITY_VOICE), timeout=2)
        while done[-1] != "draw":
            await asyncio.sleep(0.01)
    late = asyncio.create_task(_ask_the_model(proxy.PRIORITY_VOICE))
    await asyncio.sleep(0.1)
    assert not late.done() and done.count("leave") == proxy.VOICE_BREAKS
    finish.set()
    assert await asyncio.wait_for(picture, timeout=2) == "draw"
    late.cancel()


@pytest.mark.asyncio
async def test_a_picture_nobody_waits_for_any_more_stops(drawing):
    """Closing the connection alone left the engine drawing for minutes, so it has to leave the cards."""
    done, _finish, draw = drawing
    picture = asyncio.create_task(draw())
    await asyncio.sleep(0.01)
    picture.cancel()
    with pytest.raises(asyncio.CancelledError):
        await picture
    assert done == ["draw", "leave"] and not proxy.backend_swap_lock.locked()


@pytest.mark.asyncio
async def test_also_after_the_last_interruption_a_picture_stops(drawing, monkeypatch):
    done, _finish, draw = drawing
    monkeypatch.setattr(proxy, "VOICE_BREAKS", 0)
    picture = asyncio.create_task(draw())
    await asyncio.sleep(0.01)
    picture.cancel()
    with pytest.raises(asyncio.CancelledError):
        await picture
    assert done == ["draw", "leave"]


@pytest.mark.asyncio
async def test_a_model_is_loaded_to_the_end_although_nobody_waits():
    loaded, go_on = [], asyncio.Event()

    async def load():
        await go_on.wait()
        loaded.append(True)

    work = asyncio.create_task(proxy._to_the_end(load()))
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    work.cancel()
    await asyncio.sleep(0.01)
    assert not work.done()
    go_on.set()
    with pytest.raises(asyncio.CancelledError):
        await work
    assert loaded == [True]


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["/v1/images/generations", "/v1/images/edits", "/v1/videos/generations", "/v1/audio/music"])
@pytest.mark.parametrize("by_name", [True, False])
async def test_whoever_leaves_or_presses_stop_ends_the_work(path, by_name):
    ended, sent, hang_up = [], [], asyncio.Event()

    async def works(scope, receive, send):
        try:
            await asyncio.sleep(30)
        finally:
            ended.append(True)

    async def receive():
        await hang_up.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        sent.append(message)

    scope = {"type": "http", "method": "POST", "path": path, "headers": [(b"x-stop-name", b"page-1")]}
    call = asyncio.create_task(proxy.EndWithCaller(works)(scope, receive, send))
    await asyncio.sleep(0.01)
    if by_name:
        assert (await proxy.admin_stop("somebody-else")) == {"stopped": False}
        assert (await proxy.admin_stop("page-1")) == {"stopped": True}
    else:
        hang_up.set()
    await asyncio.wait_for(call, timeout=2)
    assert ended == [True] and "page-1" not in proxy._named_callers
    # Who pressed Stop still waits for an answer; who hung up does not.
    assert [m.get("status") for m in sent if m["type"] == "http.response.start"] == ([499] if by_name else [])


@pytest.mark.asyncio
async def test_a_chat_goes_before_the_next_picture_and_not_after_the_whole_line(drawing, monkeypatch):
    """Ten pictures in line kept a workspace waiting for an hour; now it waits for one."""
    done, finish, draw = drawing
    proxy.active_sd_requests = 3  # one is drawn, two more are in line
    first = asyncio.create_task(draw())
    await asyncio.sleep(0.01)
    chat = asyncio.create_task(_ask_the_model(proxy.PRIORITY_NORMAL))
    background = asyncio.create_task(_ask_the_model(proxy.PRIORITY_LOW))
    await asyncio.sleep(0.05)
    assert done == ["draw"] and not chat.done(), "somebody who writes does not stop the picture"
    assert proxy.cards_busy_with() == "picture"
    finish.set()
    await first
    proxy.active_sd_requests = 2

    second = asyncio.create_task(proxy.let_people_go_first())
    await asyncio.wait_for(chat, timeout=2)
    assert not second.done() and proxy.cards_busy_with() is None
    proxy.active_requests["m"] = 1  # its answer is being written
    await asyncio.sleep(0.2)
    assert not second.done(), "the next picture waits for the answer"
    proxy.active_requests["m"] = 0
    await asyncio.wait_for(second, timeout=2)
    assert not background.done() and proxy.cards_busy_with() == "picture", "background work goes last"
    background.cancel()


@pytest.mark.asyncio
async def test_pictures_are_not_kept_waiting_for_ever_or_without_a_reason(drawing, monkeypatch):
    await asyncio.wait_for(proxy.let_people_go_first(), timeout=0.05)
    monkeypatch.setattr(proxy, "PEOPLE_TURN_S", 0.2)
    monkeypatch.setattr(proxy, "_people_waiting", 1)
    begun = asyncio.get_running_loop().time()
    await asyncio.wait_for(proxy.let_people_go_first(), timeout=2)
    assert asyncio.get_running_loop().time() - begun >= 0.2 and proxy._cards_lent_from is None


def test_every_graphics_service_gets_every_card_and_no_setting_changes_that() -> None:
    services = yaml.safe_load((ROOT / "docker-compose.yml").read_text())["services"]
    asked = {
        name: [
            device
            for wish in service.get("deploy", {}).get("resources", {}).get("reservations", {}).get("devices", [])
            for device in wish.get("device_ids", [])
        ]
        for name, service in services.items()
    }
    asked = {name: devices for name, devices in asked.items() if devices}
    assert {"llama-server", "llama-server-vision", "sd-server", "music-server", "audio-server"} <= set(asked)
    assert all(devices == ["nvidia.com/gpu=all"] for devices in asked.values()), asked


@pytest.mark.asyncio
@pytest.mark.parametrize("on_the_cards", [False, True])
async def test_a_camera_check_on_the_processor_leaves_the_picture_alone(monkeypatch, on_the_cards):
    """Guardian's picture reader runs on the processor and still threw a drawing off the cards (Dec 2026)."""
    clear = AsyncMock()
    entry = {"id": "eye", "status": {"value": "loaded"}}
    resolved = {"backend_model": "eye", "engine": "vision", "entry": entry, "manifest_path": "", "manifest": {}}
    monkeypatch.setattr(proxy, "resolve_router_model", AsyncMock(return_value=resolved))
    monkeypatch.setattr(proxy, "_is_healthy_for_engine", AsyncMock(return_value=True))
    monkeypatch.setattr(proxy, "record_model_loaded", AsyncMock())
    monkeypatch.setattr(proxy, "engine_uses_gpu", lambda _engine: on_the_cards)
    monkeypatch.setattr(proxy, "ensure_sd_unloaded", clear)

    assert (await proxy.ensure_model("eye"))["backend_model"] == "eye"

    assert clear.await_count == int(on_the_cards)
