"""The face of one photo in the place of the face in another (pictures of people who do not exist)."""
import asyncio
import base64
import importlib.util
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageFilter

pytest.importorskip("cv2")

import face_swap

ROOT = Path(__file__).resolve().parent.parent
FACES = ROOT / "tests" / "fixtures" / "faces"


def photo(name, turn=0, size=None):
    picture = Image.open(FACES / f"{name}.jpg").convert("RGB")
    if turn:
        picture = picture.rotate(turn, Image.Resampling.BICUBIC, fillcolor=(120, 120, 120))
    if size:
        picture = picture.resize(size)
    out = BytesIO()
    picture.save(out, "PNG")
    return out.getvalue()


def pixels(data):
    return np.asarray(Image.open(BytesIO(data)).convert("RGB")).astype(float)


@pytest.mark.parametrize("base,face", [("office", "freckles"), ("freckles", "office"), ("park", "freckles")])
def test_the_new_face_takes_the_place_and_the_rest_stays(base, face):
    before, after = photo(base), face_swap.place_face(photo(base), photo(face))
    old, new = pixels(before), pixels(after)
    assert new.shape == old.shape
    eyes = face_swap.find_face(Image.open(BytesIO(before)))
    again = face_swap.find_face(Image.open(BytesIO(after)))
    between = abs(eyes[1] - eyes[0])
    assert max(abs(a - b) for a, b in zip(eyes, again, strict=True)) < between * 0.15
    changed = np.abs(new - old).max(axis=2) > 12
    middle = (eyes[0] + eyes[1]) / 2
    rows, columns = np.nonzero(changed)
    assert len(rows) > between * between / 4, "the face did not change"
    assert np.hypot(columns - middle.real, rows - middle.imag).max() < between * 2.2, "more than the face changed"


@pytest.mark.parametrize("turn", [-20, 10, 20, 30])
def test_a_tilted_head_gets_a_tilted_face(turn):
    straight = face_swap.find_face(Image.open(BytesIO(photo("office"))))
    tilted = photo("office", turn=turn)
    for picture in (tilted, face_swap.place_face(tilted, photo("freckles"))):
        left, right, _mouth = face_swap.find_face(Image.open(BytesIO(picture)))
        found = np.degrees(np.angle(straight[1] - straight[0]) - np.angle(right - left))
        assert abs(found - turn) < 4


@pytest.mark.parametrize("base,face,which", [("no_face", "office", "photo to edit"), ("office", "no_face", "second photo")])
def test_a_photo_without_a_face_is_named(base, face, which):
    with pytest.raises(face_swap.NoFaceError, match=which):
        face_swap.place_face(photo(base), photo(face))


def test_a_face_cut_off_at_the_edge_leaves_no_black_patch():
    whole = Image.open(FACES / "freckles.jpg").convert("RGB")
    left, right, _mouth = face_swap.find_face(whole)
    between = abs(right - left)
    cut = whole.crop((0, int(left.imag - between * 0.5), whole.width, whole.height))
    out = BytesIO()
    cut.save(out, "PNG")
    if face_swap.find_face(cut) is None:
        pytest.skip("the finder needs more of this face")
    after = pixels(face_swap.place_face(photo("office"), out.getvalue()))
    eyes = face_swap.find_face(Image.open(FACES / "office.jpg").convert("RGB"))
    middle = (eyes[0] + eyes[1]) / 2
    area = after[int(middle.imag - 40):int(middle.imag), int(middle.real) - 15:int(middle.real) + 15]
    assert area.mean() > 60


def test_the_model_gets_one_photo_with_the_new_face():
    spec = importlib.util.spec_from_file_location("alpaca_proxy_face", ROOT / "alpaca-proxy.py")
    proxy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(proxy)
    files = [("image[]", ("a.png", photo("office"), "image/png")), ("image[]", ("b.png", photo("freckles"), "image/png"))]
    sent, both = asyncio.run(proxy.put_the_face_in_place([*files, ("mask", ("m.png", b"m", "image/png"))]))
    assert both == (photo("freckles"), photo("office"))
    assert [key for key, _part in sent] == ["image", "mask"]
    assert sent[0][1][1] == face_swap.place_face(photo("office"), photo("freckles"))
    with pytest.raises(proxy.HTTPException) as refused:
        asyncio.run(proxy.put_the_face_in_place([("image[]", ("a.png", b"no picture", "image/png")), files[1]]))
    assert refused.value.status_code == 400


def test_the_smoothed_skin_becomes_the_persons_own_again():
    placed = face_swap.place_face(photo("office"), photo("freckles"))
    smooth = BytesIO()
    Image.open(BytesIO(placed)).filter(ImageFilter.GaussianBlur(3)).save(smooth, "JPEG", quality=95)
    done = face_swap.finish_face(smooth.getvalue(), photo("freckles"), photo("office"))
    assert Image.open(BytesIO(done)).format == "JPEG"
    eyes = face_swap.find_face(Image.open(BytesIO(placed)).convert("RGB"))
    between, middle = abs(eyes[1] - eyes[0]), (eyes[0] + eyes[1]) / 2
    x, y, r = int(middle.real), int(middle.imag + between * 0.5), int(between * 0.35)

    def detail(data):
        return float(np.abs(np.diff(pixels(data)[y - r:y + r, x - r:x + r], axis=1)).mean())

    assert detail(done) > detail(smooth.getvalue()) * 1.5
    assert face_swap.finish_face(photo("no_face"), photo("freckles"), photo("office")) == photo("no_face")


def test_hair_clothes_and_background_stay_as_they_were():
    before = pixels(photo("office"))
    redrawn = BytesIO()
    placed = face_swap.place_face(photo("office"), photo("freckles"))
    Image.fromarray((255 - pixels(placed)).astype(np.uint8)).save(redrawn, "PNG")  # as if the model changed everything
    after = pixels(face_swap.keep_the_photo(redrawn.getvalue(), photo("office")))
    height = before.shape[0]
    assert np.array_equal(after[: height // 20], before[: height // 20])
    assert np.array_equal(after[-height // 8:], before[-height // 8:])
    left, right, mouth = face_swap.find_face(Image.fromarray(before.astype(np.uint8)))
    x, y = int((left + right).real / 2), int((left + mouth).imag / 2)
    assert np.array_equal(after[y, x], 255 - pixels(placed)[y, x]), "the face itself is the retouched one"


def drawn(name, colour, *spots):
    """The photo with soft patches of a colour on the face, placed in distances between the eyes from their middle."""
    from PIL import ImageDraw

    picture = Image.open(BytesIO(photo(name))).convert("RGB")
    left, right, mouth = face_swap.find_face(picture)
    middle, between = (left + right) / 2, abs(right - left)
    mask = Image.new("L", picture.size)
    for across, below, wide, high in spots:
        x, y = middle.real + across * between, middle.imag + below * between
        ImageDraw.Draw(mask).ellipse([x - wide * between, y - high * between, x + wide * between, y + high * between], fill=255)
    picture.paste(colour, (0, 0), mask.filter(ImageFilter.GaussianBlur(0.05 * between)))
    out = BytesIO()
    picture.save(out, "PNG")
    return out.getvalue(), middle, between, abs(mouth - middle) / between


def test_a_beard_is_seen_and_comes_along_whole():
    _data, _middle, _between, down = drawn("office", (0, 0, 0))
    bearded, *_ = drawn("office", (40, 30, 25), (0, 1.5 * down, 1.0, 0.45 * down))
    picture = Image.open(BytesIO(bearded))
    assert face_swap._has_beard(np.asarray(picture), face_swap.find_face(picture))
    for name in ("office", "freckles"):
        clean = Image.open(BytesIO(photo(name))).convert("RGB")
        assert not face_swap._has_beard(np.asarray(clean), face_swap.find_face(clean)), name
    base = Image.open(BytesIO(photo("freckles")))
    left, right, mouth = face_swap.find_face(base)
    after, middle = pixels(face_swap.place_face(photo("freckles"), bearded)), (left + right) / 2
    side = middle + 1.6 * (mouth - middle) + 0.55 * (right - left)
    assert after[round(side.imag), round(side.real)].mean() < 0.6 * pixels(photo("freckles"))[round(side.imag), round(side.real)].mean()


@pytest.mark.parametrize("dimmer", [0.45, 0.7])
def test_a_face_from_a_dim_photo_is_as_bright_as_the_photo_it_goes_into(dimmer):
    dim = BytesIO()
    Image.fromarray((pixels(photo("freckles")) * dimmer).astype(np.uint8)).save(dim, "PNG")
    base = photo("office")
    left, right, mouth = face_swap.find_face(Image.open(BytesIO(base)))
    cheek = left + 0.5 * (mouth - (left + right) / 2)
    x, y, size = round(cheek.real), round(cheek.imag), max(3, round(abs(right - left) / 8))
    old, new = (pixels(p)[y - size:y + size, x - size:x + size].mean() for p in (base, face_swap.place_face(base, dim.getvalue())))
    assert new == pytest.approx(old, rel=0.2)


@pytest.mark.parametrize("base,face", [("office", "freckles"), ("freckles", "office"), ("park", "freckles")])
def test_both_heads_are_cut_out_alike(base, face):
    swap = face_swap.prepare_swap(photo(base), photo(face))
    pictures = [Image.open(BytesIO(data)) for data in (swap.target, swap.face, swap.mask)]
    assert {picture.size for picture in pictures} == {(face_swap.SWAP_SIDE, face_swap.SWAP_SIDE)}
    old, new = (face_swap.find_face(picture.convert("RGB")) for picture in pictures[:2])
    # The same spot and the same size, so the model has nothing to move.
    assert abs(sum(old) / 3 - sum(new) / 3) < 0.03 * face_swap.SWAP_SIDE
    assert abs(new[1] - new[0]) == pytest.approx(abs(old[1] - old[0]), rel=0.2)
    mask = np.asarray(pictures[2]) > 0
    for mark in old:
        assert mask[int(mark.imag), int(mark.real)]
    assert 0.05 < mask.mean() < 0.6
    # The photo the model reads shows the new face already, so that both pictures tell it the same.
    before, shown, face_ = pixels(swap.target), pixels(swap.shown), pixels(swap.face)
    x, y, r = int(sum(old).real / 3), int(sum(old).imag / 3), int(abs(old[1] - old[0]) * 0.4)
    spot = np.s_[y - r:y + r, x - r:x + r]
    assert np.abs(shown[spot] - face_[spot]).mean() < 0.2 * np.abs(shown[spot] - before[spot]).mean()
    assert np.abs(shown[mask == 0] - before[mask == 0]).mean() < 0.5
    # The model does not get to see the hair of the second photo, nor what is behind it.
    assert (np.asarray(pictures[1])[5, 5] == 128).all()


def test_only_the_face_is_drawn_and_all_else_stays_the_photo():
    before = pixels(photo("office"))
    swap = face_swap.prepare_swap(photo("office"), photo("freckles"))
    red = BytesIO()
    Image.new("RGB", (face_swap.SWAP_SIDE,) * 2, "red").save(red, "PNG")
    after = pixels(face_swap.put_back(swap, red.getvalue()))
    assert after.shape == before.shape
    x, y, side = swap.box
    # The square may reach past the photo.
    room = np.pad(np.zeros(before.shape[:2]), side)
    room[y + side:y + 2 * side, x + side:x + 2 * side] = swap.share
    share = room[side:-side, side:-side]
    assert np.array_equal(after[share < 0.001], before[share < 0.001])
    assert (after[share > 0.999] == (255, 0, 0)).all() and (share > 0.999).any()
    # The hair at the very top of the head is not touched.
    assert share[: before.shape[0] // 40].max() < 0.001
    assert Image.open(BytesIO(face_swap.put_back(swap, red.getvalue(), "JPEG"))).format == "JPEG"


def test_a_swap_says_which_photo_has_no_face():
    with pytest.raises(face_swap.NoFaceError, match="photo to edit"):
        face_swap.prepare_swap(photo("no_face"), photo("office"))
    with pytest.raises(face_swap.NoFaceError, match="second photo"):
        face_swap.prepare_swap(photo("office"), photo("no_face"))


def test_the_page_gets_a_drawn_face_when_the_add_on_is_there(monkeypatch, tmp_path):
    import json

    import httpx
    from fastapi.testclient import TestClient

    from tests.test_image_loras import FILE, proxy

    folder = tmp_path / "companions" / "lora"
    folder.mkdir(parents=True)
    notes = {"swap": {"change": "edit.face", "models": ["edit-2511"], "words": "face swap.", "with": ["fast"]},
             "fast": {"models": ["edit-2511"], "image_defaults": {"steps": 8, "cfg_scale": 1.0}}}
    for name, note in notes.items():
        (folder / f"{name}.safetensors").write_bytes(FILE)
        (folder / f"{name}.json").write_text(json.dumps(note))
    monkeypatch.setattr(proxy, "ROUTER_MODELS_DIR", str(tmp_path))
    models = [("other-edit-aio", "a", {}), ("qwen-image-edit-2511:q3", "b", {})]
    monkeypatch.setattr(proxy, "iter_all_sd_models", lambda: models)
    loaded, sent = [], []

    async def load(model, *_a, **_k):
        loaded.append(model)

    async def capabilities(*_a, **_k):
        return {"loras": []}

    class Engine:
        async def post(self, url, **kwargs):
            sent.append((url, kwargs["json"]))
            out = BytesIO()
            Image.new("RGB", (face_swap.SWAP_SIDE,) * 2, "red").save(out, "PNG")
            return httpx.Response(200, json={"images": [base64.b64encode(out.getvalue()).decode()]})

    monkeypatch.setattr(proxy, "ensure_sd_model_loaded", load)
    monkeypatch.setattr(proxy, "get_sd_capabilities", capabilities)
    monkeypatch.setattr(proxy, "client_sd_httpx", Engine())

    def ask(prompt, face="freckles"):
        return TestClient(proxy.app).post(
            "/v1/images/edits",
            data={"model": "other-edit-aio", "preset": "edit.face", "prompt": prompt, "seed": "7", "output_format": "jpeg"},
            files=[("image[]", ("a.png", photo("office"), "image/png")), ("image[]", ("b.png", photo(face), "image/png"))],
        )

    answer = ask("with a smile")
    assert answer.status_code == 200, answer.text
    body, (url, order) = answer.json(), sent[0]
    # The model that was taught it draws, and the answer says so.
    assert loaded[0] == body["model"] == "qwen-image-edit-2511:q3"
    assert url.endswith("/sdapi/v1/img2img") and body["preset"] == "edit.face" and body["seed"] == order["seed"] == 7
    assert order["prompt"] == "face swap. with a smile"
    assert (order["steps"], order["cfg_scale"], order["denoising_strength"]) == (8, 1.0, 1.0)
    assert [lora["path"] for lora in order["lora"]] == ["swap.safetensors", "fast.safetensors"]
    assert len(order["extra_images"]) == 2 and order["extra_images"][1] != order["init_images"][0]
    picture = Image.open(BytesIO(base64.b64decode(body["data"][0]["b64_json"])))
    assert picture.format == "JPEG" and picture.size == Image.open(BytesIO(photo("office"))).size

    # The words on the page's button say which photo is which; the engine has them the other way round.
    assert ask("Put the face from the second photo on the person in the first photo.").status_code == 200
    assert sent[1][1]["prompt"].strip() == "face swap."
    shown = {one["id"]: one["instruction"] for one in proxy._edit_recipe_summary()}
    assert "hair" in shown["edit.face"] and "2511" not in shown["edit.face"]
    refused = ask("", face="no_face")
    assert refused.status_code == 400 and "second photo" in refused.json()["detail"]
    assert len(sent) == 2


def test_a_head_that_fills_the_photo_is_not_cut_off():
    """A portrait taken close up: forehead and chin came back cut off in a straight line."""
    whole = Image.open(BytesIO(photo("park"))).convert("RGB")
    left, right, _mouth = face_swap.find_face(whole)
    between, middle = abs(right - left), (left + right) / 2
    near = whole.crop((round(middle.real - 1.3 * between), round(middle.imag - 1.6 * between),
                       round(middle.real + 1.3 * between), round(middle.imag + 2.6 * between)))
    data = BytesIO()
    near.save(data, "PNG")
    swap = face_swap.prepare_swap(data.getvalue(), photo("office"))
    assert swap.box[2] > near.width
    mask = pixels(swap.mask) > 0
    assert not mask[0].any() and not mask[:, 0].any() and not mask[:, -1].any()
    # Put back as it was, nothing in the photo moves.
    same = pixels(face_swap.put_back(swap, swap.target))
    assert same.shape == np.asarray(near).shape
    assert np.abs(same - np.asarray(near).astype(np.float32)).mean() < 1.5


def test_a_beard_is_found_only_on_a_face_that_has_one():
    """Dark hairs of the old beard were left beside the new jaw."""
    found = {}
    for name in ("park", "office"):
        picture = Image.open(BytesIO(photo(name))).convert("RGB")
        marks = face_swap.find_face(picture)
        found[name] = face_swap._beard(np.asarray(picture), marks).sum() / abs(marks[1] - marks[0]) ** 2
    assert found["park"] > 0.3 and found["office"] == 0


def test_the_new_tone_fades_out_where_the_photo_goes_on_below():
    """A dark face on a fair neck ended in a straight line across the chest."""
    whole = Image.open(BytesIO(photo("office"))).convert("RGB")
    longer = Image.new("RGB", (whole.width, whole.height + 900), whole.getpixel((whole.width // 2, whole.height - 1)))
    longer.paste(whole, (0, 0))
    data = BytesIO()
    longer.save(data, "PNG")
    swap = face_swap.prepare_swap(data.getvalue(), photo("park"))
    assert swap.box[1] + swap.box[2] < longer.height
    assert swap.share[-1].max() < 0.03
    target, shown = (np.asarray(Image.open(BytesIO(p)).convert("RGB")).astype(int) for p in (swap.target, swap.shown))
    assert np.abs(target[-20:] - shown[-20:]).max() <= 1
