"""The face of one photo in the place of the face in another (pictures of people who do not exist)."""
import asyncio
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
