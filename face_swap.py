"""Put the face from one photo in the place of the face in another.

An edit model that gets two photos copies one of them whole, or leaves the first
face as it was. So the face is placed here, turned and sized to match, and the
model only has to blend the edge.
"""
import cmath
import math
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

MODEL_FILE = Path(__file__).with_name("assets") / "face_detection_yunet_2023mar.onnx"
# The finder is most reliable on pictures of about this size.
_FINDER_SIDE = 1024
# How far the placed face reaches, in distances between the eyes, measured from the
# middle of the eyes: to each side, up, and down to just below the chin.
_REACH_SIDE, _REACH_UP, _REACH_DOWN = 1.0, 0.75, 1.52
# The chin lies this many times as far below the eyes as the mouth.
_CHIN = 1.95
# How much narrower the shape is at the chin.
_JAW = 0.3
_SOFT_EDGE = 0.09
# Share of the photo's own skin tone in the placed face; the rest stays the new person's.
_TONE = 0.6
# So much of a difference in brightness, as a logarithm, is the person's own skin at most.
_OWN_TONE = 0.1
# How much farther the shape reaches down for a beard.
_BEARD = 1.12


class NoFaceError(ValueError):
    """A photo without a face that can be used."""


def _open(data: bytes) -> Image.Image:
    return ImageOps.exif_transpose(Image.open(BytesIO(data))).convert("RGB")


def _marks_in(picture: Image.Image) -> tuple[complex, complex, complex] | None:
    finder = cv2.FaceDetectorYN.create(str(MODEL_FILE), "", picture.size, 0.7)
    _ok, faces = finder.detect(cv2.cvtColor(np.asarray(picture), cv2.COLOR_RGB2BGR))
    if faces is None or not len(faces):
        return None
    face = max(faces, key=lambda f: f[2] * f[3])
    left, right = sorted((complex(face[4], face[5]), complex(face[6], face[7])), key=lambda p: p.real)
    mouth = (complex(face[10], face[11]) + complex(face[12], face[13])) / 2
    # Too small, or seen from the side.
    return None if abs(right - left) < 8 else (left, right, mouth)


def find_face(picture: Image.Image) -> tuple[complex, complex, complex] | None:
    """Left eye, right eye and the middle of the mouth of the largest face, as seen in the picture."""
    scale = min(1.0, _FINDER_SIDE / max(picture.size))
    small = picture.resize((max(1, round(picture.width * scale)), max(1, round(picture.height * scale))))
    marks = _marks_in(small)
    if marks is None:
        return None
    # The finder sees a tilted head as less tilted than it is. So the picture is
    # straightened by what was found and measured again, until the eyes are level.
    middle, turned = complex(small.width, small.height) / 2, 0.0
    for _ in range(5):
        left_over = cmath.phase(marks[1] - marks[0])
        if abs(left_over) < math.radians(1):
            break
        turned += left_over
        straight = _marks_in(small.rotate(math.degrees(turned), Image.Resampling.BICUBIC, fillcolor=(127, 127, 127)))
        if straight is None:
            turned -= left_over
            break
        marks = straight
    back = cmath.exp(1j * turned)
    left, right, mouth = (((mark - middle) * back + middle) / scale for mark in marks)
    return left, right, mouth


def _light(picture: np.ndarray, skin: np.ndarray, across: np.ndarray, below: np.ndarray, between: float):
    """How the light lies on a face, all as logarithms: brightness (in the middle, and its slope across and down),
    the tint, and how uneven the tint is from place to place (blue shade, red sun).

    ``skin`` marks forehead, nose and cheeks: a beard says nothing about the light, nor do brows and eyes.
    """
    colours = np.log(picture + 4)
    bright = colours.mean(2)
    keep = skin > 0
    keep &= bright > np.quantile(bright[keep], 0.3)
    spots = np.stack([np.ones(keep.sum()), across[keep], below[keep]], axis=1)
    light = np.linalg.lstsq(spots, bright[keep], rcond=None)[0]
    tints = colours - bright[..., None]
    tint = tints[keep].mean(0)
    wide = max(1.0, 0.2 * between)
    share = cv2.GaussianBlur(keep.astype(np.float32), (0, 0), wide)[..., None]
    uneven = cv2.GaussianBlur((tints - tint) * keep[..., None], (0, 0), wide) / np.maximum(share, 0.05)
    return light, tint, uneven * cv2.GaussianBlur(skin, (0, 0), wide)[..., None]


def _has_beard(picture: np.ndarray, marks: tuple[complex, complex, complex]) -> bool:
    """Whether somewhere between lip and chin it is much darker than on the cheeks; lower down lies the shadow of the neck."""
    left, right, mouth = marks
    middle, between = (left + right) / 2, abs(right - left)
    down = mouth - middle
    size = max(2, round(0.12 * between))

    def bright(spot: complex) -> float:
        x, y = round(spot.real), round(spot.imag)
        patch = picture[max(0, y - size):y + size, max(0, x - size):x + size]
        return float(np.median(patch.mean(2))) if patch.size else 0.0

    cheeks = min(bright(left + 0.5 * down), bright(right + 0.5 * down))
    return min(bright(middle + step * down) for step in (1.35, 1.45, 1.55)) < 0.68 * cheeks


def place_face(photo: bytes, face: bytes, *, reach: float = 1.0, edge: float = _SOFT_EDGE, jaw: float = _JAW) -> bytes:
    """The photo with the other person's face in place of its largest face, as PNG.

    ``reach`` below 1 takes a smaller part of the face, ``edge`` is how soft it ends,
    ``jaw`` how much narrower it is at the chin.
    """
    base, other = _open(photo), _open(face)
    here, there = find_face(base), find_face(other)
    if here is None:
        raise NoFaceError("No face was found in the photo to edit. Use a photo where the face is seen from the front.")
    if there is None:
        raise NoFaceError("No face was found in the second photo. Use one where the face is seen from the front.")

    # Turn, size and move the other photo onto the face here. The size follows the eyes and
    # the way down to the mouth alike, so a long face is covered down to its chin.
    eyes_here, eyes_there = (here[0] + here[1]) / 2, (there[0] + there[1]) / 2
    down_here, down_there = abs(here[2] - eyes_here), abs(there[2] - eyes_there)
    turn = (there[1] - there[0]) / (here[1] - here[0])
    by_eyes = abs(turn)
    if down_here > 1 and down_there > 1:
        turn *= math.sqrt(by_eyes * min(max(down_there / down_here, by_eyes / 1.35), by_eyes * 1.35)) / by_eyes
    move = eyes_there - turn * eyes_here
    placed = other.transform(
        base.size, Image.Transform.AFFINE,
        (turn.real, -turn.imag, move.real, turn.imag, turn.real, move.imag), Image.Resampling.BICUBIC,
    )
    between = abs(here[1] - here[0])
    middle = eyes_here
    chin = max(_REACH_DOWN * between, _CHIN * down_here)
    tilt = math.atan2((here[1] - here[0]).imag, (here[1] - here[0]).real)

    rows, columns = np.mgrid[0:base.height, 0:base.width]
    dx, dy = columns - middle.real, rows - middle.imag
    along = dx * math.cos(tilt) + dy * math.sin(tilt)
    down = -dx * math.sin(tilt) + dy * math.cos(tilt)
    new, old = np.asarray(placed).astype(np.float32), np.asarray(base).astype(np.float32)
    # A beard runs along the whole jaw and below the chin: the shape must take it all in.
    if _has_beard(np.asarray(other), there):
        chin, jaw = chin * _BEARD, 0.0
    centre, half = (chin - _REACH_UP * between) / 2, (chin + _REACH_UP * between) / 2 * reach
    # Like a face, narrower toward the chin: beside the jaw there is hair or neck.
    side = _REACH_SIDE * reach * between * (1 - jaw * np.clip(down / chin, 0, 1) ** 2)
    oval = ((along / side) ** 2 + ((down - centre) / half) ** 2) <= 1
    # Never copy from outside the second photo: that would be a black patch.
    source_x = turn.real * columns - turn.imag * rows + move.real
    source_y = turn.imag * columns + turn.real * rows + move.imag
    oval &= (source_x >= 1) & (source_x < other.width - 1) & (source_y >= 1) & (source_y < other.height - 1)

    # The light of this photo on the new face: as bright, from the same side, and as even in tint.
    skin = (oval & (down < 0.75 * down_here)).astype(np.float32)
    (new_light, new_tint, new_uneven), (old_light, old_tint, old_uneven) = (
        _light(picture, skin, along / between, down / between, between) for picture in (new, old))
    # A little of a difference in brightness is the person's own; all beyond that is the light.
    lighter = old_light - new_light
    lighter[0] -= np.clip((1 - _TONE) * lighter[0], -_OWN_TONE, _OWN_TONE)
    spots = np.stack([np.ones_like(along), np.clip(along / between, -1, 1), np.clip(down / between, -1, 1)], axis=-1)
    change = (spots @ lighter)[..., None] + _TONE * (old_tint - new_tint)
    evener = 1 - min(1.0, float(old_uneven.std() / max(new_uneven.std(), 1e-3)))
    new = new * np.exp(np.clip(change - evener * new_uneven, -1.2, 1.2))

    soft = cv2.GaussianBlur(oval.astype(np.float32), (0, 0), max(1.0, edge * between))[..., None]
    result = np.clip(new * soft + old * (1 - soft), 0, 255).astype(np.uint8)
    out = BytesIO()
    Image.fromarray(result).save(out, "PNG")
    return out.getvalue()


def keep_the_photo(retouched: bytes, photo: bytes) -> bytes:
    """The retouched face in the untouched photo: hair, clothes and background exactly as they were.

    The model draws the whole picture again and gives a new face hair to match.
    """
    done, base = _open(retouched), _open(photo)
    if base.size != done.size:
        base = base.resize(done.size, Image.Resampling.LANCZOS)
    here = find_face(base)
    if here is None:
        return retouched
    middle, between, down = (here[0] + here[1]) / 2, abs(here[1] - here[0]), abs(here[2] - (here[0] + here[1]) / 2)
    tilt = cmath.phase(here[1] - here[0])
    rows, columns = np.mgrid[0:base.height, 0:base.width]
    dx, dy = columns - middle.real, rows - middle.imag
    along, below = dx * math.cos(tilt) + dy * math.sin(tilt), dy * math.cos(tilt) - dx * math.sin(tilt)
    now = find_face(done)
    beard = _has_beard(np.asarray(base), here) or (now is not None and _has_beard(np.asarray(done), now))
    up, low = 1.15 * between, (2.6 if beard else 2.4) * down
    oval = (along / (1.25 * between)) ** 2 + ((below - (low - up) / 2) / ((low + up) / 2)) ** 2 <= 1
    soft = cv2.GaussianBlur(oval.astype(np.float32), (0, 0), max(1.0, 0.22 * between))[..., None]
    out = BytesIO()
    Image.fromarray((np.asarray(done) * soft + np.asarray(base) * (1 - soft)).astype(np.uint8)).save(out, "PNG")
    return out.getvalue()


def finish_face(retouched: bytes, face: bytes, photo: bytes) -> bytes:
    """The person's own face once more inside the edge the model has blended, and around it the photo as it was.

    The model smooths skin: freckles, moles and lines were gone after its turn.
    """
    try:
        done = keep_the_photo(place_face(retouched, face, reach=0.84, edge=0.16, jaw=0.42), photo)
    except NoFaceError:
        return retouched
    kind = Image.open(BytesIO(retouched)).format or "PNG"
    if kind == "PNG":
        return done
    out = BytesIO()
    Image.open(BytesIO(done)).save(out, kind, quality=95)
    return out.getvalue()


# --- Drawing the face anew, for an engine with an add-on that was taught to swap faces ----------
#
# Both heads are cut out as the same square, the new face as large as the old one and in the same
# spot. The engine draws only inside a mask of the old face's skin, so the hair, the clothes and the
# background cannot change, and it cannot take one photo for the other (it did: Dec 2026).

#: Side of that square as the engine draws it.
SWAP_SIDE = 896
# How large the square is, in distances between the eyes.
_AROUND = 4.9
_PLAIN = 128
# How much skin the new face does not cover is blurred for the model, in distances between the eyes.
_BLUR = 0.16


@dataclass
class FaceSwap:
    """What the engine needs (PNG pictures) and what is needed to put its answer back."""

    target: bytes
    #: The same with the new face laid roughly over the old one: what the model reads.
    shown: bytes
    face: bytes
    mask: bytes
    photo: Image.Image
    box: tuple[int, int, int]
    share: np.ndarray
    side: int = SWAP_SIDE


def _png(picture: Image.Image) -> bytes:
    out = BytesIO()
    picture.save(out, "PNG")
    return out.getvalue()


def _cut(picture: Image.Image, x: float, y: float, side: float) -> Image.Image:
    """The square at x, y as the engine draws it; beyond the photo its edge goes on."""
    size = SWAP_SIDE / side
    half = (size - 1) / 2  # Pixels are matched by their middle, as put_back() does.
    turn = np.array([[size, 0, half - x * size], [0, size, half - y * size]], np.float32)
    how = cv2.INTER_AREA if side > SWAP_SIDE else cv2.INTER_CUBIC
    return Image.fromarray(cv2.warpAffine(
        np.asarray(picture), turn, (SWAP_SIDE, SWAP_SIDE), flags=how, borderMode=cv2.BORDER_REPLICATE))


def _round(size: float) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(size) | 1, int(size) | 1))


def _beard(picture: np.ndarray, marks: tuple[complex, complex, complex]) -> np.ndarray:
    """1 where a beard runs along the jaw, beside the face too; nothing on a face without one."""
    if not _has_beard(picture, marks):
        return np.zeros(picture.shape[:2], np.uint8)
    along, below, between, down = _on_face(picture.shape, marks)
    bright = cv2.GaussianBlur(picture, (0, 0), between / 40).astype(np.float32).mean(-1)
    cheeks = np.median(bright[(abs(along) < 0.6 * between) & (below > 0.35 * between) & (below < 0.75 * down)])
    jaw = (along / (1.4 * between)) ** 2 + ((below - 1.25 * down) / (1.25 * down)) ** 2 <= 1
    return (jaw & (below > 0.55 * down) & (bright < 0.72 * cheeks)).astype(np.uint8)


def _skin(picture: Image.Image, marks: tuple[complex, complex, complex]) -> np.ndarray:
    """1 on the face, and on the ears, the neck and the forehead: all that hangs together with it and has its colour.

    With a margin: this is where a face is drawn.
    """
    seen = np.asarray(picture)
    left, right, mouth = marks
    middle, between = (left + right) / 2, abs(right - left)
    down, tilt = abs(mouth - middle), cmath.phase(right - left)
    rows, columns = np.mgrid[0:picture.height, 0:picture.width]
    dx, dy = columns - middle.real, rows - middle.imag
    along, below = dx * math.cos(tilt) + dy * math.sin(tilt), dy * math.cos(tilt) - dx * math.sin(tilt)
    up, low = 0.95 * between, (2.35 if _has_beard(seen, marks) else 2.15) * down
    oval = (along / (1.12 * between)) ** 2 + ((below - (low - up) / 2) / ((low + up) / 2)) ** 2 <= 1

    colours = cv2.cvtColor(cv2.GaussianBlur(seen, (0, 0), between / 40), cv2.COLOR_RGB2LAB).astype(np.float32)
    core = (abs(along) < 0.8 * between) & (below > -0.45 * between) & (below < 0.8 * down)
    usual = np.median(colours[core], axis=0)
    away = np.abs(colours - usual)
    alike = (away[..., 1:].max(-1) < 13) & (away[..., 0] < 75)
    alike &= (abs(along) < 1.9 * between) & (below > -1.3 * between) & (below < 4.3 * down)
    skin = cv2.morphologyEx(alike.astype(np.uint8), cv2.MORPH_OPEN, _round(between / 10)) | oval.astype(np.uint8)
    skin |= _beard(seen, marks)
    _count, parts = cv2.connectedComponents(skin)
    skin = (parts == parts[int(middle.imag), int(middle.real)]).astype(np.uint8)
    skin = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, _round(between / 2.5))
    # No holes: a shine on the forehead is skin too.
    edges, _order = cv2.findContours(skin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(skin, edges, -1, 1, cv2.FILLED)
    return cv2.dilate(skin, _round(between / 8))


def _on_face(shape: tuple[int, ...], marks: tuple[complex, complex, complex]) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Where every pixel lies seen from the middle of the eyes: across and down the face, and the two measures of it."""
    middle, between = (marks[0] + marks[1]) / 2, abs(marks[1] - marks[0])
    rows, columns = np.mgrid[0:shape[0], 0:shape[1]]
    spot = (columns + 1j * rows - middle) * np.conj((marks[1] - marks[0]) / between)
    return spot.real, spot.imag, between, abs(marks[2] - middle)


def _tone(picture: np.ndarray, marks: tuple[complex, complex, complex]) -> np.ndarray:
    """The tone of a face, as a logarithm: of the skin under the eyes, above any beard."""
    along, below, between, down = _on_face(picture.shape, marks)
    return np.median(np.log(picture[(abs(along) < 0.6 * between) & (below > 0.35 * between) & (below < 0.75 * down)] + 4), axis=0)


def _is_skin(picture: np.ndarray, marks: tuple[complex, complex, complex]) -> np.ndarray:
    """Where the photo has the tone of its face; not on brows, eyes, lips, hair and beard."""
    away = cv2.GaussianBlur(np.log(picture + 4), (0, 0), abs(marks[1] - marks[0]) / 40) - _tone(picture, marks)
    return (abs(away.mean(-1)) < 0.5) & (np.ptp(away, axis=-1) < 0.35)


def _width(picture: np.ndarray, marks: tuple[complex, complex, complex]) -> float:
    """How wide the face is between eyes and mouth, in distances between the eyes."""
    along, below, between, down = _on_face(picture.shape, marks)
    level = (below > 0.35 * between) & (below < 0.8 * down) & (abs(along) < 1.6 * between)
    skin = _is_skin(picture, marks) & level
    sides = []
    for side in (along < 0, along > 0):
        steps = np.histogram(abs(along[skin & side]) / between, 32, (0, 1.6))[0]
        steps = steps / np.maximum(np.histogram(abs(along[level & side]) / between, 32, (0, 1.6))[0], 1)
        gone = np.flatnonzero((steps < 0.5) & (np.arange(32) > 12))
        sides.append(0.05 * (gone[0] if gone.size else 32))
    return float(sum(sides))


def _oval(shape: tuple[int, ...], marks: tuple[complex, complex, complex], beard: bool, side: float = 1.0) -> np.ndarray:
    """The face from the brows to the chin, narrower toward the chin like a face; 0 to 1, with a soft edge."""
    along, below, between, down = _on_face(shape, marks)
    chin = max(_REACH_DOWN * between, _CHIN * down) * (_BEARD if beard else 1)
    top = 0.8 * between
    wide = side * between * (1 - (0 if beard else _JAW) * np.clip(below / chin, 0, 1) ** 2)
    oval = (along / wide) ** 2 + ((below - (chin - top) / 2) / ((chin + top) / 2)) ** 2 <= 1
    return cv2.GaussianBlur(oval.astype(np.float32), (0, 0), _SOFT_EDGE * between)[..., None]


def _outline(picture: np.ndarray, marks: tuple[complex, complex, complex], shine: bool = False) -> np.ndarray:
    """1 where the person's skin or beard really is: not on hair beside the face, a collar or what is behind it.

    ``shine`` takes in all that is bright on the forehead; a wall beside a narrow head would be too.
    """
    along, below, between, down = _on_face(picture.shape, marks)
    near = (abs(along) < 1.9 * between) & (below > -1.3 * between) & (below < 4.3 * down)
    bare = cv2.morphologyEx((_is_skin(picture, marks) & near).astype(np.uint8), cv2.MORPH_OPEN, _round(between / 10))
    beard = _has_beard(picture, marks)
    inner = (_oval(picture.shape, marks, beard, 0.88)[..., 0] > 0.5).astype(np.uint8)
    # A shine on the forehead has another tone than the cheeks. Hair is darker, and grey hair is not smooth.
    light = np.log(picture + 4).mean(-1)
    spread = cv2.GaussianBlur(light**2, (0, 0), between / 25) - cv2.GaussianBlur(light, (0, 0), between / 25) ** 2
    bright = (light > _tone(picture, marks).mean() - 0.3) & (spread < 0.004)
    brow = (abs(along) < 0.95 * between) & (below < 0) & (below > -1.25 * between)
    whole = bare | inner | (shine & brow & bright).astype(np.uint8) | _beard(np.clip(picture, 0, 255).astype(np.uint8), marks)
    _count, parts = cv2.connectedComponents(whole)
    whole = (parts == parts[int(((marks[0] + marks[1]) / 2).imag), int(((marks[0] + marks[1]) / 2).real)]).astype(np.uint8)
    whole = cv2.morphologyEx(whole, cv2.MORPH_CLOSE, _round(between / 4))
    edges, _order = cv2.findContours(whole, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(whole, edges, -1, 1, cv2.FILLED)
    return whole


def _own(face: np.ndarray, marks: tuple[complex, complex, complex]) -> np.ndarray:
    """How much of each spot is this person's face: soft at the edge, and none of the hair or the collar."""
    between, beard = abs(marks[1] - marks[0]), _has_beard(face, marks)
    own = cv2.erode(_outline(face, marks), _round(between / 14))
    own = np.maximum(own, _oval(face.shape, marks, beard, 0.88)[..., 0] > 0.5).astype(np.float32)
    return _oval(face.shape, marks, beard) * cv2.GaussianBlur(own, (0, 0), between / 25)[..., None]


def _roughly(target: Image.Image, here: tuple, new: Image.Image, there: tuple, goes_on: bool = False) -> Image.Image:
    """The photo as the model reads it: the new face laid over the old one, which is gone.

    ``goes_on``: the photo has more below this square. The new tone fades out on the neck then; it ended
    in a straight line across the chest.

    With the old face in it the model now and then kept that one, and from a blurred one it guessed the
    same person again. It keeps what it sees here, so ears and neck stay sharp and only take the new tone.
    """
    seen, face = np.asarray(target).astype(np.float32), np.asarray(new).astype(np.float32)
    between, tone = abs(here[1] - here[0]), _tone(face, there)
    # Light and shade of the photo stay, on skin of the new tone.
    shade = np.log(seen + 4) - _tone(seen, here)
    bare = _is_skin(seen, here).astype(np.float32)
    wide = 0.3 * between
    smooth = cv2.GaussianBlur(shade * bare[..., None], (0, 0), wide)
    smooth /= np.maximum(cv2.GaussianBlur(bare, (0, 0), wide), 1e-3)[..., None]
    gone = _oval(seen.shape, here, _has_beard(seen, here), 1.12)
    old_beard = cv2.dilate(_beard(np.asarray(target), here), _round(between / 8)).astype(np.float32)
    gone = np.maximum(gone, cv2.GaussianBlur(old_beard, (0, 0), between / 30)[..., None])
    # A cheek in full sun would shine beside a face that was photographed indoors.
    # A neck is no lighter than the face above it: all of it gets darker, its folds and shadows stay.
    throat = (_on_face(seen.shape, here)[1] > 2 * _on_face(seen.shape, here)[3]).astype(np.float32)
    lit = shade[(throat > 0) & (bare > 0)]
    if len(lit) > 100:
        lower = cv2.GaussianBlur(throat, (0, 0), between / 8)[..., None]
        shade = shade - max(0.0, float(np.median(lit)) + 0.08) * lower
    light = 0.5 * np.minimum(smooth, 0.1) * gone + 0.8 * np.minimum(shade, 0.35) * (1 - gone)
    # Light and shade, but little of their colour: a white shine on fair skin is a grey patch on dark skin.
    light = 0.3 * light + 0.7 * light.mean(-1, keepdims=True)
    laid = np.exp(tone + light) - 4
    if goes_on:
        height, chin = len(seen), ((here[0] + here[1]) / 2).imag + 2 * (here[2] - (here[0] + here[1]) / 2).imag
        first, last = min(chin, 0.8 * height), 0.94 * height
        stays = np.clip((last - np.arange(height)) / (last - first), 0, 1)[:, None, None]
        stays = stays * stays * (3 - 2 * stays)
        laid = laid * stays + seen * (1 - stays)
    # Of the new photo only skin: its hair beside the face came along as a dark line.
    share = _own(face, there)
    laid = laid * (1 - share) + face * share
    room = cv2.GaussianBlur(_outline(seen, here, shine=True).astype(np.float32), (0, 0), between / 40)[..., None]
    return Image.fromarray(np.clip(laid * room + seen * (1 - room), 0, 255).astype(np.uint8))


def prepare_swap(photo: bytes, face: bytes) -> FaceSwap:
    """Everything the engine needs to draw the face of the second photo into the first one."""
    base, other = _open(photo), _open(face)
    here, there = find_face(base), find_face(other)
    if here is None:
        raise NoFaceError("No face was found in the photo to edit. Use a photo where the face is seen from the front.")
    if there is None:
        raise NoFaceError("No face was found in the second photo. Use one where the face is seen from the front.")
    middle, between = (here[0] + here[1]) / 2, abs(here[1] - here[0])
    # In a close-up the square is larger than the photo and reaches past it: a head without room around it
    # was cut off straight at the forehead and the chin.
    side = round(_AROUND * max(between, 0.9 * abs(here[2] - middle)))
    centre = middle + 0.45 * (here[2] - middle)

    def start(wanted: float, length: int) -> int:
        return round(min(max(wanted, min(0, length - side)), max(0, length - side)))

    x, y = start(centre.real - side / 2, base.width), start(centre.imag - side / 2, base.height)
    target, size = _cut(base, x, y, side), SWAP_SIDE / side
    here = tuple((mark - complex(x, y)) * size for mark in here)

    eyes_here, eyes_there = (here[0] + here[1]) / 2, (there[0] + there[1]) / 2
    size = math.sqrt(
        abs(here[1] - here[0]) / abs(there[1] - there[0]) * abs(here[2] - eyes_here) / abs(there[2] - eyes_there))
    # As wide as the head it goes on: a narrow face left a rim of the old one.
    wider = _width(np.asarray(target).astype(np.float32), here) / _width(np.asarray(other).astype(np.float32), there)
    size *= min(max(wider * abs(here[1] - here[0]) / abs(there[1] - there[0]) / size, 0.92), 1.2)
    corner = sum(there) / 3 - sum(here) / 3 / size
    new = _cut(other, corner.real, corner.imag, SWAP_SIDE / size)
    there = tuple((mark - corner) * size for mark in there)
    goes_on = y + side < base.height
    shown = _roughly(target, here, new, there, goes_on)
    # Without its hair: what the model saw of it came along, as a dark rim under grey or red hair.
    share = _own(np.asarray(new).astype(np.float32), there)
    new = Image.fromarray((np.asarray(new) * share + _PLAIN * (1 - share)).astype(np.uint8))

    # All that the new face or its tone was laid on is drawn anew.
    laid_on = _outline(np.asarray(target).astype(np.float32), here, shine=True)
    mask = _skin(target, here) | cv2.dilate(laid_on, _round(abs(here[1] - here[0]) / 8))
    soft = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), SWAP_SIDE / 160)
    if goes_on:
        soft *= np.clip((SWAP_SIDE - 1 - np.arange(SWAP_SIDE)) / (0.06 * SWAP_SIDE), 0, 1)[:, None].astype(np.float32)
    return FaceSwap(
        _png(target), _png(shown), _png(new), _png(Image.fromarray(mask * 255)), base, (x, y, side), cv2.resize(soft, (side, side)))


def put_back(swap: FaceSwap, drawn: bytes, kind: str = "PNG") -> bytes:
    """The whole photo with the drawn face in it; outside the mask it is the photo, untouched."""
    x, y, side = swap.box
    piece = np.asarray(_open(drawn).resize((side, side), Image.Resampling.LANCZOS)).astype(np.float32)
    whole, share = np.asarray(swap.photo).copy(), swap.share[..., None]
    # Only what lies within the photo: the square may reach past it.
    left, top = max(x, 0), max(y, 0)
    part = whole[top:y + side, left:x + side]
    inside = np.s_[top - y:top - y + part.shape[0], left - x:left - x + part.shape[1]]
    part[:] = np.rint(piece[inside] * share[inside] + part * (1 - share[inside])).astype(np.uint8)
    out = BytesIO()
    Image.fromarray(whole).save(out, kind, **({} if kind == "PNG" else {"quality": 95}))
    return out.getvalue()
