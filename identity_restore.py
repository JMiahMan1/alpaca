"""Post-render portrait restoration for generated media.

Some render pipelines drift the two recurring portrait subjects away from the
saved reference photos. This module re-renders each detected portrait region
back toward its assigned reference identity after generation, as a final
post-processing step:

1. Detect portrait regions per frame (YuNet landmarks via OpenCV).
2. Embed every region and every saved reference photo (ONNX recognizer).
3. Assign each region to the reference it most resembles, then re-render the
   region with the ONNX reenactment model and blend it back with the same
   soft-border mask the reference implementation uses.

Everything runs lazily on CPU inside the proxy container; when the model
files or onnxruntime are missing, every entry point degrades to a no-op so
media flows through untouched.

Committed naming is deliberately neutral; no scene or personal details live
in this file. Configuration comes from the environment at runtime.
"""

from __future__ import annotations

import contextlib
import io
import math
import os
import subprocess
import tempfile
import threading
from pathlib import Path

import cv2
import numpy as np

try:  # onnxruntime is optional: without it the module is a no-op.
    import onnxruntime as _ort
except Exception:  # pragma: no cover - depends on deployment image
    _ort = None

try:  # Pillow decodes odd formats and applies EXIF rotation.
    from PIL import Image as _PILImage
    from PIL import ImageOps as _PILImageOps
except Exception:  # pragma: no cover - Pillow ships in the proxy image
    _PILImage = None
    _PILImageOps = None


#: Model file names expected inside one flat model directory.
_MODEL_FILES = {
    "detector": "face_detection_yunet_2023mar.onnx",
    "embedder": "w600k_r50.onnx",
    "swapper": "inswapper_128.onnx",
    "emap": "identity_emap.npy",
}

#: Optional accuracy files: a stronger detector and a 106-landmark refiner.
_EXTRA_FILES = {
    "scrfd": "det_10g.onnx",
    "refiner": "2d106det.onnx",
    "gender": "genderage.onnx",
}

#: Optional swapper weights, keyed by swapper choice. The 256-px model keeps
#: facial structure truer on large close-up faces than the 128-px original.
_SWAP_FILES = {
    "inswapper": ("inswapper_128.onnx", 128),
    "hyperswap": ("hyperswap_1a_256.onnx", 256),
}

#: Optional portrait detail restorers, keyed by model choice.
_ENHANCE_FILES = {
    "gfpgan": "gfpgan_1.4.onnx",
    "gpen": "gpen_bfr_512.onnx",
}

#: Canonical model locations, in probe order.
_MODEL_DIRS = (
    Path("/router-models/companions/identity"),
    Path(__file__).resolve().parent / "assets",
)

#: Five-point portrait template (eyes, nose tip, mouth corners) for a 112 box.
_ARCFACE_DST = np.array(
    [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
     [41.5493, 92.3655], [70.7299, 92.2041]],
    dtype=np.float32,
)

_sessions: dict = {}
_sessions_lock = threading.Lock()


def _env_float(name: str, default: float) -> float:
    try:
        value = os.environ.get(name)
        return float(value) if value else default
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    try:
        value = os.environ.get(name)
        return int(value) if value else default
    except ValueError:
        return default


def _det_score() -> float:
    return _env_float("ALPACA_IDENTITY_DET_SCORE", 0.55)


def _detector_name() -> str:
    """Portrait detector choice: auto (scrfd when present), yunet or scrfd."""
    choice = (os.environ.get("ALPACA_IDENTITY_DETECTOR") or "auto").strip().lower()
    if choice in ("yunet", "scrfd"):
        return choice
    directory = _models_dir()
    if directory is not None and (directory / _EXTRA_FILES["scrfd"]).is_file():
        return "scrfd"
    return "yunet"


def _scrfd_score() -> float:
    return _env_float("ALPACA_IDENTITY_SCRFD_SCORE", 0.35)


def _refine_landmarks() -> bool:
    """Refine the five landmarks with the 106-point model when present."""
    if (os.environ.get("ALPACA_IDENTITY_REFINE_LANDMARKS") or "").strip().lower() in ("0", "false", "no", "off"):
        return False
    if os.environ.get("ALPACA_IDENTITY_REFINE_LANDMARKS") == "1":
        return True
    directory = _models_dir()
    return directory is not None and (directory / _EXTRA_FILES["refiner"]).is_file()


def _alpha_floor() -> float:
    return _env_float("ALPACA_IDENTITY_KPS_ALPHA_FLOOR", 0.4)


def _motion_span() -> float:
    """Eye-span multiple at which landmark motion disables smoothing."""
    return _env_float("ALPACA_IDENTITY_KPS_MOTION_SPAN", 0.25)


def _lock_frames() -> int:
    return max(0, _env_int("ALPACA_IDENTITY_LOCK_FRAMES", 6))


def _gate_debounce() -> int:
    return max(1, _env_int("ALPACA_IDENTITY_GATE_DEBOUNCE", 2))


def _det_side() -> int:
    return _env_int("ALPACA_IDENTITY_DET_SIDE", 960)


def _max_faces() -> int:
    return max(1, _env_int("ALPACA_IDENTITY_MAX_FACES", 3))


def _min_assign() -> float:
    """Similarity a face must reach before it may receive a spousal likeness.

    A real spouse in a reasonable pose scores well above this; a stranger
    or an invented extra person scores near zero. The floor is what stops
    an invented face from wearing a spousal likeness in couple scenes.
    """
    return _env_float("ALPACA_IDENTITY_MIN_ASSIGN", 0.25)


def _min_assign_solo() -> float:
    """Floor for solo scenes, where an invented partner is welcome.

    A solo scene may admit one companion: the other spouse. Any plausible
    face of the opposite sex may therefore wear that spouse's likeness, so
    the couple-scene floor does not apply here.
    """
    return _env_float("ALPACA_IDENTITY_MIN_ASSIGN_SOLO", 0.05)


def _group_sexes() -> list[int | None]:
    """Expected sex per reference group: 1 male, 0 female, None unchecked.

    Configured via ``ALPACA_IDENTITY_GROUP_SEX`` as a comma list like
    ``female,male``. When set, a face whose apparent sex contradicts the
    reference's expected sex is never assigned that reference, whatever
    the similarity claims - the strongest guard against an invented or
    mixed-up subject wearing a spousal face.
    """
    raw = os.environ.get("ALPACA_IDENTITY_GROUP_SEX", "")
    if not raw.strip():
        return []
    sexes: list[int | None] = []
    for part in raw.split(","):
        token = part.strip().lower()
        if token in ("male", "man", "m", "1"):
            sexes.append(1)
        elif token in ("female", "woman", "w", "f", "0"):
            sexes.append(0)
        else:
            sexes.append(None)
    return sexes


def _group_gate() -> float:
    return _env_float("ALPACA_IDENTITY_GROUP_GATE", 0.5)


def _start_weight() -> float:
    return _env_float("ALPACA_IDENTITY_START_WEIGHT", 0.75)


def _mode() -> str:
    return os.environ.get("ALPACA_IDENTITY_MODE", "full").strip().lower()


def _selective_enter() -> float:
    return _env_float("ALPACA_IDENTITY_SELECTIVE_ENTER", 0.55)


def _selective_exit() -> float:
    return _env_float("ALPACA_IDENTITY_SELECTIVE_EXIT", 0.68)


def _color_strength() -> float:
    return _env_float("ALPACA_IDENTITY_COLOR_STRENGTH", 0.0)


def _enhance_model() -> str:
    choice = os.environ.get("ALPACA_IDENTITY_ENHANCE_MODEL", "gfpgan").strip().lower()
    return choice if choice in _ENHANCE_FILES else "gfpgan"


def _enhance_strength() -> float:
    return _env_float("ALPACA_IDENTITY_ENHANCE_STRENGTH", 0.0)


def _enhance_strength_close() -> float:
    """Fixed strength for close-up scenes, chosen once per clip.

    On large faces the detail restorer re-textures most of the visible
    skin, which reads as artificial; a calmer strength keeps the close
    look natural. Staying constant within a clip preserves temporal
    stability.
    """
    return _env_float("ALPACA_IDENTITY_ENHANCE_STRENGTH_CLOSE", 0.0)


def _enhance_span_close() -> float:
    """Eye span in pixels above which a scene counts as close-up."""
    return _env_float("ALPACA_IDENTITY_ENHANCE_SPAN_CLOSE", 44.0)


def _swapper_name() -> str:
    choice = os.environ.get("ALPACA_IDENTITY_SWAPPER", "auto").strip().lower()
    if choice in _SWAP_FILES:
        return choice
    directory = _models_dir()
    if directory is not None and (directory / _SWAP_FILES["hyperswap"][0]).is_file():
        return "hyperswap"
    return "inswapper"


def _kps_alpha() -> float:
    """EMA factor for landmark smoothing across frames.

    The swapper is a deterministic function of the aligned crop, so a
    landmark that jitters one pixel re-synthesizes the whole 128px face
    texture; smoothing the landmarks smooths the texture with it.
    """
    return _env_float("ALPACA_IDENTITY_KPS_ALPHA", 0.8)


def _color_anchor() -> float:
    """EMA factor for the per-subject colour anchor across frames."""
    return _env_float("ALPACA_IDENTITY_COLOR_ANCHOR", 0.1)


def restore_enabled() -> bool:
    """False only when explicitly disabled or the models are unavailable."""
    if os.environ.get("ALPACA_IDENTITY_RESTORE", "1").strip().lower() in ("0", "false", "no", "off"):
        return False
    return models_available()


def models_available() -> bool:
    """True when every model file sits in one flat directory."""
    return _models_dir() is not None


def _models_dir() -> Path | None:
    override = os.environ.get("ALPACA_IDENTITY_MODELS_DIR")
    candidates = ([Path(override)] if override else []) + list(_MODEL_DIRS)
    for candidate in candidates:
        try:
            if all((candidate / name).is_file() for name in _MODEL_FILES.values()):
                return candidate
        except OSError:
            continue
    return None


def _cached(key: str, builder):
    """Lazily build and memoize a heavy session (double-checked lock)."""
    value = _sessions.get(key)
    if value is None:
        with _sessions_lock:
            value = _sessions.get(key)
            if value is None:
                value = builder()
                _sessions[key] = value
    return value


def _providers() -> list[str]:
    return ["CPUExecutionProvider"]


def _detector():
    if not restore_enabled():
        return None

    def build():
        return cv2.FaceDetectorYN.create(
            str(_models_dir() / _MODEL_FILES["detector"]),
            "",
            (320, 320),
            _det_score(),
            0.3,
            5000,
        )

    return _cached("detector", build)


def _scrfd_session():
    if _ort is None:
        return None
    directory = _models_dir()
    if directory is None or not (directory / _EXTRA_FILES["scrfd"]).is_file():
        return None

    def build():
        return _ort.InferenceSession(
            str(directory / _EXTRA_FILES["scrfd"]),
            providers=_providers(),
        )

    return _cached("scrfd", build)


def _refiner():
    if _ort is None:
        return None
    directory = _models_dir()
    if directory is None or not (directory / _EXTRA_FILES["refiner"]).is_file():
        return None

    def build():
        return _ort.InferenceSession(
            str(directory / _EXTRA_FILES["refiner"]),
            providers=_providers(),
        )

    return _cached("refiner", build)


def _distance_to_boxes(centers: np.ndarray, distance: np.ndarray) -> np.ndarray:
    """SCRFD distances around anchor centers into xyxy boxes."""
    boxes = np.empty((distance.shape[0], 4), dtype=np.float32)
    boxes[:, 0:2] = centers - distance[:, 0:2]
    boxes[:, 2:4] = centers + distance[:, 2:4]
    return boxes


def _distance_to_kps(centers: np.ndarray, distance: np.ndarray) -> np.ndarray:
    """SCRFD distances around anchor centers into five landmark points."""
    count = distance.shape[0]
    kps = np.empty((count, 5, 2), dtype=np.float32)
    for index in range(5):
        kps[:, index, 0] = centers[:, 0] + distance[:, index * 2]
        kps[:, index, 1] = centers[:, 1] + distance[:, index * 2 + 1]
    return kps


def _nms_boxes(boxes: np.ndarray, scores: np.ndarray, threshold: float) -> list[int]:
    """Greedy IoU suppression; returns kept row indices."""
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size:
        current = int(order[0])
        keep.append(current)
        if order.size == 1:
            break
        rest = order[1:]
        ix1 = np.maximum(x1[current], x1[rest])
        iy1 = np.maximum(y1[current], y1[rest])
        ix2 = np.minimum(x2[current], x2[rest])
        iy2 = np.minimum(y2[current], y2[rest])
        inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
        union = areas[current] + areas[rest] - inter
        overlap = inter / np.maximum(union, 1e-9)
        order = rest[overlap <= threshold]
    return keep


def _scrfd_flat(tensor: np.ndarray) -> np.ndarray:
    """One det_10g tensor as flat (anchors, channels), whichever rank arrived."""
    if tensor.ndim == 4 and tensor.shape[0] == 1:
        tensor = tensor[0]
    if tensor.ndim == 3:
        tensor = tensor.reshape(-1, tensor.shape[-1])
    return tensor


def _scrfd_stages(
    outputs: list, canvas: int,
) -> list[tuple[int, int, np.ndarray, np.ndarray, np.ndarray]]:
    """Pair the det_10g outputs per stride as (stride, cells, scores, boxes, kps).

    The exporter's tensor order and rank are not stable across builds and
    input shapes, so every output is recognised by its channel width
    instead of its position: 1 or 2 per anchor for scores, 4 or 8 for
    boxes and 10 or 20 for landmarks. The three tensors of one stride
    share an anchor count, and the stride follows from the fixed square
    canvas geometry, not from the list position.
    """
    tensors = [_scrfd_flat(o) for o in outputs]
    score_maps = [t for t in tensors if t.ndim == 2 and t.shape[1] in (1, 2)]
    box_maps = [t for t in tensors if t.ndim == 2 and t.shape[1] in (4, 8)]
    kps_maps = [t for t in tensors if t.ndim == 2 and t.shape[1] in (10, 20)]
    if len(score_maps) != 3 or len(box_maps) != 3 or len(kps_maps) != 3:
        raise ValueError("unexpected det_10g output layout")
    stages: list[tuple[int, int, np.ndarray, np.ndarray, np.ndarray]] = []
    for scores in score_maps:
        per_anchor = scores.shape[1]
        boxes = next(
            (m for m in box_maps if m.shape[0] == scores.shape[0] and m.shape[1] == 4 * per_anchor),
            None,
        )
        kps = next(
            (m for m in kps_maps if m.shape[0] == scores.shape[0] and m.shape[1] == 10 * per_anchor),
            None,
        )
        if boxes is None or kps is None:
            raise ValueError("det_10g stride tensors do not align")
        anchors = scores.shape[0]
        cells = next(
            (anchors // count for count in (1, 2, 3, 4)
             if anchors % count == 0 and math.isqrt(anchors // count) ** 2 == anchors // count),
            0,
        )
        if cells == 0:
            raise ValueError("det_10g anchor count is not a square grid")
        side = math.isqrt(cells)
        stages.append((max(1, canvas // side), side, scores, boxes, kps))
    return stages


def _scrfd_detect(bgr: np.ndarray) -> list[dict]:
    """Detect portraits with the SCRFD-10G stride pyramid (yields kps too)."""
    session = _scrfd_session()
    if session is None:
        return []
    height, width = bgr.shape[:2]
    side = max(height, width)
    # One fixed square canvas for every frame: the cached session always sees
    # the same input shape, which keeps its output layout stable.
    canvas = max(32, (_det_side() if _det_side() > 0 else 640) // 32 * 32)
    scale = min(1.0, canvas / float(side))
    det_img = cv2.resize(
        bgr,
        (max(1, round(width * scale)), max(1, round(height * scale))),
    )
    det_h, det_w = det_img.shape[:2]
    det_img = cv2.copyMakeBorder(
        det_img, 0, max(0, canvas - det_h), 0, max(0, canvas - det_w),
        cv2.BORDER_CONSTANT, value=(0, 0, 0),
    )
    blob = cv2.dnn.blobFromImage(
        det_img, 1.0 / 128.0, (canvas, canvas),
        (127.5, 127.5, 127.5), swapRB=True,
    )
    outputs = session.run(None, {session.get_inputs()[0].name: blob})
    faces: list[dict] = []
    thresh = _scrfd_score()
    for stride, side, scores, boxes, kps_offsets in _scrfd_stages(outputs, canvas):
        grid = np.stack(np.mgrid[:side, :side][::-1], axis=-1).astype(np.float32)
        per_cell = scores.shape[0] // (side * side)
        centers = (np.stack([grid] * per_cell, axis=1).reshape(-1, 2) + 0.5) * stride
        flat_scores = scores.reshape(-1)
        flat_boxes = _distance_to_boxes(centers, boxes.reshape(-1, 4))
        flat_kps = _distance_to_kps(centers, kps_offsets.reshape(-1, 10))
        keep = flat_scores > thresh
        if not keep.any():
            continue
        kept_boxes = flat_boxes[keep]
        kept_scores = flat_scores[keep]
        kept_kps = flat_kps[keep]
        for index in _nms_boxes(kept_boxes, kept_scores, 0.4):
            box = kept_boxes[index]
            faces.append(
                {
                    "kps": kept_kps[index].astype(np.float32),
                    "score": float(kept_scores[index]),
                    "area": float((box[2] - box[0]) * (box[3] - box[1])),
                    "box": np.rint(box).astype(int).tolist(),
                }
            )
    back = 1.0 / scale
    for face in faces:
        face["kps"] = face["kps"] * back
        face["box"] = [round(value * back) for value in face["box"]]
        face["area"] = float(face["area"] * back * back)
    return faces


def _embedder():
    if _ort is None:
        return None

    def build():
        return _ort.InferenceSession(
            str(_models_dir() / _MODEL_FILES["embedder"]),
            providers=_providers(),
        )

    return _cached("embedder", build)


def _swapper():
    if _ort is None:
        return None
    name = _swapper_name()
    file_name = _SWAP_FILES.get(name, _SWAP_FILES["inswapper"])[0]
    directory = _models_dir()
    if directory is None or not (directory / file_name).is_file():
        file_name = _SWAP_FILES["inswapper"][0]

    def build():
        return _ort.InferenceSession(
            str(directory / file_name),
            providers=_providers(),
        )

    return _cached(f"swapper:{name}", build)


def _emap() -> np.ndarray:
    def build():
        return np.load(_models_dir() / _MODEL_FILES["emap"]).astype(np.float32)

    return _cached("emap", build)


def _enhancer():
    """Portrait detail restorer session for the configured model, or None."""
    if _ort is None:
        return None
    name = _ENHANCE_FILES.get(_enhance_model())
    directory = _models_dir()
    if name is None or directory is None or not (directory / name).is_file():
        return None

    def build():
        return _ort.InferenceSession(
            str(directory / name),
            providers=_providers(),
        )

    return _cached(f"enhance:{_enhance_model()}", build)


# --------------------------------------------------------------------------
# Geometry: pure-numpy similarity transform replaces scikit-image at runtime.
# --------------------------------------------------------------------------


def umeyama_similarity(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """2x3 similarity transform mapping ``src`` points onto ``dst`` points."""
    src = np.asarray(src, dtype=np.float64).reshape(-1, 2)
    dst = np.asarray(dst, dtype=np.float64).reshape(-1, 2)
    mu_src = src.mean(axis=0)
    mu_dst = dst.mean(axis=0)
    src_c = src - mu_src
    dst_c = dst - mu_dst
    cov = dst_c.T @ src_c / len(src)
    u, d, vt = np.linalg.svd(cov)
    s = np.eye(2)
    if np.linalg.det(u @ vt) < 0:
        s[1, 1] = -1.0
    rot = u @ s @ vt
    var_src = float((src_c * src_c).sum()) / len(src)
    scale = float(np.trace(np.diag(d) @ s)) / max(var_src, 1e-12)
    trans = mu_dst - scale * (rot @ mu_src)
    matrix = np.zeros((2, 3), dtype=np.float64)
    matrix[:, :2] = scale * rot
    matrix[:, 2] = trans
    return matrix


def estimate_norm(lmk: np.ndarray, image_size: int = 112) -> np.ndarray:
    """2x3 matrix mapping five landmarks onto the portrait template."""
    lmk = np.asarray(lmk, dtype=np.float64).reshape(5, 2)
    if image_size % 112 == 0:
        ratio = float(image_size) / 112.0
        diff_x = 0.0
    elif image_size % 128 == 0:
        ratio = float(image_size) / 128.0
        diff_x = 8.0 * ratio
    else:
        raise ValueError(f"unsupported align size: {image_size}")
    dst = _ARCFACE_DST.astype(np.float64) * ratio
    dst[:, 0] += diff_x
    return umeyama_similarity(lmk, dst)


def norm_crop2(img: np.ndarray, lmk: np.ndarray, image_size: int = 112):
    """Aligned crop plus its transform, for warp-back blending."""
    matrix = estimate_norm(lmk, image_size).astype(np.float32)
    warped = cv2.warpAffine(img, matrix, (image_size, image_size), borderValue=0.0)
    return warped, matrix


# --------------------------------------------------------------------------
# Detection, embedding, assignment
# --------------------------------------------------------------------------


def _refine_kps(bgr: np.ndarray, box: list[int], kps: np.ndarray) -> np.ndarray:
    """Re-read the five landmarks from the 106-point model; fall back to input."""
    session = _refiner()
    if session is None:
        return kps
    try:
        x1, y1, x2, y2 = [float(value) for value in box]
        width = max(1.0, x2 - x1)
        height = max(1.0, y2 - y1)
        scale = 256.0 / (max(width, height) * 1.5)
        center_x = (x1 + x2) / 2.0
        center_y = (y1 + y2) / 2.0
        # Affine p' = scale * (p - center) + 128: face centered in a 256 box.
        matrix = np.array(
            [[scale, 0.0, 128.0 - scale * center_x],
             [0.0, scale, 128.0 - scale * center_y]],
            dtype=np.float32,
        )
        warp = cv2.warpAffine(bgr, matrix, (256, 256), borderValue=(0, 0, 0))
        blob = cv2.dnn.blobFromImage(
            warp, 1.0 / 128.0, (256, 256), (127.5, 127.5, 127.5), swapRB=True,
        )
        outputs = session.run(None, {session.get_inputs()[0].name: blob})
        points = (outputs[0][0].reshape(106, 2) + 1.0) * 128.0
        inverse = cv2.invertAffineTransform(matrix)
        original = points @ inverse[:, :2].T + inverse[:, 2]
        refined = np.array(
            [
                original[33:43].mean(axis=0),   # left eye
                original[87:97].mean(axis=0),   # right eye
                original[86],                   # nose tip
                original[52],                   # left mouth corner
                original[61],                   # right mouth corner
            ],
            dtype=np.float32,
        )
        if not np.all(np.isfinite(refined)):
            return kps
        return refined
    except Exception:
        return kps


def _gender_session():
    """Cached session for the apparent-sex classifier (1 male, 0 female)."""
    if _ort is None:
        return None

    def build():
        directory = _models_dir()
        if directory is None or not (directory / _EXTRA_FILES["gender"]).is_file():
            return None
        return _ort.InferenceSession(
            str(directory / _EXTRA_FILES["gender"]),
            providers=_providers(),
        )

    return _cached("gender", build)


def _face_sex(bgr: np.ndarray, box: list[int]) -> int | None:
    """Apparent sex of one face: 1 male, 0 female, None when unreadable.

    Mirrors the reference attribute pipeline exactly: a box-centered crop at
    ``96 / (max(w, h) * 1.5)`` scale, blob mean 127.5 scaled by 1/128 with
    channels swapped, decision from the first two output entries.
    """
    session = _gender_session()
    if session is None:
        return None
    try:
        x1, y1, x2, y2 = [float(value) for value in box]
        width = max(1.0, x2 - x1)
        height = max(1.0, y2 - y1)
        scale = 96.0 / (max(width, height) * 1.5)
        center_x = (x1 + x2) / 2.0
        center_y = (y1 + y2) / 2.0
        matrix = np.array(
            [[scale, 0.0, 48.0 - scale * center_x],
             [0.0, scale, 48.0 - scale * center_y]],
            dtype=np.float32,
        )
        warp = cv2.warpAffine(bgr, matrix, (96, 96), borderValue=(0, 0, 0))
        blob = cv2.dnn.blobFromImage(
            warp, 1.0 / 128.0, (96, 96), (127.5, 127.5, 127.5), swapRB=True,
        )
        pred = session.run(None, {session.get_inputs()[0].name: blob})[0][0]
        return int(np.argmax(pred[:2]))
    except Exception:
        return None


def _detect_faces(bgr: np.ndarray) -> list[dict]:
    """Faces of one frame as dicts of kps (5x2), score and bbox area."""
    faces: list[dict] = []
    if _detector_name() == "scrfd":
        # A broken or empty SCRFD read must never take the pipeline down:
        # fall back to the built-in YuNet detector instead.
        try:
            faces = _scrfd_detect(bgr)
        except Exception:
            faces = []
    if not faces:
        faces = _yunet_detect(bgr)
    if faces and _refine_landmarks():
        for face in faces:
            face["kps"] = _refine_kps(bgr, face["box"], face["kps"])
    return faces


def _yunet_detect(bgr: np.ndarray) -> list[dict]:
    detector = _detector()
    if detector is None:
        return []
    height, width = bgr.shape[:2]
    side = max(height, width)
    scale = 1.0
    det_img = bgr
    limit = _det_side()
    if limit > 0 and side > limit:
        scale = limit / float(side)
        det_img = cv2.resize(
            bgr,
            (max(1, round(width * scale)), max(1, round(height * scale))),
        )
    detector.setInputSize((det_img.shape[1], det_img.shape[0]))
    _retval, rows = detector.detect(det_img)
    faces: list[dict] = []
    if rows is None:
        return faces
    back = 1.0 / scale
    for row in rows:
        kps = row[4:14].reshape(5, 2).astype(np.float32) * back
        box = row[:4] * back
        faces.append(
            {
                "kps": kps,
                "score": float(row[14]),
                "area": float(box[2] * box[3]),
                "box": np.rint(box).astype(int).tolist(),
            }
        )
    return faces


def _embed(bgr: np.ndarray, kps: np.ndarray) -> np.ndarray | None:
    """L2-normalized 512-d descriptor of one portrait region."""
    session = _embedder()
    if session is None:
        return None
    warped, _matrix = norm_crop2(bgr, kps, 112)
    blob = cv2.dnn.blobFromImage(
        warped, 1.0 / 127.5, (112, 112), (127.5, 127.5, 127.5), swapRB=True
    )
    out_name = session.get_outputs()[0].name
    embedding = session.run([out_name], {session.get_inputs()[0].name: blob})[0].reshape(-1)
    norm = float(np.linalg.norm(embedding))
    if norm <= 0:
        return None
    return (embedding / norm).astype(np.float32)


def assign_faces(
    embeddings: list[np.ndarray],
    refs: list[np.ndarray],
    min_score: float = 0.05,
) -> dict[int, int]:
    """Map detected-region positions to reference indexes worth restoring.

    Two references: pick the disjoint pair maximizing summed similarity.
    Fewer confident matches fall back to the single best region/spouse pair
    so one visible subject still gets restored. References below
    ``min_score`` similarity are skipped rather than guessed.
    """
    best: dict[int, int] = {}
    if not embeddings or not refs:
        return best
    sims = np.zeros((len(embeddings), len(refs)), dtype=np.float32)
    for i, emb in enumerate(embeddings):
        for j, ref in enumerate(refs):
            sims[i, j] = float(np.dot(emb, ref))
    if len(refs) == 1:
        for i in range(len(embeddings)):
            if sims[i, 0] >= min_score:
                best[i] = 0
        return best
    pair_score = -1.0
    pair: tuple[int, int] | None = None
    for i in range(len(embeddings)):
        for j in range(len(embeddings)):
            if i == j:
                continue
            score = sims[i, 0] + sims[j, 1]
            if score > pair_score:
                pair_score = score
                pair = (i, j)
    if pair is not None and sims[pair[0], 0] >= min_score and sims[pair[1], 1] >= min_score:
        best[pair[0]] = 0
        best[pair[1]] = 1
        return best
    flat_best = -1.0
    flat = (-1, -1)
    for i in range(len(embeddings)):
        for j in range(len(refs)):
            if sims[i, j] > flat_best:
                flat_best = float(sims[i, j])
                flat = (i, j)
    if flat[0] >= 0 and flat_best >= min_score:
        best[flat[0]] = flat[1]
    return best


# --------------------------------------------------------------------------
# Reference embeddings from saved portrait groups
# --------------------------------------------------------------------------


def _decode_bgr(data: bytes) -> np.ndarray | None:
    if not data:
        return None
    if _PILImage is None:
        arr = np.frombuffer(data, np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)
    try:
        img = _PILImage.open(io.BytesIO(data))
        img = _PILImageOps.exif_transpose(img)
        if img.mode != "RGB":
            img = img.convert("RGB")
        rgb = np.asarray(img, dtype=np.uint8)
        return np.ascontiguousarray(rgb[:, :, ::-1])
    except Exception:
        arr = np.frombuffer(data, np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def _group_faces(images: list[bytes]) -> list[np.ndarray]:
    """Per-image portrait descriptors (largest face each) for one saved group."""
    embeddings: list[np.ndarray] = []
    for data in images:
        bgr = _decode_bgr(data)
        if bgr is None:
            continue
        faces = _detect_faces(bgr)
        if not faces:
            continue
        face = max(faces, key=lambda item: item["area"])
        embedding = _embed(bgr, face["kps"])
        if embedding is not None:
            embeddings.append(embedding)
    return embeddings


def _medoid(embeddings: list[np.ndarray]) -> np.ndarray:
    """Most-central descriptor (robust seed against mislabelled portraits)."""
    stack = np.stack(embeddings)
    if len(embeddings) == 1:
        return stack[0]
    sims = stack @ stack.T
    scores = (sims.sum(axis=1) - 1.0) / (len(embeddings) - 1)
    return stack[int(np.argmax(scores))]


def _group_embedding(images: list[bytes]) -> np.ndarray | None:
    """Identity-gated average across one saved portrait group.

    The group medoid seeds an identity gate: portraits too unlike the
    group's own centre are excluded before averaging, so one mislabelled
    photo cannot drag the descriptor toward a different person.
    """
    faces = _group_faces(images)
    if not faces:
        return None
    if len(faces) == 1:
        return faces[0]
    centre = _medoid(faces)
    gate = _group_gate()
    keep = [e for e in faces if float(np.dot(e, centre)) >= gate]
    if not keep:
        return centre
    mean = np.stack(keep).mean(axis=0)
    return mean / (np.linalg.norm(mean) + 1e-9)


def plan_source_embeddings(groups: list[list[bytes]]) -> list[np.ndarray] | None:
    """One representative descriptor per saved portrait group, or None.

    Groups are built independently (identity-gated average) and then
    cross-checked: a portrait closer to another group's centre than to its
    own is excluded, which keeps mixed-group photo sets from leaking one
    spouse's identity into the other's descriptor.
    """
    if not restore_enabled():
        return None
    group_faces: list[list[np.ndarray]] = []
    for group in groups or []:
        if not group:
            continue
        faces = _group_faces(group)
        if faces:
            group_faces.append(faces)
    if not group_faces:
        return None
    medoids = [_medoid(faces) for faces in group_faces]
    gate = _group_gate()
    refs: list[np.ndarray] = []
    for gi, faces in enumerate(group_faces):
        keep: list[np.ndarray] = []
        for emb in faces:
            own = float(np.dot(emb, medoids[gi]))
            if own < gate:
                continue
            if any(
                float(np.dot(emb, medoids[gj])) > own
                for gj in range(len(medoids))
                if gj != gi
            ):
                continue
            keep.append(emb)
        if not keep:
            refs.append(medoids[gi])
            continue
        mean = np.stack(keep).mean(axis=0)
        refs.append(mean / (np.linalg.norm(mean) + 1e-9))
    return refs or None


def identify_faces(
    image: bytes,
    references: dict[str, list[bytes]],
    min_score: float = 0.4,
    max_faces: int = 8,
) -> list[dict]:
    """Name the faces of one still photo against named reference photo groups.

    Returns one dict per detected face, largest first:
    ``{"box": [x, y, w, h], "score": detector score, "name": best match or
    None, "match": cosine to the matched reference}``.  Reference groups may
    hold several photos; the average of their face descriptors names the
    person.  Faces below ``min_score`` cosine stay unnamed.
    """
    frame = _decode_bgr(image)
    if frame is None:
        return []
    refs: list[tuple[str, np.ndarray]] = []
    for name, photos in references.items():
        embeddings = [
            emb
            for photo in photos or []
            if (decoded := _decode_bgr(photo)) is not None
            and (faces := _detect_faces(decoded))
            and (emb := _embed(decoded, max(faces, key=lambda f: f["area"])["kps"]))
            is not None
        ]
        if not embeddings:
            continue
        mean = np.stack(embeddings).mean(axis=0)
        refs.append((name, mean / (np.linalg.norm(mean) + 1e-9)))
    faces = sorted(_detect_faces(frame), key=lambda f: -f["area"])[: max(0, max_faces)]
    named: list[dict] = []
    for face in faces:
        embedding = _embed(frame, face["kps"])
        name = None
        match = 0.0
        if embedding is not None:
            for candidate, ref in refs:
                similarity = float(np.dot(embedding, ref))
                if similarity > match:
                    name, match = candidate, similarity
        if match < min_score:
            name, match = None, match
        named.append(
            {
                "box": face["box"],
                "score": face["score"],
                "name": name,
                "match": round(match, 4),
            }
        )
    return named


def build_reference_embeddings(
    groups: list[list[bytes]],
    start_image_bytes: bytes | None = None,
    start_weight: float | None = None,
) -> list[np.ndarray] | None:
    """Blend saved-group descriptors with the scene's own portrait faces.

    The start portrait (the image the scene was composed from) is the
    strongest anchor for the rendered look, so its faces lead the blend and
    the saved groups contribute the remaining weight. Start faces are paired
    to group descriptors by similarity, never by image position; when the
    start portrait has fewer faces than groups, unmatched groups keep their
    saved descriptor unchanged.
    """
    refs = plan_source_embeddings(groups)
    if refs is None:
        return None
    weight = _start_weight() if start_weight is None else max(0.0, float(start_weight))
    if not start_image_bytes or weight <= 0.0:
        return refs
    image = _decode_bgr(start_image_bytes)
    if image is None:
        return refs
    faces = _detect_faces(image)
    if not faces:
        return refs
    faces.sort(key=lambda item: item["area"], reverse=True)
    start_embs: list[np.ndarray] = []
    for face in faces:
        emb = _embed(image, face["kps"])
        if emb is not None:
            start_embs.append(emb)
    if not start_embs:
        return refs

    assignment = assign_faces(start_embs, refs, min_score=0.2)
    out = list(refs)
    for f_idx, g_idx in assignment.items():
        blended = weight * start_embs[f_idx] + (1.0 - weight) * refs[g_idx]
        out[g_idx] = blended / (np.linalg.norm(blended) + 1e-9)
    return out


# --------------------------------------------------------------------------
# Region re-render and paste-back (faithful to the reference implementation)
# --------------------------------------------------------------------------


def _paste_back(
    target: np.ndarray,
    bgr_fake: np.ndarray,
    aimg: np.ndarray,
    matrix: np.ndarray,
) -> np.ndarray:
    target_h, target_w = target.shape[:2]
    fake_diff = bgr_fake.astype(np.float32) - aimg.astype(np.float32)
    fake_diff = np.abs(fake_diff).mean(axis=2)
    fake_diff[:2, :] = 0
    fake_diff[-2:, :] = 0
    fake_diff[:, :2] = 0
    fake_diff[:, -2:] = 0
    inverse = cv2.invertAffineTransform(matrix)
    img_white = np.full((aimg.shape[0], aimg.shape[1]), 255, dtype=np.float32)
    bgr_fake = cv2.warpAffine(bgr_fake, inverse, (target_w, target_h), borderValue=0.0)
    img_white = cv2.warpAffine(img_white, inverse, (target_w, target_h), borderValue=0.0)
    fake_diff = cv2.warpAffine(fake_diff, inverse, (target_w, target_h), borderValue=0.0)
    img_white[img_white > 20] = 255
    fthresh = 10
    fake_diff[fake_diff < fthresh] = 0
    fake_diff[fake_diff >= fthresh] = 255
    img_mask = img_white
    mask_h_inds, mask_w_inds = np.where(img_mask == 255)
    mask_h = np.max(mask_h_inds) - np.min(mask_h_inds)
    mask_w = np.max(mask_w_inds) - np.min(mask_w_inds)
    mask_size = int(np.sqrt(mask_h * mask_w))
    k = max(mask_size // 10, 10)
    kernel = np.ones((k, k), np.uint8)
    img_mask = cv2.erode(img_mask, kernel, iterations=1)
    kernel = np.ones((2, 2), np.uint8)
    fake_diff = cv2.dilate(fake_diff, kernel, iterations=1)
    k = max(mask_size // 20, 5)
    kernel_size = (k, k)
    blur_size = tuple(2 * i + 1 for i in kernel_size)
    img_mask = cv2.GaussianBlur(img_mask, blur_size, 0)
    k = 5
    kernel_size = (k, k)
    blur_size = tuple(2 * i + 1 for i in kernel_size)
    fake_diff = cv2.GaussianBlur(fake_diff, blur_size, 0)
    img_mask /= 255
    fake_diff /= 255
    img_mask = np.reshape(img_mask, (img_mask.shape[0], img_mask.shape[1], 1))
    fake_merged = img_mask * bgr_fake + (1 - img_mask) * target.astype(np.float32)
    return fake_merged.astype(np.uint8)


def _lab_stats(bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-channel LAB mean and standard deviation of an image."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    return lab.mean(axis=(0, 1)), lab.std(axis=(0, 1))


def _match_color_stats(
    bgr_fake: np.ndarray,
    fake_mean: np.ndarray,
    fake_std: np.ndarray,
    target_mean: np.ndarray,
    target_std: np.ndarray,
    strength: float,
) -> np.ndarray:
    """Statistical LAB tone transfer toward pre-computed target statistics.

    Contrast moves fully toward the target's per-channel spread; the mean
    shift blends by ``strength`` so the crop keeps its own identity while
    adopting the scene's lighting.
    """
    if strength <= 0.0:
        return bgr_fake
    fake_lab = cv2.cvtColor(bgr_fake, cv2.COLOR_BGR2LAB).astype(np.float32)
    out = np.empty_like(fake_lab)
    for channel in range(3):
        fake_ch = fake_lab[..., channel]
        fake_std_ch = float(fake_std[channel])
        if fake_std_ch < 1e-3:
            out[..., channel] = fake_ch
            continue
        gain = min(max(float(target_std[channel]) / fake_std_ch, 0.5), 2.0)
        fake_mean_ch = float(fake_mean[channel])
        out[..., channel] = (fake_ch - fake_mean_ch) * gain + (
            fake_mean_ch + strength * (float(target_mean[channel]) - fake_mean_ch)
        )
    out = np.clip(out, 0, 255).astype(np.uint8)
    return cv2.cvtColor(out, cv2.COLOR_LAB2BGR)


def _match_color(bgr_fake: np.ndarray, aimg: np.ndarray, strength: float) -> np.ndarray:
    """Tone transfer whose target statistics come from one crop."""
    if strength <= 0.0:
        return bgr_fake
    fake_mean, fake_std = _lab_stats(bgr_fake)
    target_mean, target_std = _lab_stats(aimg)
    return _match_color_stats(bgr_fake, fake_mean, fake_std, target_mean, target_std, strength)


def _match_color_anchored(
    bgr_fake: np.ndarray,
    aimg: np.ndarray,
    strength: float,
    state: dict | None = None,
) -> np.ndarray:
    """Tone transfer toward a slowly-updated per-subject anchor.

    Matching against each frame's own statistics lets the tone drift with
    the scene; matching against an anchor that only eases toward the scene
    keeps a subject's colour steady across the clip. The anchor starts at
    the first matched frame and eases by ``_color_anchor()`` afterwards.
    """
    if strength <= 0.0:
        return bgr_fake
    fake_mean, fake_std = _lab_stats(bgr_fake)
    target_mean, target_std = _lab_stats(aimg)
    if state is not None:
        alpha = _color_anchor()
        if "mean" not in state:
            state["mean"] = target_mean.copy()
            state["std"] = target_std.copy()
        else:
            state["mean"] = (1.0 - alpha) * state["mean"] + alpha * target_mean
            state["std"] = (1.0 - alpha) * state["std"] + alpha * target_std
        target_mean = state["mean"]
        target_std = state["std"]
    return _match_color_stats(bgr_fake, fake_mean, fake_std, target_mean, target_std, strength)



def _enhance_crop(bgr_fake: np.ndarray, strength: float) -> np.ndarray:
    """Re-render portrait detail on a swapped crop with a restorer network.

    Follows the published face-restoration inference recipe: the crop is
    bicubic-upscaled to 512, normalized to the signed unit range, run through
    the model, mapped back, downscaled, and blended by ``strength`` so the
    scene's own texture is preserved where the restorer is not wanted. The
    blend keeps the swap's identity: full replacement re-imagines the face
    toward the restorer's training distribution, so ``strength`` stays a
    blend weight rather than a replacement flag.
    """
    if strength <= 0.0:
        return bgr_fake
    session = _enhancer()
    if session is None:
        return bgr_fake
    big = cv2.resize(bgr_fake, (512, 512), interpolation=cv2.INTER_CUBIC)
    rgb = big[:, :, ::-1].astype(np.float32) / 255.0
    blob = np.ascontiguousarray(((rgb - 0.5) / 0.5).transpose(2, 0, 1)[None].astype(np.float32))
    try:
        pred = session.run(["output"], {"input": blob})[0][0]
    except Exception:
        return bgr_fake
    out = np.clip(pred.transpose(1, 2, 0), -1.0, 1.0)
    out = (out + 1.0) / 2.0
    fake = (out * 255.0).round().astype(np.uint8)[:, :, ::-1]
    fake = cv2.resize(
        fake, (bgr_fake.shape[1], bgr_fake.shape[0]), interpolation=cv2.INTER_AREA
    )
    merged = fake.astype(np.float32) * strength + bgr_fake.astype(np.float32) * (1.0 - strength)
    return np.clip(merged, 0, 255).astype(np.uint8)


def _swap_one(
    target: np.ndarray,
    kps: np.ndarray,
    ref: np.ndarray,
    color_strength: float = 0.0,
    color_state: dict | None = None,
    enhance_strength: float | None = None,
) -> np.ndarray:
    session = _swapper()
    if session is None:
        return target
    name = _swapper_name()
    size = _SWAP_FILES.get(name, _SWAP_FILES["inswapper"])[1]
    aimg, matrix = norm_crop2(target, kps, size)
    blob = cv2.dnn.blobFromImage(aimg, 1.0 / 255.0, (size, size), (0.0, 0.0, 0.0), swapRB=True)
    # The 256-px swapper consumes the raw portrait embedding directly; only
    # the original 128-px swapper needs the external projection.
    latent = (
        ref.reshape(1, -1).astype(np.float32)
        if name == "hyperswap"
        else ref.reshape(1, -1) @ _emap()
    )
    norm = float(np.linalg.norm(latent))
    if norm <= 0:
        return target
    latent = (latent / norm).astype(np.float32)
    target_name = next(
        item.name for item in session.get_inputs() if len(item.shape) == 4
    )
    latent_name = next(
        item.name for item in session.get_inputs() if len(item.shape) == 2
    )
    out_name = next(
        item.name for item in session.get_outputs() if len(item.shape) == 4
    )
    pred = session.run([out_name], {target_name: blob, latent_name: latent})[0]
    img_fake = pred.transpose((0, 2, 3, 1))[0]
    bgr_fake = np.clip(255 * img_fake, 0, 255).astype(np.uint8)[:, :, ::-1]
    strength = _enhance_strength() if enhance_strength is None else enhance_strength
    bgr_fake = _enhance_crop(bgr_fake, strength)
    if color_strength > 0.0:
        bgr_fake = _match_color_anchored(bgr_fake, aimg, color_strength, color_state)
    return _paste_back(target, bgr_fake, aimg, matrix)


def _smooth_kps(current: np.ndarray, previous: np.ndarray | None, alpha: float) -> np.ndarray:
    """Ease landmarks toward their previous position across frames.

    A deterministic swapper re-synthesizes its whole 128px crop whenever
    the alignment moves, so landmarks that jitter a pixel make the face
    texture pulse. Blending this frame's landmarks with the slot's last
    smoothed landmarks keeps the crop steady. Returns ``current`` when
    there is no previous position or the shapes disagree.
    """
    if previous is None or previous.shape != current.shape:
        return current
    return (alpha * current + (1.0 - alpha) * previous).astype(np.float32)


def _motion_alpha(previous: np.ndarray | None, kps: np.ndarray) -> float:
    """Smoothing weight that relaxes toward passthrough during fast motion.

    A calm subject gets the full configured alpha; once the landmarks move a
    large fraction of the eye span in one frame, smoothing would lag the face
    and smear the swap, so the weight drops toward the floor.
    """
    if previous is None or previous.shape != kps.shape:
        return _kps_alpha()
    span = float(np.linalg.norm(kps[0] - kps[1]))
    if span <= 1e-6:
        return _kps_alpha()
    delta = float(np.abs(kps - previous).mean())
    ratio = min(1.0, (delta / span) / max(1e-6, _motion_span()))
    return _kps_alpha() + (_alpha_floor() - _kps_alpha()) * ratio


def _should_swap(confidence: float, ref_index: int, state: dict | None, force: bool = False) -> bool:
    """Sticky swap decision for selective mode.

    A subject starts swapping when its native confidence sits below the enter
    bar, so a face the generator already renders well is left untouched
    instead of being re-swapped frame by frame. ``state`` carries the
    per-reference swapping flags under ``swap``; None state or full mode
    means always swap.

    Once a slot swaps it keeps swapping for the rest of the clip: every later
    confidence reading belongs to the swapped face, not the generator's, so
    there is no honest signal for turning the swap off again.

    Two-frame debounce: a flip needs that many consecutive contrary frames so
    one blurry or glancing frame cannot pulse the texture. ``force`` (the
    opening frames) decides from the measurement right away instead of
    waiting out the debounce, while the reading is still the generator's own
    face.
    """
    if state is None or _mode() != "selective":
        return True
    swaps = state.setdefault("swap", {})
    votes = state.setdefault("votes", {})
    if force:
        votes.pop(ref_index, None)
        # Only an undecided or native (never swapped) slot may re-decide:
        # once a swap runs, the reading belongs to the swapped face and must
        # not unlatch it.
        if swaps.get(ref_index) is not True:
            swaps[ref_index] = confidence < _selective_enter()
        return swaps[ref_index]
    swapping = swaps.get(ref_index)
    if swapping is None:
        wanted = confidence < _selective_enter()
        swaps[ref_index] = wanted
        return wanted
    if swapping:
        # A face we chose to restore stays restored for the whole clip. The
        # confidence measured now belongs to the swapped face — it sits close
        # to the reference by construction — so re-evaluating it against the
        # exit bar would latch the swap off after a few frames, let the
        # generator's face seep back in, and start the swap again later. That
        # cycle is exactly the slow identity drift this mode exists to avoid.
        votes.pop(ref_index, None)
        return True
    wanted = confidence < _selective_enter()
    if wanted == swapping:
        votes.pop(ref_index, None)
        return swapping
    streak = int(votes.get(ref_index, 0)) + 1
    if streak >= _gate_debounce():
        votes.pop(ref_index, None)
        swaps[ref_index] = wanted
        return wanted
    votes[ref_index] = streak
    return swapping


def _clip_enhance_strength(first_frame: np.ndarray) -> float | None:
    """Pick the detail-restorer strength once for the whole clip.

    A close-up scene (large eye spans on the opening frame) gets the calmer
    close-up strength so large re-textured faces stay natural; everything
    else keeps the configured default. Returning None leaves the default in
    charge (feature off or the probe found no measurable face).
    """
    close = _enhance_strength_close()
    if close <= 0.0:
        return None
    spans = []
    try:
        for face in _detect_faces(first_frame):
            kps = face.get("kps")
            if kps is None or len(kps) < 2:
                continue
            spans.append(float(np.linalg.norm(kps[0] - kps[1])))
    except Exception:
        return None
    if not spans:
        return None
    if max(spans) >= _enhance_span_close():
        return close
    return None


def _restore_frame(
    frame: np.ndarray,
    refs: list[np.ndarray],
    state: dict | None = None,
    color_strength: float = 0.0,
    frame_index: int | None = None,
    enhance_strength: float | None = None,
    cast: str | None = None,
) -> np.ndarray:
    faces = _detect_faces(frame)
    if not faces:
        return frame
    faces = sorted(faces, key=lambda item: item["area"], reverse=True)[:_max_faces()]
    embeddings: list[np.ndarray | None] = [_embed(frame, face["kps"]) for face in faces]
    usable = [i for i, emb in enumerate(embeddings) if emb is not None]
    if not usable:
        return frame
    floor = _min_assign_solo() if cast in ("solo1", "solo2") else _min_assign()
    assigned = assign_faces([embeddings[i] for i in usable], refs, floor)
    if not assigned:
        return frame
    # Sex-locked pairing: a face whose apparent sex contradicts a reference's
    # expected sex can never wear that reference's likeness. This keeps every
    # restored pair one female and one male, and any surplus or invented face
    # stays a stranger instead of completing a spousal pair.
    sexes = _group_sexes()
    if any(expected is not None for expected in sexes):
        for position in list(assigned):
            face = faces[usable[position]]
            box = face.get("box")
            if not box:
                continue
            apparent = _face_sex(frame, box)
            if apparent is None:
                continue
            expected = sexes[assigned[position]] if assigned[position] < len(sexes) else None
            if expected is not None and apparent != expected:
                del assigned[position]
    locked = frame_index is not None and frame_index < _lock_frames()
    out = frame
    for position, ref_index in assigned.items():
        confidence = float(np.dot(embeddings[usable[position]], refs[ref_index]))
        if not _should_swap(confidence, ref_index, state, force=locked):
            continue
        face = faces[usable[position]]
        kps = face["kps"]
        if state is not None:
            kps_slots = state.setdefault("kps", {})
            kps = _smooth_kps(kps, kps_slots.get(ref_index), _motion_alpha(kps_slots.get(ref_index), kps))
            kps_slots[ref_index] = kps.copy()
            color_slots = state.setdefault("color", {})
            color_state = color_slots.setdefault(ref_index, {})
        else:
            color_state = None
        out = _swap_one(out, kps, refs[ref_index], color_strength, color_state, enhance_strength)
    return out


# --------------------------------------------------------------------------
# Whole-clip pipeline
# --------------------------------------------------------------------------


def restore_video_bytes(
    blob: bytes,
    refs: list[np.ndarray],
    keep_audio: bool = True,
    cast: str | None = None,
) -> bytes | None:
    """Re-render assigned portrait regions across a whole clip; H.264 MP4 out.

    ``cast`` selects the assignment floor: solo scenes (``solo1``/``solo2``)
    admit one invented companion wearing the opposite spouse's likeness, so
    they use the permissive floor; couple scenes keep the strict floor so
    no invented face can complete a spousal pair. Timing and fps are
    preserved; source audio is re-muxed when present and ``keep_audio`` is
    set. Returns None (leave the input untouched) when the clip cannot be
    decoded or ffmpeg is unavailable.
    """
    if not blob or not refs:
        return None
    if not shutil_which("ffmpeg"):
        return None
    with tempfile.TemporaryDirectory(prefix="alpaca-restore-") as tmp:
        src_path = Path(tmp) / "source.bin"
        src_path.write_bytes(blob)
        cap = cv2.VideoCapture(str(src_path))
        proc = None
        try:
            if not cap.isOpened():
                return None
            fps = float(cap.get(cv2.CAP_PROP_FPS))
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if fps <= 0 or width <= 0 or height <= 0 or frames <= 0:
                return None
            out_path = Path(tmp) / "restored.mp4"
            cmd = [
                "ffmpeg", "-y", "-loglevel", "error",
                "-f", "rawvideo", "-pix_fmt", "bgr24",
                "-s", f"{width}x{height}", "-r", f"{fps:.6f}", "-i", "pipe:0",
            ]
            if keep_audio:
                cmd += ["-i", str(src_path), "-map", "0:v:0", "-map", "1:a:0?",
                        "-c:a", "aac", "-b:a", "128k"]
            else:
                cmd += ["-map", "0:v:0", "-an"]
            if width % 2 or height % 2:
                cmd += ["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2"]
            cmd += ["-c:v", "libx264", "-preset", "fast", "-crf", "18",
                    "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_path)]
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            failures = 0
            state: dict = {"swap": {}, "kps": {}, "color": {}, "votes": {}}
            color_strength = _color_strength()
            ok, first_frame = cap.read()
            if not ok:
                return None
            clip_enhance = _clip_enhance_strength(first_frame)
            restored = _restore_frame(
                first_frame, refs, state, color_strength, 0,
                enhance_strength=clip_enhance, cast=cast,
            )
            frame_no = 1
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                restored = _restore_frame(
                    frame, refs, state, color_strength, frame_no,
                    enhance_strength=clip_enhance, cast=cast,
                )
                frame_no += 1
                try:
                    proc.stdin.write(restored.tobytes())
                    failures = 0
                except BrokenPipeError:
                    failures += 1
                    if failures > 1:
                        return None
            proc.stdin.close()
            stderr = proc.stderr.read() if proc.stderr else b""
            code = proc.wait()
            if code != 0:
                detail = stderr.decode("utf-8", "replace").strip()[-400:]
                if detail:
                    _log("restoration encoder failed (%s): %s", code, detail)
                return None
            return out_path.read_bytes()
        finally:
            cap.release()
            if proc is not None:
                if proc.stdin is not None and not proc.stdin.closed:
                    with contextlib.suppress(Exception):
                        proc.stdin.close()
                if proc.poll() is None:
                    with contextlib.suppress(Exception):
                        proc.kill()


def shutil_which(binary: str) -> str | None:
    import shutil

    return shutil.which(binary)


def _log(message: str, *args) -> None:
    try:
        import logging

        logging.getLogger(__name__).warning(message, *args)
    except Exception:  # pragma: no cover
        pass
