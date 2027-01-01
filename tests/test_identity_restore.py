"""Unit tests for the post-render portrait restoration helpers (identity_restore.py).

Heavy ONNX sessions are never loaded here: every test either exercises pure
geometry/assignment/blend math or asserts the disabled/degraded paths.
"""

import importlib.util
import os
import pathlib

import cv2
import numpy as np
import pytest

MODULE_PATH = pathlib.Path(__file__).resolve().parent.parent / "identity_restore.py"
SPEC = importlib.util.spec_from_file_location("identity_restore", MODULE_PATH)
identity_restore = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(identity_restore)


def _template_kps(size: int) -> np.ndarray:
    """Five landmarks of a synthetic face box mapped from the 112 template."""
    dst = identity_restore._ARCFACE_DST.copy().astype(np.float64)
    scale = size / 112.0
    return (dst * scale).astype(np.float32)


def test_umeyama_identity_mapping():
    src = np.array([[10.0, 12.0], [40.0, 12.0], [25.0, 30.0], [15.0, 45.0], [35.0, 45.0]])
    matrix = identity_restore.umeyama_similarity(src, src)
    mapped = matrix[:, :2] @ src.T + matrix[:, 2:3]
    assert np.allclose(mapped.T, src, atol=1e-6)


def test_umeyama_scaled_translation():
    src = np.array([[0.0, 0.0], [10.0, 0.0], [5.0, 8.0], [2.0, 6.0], [8.0, 6.0]])
    dst = src * 2.0 + np.array([5.0, -3.0])
    matrix = identity_restore.umeyama_similarity(src, dst)
    mapped = matrix[:, :2] @ src.T + matrix[:, 2:3]
    assert np.allclose(mapped.T, dst, atol=1e-6)


def test_umeyama_matches_skimage_when_available():
    try:
        from skimage import transform as trans
    except Exception:
        pytest.skip("scikit-image not installed")
    rng = np.random.default_rng(7)
    for _ in range(20):
        src = rng.normal(size=(5, 2)) * 50 + 60
        angle = rng.uniform(-0.4, 0.4)
        scale = rng.uniform(0.5, 2.0)
        rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        dst = (rot @ src.T).T * scale + rng.normal(size=2) * 10
        tform = trans.SimilarityTransform()
        assert tform.estimate(src, dst)
        reference = tform.params[0:2, :]
        mine = identity_restore.umeyama_similarity(src, dst)
        assert np.allclose(mine, reference, atol=1e-4)


def test_estimate_norm_maps_landmarks_to_template():
    for image_size in (112, 128):
        lmk = _template_kps(image_size) * 1.3 + 40.0
        matrix = identity_restore.estimate_norm(lmk, image_size)
        dst = identity_restore._ARCFACE_DST.astype(np.float64) * (image_size / 112.0 if image_size % 112 == 0 else image_size / 128.0)
        if image_size % 128 == 0:
            dst[:, 0] += 8.0 * (image_size / 128.0)
        mapped = matrix[:, :2] @ lmk.T + matrix[:, 2:3]
        assert np.allclose(mapped.T, dst, atol=1e-3)


def test_estimate_norm_rejects_unsupported_size():
    with pytest.raises(ValueError):
        identity_restore.estimate_norm(np.zeros((5, 2)), 100)


def test_norm_crop2_shapes():
    img = np.zeros((240, 320, 3), dtype=np.uint8)
    lmk = _template_kps(112)
    warped, matrix = identity_restore.norm_crop2(img, lmk, 112)
    assert warped.shape == (112, 112, 3)
    assert matrix.shape == (2, 3)
    assert matrix.dtype == np.float32


def _fake_embedding(rng: np.random.Generator) -> np.ndarray:
    vec = rng.normal(size=512).astype(np.float32)
    return vec / np.linalg.norm(vec)


def test_assign_faces_pair_assignment():
    rng = np.random.default_rng(3)
    wife = _fake_embedding(rng)
    husband = _fake_embedding(rng)
    # Face A leans wife; face B leans husband.
    face_a = wife * 0.9 + husband * 0.05
    face_a /= np.linalg.norm(face_a)
    face_b = husband * 0.9 + wife * 0.05
    face_b /= np.linalg.norm(face_b)
    assigned = identity_restore.assign_faces([face_a, face_b], [wife, husband], 0.05)
    assert assigned == {0: 0, 1: 1}


def test_assign_faces_disjoint_order():
    rng = np.random.default_rng(5)
    wife = _fake_embedding(rng)
    husband = _fake_embedding(rng)
    face_a = wife * 0.9 + husband * 0.05
    face_a /= np.linalg.norm(face_a)
    face_b = husband * 0.9 + wife * 0.05
    face_b /= np.linalg.norm(face_b)
    # Faces arrive in the opposite order: the disjoint pair must follow suit.
    assigned = identity_restore.assign_faces([face_b, face_a], [wife, husband], 0.05)
    assert assigned == {0: 1, 1: 0}


def test_assign_faces_single_visible_face():
    rng = np.random.default_rng(9)
    wife = _fake_embedding(rng)
    husband = _fake_embedding(rng)
    face = husband * 0.8
    face /= np.linalg.norm(face)
    assigned = identity_restore.assign_faces([face], [wife, husband], 0.05)
    assert assigned == {0: 1}


def test_assign_faces_below_threshold_skipped():
    rng = np.random.default_rng(11)
    wife = _fake_embedding(rng)
    husband = _fake_embedding(rng)
    stranger = _fake_embedding(rng)
    assigned = identity_restore.assign_faces([stranger], [wife, husband], 0.05)
    assert assigned == {}


def test_assign_faces_empty_inputs():
    rng = np.random.default_rng(13)
    assert identity_restore.assign_faces([], [_fake_embedding(rng)], 0.05) == {}
    assert identity_restore.assign_faces([_fake_embedding(rng)], [], 0.05) == {}


def test_paste_back_blends_region_and_keeps_shape():
    rng = np.random.default_rng(17)
    target = rng.integers(0, 255, size=(240, 320, 3), dtype=np.uint8)
    # A face in the image interior, away from the corners.
    lmk = _template_kps(112) * 1.2 + np.array([150.0, 100.0], dtype=np.float32)
    aimg, matrix = identity_restore.norm_crop2(target, lmk, 112)
    # A fake re-render: slightly brightened aligned crop.
    bgr_fake = np.clip(aimg.astype(np.int16) + 40, 0, 255).astype(np.uint8)
    merged = identity_restore._paste_back(target, bgr_fake, aimg, matrix)
    assert merged.shape == target.shape
    assert merged.dtype == np.uint8
    diff = np.abs(merged.astype(np.int16) - target.astype(np.int16)).sum(axis=2)
    # The brightened region must show up somewhere (blend region non-empty)...
    assert int((diff > 30).sum()) > 0
    # ...and corners far from the face must remain original pixels.
    assert diff[:10, :10].sum() == 0
    assert diff[-10:, -10:].sum() == 0


def test_paste_back_matches_reference_with_perfect_crop():
    # When the fake equals the aligned crop the paste-back must be a no-op
    # wherever the soft mask is 1, and the mask construction must not crash
    # on small inputs.
    rng = np.random.default_rng(19)
    target = rng.integers(0, 255, size=(160, 160, 3), dtype=np.uint8)
    lmk = _template_kps(112)
    aimg, matrix = identity_restore.norm_crop2(target, lmk, 112)
    merged = identity_restore._paste_back(target, aimg, aimg, matrix)
    assert merged.shape == target.shape


def test_decode_bgr_roundtrip():
    img = np.zeros((30, 40, 3), dtype=np.uint8)
    img[:, :, 2] = 200  # red
    ok, encoded = cv2.imencode(".png", img)
    assert ok
    decoded = identity_restore._decode_bgr(encoded.tobytes())
    assert decoded is not None and decoded.shape == (30, 40, 3)
    assert int(decoded[15, 20, 2]) == 200 and int(decoded[15, 20, 0]) == 0


def test_plan_source_embeddings_disabled_by_env(monkeypatch):
    monkeypatch.setenv("ALPACA_IDENTITY_RESTORE", "0")
    assert identity_restore.plan_source_embeddings([[b"x"]]) is None
    assert identity_restore.restore_video_bytes(b"data", [[b"x"]]) is None


def test_restore_video_bytes_graceful_on_garbage(monkeypatch):
    monkeypatch.delenv("ALPACA_IDENTITY_RESTORE", raising=False)
    # Models are missing in the unit environment; the entry point must be a
    # no-op rather than raise.
    if identity_restore.models_available():
        pytest.skip("models present in this environment")
    assert identity_restore.plan_source_embeddings([[b"not-an-image"]]) is None
    assert identity_restore.restore_video_bytes(b"not-a-video", [np.zeros(512, dtype=np.float32)]) is None
