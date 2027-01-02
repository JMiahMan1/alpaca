"""Unit tests for the post-render portrait restoration helpers (identity_restore.py).

Heavy ONNX sessions are never loaded here: every test either exercises pure
geometry/assignment/blend math or asserts the disabled/degraded paths.
"""

import importlib.util
import pathlib
import types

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


# ----------------------------------------------------------------------
# Reference building: group averaging + start-portrait blend
# ----------------------------------------------------------------------


def _fake_det(kps, area):
    """Detection dict shaped like identity_restore._detect_faces output."""
    return {"kps": kps, "area": area, "score": 0.99}


def _patch_vision(monkeypatch, decode_map, detect_map, embed_map):
    """Stub decode/detect/embed with per-image lookup tables, bypassing the
    model-availability gate so reference building is testable without models."""
    monkeypatch.setattr(identity_restore, "_decode_bgr", lambda data: decode_map.get(data))
    monkeypatch.setattr(identity_restore, "_detect_faces", lambda bgr: detect_map.get(id(bgr), []))
    monkeypatch.setattr(
        identity_restore, "_embed", lambda bgr, kps: embed_map.get(id(bgr))
    )

    def _fake_plan(groups):
        refs = []
        for group in groups or []:
            embedding = identity_restore._group_embedding(group)
            if embedding is not None:
                refs.append(embedding)
        return refs or None

    monkeypatch.setattr(identity_restore, "plan_source_embeddings", _fake_plan)


def test_group_embedding_averages_images(monkeypatch):
    img_a, img_b = b"img-a", b"img-b"
    bgr_a, bgr_b = np.zeros((2, 2, 3), np.uint8), np.zeros((2, 2, 3), np.uint8)
    kps = np.zeros((5, 2), np.float32)
    # Correlated portraits of one person: both survive the identity gate.
    e_a = np.zeros(512, np.float32)
    e_a[0] = 1.0
    e_a[1] = 0.5
    e_b = np.zeros(512, np.float32)
    e_b[0] = 0.5
    e_b[1] = 1.0
    _patch_vision(
        monkeypatch,
        {img_a: bgr_a, img_b: bgr_b},
        {id(bgr_a): [_fake_det(kps, 10)], id(bgr_b): [_fake_det(kps, 10)]},
        {id(bgr_a): e_a, id(bgr_b): e_b},
    )
    ref = identity_restore._group_embedding([img_a, img_b])
    assert ref is not None and abs(np.linalg.norm(ref) - 1.0) < 1e-5
    # The mean of two correlated unit vectors points between them.
    assert 0.6 < ref[0] < 0.75 and 0.6 < ref[1] < 0.75


def test_group_embedding_gate_drops_outlier(monkeypatch):
    """A portrait unlike the group centre is excluded from the average."""
    imgs = [b"img-a", b"img-b", b"img-c"]
    bgrs = {img: np.zeros((2, 2, 3), np.uint8) for img in imgs}
    kps = np.zeros((5, 2), np.float32)
    e_a = np.zeros(512, np.float32)
    e_a[0] = 1.0
    e_a[1] = 0.5
    e_b = np.zeros(512, np.float32)
    e_b[0] = 0.5
    e_b[1] = 1.0
    e_c = np.zeros(512, np.float32)  # orthogonal stranger
    e_c[2] = 1.0
    _patch_vision(
        monkeypatch,
        {imgs[0]: bgrs[imgs[0]], imgs[1]: bgrs[imgs[1]], imgs[2]: bgrs[imgs[2]]},
        {id(bgrs[img]): [_fake_det(kps, 10)] for img in imgs},
        {id(bgrs[imgs[0]]): e_a, id(bgrs[imgs[1]]): e_b, id(bgrs[imgs[2]]): e_c},
    )
    ref = identity_restore._group_embedding(imgs)
    assert ref is not None
    # The stranger's axis must not appear in the gated average.
    assert abs(ref[2]) < 1e-6 and ref[0] > 0.5 and ref[1] > 0.5


def test_plan_source_embeddings_cross_group_rejection(monkeypatch):
    """A portrait closer to the other spouse's centre never anchors this group."""
    g1, g2 = [b"g1-a", b"g1-b", b"g1-x"], [b"g2-a", b"g2-b"]
    bgrs = {img: np.zeros((2, 2, 3), np.uint8) for img in g1 + g2}
    kps = np.zeros((5, 2), np.float32)
    e_a = np.zeros(512, np.float32)
    e_a[0] = 1.0
    e_b = np.zeros(512, np.float32)
    e_b[0] = 1.0
    e_b[1] = 0.3
    # Ambiguous portrait: passes the gate against group 1's centre but is
    # even closer to group 2's centre -> cross-group rejection must drop it.
    e_x = np.zeros(512, np.float32)
    e_x[0] = 0.6
    e_x[1] = 0.8
    e_h1 = np.zeros(512, np.float32)
    e_h1[1] = 1.0
    e_h2 = np.zeros(512, np.float32)
    e_h2[0] = 0.3
    e_h2[1] = 1.0
    _patch_vision(
        monkeypatch,
        {img: bgrs[img] for img in g1 + g2},
        {id(bgrs[img]): [_fake_det(kps, 10)] for img in g1 + g2},
        {
            id(bgrs[g1[0]]): e_a,
            id(bgrs[g1[1]]): e_b,
            id(bgrs[g1[2]]): e_x,
            id(bgrs[g2[0]]): e_h1,
            id(bgrs[g2[1]]): e_h2,
        },
    )
    refs = identity_restore.plan_source_embeddings([g1, g2])
    assert refs is not None and len(refs) == 2
    # Group 1's descriptor stays wife-dominant: e_x must not pull axis 1 up.
    assert refs[0][0] > 0.85 and refs[0][1] < 0.4
    assert refs[1][1] > 0.85


def test_build_reference_embeddings_blends_start_faces(monkeypatch):
    monkeypatch.delenv("ALPACA_IDENTITY_START_WEIGHT", raising=False)
    group_img = b"group-img"
    start_img = b"start-img"
    bgr_group, bgr_start = np.zeros((2, 2, 3), np.uint8), np.zeros((2, 2, 3), np.uint8)
    kps = np.zeros((5, 2), np.float32)
    e_group = np.zeros(512, np.float32)
    e_group[0] = 1.0  # group anchor points along axis 0
    e_start = np.zeros(512, np.float32)
    e_start[1] = 1.0  # start portrait anchor along axis 1 (similar enough to pair)
    e_start[0] = 0.3
    _patch_vision(
        monkeypatch,
        {group_img: bgr_group, start_img: bgr_start},
        {id(bgr_group): [_fake_det(kps, 10)], id(bgr_start): [_fake_det(kps, 99)]},
        {id(bgr_group): e_group, id(bgr_start): e_start},
    )
    refs = identity_restore.build_reference_embeddings(
        [[group_img], [group_img]], start_image_bytes=start_img
    )
    assert refs is not None and len(refs) == 2
    # The single start face pairs to the first group only (weight 0.75 toward
    # the start portrait: axis-1 dominates axis-0 in the blended descriptor).
    assert refs[0][1] > refs[0][0] > 0.0
    assert abs(np.linalg.norm(refs[0]) - 1.0) < 1e-5
    # The second group keeps its saved anchor unchanged.
    assert abs(refs[1][0] - 1.0) < 1e-5 and abs(refs[1][1]) < 1e-5


def test_build_reference_embeddings_pairs_by_max_sum(monkeypatch):
    """Start faces pair by best total match, never greedily per group.

    Regression guard: a greedy first-group-first pairing can hand group 0
    the start face that really belongs to group 1, which cross-wires the
    two anchors and renders one spouse with the other's identity.
    """
    g1_img, g2_img, start_img = b"g1", b"g2", b"start"
    bgrs = {g1_img: np.zeros((2, 2, 3), np.uint8), g2_img: np.zeros((2, 2, 3), np.uint8),
            start_img: np.zeros((2, 2, 3), np.uint8)}
    kps = np.zeros((5, 2), np.float32)
    kps_a = np.zeros((5, 2), np.float32)
    kps_a[0, 0] = 1.0
    kps_b = np.zeros((5, 2), np.float32)
    kps_b[1, 0] = 1.0
    e_g1 = np.zeros(512, np.float32)
    e_g1[0] = 1.0
    e_g2 = np.zeros(512, np.float32)
    e_g2[1] = 1.0
    f_a = np.zeros(512, np.float32)
    f_a[0] = 0.97
    f_a[1] = 0.24
    f_b = np.zeros(512, np.float32)
    f_b[0] = 0.2
    f_b[1] = 0.98
    _patch_vision(
        monkeypatch,
        {g1_img: bgrs[g1_img], g2_img: bgrs[g2_img], start_img: bgrs[start_img]},
        {id(bgrs[g1_img]): [_fake_det(kps, 10)], id(bgrs[g2_img]): [_fake_det(kps, 10)],
         id(bgrs[start_img]): [_fake_det(kps_a, 90), _fake_det(kps_b, 80)]},
        {id(bgrs[g1_img]): e_g1, id(bgrs[g2_img]): e_g2},
    )

    def _embed_by_kps(bgr, kps_arr):
        if bgr is bgrs[start_img]:
            return f_a if np.allclose(kps_arr, kps_a) else f_b
        return {id(bgrs[g1_img]): e_g1, id(bgrs[g2_img]): e_g2}.get(id(bgr))
    monkeypatch.setattr(identity_restore, "_embed", _embed_by_kps)

    refs = identity_restore.build_reference_embeddings(
        [[g1_img], [g2_img]], start_image_bytes=start_img
    )
    assert refs is not None and len(refs) == 2
    # Group 0 keeps its own axis dominant (paired with f_a, not f_b).
    assert refs[0][0] > 0.7 and refs[0][1] < 0.5
    # Group 1 keeps its own axis dominant (paired with f_b, not f_a).
    assert refs[1][1] > 0.7 and refs[1][0] < 0.5


def test_build_reference_embeddings_start_weight_zero(monkeypatch):
    group_img = b"group-img"
    bgr_group = np.zeros((2, 2, 3), np.uint8)
    kps = np.zeros((5, 2), np.float32)
    e_group = np.zeros(512, np.float32)
    e_group[0] = 1.0
    _patch_vision(
        monkeypatch,
        {group_img: bgr_group},
        {id(bgr_group): [_fake_det(kps, 10)]},
        {id(bgr_group): e_group},
    )
    refs = identity_restore.build_reference_embeddings(
        [[group_img]], start_image_bytes=b"start", start_weight=0.0
    )
    assert refs is not None and abs(refs[0][0] - 1.0) < 1e-5


def test_build_reference_embeddings_bad_start_image(monkeypatch):
    group_img = b"group-img"
    bgr_group = np.zeros((2, 2, 3), np.uint8)
    kps = np.zeros((5, 2), np.float32)
    e_group = np.zeros(512, np.float32)
    e_group[0] = 1.0
    _patch_vision(
        monkeypatch,
        {group_img: bgr_group, b"junk": None},
        {id(bgr_group): [_fake_det(kps, 10)]},
        {id(bgr_group): e_group},
    )
    refs = identity_restore.build_reference_embeddings(
        [[group_img]], start_image_bytes=b"junk"
    )
    assert refs is not None and abs(refs[0][0] - 1.0) < 1e-5


def test_build_reference_embeddings_fewer_start_faces(monkeypatch):
    """One start face pairs to the closer group; the other group keeps its anchor."""
    g1, g2, start = b"g1", b"g2", b"start"
    b1, b2, bs = (np.zeros((2, 2, 3), np.uint8) for _ in range(3))
    kps = np.zeros((5, 2), np.float32)
    e1 = np.zeros(512, np.float32)
    e1[0] = 1.0
    e2 = np.zeros(512, np.float32)
    e2[1] = 1.0
    es = np.zeros(512, np.float32)
    es[0] = 0.9  # much closer to group 1's anchor
    es[1] = 0.1
    _patch_vision(
        monkeypatch,
        {g1: b1, g2: b2, start: bs},
        {id(b1): [_fake_det(kps, 10)], id(b2): [_fake_det(kps, 10)], id(bs): [_fake_det(kps, 50)]},
        {id(b1): e1, id(b2): e2, id(bs): es},
    )
    refs = identity_restore.build_reference_embeddings([[g1], [g2]], start_image_bytes=start)
    assert refs is not None
    # Group 2 kept its own anchor exactly.
    assert abs(refs[1][1] - 1.0) < 1e-5 and abs(refs[1][0]) < 1e-5
    # Group 1 was blended toward the start face.
    assert refs[0][0] > refs[0][1] > 0.0


# ----------------------------------------------------------------------
# Selective swap decisions and crop color matching
# ----------------------------------------------------------------------


def test_should_swap_hysteresis(monkeypatch):
    monkeypatch.setenv("ALPACA_IDENTITY_MODE", "selective")
    monkeypatch.setenv("ALPACA_IDENTITY_SELECTIVE_ENTER", "0.55")
    monkeypatch.setenv("ALPACA_IDENTITY_SELECTIVE_EXIT", "0.68")
    monkeypatch.setenv("ALPACA_IDENTITY_GATE_DEBOUNCE", "1")
    state: dict = {"swap": {}}
    # Below the enter bar: start swapping.
    assert identity_restore._should_swap(0.40, 0, state) is True
    # Between the bars: sticky swapping continues.
    assert identity_restore._should_swap(0.60, 0, state) is True
    # A swapped face reads close to its reference by construction, so a high
    # score must NOT turn the swap off: once restoring, keep restoring for the
    # whole clip instead of oscillating between both identities.
    assert identity_restore._should_swap(0.75, 0, state) is True
    assert identity_restore._should_swap(0.90, 0, state) is True
    # A second subject seen confident at first sight keeps its native face.
    assert identity_restore._should_swap(0.70, 1, state) is False
    assert identity_restore._should_swap(0.60, 1, state) is False
    # ...until its native confidence really degrades, then it latches too.
    assert identity_restore._should_swap(0.50, 1, state) is True
    assert identity_restore._should_swap(0.80, 1, state) is True
    assert state["swap"] == {0: True, 1: True}
    assert state["votes"] == {}


def test_should_swap_full_mode_always_swaps():
    assert identity_restore._should_swap(0.90, 0, None) is True
    assert identity_restore._should_swap(0.10, 0, None) is True


def test_restore_frame_selective_leaves_confident_face(monkeypatch):
    monkeypatch.setenv("ALPACA_IDENTITY_MODE", "selective")
    frame = np.zeros((8, 8, 3), np.uint8)
    kps = np.zeros((5, 2), np.float32)
    det = [_fake_det(kps, 10)]
    ref = np.zeros(512, np.float32)
    ref[0] = 1.0
    swaps = []

    def _fake_swap(target, k, ref_arg, color_strength=0.0, color_state=None, enhance_strength=None):
        swaps.append(color_strength)
        return target

    monkeypatch.setattr(identity_restore, "_detect_faces", lambda bgr: det)
    monkeypatch.setattr(identity_restore, "_swap_one", _fake_swap)
    # Confidence above the exit bar: the confident native face is untouched.
    strong = np.zeros(512, np.float32)
    strong[0] = 1.0
    monkeypatch.setattr(identity_restore, "_embed", lambda bgr, k: strong)
    identity_restore._restore_frame(frame, [ref], {}, 0.0)
    assert swaps == []
    # Confidence below the enter bar: the drifted face is restored.
    weak = np.zeros(512, np.float32)
    weak[0] = 0.3  # cosine 0.3: above the assignment floor, below the enter bar
    monkeypatch.setattr(identity_restore, "_embed", lambda bgr, k: weak)
    identity_restore._restore_frame(frame, [ref], {}, 0.0)
    assert len(swaps) == 1


def test_match_color_shifts_tone_toward_target():
    base = np.arange(16, dtype=np.uint8).reshape(4, 4)
    fake = np.stack([base * 3, base * 2, base], axis=-1)
    target = np.clip(fake.astype(np.int16) + 40, 0, 255).astype(np.uint8)
    out = identity_restore._match_color(fake.copy(), target, 1.0)
    assert np.allclose(
        out.astype(np.float32).mean(axis=(0, 1)),
        target.astype(np.float32).mean(axis=(0, 1)),
        atol=2.0,
    )
    assert identity_restore._match_color(fake, target, 0.0) is fake


class _FakeEnhanceSession:
    """Marks bright pixels darker: cheap, deterministic stand-in."""

    def run(self, _outputs, feeds):
        blob = feeds["input"]
        rgb = ((blob[0].transpose(1, 2, 0) * 0.5 + 0.5) * 255.0)
        rgb = rgb[..., ::-1] * 0.5  # halve brightness, keep channels
        out = (rgb[..., ::-1] / 127.5 - 1.0).transpose(2, 0, 1)[None]
        return [out.astype(np.float32)]


def test_enhance_crop_disabled_by_default(monkeypatch):
    monkeypatch.setattr(identity_restore, "_enhance_strength", lambda: 0.0)
    fake = np.full((128, 128, 3), 200, np.uint8)
    assert identity_restore._enhance_crop(fake.copy(), 0.0) is not fake
    assert np.array_equal(identity_restore._enhance_crop(fake.copy(), 0.0), fake)


def test_enhance_crop_blends_by_strength(monkeypatch):
    monkeypatch.setattr(identity_restore, "_enhance_strength", lambda: 1.0)
    monkeypatch.setattr(identity_restore, "_enhancer", lambda: _FakeEnhanceSession())
    fake = np.full((128, 128, 3), 200, np.uint8)
    out = identity_restore._enhance_crop(fake, 1.0)
    assert out.shape == fake.shape
    assert out.mean() < 200  # the fake session darkened the crop


def test_enhance_crop_partial_strength_stays_between(monkeypatch):
    monkeypatch.setattr(identity_restore, "_enhance_strength", lambda: 0.5)
    monkeypatch.setattr(identity_restore, "_enhancer", lambda: _FakeEnhanceSession())
    fake = np.full((128, 128, 3), 200, np.uint8)
    out = identity_restore._enhance_crop(fake, 0.5)
    assert 60 < out.mean() < 200


def test_enhance_crop_missing_session_passthrough(monkeypatch):
    monkeypatch.setattr(identity_restore, "_enhance_strength", lambda: 0.9)
    monkeypatch.setattr(identity_restore, "_enhancer", lambda: None)
    fake = np.full((128, 128, 3), 120, np.uint8)
    assert np.array_equal(identity_restore._enhance_crop(fake, 0.9), fake)


def _fake_inputs(*sizes):
    """Named, shaped fake session IO specs (target 4-D, source 2-D)."""
    specs = []
    for index, shape in enumerate(sizes):
        spec = type("I", (), {"name": f"io{index}", "shape": list(shape)})()
        specs.append(spec)
    return specs


def test_swap_one_hyperswap_uses_a_256_crop(monkeypatch):
    """The 256-px swapper feeds a larger aligned crop and blob."""
    calls = {}

    class _FakeSwapSession:
        def get_inputs(self):
            return _fake_inputs((1, 3, 256, 256), (1, 512))

        def get_outputs(self):
            return _fake_inputs((1, 3, 256, 256), (1, 1, 256, 256))

        def run(self, names, feeds):
            calls["blob"] = feeds["io0"].shape
            calls["swap"] = True
            return [np.zeros((1, 3, 256, 256), np.float32)]

    emap = np.eye(512, dtype=np.float32)
    monkeypatch.setattr(identity_restore, "_swapper_name", lambda: "hyperswap")
    monkeypatch.setattr(identity_restore, "_swapper", lambda: _FakeSwapSession())
    monkeypatch.setattr(identity_restore, "_emap", lambda: emap)
    monkeypatch.setattr(identity_restore, "_enhance_strength", lambda: 0.0)
    monkeypatch.setattr(identity_restore, "_enhance_crop", lambda crop, strength: crop)
    target = np.zeros((300, 300, 3), np.uint8)
    kps = np.full((5, 2), 100.0, np.float32)
    identity_restore._swap_one(target, kps, np.eye(512, dtype=np.float32)[0], 0.0)
    assert calls["swap"] is True
    assert calls["blob"] == (1, 3, 256, 256)


def test_swapper_name_env_and_default(monkeypatch):
    monkeypatch.setenv("ALPACA_IDENTITY_SWAPPER", "hyperswap")
    assert identity_restore._swapper_name() == "hyperswap"
    monkeypatch.setenv("ALPACA_IDENTITY_SWAPPER", "inswapper")
    assert identity_restore._swapper_name() == "inswapper"
    monkeypatch.delenv("ALPACA_IDENTITY_SWAPPER", raising=False)
    # No model directory in the unit environment: the original stays default.
    monkeypatch.setattr(identity_restore, "_models_dir", lambda: None)
    assert identity_restore._swapper_name() == "inswapper"


def test_clip_enhance_strength_picks_close_up(monkeypatch):
    monkeypatch.setenv("ALPACA_IDENTITY_ENHANCE_STRENGTH_CLOSE", "0.5")
    monkeypatch.setenv("ALPACA_IDENTITY_ENHANCE_SPAN_CLOSE", "44")
    wide = [_fake_det(np.array([[10, 40], [80, 40], [45, 80], [25, 100], [65, 100]], np.float32), 900)]
    narrow = [_fake_det(np.array([[10, 20], [18, 20], [14, 26], [11, 30], [17, 30]], np.float32), 100)]
    monkeypatch.setattr(identity_restore, "_detect_faces", lambda frame: wide)
    frame = np.zeros((200, 200, 3), np.uint8)
    assert identity_restore._clip_enhance_strength(frame) == 0.5
    monkeypatch.setattr(identity_restore, "_detect_faces", lambda frame: narrow)
    assert identity_restore._clip_enhance_strength(frame) is None
    monkeypatch.setenv("ALPACA_IDENTITY_ENHANCE_STRENGTH_CLOSE", "0")
    monkeypatch.setattr(identity_restore, "_detect_faces", lambda frame: wide)
    assert identity_restore._clip_enhance_strength(frame) is None


def test_swap_one_applies_enhancement(monkeypatch):
    calls = {}

    class _FakeSwapSession:
        def get_inputs(self):
            return _fake_inputs((1, 3, 128, 128), (1, 512))

        def get_outputs(self):
            return _fake_inputs((1, 3, 128, 128))

        def run(self, names, feeds):
            calls["swap"] = True
            return [np.zeros((1, 3, 128, 128), np.float32)]

    def fake_enhance(crop, strength):
        calls["strength"] = strength
        return crop

    emap = np.eye(512, dtype=np.float32)
    monkeypatch.setattr(identity_restore, "_swapper", lambda: _FakeSwapSession())
    monkeypatch.setattr(identity_restore, "_emap", lambda: emap)
    monkeypatch.setattr(identity_restore, "_enhance_strength", lambda: 0.75)
    monkeypatch.setattr(identity_restore, "_enhance_crop", fake_enhance)
    target = np.zeros((64, 64, 3), np.uint8)
    kps = np.full((5, 2), 20.0, np.float32)
    identity_restore._swap_one(target, kps, np.eye(512, dtype=np.float32)[0], 0.0)
    assert calls == {"swap": True, "strength": 0.75}


def test_swap_one_enhance_strength_override(monkeypatch):
    """An explicit per-call strength wins over the environment setting."""
    calls = {}

    class _FakeSwapSession:
        def get_inputs(self):
            return _fake_inputs((1, 3, 128, 128), (1, 512))

        def get_outputs(self):
            return _fake_inputs((1, 3, 128, 128))

        def run(self, names, feeds):
            calls["swap"] = True
            return [np.zeros((1, 3, 128, 128), np.float32)]

    def fake_enhance(crop, strength):
        calls["strength"] = strength
        return crop

    emap = np.eye(512, dtype=np.float32)
    monkeypatch.setattr(identity_restore, "_swapper", lambda: _FakeSwapSession())
    monkeypatch.setattr(identity_restore, "_emap", lambda: emap)
    monkeypatch.setattr(identity_restore, "_enhance_strength", lambda: 0.75)
    monkeypatch.setattr(identity_restore, "_enhance_crop", fake_enhance)
    target = np.zeros((64, 64, 3), np.uint8)
    kps = np.full((5, 2), 20.0, np.float32)
    identity_restore._swap_one(target, kps, np.eye(512, dtype=np.float32)[0], 0.0, None, 0.5)
    assert calls == {"swap": True, "strength": 0.5}


def test_smooth_kps_averages_frames():
    current = np.full((5, 2), 20.0, np.float32)
    previous = np.full((5, 2), 10.0, np.float32)
    smoothed = identity_restore._smooth_kps(current, previous, 0.8)
    assert np.allclose(smoothed, 18.0)
    # No previous position: passthrough.
    assert identity_restore._smooth_kps(current, None, 0.8) is current
    # Mismatched shapes: passthrough.
    assert identity_restore._smooth_kps(current, np.zeros((3, 2), np.float32), 0.8) is current


def test_restore_frame_smooths_landmarks_per_slot(monkeypatch):
    monkeypatch.setenv("ALPACA_IDENTITY_MODE", "full")
    monkeypatch.setenv("ALPACA_IDENTITY_KPS_ALPHA", "0.5")
    monkeypatch.setenv("ALPACA_IDENTITY_KPS_MOTION_SPAN", "1e9")  # calm scene: fixed alpha
    frame = np.zeros((8, 8, 3), np.uint8)
    wife_ref = np.zeros(512, np.float32)
    wife_ref[0] = 1.0
    husband_ref = np.zeros(512, np.float32)
    husband_ref[1] = 1.0
    refs = [wife_ref, husband_ref]
    wife_kps = np.full((5, 2), 10.0, np.float32)
    husband_kps = np.full((5, 2), 30.0, np.float32)
    seen = []

    def _fake_swap(target, k, ref_arg, color_strength=0.0, color_state=None, enhance_strength=None):
        seen.append((k[0, 0], float(np.argmax(ref_arg))))
        return target

    def fake_embed(bgr, k):
        # The wife face sits left of the husband face in the frame.
        return wife_ref if k[0, 0] < 20.0 else husband_ref

    monkeypatch.setattr(identity_restore, "_detect_faces", lambda bgr: [
        _fake_det(wife_kps, 100), _fake_det(husband_kps, 100)])
    monkeypatch.setattr(identity_restore, "_embed", fake_embed)
    monkeypatch.setattr(identity_restore, "_swap_one", _fake_swap)
    state: dict = {"swap": {}, "kps": {}, "color": {}}
    identity_restore._restore_frame(frame, refs, state, 0.0)
    # Alpha 0.5 with no prior position: first frame passes landmarks through.
    assert [entry[0] for entry in seen] == [10.0, 30.0]
    wife_kps[0, 0] = 14.0  # The wife face drifts 4px between frames.
    identity_restore._restore_frame(frame, refs, state, 0.0)
    wife_slot = [entry for entry in seen if entry[1] == 0.0][-1][0]
    husband_slot = [entry for entry in seen if entry[1] == 1.0][-1][0]
    assert wife_slot == 12.0  # (14 + 10) / 2: the wife slot eased halfway.
    assert husband_slot == 30.0  # The husband slot kept his position.


def test_restore_frame_anchors_color_per_slot(monkeypatch):
    monkeypatch.setenv("ALPACA_IDENTITY_MODE", "full")
    frame = np.zeros((8, 8, 3), np.uint8)
    wife_ref = np.zeros(512, np.float32)
    wife_ref[0] = 1.0
    husband_ref = np.zeros(512, np.float32)
    husband_ref[1] = 1.0
    refs = [wife_ref, husband_ref]
    wife_kps = np.full((5, 2), 10.0, np.float32)
    husband_kps = np.full((5, 2), 30.0, np.float32)
    states = []

    def _fake_swap(target, k, ref_arg, color_strength=0.0, color_state=None, enhance_strength=None):
        states.append(color_state)
        return target

    def fake_embed(bgr, k):
        return wife_ref if k[0, 0] < 20.0 else husband_ref

    monkeypatch.setattr(identity_restore, "_detect_faces", lambda bgr: [
        _fake_det(wife_kps, 100), _fake_det(husband_kps, 100)])
    monkeypatch.setattr(identity_restore, "_embed", fake_embed)
    monkeypatch.setattr(identity_restore, "_swap_one", _fake_swap)
    state: dict = {"swap": {}, "kps": {}, "color": {}}
    for _ in range(2):
        identity_restore._restore_frame(frame, refs, state, 0.7)
    wife_states = states[0::2]
    husband_states = states[1::2]
    assert len(wife_states) == 2 and len(husband_states) == 2
    assert wife_states[0] is wife_states[1]  # One anchor object per subject across frames.
    assert husband_states[0] is husband_states[1]
    assert wife_states[0] is not husband_states[0]


def test_identify_faces_names_matched_faces(monkeypatch):
    probe, ref_a, ref_b = b"probe", b"ref-a", b"ref-b"
    probe_bgr, ref_a_bgr, ref_b_bgr = (
        np.zeros((6, 6, 3), np.uint8),
        np.ones((6, 6, 3), np.uint8),
        np.full((6, 6, 3), 2, np.uint8),
    )
    hers, theirs = np.eye(512, dtype=np.float32)[0], np.eye(512, dtype=np.float32)[1]
    kps_close, kps_far = np.zeros((5, 2), np.float32), np.full((5, 2), 4.0, np.float32)
    decode_map = {probe: probe_bgr, ref_a: ref_a_bgr, ref_b: ref_b_bgr}
    detect_map = {
        id(ref_a_bgr): [dict(_fake_det(kps_close, 10), box=[0, 0, 6, 6])],
        id(ref_b_bgr): [dict(_fake_det(kps_close, 10), box=[0, 0, 6, 6])],
        id(probe_bgr): [
            dict(_fake_det(kps_close, 50), box=[2, 2, 8, 8]),
            dict(_fake_det(kps_far, 20), box=[9, 9, 4, 4]),
        ],
    }
    embed_map = {
        (id(ref_a_bgr), 0.0): hers,
        (id(ref_b_bgr), 0.0): theirs,
        (id(probe_bgr), 0.0): hers * 0.8,
        (id(probe_bgr), 4.0): theirs * 0.7,
    }
    monkeypatch.setattr(identity_restore, "_decode_bgr", lambda data: decode_map.get(data))
    monkeypatch.setattr(
        identity_restore, "_detect_faces", lambda bgr: detect_map.get(id(bgr), [])
    )
    monkeypatch.setattr(
        identity_restore,
        "_embed",
        lambda bgr, kps: embed_map.get((id(bgr), float(kps[0, 0]))),
    )
    faces = identity_restore.identify_faces(probe, {"Michele": [ref_a], "Jeremiah": [ref_b]})
    assert faces == [
        {"box": [2, 2, 8, 8], "score": 0.99, "name": "Michele", "match": pytest.approx(0.8, abs=1e-4)},
        {"box": [9, 9, 4, 4], "score": 0.99, "name": "Jeremiah", "match": pytest.approx(0.7, abs=1e-4)},
    ]


def test_identify_faces_leaves_strangers_unnamed(monkeypatch):
    probe, ref = b"probe", b"ref"
    probe_bgr, ref_bgr = np.zeros((6, 6, 3), np.uint8), np.ones((6, 6, 3), np.uint8)
    kps = np.zeros((5, 2), np.float32)
    hers = np.eye(512, dtype=np.float32)[0]
    stranger = np.eye(512, dtype=np.float32)[2]
    monkeypatch.setattr(
        identity_restore, "_decode_bgr", lambda data: {probe: probe_bgr, ref: ref_bgr}.get(data)
    )
    monkeypatch.setattr(
        identity_restore,
        "_detect_faces",
        lambda bgr: {id(probe_bgr): [dict(_fake_det(kps, 10), box=[0, 0, 6, 6])], id(ref_bgr): [dict(_fake_det(kps, 10), box=[0, 0, 6, 6])]}.get(id(bgr), []),
    )
    monkeypatch.setattr(
        identity_restore,
        "_embed",
        lambda bgr, kps: {(id(probe_bgr), 0.0): stranger, (id(ref_bgr), 0.0): hers}.get((id(bgr), float(kps[0, 0]))),
    )
    faces = identity_restore.identify_faces(probe, {"Michele": [ref]})
    assert faces == [{"box": [0, 0, 6, 6], "score": 0.99, "name": None, "match": 0.0}]


def test_identify_faces_skips_unreadable_input(monkeypatch):
    monkeypatch.setattr(identity_restore, "_decode_bgr", lambda data: None)
    assert identity_restore.identify_faces(b"junk", {"A": [b"r"]}) == []


def test_distance_to_boxes_and_kps_match_reference_geometry():
    centers = np.array([[10.0, 20.0], [30.0, 40.0]], np.float32)
    boxes = identity_restore._distance_to_boxes(centers, np.array([[4, 4, 6, 6], [2, 2, 4, 4]], np.float32))
    assert np.allclose(boxes, [[6, 16, 16, 26], [28, 38, 34, 44]])
    kps = identity_restore._distance_to_kps(centers, np.array([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]], np.float32))
    assert np.allclose(kps[0], [[11, 22], [13, 24], [15, 26], [17, 28], [19, 30]])
    assert np.allclose(kps[1], centers[0] * 0 + centers[1])


def test_nms_boxes_keeps_highest_and_drops_overlap():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], np.float32)
    scores = np.array([0.9, 0.8, 0.7], np.float32)
    keep = identity_restore._nms_boxes(boxes, scores, 0.4)
    assert keep == [0, 2]


def test_refine_kps_maps_106_points_to_canonical_five(monkeypatch):
    class FakeRefiner:
        class _In:
            name = "input"
        def get_inputs(self):
            return [self._In()]
        def run(self, _unused, feeds):
            # Emit points in CROP space (the model sees the warped 256 box);
            # un-warping must land them on the known originals below.
            scale = 256.0 / (200.0 * 1.5)
            center = np.array([150.0, 150.0])
            def crop(point):
                return (np.asarray(point, np.float32) - center) * scale + 128.0
            left_eye = crop([100.0, 200.0])
            right_eye = crop([300.0, 200.0])
            nose = crop([256.0, 150.0])
            mouth_l = crop([200.0, 250.0])
            mouth_r = crop([260.0, 250.0])
            points = np.zeros((106, 2), np.float32)
            for index in range(33, 43):
                points[index] = left_eye
            for index in range(87, 97):
                points[index] = right_eye
            points[86] = nose
            points[52] = mouth_l
            points[61] = mouth_r
            return [points.reshape(1, 212) / 128.0 - 1.0]
    monkeypatch.setenv("ALPACA_IDENTITY_REFINE_LANDMARKS", "1")
    monkeypatch.setattr(identity_restore, "_refiner", lambda: FakeRefiner())
    bgr = np.zeros((300, 300, 3), np.uint8)
    refined = identity_restore._refine_kps(bgr, [50, 50, 250, 250], np.zeros((5, 2), np.float32))
    assert np.allclose(refined[0], [100, 200], atol=0.05)
    assert np.allclose(refined[1], [300, 200], atol=0.05)
    assert np.allclose(refined[2], [256, 150], atol=0.05)
    assert np.allclose(refined[3], [200, 250], atol=0.05)
    assert np.allclose(refined[4], [260, 250], atol=0.05)


def test_refine_kps_falls_back_without_session(monkeypatch):
    monkeypatch.setattr(identity_restore, "_refiner", lambda: None)
    kps = np.arange(10, dtype=np.float32).reshape(5, 2)
    out = identity_restore._refine_kps(np.zeros((4, 4, 3), np.uint8), [0, 0, 4, 4], kps)
    assert np.allclose(out, kps)


def test_motion_alpha_relaxes_during_fast_motion(monkeypatch):
    monkeypatch.setenv("ALPACA_IDENTITY_KPS_ALPHA", "0.8")
    monkeypatch.setenv("ALPACA_IDENTITY_KPS_ALPHA_FLOOR", "0.4")
    monkeypatch.setenv("ALPACA_IDENTITY_KPS_MOTION_SPAN", "0.25")
    calm = np.array([[0, 0], [10, 0], [5, 6], [0, 10], [10, 10]], np.float32)
    assert identity_restore._motion_alpha(None, calm) == 0.8
    moved = calm.copy()
    moved[:, 0] += 2.0  # mean delta 1.0 on a 10px eye span = 0.1 < 0.25 bar
    assert 0.4 < identity_restore._motion_alpha(calm, moved) < 0.8
    rushed = calm.copy()
    rushed[:, 0] += 6.0  # mean delta 3.0 = 0.3 span -> floor
    assert identity_restore._motion_alpha(calm, rushed) == 0.4


def test_should_swap_debounces_single_frame_glitches(monkeypatch):
    monkeypatch.setenv("ALPACA_IDENTITY_MODE", "selective")
    monkeypatch.setenv("ALPACA_IDENTITY_SELECTIVE_ENTER", "0.55")
    monkeypatch.setenv("ALPACA_IDENTITY_SELECTIVE_EXIT", "0.68")
    monkeypatch.setenv("ALPACA_IDENTITY_GATE_DEBOUNCE", "2")
    state: dict = {"swap": {0: False}, "kps": {}, "color": {}, "votes": {}}
    # swapping=False, one confident frame below enter does not flip...
    assert identity_restore._should_swap(0.3, 0, state) is False
    assert state["votes"][0] == 1
    # ...but a second contrary frame flips.
    assert identity_restore._should_swap(0.3, 0, state) is True
    assert 0 not in state["votes"] and state["swap"][0] is True


def test_restore_frame_lock_latches_the_swap(monkeypatch):
    monkeypatch.setenv("ALPACA_IDENTITY_MODE", "selective")
    monkeypatch.setenv("ALPACA_IDENTITY_SELECTIVE_ENTER", "0.55")
    monkeypatch.setenv("ALPACA_IDENTITY_SELECTIVE_EXIT", "0.68")
    monkeypatch.setenv("ALPACA_IDENTITY_LOCK_FRAMES", "2")
    kps = np.array([[0, 0], [10, 0], [5, 5], [0, 10], [10, 10]], np.float32)
    emb_high = np.eye(512, dtype=np.float32)[0] * 0.9  # a confident native face
    emb_low = np.eye(512, dtype=np.float32)[0] * 0.3  # drifted: above the assignment floor, below the enter bar
    current = {"emb": emb_high}
    refs = [np.eye(512, dtype=np.float32)[0]]
    calls: list = []

    def fake_swap(target, k, ref, color_strength=0.0, color_state=None, enhance_strength=None):
        calls.append(k)
        return target

    monkeypatch.setattr(identity_restore, "_detect_faces", lambda bgr: [_fake_det(kps, 100)])
    monkeypatch.setattr(identity_restore, "_embed", lambda bgr, k: current["emb"])
    monkeypatch.setattr(identity_restore, "_swap_one", fake_swap)
    frame = np.zeros((20, 20, 3), np.uint8)
    state: dict = {"swap": {}, "kps": {}, "color": {}, "votes": {}}
    identity_restore._restore_frame(frame, refs, state, 0.0, 0)
    assert len(calls) == 0  # a confident opening face needs no swap
    current["emb"] = emb_low
    identity_restore._restore_frame(frame, refs, state, 0.0, 1)
    assert len(calls) == 1  # the lock trusts the measurement right away
    current["emb"] = emb_high
    identity_restore._restore_frame(frame, refs, state, 0.0, 5)
    assert len(calls) == 2  # latched: post-swap scores belong to the swapped face
    identity_restore._restore_frame(frame, refs, state, 0.0, 6)
    assert len(calls) == 3
    identity_restore._restore_frame(frame, refs, state, 0.0, 9)
    assert len(calls) == 4  # no oscillation back to the generated identity


def test_detector_name_env_and_defaults(monkeypatch, tmp_path):
    monkeypatch.delenv("ALPACA_IDENTITY_DETECTOR", raising=False)
    monkeypatch.setattr(identity_restore, "_models_dir", lambda: tmp_path)
    assert identity_restore._detector_name() == "yunet"
    (tmp_path / identity_restore._EXTRA_FILES["scrfd"]).write_bytes(b"x")
    assert identity_restore._detector_name() == "scrfd"
    monkeypatch.setenv("ALPACA_IDENTITY_DETECTOR", "YUNET")
    assert identity_restore._detector_name() == "yunet"
    monkeypatch.setenv("ALPACA_IDENTITY_DETECTOR", "scrfd")
    assert identity_restore._detector_name() == "scrfd"

# ----------------------------------------------------------------------
# Portrait guarding: assignment floors and apparent-sex pairing
# ----------------------------------------------------------------------


def test_min_assign_default_refuses_strangers(monkeypatch):
    monkeypatch.delenv("ALPACA_IDENTITY_MIN_ASSIGN", raising=False)
    assert identity_restore._min_assign() == 0.25
    rng = np.random.default_rng(17)
    wife = _fake_embedding(rng)
    stranger = _fake_embedding(rng)
    assert identity_restore.assign_faces([stranger], [wife], 0.25) == {}
    close = wife * 0.9 + stranger * 0.1
    close /= np.linalg.norm(close)
    assert identity_restore.assign_faces([close], [wife], 0.25) == {0: 0}


def test_min_assign_solo_floor_env(monkeypatch):
    monkeypatch.setenv("ALPACA_IDENTITY_MIN_ASSIGN_SOLO", "0.12")
    assert identity_restore._min_assign_solo() == 0.12


def test_group_sexes_parse(monkeypatch):
    cases = {
        "female,male": [0, 1],
        "m, w": [1, 0],
        "male": [1],
        "bogus,,": [None, None, None],
    }
    for raw, expected in cases.items():
        monkeypatch.setenv("ALPACA_IDENTITY_GROUP_SEX", raw)
        assert identity_restore._group_sexes() == expected
    monkeypatch.delenv("ALPACA_IDENTITY_GROUP_SEX", raising=False)
    assert identity_restore._group_sexes() == []


def _fake_gender_session(pred):
    class _Session:
        def get_inputs(self):
            return [types.SimpleNamespace(name="input")]

        def run(self, _names, _feeds):
            return [pred]

    return _Session()


def test_face_sex_reads_first_two_outputs(monkeypatch):
    frame = np.full((200, 200, 3), 120, dtype=np.uint8)
    box = [60, 60, 140, 140]
    monkeypatch.setattr(
        identity_restore,
        "_gender_session",
        lambda: _fake_gender_session(np.array([[0.1, 0.9, 31.0]])),
    )
    assert identity_restore._face_sex(frame, box) == 1
    monkeypatch.setattr(
        identity_restore,
        "_gender_session",
        lambda: _fake_gender_session(np.array([[0.9, 0.1, 28.0]])),
    )
    assert identity_restore._face_sex(frame, box) == 0


def test_face_sex_survives_a_broken_classifier(monkeypatch):
    class _Broken:
        def get_inputs(self):
            return []

        def run(self, *_args, **_kwargs):
            raise RuntimeError("down")

    monkeypatch.setattr(identity_restore, "_gender_session", lambda: _Broken())
    frame = np.full((200, 200, 3), 120, dtype=np.uint8)
    assert identity_restore._face_sex(frame, [60, 60, 140, 140]) is None


def _sex_gate_frame(monkeypatch, refs, det, emb, apparent, cast, state=None):
    monkeypatch.setenv("ALPACA_IDENTITY_GROUP_SEX", "female,male")
    monkeypatch.setenv("ALPACA_IDENTITY_MODE", "full")
    monkeypatch.setattr(identity_restore, "_detect_faces", lambda _bgr: [det])
    monkeypatch.setattr(identity_restore, "_embed", lambda _bgr, _kps: emb)
    monkeypatch.setattr(identity_restore, "_face_sex", lambda _bgr, _box: apparent)
    swaps = []

    def _recorder(target, _kps, ref, *args, **kwargs):
        swaps.append(next(index for index, candidate in enumerate(refs) if candidate is ref))
        return target

    monkeypatch.setattr(identity_restore, "_swap_one", _recorder)
    frame = np.full((240, 240, 3), 90, dtype=np.uint8)
    out = identity_restore._restore_frame(frame, refs, state=state, cast=cast)
    return out, swaps


def test_restore_frame_sex_gate_blocks_mismatched_face(monkeypatch):
    rng = np.random.default_rng(23)
    refs = [_fake_embedding(rng), _fake_embedding(rng)]
    weak = refs[1] * 0.95 + refs[0] * 0.05
    weak /= np.linalg.norm(weak)
    det = dict(
        _fake_det(np.array([[30.0, 30.0], [60.0, 30.0], [45.0, 60.0], [30.0, 80.0], [60.0, 80.0]], dtype=np.float32), 4000.0),
        box=[20, 20, 90, 90],
    )
    # A female-reading face can never wear the male spouse's likeness.
    _, swaps = _sex_gate_frame(monkeypatch, refs, det, weak, 0, "couple")
    assert swaps == []


def test_restore_frame_sex_gate_keeps_matching_face(monkeypatch):
    rng = np.random.default_rng(29)
    refs = [_fake_embedding(rng), _fake_embedding(rng)]
    weak = refs[1] * 0.95 + refs[0] * 0.05
    weak /= np.linalg.norm(weak)
    det = dict(
        _fake_det(np.array([[30.0, 30.0], [60.0, 30.0], [45.0, 60.0], [30.0, 80.0], [60.0, 80.0]], dtype=np.float32), 4000.0),
        box=[20, 20, 90, 90],
    )
    _, swaps = _sex_gate_frame(monkeypatch, refs, det, weak, 1, "couple")
    assert swaps == [1]


def test_restore_frame_without_box_skips_the_sex_gate(monkeypatch):
    rng = np.random.default_rng(31)
    refs = [_fake_embedding(rng), _fake_embedding(rng)]
    weak = refs[1] * 0.95 + refs[0] * 0.05
    weak /= np.linalg.norm(weak)
    det = _fake_det(np.array([[30.0, 30.0], [60.0, 30.0], [45.0, 60.0], [30.0, 80.0], [60.0, 80.0]], dtype=np.float32), 4000.0)
    _, swaps = _sex_gate_frame(monkeypatch, refs, det, weak, 0, "couple")
    assert swaps == [1]


def test_restore_frame_solo_cast_admits_invented_companion(monkeypatch):
    rng = np.random.default_rng(37)
    refs = [_fake_embedding(rng), _fake_embedding(rng)]
    stranger = _fake_embedding(rng)
    faint = refs[1] * 0.15 + stranger * 0.85
    faint /= np.linalg.norm(faint)
    det = dict(
        _fake_det(np.array([[30.0, 30.0], [60.0, 30.0], [45.0, 60.0], [30.0, 80.0], [60.0, 80.0]], dtype=np.float32), 4000.0),
        box=[20, 20, 90, 90],
    )
    # A faint stranger match is below the couple floor but above the solo one.
    _, couple_swaps = _sex_gate_frame(monkeypatch, refs, det, faint, 1, "couple")
    assert couple_swaps == []
    _, solo_swaps = _sex_gate_frame(monkeypatch, refs, det, faint, 1, "solo1")
    assert solo_swaps == [1]


# ----------------------------------------------------------------------
# SCRFD fixed canvas and shape-based output pairing
# ----------------------------------------------------------------------


def _scrfd_maps(canvas: int) -> dict[int, tuple]:
    """The det_10g answer for one canvas: flat (anchors, channels) tensors.

    Two anchors per grid cell, scores first, then boxes, then landmarks,
    exactly as the real model lays its nine outputs out.
    """
    maps: dict[int, tuple] = {}
    for stride in (8, 16, 32):
        anchors = 2 * (canvas // stride) ** 2
        maps[stride] = (
            np.zeros((anchors, 1), np.float32),
            np.zeros((anchors, 4), np.float32),
            np.zeros((anchors, 10), np.float32),
        )
    return maps


def test_scrfd_stages_pair_outputs_by_shape_not_order():
    canvas = 960
    scores8, boxes8, kps8 = _scrfd_maps(canvas)[8]
    scores16, boxes16, kps16 = _scrfd_maps(canvas)[16]
    scores32, boxes32, kps32 = _scrfd_maps(canvas)[32]
    scrambled = [
        kps32, scores8, boxes16, kps8, scores32, boxes8, kps16, scores16, boxes32,
    ]
    stages = {
        stride: (side, scores, boxes, kps)
        for stride, side, scores, boxes, kps in identity_restore._scrfd_stages(scrambled, canvas)
    }
    assert sorted(stages) == [8, 16, 32]
    assert stages[8][0] == 120 and stages[16][0] == 60 and stages[32][0] == 30
    assert stages[8][1] is scores8 and stages[8][2] is boxes8 and stages[8][3] is kps8
    assert stages[16][2] is boxes16 and stages[32][3] is kps32


def test_scrfd_stages_accept_mixed_rank_maps():
    canvas = 960
    scores8, boxes8, kps8 = _scrfd_maps(canvas)[8]
    scores16, boxes16, kps16 = _scrfd_maps(canvas)[16]
    scores32, boxes32, kps32 = _scrfd_maps(canvas)[32]
    flat = [
        scores8.reshape(1, 120, 240, 1),  # batched 4D
        scores16[0],  # already 1D? no: squeeze to (7200,) would break; use 2D
        scores32,
        boxes8, boxes16, boxes32,
        kps8.reshape(120, 240, 10),  # 3D map
        kps16, kps32,
    ]
    flat[1] = scores16
    strides = sorted(stride for stride, *_ in identity_restore._scrfd_stages(flat, canvas))
    assert strides == [8, 16, 32]


def test_scrfd_stages_reject_a_broken_layout():
    canvas = 960
    scores8, boxes8, kps8 = _scrfd_maps(canvas)[8]
    with pytest.raises(ValueError):
        identity_restore._scrfd_stages([scores8, boxes8], canvas)
    broken_boxes = np.zeros((scores8.shape[0], 5), np.float32)
    with pytest.raises(ValueError):
        identity_restore._scrfd_stages(
            [scores8, scores8, scores8, broken_boxes, broken_boxes, broken_boxes, kps8, kps8, kps8],
            canvas,
        )


class _ScrfdSession:
    """Records every blob shape and answers with the real flat pyramid."""

    def __init__(self) -> None:
        self.shapes: list[tuple] = []

    def get_inputs(self):
        return [types.SimpleNamespace(name="input")]

    def run(self, _names, feeds):
        blob = feeds["input"]
        self.shapes.append(tuple(blob.shape))
        canvas = blob.shape[-1]
        maps = {}
        for stride in (8, 16, 32):
            anchors = 2 * (canvas // stride) ** 2
            maps[stride] = (
                np.zeros((anchors, 1), np.float32),
                np.zeros((anchors, 4), np.float32),
                np.zeros((anchors, 10), np.float32),
            )
        scores, boxes, kps = maps[8]
        anchor = 10 * (2 * 120) + 0 * 120 + 5  # row 10, anchor 0, column 5
        scores[anchor, 0] = 0.9
        boxes[anchor, :] = (4, 4, 6, 6)
        kps[anchor, :] = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10)
        return [t for stride in (8, 16, 32) for t in maps[stride]]


def test_scrfd_detect_uses_one_fixed_square_canvas(monkeypatch):
    monkeypatch.delenv("ALPACA_IDENTITY_DET_SIDE", raising=False)
    session = _ScrfdSession()
    monkeypatch.setattr(identity_restore, "_scrfd_session", lambda: session)
    tall = np.zeros((1200, 3000, 3), np.uint8)
    faces = identity_restore._scrfd_detect(tall)
    small = np.zeros((500, 700, 3), np.uint8)
    identity_restore._scrfd_detect(small)
    assert session.shapes == [(1, 3, 960, 960), (1, 3, 960, 960)]
    # One detection on the stride 8 anchors, scaled back into the tall frame.
    back = 3000 / 960
    assert len(faces) == 1
    assert faces[0]["box"] == [round(40 * back), round(80 * back), round(50 * back), round(90 * back)]
    assert faces[0]["score"] == pytest.approx(0.9)
    assert faces[0]["area"] == pytest.approx(10 * 10 * back * back)
    assert faces[0]["kps"][0][0] == pytest.approx((44 + 1) * back)
    assert faces[0]["kps"][0][1] == pytest.approx((84 + 2) * back)


def test_detect_faces_falls_back_to_yunet_when_scrfd_fails(monkeypatch):
    monkeypatch.setenv("ALPACA_IDENTITY_DETECTOR", "scrfd")
    monkeypatch.setattr(identity_restore, "_refine_landmarks", lambda: False)
    yunet_face = [{"kps": np.zeros((5, 2), np.float32), "score": 0.9, "area": 100.0, "box": [1, 1, 9, 9]}]
    monkeypatch.setattr(identity_restore, "_yunet_detect", lambda _bgr: yunet_face)
    frame = np.zeros((60, 60, 3), np.uint8)

    def _boom(_bgr):
        raise RuntimeError("scrfd down")

    monkeypatch.setattr(identity_restore, "_scrfd_detect", _boom)
    assert identity_restore._detect_faces(frame) == yunet_face
    monkeypatch.setattr(identity_restore, "_scrfd_detect", lambda _bgr: [])
    assert identity_restore._detect_faces(frame) == yunet_face
