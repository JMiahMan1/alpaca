"""Features, near phrases and the explicit-only downloads."""

from __future__ import annotations

import json

from wakeword.features import (
    AUGMENTATION_SETTINGS,
    FEATURE_STEP_MS,
    SPECTROGRAM_LENGTH,
    feature_recipe,
    run_feature_generation,
    write_recipe,
)
from wakeword.negatives import (
    NEAR_PHRASES,
    download_negative_features,
    near_phrase_variants,
    negative_feature_plan,
)


def test_recipe_records_the_plan_numbers(tmp_path) -> None:
    recipe = feature_recipe(
        tmp_path / "samples",
        tmp_path / "negatives",
        impulse_paths=[str(tmp_path / "rirs")],
        background_paths=[str(tmp_path / "noise")],
        tv_speech_paths=[str(tmp_path / "tv")],
    )
    assert recipe["feature"]["step_ms"] == 10
    assert recipe["feature"]["spectrogram_length"] == 40
    assert recipe["augmentation"]["background_min_snr_db"] == 0
    assert recipe["augmentation"]["background_max_snr_db"] == 20
    assert recipe["augmentation"]["gain_min_db"] == -10
    assert recipe["augmentation"]["gain_max_db"] == 10
    assert recipe["augmentation"]["probabilities"]["RIR"] == 0.5
    assert recipe["tv_speech_paths"] == [str(tmp_path / "tv")]
    assert FEATURE_STEP_MS == 10 and SPECTROGRAM_LENGTH == 40
    assert AUGMENTATION_SETTINGS["spectrogram_length"] == 40


def test_write_recipe_emits_a_runnable_script(tmp_path) -> None:
    recipe = feature_recipe(tmp_path / "samples", tmp_path / "negatives", [], [])
    path = write_recipe(tmp_path / "features", recipe)
    assert path.is_file()
    script = tmp_path / "features" / "generate_features.py"
    assert script.is_file()
    text = script.read_text()
    assert "SpectrogramGeneration" in text
    assert "RaggedMmap" in text
    assert json.loads(path.read_text()) == recipe


def test_dry_run_feature_generation_runs_nothing(tmp_path) -> None:
    recipe = feature_recipe(tmp_path / "samples", tmp_path / "negatives", [], [])
    path = write_recipe(tmp_path / "features", recipe)
    assert run_feature_generation(path, tmp_path / "mww", dry_run=True, log=lambda _line: None) == 0


def test_near_phrase_plan_is_the_plan_list() -> None:
    variants = near_phrase_variants(voices=["af_heart"], speeds=[1.0])
    assert {variant.text for variant in variants} == set(NEAR_PHRASES)
    assert len(variants) == len(NEAR_PHRASES)
    assert all(variant.voice == "af_heart" for variant in variants)


def test_download_dry_run_touches_no_network(tmp_path) -> None:
    plan = negative_feature_plan(tmp_path / "hf")
    assert plan["repo_id"] == "kahrendt/microwakeword"
    assert "features_m16/*" in plan["allow_patterns"]
    result = download_negative_features(tmp_path / "hf", dry_run=True, log=lambda _line: None)
    assert result["dry_run"] is True
    assert not (tmp_path / "hf").exists()
