"""Family import: per-person split, eval-only people, privacy guard, no leakage."""

from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path

import pytest

from wakeword.config import REPO_ROOT, assert_private_data_dir
from wakeword.family import FORMAT, import_family_clips, split_takes


def _wav_bytes() -> bytes:
    return b"RIFF" + (36 + 320).to_bytes(4, "little") + b"WAVE" + b"0" * 320


def build_archive(path: Path, people: dict[str, int], phone: dict[str, int] | None = None) -> Path:
    manifest = {"format": FORMAT, "version": 1, "people": sorted(people)}
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        payload = json.dumps(manifest).encode()
        info = tarfile.TarInfo("manifest.json")
        info.size = len(payload)
        tar.addfile(info, io.BytesIO(payload))
        for person, count in people.items():
            for index in range(count):
                name = f"hey_jarvis/{person}/take-{index}.wav"
                data = _wav_bytes()
                member = tarfile.TarInfo(name)
                member.size = len(data)
                tar.addfile(member, io.BytesIO(data))
                if index == 0:
                    sidecar = f"{name}.json"
                    meta = json.dumps({"person": person, "style": "normal"}).encode()
                    info = tarfile.TarInfo(sidecar)
                    info.size = len(meta)
                    tar.addfile(info, io.BytesIO(meta))
        for person, count in (phone or {}).items():
            for index in range(count):
                name = f"positive_phone/{person}-phone-{index}.wav"
                data = _wav_bytes()
                member = tarfile.TarInfo(name)
                member.size = len(data)
                tar.addfile(member, io.BytesIO(data))
        data = _wav_bytes()
        member = tarfile.TarInfo("negative_household/household-livingroom-0.wav")
        member.size = len(data)
        tar.addfile(member, io.BytesIO(data))
    path.write_bytes(buffer.getvalue())
    return path


def test_split_keeps_at_least_thirty_percent_per_person() -> None:
    clips = [("alice", f"a{i}.wav") for i in range(10)] + [("bob", f"b{i}.wav") for i in range(3)]
    train, evaluation = split_takes(clips, eval_fraction=0.30)
    assert len(train) == 9
    assert len(evaluation) == 4
    assert {person for person, _ in evaluation} == {"alice", "bob"}
    assert set(train).isdisjoint(evaluation)


def test_eval_only_person_contributes_nothing_to_train() -> None:
    clips = [("carol", "c0.wav"), ("carol", "c1.wav"), ("dave", "d0.wav"), ("dave", "d1.wav")]
    train, evaluation = split_takes(clips, eval_fraction=0.30, eval_only=["carol"])
    assert [item[0] for item in train] == ["dave"]
    assert {item[0] for item in evaluation} == {"carol", "dave"}


def test_split_is_stable_across_argument_order() -> None:
    clips = [("alice", f"{i}.wav") for i in range(7)]
    first = split_takes(clips, eval_fraction=0.30)
    second = split_takes(list(reversed(clips)), eval_fraction=0.30)
    assert first == second


def test_import_splits_and_records_each_person(tmp_path: Path) -> None:
    archive = build_archive(tmp_path / "export.tar.gz", {"alice": 5, "bob": 2}, {"carol": 1})
    dest = tmp_path / "data"
    report = import_family_clips(
        archive, dest, eval_fraction=0.30, eval_only=["carol"], log=lambda _line: None
    )
    assert report["people"]["alice"] == {"train": 3, "eval": 2, "negative": 0}
    assert report["people"]["bob"] == {"train": 1, "eval": 1, "negative": 0}
    assert report["people"]["carol"] == {"train": 0, "eval": 1, "negative": 0}
    assert report["counts"] == {"train": 4, "eval": 4, "negatives": 1}
    train_files = {
        item["file"] for item in report["assignments"] if item["split"] == "train" and item["person"] != "household"
    }
    eval_files = {item["file"] for item in report["assignments"] if item["split"] == "eval"}
    assert train_files.isdisjoint(eval_files)
    assert (dest / "family" / "train" / "positives" / "alice" / "take-0.wav.json").is_file()
    saved = json.loads((dest / "family" / "split.json").read_text())
    assert saved["privacy"].startswith("household only")
    assert saved["archive_sha256"]


def test_import_is_resumable(tmp_path: Path) -> None:
    archive = build_archive(tmp_path / "export.tar.gz", {"alice": 3})
    dest = tmp_path / "data"
    first = import_family_clips(archive, dest, eval_fraction=0.30, log=lambda _line: None)
    second = import_family_clips(archive, dest, eval_fraction=0.30, log=lambda _line: None)
    assert second["already_imported"] is True
    assert second["counts"] == first["counts"]


def test_repo_path_that_is_not_ignored_is_refused() -> None:
    with pytest.raises(ValueError, match="must live outside the repo"):
        assert_private_data_dir(REPO_ROOT / "wakeword")


def test_url_without_a_token_fails_before_any_request(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("WAKEWORD_FAMILY_TOKEN", raising=False)
    with pytest.raises(ValueError, match="bearer token"):
        import_family_clips("https://example.invalid/export.tar.gz", tmp_path / "data", token=None)


def test_archive_with_the_wrong_format_is_refused(tmp_path: Path) -> None:
    archive = tmp_path / "bad.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        payload = b'{"format": "something-else"}'
        info = tarfile.TarInfo("manifest.json")
        info.size = len(payload)
        tar.addfile(info, io.BytesIO(payload))
    with pytest.raises(ValueError, match="not a jarvis-wake-voice archive"):
        import_family_clips(archive, tmp_path / "data", log=lambda _line: None)
