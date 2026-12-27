# ruff: noqa: SIM117
"""Tests for the curator look command."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from curator.look import (
    LookError,
    _acquire_lock,
    _encode_image,
    _query_vision_model,
    _release_lock,
    _resolve_image_path,
    _vision_health_check,
    add_ui_job_instructions,
    run_look,
)


def make_test_image(path: Path, size: tuple[int, int] = (100, 100)) -> None:
    """Create a simple test PNG image."""
    try:
        from PIL import Image
        img = Image.new("RGB", size, color="red")
        img.save(path, "PNG")
    except ImportError:
        # Write a minimal PNG header if Pillow not available
        path.write_bytes(
            b"\x89PNG\r\n\x1a\n"
            b"\x00\x00\x00\rIHDR"
            b"\x00\x00\x00d\x00\x00\x00d"
            b"\x08\x02\x00\x00\x00\xff\x00\x00\x00"
            b"\x00\x00\x00\x00IEND\xaeB`\x82"
        )


class TestImageResolution:
    """Tests for image path resolution and validation."""

    def test_resolve_image_in_worktree(self, tmp_path: Path):
        worktree = tmp_path / "wt"
        worktree.mkdir()
        artifact_dir = tmp_path / "artifacts"
        artifact_dir.mkdir()

        img = worktree / "screenshot.png"
        make_test_image(img)

        resolved = _resolve_image_path(str(img), worktree, artifact_dir)
        assert resolved == img.resolve()

    def test_resolve_image_in_artifact_dir(self, tmp_path: Path):
        worktree = tmp_path / "wt"
        worktree.mkdir()
        artifact_dir = tmp_path / "artifacts"
        artifact_dir.mkdir()

        img = artifact_dir / "screenshot.png"
        make_test_image(img)

        resolved = _resolve_image_path(str(img), worktree, artifact_dir)
        assert resolved == img.resolve()

    def test_reject_image_outside_allowed_dirs(self, tmp_path: Path):
        worktree = tmp_path / "wt"
        worktree.mkdir()
        artifact_dir = tmp_path / "artifacts"
        artifact_dir.mkdir()

        outside = tmp_path / "outside.png"
        make_test_image(outside)

        with pytest.raises(LookError) as exc:
            _resolve_image_path(str(outside), worktree, artifact_dir)
        assert exc.value.exit_code == 2
        assert "must be inside" in str(exc.value)

    def test_reject_unsupported_format(self, tmp_path: Path):
        worktree = tmp_path / "wt"
        worktree.mkdir()
        artifact_dir = tmp_path / "artifacts"
        artifact_dir.mkdir()

        img = worktree / "screenshot.gif"
        img.write_bytes(b"fake gif")

        with pytest.raises(LookError) as exc:
            _resolve_image_path(str(img), worktree, artifact_dir)
        assert exc.value.exit_code == 2
        assert "Unsupported image format" in str(exc.value)

    def test_reject_nonexistent_image(self, tmp_path: Path):
        worktree = tmp_path / "wt"
        worktree.mkdir()
        artifact_dir = tmp_path / "artifacts"
        artifact_dir.mkdir()

        with pytest.raises(LookError) as exc:
            _resolve_image_path("nonexistent.png", worktree, artifact_dir)
        assert exc.value.exit_code == 2
        assert "not found" in str(exc.value)

    def test_resolve_relative_path(self, tmp_path: Path):
        worktree = tmp_path / "wt"
        worktree.mkdir()
        artifact_dir = tmp_path / "artifacts"
        artifact_dir.mkdir()

        img = worktree / "screenshot.png"
        make_test_image(img)

        old_cwd = os.getcwd()
        try:
            os.chdir(worktree)
            resolved = _resolve_image_path("screenshot.png", worktree, artifact_dir)
            assert resolved == img.resolve()
        finally:
            os.chdir(old_cwd)


class TestImageEncoding:
    """Tests for image encoding."""

    def test_encode_png(self, tmp_path: Path):
        img = tmp_path / "test.png"
        make_test_image(img)
        b64, mime = _encode_image(img)
        assert mime == "image/png"
        assert len(b64) > 0

    def test_encode_jpg(self, tmp_path: Path):
        img = tmp_path / "test.jpg"
        try:
            from PIL import Image
            Image.new("RGB", (100, 100), color="blue").save(img, "JPEG")
        except ImportError:
            img.write_bytes(b"fake jpg")
        _b64, mime = _encode_image(img)
        assert mime == "image/jpeg"

    def test_encode_webp(self, tmp_path: Path):
        img = tmp_path / "test.webp"
        try:
            from PIL import Image
            Image.new("RGB", (100, 100), color="green").save(img, "WEBP")
        except ImportError:
            img.write_bytes(b"fake webp")
        _b64, mime = _encode_image(img)
        assert mime == "image/webp"

    def test_reject_large_image(self, tmp_path: Path):
        img = tmp_path / "large.png"
        # Create a file larger than MAX_IMAGE_SIZE
        img.write_bytes(b"x" * (6 * 1024 * 1024))
        with pytest.raises(LookError) as exc:
            _encode_image(img)
        assert exc.value.exit_code == 2
        assert "too large" in str(exc.value)

    def test_scale_down_large_dimensions(self, tmp_path: Path):
        """Test that large images are scaled down if Pillow is available."""
        try:
            from PIL import Image
        except ImportError:
            pytest.skip("Pillow not available")
        img = tmp_path / "large.png"
        Image.new("RGB", (3000, 2000), color="red").save(img, "PNG")
        b64, mime = _encode_image(img)
        # Should have been scaled down
        assert mime == "image/png"
        # Decode and check dimensions
        import base64
        import io
        decoded = base64.b64decode(b64)
        check_img = Image.open(io.BytesIO(decoded))
        assert check_img.width <= 1536
        assert check_img.height <= 1536


class TestVisionHealthCheck:
    """Tests for vision server health check."""

    def test_health_check_success(self):
        with patch("curator.look.urllib") as mock_urllib:
            mock_resp = MagicMock()
            mock_resp.status = 200
            mock_urllib.request.urlopen.return_value.__enter__.return_value = mock_resp
            assert _vision_health_check() is True

    def test_health_check_failure(self):
        with patch("curator.look.urllib") as mock_urllib:
            mock_urllib.request.urlopen.side_effect = Exception("connection refused")
            assert _vision_health_check() is False

    def test_health_check_non_200(self):
        with patch("curator.look.urllib") as mock_urllib:
            mock_resp = MagicMock()
            mock_resp.status = 503
            mock_urllib.request.urlopen.return_value.__enter__.return_value = mock_resp
            assert _vision_health_check() is False


class TestVisionQuery:
    """Tests for querying the vision model."""

    def test_query_success(self):
        import urllib.error
        with patch("curator.look.urllib") as mock_urllib:
            mock_resp = MagicMock()
            mock_resp.status = 200
            mock_resp.read.return_value = json.dumps({
                "choices": [{"message": {"content": "The image shows a red square."}}]
            }).encode()
            mock_urllib.request.urlopen.return_value.__enter__.return_value = mock_resp
            mock_urllib.error = urllib.error

            images = [("base64data", "image/png")]
            result = _query_vision_model(images, "What do you see?")
            assert result == "The image shows a red square."

    def test_query_http_error(self):
        with patch("curator.look.urllib") as mock_urllib:
            import urllib.error
            mock_exc = urllib.error.HTTPError("url", 500, "Internal Error", {}, None)
            mock_exc.fp = MagicMock()
            mock_exc.fp.read.return_value = b"server error"
            mock_urllib.request.urlopen.side_effect = mock_exc
            mock_urllib.error = urllib.error

            images = [("base64data", "image/png")]
            with pytest.raises(LookError) as exc:
                _query_vision_model(images, "What do you see?")
            assert exc.value.exit_code == 3

    def test_query_timeout(self):
        with patch("curator.look.urllib") as mock_urllib:
            import urllib.error
            mock_urllib.request.urlopen.side_effect = urllib.error.URLError("timeout")
            mock_urllib.error = urllib.error

            images = [("base64data", "image/png")]
            with pytest.raises(LookError) as exc:
                _query_vision_model(images, "What do you see?", timeout=1.0)
            assert exc.value.exit_code == 3

    def test_query_empty_response(self):
        import urllib.error
        with patch("curator.look.urllib") as mock_urllib:
            mock_resp = MagicMock()
            mock_resp.status = 200
            mock_resp.read.return_value = json.dumps({"choices": []}).encode()
            mock_urllib.request.urlopen.return_value.__enter__.return_value = mock_resp
            mock_urllib.error = urllib.error

            images = [("base64data", "image/png")]
            with pytest.raises(LookError) as exc:
                _query_vision_model(images, "What do you see?")
            assert exc.value.exit_code == 3


class TestLocking:
    """Tests for the file lock mechanism."""

    def test_acquire_and_release_lock(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        lock_path = tmp_path / "curator" / ".look.lock"
        monkeypatch.setenv("CURATOR_DB", str(lock_path.parent / "curator.db"))
        acquired, wait = _acquire_lock()
        assert acquired is True
        assert wait >= 0
        assert lock_path.exists()
        _release_lock()
        # Lock file stays but is unlocked; the fd is closed

    def test_lock_blocks_second_acquire(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        lock_path = tmp_path / "curator" / ".look.lock"
        monkeypatch.setenv("CURATOR_DB", str(lock_path.parent / "curator.db"))
        with patch("curator.look.LOOK_MAX_WAIT_S", 0.5):
            acquired1, _ = _acquire_lock()
            assert acquired1 is True
            acquired2, wait = _acquire_lock()
            assert acquired2 is False
            assert wait >= 0.5
            _release_lock()

    def test_lock_released_on_process_exit(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        """Test that lock is released when _release_lock is called."""
        lock_path = tmp_path / "curator" / ".look.lock"
        monkeypatch.setenv("CURATOR_DB", str(lock_path.parent / "curator.db"))
        # Acquire lock
        acquired, _ = _acquire_lock()
        assert acquired is True
        # Release lock
        _release_lock()
        # Should be able to acquire again
        acquired2, _ = _acquire_lock()
        assert acquired2 is True
        _release_lock()


class TestLockContention:
    """Tests for lock contention across different directories/processes."""

    def test_two_processes_wait_for_lock(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        """Two processes in different directories wait for each other's lock."""
        import threading
        import time

        lock_path = tmp_path / "curator" / ".look.lock"
        monkeypatch.setenv("CURATOR_DB", str(lock_path.parent / "curator.db"))

        results = {"first_acquired": False, "second_waited": False, "second_acquired": False}

        def first_process():
            acquired, _ = _acquire_lock()
            results["first_acquired"] = acquired
            if acquired:
                time.sleep(0.3)  # Hold lock for a bit
                _release_lock()

        def second_process():
            time.sleep(0.1)  # Let first process acquire first
            acquired, wait = _acquire_lock()
            results["second_waited"] = wait > 0.1
            results["second_acquired"] = acquired
            if acquired:
                _release_lock()

        t1 = threading.Thread(target=first_process)
        t2 = threading.Thread(target=second_process)
        t1.start()
        t2.start()
        t1.join(timeout=5.0)
        t2.join(timeout=5.0)

        assert results["first_acquired"] is True
        assert results["second_waited"] is True
        assert results["second_acquired"] is True

    def test_lock_works_from_foreign_directory(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        """Lock works correctly when called from a directory outside the worktree."""
        lock_path = tmp_path / "curator" / ".look.lock"
        monkeypatch.setenv("CURATOR_DB", str(lock_path.parent / "curator.db"))

        # Create a foreign directory and change to it
        foreign_dir = tmp_path / "foreign"
        foreign_dir.mkdir()
        old_cwd = os.getcwd()
        try:
            os.chdir(foreign_dir)
            # Should still be able to acquire lock (uses CURATOR_DB env var)
            acquired, _ = _acquire_lock()
            assert acquired is True
            _release_lock()
        finally:
            os.chdir(old_cwd)


class TestBrokenImage:
    """Tests for broken/corrupted image handling."""

    def test_corrupted_image_exits_2(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        pytest.importorskip("PIL")
        """A corrupted image file should raise LookError with exit code 2."""
        worktree = tmp_path / "wt"
        worktree.mkdir()
        artifact_dir = worktree / "data" / "curator" / "artifacts"
        artifact_dir.mkdir(parents=True)

        # Create a corrupted PNG file
        img = worktree / "corrupted.png"
        img.write_bytes(b"not a valid png file")

        with patch("curator.look._vision_health_check", return_value=True):
            with patch("curator.look._acquire_lock", return_value=(True, 0.0)):
                with patch("curator.look._release_lock"):
                    with pytest.raises(LookError) as exc:
                        run_look([str(img)], "What is this?", str(worktree))
        assert exc.value.exit_code == 2
        assert "Failed to decode image" in str(exc.value) or "Unsupported image format" in str(exc.value)

    def test_truncated_image_exits_2(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        pytest.importorskip("PIL")
        """A truncated image file should raise LookError with exit code 2."""
        worktree = tmp_path / "wt"
        worktree.mkdir()
        artifact_dir = worktree / "data" / "curator" / "artifacts"
        artifact_dir.mkdir(parents=True)

        # Create a truncated PNG (valid header but incomplete)
        img = worktree / "truncated.png"
        img.write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x10\x00\x00\x00\x10")

        with patch("curator.look._vision_health_check", return_value=True):
            with patch("curator.look._acquire_lock", return_value=(True, 0.0)):
                with patch("curator.look._release_lock"):
                    with pytest.raises(LookError) as exc:
                        run_look([str(img)], "What is this?", str(worktree))
        assert exc.value.exit_code == 2
        assert "Failed to decode image" in str(exc.value) or "Unsupported image format" in str(exc.value)


class TestPromptCommand:
    """Tests for the prompt command shown to jobs."""

    def test_prompt_shows_curator_look_command(self):
        """The vision helper prompt should show the curator-look command."""
        result = add_ui_job_instructions("frontend_ui", "Build a page")
        assert result is not None
        assert "curator-look" in result
        assert "IMAGE.png" in result
        assert "PLAYWRIGHT_BROWSERS_PATH" in result

    def test_prompt_command_works_from_any_directory(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        """The curator-look command should be invokable from any directory."""
        # This test verifies the wrapper script concept - the command should work
        # regardless of the current working directory because it uses absolute paths
        lock_path = tmp_path / "curator" / ".look.lock"
        monkeypatch.setenv("CURATOR_DB", str(lock_path.parent / "curator.db"))

        # Simulate being in a different directory (like a SharedLLM worktree)
        foreign_dir = tmp_path / "sharedllm_worktree"
        foreign_dir.mkdir()
        old_cwd = os.getcwd()
        try:
            os.chdir(foreign_dir)
            # The lock should still work because it uses CURATOR_DB
            acquired, _ = _acquire_lock()
            assert acquired is True
            _release_lock()
        finally:
            os.chdir(old_cwd)


class TestRunLook:
    """Integration tests for the run_look function."""

    def test_success_single_image(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        worktree = tmp_path / "wt"
        worktree.mkdir()
        artifact_dir = worktree / "data" / "curator" / "artifacts"
        artifact_dir.mkdir(parents=True)

        img = worktree / "screen.png"
        make_test_image(img)

        with patch("curator.look._vision_health_check", return_value=True):
            with patch("curator.look._query_vision_model", return_value="A red screen") as mock_query:
                with patch("curator.look._acquire_lock", return_value=(True, 0.0)):
                    with patch("curator.look._release_lock"):
                        exit_code = run_look([str(img)], "What is this?", str(worktree))
        assert exit_code == 0
        mock_query.assert_called_once()

    def test_success_two_images(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        worktree = tmp_path / "wt"
        worktree.mkdir()
        artifact_dir = worktree / "data" / "curator" / "artifacts"
        artifact_dir.mkdir(parents=True)

        img1 = worktree / "screen1.png"
        img2 = worktree / "screen2.png"
        make_test_image(img1)
        make_test_image(img2)

        with patch("curator.look._vision_health_check", return_value=True):
            with patch("curator.look._query_vision_model", return_value="Image 1 is red, image 2 is red") as mock_query:
                with patch("curator.look._acquire_lock", return_value=(True, 0.0)):
                    with patch("curator.look._release_lock"):
                        exit_code = run_look([str(img1), str(img2)], "Compare them", str(worktree))
        assert exit_code == 0
        mock_query.assert_called_once()

    def test_vision_unavailable(self, tmp_path: Path):
        worktree = tmp_path / "wt"
        worktree.mkdir()
        img = worktree / "screen.png"
        make_test_image(img)

        with patch("curator.look._vision_health_check", return_value=False):
            with patch("curator.look._acquire_lock", return_value=(True, 0.0)):
                with patch("curator.look._release_lock"):
                    with pytest.raises(LookError) as exc:
                        run_look([str(img)], "What is this?", str(worktree))
        assert exc.value.exit_code == 3
        assert "vision model not available" in str(exc.value)

    def test_lock_busy(self, tmp_path: Path):
        worktree = tmp_path / "wt"
        worktree.mkdir()
        img = worktree / "screen.png"
        make_test_image(img)

        with patch("curator.look._vision_health_check", return_value=True):
            with patch("curator.look._acquire_lock", return_value=(False, 30.0)):
                with pytest.raises(LookError) as exc:
                    run_look([str(img)], "What is this?", str(worktree))
        assert exc.value.exit_code == 3
        assert "lock timeout" in str(exc.value)

    def test_too_many_images(self, tmp_path: Path):
        worktree = tmp_path / "wt"
        worktree.mkdir()
        img = worktree / "screen.png"
        make_test_image(img)

        with pytest.raises(LookError) as exc:
            run_look([str(img), str(img), str(img)], "What is this?", str(worktree))
        assert exc.value.exit_code == 2
        assert "At most two images" in str(exc.value)

    def test_no_images(self, tmp_path: Path):
        with pytest.raises(LookError) as exc:
            run_look([], "What is this?")
        assert exc.value.exit_code == 2
        assert "Usage" in str(exc.value)

    def test_default_question_single_image(self, tmp_path: Path):
        worktree = tmp_path / "wt"
        worktree.mkdir()
        img = worktree / "screen.png"
        make_test_image(img)

        with patch("curator.look._vision_health_check", return_value=True):
            with patch("curator.look._query_vision_model", return_value="OK") as mock_query:
                with patch("curator.look._acquire_lock", return_value=(True, 0.0)):
                    with patch("curator.look._release_lock"):
                        run_look([str(img)], None, str(worktree))
        # Check that default question was used
        call_args = mock_query.call_args
        assert "describe the screen" in call_args[0][1].lower()

    def test_default_question_two_images(self, tmp_path: Path):
        worktree = tmp_path / "wt"
        worktree.mkdir()
        img1 = worktree / "screen1.png"
        img2 = worktree / "screen2.png"
        make_test_image(img1)
        make_test_image(img2)

        with patch("curator.look._vision_health_check", return_value=True):
            with patch("curator.look._query_vision_model", return_value="OK") as mock_query:
                with patch("curator.look._acquire_lock", return_value=(True, 0.0)):
                    with patch("curator.look._release_lock"):
                        run_look([str(img1), str(img2)], None, str(worktree))
        call_args = mock_query.call_args
        assert "compare" in call_args[0][1].lower()


class TestUIJobInstructions:
    """Tests for the UI job brief instruction lines."""

    def test_added_for_frontend_ui_kind(self):
        result = add_ui_job_instructions("frontend_ui", "Build a page")
        assert result is not None
        assert "Vision helper" in result
        assert "curator-look" in result
        assert "PLAYWRIGHT_BROWSERS_PATH" in result

    def test_added_for_screenshot_in_brief(self):
        result = add_ui_job_instructions("backend_agentic", "Fix the screenshot rendering")
        assert result is not None
        assert "Vision helper" in result

    def test_added_for_layout_in_brief(self):
        result = add_ui_job_instructions("backend_agentic", "Fix the layout issue")
        assert result is not None
        assert "Vision helper" in result

    def test_added_for_tsx_in_brief(self):
        result = add_ui_job_instructions("backend_agentic", "Fix the Component.tsx file")
        assert result is not None
        assert "Vision helper" in result

    def test_not_added_for_ui_word_in_brief(self):
        # "ui" as a standalone word no longer triggers (too many false positives)
        result = add_ui_job_instructions("backend_agentic", "UI component broken")
        assert result is None

    def test_not_added_for_frontend_word_in_brief(self):
        # "frontend" as a standalone word no longer triggers
        result = add_ui_job_instructions("backend_agentic", "Frontend styling broken")
        assert result is None

    def test_not_added_for_non_ui_kind(self):
        result = add_ui_job_instructions("backend_agentic", "Fix the API endpoint")
        assert result is None

    def test_not_added_for_tests_ci_kind(self):
        result = add_ui_job_instructions("tests_ci", "Fix failing tests")
        assert result is None

    def test_not_added_for_reasoning_kind(self):
        result = add_ui_job_instructions("reasoning_planning", "Plan the architecture")
        assert result is None

    def test_ui_word_substring_not_false_positive(self):
        # "build", "guide", "unit" must not trigger the word-boundary match.
        result = add_ui_job_instructions("backend_agentic", "Rebuild the guide and the unit.\n")
        assert result is None


class TestCLI:
    """Tests for the CLI entry point."""

    def test_cli_success(self, tmp_path: Path, capsys: pytest.CaptureFixture):
        worktree = tmp_path / "wt"
        worktree.mkdir()
        img = worktree / "screen.png"
        make_test_image(img)

        with patch("curator.look._vision_health_check", return_value=True):
            with patch("curator.look._query_vision_model", return_value="A red screen"):
                with patch("curator.look._acquire_lock", return_value=(True, 0.0)):
                    with patch("curator.look._release_lock"):
                        from curator.look import main
                        exit_code = main([str(img), "What is this?", "--worktree", str(worktree)])
        assert exit_code == 0
        out = capsys.readouterr().out
        assert "A red screen" in out

    def test_cli_json_output(self, tmp_path: Path, capsys: pytest.CaptureFixture):
        worktree = tmp_path / "wt"
        worktree.mkdir()
        img = worktree / "screen.png"
        make_test_image(img)

        with patch("curator.look._vision_health_check", return_value=True):
            with patch("curator.look._query_vision_model", return_value="A red screen"):
                with patch("curator.look._acquire_lock", return_value=(True, 0.0)):
                    with patch("curator.look._release_lock"):
                        from curator.look import main
                        exit_code = main(["--json", str(img), "What is this?", "--worktree", str(worktree)])
        assert exit_code == 0
        out = capsys.readouterr().out
        # Should be plain text still (the look command prints the answer directly)
        assert "A red screen" in out

    def test_cli_error_json(self, tmp_path: Path, capsys: pytest.CaptureFixture):
        worktree = tmp_path / "wt"
        worktree.mkdir()
        img = worktree / "screen.png"
        make_test_image(img)

        with patch("curator.look._vision_health_check", return_value=False):
            with patch("curator.look._acquire_lock", return_value=(True, 0.0)):
                with patch("curator.look._release_lock"):
                    from curator.look import main
                    exit_code = main(["--json", str(img), "What is this?", "--worktree", str(worktree)])
        assert exit_code == 3
        out = capsys.readouterr().err
        data = json.loads(out.strip())
        assert data["exit_code"] == 3
        assert "vision model not available" in data["error"]


@pytest.mark.live
class TestIntegrationWithFakeServer:
    """Tests using a fake HTTP server for the vision model."""

    def test_success_with_fake_server(self, tmp_path: Path):
        """Test successful vision query using a fake HTTP server."""
        import threading
        from http.server import BaseHTTPRequestHandler, HTTPServer

        worktree = tmp_path / "wt"
        worktree.mkdir()
        img = worktree / "screen.png"
        make_test_image(img)

        responses = {"count": 0}

        class VisionHandler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == "/health":
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(b"OK")
                else:
                    self.send_response(404)
                    self.end_headers()

            def do_POST(self):
                if self.path == "/v1/chat/completions":
                    responses["count"] += 1
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(json.dumps({
                        "choices": [{"message": {"content": "The image shows a test pattern."}}]
                    }).encode())
                else:
                    self.send_response(404)
                    self.end_headers()

            def log_message(self, format, *args):
                pass

        server = HTTPServer(("127.0.0.1", 0), VisionHandler)
        port = server.server_address[1]
        server_thread = threading.Thread(target=server.serve_forever, daemon=True)
        server_thread.start()

        try:
            with patch.dict(os.environ, {"VISION_LLAMA_SERVER_URL": f"http://127.0.0.1:{port}"}):
                with patch("curator.look._acquire_lock", return_value=(True, 0.0)):
                    with patch("curator.look._release_lock"):
                        exit_code = run_look([str(img)], "What is this?", str(worktree))
            assert exit_code == 0
            assert responses["count"] == 1
        finally:
            server.shutdown()
            server.server_close()

    def test_server_down(self, tmp_path: Path):
        """Test behavior when vision server is down."""
        worktree = tmp_path / "wt"
        worktree.mkdir()
        img = worktree / "screen.png"
        make_test_image(img)

        # Use a port where nothing is listening
        with patch.dict(os.environ, {"VISION_LLAMA_SERVER_URL": "http://127.0.0.1:9999"}):
            with patch("curator.look._acquire_lock", return_value=(True, 0.0)):
                with patch("curator.look._release_lock"):
                    with pytest.raises(LookError) as exc:
                        run_look([str(img)], "What is this?", str(worktree))
        assert exc.value.exit_code == 3
        assert "vision model not available" in str(exc.value)

    def test_timeout(self, tmp_path: Path):
        """Health check times out: exit 3, "vision model not available"."""
        import threading
        import time
        from http.server import BaseHTTPRequestHandler, HTTPServer

        worktree = tmp_path / "wt"
        worktree.mkdir()
        img = worktree / "screen.png"
        make_test_image(img)

        class SlowHealthHandler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == "/health":
                    time.sleep(2)  # Longer than the patched health timeout
                    self.send_response(200)
                    self.end_headers()
                else:
                    self.send_response(404)
                    self.end_headers()

            def do_POST(self):
                self.send_response(404)
                self.end_headers()

            def log_message(self, format, *args):
                pass

        server = HTTPServer(("127.0.0.1", 0), SlowHealthHandler)
        port = server.server_address[1]
        server_thread = threading.Thread(target=server.serve_forever, daemon=True)
        server_thread.start()

        try:
            with patch.dict(os.environ, {"VISION_LLAMA_SERVER_URL": f"http://127.0.0.1:{port}"}):
                with patch("curator.look._acquire_lock", return_value=(True, 0.0)):
                    with patch("curator.look._release_lock"):
                        with patch("curator.look.LOOK_HEALTH_TIMEOUT_S", 0.5):
                            with pytest.raises(LookError) as exc:
                                run_look([str(img)], "What is this?", str(worktree))
            assert exc.value.exit_code == 3
            assert "not available" in str(exc.value)
        finally:
            server.shutdown()
            server.server_close()

    def test_query_timeout(self, tmp_path: Path):
        """Query times out against a slow server: exit 3."""
        import threading
        import time
        from http.server import BaseHTTPRequestHandler, HTTPServer

        worktree = tmp_path / "wt"
        worktree.mkdir()
        img = worktree / "screen.png"
        make_test_image(img)

        class SlowPostHandler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == "/health":
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(b"OK")
                else:
                    self.send_response(404)
                    self.end_headers()

            def do_POST(self):
                time.sleep(2)  # Longer than the patched query timeout
                self.send_response(200)
                self.end_headers()

            def log_message(self, format, *args):
                pass

        server = HTTPServer(("127.0.0.1", 0), SlowPostHandler)
        port = server.server_address[1]
        server_thread = threading.Thread(target=server.serve_forever, daemon=True)
        server_thread.start()

        try:
            with patch.dict(os.environ, {"VISION_LLAMA_SERVER_URL": f"http://127.0.0.1:{port}"}):
                with patch("curator.look._acquire_lock", return_value=(True, 0.0)):
                    with patch("curator.look._release_lock"):
                        with patch("curator.look.LOOK_TIMEOUT_S", 0.5):
                            with pytest.raises(LookError) as exc:
                                run_look([str(img)], "What is this?", str(worktree))
            assert exc.value.exit_code == 3
        finally:
            server.shutdown()
            server.server_close()

    def test_busy_lock(self, tmp_path: Path):
        """A busy lock blocks the call before any HTTP happens."""
        worktree = tmp_path / "wt"
        worktree.mkdir()
        img = worktree / "screen.png"
        make_test_image(img)

        lock_path = tmp_path / ".look.lock"
        # Hold the lock with this process (alive), so the lock is busy.
        lock_path.write_text(f"{os.getpid()}\n{time.time()}\n")

        try:
            with patch("curator.look.LOOK_LOCK_PATH", lock_path), \
                 patch("curator.look.LOOK_MAX_WAIT_S", 1.0):
                with pytest.raises(LookError) as exc:
                    run_look([str(img)], "Q", str(worktree))
                assert exc.value.exit_code == 3
                assert "lock timeout" in str(exc.value)
        finally:
            lock_path.unlink(missing_ok=True)

    def test_path_escape_via_symlink(self, tmp_path: Path):
        """Test that symlinks outside allowed dirs are rejected."""
        worktree = tmp_path / "wt"
        worktree.mkdir()
        artifact_dir = worktree / "data" / "curator" / "artifacts"
        artifact_dir.mkdir(parents=True)

        # Create a file outside
        outside = tmp_path / "outside.png"
        make_test_image(outside)

        # Create symlink inside worktree pointing outside
        link = worktree / "link.png"
        link.symlink_to(outside)

        with pytest.raises(LookError) as exc:
            run_look([str(link)], "What is this?", str(worktree))
        assert exc.value.exit_code == 2
        assert "must be inside" in str(exc.value)

    def test_wrong_type(self, tmp_path: Path):
        """Test that non-image files are rejected."""
        worktree = tmp_path / "wt"
        worktree.mkdir()
        artifact_dir = worktree / "data" / "curator" / "artifacts"
        artifact_dir.mkdir(parents=True)

        txt = worktree / "readme.txt"
        txt.write_text("not an image")

        with pytest.raises(LookError) as exc:
            run_look([str(txt)], "What is this?", str(worktree))
        assert exc.value.exit_code == 2
        assert "Unsupported image format" in str(exc.value)

    def test_too_large(self, tmp_path: Path):
        """Test that oversized images are rejected."""
        worktree = tmp_path / "wt"
        worktree.mkdir()
        artifact_dir = worktree / "data" / "curator" / "artifacts"
        artifact_dir.mkdir(parents=True)

        img = worktree / "large.png"
        img.write_bytes(b"x" * (6 * 1024 * 1024))  # 6 MB

        with pytest.raises(LookError) as exc:
            run_look([str(img)], "What is this?", str(worktree))
        assert exc.value.exit_code == 2
        assert "too large" in str(exc.value)

    def test_two_images(self, tmp_path: Path):
        """Test comparing two images."""
        import threading
        from http.server import BaseHTTPRequestHandler, HTTPServer

        worktree = tmp_path / "wt"
        worktree.mkdir()
        img1 = worktree / "screen1.png"
        img2 = worktree / "screen2.png"
        make_test_image(img1)
        make_test_image(img2)

        class VisionHandler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == "/health":
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(b"OK")
                else:
                    self.send_response(404)
                    self.end_headers()

            def do_POST(self):
                if self.path == "/v1/chat/completions":
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(json.dumps({
                        "choices": [{"message": {"content": "Images are similar."}}]
                    }).encode())
                else:
                    self.send_response(404)
                    self.end_headers()

            def log_message(self, format, *args):
                pass

        server = HTTPServer(("127.0.0.1", 0), VisionHandler)
        port = server.server_address[1]
        server_thread = threading.Thread(target=server.serve_forever, daemon=True)
        server_thread.start()

        try:
            with patch.dict(os.environ, {"VISION_LLAMA_SERVER_URL": f"http://127.0.0.1:{port}"}):
                with patch("curator.look._acquire_lock", return_value=(True, 0.0)):
                    with patch("curator.look._release_lock"):
                        exit_code = run_look([str(img1), str(img2)], "Compare them", str(worktree))
            assert exit_code == 0
        finally:
            server.shutdown()
            server.server_close()


class TestSymlinkResolution:
    """Tests for symlink handling."""

    def test_symlink_inside_worktree(self, tmp_path: Path):
        worktree = tmp_path / "wt"
        worktree.mkdir()
        artifact_dir = worktree / "data" / "curator" / "artifacts"
        artifact_dir.mkdir(parents=True)

        real_img = worktree / "real.png"
        make_test_image(real_img)

        link = worktree / "link.png"
        link.symlink_to(real_img)

        resolved = _resolve_image_path(str(link), worktree, artifact_dir)
        assert resolved == real_img.resolve()

    def test_symlink_to_artifact_dir(self, tmp_path: Path):
        worktree = tmp_path / "wt"
        worktree.mkdir()
        artifact_dir = worktree / "data" / "curator" / "artifacts"
        artifact_dir.mkdir(parents=True)

        real_img = artifact_dir / "real.png"
        make_test_image(real_img)

        link = worktree / "link.png"
        link.symlink_to(real_img)

        resolved = _resolve_image_path(str(link), worktree, artifact_dir)
        assert resolved == real_img.resolve()

class TestSupervisorPromptVisionHelper:
    """The vision helper lines are added to the prompt only for UI jobs."""

    def _make_supervisor(self, tmp_path: Path):
        from curator.store import Store
        from tests.curator_fakes import Clock, FakeHarness
        from tests.test_curator_supervisor import make_supervisor

        store = Store(tmp_path / "curator.db")
        harness = FakeHarness(worktree=str(tmp_path))
        clock = Clock()
        supervisor = make_supervisor(store, harness, lambda *a, **k: None, clock)
        return supervisor, store

    def _prompt_with_brief(self, supervisor, store, tmp_path: Path, brief_text: str, kind: str) -> str:
        brief = tmp_path / "brief.md"
        brief.write_text(brief_text, encoding="utf-8")
        return supervisor._prompt(str(brief), resume=False, job={"kind": kind})

    def test_ui_kind_includes_lines(self, tmp_path: Path):
        supervisor, store = self._make_supervisor(tmp_path)
        try:
            prompt = self._prompt_with_brief(supervisor, store, tmp_path, "Fix the page.\n", "frontend_ui")
        finally:
            store.close()
        assert "## Vision helper" in prompt
        assert "curator-look" in prompt
        assert "PLAYWRIGHT_BROWSERS_PATH" in prompt

    def test_screenshot_brief_includes_lines(self, tmp_path: Path):
        supervisor, store = self._make_supervisor(tmp_path)
        try:
            prompt = self._prompt_with_brief(supervisor, store, tmp_path, "Fix the screenshot rendering.\n", "backend_agentic")
        finally:
            store.close()
        assert "## Vision helper" in prompt

    def test_non_ui_kind_excludes_lines(self, tmp_path: Path):
        supervisor, store = self._make_supervisor(tmp_path)
        try:
            prompt = self._prompt_with_brief(supervisor, store, tmp_path, "Fix the parser.\n", "backend_agentic")
        finally:
            store.close()
        assert "## Vision helper" not in prompt

    def test_ui_word_substring_not_false_positive(self, tmp_path: Path):
        # "build", "guide", "unit" must not trigger the word-boundary match.
        supervisor, store = self._make_supervisor(tmp_path)
        try:
            prompt = self._prompt_with_brief(supervisor, store, tmp_path, "Rebuild the guide and the unit.\n", "backend_agentic")
        finally:
            store.close()
        assert "## Vision helper" not in prompt



def test_the_command_finds_an_image_by_its_name_in_the_job_folder(tmp_path):
    """The wrapper used to change folder first, so a job's own picture was never found."""
    import os
    import subprocess

    script = Path(__file__).resolve().parents[1] / "curator" / "curator-look.sh"
    (tmp_path / "shot.png").write_bytes(b"not a picture")
    env = {**os.environ, "CURATOR_DB": str(tmp_path / "db" / "curator.db"), "VISION_LLAMA_SERVER_URL": "http://127.0.0.1:9"}
    env.pop("CURATOR_WORKTREE", None)

    def run(*args):
        return subprocess.run(["bash", str(script), *args], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60)

    found = run("shot.png", "what is this?")
    assert "not found" not in found.stderr.lower()
    outside = run("/etc/hostname", "what is this?")
    assert outside.returncode == 2 and "inside the job's worktree" in outside.stderr


def test_ui_jobs_get_the_design_bar_and_others_do_not() -> None:
    from curator.look import DESIGN_BAR, add_ui_job_instructions

    assert DESIGN_BAR in (add_ui_job_instructions("frontend_ui", "Any brief") or "")
    assert DESIGN_BAR in (add_ui_job_instructions("backend_agentic", "Change src/pages/Home.tsx") or "")
    assert add_ui_job_instructions("backend_agentic", "Fix the scheduler") is None


def test_a_loaded_chat_model_that_sees_is_asked_instead_of_the_slow_vision_server(monkeypatch):
    """On the processor one screen took minutes; the model that is in memory anyway needs seconds."""
    from curator import look

    asked = []

    def answer(request, timeout=None):
        url = request if isinstance(request, str) else request.full_url
        asked.append((url, None if isinstance(request, str) else json.loads(request.data)["model"]))
        body = {"data": listed} if url.endswith("/v1/vision/models") else {"choices": [{"message": {"content": "ok"}}]}
        response = MagicMock(status=200)
        response.read.return_value = json.dumps(body).encode()
        response.__enter__.return_value = response
        return response

    monkeypatch.setenv("PROXY_URL", "http://proxy.test")
    monkeypatch.setenv("VISION_LLAMA_SERVER_URL", "http://vision.test")
    monkeypatch.setattr(look.urllib.request, "urlopen", answer)
    listed = [{"id": "chat-model:q4", "loaded": True}, {"id": "small-vl:7b", "loaded": False}]
    assert look._query_vision_model([("abc", "image/png")], "What is this?") == "ok"
    assert asked[-1] == ("http://proxy.test/v1/chat/completions", "chat-model:q4")

    listed = [{"id": "chat-model:q4", "loaded": False}]  # looking must never load a model
    look._query_vision_model([("abc", "image/png")], "What is this?")
    assert asked[-1] == ("http://vision.test/v1/chat/completions", "vision")


def test_background_work_uses_the_households_own_model_even_when_another_is_loaded(monkeypatch):
    from curator import look

    runtime = {"loaded_models": [{"name": "stranger:q4", "engine": "main"}, {"name": "small-vl:7b", "engine": "vision"}]}

    def answer(url, timeout=None):
        response = MagicMock(status=200)
        response.read.return_value = json.dumps(runtime).encode()
        response.__enter__.return_value = response
        return response

    monkeypatch.setenv("PROXY_URL", "http://proxy.test")
    monkeypatch.setattr(look.urllib.request, "urlopen", answer)
    assert look.household_chat_models() == {"stranger:q4"}  # nobody named one: do not swap
    runtime["home_model"] = "home:q4"
    assert look.household_chat_models() == {"home:q4"}
    monkeypatch.setattr(look.urllib.request, "urlopen", MagicMock(side_effect=OSError("restarting")))
    assert look.household_chat_models() == set()  # silent for a moment is no leave to load any model
    monkeypatch.delenv("PROXY_URL")
    assert look.household_chat_models() is None
