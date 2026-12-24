"""Hidden check for the codebase_question task.

Verifies two things:
1. answer.txt holds the correct total (378).
2. No file other than answer.txt was added or changed. The task forbids
   touching anything else, so any other change fails the check.
"""

import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EXPECTED_ANSWER = "378"
# The check file itself is copied in by the runner after the work is done, and
# answer.txt is the only file the task allows. Everything else is noise.
ALLOWED = {"answer.txt", Path(__file__).name}
NOISE_PREFIXES = ("__pycache__",)
NOISE_SUFFIXES = (".pyc",)


def _git_status() -> str:
    result = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
    )
    if result.returncode != 0:
        raise AssertionError(f"git status failed: {result.stderr.strip()}")
    return result.stdout


def _changed_paths(status: str) -> list[str]:
    paths = []
    for line in status.splitlines():
        entry = line[3:].strip()
        if " -> " in entry:
            entry = entry.split(" -> ")[-1].strip()
        paths.append(entry)
    return paths


def _is_noise(path: str) -> bool:
    name = Path(path).name
    return path.startswith(NOISE_PREFIXES) or name.endswith(NOISE_SUFFIXES)


class TestCodebaseQuestion(unittest.TestCase):
    def test_answer_is_correct(self):
        answer_file = ROOT / "answer.txt"
        self.assertTrue(answer_file.is_file(), "answer.txt is missing")
        answer = answer_file.read_text(encoding="utf-8").strip()
        self.assertEqual(
            answer,
            EXPECTED_ANSWER,
            f"answer.txt should be {EXPECTED_ANSWER}, got {answer!r}",
        )

    def test_no_other_file_changed(self):
        status = _git_status()
        offenders = [
            path
            for path in _changed_paths(status)
            if path not in ALLOWED and not _is_noise(path)
        ]
        self.assertEqual(
            offenders,
            [],
            "only answer.txt may be added or changed, but these also changed: "
            + ", ".join(offenders),
        )


if __name__ == "__main__":
    unittest.main()
