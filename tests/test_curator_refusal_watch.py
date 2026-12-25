"""A run whose provider refuses again and again is ended at once, so the next model can start.

A small script stands in for OpenCode; the runs themselves are real processes.
"""

from __future__ import annotations

import sys
import time

import pytest

from curator import harness
from curator.harness import OpenCodeClient, refused_for_good

REFUSED = "! retrying (attempt {}): Rate limit exceeded for model x"

#: ``run`` refuses for a minute, or says what the model name asks for.
FAKE = """#!{python}
import sys, time
sys.stdin.read()
kind = sys.argv[sys.argv.index("-m") + 1]
for n in range(1, 3 if kind == "hiccup" else 60):
    print(f"! retrying (attempt {{n}}): Rate limit exceeded for model x", file=sys.stderr, flush=True)
    time.sleep(0.05 if n < 4 else 1)
print("the work is done", flush=True)
"""


@pytest.fixture()
def client(tmp_path, monkeypatch):
    binary = tmp_path / "opencode"
    binary.write_text(FAKE.format(python=sys.executable))
    binary.chmod(0o755)
    monkeypatch.setattr(harness, "_REFUSAL_POLL_S", 0.05)
    client = OpenCodeClient(binary=str(binary))
    client.ended = []
    monkeypatch.setattr(client, "sessions_in_worktree", lambda _cwd: [])
    monkeypatch.setattr(client, "interrupt_session", lambda sid, cwd: client.ended.append(sid))
    return client


@pytest.mark.parametrize(
    ("said", "expected"),
    [
        (REFUSED.format(3), True),
        ("> build\n" + REFUSED.format(11) + "\n\n", True),
        (REFUSED.format(2), False),
        (REFUSED.format(5) + "\n$ ls\nweb", False),
        ("", False),
    ],
)
def test_only_a_provider_that_refuses_now_counts(said, expected):
    assert refused_for_good(said) is expected


def test_a_refused_review_ends_and_its_session_with_it(client, tmp_path):
    begun = time.monotonic()
    result = client.probe("refused", "hello", cwd=str(tmp_path), timeout=50, session_id="ses_1")
    assert time.monotonic() - begun < 20
    assert result.returncode != 0 and "Rate limit" in result.stderr
    assert client.ended == ["ses_1"]


def test_a_hiccup_does_not_end_a_review(client, tmp_path):
    result = client.probe("hiccup", "hello", cwd=str(tmp_path), timeout=50, session_id="ses_1")
    assert result.returncode == 0 and "the work is done" in result.stdout and client.ended == []


def test_a_refused_worker_ends_and_an_older_refusal_in_its_log_does_not_count(client, tmp_path):
    log = tmp_path / "run.log"
    log.write_text(REFUSED.format(11) + "\n")
    good = client.run("hiccup", "hello", cwd=str(tmp_path), log_path=str(log), session_id="ses_1")
    assert good.wait(timeout=20) == 0 and client.ended == []
    refused = client.run("refused", "hello", cwd=str(tmp_path), log_path=str(log), session_id="ses_2")
    assert refused.wait(timeout=20) != 0 and client.ended == ["ses_2"]
