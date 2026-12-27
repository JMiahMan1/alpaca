"""pi_setup: the idempotent credential sync into PI's auth.json.

Hermetic: temporary PI home, a fake OpenCode auth file, and environment keys
set through monkeypatch. No test prints or reads a real secret; the distinctive
values below are test fixtures, not credentials.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

import curator.pi_setup as pi_setup


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch):
    """No ambient provider keys leak into these tests."""
    for key in pi_setup.PROVIDER_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.delenv("CLOUDFLARE_ACCOUNT_ID", raising=False)
    monkeypatch.delenv("CURATOR_OPENCODE_HOST_AUTH", raising=False)
    monkeypatch.delenv("CURATOR_PI_HOME", raising=False)
    monkeypatch.delenv("PI_CODING_AGENT_DIR", raising=False)


def test_merged_maps_opencode_provider_names():
    host_auth = {
        "openrouter": {"type": "api", "key": "sk-or-fixture"},
        "cloudflare-workers-ai": {"type": "api", "key": "cf-fixture"},
        "some-unknown-provider": {"type": "api", "key": "ignored"},
    }
    merged = pi_setup.merged_pi_auth(host_auth, {}, {})
    assert merged["openrouter"] == {"type": "api_key", "key": "sk-or-fixture"}
    assert merged["cloudflare"] == {"type": "api_key", "key": "cf-fixture"}
    # A provider PI does not know is skipped, not copied as noise.
    assert "some-unknown-provider" not in merged


def test_merged_fills_from_env_when_nothing_else_exists(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-env-fixture")
    monkeypatch.setenv("ORCAROUTER_API_KEY", "orca-fixture")
    merged = pi_setup.merged_pi_auth({}, {}, os.environ)
    assert merged["openrouter"]["key"] == "sk-or-env-fixture"
    assert merged["orcarouter"]["key"] == "orca-fixture"


def test_merged_existing_pi_entries_win():
    pi_auth = {"openrouter": {"type": "api_key", "key": "already-there"}}
    host_auth = {"openrouter": {"type": "api", "key": "host-key"}}
    merged = pi_setup.merged_pi_auth(host_auth, pi_auth, {"OPENROUTER_API_KEY": "env-key"})
    assert merged["openrouter"]["key"] == "already-there"


def test_merged_blank_pi_entry_is_filled_not_kept():
    pi_auth = {"groq": {"type": "api_key", "key": ""}}
    merged = pi_setup.merged_pi_auth({}, pi_auth, {"GROQ_API_KEY": "gsk-fixture"})
    assert merged["groq"]["key"] == "gsk-fixture"
    assert merged["groq"]["type"] == "api_key"


def test_merged_oauth_entry_is_untouched():
    pi_auth = {"anthropic": {"type": "oauth", "access": "tok"}}
    merged = pi_setup.merged_pi_auth(
        {"anthropic": {"type": "api", "key": "host"}}, pi_auth, {"ANTHROPIC_API_KEY": "env"}
    )
    assert merged["anthropic"] == {"type": "oauth", "access": "tok"}


def test_merged_never_writes_a_blank_key():
    merged = pi_setup.merged_pi_auth({}, {}, {})
    assert merged == {}


def test_merged_cloudflare_account_id_joins_the_token():
    merged = pi_setup.merged_pi_auth(
        {"cloudflare-workers-ai": {"type": "api", "key": "cf"}}, {}, {"CLOUDFLARE_ACCOUNT_ID": "acct-fixture"}
    )
    assert merged["cloudflare"]["env"]["CLOUDFLARE_ACCOUNT_ID"] == "acct-fixture"


def test_prepare_writes_auth_600_and_returns_provider_names(tmp_path: Path):
    pi_home = tmp_path / "pi-agent"
    host_auth = tmp_path / "oc-auth.json"
    host_auth.write_text(json.dumps({"openrouter": {"type": "api", "key": "sk-fixture"}}), encoding="utf-8")
    auth_path, providers = pi_setup.prepare(pi_home, host_auth_path=host_auth)
    assert auth_path == pi_home / "auth.json"
    assert providers == ["openrouter"]
    data = json.loads(auth_path.read_text(encoding="utf-8"))
    assert data["openrouter"]["key"] == "sk-fixture"
    assert oct(auth_path.stat().st_mode & 0o777) == "0o600"


def test_prepare_is_idempotent_and_preserves_config_files(tmp_path: Path):
    pi_home = tmp_path / "pi-agent"
    pi_home.mkdir()
    (pi_home / "settings.json").write_text('{"custom": true}', encoding="utf-8")
    (pi_home / "models-store.json").write_text('{"models": ["kept"]}', encoding="utf-8")
    host_auth = tmp_path / "oc-auth.json"
    host_auth.write_text(json.dumps({"nvidia": {"type": "api", "key": "nv-fixture"}}), encoding="utf-8")
    first_path, first_providers = pi_setup.prepare(pi_home, host_auth_path=host_auth)
    second_path, second_providers = pi_setup.prepare(pi_home, host_auth_path=host_auth)
    assert first_path == second_path
    assert first_providers == second_providers == ["nvidia"]
    # PI's own files are never created or modified by the sync.
    assert json.loads((pi_home / "settings.json").read_text(encoding="utf-8")) == {"custom": True}
    assert json.loads((pi_home / "models-store.json").read_text(encoding="utf-8")) == {"models": ["kept"]}


def test_prepare_with_missing_host_auth_uses_env_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("GEMINI_API_KEY", "gem-fixture")
    pi_home = tmp_path / "pi-agent"
    auth_path, providers = pi_setup.prepare(pi_home, host_auth_path=tmp_path / "absent.json")
    assert providers == ["google"]
    assert json.loads(auth_path.read_text(encoding="utf-8"))["google"]["key"] == "gem-fixture"


def test_prepare_corrupt_auth_is_replaced(tmp_path: Path):
    pi_home = tmp_path / "pi-agent"
    pi_home.mkdir()
    (pi_home / "auth.json").write_text("{ not json", encoding="utf-8")
    host_auth = tmp_path / "oc-auth.json"
    host_auth.write_text(json.dumps({"groq": {"type": "api", "key": "gsk-fixture"}}), encoding="utf-8")
    auth_path, providers = pi_setup.prepare(pi_home, host_auth_path=host_auth)
    assert providers == ["groq"]
    assert json.loads(auth_path.read_text(encoding="utf-8"))["groq"]["key"] == "gsk-fixture"


def test_prepare_non_dict_auth_is_never_touched(tmp_path: Path):
    pi_home = tmp_path / "pi-agent"
    pi_home.mkdir()
    original = "[1, 2, 3]"
    (pi_home / "auth.json").write_text(original, encoding="utf-8")
    host_auth = tmp_path / "oc-auth.json"
    host_auth.write_text(json.dumps({"groq": {"type": "api", "key": "gsk-fixture"}}), encoding="utf-8")
    auth_path, providers = pi_setup.prepare(pi_home, host_auth_path=host_auth)
    assert providers == []
    assert auth_path.read_text(encoding="utf-8") == original


def test_main_prints_provider_names_but_never_values(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    monkeypatch.setenv("CURATOR_PI_HOME", str(tmp_path / "pi-agent"))
    host_auth = tmp_path / "oc-auth.json"
    host_auth.write_text(
        json.dumps({"openrouter": {"type": "api", "key": "sk-or-DO-NOT-PRINT"}}), encoding="utf-8"
    )
    monkeypatch.setenv("CURATOR_OPENCODE_HOST_AUTH", str(host_auth))
    monkeypatch.setenv("ORCAROUTER_API_KEY", "orca-DO-NOT-PRINT")
    assert pi_setup.main() == 0
    out = capsys.readouterr().out
    assert "openrouter" in out and "orcarouter" in out
    assert "DO-NOT-PRINT" not in out
    # The values are on disk, mode 0600.
    auth_path = tmp_path / "pi-agent" / "auth.json"
    assert json.loads(auth_path.read_text(encoding="utf-8"))["openrouter"]["key"] == "sk-or-DO-NOT-PRINT"
    assert oct(auth_path.stat().st_mode & 0o777) == "0o600"


def test_main_survives_an_unwritable_pi_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]):
    blocker = tmp_path / "blocker"
    blocker.write_text("not a directory", encoding="utf-8")
    monkeypatch.setenv("CURATOR_PI_HOME", str(blocker / "pi-agent"))
    monkeypatch.setenv("CURATOR_OPENCODE_HOST_AUTH", str(tmp_path / "absent.json"))
    # Best effort by design: the service must still start without PI config.
    assert pi_setup.main() == 0
    assert "cannot prepare" in capsys.readouterr().out


def test_main_reports_when_no_credentials_exist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    monkeypatch.setenv("CURATOR_PI_HOME", str(tmp_path / "pi-agent"))
    monkeypatch.setenv("CURATOR_OPENCODE_HOST_AUTH", str(tmp_path / "absent.json"))
    assert pi_setup.main() == 0
    out = capsys.readouterr().out
    assert "no OpenCode auth file" in out
    assert "no provider credentials" in out
