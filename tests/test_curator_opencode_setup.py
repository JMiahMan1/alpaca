import json
import stat

from curator.opencode_setup import (
    active_zen_key,
    connect_zen_key,
    merged_auth,
    prepare,
    prepare_ssh,
    sync_local_provider,
)


def test_the_alpaca_zen_key_replaces_the_host_one():
    host = {"opencode": {"type": "api", "key": "old"}, "nvidia": {"type": "api", "key": "nv"}}
    auth = merged_auth(host, "new")
    assert auth["opencode"] == {"type": "api", "key": "new"}
    assert auth["nvidia"] == {"type": "api", "key": "nv"}
    assert host["opencode"]["key"] == "old"


def test_without_a_zen_key_the_host_auth_is_kept():
    host = {"opencode": {"type": "api", "key": "old"}}
    assert merged_auth(host, "") == host


def test_prepare_copies_config_and_writes_a_private_auth_file(tmp_path, monkeypatch):
    host_config = tmp_path / "host-config"
    host_config.mkdir()
    (host_config / "instructions.md").write_text("hi")
    host_auth = tmp_path / "auth.json"
    host_auth.write_text(json.dumps({"opencode": {"type": "api", "key": "old"}}))
    home = tmp_path / "home"
    monkeypatch.setenv("CURATOR_CONFINE_SHELL", str(tmp_path / "bin" / "curator-confine"))

    target = prepare(home, host_config=host_config, host_auth=host_auth, zen_key=" new ")

    assert (home / ".config" / "opencode" / "instructions.md").read_text() == "hi"
    assert json.loads(target.read_text())["opencode"]["key"] == "new"
    assert stat.S_IMODE(target.stat().st_mode) == 0o600
    confine = tmp_path / "bin" / "curator-confine"
    assert confine.is_file()
    assert stat.S_IMODE(confine.stat().st_mode) == 0o755
    assert "confine.py" in confine.read_text()


def test_prepare_survives_a_missing_host_auth(tmp_path, monkeypatch):
    monkeypatch.setenv("CURATOR_CONFINE_SHELL", str(tmp_path / "bin" / "curator-confine"))
    target = prepare(tmp_path / "home", host_config=tmp_path / "none", host_auth=tmp_path / "none.json", zen_key="k")
    assert json.loads(target.read_text()) == {"opencode": {"type": "api", "key": "k"}}


def test_prepare_replaces_an_auth_file_it_cannot_write(tmp_path, monkeypatch):
    data_dir = tmp_path / "home" / ".local" / "share" / "opencode"
    data_dir.mkdir(parents=True)
    old_auth = data_dir / "auth.json"
    old_auth.write_text("")
    old_auth.chmod(0o400)
    monkeypatch.setenv("CURATOR_CONFINE_SHELL", str(tmp_path / "bin" / "curator-confine"))
    target = prepare(tmp_path / "home", host_config=tmp_path / "none", host_auth=tmp_path / "none.json", zen_key="k")
    assert json.loads(target.read_text()) == {"opencode": {"type": "api", "key": "k"}}
    assert stat.S_IMODE(target.stat().st_mode) == 0o600


def _credentials(key, active=True):
    return json.dumps({"data": [{"integrationID": "opencode", "active": active, "value": {"type": "key", "key": key}}]})


def test_an_active_matching_zen_key_is_left_alone():
    calls = []

    def run(argv, cwd):
        calls.append(argv)
        return 0, _credentials("k")

    assert connect_zen_key("k", cwd="/h", run=run) == "zen key already active"
    assert calls == [["api", "GET", "/api/credential"]]


def test_a_stale_zen_key_is_replaced_through_the_api():
    calls = []

    def run(argv, cwd):
        calls.append(argv)
        return 0, _credentials("old") if argv[1] == "GET" else ""

    assert connect_zen_key("new", cwd="/h", run=run) == "zen key connected"
    post = calls[1]
    assert post[:3] == ["api", "POST", "/api/integration/opencode/connect/key"]
    assert json.loads(post[post.index("--data") + 1])["key"] == "new"


def test_no_zen_key_means_no_opencode_calls():
    assert connect_zen_key("", cwd="/h", run=lambda argv, cwd: (_ for _ in ()).throw(AssertionError)) == (
        "no OPENCODE_ZEN_API_KEY"
    )


def test_active_zen_key_ignores_inactive_and_other_providers():
    rows = {
        "data": [
            {"integrationID": "opencode", "active": False, "value": {"key": "a"}},
            {"integrationID": "nvidia", "active": True, "value": {"key": "b"}},
        ]
    }
    assert active_zen_key(rows) is None


def test_a_cold_service_is_retried_until_the_key_connects():
    answers = [(1, ""), (0, _credentials("old")), (0, "")]
    calls = []

    def run(argv, cwd):
        calls.append(argv[1])
        return answers.pop(0)

    slept = []
    assert connect_zen_key("new", cwd="/h", run=run, delay=5.0, sleep=slept.append) == "zen key connected"
    assert calls == ["GET", "GET", "POST"] and slept == [5.0]


def test_connect_gives_up_after_its_attempts():
    slept = []
    outcome = connect_zen_key("k", cwd="/h", run=lambda argv, cwd: (1, ""), attempts=3, sleep=slept.append)
    assert outcome == "credential list failed (exit 1)" and len(slept) == 2


# ------------------------------------------------------------------ sync_local_provider


def _route(native_id, context_tokens=None):
    return {"native_id": native_id, "context_tokens": context_tokens}


def test_sync_local_provider_writes_alpaca_local_provider_into_opencode_jsonc(tmp_path):
    config_dir = tmp_path / "config" / "opencode"
    config_dir.mkdir(parents=True)
    (config_dir / "opencode.jsonc").write_text(
        '{\n  // host comment\n  "provider": {\n    "zen": {"npm": "@opencode/zen-provider", "name": "Zen"}\n  }\n}\n'
    )

    models = [
        _route("alpaca-local/Qwen4-35B-A3B-UD-Q4_K_XL", 65536),
        _route("alpaca-local/qwen3-30b--q4_k_m", 32768),
    ]
    sync_local_provider(config_dir, proxy_url="http://host.docker.internal:11434", models=models)

    written = json.loads((config_dir / "opencode.jsonc").read_text())
    provider = written["provider"]["alpaca-local"]
    assert provider["npm"] == "@ai-sdk/openai-compatible"
    assert provider["name"] == "Alpaca Local"
    assert provider["options"]["baseURL"] == "http://host.docker.internal:11434/v1"
    models_map = provider["models"]
    # OpenCode namespaces models as '<provider_key>/<model_key>', so the key is
    # the bare model id, not the native_id with the 'alpaca-local/' prefix.
    assert models_map["Qwen4-35B-A3B-UD-Q4_K_XL"] == {
        "name": "Qwen4-35B-A3B-UD-Q4_K_XL",
        "limit": {"context": 65536, "output": 16384},
    }
    assert models_map["qwen3-30b--q4_k_m"]["limit"]["context"] == 32768
    # Other providers are preserved untouched.
    assert written["provider"]["zen"]["name"] == "Zen"


def test_sync_local_provider_drops_stray_providers_dict_with_only_alpaca_local(tmp_path):
    config_dir = tmp_path / "config" / "opencode"
    config_dir.mkdir(parents=True)
    (config_dir / "opencode.jsonc").write_text(
        json.dumps(
            {
                "provider": {"zen": {"npm": "@opencode/zen-provider", "name": "Zen"}},
                "providers": {"alpaca-local": {"npm": "x", "name": "stale"}},
            }
        )
    )
    sync_local_provider(config_dir, proxy_url="http://127.0.0.1:11434", models=[])
    written = json.loads((config_dir / "opencode.jsonc").read_text())
    # The stray plural 'providers' holding only 'alpaca-local' is removed; the
    # singular 'provider' key is authoritative.
    assert "providers" not in written
    assert written["provider"]["zen"]["name"] == "Zen"
    assert written["provider"]["alpaca-local"]["options"]["baseURL"] == "http://127.0.0.1:11434/v1"


def test_sync_local_provider_parses_jsonc_comments_and_trailing_commas(tmp_path):
    config_dir = tmp_path / "config" / "opencode"
    config_dir.mkdir(parents=True)
    (config_dir / "opencode.jsonc").write_text(
        '{\n  // trailing comma below\n  "provider": {\n    "zen": {"npm": "x", "name": "Zen"},\n  }\n}\n'
    )
    sync_local_provider(config_dir, proxy_url="http://127.0.0.1:11434", models=[_route("alpaca-local/x", 8192)])
    written = json.loads((config_dir / "opencode.jsonc").read_text())
    assert "alpaca-local" in written["provider"]
    assert written["provider"]["zen"]["name"] == "Zen"


def test_sync_local_provider_repairs_stale_localhost_baseurl(tmp_path):
    config_dir = tmp_path / "config" / "opencode"
    config_dir.mkdir(parents=True)
    (config_dir / "opencode.jsonc").write_text(
        json.dumps(
            {
                "provider": {
                    "local-server": {
                        "npm": "@ai-sdk/openai-compatible",
                        "name": "Local Server",
                        "options": {"baseURL": "http://localhost:11434/v1"},
                    },
                    "ollama": {
                        "npm": "@ai-sdk/ollama",
                        "name": "Ollama",
                        "options": {"baseURL": "http://127.0.0.1:11434/v1"},
                    },
                }
            }
        )
    )
    sync_local_provider(config_dir, proxy_url="http://host.docker.internal:11434", models=[])
    written = json.loads((config_dir / "opencode.jsonc").read_text())
    assert written["provider"]["local-server"]["options"]["baseURL"] == "http://host.docker.internal:11434/v1"
    assert written["provider"]["ollama"]["options"]["baseURL"] == "http://host.docker.internal:11434/v1"


def test_sync_local_provider_does_not_touch_remote_or_localhost_provider(tmp_path):
    config_dir = tmp_path / "config" / "opencode"
    config_dir.mkdir(parents=True)
    (config_dir / "opencode.jsonc").write_text(
        json.dumps(
            {
                "provider": {
                    "local-server": {
                        "npm": "@ai-sdk/openai-compatible",
                        "name": "Local Server",
                        "options": {"baseURL": "http://localhost:11434/v1"},
                    },
                }
            }
        )
    )
    # localhost proxy_url: nothing to repair, just register alpaca-local.
    sync_local_provider(config_dir, proxy_url="http://127.0.0.1:11434", models=[])
    written = json.loads((config_dir / "opencode.jsonc").read_text())
    assert written["provider"]["local-server"]["options"]["baseURL"] == "http://localhost:11434/v1"
    assert written["provider"]["alpaca-local"]["options"]["baseURL"] == "http://127.0.0.1:11434/v1"


def test_sync_local_provider_writes_opencode_json_when_no_jsonc(tmp_path):
    config_dir = tmp_path / "config" / "opencode"
    config_dir.mkdir(parents=True)
    (config_dir / "opencode.json").write_text(json.dumps({"provider": {}}))
    sync_local_provider(config_dir, proxy_url="http://host.docker.internal:11434", models=[])
    assert (config_dir / "opencode.json").exists()
    written = json.loads((config_dir / "opencode.json").read_text())
    assert "alpaca-local" in written["provider"]


def test_sync_local_provider_never_crashes_on_read_only_dir(tmp_path):
    config_dir = tmp_path / "config" / "opencode"
    config_dir.mkdir(parents=True)
    config_dir.chmod(0o400)
    # Must not raise even though the directory cannot be written.
    sync_local_provider(config_dir, proxy_url="http://host.docker.internal:11434", models=[])
    config_dir.chmod(0o700)


def test_sync_local_provider_tags_curator_requests_as_low_priority(tmp_path):
    config_dir = tmp_path / "config" / "opencode"
    config_dir.mkdir(parents=True)
    (config_dir / "opencode.jsonc").write_text('{"provider": {}}\n')
    sync_local_provider(
        config_dir,
        proxy_url="http://host.docker.internal:11434",
        models=[_route("alpaca-local/qwen3-30b--q4_k_m", 32768)],
    )
    written = json.loads((config_dir / "opencode.jsonc").read_text())
    options = written["provider"]["alpaca-local"]["options"]
    assert options["baseURL"] == "http://host.docker.internal:11434/v1"
    headers = options["headers"]
    assert headers["X-Priority"] == "low"
    assert headers["X-Alpaca-Priority"] == "low"
    assert headers["X-Source"] == "curator"


def test_prepare_ssh_copies_keys_with_strict_permissions_and_writes_config(tmp_path):
    host_ssh = tmp_path / "opt-ssh"
    host_ssh.mkdir()
    (host_ssh / "id_ed25519").write_text("PRIVATE-KEY\n")
    (host_ssh / "id_ed25519.pub").write_text("ssh-ed25519 AAAA test\n")
    (host_ssh / "known_hosts").write_text("192.168.2.43 ssh-ed25519 AAAA\n")
    (host_ssh / "agent").mkdir()  # subdirectory should be skipped cleanly

    home = tmp_path / "home"
    home.mkdir()
    ssh_dir = prepare_ssh(home, host_ssh=host_ssh)

    assert ssh_dir == home / ".ssh"
    assert (ssh_dir.stat().st_mode & 0o777) == 0o700
    assert ((ssh_dir / "id_ed25519").stat().st_mode & 0o777) == 0o600
    assert ((ssh_dir / "id_ed25519.pub").stat().st_mode & 0o777) == 0o644
    assert ((ssh_dir / "known_hosts").stat().st_mode & 0o777) == 0o644
    assert not (ssh_dir / "agent").exists()
    cfg = (ssh_dir / "config").read_text()
    assert "StrictHostKeyChecking accept-new" in cfg
    assert "User jeremiah" in cfg


def test_prepare_ssh_skips_when_host_dir_missing(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    assert prepare_ssh(home, host_ssh=tmp_path / "does-not-exist") is None
    assert not (home / ".ssh").exists()


def test_local_models_are_registered_before_opencode_starts(tmp_path, monkeypatch, capsys):
    # OpenCode reads its config once. With an empty list at the start every local model stayed
    # "Model unavailable", although the catalog wrote the real list a minute later.
    from curator import catalog, opencode_setup

    monkeypatch.setattr(opencode_setup.Path, "home", staticmethod(lambda: tmp_path))
    monkeypatch.setenv("PROXY_URL", "http://alpaca.example:11434")
    monkeypatch.delenv("CURATOR_OPENCODE_CONFIG_DIR", raising=False)
    monkeypatch.delenv("CURATOR_CONFINE_SHELL", raising=False)
    monkeypatch.setattr(opencode_setup, "prepare_ssh", lambda home: None)
    asked = []
    known = []

    def discover(**kwargs):
        asked.append(kwargs["proxy_base_url"])
        if len(asked) < 3:
            raise OSError("not up yet")
        return [{"native_id": "alpaca-local/big-model", "context_tokens": 262144}], None

    def connect(*_args, **_kwargs):  # the first call that starts OpenCode
        text = (tmp_path / ".config" / "opencode" / "opencode.jsonc").read_text()
        known.extend(json.loads(text)["provider"]["alpaca-local"]["models"])
        return "ok"

    monkeypatch.setattr(catalog, "discover_local", discover)
    monkeypatch.setattr(opencode_setup.time, "sleep", lambda s: None)
    monkeypatch.setattr(opencode_setup, "connect_zen_key", connect)
    opencode_setup.main()
    assert asked == ["http://alpaca.example:11434"] * 3
    assert known == ["big-model"]


def test_settings_that_cannot_be_read_are_left_alone(tmp_path, monkeypatch):
    monkeypatch.setenv("CURATOR_CONFINE_SHELL", str(tmp_path / "bin" / "curator-confine"))
    host = tmp_path / "host"
    host.mkdir()
    (host / "opencode.jsonc").write_text('{"provider": {"a": 1}')
    prepare(tmp_path / "home", host_config=host, host_auth=tmp_path / "none.json")
    assert (tmp_path / "home/.config/opencode/opencode.jsonc").read_text() == '{"provider": {"a": 1}'
