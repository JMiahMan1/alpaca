import json
import stat

from curator.opencode_setup import active_zen_key, connect_zen_key, merged_auth, prepare


def test_the_alpaca_zen_key_replaces_the_host_one():
    host = {"opencode": {"type": "api", "key": "old"}, "nvidia": {"type": "api", "key": "nv"}}
    auth = merged_auth(host, "new")
    assert auth["opencode"] == {"type": "api", "key": "new"}
    assert auth["nvidia"] == {"type": "api", "key": "nv"}
    assert host["opencode"]["key"] == "old"


def test_without_a_zen_key_the_host_auth_is_kept():
    host = {"opencode": {"type": "api", "key": "old"}}
    assert merged_auth(host, "") == host


def test_prepare_copies_config_and_writes_a_private_auth_file(tmp_path):
    host_config = tmp_path / "host-config"
    host_config.mkdir()
    (host_config / "instructions.md").write_text("hi")
    host_auth = tmp_path / "auth.json"
    host_auth.write_text(json.dumps({"opencode": {"type": "api", "key": "old"}}))
    home = tmp_path / "home"

    target = prepare(home, host_config=host_config, host_auth=host_auth, zen_key=" new ")

    assert (home / ".config" / "opencode" / "instructions.md").read_text() == "hi"
    assert json.loads(target.read_text())["opencode"]["key"] == "new"
    assert stat.S_IMODE(target.stat().st_mode) == 0o600


def test_prepare_survives_a_missing_host_auth(tmp_path):
    target = prepare(tmp_path / "home", host_config=tmp_path / "none", host_auth=tmp_path / "none.json", zen_key="k")
    assert json.loads(target.read_text()) == {"opencode": {"type": "api", "key": "k"}}


def test_prepare_replaces_an_auth_file_it_cannot_write(tmp_path):
    data_dir = tmp_path / "home" / ".local" / "share" / "opencode"
    data_dir.mkdir(parents=True)
    old = data_dir / "auth.json"
    old.write_text("")
    old.chmod(0o400)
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
