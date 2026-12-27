#!/usr/bin/env python3
"""put_live.py sharedllm|alpaca <commit>: puts one commit of a base branch live and reads the logs.

Curator calls it over SSH on the machine that holds the live Alpaca checkout (curator/going_live.py,
CURATOR_DEPLOY_<OWNER>_<NAME>). Addresses stand only in ~/.curator-live/env, one NAME=value a line: LIVE_HOST,
LIVE_DIR, SHAREDLLM_URL, SHAREDLLM_BASE, ALPACA_DIR, ALPACA_BASE. With DRY_RUN=1 it only says what it would do.

Ends with 0: live, no new faults. 3: live, and "NEW FAULT" lines name what was not in the logs of the day before.
Anything else: not live, a [FAIL] line says why.
"""
from __future__ import annotations

import fcntl
import os
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
HOME = Path.home() / ".curator-live"
DRY = bool(os.environ.get("DRY_RUN"))
BEGAN = time.time()
FAULT = re.compile(r"\b(ERROR|CRITICAL)\b|^\w*(Error|Exception):")
#: Which files need which container started again. Curator itself comes last and on its own.
PARTS = (
    ("alpaca-web", r"web/|online_providers\.py|imageops\.py|imageanim\.py|sandbox_exec\.py"),
    ("alpaca-proxy", r"alpaca-proxy\.py|online_providers\.py"),
    ("audio-server", r"audio_server\.py|tts_text\.py|voice_clone\.py|audio_loops\.py"),
    ("alpaca-arcade", r"arcade/|Dockerfile\.arcade"),
)


class NotLive(Exception):
    pass


def run(*command: str, cwd: str | Path | None = None, show: bool = False, check: bool = True) -> str:
    done = subprocess.run(command, cwd=cwd, text=True, errors="replace", stdin=subprocess.DEVNULL,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT if show else subprocess.PIPE)
    if show:
        print(done.stdout, flush=True)
    if check and done.returncode:
        said = (done.stderr or done.stdout or "").strip().splitlines()
        raise NotLive(f"{Path(command[0]).name} {' '.join(command[1:3])} ended with {done.returncode}: {' '.join(said[-3:])[:400]}")
    return done.stdout.strip()


def settings() -> dict[str, str]:
    pairs = (line.split("=", 1) for line in (HOME / "env").read_text().splitlines() if "=" in line and not line.startswith("#"))
    return dict((name.strip(), value.strip()) for name, value in pairs)


def since() -> str:
    return f"{int((time.time() - BEGAN) / 60) + 1}m"


def new_faults(before: set[str], after: set[str]) -> int:
    found = sorted(after - before)[:20]
    for line in found:
        print("NEW FAULT", line)
    if not found:
        print("[OK] no new faults in the logs")
    return 3 if found else 0


def newest(place: Path, base: str, sha: str) -> None:
    run("git", "fetch", "-q", "origin", base, cwd=place)
    if run("git", "rev-parse", "FETCH_HEAD", cwd=place) != sha:
        raise NotLive(f"{base} moved on, the newer commit goes live instead")


def services_to_deploy(said: str, known: set[str]) -> list[str]:
    """From the deploy script's own comparison of every running image with this commit."""
    if "running commit is not known" in said or "Dry run complete" not in said:
        raise NotLive("the deploy script could not say what runs on the host")
    named = re.findall(r"^\[WARN\] Changed but not deployed: (.+)$", said, re.MULTILINE)
    found = [one.strip() for one in named[-1].split(",")] if named else []
    if "adding caddy" in said:
        found.append("caddy")
    return [one for one in found if one in known]


def sharedllm(env: dict[str, str], sha: str) -> int:
    host, folder = env["LIVE_HOST"], env["LIVE_DIR"]
    place, deploy = HOME / "SharedLLM", "./scripts/deploy_remote.sh"

    def there(command: str) -> str:
        return run("ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", host, f"cd '{folder}' && {command}")

    def faults(words: str) -> set[str]:
        said = there(f"python3 scripts/check_service_logs.py --top 100 {words}")
        return set(re.sub(r": \d+x error: ", ": ", line[len("[WARN] logs: "):])
                   for line in said.splitlines() if line.startswith("[WARN] logs: ") and "x error: " in line)

    if not (place / ".git").exists():
        run("git", "clone", "-q", "--filter=blob:none", env["SHAREDLLM_URL"], str(place))
    newest(place, env["SHAREDLLM_BASE"], sha)
    run("git", "checkout", "-q", "--detach", sha, cwd=place)
    os.environ["PATH"] = f"{HERE / 'bin'}:{os.environ['PATH']}"
    os.environ["DEPLOY_BRANCH"] = env["SHAREDLLM_BASE"]
    known = set(there("docker compose config --services 2>/dev/null").split())
    # Asked for a service that is never built here, the script names all the others that changed.
    services = services_to_deploy(run(deploy, "--dry-run", host, folder, "redis", cwd=place), known)
    if not services:
        print("[OK] every service runs this version already")
        return 0
    print("[OK] going live:", *services, flush=True)
    if DRY:
        return 0
    before = faults("--since 24h")
    run(deploy, host, folder, *services, cwd=place, show=True)
    if there("git rev-parse HEAD") != sha:
        raise NotLive("the base moved during the deploy: another commit is on the host, it is looked at next")
    return new_faults(before, faults(f"--settle 60 --since {since()}"))


def container_faults(names: list[str], words: str) -> set[str]:
    found = set()
    for name in names:
        done = subprocess.run(["docker", "logs", "--since", words, name], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
        found |= set(f"{name}: " + re.sub(r"\d+", "N", line)[:240] for line in done.stdout.splitlines() if FAULT.search(line))
    return found


def alpaca(env: dict[str, str], sha: str) -> int:
    place, note = Path(env["ALPACA_DIR"]), HOME / "alpaca.live"
    old = note.read_text().strip() if note.exists() else run("git", "rev-parse", "HEAD", cwd=place)
    newest(place, env["ALPACA_BASE"], sha)
    changed = run("git", "diff", "--name-only", old, sha, cwd=place).splitlines()
    names = [name for name, files in PARTS if any(re.match(files, one) for one in changed)]
    itself = any(one.startswith("curator/") or one == "online_providers.py" for one in changed)
    print("[OK] going live:", *(names or ["no container"]), *(["and curator once it is quiet"] if itself else []), flush=True)
    if DRY:
        return 0
    before = container_faults(names, "24h")
    note.write_text(old + "\n")  # a deploy that fails half way is compared with this again
    if run("git", "rev-parse", "HEAD", cwd=place) != sha:
        run("git", "merge", "-q", "--ff-only", sha, cwd=place)
    for name in names:
        if name == "alpaca-arcade":  # its code is baked into the image
            run("docker", "compose", "build", "-q", name, cwd=place)
            run("docker", "compose", "up", "-d", "--no-deps", name, cwd=place)
        else:
            run("docker", "restart", name)
    if names:
        time.sleep(45)
    for name in names:
        if run("docker", "inspect", "-f", "{{.State.Status}} {{.RestartCount}}", name) != "running 0":
            raise NotLive(f"{name} does not stay up")
    note.write_text(sha + "\n")
    if itself:
        with open(HOME / "restart.log", "a") as out:
            subprocess.Popen([sys.executable, str(HERE / "restart_curator.py"), str(place), old, sha], stdin=subprocess.DEVNULL, stdout=out, stderr=out, start_new_session=True)
    return new_faults(before, container_faults(names, since()))


def main(words: list[str]) -> int:
    if len(words) != 2 or words[0] not in ("sharedllm", "alpaca") or not re.fullmatch(r"[0-9a-f]{40}", words[1]):
        print("[FAIL] put_live.py sharedllm|alpaca <commit>")
        return 2
    with open(HOME / "lock", "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            print("[FAIL] another deploy is running")
            return 1
        try:
            return (sharedllm if words[0] == "sharedllm" else alpaca)(settings(), words[1])
        except (NotLive, OSError, KeyError) as exc:
            print("[FAIL]", exc)
            return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
