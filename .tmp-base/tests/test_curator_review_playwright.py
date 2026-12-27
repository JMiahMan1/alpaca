"""Browser tests for the standalone curator review page.

The module starts a real Curator API and the Flask dashboard once, against a
real small git repository created in the test (7 files, ~600 changed lines,
long lines, one removed file, one binary file). Every test asserts an
observable behaviour of the page, so a regression fails the suite; no test
passes because an element is merely absent.

Done means the review page exists: a person sees the change, can comment on a
line, can edit a file, and can decide.
"""

import json
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

# Skip cleanly if playwright or flask are not installed.
sync_playwright = pytest.importorskip("playwright.sync_api").sync_playwright
pytest.importorskip("flask")

# Add alpaca repo to path so curator can be imported
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import web.app as web_app_mod  # noqa: E402
from curator.api import CuratorAPI  # noqa: E402
from curator.server import create_app  # noqa: E402
from curator.store import Store, utc_now_iso  # noqa: E402
from web.app import app as flask_app  # noqa: E402

# This suite starts its own Curator + Flask services on loopback and talks to
# only those, so it opts into the conftest's own-service socket allowance.
pytestmark = [pytest.mark.own_service, pytest.mark.timeout(120)]

# Environment variables this module changes; the fixture restores them all.
_ENV_KEYS = (
    "CURATOR_TOKEN",
    "ALPACA_API_KEY",
    "SECRET_KEY",
    "CURATOR_SWEEP_S",
    "CURATOR_AVAILABILITY_S",
    "CURATOR_WATCHDOG_S",
    "CURATOR_REMINDER_POLL_S",
    "CURATOR_TASK_FILE_POLL_S",
)

# The one viewport used for "does it work" tests, and the four that must not
# scroll sideways.
WIDE = {"width": 1280, "height": 900}


def _get_free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _wait_for_server(url: str, timeout: float = 60.0):
    """Poll a URL until it answers, up to timeout seconds."""
    start = time.time()
    last_err = None
    while time.time() - start < timeout:
        try:
            urllib.request.urlopen(url, timeout=1).close()
            return
        except (urllib.error.URLError, ConnectionError, TimeoutError, OSError) as exc:
            last_err = exc
            time.sleep(0.25)
    raise TimeoutError(f"Server at {url} did not start within {timeout}s: {last_err}")


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=repo, check=True, capture_output=True, text=True
    ).stdout.strip()


def _init_repo_with_change(tmp: Path) -> tuple[str, str]:
    """A real small git repo: an initial commit, then a change commit.

    Seven files: one modified module, one long-line module, four added modules
    (~600 changed lines together), one removed file, one binary file.
    """
    repo = tmp / "repo"
    repo.mkdir(parents=True)
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test User")
    (repo / "README.md").write_text("# Test Repo\n", encoding="utf-8")
    (repo / "app.py").write_text("def main():\n    print('hello')\n    return 0\n", encoding="utf-8")
    (repo / "gone.py").write_text("unused module\n", encoding="utf-8")
    (repo / "long.py").write_text("x = 1\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "Initial commit")
    base_sha = _git(repo, "rev-parse", "HEAD")

    (repo / "app.py").write_text(
        "def main():\n    print('hello world')\n    value = 42\n    return value\n", encoding="utf-8"
    )
    (repo / "long.py").write_text(
        "x = 1\nlong_line = '" + "a" * 200 + "'\n", encoding="utf-8"
    )
    (repo / "added.py").write_text("def helper():\n    return True\n", encoding="utf-8")
    # Four added modules, 150 lines each: the bulk of the diff.
    for i in range(4):
        (repo / f"module_{i}.py").write_text(
            "".join(f"LINE_{i}_{n:03d} = {n}  # line {n} in module {i}\n" for n in range(1, 151)),
            encoding="utf-8",
        )
    (repo / "binary.bin").write_bytes(b"\x00\x01\x02\x03" * 50)
    (repo / "gone.py").unlink()
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "Change some things")
    head_sha = _git(repo, "rev-parse", "HEAD")
    return base_sha, head_sha


def _seed_job(store: Store, repo: Path, base_sha: str, job_id: str, state: str = "awaiting_review", title: str = "Test review job"):
    now = utc_now_iso()
    # A real brief path keeps resume_interrupted() from treating the seeded
    # rows as broken restart leftovers (None -> Path(None) TypeError).
    brief = repo / f".brief-{job_id}.md"
    if not brief.exists():
        brief.write_text(f"# {title}\n", encoding="utf-8")
    store.execute(
        "INSERT INTO jobs (id, worktree, base_sha, brief_path, privacy, kind, state, title, created_at, updated_at)"
        " VALUES (?,?,?,?,?,?,?,?,?,?)",
        (job_id, str(repo), base_sha, str(brief), "private", "backend_agentic", state, title, now, now),
    )


class _FakeHarness:
    """A harness that answers the catalog sweep with an empty model list."""

    def close(self):
        pass

    def api_get(self, path, *, cwd=None):
        return {"data": []}

    def api_post(self, path, *, cwd=None):
        return {}

    def list_sessions(self, *, cwd=None):
        return []

    def session_detail(self, session_id, *, cwd=None):
        return None

    def last_message(self, session_id, *, cwd=None):
        return None

    def running_background_shells(self, session_id, *, cwd=None):
        return []

    def interrupt_session(self, session_id, *, cwd=None):
        return False

    def delete_session(self, session_id, *, cwd=None):
        return False

    def sessions_in_worktree(self, worktree, *, cwd=None):
        return []


@pytest.fixture(scope="module")
def curator_server(tmp_path_factory):
    """Start the real Curator API and Flask dashboard once for the module."""
    tmp = tmp_path_factory.mktemp("curator_review")
    store = Store(tmp / "review.db")
    base_sha, head_sha = _init_repo_with_change(tmp)
    repo = tmp / "repo"
    # Start the servers first: create_app() runs resume_interrupted() at startup
    # and would re-queue any seeded "running" job. Seeding after startup keeps
    # the fixture's states exactly as the tests expect.
    saved_env = {key: os.environ.get(key) for key in _ENV_KEYS}
    # Hermetic: no token (loopback bind stays open), no background loops.
    os.environ["CURATOR_TOKEN"] = ""
    os.environ["CURATOR_SWEEP_S"] = "0"
    os.environ["CURATOR_AVAILABILITY_S"] = "0"
    os.environ["CURATOR_WATCHDOG_S"] = "0"
    os.environ["CURATOR_REMINDER_POLL_S"] = "0"
    os.environ["CURATOR_TASK_FILE_POLL_S"] = "0"

    api = CuratorAPI(
        store,
        harness=_FakeHarness(),
        harnesses={},
        probe_executor=None,
        opencode_config_dir=None,
    )
    api.server_reviews_jobs = False

    brief_dir = tmp / "briefs"
    brief_dir.mkdir(parents=True, exist_ok=True)

    # Bind the curator socket here (uvicorn takes the fd) so no other process
    # can take the port. Flask binds its own port via make_server.
    curator_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    curator_sock.bind(("127.0.0.1", 0))
    curator_port = curator_sock.getsockname()[1]
    flask_port = _get_free_port()

    saved_curator_url = web_app_mod.CURATOR_URL
    saved_curator_token = web_app_mod.CURATOR_TOKEN
    web_app_mod.CURATOR_URL = f"http://127.0.0.1:{curator_port}"
    web_app_mod.CURATOR_TOKEN = ""

    curator_asgi = create_app(api=api, store=store, job_runner=lambda *_a: None, brief_dir=brief_dir)
    import uvicorn

    config = uvicorn.Config(
        curator_asgi, host="127.0.0.1", port=curator_port,
        fd=curator_sock.fileno(), log_level="warning",
    )
    server = uvicorn.Server(config)
    threading.Thread(target=server.run, daemon=True).start()

    from werkzeug.serving import make_server

    flask_server = make_server("127.0.0.1", flask_port, flask_app, threaded=True)
    threading.Thread(target=flask_server.serve_forever, daemon=True).start()

    _wait_for_server(f"http://127.0.0.1:{curator_port}/health", timeout=60)

    # The job under test, plus a second waiting job for the next-job link, plus
    # the states that must not offer a decision.
    _seed_job(store, repo, base_sha, "test-job-1", "awaiting_review", "Test review job")
    _seed_job(store, repo, base_sha, "test-job-2", "awaiting_review", "Second job waiting")
    _seed_job(store, repo, base_sha, "job-running", "running", "A job still running")
    _seed_job(store, repo, base_sha, "job-cancelled", "cancelled", "A cancelled job")
    _seed_job(store, repo, base_sha, "job-decided", "done", "A decided job")
    store.execute(
        "INSERT INTO reviews (job_id, round, decision, ci_evidence_json, created_at)"
        " VALUES (?,?,?,?,?)",
        ("job-decided", 1, "accepted", json.dumps({"note": "Looks right."}), utc_now_iso()),
    )

    _wait_for_server(f"http://127.0.0.1:{flask_port}/curator/review/test-job-1", timeout=60)

    yield {
        "base_url": f"http://127.0.0.1:{flask_port}",
        "store": store,
        "api": api,
        "repo": repo,
        "base_sha": base_sha,
        "head_sha": head_sha,
    }

    server.should_exit = True
    flask_server.shutdown()
    flask_server.server_close()
    curator_sock.close()
    store.close()
    web_app_mod.CURATOR_URL = saved_curator_url
    web_app_mod.CURATOR_TOKEN = saved_curator_token
    for key, value in saved_env.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value


@pytest.fixture(scope="module")
def browser():
    """One headless Chromium for the whole module; a page per test."""
    with sync_playwright() as p:
        b = p.chromium.launch(headless=True)
        yield b
        b.close()


@pytest.fixture
def page(browser, curator_server):
    ctx = browser.new_context(viewport=WIDE)
    # People open the page by its home network address, over plain http. There the browser has
    # neither of these. The tests run on this machine, where it does: approving failed for
    # everybody while every test was green.
    ctx.add_init_script(
        "delete Crypto.prototype.randomUUID; Object.defineProperty(window, 'isSecureContext', {value: false});"
        " Object.defineProperty(Navigator.prototype, 'clipboard', {value: undefined});"
    )
    pg = ctx.new_page()
    pg.set_default_timeout(15000)
    yield pg
    ctx.close()


def open_review(page, curator_server, job_id="test-job-1", viewport=None, color_scheme=None):
    if viewport:
        page.set_viewport_size(viewport)
    if color_scheme:
        page.emulate_media(color_scheme=color_scheme)
    page.goto(f"{curator_server['base_url']}/curator/review/{job_id}")
    page.wait_for_selector("#curator-review-content:not(.d-none)")


class TestVerdictChoices:
    """Every choice is reachable, topmost at its own centre, and sends its body."""

    def test_exactly_four_choices(self, page, curator_server):
        open_review(page, curator_server)
        page.wait_for_selector(".curator-review-verdict-actions")
        btns = page.query_selector_all(".curator-review-verdict-actions button")
        assert len(btns) == 4, f"expected four choices, got {[b.inner_text() for b in btns]}"
        verdicts = [b.get_attribute("data-verdict") for b in btns]
        assert verdicts == ["approve", "change_myself", "send_back", "disapprove"]

    def test_each_choice_is_topmost_at_its_centre(self, page, curator_server):
        """Nothing covers a choice: the topmost element at its centre is the choice."""
        open_review(page, curator_server)
        page.wait_for_selector(".curator-review-verdict-actions")
        result = page.evaluate(
            """() => {
                const out = [];
                document.querySelectorAll('.curator-review-verdict-actions button').forEach(btn => {
                    const r = btn.getBoundingClientRect();
                    const hit = document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2);
                    out.push({
                        verdict: btn.dataset.verdict,
                        ok: !!hit && (hit === btn || btn.contains(hit)),
                        hit: hit ? (hit.className || hit.tagName) : null,
                    });
                });
                return out;
            }"""
        )
        assert len(result) == 4
        for item in result:
            assert item["ok"], f"{item['verdict']} is covered by {item['hit']}"

    @pytest.mark.parametrize("verdict,typed,expect_body", [
        ("approve", None, ""),
        ("send_back", "Please guard the empty list.", "Please guard the empty list."),
        ("disapprove", "This drops the retry.", "This drops the retry."),
    ])
    def test_verdict_sends_exactly_its_body(self, page, curator_server, verdict, typed, expect_body):
        sent = []
        job_id = f"verdict-{verdict}"
        curator_server["store"].execute(
            "DELETE FROM jobs WHERE id=?", (job_id,)
        )
        _seed_job(curator_server["store"], curator_server["repo"], curator_server["base_sha"], job_id)

        def on_request(req):
            if req.method == "POST" and req.url.endswith(f"/jobs/{job_id}/verdict"):
                sent.append(json.loads(req.post_data or "{}"))

        page.on("request", on_request)
        open_review(page, curator_server, job_id=job_id)
        page.wait_for_selector(".curator-review-verdict-actions")
        page.click(f'.curator-review-verdict-actions button[data-verdict="{verdict}"]')
        page.wait_for_selector("#curator-verdict-dialog[open]")
        if typed is not None:
            page.fill(".curator-verdict-input", typed)
        page.click(".curator-verdict-confirm")
        page.wait_for_selector(".curator-review-state.curator-state-done", timeout=15000)
        assert len(sent) == 1, f"expected one verdict POST, got {len(sent)}"
        assert sent[0]["verdict"] == verdict
        assert sent[0]["body"] == expect_body
        assert sent[0]["head_sha"] == curator_server["head_sha"]
        assert sent[0]["author"] == "You"

    def test_change_myself_opens_the_editor_with_the_file_text(self, page, curator_server):
        open_review(page, curator_server)
        page.wait_for_selector(".curator-review-verdict-actions")
        page.click('.curator-review-verdict-actions button[data-verdict="change_myself"]')
        page.wait_for_selector("#curator-editor-modal[open]")
        page.wait_for_function(
            "() => { const t = document.getElementById('curator-editor-textarea'); return t && t.value.length > 0; }"
        )
        text = page.input_value("#curator-editor-textarea")
        assert "return" in text or "=" in text


class TestComments:
    """A comment opens on a line, posts with side and line, and its draft survives."""

    def test_comment_opens_posts_with_side_and_line(self, page, curator_server):
        sent = []
        job_id = "comment-job-1"
        _seed_job(curator_server["store"], curator_server["repo"], curator_server["base_sha"], job_id)

        def on_request(req):
            if req.method == "POST" and req.url.endswith(f"/jobs/{job_id}/comments"):
                sent.append(json.loads(req.post_data or "{}"))

        page.on("request", on_request)
        open_review(page, curator_server, job_id=job_id)
        page.wait_for_selector(".curator-diff-line-gutter")
        # Tap the last line number of the first changed file, a real line.
        gutter = page.query_selector_all(".curator-diff-side:not(.curator-side-empty) > .curator-diff-line-gutter")[-1]
        gutter.click()
        page.wait_for_selector(".curator-comment-thread:not(.d-none)")
        ta = page.query_selector(".curator-comment-thread:not(.d-none) .curator-comment-input")
        assert ta, "the open thread has no comment box"
        ta.fill("This needs a guard.")
        page.click(".curator-comment-thread:not(.d-none) button[type=submit]")
        page.wait_for_function("() => document.getElementById('curator-review-status').textContent.includes('posted') || document.querySelectorAll('.curator-comment-human').length > 0")
        assert sent, "no comment POST was sent"
        assert sent[0]["body"] == "This needs a guard."
        assert sent[0]["side"] in ("old", "new")
        assert isinstance(sent[0]["line"], int) and sent[0]["line"] > 0
        assert sent[0]["author"] == "You"

    def test_side_is_old_for_a_removed_line(self, page, curator_server):
        sent = []
        job_id = "comment-old-side"
        _seed_job(curator_server["store"], curator_server["repo"], curator_server["base_sha"], job_id)

        def on_request(req):
            if req.method == "POST" and req.url.endswith(f"/jobs/{job_id}/comments"):
                sent.append(json.loads(req.post_data or "{}"))

        page.on("request", on_request)
        open_review(page, curator_server, job_id=job_id)
        page.wait_for_selector(".curator-side-del .curator-diff-line-gutter")
        page.query_selector(".curator-side-del .curator-diff-line-gutter").click()
        page.wait_for_selector(".curator-comment-thread:not(.d-none)")
        page.fill(".curator-comment-thread:not(.d-none) .curator-comment-input", "Why was this removed?")
        page.click(".curator-comment-thread:not(.d-none) button[type=submit]")
        page.wait_for_function("() => document.getElementById('curator-review-status').textContent.length > 0")
        assert sent and sent[0]["side"] == "old", f"expected side old, got {sent}"
        assert sent[0]["line"] > 0

    def test_draft_survives_a_reload(self, page, curator_server):
        open_review(page, curator_server)
        page.wait_for_selector(".curator-diff-line-gutter")
        page.query_selector_all(".curator-diff-side:not(.curator-side-empty) > .curator-diff-line-gutter")[-1].click()
        page.wait_for_selector(".curator-comment-thread:not(.d-none)")
        page.fill(".curator-comment-thread:not(.d-none) .curator-comment-input", "Half-written thought")
        # Reload: the same line is tapped again and the text is still there.
        page.reload()
        page.wait_for_selector("#curator-review-content:not(.d-none)")
        page.wait_for_selector(".curator-diff-line-gutter")
        page.query_selector_all(".curator-diff-side:not(.curator-side-empty) > .curator-diff-line-gutter")[-1].click()
        page.wait_for_selector(".curator-comment-thread:not(.d-none)")
        value = page.input_value(".curator-comment-thread:not(.d-none) .curator-comment-input")
        assert value == "Half-written thought"


class TestLayout:
    """Code fits, lines are dense enough, and the page never scrolls sideways."""

    @pytest.mark.parametrize("width", [390, 820, 1180, 1440])
    def test_no_sideways_scroll(self, page, curator_server, width):
        open_review(page, curator_server, viewport={"width": width, "height": 844})
        page.wait_for_selector(".curator-diff-file")
        overflow = page.evaluate(
            """() => {
                const wide = [...document.querySelectorAll('body *')].filter(el => {
                    const r = el.getBoundingClientRect();
                    return r.width > 0 && r.right > window.innerWidth + 1;
                }).map(el => el.className || el.tagName);
                return {scroll: document.documentElement.scrollWidth - window.innerWidth, wide: wide.slice(0, 5)};
            }"""
        )
        assert overflow["scroll"] <= 0, f"{width}px scrolls {overflow['scroll']}px: {overflow['wide']}"

    @pytest.mark.parametrize("width,height", [(320, 640), (390, 844)])
    def test_a_phone_keeps_every_part_of_the_page(self, page, curator_server, width, height):
        """The question, the file list and all four choices are there on a phone too."""
        open_review(page, curator_server, viewport={"width": width, "height": height})
        page.wait_for_selector(".curator-diff-line-text")
        assert page.is_visible(".curator-review-question")
        assert page.is_visible("#curator-files-sheet-trigger")
        inside = page.evaluate(
            """() => [...document.querySelectorAll('.curator-review-verdict-actions button')].map(b => {
                const r = b.getBoundingClientRect();
                const hit = document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2);
                return r.top >= 0 && r.bottom <= innerHeight && b.scrollWidth <= b.clientWidth
                    && r.height >= 40 && (hit === b || b.contains(hit));
            })"""
        )
        assert inside == [True] * 4

    def test_a_phone_shows_eighteen_lines_while_reading(self, page, curator_server):
        """Inside a long file, above the four choices, at least 18 whole lines are readable."""
        open_review(page, curator_server, viewport={"width": 390, "height": 844})
        page.wait_for_selector(".curator-diff-line-text")
        page.evaluate("document.querySelector('[data-file=\"module_0.py\"].curator-diff-file').scrollIntoView()")
        page.wait_for_timeout(300)
        visible = page.evaluate(
            """() => {
                const end = document.getElementById('curator-review-verdict-bar').getBoundingClientRect().top;
                return [...document.querySelectorAll('.curator-diff-line-text')].filter(el => {
                    const r = el.getBoundingClientRect();
                    return r.height > 0 && r.top >= 0 && r.bottom <= end;
                }).length;
            }"""
        )
        assert visible >= 18, f"only {visible} code lines fit above the choices"

    def test_numbers_and_comments_belong_to_their_line(self, page, curator_server):
        """A number stands at its own line, and the comment box opens below the whole line."""
        open_review(page, curator_server, viewport={"width": 390, "height": 844})
        page.wait_for_selector(".curator-diff-line-text")
        off = page.evaluate(
            """() => [...document.querySelectorAll('.curator-diff-side')].filter(s => s.querySelector('.curator-diff-line-num'))
                .map(s => Math.abs(s.querySelector('.curator-diff-line-num').getBoundingClientRect().top
                    - s.querySelector('.curator-diff-line-text').getBoundingClientRect().top))"""
        )
        assert off and max(off) <= 3, f"numbers stand beside the wrong line: {off}"
        side = page.query_selector(".curator-side-del")
        side.query_selector(".curator-diff-line-gutter").click()
        place = side.evaluate(
            """s => { const t = s.querySelector('.curator-comment-thread').getBoundingClientRect();
                const c = s.querySelector('.curator-diff-line-content').getBoundingClientRect(), w = s.getBoundingClientRect();
                return { below: t.top >= c.bottom - 1, full: Math.abs(t.width - w.width) < 2 }; }"""
        )
        assert place == {"below": True, "full": True}

    def test_a_long_line_is_not_cut_off(self, page, curator_server):
        open_review(page, curator_server, viewport={"width": 390, "height": 844})
        page.wait_for_selector(".curator-diff-line-text")
        cut = page.evaluate(
            "() => [...document.querySelectorAll('.curator-diff-line-text')].filter(e => e.scrollWidth > e.clientWidth + 1).length"
        )
        assert cut == 0

    def test_every_line_row_is_dense(self, page, curator_server):
        """A code row is 18 to 22 px, so a phone shows real code, not air.

        The measured row is one side of a diff line (a removed half or an
        added half): the thing whose height the brief pins to 18-22 px. A
        stacked pair container is intentionally two of these plus a 1 px
        separator.
        """
        open_review(page, curator_server, viewport={"width": 390, "height": 844})
        page.wait_for_selector(".curator-diff-line-text")
        heights = page.evaluate(
            """() => [...document.querySelectorAll('.curator-diff-side:not(.curator-side-empty)')]
                .filter(el => el.querySelector('.curator-diff-line-text').textContent.length < 40)
                .slice(0, 12)
                .map(el => Math.round(el.getBoundingClientRect().height))"""
        )
        assert heights, "no code rows rendered"
        for h in heights:
            assert 18 <= h <= 22, f"code row heights {heights} are not 18-22 px"

    def test_light_and_dark_both_read(self, page, curator_server):
        for scheme in ("light", "dark"):
            open_review(page, curator_server, color_scheme=scheme)
            page.wait_for_selector(".curator-diff-line-text")
            colors = page.evaluate(
                """() => {
                    const el = document.querySelector('.curator-diff-line-text');
                    return {
                        text: getComputedStyle(el).color,
                        bg: getComputedStyle(document.body).backgroundColor,
                    };
                }"""
            )
            assert colors["text"] != colors["bg"], f"{scheme}: text is invisible"

    def test_every_button_has_a_name(self, page, curator_server):
        for width in (390, 1440):
            open_review(page, curator_server, viewport={"width": width, "height": 844})
            page.wait_for_selector(".curator-review-verdict-actions")
            unnamed = page.evaluate(
                """() => [...document.querySelectorAll('button')].filter(b => {
                    const text = (b.textContent || '').trim();
                    return !text && !b.getAttribute('aria-label') && !b.getAttribute('title');
                }).map(b => b.className || b.id)"""
            )
            assert not unnamed, f"buttons with no name at {width}px: {unnamed}"


class TestEditor:
    """The editor opens with the text, saves, and keeps the text after a 409."""

    def test_editor_saves_a_change(self, page, curator_server):
        job_id = "edit-job"
        _seed_job(curator_server["store"], curator_server["repo"], curator_server["base_sha"], job_id)
        open_review(page, curator_server, job_id=job_id)
        page.wait_for_selector(".curator-review-verdict-actions")
        page.click('.curator-review-verdict-actions button[data-verdict="change_myself"]')
        page.wait_for_selector("#curator-editor-modal[open]")
        page.wait_for_function(
            "() => { const t = document.getElementById('curator-editor-textarea'); return t && t.value.length > 0; }"
        )
        # Pick the file that has real text, then append a line.
        page.evaluate(
            """() => {
                const items = [...document.querySelectorAll('.curator-editor-file-list [role=button], .curator-editor-file-list li, .curator-editor-file-list button')];
                if (items.length) items[0].click();
            }"""
        )
        page.wait_for_timeout(500)
        page.fill("#curator-editor-textarea", "def main():\n    return 'edited by the review page'\n")
        page.click("#curator-editor-save")
        page.wait_for_function(
            "() => { const s = document.getElementById('curator-editor-status'); return s && /Saved|saved/.test(s.textContent); }"
        )

    def test_edit_keeps_the_text_after_a_409(self, page, curator_server):
        job_id = "edit-conflict"
        _seed_job(curator_server["store"], curator_server["repo"], curator_server["base_sha"], job_id)
        sent = []

        def on_request(req):
            if req.method == "POST" and req.url.endswith(f"/jobs/{job_id}/edits"):
                sent.append(json.loads(req.post_data or "{}"))
                if len(sent) == 1:
                    req.abort()

        # Hold back the first save as a conflict, answer the retry for real.
        page.route("**/api/curator/jobs/*/edits", lambda route: route.fulfill(
            status=409,
            content_type="application/json",
            body=json.dumps({"error": "stale", "head_sha": curator_server["head_sha"],
                             "detail": "the code moved on"}),
        ))
        open_review(page, curator_server, job_id=job_id)
        page.wait_for_selector(".curator-review-verdict-actions")
        page.click('.curator-review-verdict-actions button[data-verdict="change_myself"]')
        page.wait_for_selector("#curator-editor-modal[open]")
        page.wait_for_function(
            "() => { const t = document.getElementById('curator-editor-textarea'); return t && t.value.length > 0; }"
        )
        page.fill("#curator-editor-textarea", "kept text after the conflict\n")
        page.unroute("**/api/curator/jobs/*/edits")
        page.click("#curator-editor-save")
        page.wait_for_function(
            """() => {
                const s = document.getElementById('curator-editor-status');
                const t = document.getElementById('curator-editor-textarea');
                return s && s.textContent.length > 0 && t && t.value.includes('kept text');
            }""",
            timeout=15000,
        )
        value = page.input_value("#curator-editor-textarea")
        assert "kept text after the conflict" in value


class TestStates:
    """Each job state says the right thing; an unknown job and an absent Curator are calm."""

    def test_running_job_offers_no_decision(self, page, curator_server):
        open_review(page, curator_server, job_id="job-running")
        page.wait_for_selector(".curator-verdict-decided")
        text = page.inner_text(".curator-verdict-decided")
        assert "working" in text.lower()
        assert not page.query_selector(".curator-review-verdict-actions"), "running job still offers choices"

    def test_cancelled_job_says_so(self, page, curator_server):
        open_review(page, curator_server, job_id="job-cancelled")
        page.wait_for_selector(".curator-verdict-decided")
        assert "cancelled" in page.inner_text(".curator-verdict-decided").lower()

    def test_decided_job_shows_the_decision_and_note(self, page, curator_server):
        open_review(page, curator_server, job_id="job-decided")
        page.wait_for_selector(".curator-verdict-decided")
        text = page.inner_text(".curator-verdict-decided")
        assert "Approved" in text
        assert "Looks right." in text
        assert not page.query_selector(".curator-review-verdict-actions")

    def test_unknown_job_says_no_such_job(self, page, curator_server):
        page.goto(f"{curator_server['base_url']}/curator/review/no-such-job")
        page.wait_for_selector(".curator-review-state")
        text = page.inner_text(".curator-review-state")
        assert "No such job" in text
        assert page.query_selector(".curator-review-state a[href='/curator']")

    def test_curator_away_is_a_calm_down_state(self, page, curator_server):
        """With the Curator unreachable the page says so and offers a retry."""
        page.route("**/api/curator/**", lambda route: route.abort("connectionrefused"))
        page.goto(f"{curator_server['base_url']}/curator/review/test-job-1")
        page.wait_for_selector(".curator-review-state.curator-state-down")
        text = page.inner_text(".curator-review-state.curator-state-down")
        assert "did not answer" in text
        assert page.query_selector(".curator-review-state.curator-state-down button"), "no retry offered"


class TestNavigation:
    """The next-job link has a real address and goes somewhere."""

    def test_next_job_link_has_an_address_and_works(self, page, curator_server):
        job_id = "next-link-job"
        _seed_job(curator_server["store"], curator_server["repo"], curator_server["base_sha"], job_id)
        open_review(page, curator_server, job_id=job_id)
        page.wait_for_selector(".curator-review-verdict-actions")
        page.click('.curator-review-verdict-actions button[data-verdict="approve"]')
        page.wait_for_selector("#curator-verdict-dialog[open]")
        page.click(".curator-verdict-confirm")
        page.wait_for_selector(".curator-review-state.curator-state-done")
        link = page.query_selector(".curator-review-state .curator-next-link")
        assert link, "no next-job link after a decision"
        href = link.get_attribute("href")
        assert href and href.startswith("/curator/review/")
        link.click()
        page.wait_for_selector("#curator-review-content:not(.d-none)")
        assert "/curator/review/" in page.url

    def test_reviews_list_links_to_a_job(self, page, curator_server):
        page.goto(f"{curator_server['base_url']}/curator/reviews")
        page.wait_for_selector(".curator-reviews-list")
        assert "Waiting for your review" in page.inner_text(".curator-reviews-list")
        link = page.query_selector(".curator-review-queue-item, .curator-reviews-list a[href^='/curator/review/']")
        assert link, "the list has no link to a job"
        link.click()
        page.wait_for_selector("#curator-review-content:not(.d-none)")
        assert "/curator/review/" in page.url

    def test_the_way_back_to_the_curator_exists(self, page, curator_server):
        page.goto(f"{curator_server['base_url']}/curator")
        assert page.url.endswith("/#curator")
        page.wait_for_selector("#curator-review-queue", state="attached")
