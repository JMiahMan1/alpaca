import os, socket, threading, time, sys, shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import test_curator_review_playwright as t
import web.app as web_app_mod
from curator.api import CuratorAPI
from curator.server import create_app
from curator.store import Store
from web.app import app as flask_app
from playwright.sync_api import sync_playwright

tmp = ROOT / ".tmp_shots" / "data"
tmp.mkdir(parents=True, exist_ok=True)
db_path = tmp / "review.db"
store = Store(db_path)
base_sha, head_sha = t._init_repo_with_change(tmp)
t._seed_review_job(store, tmp / "repo", base_sha)

saved_env = {k: os.environ.get(k) for k in t._ENV_KEYS}
for k in t._ENV_KEYS:
    os.environ.pop(k, None)
os.environ["CURATOR_TOKEN"] = ""
os.environ["CURATOR_SWEEP_S"] = "0"
os.environ["CURATOR_AVAILABILITY_S"] = "0"
os.environ["CURATOR_WATCHDOG_S"] = "0"
os.environ["CURATOR_REMINDER_POLL_S"] = "0"
os.environ["CURATOR_TASK_FILE_POLL_S"] = "0"

api = CuratorAPI(store, harness=t._FakeHarness(), harnesses={}, probe_executor=None, opencode_config_dir=None)
api.server_reviews_jobs = False
brief_dir = tmp / "briefs"
brief_dir.mkdir(parents=True, exist_ok=True)
curator_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
curator_sock.bind(("127.0.0.1", 0))
curator_port = curator_sock.getsockname()[1]
flask_port = t._get_free_port()
saved_url = web_app_mod.CURATOR_URL
saved_token = web_app_mod.CURATOR_TOKEN
web_app_mod.CURATOR_URL = f"http://127.0.0.1:{curator_port}"
web_app_mod.CURATOR_TOKEN = ""
curator_asgi = create_app(api=api, store=store, job_runner=lambda *_a: None, brief_dir=brief_dir)
import uvicorn
config = uvicorn.Config(curator_asgi, host="127.0.0.1", port=curator_port,
                        fd=curator_sock.fileno(), log_level="warning")
server = uvicorn.Server(config)
threading.Thread(target=server.run, daemon=True).start()
from werkzeug.serving import make_server
flask_server = make_server("127.0.0.1", flask_port, flask_app, threaded=True)
threading.Thread(target=flask_server.serve_forever, daemon=True).start()
t._wait_for_server(f"http://127.0.0.1:{curator_port}/health", timeout=60)
t._wait_for_server(f"http://127.0.0.1:{flask_port}/curator/review/test-job-1", timeout=60)
base_url = f"http://127.0.0.1:{flask_port}"

shot_dir = ROOT / ".tmp_shots" / "shots"
shot_dir.mkdir(parents=True, exist_ok=True)
viewports = [
    ("390", {"width": 390, "height": 844}),
    ("820", {"width": 820, "height": 1180}),
    ("1180", {"width": 1180, "height": 900}),
    ("1440", {"width": 1440, "height": 900}),
]

measurements = {}
with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)
    for name, vp in viewports:
        # Review page
        page = browser.new_page(viewport=vp)
        page.goto(f"{base_url}/curator/review/test-job-1", timeout=20000)
        page.wait_for_selector(".curator-review-page", timeout=15000)
        page.wait_for_timeout(1500)
        page.screenshot(path=str(shot_dir / f"review_{name}.png"), full_page=True)
        dims = page.evaluate("({sw: document.documentElement.scrollWidth, iw: window.innerWidth})")
        overflowing = page.evaluate("document.querySelectorAll('*').length")
        file_blocks = page.query_selector_all(".curator-diff-file")
        gutters = page.query_selector_all(".curator-diff-side:not(.curator-side-empty) > .curator-diff-line-gutter")
        measurements[name] = {
            "scrollWidth": dims["sw"], "innerWidth": dims["iw"],
            "overflows": dims["sw"] > dims["iw"] + 1,
            "elements": overflowing, "file_blocks": len(file_blocks), "gutters": len(gutters),
            "has_more_btn": bool(page.query_selector(".curator-more-btn")),
        }
        page.close()
        # Reviews list page
        page2 = browser.new_page(viewport=vp)
        page2.goto(f"{base_url}/curator/reviews", timeout=20000)
        page2.wait_for_timeout(1200)
        page2.screenshot(path=str(shot_dir / f"reviews_{name}.png"), full_page=True)
        measurements[name + "_reviews"] = {
            "scrollWidth": page2.evaluate("document.documentElement.scrollWidth"),
            "innerWidth": page2.evaluate("window.innerWidth"),
            "has_waiting_link": bool(page2.query_selector("a[href*='/curator/review/']")),
            "has_curator_review_trace": bool(page2.evaluate("typeof window.curatorReview !== 'undefined'")),
        }
        page2.close()
    browser.close()

server.should_exit = True
flask_server.shutdown(); flask_server.server_close(); curator_sock.close(); store.close()
web_app_mod.CURATOR_URL = saved_url; web_app_mod.CURATOR_TOKEN = saved_token
for k, v in saved_env.items():
    if v is None: os.environ.pop(k, None)
    else: os.environ[k] = v

import json
(shot_dir / "measurements.json").write_text(json.dumps(measurements, indent=2))
print(json.dumps(measurements, indent=2))
