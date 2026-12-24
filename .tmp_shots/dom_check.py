import os, socket, threading, time, sys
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
store = Store(tmp / "review.db")
base_sha, head_sha = t._init_repo_with_change(tmp)
t._seed_review_job(store, tmp / "repo", base_sha)
saved = {k: os.environ.get(k) for k in t._ENV_KEYS}
for k in t._ENV_KEYS: os.environ.pop(k, None)
os.environ.update({"CURATOR_TOKEN":"","CURATOR_SWEEP_S":"0","CURATOR_AVAILABILITY_S":"0","CURATOR_WATCHDOG_S":"0","CURATOR_REMINDER_POLL_S":"0","CURATOR_TASK_FILE_POLL_S":"0"})
api = CuratorAPI(store, harness=t._FakeHarness(), harnesses={}, probe_executor=None, opencode_config_dir=None)
api.server_reviews_jobs = False
brief_dir = tmp / "briefs"; brief_dir.mkdir(parents=True, exist_ok=True)
curator_sock = socket.socket(); curator_sock.bind(("127.0.0.1", 0))
curator_port = curator_sock.getsockname()[1]
flask_port = t._get_free_port()
su = web_app_mod.CURATOR_URL; st = web_app_mod.CURATOR_TOKEN
web_app_mod.CURATOR_URL = f"http://127.0.0.1:{curator_port}"; web_app_mod.CURATOR_TOKEN = ""
import uvicorn
cfg = uvicorn.Config(create_app(api=api, store=store, job_runner=lambda *_a: None, brief_dir=brief_dir), host="127.0.0.1", port=curator_port, fd=curator_sock.fileno(), log_level="warning")
server = uvicorn.Server(cfg); threading.Thread(target=server.run, daemon=True).start()
from werkzeug.serving import make_server
flask_server = make_server("127.0.0.1", flask_port, flask_app, threaded=True)
threading.Thread(target=flask_server.serve_forever, daemon=True).start()
t._wait_for_server(f"http://127.0.0.1:{flask_port}/curator/review/test-job-1", timeout=60)
base_url = f"http://127.0.0.1:{flask_port}"
with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)
    for vp_name, vp in [("390",{"width":390,"height":844}),("1440",{"width":1440,"height":900})]:
        page = browser.new_page(viewport=vp)
        page.goto(f"{base_url}/curator/review/test-job-1", timeout=15000)
        page.wait_for_selector(".curator-review-page", timeout=15000)
        page.wait_for_timeout(1500)
        info = page.evaluate("(() => { const t = document.querySelector('.curator-review-title') || document.querySelector('h1') || document.querySelector('.curator-review-header'); const cs = getComputedStyle(t); return { title_text: t ? t.textContent.trim().slice(0,60) : null, title_height: t ? t.getBoundingClientRect().height : null, title_display: cs ? cs.display : null, title_overflow: cs ? cs.overflow : null, title_white_space: cs ? cs.whiteSpace : null, root_font_size: getComputedStyle(document.body).fontSize, body_overflow_x: getComputedStyle(document.body).overflowX }; })()")
        print(vp_name, info)
        # verdicts row
        verdicts = page.query_selector_all(".curator-verdict-btn, button[data-verdict], .curator-verdicts button")
        print("  verdict buttons:", len(verdicts), [v.get_attribute("aria-label") or v.text_content() for v in verdicts])
        page.close()
    browser.close()
server.should_exit = True; flask_server.shutdown(); flask_server.server_close(); curator_sock.close(); store.close()
web_app_mod.CURATOR_URL = su; web_app_mod.CURATOR_TOKEN = st
for k, v in saved.items():
    if v is None: os.environ.pop(k, None)
    else: os.environ[k] = v
