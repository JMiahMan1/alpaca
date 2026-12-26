"""Family Games: built-in sync, lifecycle, scoreboard scoping, mobile benchmarks.

Everything runs against tmp dirs: the source tree, the games dir, the curated
list and the lifecycle file are all monkeypatched.
"""

import json
from pathlib import Path

import pytest

import web.arcade_publish as ap
from llm_benchmark_suite import LLMModelBenchmark

KIT_CSS = ":root{--fk-accent:#000}"
KIT_JS = "window.FamilyKit={create(){}};"
GAME = """<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<!-- @family-kit -->
<style>html,body{overflow:hidden;touch-action:none}#hud{top:env(safe-area-inset-top)}</style>
</head><body><div id="fk-stage"></div><script>
const c=document.createElement('canvas');function size(){c.width=innerWidth*devicePixelRatio}
addEventListener('resize',size);size();localStorage.getItem('b');
addEventListener('pointerdown',e=>e.preventDefault());
document.addEventListener('visibilitychange',()=>{});requestAnimationFrame(()=>{});
function over(score){parent.postMessage({source:'arcade-game',type:'score',score,run_id:'r'},'*')}
</script></body></html>"""
# A desktop-shaped page: keyboard only, fixed 800x600 canvas, no bridge.
DESKTOP_GAME = """<!doctype html><html><head><!-- @family-kit --></head><body>
<canvas width="800" height="600"></canvas><script>addEventListener('keydown',()=>{})</script></body></html>"""


@pytest.fixture
def env(tmp_path, monkeypatch):
    import arcade.app as arcade_app
    from arcade import curation, family

    games = tmp_path / "games"
    src = tmp_path / "family_games"
    (src / "_kit").mkdir(parents=True)
    (src / "_kit" / "kit.css").write_text(KIT_CSS)
    (src / "_kit" / "kit.js").write_text(KIT_JS)
    for name, title in (("cloud-hop", "Cloud Hop"), ("petal-swap", "Petal Swap")):
        (src / name).mkdir()
        (src / name / "game.html").write_text(GAME)
        (src / name / "meta.json").write_text(
            json.dumps({"title": title, "emoji": "☁️", "art": {"from": "#111", "to": "#222"}, "version": 1})
        )
    monkeypatch.setattr(family, "SOURCE_DIR", src)
    monkeypatch.setattr(family, "KIT_DIR", src / "_kit")
    monkeypatch.setattr(family, "GAMES_DIR", games)
    monkeypatch.setattr(family, "STATE_FILE", tmp_path / "family.json")
    monkeypatch.setattr(arcade_app, "GAMES_DIR", games)
    monkeypatch.setattr(arcade_app, "ADMIN_TOKEN", "tok")
    monkeypatch.setattr(ap, "GAMES_DIR", games)
    monkeypatch.setattr(curation, "CURATED_FILE", tmp_path / "curated.json")
    arcade_app.app.config["TESTING"] = True
    with arcade_app.app.test_client() as client:
        yield {"family": family, "app": arcade_app, "client": client, "games": games, "src": src}


def _set(client, slug, state, token="tok"):
    return client.post(f"/api/admin/family/{slug}/state", json={"state": state}, headers={"X-Arcade-Token": token})


# --- sync ---------------------------------------------------------------


def test_sync_installs_games_with_kit_inlined_and_starts_them_in_testing(env):
    report = env["family"].sync()
    assert sorted(report["installed"]) == ["family-cloud-hop", "family-petal-swap"]
    html = (env["games"] / "family-cloud-hop" / "game.html").read_text()
    assert "<!-- @family-kit -->" not in html
    assert KIT_JS in html and KIT_CSS in html
    meta = json.loads((env["games"] / "family-cloud-hop" / "meta.json").read_text())
    assert meta["collection"] == "family" and meta["score_bridge"] is True and meta["mobile_native"] is True
    assert env["family"].state_of("family-cloud-hop") == "testing"


def test_resync_keeps_scores_ratings_and_plays_and_updates_the_game(env):
    fam = env["family"]
    fam.sync()
    d = env["games"] / "family-cloud-hop"
    (d / "scores.json").write_text(json.dumps({"scores": [{"initials": "JER", "score": 9}]}))
    (d / "ratings.json").write_text(json.dumps({"votes": [{"stars": 5}]}))
    meta = json.loads((d / "meta.json").read_text())
    meta["plays"] = 7
    (d / "meta.json").write_text(json.dumps(meta))
    fam.set_state("family-cloud-hop", "published")

    assert "family-cloud-hop" in fam.sync()["unchanged"]
    (env["src"] / "cloud-hop" / "game.html").write_text(GAME.replace("fk-stage", "fk-stage2"))
    assert "family-cloud-hop" in fam.sync()["updated"]

    assert "fk-stage2" in (d / "game.html").read_text()
    assert json.loads((d / "scores.json").read_text())["scores"][0]["score"] == 9
    assert json.loads((d / "ratings.json").read_text())["votes"] == [{"stars": 5}]
    assert json.loads((d / "meta.json").read_text())["plays"] == 7
    assert fam.state_of("family-cloud-hop") == "published"


def test_a_built_in_game_that_is_not_mobile_compatible_is_not_installed(env):
    (env["src"] / "cloud-hop" / "game.html").write_text(DESKTOP_GAME)
    report = env["family"].sync()
    assert "not mobile compatible" in report["errors"]["family-cloud-hop"]
    assert "touch/pointer controls" in report["errors"]["family-cloud-hop"]
    assert not (env["games"] / "family-cloud-hop").exists()
    assert "family-petal-swap" in report["installed"]


def test_a_game_that_stops_being_mobile_compatible_cannot_be_published(env):
    env["family"].sync()
    (env["games"] / "family-cloud-hop" / "game.html").write_text(DESKTOP_GAME)
    resp = _set(env["client"], "family-cloud-hop", "published")
    assert resp.status_code == 400
    assert "not mobile compatible" in resp.get_json()["error"]
    assert env["family"].state_of("family-cloud-hop") == "testing"


def test_a_game_without_the_kit_marker_is_reported_not_installed(env):
    (env["src"] / "cloud-hop" / "game.html").write_text("<html></html>")
    report = env["family"].sync()
    assert "family-cloud-hop" in report["errors"]
    assert not (env["games"] / "family-cloud-hop").exists()


# --- lifecycle and visibility -------------------------------------------


def test_family_list_reports_every_state_and_benchmark_shelf_excludes_family_games(env):
    env["family"].sync()
    client = env["client"]
    _set(client, "family-petal-swap", "unpublished")
    games = {g["slug"]: g for g in client.get("/api/family/games").get_json()["games"]}
    assert games["family-cloud-hop"]["family_state"] == "testing"
    assert games["family-petal-swap"]["family_state"] == "unpublished"
    assert games["family-cloud-hop"]["source"] == "built-in"
    assert games["family-cloud-hop"]["mobile_compatible"] is True
    assert games["family-cloud-hop"]["art"] == {"from": "#111", "to": "#222"}
    assert client.get("/api/games").get_json()["games"] == []


def test_testing_and_published_games_play_but_unpublished_do_not(env):
    env["family"].sync()
    client = env["client"]
    assert client.get("/play/family-cloud-hop?embed=1").status_code == 200
    _set(client, "family-cloud-hop", "unpublished")
    assert client.get("/play/family-cloud-hop?embed=1").status_code == 404
    assert client.get("/api/games/family-cloud-hop").status_code == 404
    _set(client, "family-cloud-hop", "published")
    page = client.get("/play/family-cloud-hop").get_data(as_text=True)
    # In a plain browser too: the full-screen touch page, saving the score
    # itself (no family app around it to do that).
    assert "var standalone = true" in page and "/scores" in page
    assert "arcade.css" not in page


def test_state_changes_need_the_admin_token(env):
    env["family"].sync()
    client = env["client"]
    assert _set(client, "family-cloud-hop", "published", token="nope").status_code == 401
    assert _set(client, "family-cloud-hop", "bogus").status_code == 400
    assert _set(client, "family-nothing", "published").status_code == 404
    ok = _set(client, "family-cloud-hop", "published").get_json()
    assert ok["state"] == "published" and ok["previous"] == "testing"


def test_state_changes_refuse_clearly_when_the_token_is_not_configured(env, monkeypatch):
    env["family"].sync()
    monkeypatch.setattr(env["app"], "ADMIN_TOKEN", "")
    resp = _set(env["client"], "family-cloud-hop", "published")
    assert resp.status_code == 503
    assert "ARCADE_ADMIN_TOKEN" in resp.get_json()["error"]


def test_native_mobile_games_are_served_without_the_fit_shim(env):
    env["family"].sync()
    html = env["client"].get("/game/family-cloud-hop/index.html").get_data(as_text=True)
    assert "arcade-mobile-fit" not in html


# --- scores and the family scoreboard ------------------------------------


def test_family_scoreboard_counts_only_published_family_games(env):
    env["family"].sync()
    client = env["client"]
    for slug in ("family-cloud-hop", "family-petal-swap"):
        r = client.post(
            f"/api/games/{slug}/scores",
            json={"initials": "JER", "score": 120, "player_id": "jeremiah", "capture_id": f"{slug}:run1"},
        )
        assert r.get_json()["success"]
    _set(client, "family-cloud-hop", "published")

    fam = client.get("/api/highscores?collection=family").get_json()
    assert [g["slug"] for g in fam["games"]] == ["family-cloud-hop"]
    assert fam["players"][0]["games_scored"] == 1
    # The benchmark arcade board never sees family games.
    assert client.get("/api/highscores").get_json()["games"] == []
    player = client.get("/api/players/JER?player_id=jeremiah&collection=family").get_json()["player"]
    assert player["total_games"] == 1 and player["best_score"] == 120


def test_player_and_directory_pages_scope_to_the_family_collection(env):
    """The family player card lists the family games a member played with their
    high score in each; the default card stays on the benchmark arcade."""
    env["family"].sync()
    client = env["client"]
    client.post(
        "/api/games/family-cloud-hop/scores",
        json={"initials": "JER", "score": 120, "player_id": "jeremiah", "capture_id": "family-cloud-hop:run1"},
    )
    _set(client, "family-cloud-hop", "published")

    family_page = client.get("/player/JER?collection=family")
    assert family_page.status_code == 200
    assert b"Family Game Record" in family_page.data
    assert b"Cloud Hop" in family_page.data
    assert b"120" in family_page.data

    directory = client.get("/players?collection=family")
    assert directory.status_code == 200
    assert b"Family Standings" in directory.data
    assert b"/player/JER?collection=family" in directory.data

    # The default (benchmark arcade) board never shows family games.
    arcade_page = client.get("/player/JER")
    assert b"Cloud Hop" not in arcade_page.data


def test_a_bridged_run_is_saved_once(env):
    env["family"].sync()
    client = env["client"]
    body = {"initials": "JER", "score": 50, "player_id": "jeremiah", "capture_id": "family-cloud-hop:abc"}
    assert client.post("/api/games/family-cloud-hop/scores", json=body).get_json()["duplicate"] is False
    assert client.post("/api/games/family-cloud-hop/scores", json=body).get_json()["duplicate"] is True


# --- mobile benchmark games ---------------------------------------------


def test_a_published_mobile_benchmark_game_joins_the_family_collection_in_testing(env, tmp_path):
    src = tmp_path / "flyer.html"
    src.write_text(GAME.replace("<!-- @family-kit -->", ""))
    out = ap.publish_game(
        model="qwen3:35b", test_id="mobile_one_tap_flyer", source_file=src, category="mobilegames", benchmark_score=90
    )
    slug = out["slug"]
    meta = json.loads((env["games"] / slug / "meta.json").read_text())
    assert meta["collection"] == "family" and meta["score_bridge"] is True
    fam = env["family"]
    assert fam.is_family(slug) and fam.source(slug) == "benchmark"
    assert fam.state_of(slug) == "testing"
    games = {g["slug"]: g for g in env["client"].get("/api/family/games").get_json()["games"]}
    assert games[slug]["source"] == "benchmark"
    # Curated for the benchmark shelf by the publish, but still kept off it.
    assert env["client"].get("/api/games").get_json()["games"] == []


def test_a_mobile_benchmark_game_that_fails_the_contract_stays_out_of_family_games(env, tmp_path):
    src = tmp_path / "desktop.html"
    src.write_text(DESKTOP_GAME.replace("<!-- @family-kit -->", ""))
    out = ap.publish_game(model="m", test_id="mobile_bubble_pop", source_file=src, category="mobilegames")
    meta = json.loads((env["games"] / out["slug"] / "meta.json").read_text())
    assert "collection" not in meta
    assert "touch/pointer controls" in meta["mobile_contract_failures"]
    assert not env["family"].is_family(out["slug"])
    assert env["client"].get("/api/family/games").get_json()["games"] == []


def test_an_ordinary_benchmark_game_is_not_a_family_game(env, tmp_path):
    src = tmp_path / "g.html"
    src.write_text("<html><body>x</body></html>")
    out = ap.publish_game(model="m", test_id="game_snake_canvas", source_file=src, category="gamedev_alt")
    assert not env["family"].is_family(out["slug"])


GOOD_MOBILE = """```html
<!DOCTYPE html><html><head><meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<style>html,body{overflow:hidden;touch-action:none;overscroll-behavior:none}
.hud{top:env(safe-area-inset-top)}</style></head><body><canvas id="c"></canvas><script>
const c=document.getElementById('c');function size(){c.width=innerWidth*devicePixelRatio;}
addEventListener('resize',size);size();let best=+localStorage.getItem('best')||0;
c.addEventListener('pointerdown',e=>{e.preventDefault();});
document.addEventListener('visibilitychange',()=>{});
parent.postMessage({source:'arcade-game',type:'ready',bridge:1},'*');
function over(score){parent.postMessage({source:'arcade-game',type:'score',score,run_id:Date.now()+''},'*');}
requestAnimationFrame(function loop(){requestAnimationFrame(loop)});
// bubble pop burst spiky combo
</script></body></html>
```"""


def test_mobile_contract_report_names_each_requirement():
    report = LLMModelBenchmark.mobile_contract_report(GOOD_MOBILE.lower())
    assert all(report.values()), report
    fixed = GOOD_MOBILE.replace('<canvas id="c">', '<canvas id="c" width="800" height="600">').lower()
    assert LLMModelBenchmark.mobile_contract_report(fixed)["no_fixed_canvas"] is False
    no_bridge = GOOD_MOBILE.replace("arcade-game", "game").lower()
    assert LLMModelBenchmark.mobile_contract_report(no_bridge)["score_bridge"] is False
    keyboard_only = GOOD_MOBILE.replace("pointerdown", "keydown").lower()
    assert LLMModelBenchmark.mobile_contract_report(keyboard_only)["touch_input"] is False


def test_mobile_benchmark_grader_requires_the_contract_and_the_game():
    bench = LLMModelBenchmark.__new__(LLMModelBenchmark)
    assert bench._verify_functional_response({"id": "mobile_bubble_pop"}, GOOD_MOBILE)
    assert not bench._verify_functional_response(
        {"id": "mobile_bubble_pop"}, GOOD_MOBILE.replace("visibilitychange", "focus")
    )
    assert not bench._verify_functional_response({"id": "mobile_one_tap_flyer"}, GOOD_MOBILE)


def test_space_invaders_benchmark_needs_the_full_campaign():
    bench = LLMModelBenchmark.__new__(LLMModelBenchmark)
    game = GOOD_MOBILE.replace(
        "// bubble pop burst spiky combo",
        "// invader alien enemy ship cannon player bullet laser shoot score reverse bounce edge "
        "drop descend speed faster level boss power-up secret weapon final "
        "// the final boss combines every skill learned in the previous levels",
    )
    assert bench._verify_functional_response({"id": "mobile_space_invaders"}, game)
    assert not bench._verify_functional_response(
        {"id": "mobile_space_invaders"}, game.replace("boss", "baddie").replace("secret", "hidden")
    )
    assert not bench._verify_functional_response(
        {"id": "mobile_space_invaders"}, game.replace("visibilitychange", "focus")
    )


def test_property_trade_benchmark_needs_the_complete_game():
    bench = LLMModelBenchmark.__new__(LLMModelBenchmark)
    game = GOOD_MOBILE.replace(
        "// bubble pop burst spiky combo",
        "// property properties rent buy purchase dice roll turn player cash money balance "
        "board tile square trade jail win winner bankrupt",
    )
    assert bench._verify_functional_response({"id": "mobile_property_trade"}, game)
    assert not bench._verify_functional_response(
        {"id": "mobile_property_trade"}, game.replace("rent", "fee")
    )
    assert not bench._verify_functional_response(
        {"id": "mobile_property_trade"}, game.replace("trade", "swap")
    )
    assert not bench._verify_functional_response(
        {"id": "mobile_property_trade"}, game.replace("visibilitychange", "focus")
    )


def test_mobile_benchmarks_are_registered_ui_html_tests():
    with open("benchmark_tests.json", encoding="utf-8") as f:
        tests = json.load(f)["mobilegames"]
    assert {t["id"] for t in tests} == {
        "mobile_one_tap_flyer",
        "mobile_space_invaders",
        "mobile_property_trade",
        "mobile_swipe_match3",
        "mobile_memory_pairs",
        "mobile_drag_catcher",
        "mobile_bubble_pop",
        "mobile_block_blast",
        "mobile_cord_swing_platformer",
        "mobile_block_placement_puzzle",
    }
    for t in tests:
        assert t["type"] == "ui" and t["lang"] == "html"
        assert "arcade-game" in t["prompt"] and "visibilitychange" in t["prompt"]
    assert "mobilegames" in ap.GAME_CATEGORIES
    assert "mobilegames" in LLMModelBenchmark.CODE_CATEGORIES


def test_a_member_voting_again_changes_their_vote_instead_of_adding_one(env):
    env["family"].sync()
    client = env["client"]
    for stars in (5, 5, 5, 2):
        client.post("/api/games/family-cloud-hop/rate", json={"stars": stars, "initials": "JER"})
    rating = client.post("/api/games/family-cloud-hop/rate", json={"stars": 4, "initials": "KAT"}).get_json()["rating"]
    assert rating == {"count": 2, "average": 3.0}


def test_block_blast_benchmark_needs_the_complete_game():
    bench = LLMModelBenchmark.__new__(LLMModelBenchmark)
    game = GOOD_MOBILE.replace(
        "// bubble pop burst spiky combo",
        "// 8x8 board grid, tray of pieces (polyomino shapes), pointermove drag with ghost preview, "
        "canPlace(), clear full row and column, combo x2, gameOver when no piece fits",
    )
    assert bench._verify_functional_response({"id": "mobile_block_blast"}, game)
    assert not bench._verify_functional_response({"id": "mobile_block_blast"}, game.replace("combo", "streak"))
    assert not bench._verify_functional_response({"id": "mobile_block_blast"}, game.replace("pointermove", "click"))


def test_the_family_app_gets_a_lean_player_page(env):
    """Embedded, a touch game loads no cabinet assets, and the player's
    details ride in the fragment so the game page is one cacheable URL."""
    env["family"].sync()
    resp = env["client"].get("/play/family-cloud-hop?embed=1&player=JER&name=Jeremiah&safe=47,0,34,0&junk=1")
    page = resp.get_data(as_text=True)
    assert resp.status_code == 200
    assert "arcade.js" not in page and "arcade.css" not in page
    assert 'src="/game/family-cloud-hop/index.html#embed=1&amp;player=JER&amp;name=Jeremiah&amp;safe=47%2C0%2C34%2C0"' in page
    assert "junk" not in page
    assert "arcade-score" in page and "arcade-relay" in page
    meta = json.loads((env["games"] / "family-cloud-hop" / "meta.json").read_text())
    assert meta["plays"] == 1


def test_a_touch_game_page_is_cached_and_revalidated(env):
    env["family"].sync()
    client = env["client"]
    first = client.get("/game/family-cloud-hop/index.html")
    assert first.status_code == 200
    assert "max-age" in first.headers["Cache-Control"] and "no-store" not in first.headers["Cache-Control"]
    etag = first.headers["ETag"]
    again = client.get("/game/family-cloud-hop/index.html", headers={"If-None-Match": etag})
    assert again.status_code == 304
    # The rest of the arcade still never caches its pages.
    assert client.get("/play/family-cloud-hop").headers["Cache-Control"] == "no-store"


def test_the_party_game_page_is_always_revalidated_never_served_stale(env):
    """Reported: a browser kept last week's Parable Party page and broke a live game until hard-refreshed."""
    party = env["src"] / "party-test"
    party.mkdir()
    party.joinpath("game.html").write_text(GAME)
    party.joinpath("meta.json").write_text(json.dumps({"title": "Party", "emoji": "📜", "party": True, "version": 1,
                                                       "art": {"from": "#111", "to": "#222"}}))
    env["family"].sync()
    client = env["client"]
    first = client.get("/game/family-party-test/index.html")
    assert first.status_code == 200
    assert first.headers["Cache-Control"] == "no-cache"  # always asks; never "stale-while-revalidate"
    again = client.get("/game/family-party-test/index.html", headers={"If-None-Match": first.headers["ETag"]})
    assert again.status_code == 304  # an unchanged page is still cheap


# --- share / OG --------------------------------------------------------


def _og_tags(html: str) -> dict[str, str]:
    import re
    tags = {}
    for m in re.finditer(r'<meta\s+(?:property|name)="([^"]+)"\s+content="([^"]*)"', html):
        tags[m.group(1)] = m.group(2)
    return tags


def test_family_game_play_page_has_og_tags(env, monkeypatch):
    monkeypatch.setenv("ARCADE_PUBLIC_URL", "https://games.example.com")
    env["app"]._OG_IMAGE_CACHE.clear()
    env["family"].sync()
    # A room code in the address: generic invite, no player names, same for any code.
    r1 = env["client"].get("/play/family-cloud-hop?room=REAL1")
    r2 = env["client"].get("/play/family-cloud-hop?room=FAKE9")
    assert r1.status_code == 200
    assert r2.status_code == 200
    og1 = _og_tags(r1.get_data(as_text=True))
    og2 = _og_tags(r2.get_data(as_text=True))
    for og in (og1, og2):
        assert og["og:title"] == "Cloud Hop"
        assert og["og:description"] == "Friends are waiting. Tap to join the game."
        assert og["og:image"] == "https://games.example.com/og/family/cloud-hop.png"
        assert og["og:image:width"] == "1200"
        assert og["og:image:height"] == "630"
        assert og["og:image:alt"] == "Cloud Hop - family game"
        assert og["twitter:card"] == "summary_large_image"
    # Existing and made-up code give the same head.
    head1 = {k: v for k, v in og1.items() if k.startswith("og:") or k == "twitter:card"}
    head2 = {k: v for k, v in og2.items() if k.startswith("og:") or k == "twitter:card"}
    assert head1 == head2
    # No room code: uses the game's own tagline/description.
    r3 = env["client"].get("/play/family-cloud-hop")
    og3 = _og_tags(r3.get_data(as_text=True))
    assert og3["og:title"] == "Cloud Hop"
    assert og3["og:description"] != "Friends are waiting. Tap to join the game."
    assert og3["og:image"] == "https://games.example.com/og/family/cloud-hop.png"


def test_games_start_page_has_og_tags(env, monkeypatch):
    monkeypatch.setenv("ARCADE_PUBLIC_URL", "https://games.example.com")
    env["app"]._OG_IMAGE_CACHE.clear()
    env["family"].sync()
    r = env["client"].get("/games")
    assert r.status_code == 200
    og = _og_tags(r.get_data(as_text=True))
    assert og["og:title"] == "Family Games"
    assert og["og:description"] == "Play together on Alpaca Arcade."
    assert og["og:image"] == "https://games.example.com/og/family/games.png"
    assert og["og:image:width"] == "1200"
    assert og["og:image:height"] == "630"
    assert og["twitter:card"] == "summary_large_image"
    # Room code in address on start page gives generic invite description.
    r2 = env["client"].get("/games?room=ABC123")
    og2 = _og_tags(r2.get_data(as_text=True))
    assert og2["og:description"] == "Friends are waiting. Tap to join the game."


def test_og_image_is_real_png_and_cached(env, monkeypatch):
    monkeypatch.setenv("ARCADE_PUBLIC_URL", "https://games.example.com")
    env["app"]._OG_IMAGE_CACHE.clear()
    env["family"].sync()
    r = env["client"].get("/og/family/cloud-hop.png")
    assert r.status_code == 200
    assert r.content_type == "image/png"
    assert r.headers["Cache-Control"] == "public, max-age=86400, immutable"
    data = r.data
    # Real PNG, 1200x630.
    import io

    from PIL import Image
    img = Image.open(io.BytesIO(data))
    assert img.format == "PNG"
    assert img.size == (1200, 630)
    # Drawn once: cached bytes are identical object.
    r2 = env["client"].get("/og/family/cloud-hop.png")
    assert r2.data == data
    assert env["app"]._OG_IMAGE_CACHE["cloud-hop"] is data


def test_og_title_with_quotes_and_lt_is_html_safe(env, monkeypatch):
    monkeypatch.setenv("ARCADE_PUBLIC_URL", "https://games.example.com")
    env["app"]._OG_IMAGE_CACHE.clear()
    # Make a game whose title contains quotes and <.
    (env["src"] / "tricky").mkdir()
    (env["src"] / "tricky" / "game.html").write_text(GAME)
    (env["src"] / "tricky" / "meta.json").write_text(
        json.dumps({"title": 'A "Quote" <Game>', "tagline": "Say <hello> & \"bye\"", "emoji": "🎲",
                    "art": {"from": "#111", "to": "#222"}, "version": 1})
    )
    env["family"].sync()
    r = env["client"].get("/play/family-tricky?room=CODE1")
    assert r.status_code == 200
    html = r.get_data(as_text=True)
    og = _og_tags(html)
    import html as html_lib
    assert html_lib.unescape(og["og:title"]) == 'A "Quote" <Game>'
    assert "Friends are waiting" in html_lib.unescape(og["og:description"])
    # The raw dangerous strings must not appear unescaped in the meta tag.
    assert 'content="A "Quote"' not in html
    assert '<meta property="og:title" content="A "Quote" <Game>"' not in html


def test_every_real_family_game_has_og_tags(monkeypatch):
    """Every game in arcade/family_games has all required OG tags via the helper."""
    import io
    import json
    from pathlib import Path

    from PIL import Image

    import arcade.app as arcade_app
    from arcade import family as real_family

    monkeypatch.setenv("ARCADE_PUBLIC_URL", "https://games.example.com")
    source = Path(__file__).resolve().parents[1] / "arcade" / "family_games"
    names = sorted(p.name for p in source.iterdir() if (p / "meta.json").is_file())
    assert names, "no family games found"
    required = {"og:title", "og:description", "og:image", "og:image:width", "og:image:height", "og:image:alt", "twitter:card"}
    for name in names:
        meta = json.loads((source / name / "meta.json").read_text())
        og = arcade_app._family_og(meta, name, "")
        assert required.issubset(og.keys()), name
        assert og["og:image"] == f"https://games.example.com/og/family/{name}.png"
        assert og["twitter:card"] == "summary_large_image"
        assert og["og:image:width"] == "1200"
        assert og["og:image:height"] == "630"
        # With a room code the description is generic and identical.
        og_code = arcade_app._family_og(meta, name, "ROOM1")
        og_fake = arcade_app._family_og(meta, name, "NOPE9")
        assert og_code["og:description"] == "Friends are waiting. Tap to join the game."
        assert og_code["og:description"] == og_fake["og:description"]

    # The picture opens as a real 1200 x 630 PNG for every game.
    arcade_app._OG_IMAGE_CACHE.clear()
    old_src = real_family.SOURCE_DIR
    try:
        real_family.SOURCE_DIR = source
        for name in names:
            data = arcade_app._family_og_image(name)
            assert data is not None, name
            img = Image.open(io.BytesIO(data))
            assert img.format == "PNG"
            assert img.size == (1200, 630), name
    finally:
        real_family.SOURCE_DIR = old_src
        arcade_app._OG_IMAGE_CACHE.clear()


def test_og_image_ignores_spoofed_host_headers(env, monkeypatch):
    """A crafted Host/X-Forwarded-Host must not change og:image."""
    monkeypatch.setenv("ARCADE_PUBLIC_URL", "https://games.example.com")
    env["family"].sync()
    r = env["client"].get(
        "/play/family-cloud-hop?room=ROOM1",
        headers={
            "Host": "evil.example",
            "X-Forwarded-Host": "evil.example",
            "X-Forwarded-Proto": "http",
        },
    )
    assert r.status_code == 200
    og = _og_tags(r.get_data(as_text=True))
    assert og["og:image"] == "https://games.example.com/og/family/cloud-hop.png"
    assert "evil.example" not in og["og:image"]


def test_og_tags_omitted_when_public_url_not_configured(env, monkeypatch):
    """Without a configured public address, no relative og:image is emitted."""
    monkeypatch.delenv("ARCADE_PUBLIC_URL", raising=False)
    env["family"].sync()
    r = env["client"].get("/play/family-cloud-hop?room=ROOM1")
    assert r.status_code == 200
    html = r.get_data(as_text=True)
    assert 'property="og:image"' not in html
    assert 'name="twitter:card"' not in html
    assert 'property="og:title"' not in html


def test_the_arcade_image_has_what_the_share_pictures_need():
    """The tests run where Pillow happens to be installed; the arcade's own image must bring it."""
    dockerfile = (Path(__file__).resolve().parents[1] / "Dockerfile.arcade").read_text(encoding="utf-8")
    installed = next(line for line in dockerfile.splitlines() if line.startswith("RUN pip install"))
    assert "pillow" in installed.lower().split()
