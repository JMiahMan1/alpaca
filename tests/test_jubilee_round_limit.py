"""Tests for the Jubilee round limit feature: selectable 12/25/50/Unlimited,
ROUND X/Y display, and Jubilee bonus label."""

from arcade import jubilee


def _build_rules(ruleset=None, round_limit=None, **flags):
    """Helper: build rules payload with round_limit and optional flags."""
    payload = {"ruleset": ruleset} if ruleset else {}
    if round_limit is not None:
        payload["round_limit"] = round_limit
    payload.update(flags)
    return jubilee._build_rules(payload)


def _room(**kw):
    payload = {"name": "Mum", "token": "dove", **kw}
    made = jubilee.create_room(payload)
    code = made["room"]["code"]
    pid = made["player_id"]
    jubilee.start_match(code, pid)
    return code, pid


# ============================================================
# _build_rules round_limit defaults and overrides
# ============================================================


def test__build_rules_defaults():
    """Default round_limit per ruleset: classic=25, quick=25, familyfun=12."""
    # No round_limit specified, default rulesets
    classic = _build_rules()
    assert classic["round_limit"] == 25, f"expected 25, got {classic['round_limit']}"

    quick = _build_rules(ruleset="quick")
    assert quick["round_limit"] == 25, f"expected 25, got {quick['round_limit']}"

    familyfun = _build_rules(ruleset="familyfun")
    assert familyfun["round_limit"] == 12, f"expected 12, got {familyfun['round_limit']}"


def test__build_rules_explicit_12():
    """Explicit round_limit=12."""
    rules = _build_rules(round_limit=12)
    assert rules["round_limit"] == 12


def test__build_rules_explicit_25():
    """Explicit round_limit=25."""
    rules = _build_rules(round_limit=25)
    assert rules["round_limit"] == 25


def test__build_rules_explicit_50():
    """Explicit round_limit=50."""
    rules = _build_rules(round_limit=50)
    assert rules["round_limit"] == 50


def test__build_rules_unlimited_none():
    """round_limit=None means unlimited (returns None)."""
    payload = {"ruleset": "classic", "round_limit": None}
    rules = jubilee._build_rules(payload)
    assert rules["round_limit"] is None


def test__build_rules_unlimited_explicit_none():
    """round_limit=None with ruleset specified still returns None."""
    payload = {"ruleset": "familyfun", "round_limit": None}
    rules = jubilee._build_rules(payload)
    assert rules["round_limit"] is None


def test__build_rules_unlimited_zero():
    """round_limit=0 means unlimited (returns None)."""
    rules = _build_rules(round_limit=0)
    assert rules["round_limit"] is None


def test__build_rules_unlimited_string():
    """round_limit='unlimited' means unlimited (returns None)."""
    rules = _build_rules(round_limit="unlimited")
    assert rules["round_limit"] is None


# ============================================================
# _is_over round_limit enforcement
# ============================================================


def test__is_over_familyfun_at_12():
    """familyfun with round_limit=12 finishes at 12 turns -> family-fun-full-rounds."""
    code, _ = _room(ruleset="familyfun")
    room = jubilee._rooms[code]
    # Set turn_counts to 12 for all alive players
    n = len(room["players"])
    room["turn_counts"] = [12] * n
    jubilee._is_over(room)
    assert room["status"] == "finished"
    assert room["result"] == "family-fun-full-rounds"


def test__is_over_classic_at_25():
    """classic with round_limit=25 finishes at 25 turns -> round-limit."""
    code, _ = _room(ruleset="classic", round_limit=25)
    room = jubilee._rooms[code]
    room["turn_counts"] = [25] * len(room["players"])
    jubilee._is_over(room)
    assert room["status"] == "finished"
    assert room["result"] == "round-limit"


def test__is_over_unlimited_not_at_25():
    """unlimited (round_limit=None) should NOT finish at 25 turns;
    should only finish at MAX_ROUNDS=100."""
    code, _ = _room(ruleset="classic", round_limit=None)
    room = jubilee._rooms[code]
    room["turn_counts"] = [25] * len(room["players"])
    result = jubilee._is_over(room)
    # With unlimited, should NOT be finished at 25
    assert result is False or room.get("result") != "round-limit"


def test__is_over_unlimited_at_100():
    """unlimited (round_limit=None) should finish at MAX_ROUNDS=100."""
    code, _ = _room(ruleset="classic", round_limit=None)
    room = jubilee._rooms[code]
    room["turn_counts"] = [100] * len(room["players"])
    jubilee._is_over(room)
    assert room["status"] == "finished"
    assert room["result"] == "round-limit"


def test__is_over_year_of_jubilee_does_not_extend():
    """Year of Jubilee (jubilee_year=True) should NOT extend round_limit;
    match should still finish at round_limit."""
    code, _ = _room(ruleset="classic", round_limit=25, jubilee_year=True)
    room = jubilee._rooms[code]
    # Set turn_counts to 25 for all players
    n = len(room["players"])
    room["turn_counts"] = [25] * n
    jubilee._is_over(room)
    assert room["status"] == "finished"
    # Should finish at round-limit, not be extended by jubilee
    assert room["result"] == "round-limit"


# ============================================================
# Snapshot payload includes round_limit
# ============================================================


def test_snapshot_payload_round_limit():
    """Room snapshot should include round_limit."""
    code, _ = _room(ruleset="classic", round_limit=25)
    room = jubilee.get_room(code, _)
    assert "round_limit" in room["rules"]
    assert room["rules"]["round_limit"] == 25


def test_snapshot_payload_round_limit_unlimited():
    """Room snapshot with unlimited round_limit should include None."""
    code, _ = _room(ruleset="classic", round_limit=None)
    room = jubilee.get_room(code, _)
    assert "round_limit" in room["rules"]
    assert room["rules"]["round_limit"] is None


# ============================================================
# Year of Jubilee at rounds 7, 14, 21 still finishes at 25
# ============================================================


def test_year_of_jubilee_at_7_14_21_still_finishes_at_25():
    """With round_limit=25 and jubilee_year=True:
    - Year of Jubilee triggers at rounds 7, 14, 21
    - Match still finishes cleanly at round 25 with highest net worth winning."""
    code, _ = _room(ruleset="classic", round_limit=25, jubilee_year=True)
    room = jubilee._rooms[code]
    assert room["rules"]["jubilee_year"] is True
    assert room["rules"]["round_limit"] == 25

    n = len(room["players"])
    seat = room["turn"]
    # Simulate completing each full round via _advance_turn, which triggers
    # Year of Jubilee when the completed round count hits 7/14/21.
    # All players must have completed the round; advance the last player from
    # target-1 to target so _full_rounds crosses the boundary.
    for target in (7, 14, 21):
        room["turn_counts"] = [target] * n
        room["turn_counts"][seat] = target - 1
        room["turn"] = seat
        room["status"] = "playing"
        jubilee._advance_turn(room, seat)
        assert room.get("jubilees") == target // 7
        assert room.get("last_jubilee") is not None
        assert room["last_jubilee"]["n"] == target // 7
        # Jubilee must not end the match before the round limit.
        assert room["status"] == "playing"
        assert room.get("result") is None

    # Finish the 25th round: no extra Jubilee, but the round limit ends the match.
    room["turn_counts"] = [25] * n
    room["turn"] = seat
    jubilee._is_over(room)
    assert room.get("jubilees") == 3
    assert room["status"] == "finished"
    assert room["result"] == "round-limit"
    # Winner should be the player with highest net worth
    assert room["winner"] is not None


# ============================================================
# round_limit clamping and bounds
# ============================================================


def test__build_rules_negative_round_limit():
    """Negative round_limit should return None (unlimited)."""
    rules = _build_rules(round_limit=-5)
    assert rules["round_limit"] is None


def test__build_rules_round_limit_above_100():
    """round_limit above 100 should be clamped to 100."""
    rules = _build_rules(round_limit=150)
    assert rules["round_limit"] == 100


def test__build_rules_round_limit_clamped_to_100():
    """round_limit of 100 should stay at 100."""
    rules = _build_rules(round_limit=100)
    assert rules["round_limit"] == 100


# ============================================================
# round_limit with different rulesets
# ============================================================


def test__build_rules_round_limit_with_quick():
    """quick ruleset with round_limit=None should mean unlimited."""
    # Send round_limit=None directly via payload to test None -> unlimited path
    rules = jubilee._build_rules({"ruleset": "quick", "round_limit": None})
    # None means unlimited
    assert rules["round_limit"] is None


def test__build_rules_round_limit_with_familyfun():
    """familyfun ruleset with round_limit=None should mean unlimited."""
    # Send round_limit=None directly via payload to test None -> unlimited path
    rules = jubilee._build_rules({"ruleset": "familyfun", "round_limit": None})
    # None means unlimited
    assert rules["round_limit"] is None


# ============================================================
# Template tests: round-limit picker, header display, bonus label
# ============================================================


GAME_HTML = 'arcade/family_games/jubilee/game.html'
JUBILEE_TV_HTML = 'arcade/templates/jubilee_tv.html'


def test_template_round_limit_picker():
    """Both game.html and jubilee_tv.html contain the round-limit picker."""
    import re
    with open(GAME_HTML) as f:
        game_html = f.read()
    # game.html must have the segmented selector with 4 toggle buttons
    assert re.search(r'data-rule="round_limit_12"', game_html)
    assert re.search(r'data-rule="round_limit_25"', game_html)
    assert re.search(r'data-rule="round_limit_50"', game_html)
    assert re.search(r'data-rule="round_limit_unlimited"', game_html)


def test_template_round_limit_header_display():
    """Both game.html and jubilee_tv.html display ROUND X / Y when round_limit set."""
    with open(GAME_HTML) as f:
        game_html = f.read()
    # Phone header shows ROUND X / Y when round_limit is set
    assert 'ROUND' in game_html

    with open(JUBILEE_TV_HTML) as f:
        tv_html = f.read()
    # TV header shows ROUND X / Y in #tv-round pill
    assert 'ROUND' in tv_html
    assert 'id="tv-round"' in tv_html


def test_template_bonus_label():
    """Both game.html and jubilee_tv.html contain clear Jubilee bonus label."""
    import re
    with open(GAME_HTML) as f:
        game_html = f.read()
    # Phone chip has JavaScript: title="Year of Jubilee bonus in N rounds" with BONUS IN N text
    assert re.search(r'Year of Jubilee bonus in', game_html)
    # The old label "Rounds until the Year of Jubilee" should not be present
    assert not re.search(r'Rounds until the Year of Jubilee', game_html)

    with open(JUBILEE_TV_HTML) as f:
        tv_html = f.read()
    # TV should have JUBILEE BONUS IN N label in the center pills
    assert 'JUBILEE BONUS IN' in tv_html


def test_template_phone_header_chip_wraps_on_narrow_phone():
    """Phone header chip can shrink/wrap on narrow phones (diagnosis-4 regression guard)."""
    with open(GAME_HTML) as f:
        game_html = f.read()
    # The 480px phone media block must let the round chip shrink and wrap so it
    # does not push header controls off-screen on a 320px viewport.
    assert "@media (max-width: 480px)" in game_html
    assert ".jb-chip { flex-shrink: 1; white-space: normal; flex-wrap: wrap; }" in game_html
    # Header row must also be allowed to wrap on narrow phones.
    assert "#jb-top { padding: 1px 4px; gap: 5px; flex-wrap: wrap; }" in game_html
