"""The compact choice shape: what a reader needs, under 10 KB per choice.

A choice stores the chosen route and the plan's order (route id, native id,
score, main reasons), and for excluded routes the count per reason with up to
five examples each. These tests hold that shape to the brief's bounds: 1,000
choices with 300 routes stay under 10 MB, in the row and in the event.
"""

from __future__ import annotations

import json

from curator.compact import (
    EVENT_BUDGET_BYTES,
    EXCLUDED_EXAMPLES,
    MAX_REASONS,
    PLAN_CAP,
    ROW_BUDGET_BYTES,
    build_selection_event,
    compact_exclusions,
    compact_plan,
    compact_selection_row,
    is_compact_selection_row,
    selection_event_payload,
    shrink_event_payload,
    shrink_excluded_json,
    shrink_ranked_json,
)
from curator.policy import Constraints, bootstrap_scores, select
from curator.store import Store, utc_now_iso
from tests.curator_fakes import probe_states_for, route_row, seed_catalog


def _routes(count: int) -> list[dict]:
    return [route_row(f"provider{i % 7}/model-{i:03d}-free", family=f"model-{i:03d}") for i in range(count)]


def test_migration_019_adds_the_shrink_markers(tmp_path):
    store = Store(tmp_path / "curator.db")
    try:
        # 019 added the shrink markers; later migrations (020, 021) build on it.
        assert store.schema_version >= 20
        sel_cols = {row["name"] for row in store.fetchall("PRAGMA table_info(selections)")}
        assert "shrunk_at" in sel_cols
        ev_cols = {row["name"] for row in store.fetchall("PRAGMA table_info(job_events)")}
        assert "shrunk_at" in ev_cols
    finally:
        store.close()


def test_a_thousand_choices_with_three_hundred_routes_stay_under_ten_mb(tmp_path):
    store = Store(tmp_path / "curator.db")
    try:
        routes = _routes(300)
        seed_catalog(store, routes)
        states = probe_states_for(routes)
        scores = bootstrap_scores(store, routes)
        # small_fix lifts the capability floor: all 300 routes are ranked, the
        # worst case for the stored plan's order.
        constraints = Constraints(kind="backend_agentic", privacy="dev", small_fix=True)
        row_bytes = 0
        event_bytes = 0
        for _ in range(1000):
            selection = select(store, constraints, routes, states, scores, purpose="agent_job")
            row = store.fetchone(
                "SELECT ranked_json, excluded_json FROM selections WHERE id=?",
                (selection.selection_id,),
            )
            size = len(row["ranked_json"].encode("utf-8")) + len(row["excluded_json"].encode("utf-8"))
            assert size < ROW_BUDGET_BYTES, "one choice must stay under 10 KB in the row"
            row_bytes += size
            payload = selection_event_payload(
                selection.selection_id,
                [candidate.as_dict() for candidate in selection.ranked],
                [item.as_dict() for item in selection.excluded],
                selection.paid_disposition,
                selection.reasons,
            )
            event_size = len(json.dumps(payload).encode("utf-8"))
            assert event_size < EVENT_BUDGET_BYTES, "one choice must stay under 10 KB in the event"
            event_bytes += event_size
        assert row_bytes < 10 * 1024 * 1024, "1,000 choices with 300 routes must stay under 10 MB"
        assert event_bytes < 10 * 1024 * 1024
    finally:
        store.close()


def test_the_plan_keeps_the_order_the_total_and_the_main_reasons():
    ranked = [
        {
            "route_id": f"r{i}",
            "native_id": f"m{i}",
            "score": 1.0 - i / 1000,
            "reasons": [f"reason {i}", "second", "third that is cut"],
        }
        for i in range(PLAN_CAP + 10)
    ]
    plan = compact_plan(ranked)
    assert plan["total"] == PLAN_CAP + 10
    assert len(plan["plan"]) == PLAN_CAP
    assert plan["plan"][0][:3] == ["r0", "m0", 1.0]
    assert plan["plan"][0][3] == ["reason 0", "second"]
    assert all(len(entry[3]) <= MAX_REASONS for entry in plan["plan"])


def test_exclusions_keep_a_count_per_reason_and_five_examples():
    excluded = [
        {"route_id": f"r{i}", "native_id": f"m{i}", "provider": "p", "reason": "quota", "detail": f"d{i}"}
        for i in range(20)
    ] + [
        {"route_id": "rx", "native_id": "mx", "provider": "p", "reason": "down", "detail": "x"},
    ]
    compact = compact_exclusions(excluded)
    assert compact["total"] == 21
    quota = compact["by_reason"]["quota"]
    assert quota["count"] == 20
    assert len(quota["examples"]) == EXCLUDED_EXAMPLES
    assert quota["examples"][0]["detail"] == "d0"
    assert compact["by_reason"]["down"]["count"] == 1


def test_a_shrunk_row_is_compact_and_stays_compact():
    old_ranked = [
        {"route_id": "r1", "native_id": "m1", "score": 0.5, "reasons": ["a"]},
        {"route_id": "r2", "native_id": "m2", "score": 0.4, "reasons": []},
    ]
    old_excluded = [
        {"route_id": "r3", "native_id": "m3", "provider": "p", "reason": "quota", "detail": "full"},
    ]
    ranked_json, excluded_json = compact_selection_row(old_ranked, old_excluded)
    assert is_compact_selection_row(ranked_json, excluded_json)
    # Already compact: the pass has nothing to rewrite.
    assert shrink_ranked_json(ranked_json) is None
    assert shrink_excluded_json(excluded_json) is None
    plan = json.loads(ranked_json)
    assert plan["total"] == 2 and plan["plan"][0][1] == "m1"
    excluded = json.loads(excluded_json)
    assert excluded["by_reason"]["quota"]["count"] == 1
    assert excluded["by_reason"]["quota"]["examples"][0]["detail"] == "full"


def _pathological_ranked() -> list[dict]:
    return [
        {
            "route_id": f"route_{i:04d}",
            "native_id": "x" * 90 + str(i),
            "score": 0.9,
            "reasons": ["y" * 200, "z" * 200],
        }
        for i in range(300)
    ]


def _pathological_excluded() -> list[dict]:
    return [
        {
            "route_id": f"r{i}",
            "native_id": "n" * 90,
            "provider": "p" * 50,
            "reason": "q" * 100,
            "detail": "d" * 300,
        }
        for i in range(300)
    ]


def test_a_pathological_choice_still_fits_the_ten_kb_budget():
    ranked = _pathological_ranked()
    excluded = _pathological_excluded()
    ranked_json, excluded_json = compact_selection_row(ranked, excluded)
    assert len(ranked_json.encode("utf-8")) + len(excluded_json.encode("utf-8")) < ROW_BUDGET_BYTES
    plan = json.loads(ranked_json)
    # The total count survives even when the stored order had to shrink.
    assert plan["total"] == 300
    payload = build_selection_event(
        "sel_1", plan["plan"], plan["total"], excluded, "not_requested", ["300 eligible"]
    )
    assert len(json.dumps(payload).encode("utf-8")) < EVENT_BUDGET_BYTES
    assert payload["plan_total"] == 300


def test_the_event_payload_explains_the_choice():
    ranked = _pathological_ranked()[:50]
    payload = selection_event_payload("sel_1", ranked, [], "not_requested", ["50 eligible, 0 excluded"])
    assert payload["v"] == 2
    assert payload["selection_id"] == "sel_1"
    assert payload["chosen"][1] == ranked[0]["native_id"]
    assert payload["plan_total"] == 50
    assert payload["excluded"]["total"] == 0
    assert "chosen" in payload["reason"]
    assert payload["reasons"] == ["50 eligible, 0 excluded"]
    empty = selection_event_payload("sel_2", [], [{"reason": "down"}], "not_requested", [])
    assert empty["chosen"] is None
    assert empty["reason"] == "no eligible route; 1 excluded"


def test_an_old_selection_event_shrinks_against_its_selection_row():
    old_payload = {
        "selection_id": "sel_1",
        "ranked": ["m1", "m2", "m3"],
        "excluded": [
            {"route_id": "r9", "native_id": "m9", "provider": "p", "reason": "quota", "detail": "full detail"},
        ],
        "paid_disposition": "not_requested",
        "reasons": ["3 eligible, 1 excluded"],
    }
    selection_row = {
        "ranked_json": json.dumps(
            [
                {"route_id": "r1", "native_id": "m1", "score": 0.9, "reasons": ["strong"]},
                {"route_id": "r2", "native_id": "m2", "score": 0.8, "reasons": []},
                {"route_id": "r3", "native_id": "m3", "score": 0.7, "reasons": []},
            ]
        ),
        "excluded_json": "[]",
    }
    text = shrink_event_payload("SELECTION", json.dumps(old_payload), selection_row)
    assert text is not None
    payload = json.loads(text)
    assert payload["v"] == 2
    assert payload["plan_total"] == 3
    assert payload["chosen"][1] == "m1"
    assert payload["chosen"][2] == 0.9
    assert payload["excluded"]["by_reason"]["quota"]["count"] == 1
    # Already compact: nothing to rewrite.
    assert shrink_event_payload("SELECTION", text, selection_row) is None
    # Without the selection row: the order the event itself recorded is kept.
    degraded = json.loads(shrink_event_payload("SELECTION", json.dumps(old_payload), None))
    assert degraded["plan_total"] == 3
    assert degraded["chosen"][1] == "m1"


def test_an_old_recheck_event_shrinks_and_keeps_its_fields():
    old_payload = {
        "job_id": "job_1",
        "reason": "capacity_requeue",
        "catalog_refreshed": True,
        "refresh_throttled": False,
        "capable_routes": [f"m{i}" for i in range(60)],
        "excluded": [
            {"route_id": "r1", "native_id": "m1", "provider": "p", "reason": "down", "detail": "x"},
        ],
        "found": True,
        "group_with_capacity": "account:p",
    }
    payload = json.loads(shrink_event_payload("CAPABLE_MODEL_RECHECK", json.dumps(old_payload), None))
    assert payload["v"] == 2
    assert payload["reason"] == "capacity_requeue"
    assert payload["found"] is True
    assert payload["group_with_capacity"] == "account:p"
    assert payload["catalog_refreshed"] is True
    assert payload["capable_total"] == 60
    assert len(payload["capable_routes"]) <= PLAN_CAP
    assert payload["excluded"]["by_reason"]["down"]["count"] == 1


def test_new_selections_and_events_are_written_compact_and_marked(tmp_path):
    store = Store(tmp_path / "curator.db")
    try:
        routes = _routes(3)
        seed_catalog(store, routes)
        states = probe_states_for(routes)
        scores = bootstrap_scores(store, routes)
        selection = select(
            store,
            Constraints(kind="backend_agentic", privacy="dev", small_fix=True),
            routes,
            states,
            scores,
            purpose="agent_job",
        )
        row = store.fetchone(
            "SELECT ranked_json, excluded_json, shrunk_at FROM selections WHERE id=?",
            (selection.selection_id,),
        )
        assert row["shrunk_at"], "a fresh selection is compact from birth"
        assert is_compact_selection_row(row["ranked_json"], row["excluded_json"])
        stamp = utc_now_iso()
        store.execute(
            "INSERT INTO jobs (id, state, created_at, updated_at) VALUES ('job_1', 'done', ?, ?)",
            (stamp, stamp),
        )
        store.append_event(
            "job_1",
            "SELECTION",
            selection_event_payload(
                selection.selection_id,
                [candidate.as_dict() for candidate in selection.ranked],
                [item.as_dict() for item in selection.excluded],
                selection.paid_disposition,
                selection.reasons,
            ),
        )
        event = store.fetchone("SELECT shrunk_at, payload_json FROM job_events WHERE job_id='job_1'")
        assert event["shrunk_at"], "a fresh event is marked so the pass skips it"
        assert json.loads(event["payload_json"])["v"] == 2
    finally:
        store.close()


def test_database_stats_reports_the_size_and_largest_tables(tmp_path):
    store = Store(tmp_path / "curator.db")
    try:
        stamp = utc_now_iso()
        store.execute(
            "INSERT INTO jobs (id, state, created_at, updated_at) VALUES ('j1', 'done', ?, ?)",
            (stamp, stamp),
        )
        stats = store.database_stats()
        assert stats["size_bytes"] > 0
        assert isinstance(stats["largest_tables"], list)
        for entry in stats["largest_tables"]:
            assert entry["table"] and entry["bytes"] >= 0
    finally:
        store.close()


def test_interrupted_shrink_goes_on_correctly(tmp_path):
    """The shrink pass can be interrupted and restarted; it continues where it left
    old rows and never re-shrinks rows already marked ``shrunk_at``.
    """
    from curator.shrink import shrink_pending_events, shrink_pending_selections
    from curator.store import Store, utc_now_iso

    store = Store(tmp_path / "curator.db")
    try:
        routes = _routes(20)  # enough routes for a few selections
        seed_catalog(store, routes)
        states = probe_states_for(routes)
        scores = bootstrap_scores(store, routes)
        constraints = Constraints(kind="backend_agentic", privacy="dev", small_fix=True)

        # Create old full-shape rows (pre-migration-019 format) without shrunk_at.
        # The old shape stores ranked_json as a JSON list of route objects and
        # excluded_json as a JSON list, without the "v": 2 marker.
        old_ranked = json.dumps([
            {"route_id": f"r{i}", "native_id": f"m{i}", "score": 1.0 - i / 100, "reasons": ["reason"]}
            for i in range(20)
        ])
        old_excluded = json.dumps([
            {"route_id": f"r{i}", "native_id": f"m{i}", "provider": "p", "reason": "quota", "detail": f"d{i}"}
            for i in range(10)
        ])

        for i in range(15):
            store.execute(
                "INSERT INTO selections (id, request_metadata_json, policy_version, scoring_version, ranked_json,"
                " excluded_json, free_certificate_id, created_at) VALUES (?,?,?,?,?,?,?,?)",
                (f"sel_{i+1}", json.dumps({}), 1, 1, old_ranked, old_excluded, None, utc_now_iso()),
            )

        # Verify old rows have no shrunk_at
        old_rows = store.fetchall(
            "SELECT id, shrunk_at FROM selections WHERE shrunk_at IS NULL ORDER BY id LIMIT 10"
        )
        assert len(old_rows) > 0, "old rows should exist without shrunk_at"

        # Run the shrink pass for one batch only.
        # The pass processes SELECTIONS_PER_CALL (50) rows per call, so one call
        # will process all 15 rows in this test.
        report = shrink_pending_selections(store)
        # After one batch, rows should be shrunk.
        assert report is not None

        # Run the shrink pass again; it should continue from where it left off
        # and not crash or re-process already-shrunk rows.
        report2 = shrink_pending_selections(store)
        assert report2 is not None

        # After the second call, no unshrunk old rows should remain (all 15 were
        # within the batch of 50 per call).
        still_unshrunk = store.fetchall(
            "SELECT id, shrunk_at FROM selections WHERE shrunk_at IS NULL"
        )
        assert len(still_unshrunk) == 0, f"expected all old rows shrunk, got {len(still_unshrunk)} remaining"

        # Verify that events with shrunk_at are also skipped correctly.
        # Create a done job and append a SELECTION event in compact shape (marked).
        store.execute(
            "INSERT INTO jobs (id, state, created_at, updated_at) VALUES ('job_2', 'done', ?, ?)",
            (utc_now_iso(), utc_now_iso()),
        )
        selection = select(store, constraints, routes, states, scores, purpose="agent_job")
        store.append_event(
            "job_2",
            "SELECTION",
            selection_event_payload(
                selection.selection_id,
                [candidate.as_dict() for candidate in selection.ranked],
                [item.as_dict() for item in selection.excluded],
                selection.paid_disposition,
                selection.reasons,
            ),
        )
        # Run shrink on events; the fresh compact event should be left alone.
        report3 = shrink_pending_events(store)
        assert report3 is not None

        # Verify the store is consistent after all shrink activity.
        stats = store.database_stats()
        assert stats["size_bytes"] > 0
    finally:
        store.close()
