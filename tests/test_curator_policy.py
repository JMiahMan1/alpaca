"""Policy: free-first, the paid guard, Cline Kimi, privacy, and certificates.

These are the hard rules of sections 6.1 and 6.2 of docs/MODEL_CURATOR.md.
"""

from __future__ import annotations

import time
from datetime import UTC

import pytest

from curator.policy import (
    PAID_LAST_RESORTS,
    Constraints,
    FreeEvidence,
    FreeExhaustionCertificate,
    active_approvals,
    bootstrap_scores,
    build_certificate,
    demote_caveated_vision,
    is_denied,
    is_paid_last_resort,
    over_budget,
    paid_disposition,
    route_vision_caveat,
    select,
    store_paid_approval,
)
from curator.store import Store
from tests.curator_fakes import (
    local_route_row,
    probe_states_for,
    route_row,
    seed_route,
)

DS_FREE = "opencode/deepseek-v4.1-flash-free"
KIMI_NIM = "nvidia/moonshotai/kimi-k3.1-pro"
FLINT_FREE = "opencode/flint-40b-free"
PAID_OR_DS = "openrouter/deepseek/deepseek-v4.1-flash-1017"
PAID_CLINE_DS = "cline-pass/cline-pass/deepseek-v4.1-flash-1017"
CLINE_KIMI = "cline-pass/moonshotai/kimi-k3.1-pro"


def fixture_routes() -> list[dict]:
    return [
        route_row(DS_FREE, family="deepseek-v4.1-flash", price_observed_at="2026-12-01T00:00:00+00:00"),
        route_row(KIMI_NIM, family="kimi-k3.1-pro", concurrency_group="account:nvidia"),
        route_row(FLINT_FREE, family="flint"),
        route_row(PAID_OR_DS, free=0, price_in_microusd=20_000, price_out_microusd=200_000,
                  price_observed_at="2026-12-01T00:00:00+00:00", family="deepseek-v4.1-flash"),
        route_row(PAID_CLINE_DS, free=0, price_in_microusd=150_000, price_out_microusd=600_000,
                  price_observed_at="2026-12-01T00:00:00+00:00", family="deepseek-v4.1-flash"),
        route_row(CLINE_KIMI, family="kimi-k3.1-pro"),
        local_route_row(),
    ]


def seed_catalog(store: Store, routes: list[dict]) -> None:
    for route in routes:
        seed_route(
            store,
            str(route["id"]),
            provider_id=str(route["provider_id"]),
            native_id=str(route["native_id"]),
            model_id=str(route["model_id"]),
            free=route["free"],
            privacy_class=route["privacy_class"],
            context_tokens=route["context_tokens"],
        )


def test_free_only_and_privacy_defaults_are_authoritative(tmp_path):
    store = Store(tmp_path / "curator.db")
    routes = fixture_routes()
    seed_catalog(store, routes)
    states = probe_states_for(routes)
    scores = bootstrap_scores(store, routes)
    selection = select(
        store, Constraints(kind="frontend_ui"), routes, states, scores, purpose="agent_job",
        free_routes_for_certificate=[route for route in routes if route["free"]],
    )
    ranked = [candidate.route["native_id"] for candidate in selection.ranked]
    assert ranked, "a local route is always eligible when the engine is up"
    assert all(candidate.tier == "free" for candidate in selection.ranked)
    assert selection.paid_disposition == "not_requested"
    # Private work excludes every hosted route by reason, never silently.
    reasons = {item.native_id: item.reason for item in selection.excluded}
    assert reasons[DS_FREE] == "privacy_ineligible"
    assert reasons[PAID_OR_DS] == "privacy_ineligible"
    store.close()


def test_cline_kimi_is_denied_unconditionally(tmp_path):
    store = Store(tmp_path / "curator.db")
    assert is_denied(CLINE_KIMI, "cline_pass") == "kimi_on_cline_denied"
    assert is_denied("cline-pass/cline-pass/deepseek-v4.1-flash-1017", "cline_pass") is None
    routes = fixture_routes()
    seed_catalog(store, routes)
    states = probe_states_for(routes)
    scores = bootstrap_scores(store, routes)
    selection = select(
        store, Constraints(kind="backend_agentic", privacy="dev"), routes, states, scores,
        purpose="agent_job", free_routes_for_certificate=[route for route in routes if route["free"]],
    )
    denied = [item for item in selection.excluded if item.native_id == CLINE_KIMI]
    assert denied and denied[0].reason == "denied" and denied[0].detail == "kimi_on_cline_denied"
    assert CLINE_KIMI not in [candidate.route["native_id"] for candidate in selection.ranked]
    store.close()


def test_the_two_paid_last_resorts_are_the_only_ones_in_order(tmp_path):
    assert PAID_LAST_RESORTS == (
        ("openrouter", "openrouter/deepseek/deepseek-v4.1-flash-1017"),
        ("cline_pass", "cline-pass/cline-pass/deepseek-v4.1-flash-1017"),
    )
    assert is_paid_last_resort(PAID_OR_DS, "openrouter") == 0
    assert is_paid_last_resort(PAID_CLINE_DS, "cline_pass") == 1
    assert is_paid_last_resort("cline-pass/moonshotai/kimi-k3.1-pro", "cline_pass") is None
    assert is_paid_last_resort("openrouter/deepseek/deepseek-v4-pro", "openrouter") is None


def test_paid_requires_a_complete_certificate_a_failed_free_attempt_and_an_approval(tmp_path):
    store = Store(tmp_path / "curator.db")
    now = time.time()
    constraints = Constraints(kind="backend_agentic", free_only=False, privacy="dev")
    certificate = FreeExhaustionCertificate(
        job_id="job_1",
        kind="backend_agentic",
        entries=[FreeEvidence("r1", DS_FREE, "opencode", classification="quota_exhausted",
                              evidence_at="2026-12-03T00:00:00+00:00")],
        created_at=_iso(now),
    )
    # No failed free attempt yet: a paid model is never the job's first model.
    disposition, detail = paid_disposition(constraints, certificate, failed_free_attempts=0, now_epoch=now)
    assert disposition == "paid_first_forbidden"
    assert "first model" in detail
    # A complete certificate plus a failed free attempt still needs an approval.
    disposition, _ = paid_disposition(
        constraints, certificate, failed_free_attempts=1,
        approvals=[{"id": "a1", "kind": "paid_dispatch", "route_id": "r1", "expires_at": _iso(now + 600)}],
        now_epoch=now, route={"native_id": PAID_OR_DS, "provider_id": "openrouter", "provider": "openrouter", "id": "r1"},
    )
    assert disposition == "allowed"
    # A stale certificate blocks.
    stale = FreeExhaustionCertificate(job_id="job_1", kind="backend_agentic",
                                      entries=certificate.entries, created_at=_iso(now - 7200))
    disposition, detail = paid_disposition(stale and constraints, stale, failed_free_attempts=1, now_epoch=now)
    assert disposition == "paid_approval_required" and "stale" in detail
    store.close()


def test_a_paid_route_outside_the_table_is_never_selected(tmp_path):
    store = Store(tmp_path / "curator.db")
    routes = fixture_routes()
    seed_catalog(store, routes)
    states = probe_states_for(routes)
    scores = bootstrap_scores(store, routes)
    gemini = route_row("google/gemini-4-pro", free=0, price_in_microusd=20_000,
                       price_observed_at="2026-12-01T00:00:00+00:00", family="gemini-4-pro")
    routes.append(gemini)
    seed_catalog(store, [gemini])
    selection = select(
        store, Constraints(kind="frontend_ui", free_only=False, privacy="dev", max_cost_microusd=1_000_000),
        routes, states, scores, purpose="agent_job",
        free_routes_for_certificate=[route for route in routes if route["free"]],
    )
    excluded = {item.native_id: item.reason for item in selection.excluded}
    assert excluded["google/gemini-4-pro"] == "paid_not_approved"
    store.close()


def test_free_routes_are_always_ranked_above_paid(tmp_path):
    store = Store(tmp_path / "curator.db")
    routes = fixture_routes()
    seed_catalog(store, routes)
    states = probe_states_for(routes)
    scores = bootstrap_scores(store, routes)
    now = time.time()
    certificate = FreeExhaustionCertificate(
        job_id="job_1", kind="frontend_ui",
        entries=[FreeEvidence(str(route["id"]), route["native_id"], route["provider_id"],
                              classification="quota_exhausted", evidence_at=_iso(now))
                 for route in routes if route["free"]],
        created_at=_iso(now),
    )
    selection = select(
        store, Constraints(kind="frontend_ui", free_only=False, privacy="dev", max_cost_microusd=1_000_000),
        routes, states, scores, purpose="agent_job", certificate=certificate, failed_free_attempts=2,
        approvals=[{"id": "a1", "kind": "paid_dispatch", "expires_at": _iso(now + 600)}],
        free_routes_for_certificate=[route for route in routes if route["free"]],
    )
    assert selection.paid_disposition == "allowed"
    tiers = [candidate.tier for candidate in selection.ranked]
    assert tiers == sorted(tiers), "free routes always rank above paid routes"
    paid = [candidate for candidate in selection.ranked if candidate.tier == "paid"]
    assert [candidate.route["native_id"] for candidate in paid] == [PAID_OR_DS]
    store.close()


def test_a_paid_request_without_approval_never_jumps_the_queue(tmp_path):
    store = Store(tmp_path / "curator.db")
    routes = fixture_routes()
    seed_catalog(store, routes)
    states = probe_states_for(routes)
    scores = bootstrap_scores(store, routes)
    selection = select(
        store, Constraints(kind="frontend_ui", free_only=False, privacy="dev", max_cost_microusd=1_000_000,
                           requested_native_id=PAID_OR_DS),
        routes, states, scores, purpose="agent_job",
        free_routes_for_certificate=[route for route in routes if route["free"]],
    )
    assert selection.paid_disposition == "paid_first_forbidden"
    assert PAID_OR_DS not in [candidate.route["native_id"] for candidate in selection.ranked]
    excluded = {item.native_id: item.reason for item in selection.excluded}
    assert excluded[PAID_OR_DS] == "paid_not_approved"
    store.close()


def test_insufficient_and_unknown_context_exclude_a_route(tmp_path):
    store = Store(tmp_path / "curator.db")
    small = route_row("opencode/small-free", context_tokens=8192, family="small")
    unknown = route_row("opencode/mystery-free", context_tokens=None, context_provenance="unknown", family="mystery")
    routes = [small, unknown, local_route_row()]
    seed_catalog(store, routes)
    states = probe_states_for(routes)
    scores = bootstrap_scores(store, routes)
    selection = select(
        store, Constraints(kind="long_context", min_context=32768, privacy="dev"), routes, states, scores,
        purpose="agent_job", free_routes_for_certificate=[route for route in routes if route["free"]],
    )
    reasons = {item.native_id: item.reason for item in selection.excluded}
    assert reasons["opencode/small-free"] == "insufficient_context"
    assert reasons["opencode/mystery-free"] == "insufficient_context"  # unknown is never unlimited
    store.close()


def test_vision_requires_a_vision_route_and_privacy_keeps_it_local(tmp_path):
    store = Store(tmp_path / "curator.db")
    text_only = route_row("opencode/flint-40b-free", family="flint")
    vision = route_row("opencode/nemotron-3.5-super-vl-free", vision=1, family="nemotron-3.5-super-vl")
    routes = [text_only, vision]
    seed_catalog(store, routes)
    states = probe_states_for(routes)
    scores = bootstrap_scores(store, routes)
    selection = select(
        store, Constraints(kind="vision_research", privacy="dev", needs_vision=True), routes, states, scores,
        purpose="agent_job", free_routes_for_certificate=routes,
    )
    ranked = [candidate.route["native_id"] for candidate in selection.ranked]
    assert ranked == ["opencode/nemotron-3.5-super-vl-free"]
    private = select(
        store, Constraints(kind="vision_research", privacy="private", needs_vision=True), routes, states, scores,
        purpose="agent_job", free_routes_for_certificate=routes,
    )
    assert private.ranked == []
    assert private.paid_disposition == "not_requested"
    store.close()


def test_a_tool_incompatible_route_is_chat_eligible_but_never_job_eligible(tmp_path):
    store = Store(tmp_path / "curator.db")
    routes = [route_row("cloudflare-workers-ai/@cf/qwen/qwen3.8-27b", family="qwen3.8-27b")]
    seed_catalog(store, routes)
    states = probe_states_for(routes, text_state="ok", tool_state="tool_incompatible")
    scores = bootstrap_scores(store, routes)
    job = select(
        store, Constraints(kind="backend_agentic", privacy="dev"), routes, states, scores,
        purpose="agent_job", free_routes_for_certificate=routes,
    )
    assert job.ranked == []
    assert job.excluded[0].reason == "tool_incompatible"
    chat = select(
        store, Constraints(kind="backend_agentic", privacy="dev"), routes, states, scores,
        purpose="chat", free_routes_for_certificate=routes,
    )
    assert [candidate.route["native_id"] for candidate in chat.ranked] == ["cloudflare-workers-ai/@cf/qwen/qwen3.8-27b"]
    store.close()


def test_unhealthy_free_routes_are_excluded_with_their_state(tmp_path):
    store = Store(tmp_path / "curator.db")
    limited = route_row("orcarouter/z-ai/glm-5.3-flash-free", family="glm-5.3-flash")
    healthy = route_row(DS_FREE, family="deepseek-v4.1-flash")
    routes = [limited, healthy]
    seed_catalog(store, routes)
    states = probe_states_for([healthy, limited])
    limited_state = states[str(limited["id"])]
    limited_state.text_state = limited_state.tool_state = "capacity_limited"
    scores = bootstrap_scores(store, routes)
    selection = select(
        store, Constraints(kind="frontend_ui", privacy="dev"), routes, states, scores,
        purpose="agent_job", free_routes_for_certificate=routes,
    )
    ranked = [candidate.route["native_id"] for candidate in selection.ranked]
    assert ranked == [DS_FREE]
    reasons = {item.native_id: item.reason for item in selection.excluded}
    assert reasons["orcarouter/z-ai/glm-5.3-flash-free"] == "not_healthy"
    store.close()


def test_unknown_price_blocks_a_paid_route_at_a_zero_ceiling():
    route = route_row("openrouter/deepseek/deepseek-v4-flash", free=0, price_in_microusd=None)
    assert over_budget(route, 0)
    free = route_row("opencode/flint-40b-free", free=1, price_in_microusd=None)
    assert not over_budget(free, 0)
    priced = route_row(PAID_OR_DS, free=0, price_in_microusd=20_000)
    assert not over_budget(priced, 20_000)
    assert over_budget(priced, 10_000)


def test_kind_auto_without_task_text_is_an_error(tmp_path):
    store = Store(tmp_path / "curator.db")
    routes = fixture_routes()
    seed_catalog(store, routes)
    states = probe_states_for(routes)
    scores = bootstrap_scores(store, routes)
    with pytest.raises(ValueError):
        select(store, Constraints(kind="auto"), routes, states, scores)
    store.close()


def test_a_certificate_lists_every_eligible_free_route_with_evidence(tmp_path):
    store = Store(tmp_path / "curator.db")
    routes = fixture_routes()
    seed_catalog(store, routes)
    free = [route for route in routes if route["free"]]
    states = probe_states_for(free)
    certificate = build_certificate(store, "job_9", "frontend_ui", free, states,
                                   attempt_evidence={"route_1": "quota_exhausted"})
    assert len(certificate.entries) == len(free)
    assert certificate.complete
    assert certificate.as_dict()["complete"] is True
    unknown = FreeExhaustionCertificate(job_id="j", kind="k",
                                        entries=[FreeEvidence("r", "n", "p", classification="unknown")])
    assert not unknown.complete  # no current evidence is not a terminal outcome
    store.close()


def test_an_approval_is_bound_to_job_route_cost_and_expiry(tmp_path):
    store = Store(tmp_path / "curator.db")
    store.execute(
        "INSERT INTO jobs (id, worktree, state, created_at, updated_at) VALUES ('job_1', '/w', 'queued', 't', 't')"
    )
    now = time.time()
    store_paid_approval(store, "job_1", "route_paid", max_cost_microusd=100_000, expires_at=_iso(now + 60))
    approval = active_approvals(store, "job_1")[0]
    assert approval["kind"] == "paid_dispatch" and approval["used_at"] is None
    constraints = Constraints(kind="backend_agentic", free_only=False, privacy="dev")
    certificate = FreeExhaustionCertificate(
        job_id="job_1", kind="backend_agentic",
        entries=[FreeEvidence("r", DS_FREE, "opencode", classification="quota_exhausted", evidence_at=_iso(now))],
        created_at=_iso(now),
    )
    route = route_row(PAID_OR_DS, free=0)
    route["id"] = "route_paid"
    disposition, _ = paid_disposition(
        constraints, certificate, failed_free_attempts=1,
        approvals=active_approvals(store, "job_1"), now_epoch=now, route=route,
    )
    assert disposition == "allowed"
    # The same approval cannot be reused for another job or route.
    store.execute(
        "INSERT INTO jobs (id, worktree, state, created_at, updated_at) VALUES ('job_2', '/w', 'queued', 't', 't')"
    )
    assert active_approvals(store, "job_2") == []
    store.close()


def test_hosted_nvidia_and_orcarouter_vision_routes_demote_behind_clean_routes(tmp_path):
    store = Store(tmp_path / "curator.db")
    nim_vl = route_row("nvidia/nvidia/nemotron-super-vl", vision=1, family="nemotron-super-vl")
    orca_vl = route_row("orcarouter/qwen/qwen-vl-free", vision=1, family="qwen-vl")
    clean_vl = route_row("opencode/nemotron-super-vl-free", vision=1, family="nemotron-super-vl")
    local_vl = local_route_row(native_id="alpaca-local/qwen-vl", vision=1, family="qwen-vl")
    routes = [nim_vl, orca_vl, clean_vl, local_vl]
    seed_catalog(store, routes)
    states = probe_states_for(routes)
    scores = bootstrap_scores(store, routes)

    selection = select(
        store,
        Constraints(kind="vision_research", needs_vision=True, privacy="dev"),
        routes,
        states,
        scores,
    )
    ranked_ids = [c.route["native_id"] for c in selection.ranked]
    clean_positions = [ranked_ids.index(clean_vl["native_id"]), ranked_ids.index(local_vl["native_id"])]
    caveated_positions = [ranked_ids.index(nim_vl["native_id"]), ranked_ids.index(orca_vl["native_id"])]
    assert max(clean_positions) < min(caveated_positions)
    for c in selection.ranked:
        if c.route["provider_id"] in ("nvidia", "orcarouter"):
            assert any("provider graphics/image caveat:" in r for r in c.reasons)
        else:
            assert not any("provider graphics/image caveat:" in r for r in c.reasons)
    assert any("nvidia caveat" in note and "demoted behind clean vision routes" in note for note in selection.reasons)
    assert any("orcarouter caveat" in note and "demoted behind clean vision routes" in note for note in selection.reasons)
    store.close()


def test_caveated_vision_route_stays_eligible_as_fallback_with_caveat_note(tmp_path):
    store = Store(tmp_path / "curator.db")
    nim_vl = route_row("nvidia/nvidia/nemotron-super-vl", vision=1, family="nemotron-super-vl")
    orca_vl = route_row("orcarouter/qwen/qwen-vl-free", vision=1, family="qwen-vl")
    routes = [nim_vl, orca_vl]
    seed_catalog(store, routes)
    states = probe_states_for(routes)
    scores = bootstrap_scores(store, routes)

    selection = select(
        store,
        Constraints(kind="vision_research", needs_vision=True, privacy="dev"),
        routes,
        states,
        scores,
    )
    ranked_ids = [c.route["native_id"] for c in selection.ranked]
    assert set(ranked_ids) == {nim_vl["native_id"], orca_vl["native_id"]}
    assert any("kept as fallback with caveat" in note for note in selection.reasons)
    assert not any("demoted behind clean vision routes" in note for note in selection.reasons)
    store.close()


def test_local_gpu_vision_route_is_never_caveated():
    local_gpu = local_route_row(native_id="alpaca-local/nvidia-nemotron-vl", vision=1)
    assert route_vision_caveat(local_gpu) is None
    # Even if a local route somehow carried provider_id="nvidia", privacy_class="local" exempts it.
    local_override = {**local_gpu, "provider_id": "nvidia"}
    assert route_vision_caveat(local_override) is None


def test_non_vision_tasks_are_unaffected_by_vision_caveats(tmp_path):
    store = Store(tmp_path / "curator.db")
    nim_route = route_row(KIMI_NIM, vision=1, family="kimi-k3.1-pro")
    orca_route = route_row("orcarouter/z-ai/glm-free", vision=1, family="glm")
    routes = [nim_route, orca_route, route_row(DS_FREE, family="deepseek-v4.1-flash")]
    seed_catalog(store, routes)
    states = probe_states_for(routes)
    scores = bootstrap_scores(store, routes)

    selection = select(
        store,
        Constraints(kind="frontend_ui", needs_vision=False, privacy="dev"),
        routes,
        states,
        scores,
    )
    reordered, notes = demote_caveated_vision(
        selection.ranked,
        Constraints(kind="frontend_ui", needs_vision=False, privacy="dev"),
    )
    assert [c.route["id"] for c in reordered] == [c.route["id"] for c in selection.ranked]
    assert notes == []
    assert not any("caveat" in note for note in selection.reasons)
    store.close()


def _iso(epoch: float) -> str:
    from datetime import datetime

    return datetime.fromtimestamp(epoch, tz=UTC).isoformat(timespec="seconds")


def test_a_withdrawn_route_is_not_selected(tmp_path):
    store = Store(tmp_path / "curator.db")
    withdrawn = route_row("openrouter/cohere/north-mini-code:free", family="north-mini-code")
    healthy = route_row(DS_FREE, family="deepseek-v4.1-flash")
    routes = [withdrawn, healthy]
    seed_catalog(store, routes)
    states = probe_states_for([healthy, withdrawn])
    withdrawn_state = states[str(withdrawn["id"])]
    withdrawn_state.text_state = "unavailable"
    withdrawn_state.tool_state = "unavailable"
    scores = bootstrap_scores(store, routes)
    selection = select(
        store, Constraints(kind="frontend_ui", privacy="dev"), routes, states, scores,
        purpose="agent_job", free_routes_for_certificate=routes,
    )
    ranked = [candidate.route["native_id"] for candidate in selection.ranked]
    assert ranked == [DS_FREE]
    reasons = {item.native_id: item.reason for item in selection.excluded}
    assert reasons[withdrawn["native_id"]] == "not_healthy"
    store.close()


def test_private_privacy_selects_alpaca_local_route_and_rejects_hosted(tmp_path):
    store = Store(tmp_path / "curator.db")
    qwen4 = local_route_row(
        native_id="alpaca-local/Qwen4-35B-A3B-UD-Q4_K_XL",
        context_tokens=65536,
        family="qwen4-35b-a3b-ud-q4_k_xl",
    )
    routes = [qwen4, route_row(DS_FREE, family="deepseek-v4.1-flash"), route_row(KIMI_NIM, family="kimi-k3.1-pro")]
    seed_catalog(store, routes)
    states = probe_states_for(routes)
    scores = bootstrap_scores(store, routes)
    selection = select(
        store, Constraints(kind="frontend_ui", privacy="private"), routes, states, scores,
        purpose="agent_job", free_routes_for_certificate=[qwen4],
    )
    ranked = [candidate.route["native_id"] for candidate in selection.ranked]
    assert ranked == ["alpaca-local/Qwen4-35B-A3B-UD-Q4_K_XL"]
    reasons = {item.native_id: item.reason for item in selection.excluded}
    assert reasons[DS_FREE] == "privacy_ineligible"
    assert reasons[KIMI_NIM] == "privacy_ineligible"
    assert selection.paid_disposition == "not_requested"
    store.close()


def test_private_privacy_with_min_context_uses_real_per_model_ctx(tmp_path):
    store = Store(tmp_path / "curator.db")
    qwen4 = local_route_row(
        native_id="alpaca-local/Qwen4-35B-A3B-UD-Q4_K_XL",
        context_tokens=65536,
        family="qwen4-35b-a3b-ud-q4_k_xl",
    )
    routes = [qwen4]
    seed_catalog(store, routes)
    states = probe_states_for(routes)
    scores = bootstrap_scores(store, routes)
    selection = select(
        store,
        Constraints(kind="long_context", min_context=65536, privacy="private"),
        routes, states, scores,
        purpose="agent_job", free_routes_for_certificate=[qwen4],
    )
    assert [c.route["native_id"] for c in selection.ranked] == ["alpaca-local/Qwen4-35B-A3B-UD-Q4_K_XL"]
    store.close()
