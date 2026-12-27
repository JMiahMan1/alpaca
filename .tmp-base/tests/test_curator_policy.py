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


# ------------------------------------------------------------ capability floor

def test_capability_floor_excludes_weak_models_for_backend_agentic(tmp_path):
    """Weak/small models are excluded for backend_agentic unless small_fix is set."""
    store = Store(tmp_path / "curator.db")
    # Strong model
    strong = route_row("opencode/deepseek-v4.1-flash-free", family="deepseek-v4.1-flash")
    # Weak model (9b)
    weak = route_row("opencode/qwen3.5-9b-free", family="qwen3.5-9b")
    # Another weak model (mini)
    mini = route_row("google/gemma-2-2b-free", family="gemma-2-2b")
    routes = [strong, weak, mini]
    seed_catalog(store, routes)
    states = probe_states_for(routes)
    scores = bootstrap_scores(store, routes)

    # Without small_fix, weak models should be excluded
    selection = select(
        store, Constraints(kind="backend_agentic", privacy="dev"), routes, states, scores,
        purpose="agent_job", free_routes_for_certificate=routes,
    )
    ranked_native = [c.route["native_id"] for c in selection.ranked]
    assert ranked_native == ["opencode/deepseek-v4.1-flash-free"]
    # Check weak models were excluded with below_capability_floor
    excluded_reasons = {item.native_id: item.reason for item in selection.excluded}
    assert excluded_reasons["opencode/qwen3.5-9b-free"] == "below_capability_floor"
    assert excluded_reasons["google/gemma-2-2b-free"] == "below_capability_floor"
    store.close()


def test_capability_floor_allows_weak_models_with_small_fix(tmp_path):
    """small_fix=True allows weak/small models for backend_agentic."""
    store = Store(tmp_path / "curator.db")
    strong = route_row("opencode/deepseek-v4.1-flash-free", family="deepseek-v4.1-flash")
    weak = route_row("opencode/qwen3.5-9b-free", family="qwen3.5-9b")
    routes = [strong, weak]
    seed_catalog(store, routes)
    states = probe_states_for(routes)
    scores = bootstrap_scores(store, routes)

    # With small_fix, weak models should be allowed
    selection = select(
        store, Constraints(kind="backend_agentic", privacy="dev", small_fix=True), routes, states, scores,
        purpose="agent_job", free_routes_for_certificate=routes,
    )
    ranked_native = [c.route["native_id"] for c in selection.ranked]
    assert "opencode/qwen3.5-9b-free" in ranked_native
    assert "opencode/deepseek-v4.1-flash-free" in ranked_native
    store.close()


def test_capability_floor_allows_requested_model_first_but_fallbacks_respect_floor(tmp_path):
    """Explicitly requested model is placed first, but fallback routes must still meet capability floor."""
    store = Store(tmp_path / "curator.db")
    strong = route_row("opencode/deepseek-v4.1-flash-free", family="deepseek-v4.1-flash")
    weak = route_row("opencode/qwen3.5-9b-free", family="qwen3.5-9b")
    routes = [strong, weak]
    seed_catalog(store, routes)
    states = probe_states_for(routes)
    scores = bootstrap_scores(store, routes)

    # Explicitly requesting the weak model should allow it as first choice
    selection = select(
        store,
        Constraints(kind="backend_agentic", privacy="dev", requested_native_id="opencode/qwen3.5-9b-free"),
        routes, states, scores,
        purpose="agent_job", free_routes_for_certificate=routes,
    )
    ranked_native = [c.route["native_id"] for c in selection.ranked]
    # Requested model should be first
    assert ranked_native[0] == "opencode/qwen3.5-9b-free"
    # Fallback (strong model) should still be available (meets floor)
    assert "opencode/deepseek-v4.1-flash-free" in ranked_native
    # Weak model should not be excluded since it was explicitly requested
    excluded_reasons = {item.native_id: item.reason for item in selection.excluded}
    assert "opencode/qwen3.5-9b-free" not in excluded_reasons
    store.close()


def test_capability_floor_fallback_routes_still_filtered_when_requested_weak_fails(tmp_path):
    """When a weak model is explicitly requested and fails, fallback to another weak model is blocked."""
    store = Store(tmp_path / "curator.db")
    strong = route_row("opencode/deepseek-v4.1-flash-free", family="deepseek-v4.1-flash")
    weak1 = route_row("opencode/qwen3.5-9b-free", family="qwen3.5-9b")
    weak2 = route_row("opencode/gemma-2-2b-free", family="gemma-2-2b")
    routes = [strong, weak1, weak2]
    seed_catalog(store, routes)
    states = probe_states_for(routes)
    scores = bootstrap_scores(store, routes)

    # Explicitly requesting weak1 should allow it first, but weak2 should be excluded as fallback
    selection = select(
        store,
        Constraints(kind="backend_agentic", privacy="dev", requested_native_id="opencode/qwen3.5-9b-free"),
        routes, states, scores,
        purpose="agent_job", free_routes_for_certificate=routes,
    )
    ranked_native = [c.route["native_id"] for c in selection.ranked]
    # Requested weak model should be first
    assert ranked_native[0] == "opencode/qwen3.5-9b-free"
    # Strong model should be available as fallback
    assert "opencode/deepseek-v4.1-flash-free" in ranked_native
    # Other weak model (weak2) should be excluded by capability floor
    excluded_reasons = {item.native_id: item.reason for item in selection.excluded}
    assert excluded_reasons.get("opencode/gemma-2-2b-free") == "below_capability_floor"
    store.close()


def test_capability_floor_local_routes_excluded_for_private_when_weak(tmp_path):
    """Weak local routes are excluded for private privacy on substantive kinds (no silent bypass)."""
    store = Store(tmp_path / "curator.db")
    local_weak = local_route_row(native_id="alpaca-local/qwen3-9b", family="qwen3-9b")
    routes = [local_weak]
    seed_catalog(store, routes)
    states = probe_states_for(routes)
    scores = bootstrap_scores(store, routes)

    # Private privacy should NOT allow weak local routes for backend_agentic
    selection = select(
        store, Constraints(kind="backend_agentic", privacy="private"), routes, states, scores,
        purpose="agent_job", free_routes_for_certificate=routes,
    )
    assert selection.ranked == []
    excluded_reasons = {item.native_id: item.reason for item in selection.excluded}
    assert excluded_reasons["alpaca-local/qwen3-9b"] == "below_capability_floor"
    assert "no eligible route meets capability floor for backend_agentic" in selection.reasons
    store.close()


def test_capability_floor_local_routes_allowed_for_private_when_strong(tmp_path):
    """Strong local routes are allowed for private privacy on substantive kinds."""
    store = Store(tmp_path / "curator.db")
    # Strong local model (35B params, meets capability floor via context + tool_support)
    local_strong = local_route_row(
        native_id="alpaca-local/Qwen4-35B-A3B-UD-Q4_K_XL",
        context_tokens=65536,
        family="qwen4-35b-a3b-ud-q4_k_xl",
    )
    routes = [local_strong]
    seed_catalog(store, routes)
    states = probe_states_for(routes)
    scores = bootstrap_scores(store, routes)

    # Private privacy should allow strong local routes for backend_agentic
    selection = select(
        store, Constraints(kind="backend_agentic", privacy="private"), routes, states, scores,
        purpose="agent_job", free_routes_for_certificate=routes,
    )
    ranked_native = [c.route["native_id"] for c in selection.ranked]
    assert ranked_native == ["alpaca-local/Qwen4-35B-A3B-UD-Q4_K_XL"]
    store.close()


def test_capability_floor_local_routes_allowed_with_small_fix(tmp_path):
    """Weak local routes are allowed for private privacy when small_fix=True."""
    store = Store(tmp_path / "curator.db")
    local_weak = local_route_row(native_id="alpaca-local/qwen3-9b", family="qwen3-9b")
    routes = [local_weak]
    seed_catalog(store, routes)
    states = probe_states_for(routes)
    scores = bootstrap_scores(store, routes)

    # small_fix=True should allow weak local routes
    selection = select(
        store, Constraints(kind="backend_agentic", privacy="private", small_fix=True), routes, states, scores,
        purpose="agent_job", free_routes_for_certificate=routes,
    )
    ranked_native = [c.route["native_id"] for c in selection.ranked]
    assert ranked_native == ["alpaca-local/qwen3-9b"]
    store.close()


def test_capability_floor_local_routes_excluded_for_dev(tmp_path):
    """Local routes are excluded for dev privacy when weak (not private)."""
    store = Store(tmp_path / "curator.db")
    local_weak = local_route_row(native_id="alpaca-local/qwen3-9b", family="qwen3-9b")
    strong = route_row("opencode/deepseek-v4.1-flash-free", family="deepseek-v4.1-flash")
    routes = [local_weak, strong]
    seed_catalog(store, routes)
    states = probe_states_for(routes)
    scores = bootstrap_scores(store, routes)

    # Dev privacy with backend_agentic should exclude weak local route
    selection = select(
        store, Constraints(kind="backend_agentic", privacy="dev"), routes, states, scores,
        purpose="agent_job", free_routes_for_certificate=routes,
    )
    ranked_native = [c.route["native_id"] for c in selection.ranked]
    assert ranked_native == ["opencode/deepseek-v4.1-flash-free"]
    excluded_reasons = {item.native_id: item.reason for item in selection.excluded}
    assert excluded_reasons["alpaca-local/qwen3-9b"] == "below_capability_floor"
    store.close()


def test_capability_floor_no_eligible_routes_returns_empty_selection(tmp_path):
    """When no routes meet capability floor, selection is empty with clear reason."""
    store = Store(tmp_path / "curator.db")
    weak = route_row("opencode/qwen3.5-9b-free", family="qwen3.5-9b")
    mini = route_row("google/gemma-2-2b-free", family="gemma-2-2b")
    routes = [weak, mini]
    seed_catalog(store, routes)
    states = probe_states_for(routes)
    scores = bootstrap_scores(store, routes)

    selection = select(
        store, Constraints(kind="backend_agentic", privacy="dev"), routes, states, scores,
        purpose="agent_job", free_routes_for_certificate=routes,
    )
    assert selection.ranked == []
    assert selection.paid_disposition == "not_requested"
    reasons = [item.reason for item in selection.excluded]
    assert all(r == "below_capability_floor" for r in reasons)
    assert "no eligible route meets capability floor for backend_agentic" in selection.reasons
    store.close()


def test_capability_floor_applies_to_all_capability_kinds(tmp_path):
    """Capability floor applies to reasoning_planning, long_context, tests_ci too."""
    store = Store(tmp_path / "curator.db")
    strong = route_row("opencode/deepseek-v4.1-flash-free", family="deepseek-v4.1-flash")
    weak = route_row("opencode/qwen3.5-9b-free", family="qwen3.5-9b")
    routes = [strong, weak]
    seed_catalog(store, routes)
    states = probe_states_for(routes)
    scores = bootstrap_scores(store, routes)

    for kind in ("reasoning_planning", "long_context", "tests_ci"):
        selection = select(
            store, Constraints(kind=kind, privacy="dev"), routes, states, scores,
            purpose="agent_job", free_routes_for_certificate=routes,
        )
        ranked_native = [c.route["native_id"] for c in selection.ranked]
        assert ranked_native == ["opencode/deepseek-v4.1-flash-free"], f"kind={kind}"
        excluded_reasons = {item.native_id: item.reason for item in selection.excluded}
        assert excluded_reasons["opencode/qwen3.5-9b-free"] == "below_capability_floor", f"kind={kind}"
    store.close()


def test_capability_floor_covers_screens_but_not_writing(tmp_path):
    """Screens are real code too: tiny models were picked for them and never finished one."""
    store = Store(tmp_path / "curator.db")
    strong = route_row("opencode/deepseek-v4.1-flash-free", family="deepseek-v4.1-flash")
    weak = route_row("opencode/qwen3.5-9b-free", family="qwen3.5-9b")
    routes = [strong, weak]
    seed_catalog(store, routes)
    states = probe_states_for(routes)
    scores = bootstrap_scores(store, routes)

    for kind in ("frontend_ui", "writing"):
        selection = select(
            store, Constraints(kind=kind, privacy="dev"), routes, states, scores,
            purpose="agent_job", free_routes_for_certificate=routes,
        )
        ranked_native = [c.route["native_id"] for c in selection.ranked]
        assert ("opencode/qwen3.5-9b-free" in ranked_native) is (kind == "writing"), f"kind={kind}"
        assert "opencode/deepseek-v4.1-flash-free" in ranked_native, f"kind={kind}"
    store.close()


def test_capability_floor_rejects_tiny_models_by_declared_size(tmp_path):
    """groq/allam-2-7b (missed by the old family list) and a tiny model with a
    generic family key are rejected for substantive kinds by declared size."""
    from curator.policy import is_weak_model

    store = Store(tmp_path / "curator.db")
    strong = route_row("opencode/deepseek-v4.1-flash-free", family="deepseek-v4.1-flash")
    # The tiny model job_d08 actually burned time on; family key present.
    allam = route_row("groq/allam-2-7b")
    # A tiny model whose family key is generic: only the name declares size.
    tiny_generic = route_row("groq/llama-3.2-3b-instruct", family="groq")
    routes = [strong, allam, tiny_generic]
    seed_catalog(store, routes)
    states = probe_states_for(routes)
    scores = bootstrap_scores(store, routes)

    assert is_weak_model(allam)
    assert is_weak_model(tiny_generic)
    assert not is_weak_model(strong)

    selection = select(
        store, Constraints(kind="backend_agentic", privacy="dev"), routes, states, scores,
        purpose="agent_job", free_routes_for_certificate=routes,
    )
    ranked_native = [c.route["native_id"] for c in selection.ranked]
    assert ranked_native == ["opencode/deepseek-v4.1-flash-free"]
    excluded_reasons = {item.native_id: item.reason for item in selection.excluded}
    assert excluded_reasons["groq/allam-2-7b"] == "below_capability_floor"
    assert excluded_reasons["groq/llama-3.2-3b-instruct"] == "below_capability_floor"
    store.close()


def test_capability_floor_no_substring_false_positives_for_strong_models(tmp_path):
    """Strong non-local models stay: "gemini" contains "mini" but is not weak,
    and strong free models pass the floor for backend_agentic."""
    from curator.policy import is_weak_model

    store = Store(tmp_path / "curator.db")
    gemini = route_row("google/gemini-2.5-pro", family="gemini-2.5-pro")
    kimi = route_row("nvidia/moonshotai/kimi-k3.1-pro", family="kimi-k3.1-pro")
    weak = route_row("opencode/qwen3.5-9b-free", family="qwen3.5-9b")
    routes = [gemini, kimi, weak]
    seed_catalog(store, routes)
    states = probe_states_for(routes)
    scores = bootstrap_scores(store, routes)

    # "gemini" contains the substring "mini" but must not be treated as weak.
    assert not is_weak_model(gemini)
    assert not is_weak_model(kimi)
    assert is_weak_model(weak)

    selection = select(
        store, Constraints(kind="backend_agentic", privacy="dev"), routes, states, scores,
        purpose="agent_job", free_routes_for_certificate=routes,
    )
    ranked_native = [c.route["native_id"] for c in selection.ranked]
    assert "google/gemini-2.5-pro" in ranked_native
    assert "nvidia/moonshotai/kimi-k3.1-pro" in ranked_native
    assert "opencode/qwen3.5-9b-free" not in ranked_native
    excluded_reasons = {item.native_id: item.reason for item in selection.excluded}
    assert excluded_reasons.get("opencode/qwen3.5-9b-free") == "below_capability_floor"
    store.close()


def test_a_model_its_provider_took_down_rests_instead_of_being_asked_again_and_again():
    from curator.probes import classify_output
    from curator.router import MODEL_AWAY_COOLDOWN_S, cooldown_seconds

    answer = "> build\nError: Function '0000-1111': Not found for account 'abc'"
    outcome = classify_output(answer, 1)
    assert outcome.state == "unavailable"
    assert cooldown_seconds(outcome.state, answer) == MODEL_AWAY_COOLDOWN_S
