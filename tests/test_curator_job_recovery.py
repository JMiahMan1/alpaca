def test_poisoned_session_reset_after_n_cycles(store, tmp_path, monkeypatch):
    """Regression test for Bug 3: poisoned session reset after N looped carries."""
    monkeypatch.chdir(tmp_path)
    supervisor, job_id, launcher = make_supervisor(store, tmp_path, LeaseManager(store))
    
    # Create a job and run it multiple times to simulate poisoned session
    worktree = init_worktree(tmp_path / "wt")
    clock = Clock()
    launcher = scripted_launcher([
        FakeHandle(exit_after=1, exit_code=1) for _ in range(5)  # 5 attempts
    ])
    supervisor = Supervisor(
        store, FakeHarness(worktree=worktree), launcher,
        router=Router(sleep=lambda _s: None, leases=LeaseManager(store)), leases=LeaseManager(store), clock=clock,
        sleep=lambda seconds: clock.advance(seconds), config=SupervisorConfig(poll_s=60),
    )
    
    brief = tmp_path / "brief.md"
    brief.write_text("fix it\n", encoding="utf-8")
    job_id = supervisor.create_job(worktree=worktree, brief_path=str(brief), kind="backend_agentic")
    
    # Simulate multiple attempts with the same session to trigger poison detection
    # The _continue_why_cycles tracks consecutive carries of the same (job, session) pair
    # After 3 cycles (limit), the session should be reset
    for i in range(4):  # 4 cycles should trigger reset (limit is 3)
        result = supervisor.run(job_id, selection(route("m1", "busy")))
        assert result["status"] == "awaiting_review"  # Job continues
        
    # After 4 attempts, the 5th should trigger CONTINUE_CYCLE_RESET
    # Check that the reset event was emitted
    events = store.fetchall("SELECT payload_json FROM job_events WHERE job_id=? AND type='CONTINUE_CYCLE_RESET'", (job_id,))
    assert len(events) >= 1, "CONTINUE_CYCLE_RESET event should be emitted after poisoned session"