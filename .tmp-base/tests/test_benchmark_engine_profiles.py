"""Benchmark profiles must come from the router dir of the model's own engine.

The optional Prism engine has its own models.ini and ``*.profile.json`` files;
the benchmark used to read only the main router dir, so Prism models ran with
thinking off and default sampling.
"""

import json


def _router(tmp_path, name, ini, profiles=None):
    directory = tmp_path / name
    directory.mkdir()
    (directory / "models.ini").write_text(ini, encoding="utf-8")
    for stem, data in (profiles or {}).items():
        (directory / f"{stem}.profile.json").write_text(json.dumps(data), encoding="utf-8")
    return directory


def _isolate_benchmark_defaults(monkeypatch):
    monkeypatch.delenv("BENCHMARK_THINKING", raising=False)
    monkeypatch.delenv("BENCHMARK_REASONING_BUDGET", raising=False)


def test_prism_only_model_reads_thinking_budget_sampling_and_defaults(tmp_path, monkeypatch):
    import llm_benchmark_suite as suite

    _isolate_benchmark_defaults(monkeypatch)
    main = _router(tmp_path, "main", "[*]\ntemperature = 0.5\n")
    prism = _router(
        tmp_path,
        "prism",
        "[*]\ntemperature = 0.2\nctx-size = 32768\n"
        "[prism-model--q4]\nctx-size = 65536\nrepeat-last-n = 32\n",
        {
            "prism-model--q4": {
                "engine": "prism",
                "thinking": "on",
                "reasoning-budget": 3072,
                "top-k": 20,
                "top-p": 0.8,
                "min-p": 0.07,
            }
        },
    )
    monkeypatch.setenv("MODELS_INI_PATH", str(main / "models.ini"))
    monkeypatch.setenv("PRISM_ROUTER_MODELS_DIR", str(prism))

    model = "prism-model:q4"
    assert suite._model_engine(model) == "prism"
    assert suite._model_profile_get(model, "ctx-size") == "65536"  # section beats [*]
    assert suite._model_temperature(model) == 0.2  # Prism's [*], not main's 0.5
    assert suite._effective_thinking(model) is True
    assert suite._effective_reasoning_budget(model) == 3072
    assert suite._model_sampling_options(model) == {
        "top_k": 20,
        "top_p": 0.8,
        "min_p": 0.07,
        "repeat_last_n": 32,
    }
    test = {"num_predict": 500, "reasoning_estimate": 2048}
    assert suite._test_num_predict(test, model) == 500 + 2 * 2048


def test_main_model_is_unaffected_by_the_prism_router(tmp_path, monkeypatch):
    import llm_benchmark_suite as suite

    _isolate_benchmark_defaults(monkeypatch)
    main = _router(
        tmp_path,
        "main",
        "[*]\ntemperature = 0.5\n"
        "[main-model--q4]\nctx-size = 8192\nreasoning-budget = 1024\nthinking = off\ntop-k = 10\n",
        {"main-model--q4": {"temperature": 0.6, "top-p": 0.95}},
    )
    prism = _router(
        tmp_path,
        "prism",
        "[*]\ntemperature = 0.1\n",
        {"other--q4": {"engine": "prism", "thinking": True, "reasoning-budget": 4096, "top-k": 99}},
    )
    monkeypatch.setenv("MODELS_INI_PATH", str(main / "models.ini"))
    monkeypatch.setenv("PRISM_ROUTER_MODELS_DIR", str(prism))

    model = "main-model:q4"
    assert suite._model_engine(model) == "main"
    assert suite._model_profile_get(model, "ctx-size") == "8192"
    assert suite._model_temperature(model) == 0.6  # overlay beats section
    assert suite._effective_thinking(model) is False
    assert suite._effective_reasoning_budget(model) == 1024
    assert suite._model_sampling_options(model) == {"top_k": 10, "top_p": 0.95}
    assert suite._test_num_predict({"num_predict": 900}, model) == 900


def test_model_present_in_both_router_dirs_resolves_to_main(tmp_path, monkeypatch):
    import llm_benchmark_suite as suite

    _isolate_benchmark_defaults(monkeypatch)
    main = _router(
        tmp_path,
        "main",
        "[*]\ntemperature = 0.5\n[both--q4]\nreasoning-budget = 512\nthinking = off\ntop-k = 10\n",
    )
    prism = _router(
        tmp_path,
        "prism",
        "[*]\ntemperature = 0.1\n[both--q4]\nreasoning-budget = 8192\ntop-k = 99\n",
        {"both--q4": {"engine": "prism", "thinking": True, "reasoning-budget": 8192, "top-p": 0.99}},
    )
    monkeypatch.setenv("MODELS_INI_PATH", str(main / "models.ini"))
    monkeypatch.setenv("PRISM_ROUTER_MODELS_DIR", str(prism))

    model = "both:q4"
    assert suite._model_engine(model) == "main"
    assert suite._model_temperature(model) == 0.5
    assert suite._effective_thinking(model) is False
    assert suite._effective_reasoning_budget(model) == 512
    assert suite._model_sampling_options(model) == {"top_k": 10}


def test_prism_profile_without_a_section_is_still_a_prism_model(tmp_path, monkeypatch):
    import llm_benchmark_suite as suite

    _isolate_benchmark_defaults(monkeypatch)
    main = _router(tmp_path, "main", "[*]\ntemperature = 0.5\n")
    prism = _router(
        tmp_path,
        "prism",
        "[*]\ntemperature = 0.3\n",
        {"overlay-only--q4": {"engine": "prism", "reasoning-budget": 2048, "top-k": 42}},
    )
    monkeypatch.setenv("MODELS_INI_PATH", str(main / "models.ini"))
    monkeypatch.setenv("PRISM_ROUTER_MODELS_DIR", str(prism))

    model = "overlay-only:q4"
    assert suite._model_engine(model) == "prism"
    assert suite._model_temperature(model) == 0.3
    assert suite._effective_thinking(model) is True
    assert suite._effective_reasoning_budget(model) == 2048
    assert suite._model_sampling_options(model) == {"top_k": 42}
