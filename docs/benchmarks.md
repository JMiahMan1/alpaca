# Benchmarks and Grading

This document covers the benchmark suite, grading rules, vision benchmarks, and creative tests. See [AGENTS.md](../AGENTS.md) for the quick reference.

## Benchmark Suite

- `llm_benchmark_suite.py` (`LLMModelBenchmark`) - benchmarks llama.cpp models directly via `/completion`
- `web/shared_llm_benchmark.py` (`SharedLLMModelBenchmark`) - benchmarks via Ollama proxy and online model providers (`openrouter:`, `huggingface:`, `cloudflare:`, `opencode_zen:`)
- `benchmark_tests.json` contains the general suite tests across many categories.

### Game conventions
Games are UI-first (pygame / HTML5 canvas / three.js / raw WebGL). Only three CLI games exist - `guess_game`, `text_adventure` (story-driven), `game_checkers_cli` (terminal TUI). Every arcade/board game prompt requires scoring + name/initials entry + persistent top-5 high-score board (JSON file or localStorage) + score reset to 0 on new game; `_has_persistent_scoreboard` enforces all four during grading.

### Outdated-only runs
`POST /api/run` with `"outdated_only": true` computes stale test ids (hash/prompt mismatch vs `benchmark_tests.json` via `_compute_test_hash`) for the selected models and runs only those. Returns `{"status": "No outdated benchmarks"}` when nothing is stale. Dashboard button: **Run Outdated**.

### Quick Benchmark
The `quick_benchmark` group (listed first in the dashboard): 27 existing tests across 13 categories (`QUICK_BENCHMARK_IDS` in `llm_benchmark_suite.py`) for checking a settings change or a new model in well under an hour instead of the full suite. It is a *selection*, not a category: `expand_benchmark_groups()` in `web/app.py` turns it into real groups + `test_ids`, so results file under each test's own category and keep their history and outdated tracking. Other groups selected with it run in full; `outdated_only` narrows it. Picked from the stored results for **disagreement between models** (keyed tests every model passes - ifeval, knowledge, hle - measure nothing and are left out), objective grading, and speed; the frontier_diagnostics set is its backbone. Swap a test out when its pass rate across models drifts to 0 or 1.

### Gap-filling keyed tests (Nov 2026)
Answers computed by running code, the schedule brute-forced to one solution: `frontier_grounding_absent` (the memo never gives the number, so the answer is 0; the traps are 28 = 140-112 and 30) and `frontier_grounding_counterfactual` (the document says 410 where habit says 404) are the suite's first grounding/hallucination checks; `code_trace_late_binding` and `code_trace_mutable_default` (debugging) test predicting a program's output; `logic_schedule` is a unique-solution constraint puzzle. Three `math_hard` items every model passed (2^10, a hexagon's angle sum, a diagonal determinant) became `math_hard_last_two_digits`, `_inclusion_exclusion` and `_expected_rolls`.

### New keyed tests rule
**New keyed tests are numeric, not multiple choice, unless MC is essential.** `rebalance_choice_keys.py` assigns keys greedily over a fixed order, so adding or removing ONE letter-keyed test reshuffles most of the others (27 of 39 here), and every rewritten prompt re-runs against every model. `test_shipped_file_is_already_rebalanced` catches it.

### Redundant tests removed (Nov 2026)
`debug_offbyone`, `debug_null_deref`, `debug_data_race` and `debug_sql_injection` named the bug in the prompt, while `cr_off_by_one` / `cr_null_deref` / `cr_race_condition` / `cr_sql_injection` make the model find the same bug class in real code; `game_breakout` duplicated `game_breakout_rt` (both pygame Breakout). Deliberately KEPT: the same game in a different language or engine (Space Invaders x6, Pong, Snake, Asteroids), the two mobile block puzzles (Family collection, and the deluxe one is a richer spec), and the two Okazaki GPQA items (different facts; removing a letter-keyed test also reshuffles the key balance).

### Sandbox stdin
CLI games calling `input()` get a scripted `/tmp/stdin.txt` redirect in `run_code_once` so they don't EOFError; `pids_limit` is 1024 for UI runs (Chromium), 128 for CLI.

### SharedLLM Evaluation Tiers
1. FastPath Intent Routing (HA lights, Life360/Geo location, Music Assistant playback, Climate, Raven dispatch)
2. Librarian Structured Tool Use (Nextcloud directory listing, RAG knowledge search, Geofence checking)
3. Raven Autonomous Coding (Redis MultiTenantLock, FastAPI async router with Pydantic AST validation, self-healing bug fixes)
4. Raven Planning & Troubleshooting (Multi-step DAG plan JSON, Music Assistant stream error diagnosis)
5. Context Retention (Needle in haystack secret token retrieval)

### Thinking model handling
Both proxy and direct paths must set `"think": False` in request payload and strip `<think>...</think>` blocks from responses. `strip_thinking()` regex: `r'<think>.*?</think>\s*'` (non-greedy).

### Per-benchmark reasoning budgets
Each test carries `reasoning_budget` (2048 heavy / 1024 light / 512 minimal) and an explicit `reasoning_estimate` (tokens a competent model needs for thinking on THAT test; generated by `scripts/gen_reasoning_estimates.py` from task-shape tiers: UI games 4096, runnable-code 3072, deliberate exams 2048, else 1024). **Thinking is decided per MODEL, not per test** (`_effective_thinking`: a profile's `thinking`/`think` toggle, then the benchmark-wide default, then an effective model reasoning budget; with none of those set - the current state of every profile - all tests run thinking-OFF, which is also how SharedLLM calls these models; the per-test `reasoning_budget` no longer switches it on). `_test_num_predict()` returns `base + 2 x reasoning_estimate` when thinking is ON (doubled headroom so think + full answer fit without truncation) and plain base otherwise. Per-result `think`/`reasoning_budget`/`num_predict`/`truncated` fields record which mode ran - fairness note: disabling thinking on light tests can lower scores for reasoning-tuned models.

**A run that used its whole budget gets a bigger answer phase, not the same one** (`_phase2_num_predict`, `PHASE2_THINKING_HEADROOM`). The nudge retry exists to get an answer out of a run that ran out, so with thinking ON it is granted twice the first cap, clamped into the live window by the same `turn_budget` guard. Handing it the same cap is what kept cutting models that always reason off at exactly twice their `num_predict`: they reason whether or not they are asked to, so the answer phase reasoned again and answered nothing. A run still at its cap after that phase is reported with `truncated: true` rather than passing a cut-off response off as an answer.

### Grader directive v2
Code/UI prompts append a grading notice ("output ONLY final code in one fenced block or fail"); versioned via `LLMModelBenchmark.GRADER_DIRECTIVE_VERSION`, included in `_compute_test_hash` so `outdated_only` re-runs code/ui tests once after directive changes.

### Code extraction
`sandbox_exec.py extract_clean_code`: prefers fenced blocks that start like real code over plan-fences, handles truncated final fences (n_predict cap), and strict syntax-only prose indicators - prevents reasoning prose leaking into linted code.

### Language selection chain
`test.lang` > explicit fence tag (`_fence_lang`) > content sniffing (`_infer_lang`); Python-with-embedded-SQL answers run as python, not piped to sqlite3.

### Online provider un-stick
Empty content + `finish_reason=length` + captured thinking is deterministic exhaustion -> one phase-2 direct-answer continuation fires, then the retry loop breaks instead of backing off forever.

Results saved to `data/shared_llm_benchmarks/shared_llm_benchmarks_{timestamp}_{proxy|direct}.json`

## Objective (Keyed) Benchmark Grading

- Tests carrying an `expected` letter or number are graded against the span the model **presented as its answer**, not the whole response. `_answer_windows()` yields, most explicit first: a `\boxed{}` value, the text after the last `answer:`/`option:` marker, then the closing line. `_extract_choice_letters()` / `_extract_answer_numbers()` read the first span that names a candidate; when none does, grading falls back to the old whole-response search so an unusual presentation is not failed.
- **Why**: "A" and "I" are ordinary English words and a chain of thought enumerates most small numbers, so searching the whole response passed wrong answers whose reasoning mentioned the key. That measured the grader, not the model.
- A *declared* span (boxed / after a marker / a response of `_TERSE_ANSWER_WORDS` or fewer) counts every value it names. A longer response's closing line can still carry working ("7 rounds, so the total is 8"), so only its **last** number is the result.
- **Answer-key balance**: `scripts/rebalance_choice_keys.py` permutes multiple-choice options so the keys spread across the letters. Before it, 28 of 36 keyed tests answered B or C and a model that always replied "B" scored 39%; now no single letter beats 25%. The script is idempotent (options are sorted before the id-seeded shuffle) - run it with `--apply` after adding multiple-choice tests, and re-run benchmarks, since rewriting a prompt changes its `_compute_test_hash`.

## Grader Versioning

A functional grader can change while its prompt does not, leaving stored results scored by rules that no longer exist. `web/app.py` records this so `outdated_only` re-runs the affected tests:

- `FUNCTIONAL_GRADER_VERSIONS` - per-test-id version; bump a test's entry whenever its grading changes materially.
- `OBJECTIVE_GRADER_VERSION` - applies to every test with an `expected` key.
- `LLMModelBenchmark.GRADER_DIRECTIVE_VERSION` - the appended code/UI grading notice.

Logic-puzzle graders check the **conclusion** now, not the vocabulary: `logic_modus` needs p false (it is modus *tollens*), `logic_knights` needs A=knight and B=knave, `logic_river` needs the goat brought back, `logic_weigh` needs the 3/3/2 split. The old checks passed a restatement of the prompt and failed correct answers phrased unusually. `_assigns_roles()` matches subjects case-sensitively so the subject "A" is not the article "a", and `_CLAUSE_GAP` keeps the wrong-role guard from reading across "and".

**Nov 2026 false-failure review** (the first Quick Benchmark run): `logic_knights` failed EVERY model's correct answer - roles were case-sensitive ("A is a Knight"), and the wrong-role guard read the whole response, so walking through "Case 1: A is a knave ... contradiction" failed it. Roles are now case-insensitive, markdown/conclusion tables are read, and the wrong-role guard only reads the conclusion (after the last therefore/thus/so/conclusion/answer). `frontier_debug_boundary` failed every correct fix for lacking a `def main` the prompt never asks for (the sandbox had already verified the printed `[3, 5]`); `frontier_refactor_anagrams`, `_api_ticket_contract` and `_canvas_signal_lab` had the same kind of trap (unrequested `main`, `isinstance` only, `clearRect`/`fillRect`). `frontier_reasoning_label_swaps` was ill-posed ("without looking", no swap sequence guarantees correct labels) and now says which box holds apples. **Rule for code-test graders: check what the prompt requires, never one way of writing it; the sandbox checks behaviour.**

## Vision benchmarks (`vision` group, `scripts/gen_vision_fixtures.py`)

- Eight drawn images with known answers (receipt total, device serial, table cell, which switch is on, a settings screen's battery level, a bar chart against gridlines, counting red circles among red squares, a grid cell). The generator draws them deterministically and writes them into `benchmark_tests.json` as `data_base64` attachments (`data/` is gitignored); edit the generator and re-run it with `--apply`, never the JSON. `test_the_shipped_vision_category_is_what_the_generator_draws` keeps the two in step. Answers are numeric or exact strings - a letter key would join the multiple-choice balance, and a word can pass by accident when a model lists every option.
- The runner sends image attachments as the proxy's Ollama `images` field. **A model without a projector is skipped, not failed**: llama-server rejects the image ("image input is not supported - ... mmproj"), the result carries `skipped: true`, it is left out of every score, and a group whose tests were all skipped emits no `category_` block at all. The direct path and online providers skip image tests too (no image transport there). `_get_test_benchmark_stats` ignores skipped runs.
- Dashboard: `Run Vision` and `Quick Benchmark` run one group on the SELECTED models (unlike Run Frontier All, which selects every model: a vision run on a text model is a wasted model swap). Vision tests are `kind: "image"`, so the Test Browser shows each image; results show `Skipped`.
- The old `mm_image_light_switch` referred to an "attached" image it never had; it was removed and the switch panel is now a real vision test.

## Creative benchmark tests (all in `benchmark_tests.json`, all scored)

| Test | Category | Type | What the grader actually checks |
|---|---|---|---|
| `creative_svg_theme_pack` | creative | functional | A **seamless tile** (square viewBox with `width == height`, `fill="none"`, stroke widths 1-1.5, opacities 0.06-0.22, colours as `{{accent}}` placeholders, no glyphs) **and** a 6-`<symbol>` sprite sheet. `scripts/install_theme_pack.py` turns a passing answer into a Jarvis theme pack. |
| `creative_illuminated_manuscript_john1` | creative | ui | All 18 KJV verses present, a page-named container with **its own** border, a real inline `<svg>`, and a working page flip. See `manuscript_rubric.py`. |
| `composite_sprite_bgm_game` | gamedev_alt | composite | The 4-stage tool path: LLM authors -> sd-server renders the sprite -> audio-server renders the loop -> `grade_code(ui=True)`. **The assembled HTML is written to `data/artifacts/`,** which is what makes it playable in the arcade. |

- **Why SVG and not diffusion:** every SD flyer preset's negative prompt bans "garbled text, distorted letters, bad typography", and the repo ships **zero font files**, so any `<text>` in a generated asset falls back to whatever the render host happens to have. Deterministic SVG is machine-checkable.
- **Diffusion is never asked to draw text.** The same reasoning applies to the manuscript.

## Benchmark-related gotchas

| Symptom | Cause | Fix |
|---------|-------|-----|
| `outdated_only` runs ALL tests | Empty `test_ids` list is falsy at `if test_ids:` | Return `{"status":"No outdated benchmarks"}` early instead of falling through |
| `_outdated_test_ids` misses models | Sanitized filename vs public model name | Compare both `model` and `re.sub(r"[/:.]","_",model)` forms |
| A near-blank page scores as a rendered UI | `_screenshot_has_content` only tested pixel variance, and anti-aliasing alone produces hundreds of greys | Ink-coverage floor, calibrated against the real screenshots in `docs/screenshots/` |
| A test can never pass | `num_predict: 0` survives `turn_budget`'s `max(0, ...)` and reaches llama-server verbatim | `num_predict >= 1`, pinned per test by `test_benchmark_tests_schema.py` |
| Benchmark returns empty for thinking models | Model outputs `<think>` block with no content | Add `"think": False` + `strip_thinking()` |
| CLI games crash with EOFError in sandbox | `input()` gets no stdin | `run_code_once` redirects `/tmp/stdin.txt` for non-SQL langs |
