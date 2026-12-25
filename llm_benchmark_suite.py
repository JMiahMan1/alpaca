#!/usr/bin/env python3
"""
llm_benchmark_suite.py

Centralized benchmarking suite for evaluating LLM models across SharedLLM task categories.
Divided into two distinct execution phases:
1. Functional Benchmarks: Evaluates accuracy and output quality (pass/fail correctness).
2. Performance Benchmarks: Evaluates hardware footprint (RAM/VRAM), TTFT, and TPS under load.
"""

import ast
import asyncio
import configparser
import hashlib
import json
import logging
import os
import re
import sys
import time
import unicodedata
import uuid
import wave
from pathlib import Path
from typing import Any, ClassVar

import httpx
import psutil

from context_awareness import estimate_prompt_tokens, resolve_context_window, turn_budget

# The illuminated-manuscript rubric lives in its own module so the scripture and
# the rules that read it can change together; the suite only dispatches to it.
from manuscript_rubric import grade_illuminated_manuscript, manuscript_rubric
from online_providers import (
    LEARNING_POLICY_EXCLUDED,
    build_provenance,
    make_run_id,
    make_source_record_id,
    online_model_provider,
    utc_timestamp,
)

# One-shot code execution for grading coding benchmarks (runs Python/Node in the
# locked-down alpaca-sandbox container and returns ran/output/exit_code).
from sandbox_exec import check_python_static_bugs, extract_clean_code, grade_code

# Proactive delay between requests when benchmarking online providers. Free-tier
# endpoints (e.g. OpenRouter) rate-limit aggressively and answer throttled requests
# with empty 200 completions, so pacing requests avoids throttling the run into
# spurious false negatives. Local/proxy models are not throttled, so this is skipped.
ONLINE_BENCHMARK_THROTTLE_S = 3.0


# Per-model profiles: benchmarks derive per-model settings (temperature,
# reasoning budget, thinking toggle, sampling knobs) from models.ini and the
# companion {alias}.profile.json overlays next to the router symlinks. The
# overlay file wins over the ini section for the same key, mirroring the
# web dashboard's merge order. Nothing here is test-specific: a per-model
# setting applies to every benchmark test run for that model, so a model
# profile fully controls how long the model is allowed to think.
#
# The optional Prism engine keeps its own models.ini and profile overlays in a
# separate router directory (`.alpaca-router-prism` on the host,
# `/router-models-prism` in the containers), just as the proxy and puller do.
# MODELS_INI_PATH points at the MAIN engine only, so it must never redirect a
# Prism model's lookup.
_ENGINE_MAIN = "main"
_ENGINE_PRISM = "prism"
_ENGINE_VISION = "vision"
_PROFILE_SUFFIXES = (".profile.json", ".gguf.profile.json", ".safetensors.profile.json")


def _models_ini_candidates() -> list[Path]:
    env = os.getenv("MODELS_INI_PATH", "").strip()
    if env:
        return [Path(env)]
    return [
        Path(__file__).parent / ".alpaca-router" / "models.ini",
        Path(".alpaca-router/models.ini"),
        # Standard in-container location: compose mounts .alpaca-router at
        # /router-models (ROUTER_MODELS_DIR), so models.ini lands there.
        Path("/router-models/models.ini"),
    ]


def _prism_models_ini_candidates() -> list[Path]:
    """models.ini candidates for the opt-in Prism engine's router directory."""
    env = os.getenv("PRISM_ROUTER_MODELS_DIR", "").strip()
    if env:
        return [Path(env) / "models.ini"]
    return [
        Path(__file__).parent / ".alpaca-router-prism" / "models.ini",
        Path(".alpaca-router-prism/models.ini"),
        Path("/router-models-prism/models.ini"),
    ]


def _vision_models_ini_candidates() -> list[Path]:
    """models.ini candidates for the CPU-only vision engine's router directory."""
    env = os.getenv("VISION_ROUTER_MODELS_DIR", "").strip()
    if env:
        return [Path(env) / "models.ini"]
    return [
        Path(__file__).parent / ".alpaca-router-vision" / "models.ini",
        Path(".alpaca-router-vision/models.ini"),
        Path("/router-models-vision/models.ini"),
    ]


def _model_section_names(model: str) -> list[str]:
    """models.ini section spellings for a model name, most specific first.

    Router aliases are `name--tag` (`ornith-1-5-9b-q4-k-m--latest`,
    `lfm2.5-24b-a2b--q4_k_m`) while callers pass the public `name:tag` or a
    bare name. Without the `name:tag` -> `name--tag` step, every model with a
    tag other than `latest` (Gemma 4, LFM2.5, qwen2.5-vl:7b) silently lost its
    profile - LFM2.5's `thinking=true` never applied, so a model that always
    thinks ran on thinking-off budgets and answered nothing.
    """
    base = model
    if ":" in model:
        name, tag = model.rsplit(":", 1)
        base = f"{name}--{tag}"
    names = [model, base]
    names.append(base[: -len("--latest")] if base.endswith("--latest") else f"{base}--latest")
    return list(dict.fromkeys(names))


def _profile_overlay(ini_dir: Path, model: str) -> dict:
    """Merge companion ``{alias}.profile.json`` overlays for a model.

    Files are named after the router symlink stem, so try both the alias as
    passed and the same alias without the ``--latest`` suffix. Overlays win
    over equally-keyed ini values (same merge order the dashboard uses).
    """
    merged: dict = {}
    for alias in _model_section_names(model):
        for ext in _PROFILE_SUFFIXES:
            candidate = ini_dir / f"{alias}{ext}"
            try:
                if candidate.exists():
                    data = json.loads(candidate.read_text(encoding="utf-8"))
                    if isinstance(data, dict):
                        merged.update(data)
            except Exception:
                continue
    return merged


def _dir_has_model(ini_candidates: list[Path], model: str) -> bool:
    """Whether an ini candidate owns a section or a profile overlay for ``model``."""
    checked_dirs: set[Path] = set()
    for ini in ini_candidates:
        try:
            if ini.exists():
                cp = configparser.ConfigParser(delimiters=("=",))
                cp.read(ini)
                if any(cp.has_section(name) for name in _model_section_names(model)):
                    return True
        except Exception:
            continue
        if ini.parent in checked_dirs:
            continue
        checked_dirs.add(ini.parent)
        for alias in _model_section_names(model):
            for ext in _PROFILE_SUFFIXES:
                try:
                    if (ini.parent / f"{alias}{ext}").exists():
                        return True
                except Exception:
                    continue
    return False


def _model_engine(model: str) -> str:
    """Router directory that owns this model's profile.

    A model with its section/profile in the Prism router dir (where the harness
    writes ``"engine": "prism"``) is a Prism model; everything else stays on
    main. Main is checked first, so a model present in both dirs resolves to
    main exactly as it did before Prism existed.
    """
    if _dir_has_model(_models_ini_candidates(), model):
        return _ENGINE_MAIN
    if _dir_has_model(_prism_models_ini_candidates(), model):
        return _ENGINE_PRISM
    if _dir_has_model(_vision_models_ini_candidates(), model):
        return _ENGINE_VISION
    return _ENGINE_MAIN


def _model_profile_raw(model: str) -> dict:
    """Merged per-model settings dict: models.ini section + profile overlay.

    Read from the router dir of the model's own engine (main first, Prism for
    Prism-only models). Resolution order per key: ``[model]`` /
    ``[model--latest]`` section, then the ``{alias}.profile.json`` companion
    overlay, then that engine's global defaults (``[*]`` then ``[DEFAULT]``).
    """
    profile: dict = {}
    ini_dir: Path | None = None
    engine = _model_engine(model)
    if engine == _ENGINE_PRISM:
        ini_candidates = _prism_models_ini_candidates()
    elif engine == _ENGINE_VISION:
        ini_candidates = _vision_models_ini_candidates()
    else:
        ini_candidates = _models_ini_candidates()
    for ini in ini_candidates:
        try:
            if not ini.exists():
                continue
            if ini_dir is None:
                ini_dir = ini.parent
            cp = configparser.ConfigParser(delimiters=("=",))
            cp.read(ini)
            for name in _model_section_names(model):
                if cp.has_section(name):
                    profile.update(dict(cp[name]))
            if cp.has_section("*"):
                for k, v in cp["*"].items():
                    profile.setdefault(k, v)
            if cp.has_section("DEFAULT"):
                for k, v in cp["DEFAULT"].items():
                    profile.setdefault(k, v)
        except Exception:
            continue
    if ini_dir is not None:
        profile.update(_profile_overlay(ini_dir, model))
    return profile


def _model_profile_get(model: str, key: str) -> str | None:
    """A profile value as text. ``.profile.json`` overlays may hold JSON booleans and numbers
    (``"thinking": true``); dropping them silently ran Inkling 2 Mini with thinking off."""
    value = _model_profile_raw(model).get(key)
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int | float):
        return str(value)
    return value.strip() if isinstance(value, str) and value else None


def _model_profile_int(model: str, key: str) -> int | None:
    value = _model_profile_get(model, key)
    if value is None:
        return None
    try:
        return int(value)
    except ValueError:
        return None


def _model_profile_bool(model: str, key: str) -> bool | None:
    value = _model_profile_get(model, key)
    if value is None:
        return None
    normalized = value.strip().lower()
    if normalized in ("on", "true", "1", "yes"):
        return True
    if normalized in ("off", "false", "0", "no", "auto"):
        return False
    return None


def _model_temperature(model: str) -> float:
    """Timeless per-model temperature: required, no fallback. Must be set in
    [*] or a per-model section, otherwise misconfig is loud (as before)."""
    profile = _model_profile_raw(model)
    temp = profile.get("temperature")
    if temp is not None:
        try:
            return float(temp)
        except ValueError:
            raise ValueError(f"invalid temperature '{temp}' for model '{model}' in models.ini") from None
    raise ValueError(
        f"temperature not set for model '{model}' (and no [*] default) in models.ini - set [*] temperature or per-model temperature via Settings > UI or .alpaca-router/models.ini"
    )


def _model_reasoning_budget(model: str) -> int | None:
    """Per-model reasoning budget (tokens) from the profile, or None when the
    profile defines no budget. Only the profile decides: benchmarks send no
    budget at all when this returns None."""
    budget = _model_profile_int(model, "reasoning-budget")
    if budget is None:
        budget = _model_profile_int(model, "reasoning_budget")
    return budget


def _model_thinking(model: str) -> bool | None:
    """Explicit per-model thinking toggle (thinking/think = on/off)."""
    toggle = _model_profile_bool(model, "thinking")
    if toggle is None:
        toggle = _model_profile_bool(model, "think")
    return toggle


# Profile sampling knobs mapped to llama.cpp request option names (snake_case
# as used by /api/chat options and /api/generate). The profile stores kebab
# keys like the rest of models.ini (ctx-size, n-gpu-layers).
_SAMPLING_KEYMAP: dict[str, tuple[str, type]] = {
    "top-k": ("top_k", int),
    "top-p": ("top_p", float),
    "min-p": ("min_p", float),
    "typical-p": ("typical_p", float),
    "repeat-last-n": ("repeat_last_n", int),
    "repeat-penalty": ("repeat_penalty", float),
    "presence-penalty": ("presence_penalty", float),
    "frequency-penalty": ("frequency_penalty", float),
    "seed": ("seed", int),
}


def _model_sampling_options(model: str) -> dict:
    """Per-model sampling overrides from the profile (option-knob -> value).

    Only keys explicitly defined in the model profile are returned; undefined
    knobs keep llama-server defaults. Temperature is covered separately and
    required, so it is not smuggled in here.
    """
    profile = _model_profile_raw(model)
    options: dict[str, Any] = {}
    for ini_key, (param, typ) in _SAMPLING_KEYMAP.items():
        raw = profile.get(ini_key)
        if raw is None or raw == "":
            continue
        try:
            options[param] = typ(float(raw))
        except (TypeError, ValueError):
            continue
    return options


# A server with no vision projector rejects an image instead of ignoring it;
# llama-server says "image input is not supported - ... provide the mmproj".
_NO_VISION_RE = re.compile(r"mmproj|image input|multimodal|vision|not support\w*[^.]{0,40}image", re.I)


def _test_images(test: dict) -> list[str]:
    """Base64 payloads of a test's image attachments, for the proxy's Ollama
    `images` field. Empty for every test without one."""
    out: list[str] = []
    for att in test.get("attachments") or []:
        if not isinstance(att, dict) or not att.get("data_base64"):
            continue
        name = str(att.get("name", "")).lower()
        if str(att.get("mime", "")).startswith("image/") or name.endswith((".png", ".jpg", ".jpeg", ".webp")):
            out.append(str(att["data_base64"]))
    return out


def _skipped_result(test: dict, why: str) -> dict:
    """A result that is not a failure: the model cannot take this input at all
    (a vision test on a text-only model). Left out of every score."""
    return {
        "success": False,
        "skipped": True,
        "prompt": test.get("prompt"),
        "response": None,
        "latency": 0,
        "tokens_generated": 0,
        "eval_duration": 0,
        "prompt_eval_duration": 0,
        "error": f"skipped: {why}",
    }


def _ascii_fold(text: str) -> str:
    """Fold a string to ASCII so accented answers match ascii expectations.

    e.g. "Godel" -> "godel", so an `expected: "godel"` substring check passes
    when the model answers with the proper diacritic.
    """
    normalized = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in normalized if not unicodedata.combining(ch)).lower()


# LaTeX spelling a model wraps an answer in. `\boxed{...}` and `\text{...}`
# contribute their content, `{:}` is a colon and `\,` / `\!` are spacing.
_LATEX_SPACING_RE = re.compile(r"\\[,!]")
_LATEX_WRAPPED_RE = re.compile(r"\\(?:boxed|text)\s*\{((?:[^{}]|\{[^{}]*\})*)\}")


def _latex_to_plain(text: str) -> str:
    """Turn LaTeX spelling into plain text before any answer is graded.

    A model that answers `$$\\boxed{\\text{They meet at about } 1{:}08{:}34
    \\text{PM}}$$` gave the right answer; the grader has to read it as
    "They meet at about 1:08:34 PM" instead of failing it on presentation.
    """
    original = text
    text = _LATEX_SPACING_RE.sub("", text)
    while True:
        updated = _LATEX_WRAPPED_RE.sub(r"\1", text)
        if updated == text:
            break
        text = updated
    text = text.replace("{:}", ":")
    text = text.replace("$$", "")
    if text == original:
        return text
    # Normalize whitespace after LaTeX unwrapping (removes double spaces left by
    # removed wrappers) but preserve line-leading indentation so code is intact.
    text = re.sub(r"(?<=\S)[^\S\n]+", " ", text)
    text = re.sub(r"[^\S\n]+\n", "\n", text)
    return text.strip()


# ---------------------------------------------------------------------------
# Final-answer extraction for objectively-keyed tests (multiple choice, numeric)
#
# Objective tests are keyed by a single letter or number, so the grader has to
# decide WHICH answer the model actually gave. Searching the whole response for
# the key passes any model whose reasoning happens to mention it - "A" and "I"
# are ordinary English words and a chain of thought enumerates most digits - so
# a wrong answer scored as correct measured the grader, not the model. Instead
# we locate the span the model presented as its answer (boxed value, text after
# an "answer:" marker, or the closing line) and grade only that span. The span
# is read generously: any key named inside it counts, so a model that writes
# "the answer is C" and one that writes "C) 1/9" both pass. When a response
# offers no such span at all we fall back to the old whole-response search
# rather than failing a model on presentation.
# ---------------------------------------------------------------------------

_THINK_TAG_RE = re.compile(r"<(think|thinking)>[\s\S]*?</\1>", re.IGNORECASE)
_BOXED_RE = re.compile(r"\\boxed\s*\{([^{}]{1,160})\}")
_ANSWER_MARKER_RE = re.compile(
    r"(?:final\s+answer|correct\s+(?:option|choice|answer)|answer|option|choice|result)"
    r"\s*(?:is\b|=|:|\u2014|-)?[ \t]*",
    re.IGNORECASE,
)
# Explicit ways a model marks the option it picked, in descending confidence.
_CHOICE_PATTERNS = (
    re.compile(r"\*\*\s*\(?([A-J])\)?[.:]?\s*\*\*"),
    re.compile(r"(?<![A-Za-z0-9])\(([A-J])\)(?![A-Za-z0-9])"),
    re.compile(r"(?<![A-Za-z0-9])([A-J])[).:](?:\s|$)"),
    re.compile(r"^\s*\(?([A-J])\)?[.:]?\s*$", re.MULTILINE),
)
# Last resort: a bare capital letter standing alone as a word.
_BARE_CHOICE_RE = re.compile(r"(?<![A-Za-z0-9])([A-J])(?![A-Za-z0-9])")
_NUMBER_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
# A response short enough to be nothing but the answer ("C", "7 matches").
# Anything longer is prose that can still carry working, so only its last value
# counts as the result.
_TERSE_ANSWER_WORDS = 6


def _answer_windows(response: str) -> list[tuple[str, bool]]:
    r"""Spans where a model presents its final answer, most explicit first.

    Each span is paired with whether it is *declared* - a ``\boxed{}`` value, the
    text after an "answer:" marker, or a response terse enough to be nothing but
    the answer. Everything inside a declared span is the answer, so every key it
    names counts. The closing line of a longer response is not declared: it can
    still carry working ("7 rounds, so the total is 8"), and only its last value
    is the result.
    """
    text = _THINK_TAG_RE.sub("", response or "").strip()
    if not text:
        return []
    windows: list[tuple[str, bool]] = []
    boxed = _BOXED_RE.findall(text)
    if boxed:
        windows.append((boxed[-1], True))
    markers = list(_ANSWER_MARKER_RE.finditer(text))
    if markers:
        tail = text[markers[-1].end() :].split("\n", 1)[0].strip()
        if tail:
            windows.append((tail[:160], True))
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if lines:
        windows.append((lines[-1][:240], len(text.split()) <= _TERSE_ANSWER_WORDS))
    return windows


def _extract_choice_letters(response: str) -> set[str] | None:
    """Option letters named in the model's final-answer span.

    Returns a set with the chosen letter, an empty set when a window named
    choices but they were all denied or ambiguous, or None when no choice was
    found at all.
    """
    text = _THINK_TAG_RE.sub("", response or "")
    negated = _negated_choice_letters(text)
    saw_denied = False
    for window, _declared in _answer_windows(response):
        explicit = {m.group(1) for pattern in _CHOICE_PATTERNS for m in pattern.finditer(window)}
        bare = {m.group(1) for m in _BARE_CHOICE_RE.finditer(window)}
        if not explicit and not bare:
            continue
        # A letter named as the answer counts before one that merely stands there.
        candidates = (explicit - negated) or (bare - negated)
        if not candidates:
            # Choice letters were found but every one was denied.
            saw_denied = True
            continue
        if len(candidates) == 1:
            return candidates
        # Several are named: the one the answer opens with is the choice, and without one it is ambiguous.
        opening = _opening_choice_letter(window)
        return {opening} if opening is not None and opening in candidates else set()
    if saw_denied:
        return set()
    return None


# A window that opens with a marked option letter: "A) Decrease", "(A) ...", "A: ...", "A." or nothing but "A".
# "A decrease follows" opens with a word, not with a choice.
_CHOICE_OPENING_RE = re.compile(r"\s*(?:\(([A-J])\)|([A-J])(?:[):.]|\s*$))")


def _opening_choice_letter(window: str) -> str | None:
    """The option letter a window opens with, or None when it opens with prose."""
    match = _CHOICE_OPENING_RE.match(window)
    return (match.group(1) or match.group(2)) if match else None


# Ways a model says a letter is the wrong option. A letter denied anywhere in
# the response is never the choice ("option D is incorrect", "not B",
# "C is wrong").
_NEGATED_CHOICE_RES = (
    re.compile(r"\boption\s+([A-J])\b[^.;\n]{0,40}?\b(?:is|are)\s+(?:incorrect|wrong|not\b)", re.IGNORECASE),
    re.compile(r"\b([A-J])\s+is\s+(?:incorrect|wrong)\b"),
    # "not B" (denied) but not "A is not B" (A denied, B is the answer).
    re.compile(r"(?<![A-J]\sis\s)\bnot\s+([A-J])\b"),
    re.compile(r"\b([A-J])\s+is\s+not\b"),
)


def _negated_choice_letters(text: str) -> set[str]:
    """Option letters the response calls wrong, so they cannot be its choice."""
    negated: set[str] = set()
    for pattern in _NEGATED_CHOICE_RES:
        for match in pattern.finditer(text):
            negated.add(match.group(1).upper())
    return negated


def _numbers_equal(candidate: str, expected: str) -> bool:
    """Numeric equality that tolerates the decorations models add to a number."""
    try:
        return float(candidate) == float(expected)
    except (TypeError, ValueError):
        return False


def _final_span_says(response: str, positives: tuple[str, ...], negatives: tuple[str, ...] = ()) -> bool | None:
    """Whether the model's final-answer span settles on `positives` or `negatives`.

    Returns None when the span commits to neither (or names both, which means the
    sentence is still reasoning), so callers can fall back to a looser check
    instead of failing a model on presentation.
    """
    for window, _declared in _answer_windows(response):
        low = window.lower()
        has_positive = any(token in low for token in positives)
        has_negative = any(token in low for token in negatives)
        if has_positive and not has_negative:
            return True
        if has_negative and not has_positive:
            return False
    return None


# Text between a subject and its role that stays inside one clause: no sentence
# end, no comma or semicolon, and no "and" starting the next assignment.
_CLAUSE_GAP = r"(?:(?!\band\b)[^.\n,;]){0,30}?"


_CONCLUSION_RE = re.compile(r"(?i)\b(?:conclusion|therefore|thus|hence|final answer|answer|so)\b")


def _assigns_roles(response: str, roles: dict[str, str]) -> bool:
    """True when the response's conclusion names each subject as its role, and
    never as another.

    Written for knights-and-knaves style puzzles, where the graded content is the
    assignment itself. Subjects match case-sensitively ("A" is not the article
    "a"); roles do not ("Knight"). Markdown emphasis and conclusion tables
    ("| A | Knight |") are read. The wrong-role check looks only at the
    conclusion - the text after the last "therefore/thus/so/conclusion/answer",
    else the closing 600 characters - because an explanation walks through the
    wrong case ("Suppose A is a knave ... contradiction") before ruling it out.
    The old whole-response check failed every correct, explained answer.
    """
    text = _THINK_TAG_RE.sub("", response or "")
    text = re.sub(r"[*_`]", "", text)
    markers = list(_CONCLUSION_RE.finditer(text))
    tail = text[markers[-1].start() :] if markers else text[-600:]

    def assigns(subject: str, role: str, scope: str, loose: bool = True) -> bool:
        r = rf"(?i:{re.escape(role)})"
        verbs = r"(?:is|=|:|must be|has to be)" if loose else r"(?:is|=|:|must be)"
        forward = re.search(rf"\b{re.escape(subject)}\b\s*{verbs}{_CLAUSE_GAP}\b{r}\b", scope)
        backward = re.search(rf"\b{r}\b{_CLAUSE_GAP}\b(?:is|=|:)\s*(?:person\s+)?{re.escape(subject)}\b", scope)
        table = re.search(rf"(?m)^\s*\|?\s*{re.escape(subject)}\s*\|\s*{r}\b", scope)
        return bool(forward or backward or table)

    for subject, role in roles.items():
        if not (assigns(subject, role, tail) or assigns(subject, role, text)):
            return False
        for other in set(roles.values()) - {role}:
            if assigns(subject, other, tail, loose=False):
                return False
    return True


def _extract_answer_numbers(response: str) -> set[str] | None:
    """Numbers a model offered as its result, or None when it offered none."""
    for window, declared in _answer_windows(response):
        numbers = [m.group(0).replace(",", "") for m in _NUMBER_RE.finditer(window)]
        if not numbers:
            continue
        return set(numbers) if declared else {numbers[-1]}
    return None


# ---------------------------------------------------------------------------
# Grader for creative_svg_theme_pack
#
# This test is graded against a real consumer, not a keyword wish-list. The
# SharedLLM UI tiles a theme's motif by handing it to CSS as
# url("data:image/svg+xml,<encodeURIComponent(tile)>") and letting it repeat as
# a background (services/ui/src/themes/siteTheme.ts motifPattern(), consumed by
# body { background-image } in index.css). Three properties of that consumer are
# not stylistic preferences, so they are checked structurally:
#
#   * The tile must be square with width == height == the viewBox extent. CSS
#     repeats a background at its intrinsic size on a square lattice; a tile
#     whose width and height differ (or whose viewBox is not the same box) seams
#     at every edge instead of being invisible.
#   * Colours must arrive as the {{accent}} / {{accentAlt}} placeholders the
#     motif generator substitutes per theme. A baked hex value is a tile that
#     looks wrong on every theme except the one it was written for.
#   * The motif is decoration behind text, so it carries no glyphs: no <text>,
#     no font-family. The repository ships zero font files, so any <text> would
#     silently fall back to whatever the render host happens to have.
#
# The second deliverable is a <symbol> sprite sheet, following the convention
# already in the repo (services/ui/public/icons.svg): a root <svg> with no
# viewBox, one <symbol> per icon, each with its own viewBox and a kebab-case
# "<name>-icon" id. That file is currently dead - nothing references it - which
# is precisely why a generated sheet has to be self-describing.
# ---------------------------------------------------------------------------

_SVG_NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")
_SVG_ATTR_RE = re.compile(r"""([a-zA-Z-]+)\s*=\s*["']([^"']*)["']""")
_SVG_HEX_RE = re.compile(r"#[0-9a-fA-F]{3,8}\b")
# A <symbol> id that follows the repo's own sprite-sheet convention.
_SVG_SYMBOL_ID_RE = re.compile(r"""id\s*=\s*["']([a-z0-9]+(?:-[a-z0-9]+)*-icon)["']""")

# stroke-width: the shipped motifs use 1, 1.4 and 1.5.
_SVG_STROKE_WIDTH_RANGE = (0.8, 2.0)
# stroke-opacity: the shipped motifs span 0.06 (hud lattice) to 0.22 (bloom
# pollen centre). Anything darker stops reading as a background texture.
_SVG_STROKE_OPACITY_RANGE = (0.04, 0.30)
_SVG_SPRITE_MIN_SYMBOLS = 6


def _svg_roots(response: str) -> list[str]:
    """Every top-level-ish <svg ...> ... </svg> or <svg .../> block in the answer."""
    out: list[str] = []
    for match in re.finditer(r"<svg\b", response, re.IGNORECASE):
        start = match.start()
        # Self-closing root: <svg ... />
        head_end = response.find(">", start)
        if head_end == -1:
            continue
        if response[head_end - 1] == "/":
            out.append(response[start : head_end + 1])
            continue
        close = response.lower().find("</svg>", head_end)
        if close == -1:
            continue
        out.append(response[start : close + len("</svg>")])
    return out


def _svg_root_attrs(block: str) -> dict[str, str]:
    head = block[: block.find(">") + 1]
    return {m.group(1).lower(): m.group(2) for m in _SVG_ATTR_RE.finditer(head)}


def _svg_is_seamless_tile(block: str) -> bool:
    """width == height == the viewBox extent, so the tile repeats without a seam."""
    attrs = _svg_root_attrs(block)
    width = _SVG_NUM_RE.search(attrs.get("width", ""))
    height = _SVG_NUM_RE.search(attrs.get("height", ""))
    viewbox = _SVG_NUM_RE.findall(attrs.get("viewbox", ""))
    if not (width and height and len(viewbox) >= 4):
        return False
    try:
        w, h = float(width.group(0)), float(height.group(0))
        vx, vy, vw, vh = (float(v) for v in viewbox[:4])
    except ValueError:
        return False
    return w == h and vw == vh and abs(w - vw) < 1e-6 and vx == 0 and vy == 0 and w > 0


def _svg_wireframe_is_valid(block: str) -> bool:
    """Line art: fill="none" somewhere in the root/group and a hairline stroke-width.

    stroke-width and stroke-opacity are checked per-attribute across the whole
    block, because a motif may set them on a group or on each shape.
    """
    if 'fill="none"' not in block and "fill='none'" not in block:
        return False
    widths = []
    opacities = []
    for name, value in _SVG_ATTR_RE.findall(block):
        name = name.lower()
        number = _SVG_NUM_RE.search(value)
        if name == "stroke-width" and number:
            widths.append(float(number.group(0)))
        elif name == "stroke-opacity" and number:
            opacities.append(float(number.group(0)))
    lo_w, hi_w = _SVG_STROKE_WIDTH_RANGE
    lo_o, hi_o = _SVG_STROKE_OPACITY_RANGE
    if not widths or not all(lo_w <= v <= hi_w for v in widths):
        return False
    return bool(opacities) and all(lo_o <= v <= hi_o for v in opacities)


def _svg_uses_theme_placeholders(block: str) -> bool:
    """Colours come from {{accent}} / {{accentAlt}}, never a baked hex literal."""
    if not re.search(r"\{\{\s*accent\s*\}\}", block, re.IGNORECASE):
        return False
    if not re.search(r"\{\{\s*accentAlt\s*\}\}", block, re.IGNORECASE):
        return False
    # A hard-coded hex would defeat the point of a theme tile. Allow the
    # #RRGGBBAA alpha form only if it is not on a stroke/fill attribute - i.e.
    # reject any hex that appears as an attribute value at all.
    for _name, value in _SVG_ATTR_RE.findall(block):
        if _SVG_HEX_RE.search(value):
            return False
    return not _SVG_HEX_RE.search(block)


def _svg_has_glyphs(block: str) -> bool:
    """<text>/<tspan>/<textPath> or a font-family: both are banned in a motif."""
    if re.search(r"<\s*(text|tspan|textPath)\b", block, re.IGNORECASE):
        return True
    return bool(re.search(r"font-family", block, re.IGNORECASE))


def _svg_sprite_symbols(block: str) -> list[str]:
    """Ids of <symbol> elements that follow the repo's "<name>-icon" convention."""
    symbols = re.findall(r"<\s*symbol\b[^>]*", block, re.IGNORECASE)
    out = []
    for sym in symbols:
        ident = _SVG_SYMBOL_ID_RE.search(sym)
        viewbox = re.search(r"""viewBox\s*=\s*["']([^"']+)["']""", sym)
        if ident and viewbox:
            out.append(ident.group(1))
    return out


def _grade_svg_theme_pack(response: str) -> bool:
    """Grade creative_svg_theme_pack against the real SharedLLM tile consumer.

    Returns True only when the answer contains BOTH deliverables in a form the
    consumer would actually accept: one seamless placeholder-coloured motif tile
    and one <symbol> sprite sheet. A keyword check would pass a rectangular,
    hex-baked, glyph-bearing tile that seams and fights the theme - the exact
    failure mode the test exists to catch.
    """
    if not response or "<svg" not in response.lower():
        return False
    blocks = _svg_roots(response)
    if not blocks:
        return False

    tile = None
    sprite = None
    for block in blocks:
        symbols = _svg_sprite_symbols(block)
        if len(symbols) >= _SVG_SPRITE_MIN_SYMBOLS and sprite is None:
            sprite = block
            continue
        if tile is None and _svg_is_seamless_tile(block) and _svg_uses_theme_placeholders(block):
            tile = block

    if tile is None or not _svg_wireframe_is_valid(tile) or _svg_has_glyphs(tile):
        return False
    if sprite is None or _svg_has_glyphs(sprite):
        return False
    # The tile must actually be drawn with more than the <svg> wrapper.
    body = re.sub(r"^<svg\b[^>]*>|</svg>$", "", tile, flags=re.IGNORECASE)
    return bool(re.search(r"<\s*(path|circle|ellipse|rect|line|polyline|polygon|g)\b", body, re.IGNORECASE))


# Per-chunk stream timeouts: read applies to the gap BETWEEN stream lines, not
# total request time. Large prompts (15k+ tokens) plus slow generation on big
# MoE models can run for many minutes; a hard non-streaming deadline kills
# healthy requests mid-generation (llama-server logs "Connection handling
# canceled" and the benchmark scores an empty result).
_STREAM_TIMEOUT = httpx.Timeout(connect=10.0, read=600.0, write=60.0, pool=10.0)


async def _read_chat_stream(resp: httpx.Response) -> dict:
    """Accumulate an Ollama-style NDJSON /api/chat stream into text + final metrics."""
    parts: list[str] = []
    think_parts: list[str] = []
    final: dict[str, Any] = {}
    async for line in resp.aiter_lines():
        stripped = line.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
        except ValueError:
            continue
        if not isinstance(obj, dict):
            continue
        msg = obj.get("message") or {}
        chunk = msg.get("content") or ""
        if chunk:
            parts.append(chunk)
        think_chunk = msg.get("thinking") or ""
        if think_chunk:
            think_parts.append(think_chunk)
        if obj.get("done"):
            final = obj
    return {
        "content": "".join(parts),
        "thinking": "".join(think_parts),
        "eval_count": int(final.get("eval_count") or 0),
        "eval_duration": int(final.get("eval_duration") or 0),
        "prompt_eval_count": int(final.get("prompt_eval_count") or 0),
        "prompt_eval_duration": int(final.get("prompt_eval_duration") or 0),
    }


async def _read_generate_stream(resp: httpx.Response) -> dict:
    """Accumulate an Ollama-style NDJSON /api/generate stream into text + final metrics."""
    parts: list[str] = []
    think_parts: list[str] = []
    final: dict[str, Any] = {}
    async for line in resp.aiter_lines():
        stripped = line.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
        except ValueError:
            continue
        if not isinstance(obj, dict):
            continue
        chunk = obj.get("response") or ""
        if chunk:
            parts.append(chunk)
        think_chunk = obj.get("thinking") or ""
        if think_chunk:
            think_parts.append(think_chunk)
        if obj.get("done"):
            final = obj
    return {
        "content": "".join(parts),
        "thinking": "".join(think_parts),
        "eval_count": int(final.get("eval_count") or 0),
        "eval_duration": int(final.get("eval_duration") or 0),
        "prompt_eval_count": int(final.get("prompt_eval_count") or 0),
        "prompt_eval_duration": int(final.get("prompt_eval_duration") or 0),
    }


# Reasoning budget resolution (per-model driven):
# 1. Model profile "reasoning-budget" (models.ini section or {alias}.profile.json)
#    - the authoritative per-model setting.
# 2. Benchmark-wide default "reasoning-budget" in the [benchmark] ini section
#    (settable once, applies to every model without its own budget).
# 3. No budget at all: the benchmark sends no reasoning_budget and disables
#    the thinking phase. Per-test "reasoning_budget" values no longer toggle
#    thinking - the model itself decides how much it thinks, per its profile.
# Each run records the effective "think"/"reasoning_budget" per result so runs
# stay comparable and inspectable.
REASONING_HEAVY_BUDGET = 2048


def _benchmark_default(key: str) -> str | None:
    """Read a benchmark-wide default from the ``[benchmark]`` ini section.

    Env overrides (BENCHMARK_REASONING_BUDGET / BENCHMARK_THINKING) win over
    the ini so CI and ad-hoc runs can override without editing persistent
    config. Returns None when unset.
    """
    env_map = {
        "reasoning-budget": ("BENCHMARK_REASONING_BUDGET", None),
        "thinking": ("BENCHMARK_THINKING", None),
        "think": ("BENCHMARK_THINKING", None),
    }
    env_name, _ = env_map.get(key, (None, None))
    if env_name:
        env_val = os.getenv(env_name, "").strip()
        if env_val:
            return env_val
    for ini in _models_ini_candidates():
        try:
            if not ini.exists():
                continue
            cp = configparser.ConfigParser(delimiters=("=",))
            cp.read(ini)
            for section in ("benchmark", "benchmarks"):
                if cp.has_section(section) and key in cp[section]:
                    value = cp[section][key]
                    if isinstance(value, str) and value.strip():
                        return value.strip()
        except Exception:
            continue
    return None


def _benchmark_reasoning_budget() -> int | None:
    """Settable benchmark-wide reasoning budget (tokens), or None for 'no budget'."""
    value = _benchmark_default("reasoning-budget") or _benchmark_default("reasoning_budget")
    if value is None:
        return None
    try:
        return int(value)
    except ValueError:
        return None


def _benchmark_thinking() -> bool | None:
    """Settable benchmark-wide thinking toggle, or None for 'let the budget decide'."""
    value = _benchmark_default("thinking") or _benchmark_default("think")
    if value is None:
        return None
    normalized = value.strip().lower()
    if normalized in ("on", "true", "1", "yes"):
        return True
    if normalized in ("off", "false", "0", "no", "auto"):
        return False
    return None


# Task-shape tiers for per-benchmark reasoning estimates (tokens a competent
# model needs for its thinking phase on that test). benchmark_tests.json ships
# explicit per-test "reasoning_estimate" values generated by
# scripts/gen_reasoning_estimates.py from these same rules; the fallbacks here
# keep ad-hoc test dicts working.
_EST_UI_GAME_CATEGORIES = {"gamedev", "gamedev_alt", "retrogames", "youtuber", "mobilegames"}
_EST_CODE_CATEGORIES = {
    "coding",
    "appdev",
    "webdev",
    "linux_driver",
    "iac",
    "android",
    "typescript",
    "rpm",
    "usb",
    "networking",
    "bash",
    "basic",
    "pascal",
}
_EST_DELIBERATE_CATEGORIES = {
    "gpqa_diamond",
    "hle",
    "math_hard",
    "mmlu_pro",
    "logic",
    "reasoning",
    "metacog",
    "agentic",
    "code_review",
}


def _test_reasoning_estimate(test: dict) -> int:
    """Calculated reasoning-token need for this specific benchmark.

    An explicit per-test "reasoning_estimate" field always wins; otherwise the
    task shape decides: UI games reason about whole program architectures,
    runnable-program categories plan code and edge cases, exam-style categories
    deliberate before answering, everything else reasons briefly if at all.
    """
    explicit = int(test.get("reasoning_estimate") or 0)
    if explicit:
        return explicit
    category = str(test.get("category") or "")
    if str(test.get("type") or "") == "ui" or category in _EST_UI_GAME_CATEGORIES:
        tier = 4096
    elif category in _EST_CODE_CATEGORIES:
        tier = 3072
    elif category in _EST_DELIBERATE_CATEGORIES:
        tier = 2048
    else:
        tier = 1024
    # A test flagged heavy-reasoning should never estimate below its threshold.
    return max(tier, int(test.get("reasoning_budget") or 0))


def _effective_reasoning_budget(model: str | None) -> int | None:
    """Effective reasoning budget for a model: per-model profile wins, then the
    settable benchmark-wide default, then None = no budget (thinking off)."""
    if model is not None:
        budget = _model_reasoning_budget(model)
        if budget is not None:
            return budget
    return _benchmark_reasoning_budget()


def _effective_thinking(model: str | None) -> bool:
    """Whether the thinking phase is enabled for a model run.

    Explicit ``thinking``/``think`` toggle in the model profile wins; then the
    benchmark-wide default; otherwise thinking is enabled only when an
    effective reasoning budget is set (no budget = no thinking).
    """
    if model is not None:
        toggle = _model_thinking(model)
        if toggle is not None:
            return toggle
    toggle = _benchmark_thinking()
    if toggle is not None:
        return toggle
    budget = _effective_reasoning_budget(model)
    return budget is not None and budget > 0


def _test_reasoning_budget(test: dict, model: str | None = None) -> int | None:
    """Effective reasoning budget for (test, model). Per-model/per-benchmark
    resolution only: legacy per-test ``reasoning_budget`` values are NOT used
    to enable thinking anymore - model profiles decide."""
    return _effective_reasoning_budget(model)


def _test_thinking(test: dict, model: str | None = None) -> bool:
    """Whether this (test, model) run has the thinking phase enabled."""
    return _effective_thinking(model)


def _test_num_predict(test: dict, model: str | None = None) -> int:
    """Per-test token cap.

    When the thinking phase is enabled (model profile or benchmark default
    budget), the cap gets DOUBLED per-test reasoning headroom (base + 2 x
    estimate) so the thinking phase plus the complete answer fit without
    truncation - the failure mode that stranded reasoning models on large UI
    tests with empty, length-capped responses. Without a budget the cap is the
    plain test base.
    """
    base = int(test.get("num_predict", 4000))
    if not _test_thinking(test, model):
        return base
    return base + 2 * _test_reasoning_estimate(test)


#: How much more room the answer phase gets when the first cap ran out with
#: thinking on. A model that reasons whether or not it is asked to (Inkling 2
#: Mini, lfm2.5) can spend a second cap of the same size reasoning again and
#: still answer nothing: the observed failure was a run cut off at exactly
#: twice its num_predict, with both phases used up on thinking.
PHASE2_THINKING_HEADROOM = 2


def _phase2_num_predict(num_predict: int, think_on: bool, ctx: int, prompt_tokens: int) -> int:
    """The answer phase's cap, and whether the context window allows it.

    The nudge exists to get an answer out of a run that used its whole budget,
    so it must not be handed the same budget that already proved too small.
    With thinking on it is doubled, then clamped into the live window like any
    other request so a larger second phase cannot itself be truncated.
    """
    requested = num_predict * (PHASE2_THINKING_HEADROOM if think_on else 1)
    return turn_budget(ctx, prompt_tokens, requested)


# Quick Benchmark: a 27-test all-round group that runs in well under an hour per model,
# for checking a settings change or a new model without the full ~300-test suite.
# It is a selection of existing tests (the web layer expands it to test_ids), so
# every result still files under its real category and keeps its history.
#
# Chosen for disagreement between models, not for coverage of the file: tests the
# stored results show splitting models (pass rate away from 0 and 1), the
# frontier_diagnostics set built to discriminate, objective grading (keyed
# answers, runnable code, rendered UI) wherever a category offers it, and the
# faster test of any equally good pair. Keyed tests that every model passes
# (ifeval, knowledge, hle) measure nothing here and are left out.
QUICK_BENCHMARK_GROUP = "quick_benchmark"
QUICK_BENCHMARK_IDS: tuple[str, ...] = (
    # Hard knowledge and math (keyed)
    "gpqa_infinite_well_half",
    "gpqa_henderson_hasselbalch",
    "math_hard_geometric_infinite",
    "frontier_math_worker_rates",
    # Reasoning and logic
    "frontier_reasoning_label_swaps",
    "logic_knights",
    "logic_schedule",
    "meta_loop_detect",
    # Grounding: admit what a passage does not say; follow it over habit
    "frontier_grounding_absent",
    "frontier_grounding_counterfactual",
    # Instruction following, exact formats, tool calls
    "frontier_tool_schema_call",
    "frontier_json_feature_patch",
    "frontier_transform_sorted_tsv",
    "instruction_adherence",
    "device_status",
    # Long context and agentic state
    "frontier_context_first_stable_build",
    "frontier_agent_idempotent_ledger",
    # Code that is run, not read
    "frontier_debug_boundary",
    "frontier_api_ticket_contract",
    "app_todo_crud",
    "db_atomic_transfer",
    "bash_csv_sums",
    "frontier_review_async_fetch",
    "code_trace_late_binding",
    # A rendered UI game each: 2D canvas and 3D
    "game_breakout_rt",
    "game_3d_cube",
    # Writing
    "story_start",
)


# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s]: %(message)s")
logger = logging.getLogger("benchmark_suite")


class LLMModelBenchmark:
    """
    Refactored benchmark suite separating functional capabilities from resource footprints.
    """

    def __init__(self):
        ollama_env = os.getenv("OLLAMA_SERVER_URLS", "")
        if ollama_env:
            self.OLLAMA_SERVER_URLS = [u.strip() for u in ollama_env.split(",") if u.strip()]
        else:
            self.OLLAMA_SERVER_URLS = [
                "http://localhost:8080",
                "http://llama-server:8080",
                "http://llama-server-primary:11434",
                "http://llama-server-secondary:11434",
            ]

        proxy_env = os.getenv("PROXY_SERVER_URLS", "")
        if proxy_env:
            self.PROXY_SERVER_URLS = [u.strip() for u in proxy_env.split(",") if u.strip()]
        else:
            self.PROXY_SERVER_URLS = [
                "http://localhost:11434",
                "http://alpaca-proxy:11434",
                "http://alpaca-proxy-primary:11434",
                "http://alpaca-proxy-secondary:11445",
            ]
        self.RESULTS_DIR = Path("data/llm_benchmarks")
        self.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        self.MODELS_DIR = self.RESULTS_DIR / "models"
        self.ARTIFACTS_DIR = Path("data/artifacts")
        self.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        self.MODELS_DIR.mkdir(parents=True, exist_ok=True)
        self.tests_config = self._load_tests_config()
        self._last_online_request: dict[str, float] = {}
        self._rate_limit_retry_floor = 30.0
        # Resolved backend context windows (model -> n_ctx), cached per instance.
        self._ctx_cache: dict[str, int] = {}

    def _is_code_or_ui_test(self, test: dict) -> bool:
        return test.get("type") in {"code", "ui"} or test.get("category") in self.CODE_CATEGORIES

    def _online_num_predict(self, test: dict, model: str) -> int:
        if self._is_code_or_ui_test(test):
            return max(1, int(test.get("num_predict", 4000)))
        return _test_num_predict(test, model)

    async def _effective_num_predict(self, model: str, prompt: str, requested: int) -> int:
        """Clamp a generation budget into the live backend context window.

        Raises RuntimeError (propagates to the caller's error handling) when
        the context window cannot be determined - guessing would reintroduce
        the silent-truncation bug this guard exists to prevent.
        """
        ctx = await resolve_context_window(model, self.PROXY_SERVER_URLS, self._ctx_cache, "general/benchmark")
        return turn_budget(ctx, estimate_prompt_tokens([{"role": "user", "content": prompt}]), requested)

    async def _phase2_cap(self, model: str, prompt: str, answer: str, nudge: str, num_predict: int, think_on: bool) -> int:
        """The cap for the answer phase, sized against the window the nudge leaves."""
        ctx = await resolve_context_window(model, self.PROXY_SERVER_URLS, self._ctx_cache, "general/benchmark phase 2")
        estimated = estimate_prompt_tokens(
            [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": answer},
                {"role": "user", "content": nudge},
            ]
        )
        return _phase2_num_predict(num_predict, think_on, ctx, estimated)

    @staticmethod
    def _proxy_headers(extra: dict[str, str] | None = None) -> dict[str, str]:
        headers = dict(extra or {})
        key = os.getenv("ALPACA_API_KEY", "").strip()
        if key:
            headers.setdefault("Authorization", f"Bearer {key}")
            headers.setdefault("X-API-Key", key)
        return headers

    @staticmethod
    def _sanitize_model_filename(model: str) -> str:
        return re.sub(r"[/:.]", "_", model)

    @staticmethod
    def compute_test_hash(test_dict: dict) -> str:
        """Compute a stable content hash for a benchmark test definition.

        Used to detect when a test prompt, expected value, attachments, or code
        directive has changed since a model was benchmarked.
        """
        if not isinstance(test_dict, dict):
            return ""
        atts = [a.get("name", "") for a in test_dict.get("attachments", []) if isinstance(a, dict)]
        test_id = str(test_dict.get("id") or "")
        is_code_test = test_dict.get("type") in ("code", "ui") or test_dict.get("category") in (
            LLMModelBenchmark.CODE_CATEGORIES
        )
        canonical = {
            "id": test_id,
            "prompt": (test_dict.get("prompt") or "").strip(),
            "expected": str(test_dict.get("expected") or "").strip(),
            "expected_output": str(test_dict.get("expected_output") or "").strip(),
            "type": test_dict.get("type", "functional"),
            "kind": test_dict.get("kind", "text"),
            "attachments": sorted(atts),
        }
        if is_code_test:
            canonical["grader_directive"] = LLMModelBenchmark.GRADER_DIRECTIVE_VERSION
            canonical["code_grader"] = LLMModelBenchmark.CODE_GRADER_VERSION
        grader_version = LLMModelBenchmark.FUNCTIONAL_GRADER_VERSIONS.get(test_id)
        if grader_version:
            canonical["functional_grader"] = grader_version
        if canonical["expected"]:
            canonical["objective_grader"] = LLMModelBenchmark.OBJECTIVE_GRADER_VERSION
        if test_dict.get("review_only"):
            canonical["review_only"] = True
        dumped = json.dumps(canonical, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(dumped.encode("utf-8")).hexdigest()[:12]

    @staticmethod
    def _is_rate_limited_result(test_result: dict) -> bool:
        """True when a test result failed because of a provider rate limit (HTTP 429)."""
        err = (test_result.get("error") or "").lower()
        return "429" in err or "rate limit" in err

    # Minimum wall-clock seconds to wait between requests to a given online
    # provider. Free tiers throttle hard (Gemini free = 20 req/min), and a
    # burst of fast benchmark calls exhausts the window, cascading into 429s.
    _ONLINE_PACE_SECONDS: ClassVar[dict[str, float]] = {
        "gemini": 3.5,  # 20 req/min free tier -> one request every 3s
        "openrouter": 1.2,  # generous free tier; keep a little headroom
        "opencode_zen": 1.2,
        "huggingface": 1.2,
        "cloudflare": 1.2,
        "groq": 1.2,
    }

    def _pace_online_request(self, model: str) -> None:
        """Enforce a minimum interval between requests to the same online provider.

        Called before every online benchmark request. Sleeps until the
        per-provider pace window has elapsed since the last request so a fast
        local run does not blow through a free-tier quota window in seconds.
        """
        provider, _ = online_model_provider.parse_model_identifier(model)
        min_gap = self._ONLINE_PACE_SECONDS.get(provider, 0.0)
        if min_gap <= 0:
            return
        now = time.time()
        last = self._last_online_request.get(provider, 0.0)
        wait = min_gap - (now - last)
        if wait > 0:
            time.sleep(wait)
        self._last_online_request[provider] = time.time()

    @staticmethod
    def _merge_run_history(existing: dict | None, incoming: dict) -> dict:
        """Merge a fresh test result into a previously stored one, tracking run history.

        ``run_count`` counts how many times the model has run this test (total
        attempts), ``fail_count`` how many of those attempts did not pass. When the
        test has been seen before the counters carry over and increment; a brand-new
        test starts at 1 / (1 if it failed else 0). The incoming result (latest run)
        wins for all other fields.
        """
        merged = dict(incoming)
        run_id = incoming.get("run_id")
        if run_id and ((not existing and "run_count" in incoming) or (existing and existing.get("run_id") == run_id)):
            merged["run_count"] = int((existing or incoming).get("run_count") or 1)
            merged["fail_count"] = int((existing or incoming).get("fail_count") or 0)
            return merged
        merged["run_id"] = run_id or uuid.uuid4().hex
        prev_runs = 0
        prev_fails = 0
        if isinstance(existing, dict):
            prev_runs = int(existing.get("run_count") or 0)
            prev_fails = int(existing.get("fail_count") or 0)
        merged["run_count"] = prev_runs + 1
        merged["fail_count"] = prev_fails + (0 if incoming.get("success") else 1)
        return merged

    def save_per_model_result(
        self,
        model_data: dict,
        mode: str,
        use_proxy: bool,
        generated_at: str | None = None,
    ) -> Path | None:
        """Persist a single model's results to a per-model file so results follow the model.

        Merges by test_id rather than overwriting, so a partial re-run (e.g. only a
        handful of categories or a manual re-run of a few tests) never wipes results
        for categories that were not part of this invocation.
        """
        model = model_data.get("model")
        if not model:
            return None
        file_path = self.MODELS_DIR / f"general_{self._sanitize_model_filename(model)}.json"

        existing = None
        if file_path.exists():
            try:
                with open(file_path) as f:
                    existing = json.load(f)
            except Exception:
                existing = None

        if existing and isinstance(existing.get("results"), list) and existing["results"]:
            entry = existing["results"][0]
            for cat_key, cat_block in model_data.items():
                if not cat_key.startswith("category_") or not isinstance(cat_block, dict):
                    continue
                incoming = cat_block.get("tests", [])
                cur_tests = entry.get(cat_key, {}).get("tests", []) if isinstance(entry.get(cat_key), dict) else []
                by_id = {t.get("test_id"): t for t in cur_tests}
                for t in incoming:
                    merged_test = self._merge_run_history(by_id.get(t.get("test_id")), t)
                    t.update(merged_test)
                    by_id[t.get("test_id")] = merged_test
                merged = list(by_id.values())
                entry[cat_key] = self._calculate_category_stats(merged)
            entry["last_updated"] = time.strftime("%Y-%m-%dT%H:%M:%S")
            # generated_at is the latest run that wrote here: keeping the file's
            # first date made a run tonight show up in the dashboard as August.
            existing.setdefault("first_generated_at", existing.get("generated_at"))
            existing["generated_at"] = generated_at or time.strftime("%Y-%m-%dT%H:%M:%S")
            if model_data.get("run_id"):
                existing["run_id"] = model_data.get("run_id")
            if model_data.get("provenance"):
                existing["provenance"] = model_data.get("provenance")
            tmp = file_path.with_suffix(".json.tmp")
            with open(tmp, "w") as f:
                json.dump(existing, f, indent=2, default=str)
            os.replace(tmp, file_path)
            return file_path

        for cat_key, cat_block in model_data.items():
            if cat_key.startswith("category_") and isinstance(cat_block, dict):
                for test_result in cat_block.get("tests", []):
                    test_result.update(self._merge_run_history(None, test_result))
        per_model = {
            "benchmark_version": "3.0.0",
            "generated_at": generated_at or time.strftime("%Y-%m-%dT%H:%M:%S"),
            "benchmark_type": "proxy" if use_proxy else "direct",
            "benchmark_mode": mode,
            "models_tested": 1,
            "per_model": True,
            "model": model,
            "run_id": model_data.get("run_id"),
            "provenance": model_data.get("provenance"),
            "results": [model_data],
        }
        with open(file_path, "w") as f:
            json.dump(per_model, f, indent=2, default=str)
        return file_path

    def save_test_result_incremental(
        self,
        model: str,
        category: str,
        test_result: dict,
        mode: str,
        use_proxy: bool,
        generated_at: str | None = None,
        record_run: bool = True,
        run_id: str | None = None,
    ) -> Path | None:
        """Write a single test result to the per-model file immediately after it completes.

        This is the source of truth for resumability: even if the whole run is killed
        (OOM, cancelled, crash) the already-completed tests are persisted per-test and a
        subsequent run with `resume=True` will skip them.
        """
        if not model:
            return None
        file_path = self.MODELS_DIR / f"general_{self._sanitize_model_filename(model)}.json"
        now = time.strftime("%Y-%m-%dT%H:%M:%S")
        per_model = None
        if file_path.exists():
            try:
                with open(file_path) as f:
                    per_model = json.load(f)
            except Exception:
                per_model = None
        if not per_model or not isinstance(per_model.get("results"), list) or not per_model["results"]:
            per_model = {
                "benchmark_version": "3.0.0",
                "generated_at": generated_at or now,
                "benchmark_type": "proxy" if use_proxy else "direct",
                "benchmark_mode": mode,
                "models_tested": 1,
                "per_model": True,
                "model": model,
                "run_id": run_id or test_result.get("run_id"),
                "provenance": test_result.get("provenance"),
                "results": [{"model": model}],
            }
        entry = per_model["results"][0]
        entry.setdefault("model", model)
        if run_id or test_result.get("run_id"):
            entry["run_id"] = run_id or test_result.get("run_id")
        if test_result.get("provenance"):
            entry["provenance"] = test_result.get("provenance")
        cat_key = f"category_{category}"
        cat_block = entry.get(cat_key)
        tests = cat_block.get("tests", []) if isinstance(cat_block, dict) else []
        tid = test_result.get("test_id")
        incoming = dict(test_result)
        if record_run:
            incoming["run_id"] = run_id or uuid.uuid4().hex
        else:
            incoming.setdefault("run_id", run_id or uuid.uuid4().hex)
            incoming.setdefault("run_count", 1)
            incoming.setdefault("fail_count", 0 if incoming.get("success") else 1)
        replaced = False
        for idx, t in enumerate(tests):
            if t.get("test_id") == tid:
                merged = self._merge_run_history(t, incoming) if record_run else {**t, **incoming}
                tests[idx] = merged
                replaced = True
                break
        if not replaced:
            merged = self._merge_run_history(None, incoming) if record_run else incoming
            tests.append(merged)
        test_result.update(merged)
        entry[cat_key] = self._calculate_category_stats(tests)
        per_model["last_updated"] = now
        tmp = file_path.with_suffix(".json.tmp")
        with open(tmp, "w") as f:
            json.dump(per_model, f, indent=2, default=str)
        os.replace(tmp, file_path)
        return file_path

    def delete_model_results(self, model: str) -> bool:
        """Remove a model's per-model result file and its saved artifacts. Returns True if anything was removed."""
        if not model:
            return False
        removed = False

        # Gather all plausible alias strings and sanitized variants
        clean_model = model.strip()
        base_no_latest = clean_model.removesuffix(":latest").removesuffix("--latest")
        variants = {
            clean_model,
            base_no_latest,
            f"{base_no_latest}:latest",
            f"{base_no_latest}--latest",
            clean_model.replace("--", ":"),
            clean_model.replace(":", "--"),
            clean_model.replace("--", "_"),
            clean_model.replace(":", "_"),
            clean_model.removesuffix(".gguf"),
            clean_model.split("/")[-1],
        }
        sanitized_variants = {self._sanitize_model_filename(v) for v in variants if v}

        # 1. Check exact candidate filenames
        for sv in sanitized_variants:
            file_path = self.MODELS_DIR / f"general_{sv}.json"
            if file_path.exists():
                try:
                    file_path.unlink()
                    removed = True
                except Exception:
                    pass

        # 2. Check all remaining per-model files by inspecting their model payload
        if self.MODELS_DIR.exists():
            for pm_path in list(self.MODELS_DIR.glob("general_*.json")):
                try:
                    with open(pm_path, encoding="utf-8") as f:
                        data = json.load(f)
                    pm_model = data.get("model") or ""
                    if pm_model and (
                        pm_model in variants
                        or pm_model in sanitized_variants
                        or self._sanitize_model_filename(pm_model) in sanitized_variants
                    ):
                        pm_path.unlink()
                        removed = True
                except Exception:
                    pass

        # 3. Clean matching artifacts
        if self.ARTIFACTS_DIR.exists():
            for sv in sanitized_variants:
                for artifact in self.ARTIFACTS_DIR.glob(f"{sv}__*"):
                    try:
                        artifact.unlink()
                        removed = True
                    except Exception:
                        pass
        return removed

    def _load_tests_config(self) -> dict[str, list[dict]]:
        filepath = os.getenv("BENCHMARK_TESTS_JSON", "benchmark_tests.json")
        if os.path.exists(filepath):
            try:
                with open(filepath) as f:
                    config = json.load(f)
                required = ["coding", "reasoning", "instruction", "creative", "home_automation"]
                if all(req in config for req in required):
                    for cat in required:
                        for test in config[cat]:
                            test["category"] = cat
                    print(f"[benchmark] Successfully loaded dynamic tests config from {filepath}")
                    return config
            except Exception as e:
                print(f"[benchmark] Error loading {filepath}: {e}. Falling back to hardcoded defaults.")
        return {}

    async def discover_ollama_models(self, base_url: str) -> list[str]:
        """Dynamically discover available models from Ollama endpoint, excluding image models."""
        try:
            async with httpx.AsyncClient(timeout=3.0) as client:
                response = await client.get(f"{base_url}/api/tags")
                if response.status_code == 200:
                    data = response.json()
                    models = []
                    for model in data.get("models", []):
                        name = model.get("name")
                        if not name:
                            continue
                        is_image = False
                        if model.get("type") == "image":
                            is_image = True
                        details = model.get("details") or {}
                        if details.get("family") == "stable-diffusion":
                            is_image = True
                        families = details.get("families") or []
                        if "stable-diffusion" in families:
                            is_image = True
                        name_lower = name.lower()
                        if any(
                            k in name_lower
                            for k in ("stable-diffusion", "flux", "sdxl", "qwen-rapid-aio", "qwen-image-edit")
                        ):
                            is_image = True
                        if not is_image:
                            models.append(name)
                    print(f"[discover] Discovered {len(models)} text models from {base_url}")
                    return models
                return []
        except Exception as e:
            print(f"[discover] Error discovering models from {base_url}: {e}")
            return []

    async def discover_proxy_models(self, base_url: str) -> list[str]:
        """Dynamically discover available models from Alpaca proxy endpoint, excluding image models."""
        try:
            async with httpx.AsyncClient(timeout=3.0) as client:
                response = await client.get(f"{base_url}/api/tags")
                if response.status_code == 200:
                    data = response.json()
                    models = []
                    for model in data.get("models", []):
                        name = model.get("model") or model.get("name")
                        if not name:
                            continue
                        is_image = False
                        if model.get("type") == "image":
                            is_image = True
                        details = model.get("details") or {}
                        if details.get("family") == "stable-diffusion":
                            is_image = True
                        families = details.get("families") or []
                        if "stable-diffusion" in families:
                            is_image = True
                        name_lower = name.lower()
                        if any(
                            k in name_lower
                            for k in ("stable-diffusion", "flux", "sdxl", "qwen-rapid-aio", "qwen-image-edit")
                        ):
                            is_image = True
                        if not is_image:
                            models.append(name)
                    print(f"[discover] Discovered {len(models)} text models from proxy {base_url}")
                    return models
                return []
        except Exception as e:
            print(f"[discover] Error discovering models from proxy {base_url}: {e}")
            return []

    async def discover_all_models(self) -> list[str]:
        """Discover models from all available Ollama instances."""
        print("Discovering available models across all Ollama instances...")
        all_models = []
        for url in self.OLLAMA_SERVER_URLS:
            models = await self.discover_ollama_models(url)
            if models:
                all_models.extend(models)
        # Return what was found (possibly []). Fail-fast when a caller truly
        # needs models lives in the caller via _get_fallback_models(); raising
        # here discarded healthy discovery results from other sources.
        return list(dict.fromkeys(all_models))

    async def discover_all_proxy_models(self) -> list[str]:
        """Discover models from all available Alpaca proxy instances."""
        print("Discovering available models across all Alpaca proxies...")
        all_models = []
        for url in self.PROXY_SERVER_URLS:
            models = await self.discover_proxy_models(url)
            if models:
                all_models.extend(models)
        # See discover_all_models: no raise-on-empty here.
        return list(dict.fromkeys(all_models))

    def _get_fallback_models(self) -> list[str]:
        env_models = os.getenv("BENCHMARK_MODELS", "")
        if env_models:
            return [m.strip() for m in env_models.split(",") if m.strip()]
        raise RuntimeError(
            "No models discovered and BENCHMARK_MODELS is not set. "
            "Set BENCHMARK_MODELS (comma-separated model ids) or ensure an Ollama/proxy endpoint is reachable."
        )

    def _coding_tests(self, model: str) -> list[dict]:
        if "coding" in self.tests_config:
            return self.tests_config["coding"]
        return [
            {
                "id": "debug_fix",
                "category": "coding",
                "label": "Python: debug logic error",
                "prompt": "Find and fix the bug in this function:\n\n```\ndef sum_list(items):\n    total = 0\n    for i in range(1, len(items)):\n        total += items[i]\n    return total\n```\nThe function should sum all list items, not skip the first one.",
                "num_predict": 600,
            },
            {
                "id": "code_refactor",
                "category": "coding",
                "label": "Code: refactor for efficiency",
                "prompt": "Refactor this code to be more Pythonic and remove the nested loops:\n\n```\ndef find_unique_numbers(list1, list2, list3):\n    result = []\n    for item in list1:\n        if item not in result:\n            result.append(item)\n    for item in list2:\n        if item not in result:\n            result.append(item)\n    for item in list3:\n        if item not in result:\n            result.append(item)\n    return result\n```",
                "num_predict": 700,
            },
            {
                "id": "guess_game",
                "category": "coding",
                "label": "Game: Number Guessing Game",
                "prompt": "Write a fully functional, interactive Python script for a CLI Number Guessing Game. The game should randomly select a secret number between 1 and 100, give the player 7 attempts, provide higher/lower feedback, and display game stats (attempts used, win/loss) at the end.",
                "num_predict": 900,
            },
            {
                "id": "text_adventure",
                "category": "coding",
                "label": "Game: Text Adventure Game",
                "prompt": "Write a short, interactive text-based adventure game in Python. The player should start in a room with at least two doors (e.g. gold door, monster door). The script must use input() to take player choices, branch the story path based on choices, and lead to at least one winning outcome and one losing outcome.",
                "num_predict": 900,
            },
        ]

    def _reasoning_tests(self, model: str) -> list[dict]:
        if "reasoning" in self.tests_config:
            return self.tests_config["reasoning"]
        return [
            {
                "id": "logic_puzzle",
                "category": "reasoning",
                "label": "Logic: identify rule",
                "prompt": "What rule is being followed in this sequence? 2, 6, 12, 20, 30... and what comes next?",
                "num_predict": 800,
            },
            {
                "id": "math_problem",
                "category": "reasoning",
                "label": "Math: train meeting problem",
                "prompt": "Two trains leave from different cities heading toward each other. Train A travels 60 mph and leaves at 9:00 AM. Train B travels 80 mph and leaves at 10:00 AM. The cities are 500 miles apart. When do they meet?",
                "num_predict": 1200,
            },
        ]

    def _instruction_tests(self, model: str) -> list[dict]:
        if "instruction" in self.tests_config:
            return self.tests_config["instruction"]
        return [
            {
                "id": "json_extraction",
                "category": "instruction",
                "label": "JSON: extract structured data",
                "prompt": "Extract the person's name, age, and location from this text and return as JSON: 'John Doe, 35, lives in Boston, MA'",
                "num_predict": 800,
            },
            {
                "id": "summarization",
                "category": "instruction",
                "label": "Summarization: 3 bullet points",
                "prompt": "Summarize in exactly 3 bullet points: 'The transformer architecture revolutionized natural language processing by introducing self-attention mechanisms. This innovation replaced recurrent neural networks and enabled parallelization, significantly improving training efficiency. Transformers now power state-of-the-art models like GPT, BERT, and T5.'",
                "num_predict": 800,
            },
        ]

    def _creative_tests(self, model: str) -> list[dict]:
        if "creative" in self.tests_config:
            return self.tests_config["creative"]
        return [
            {
                "id": "story_start",
                "category": "creative",
                "label": "Creative: sci-fi story opening",
                "prompt": "Write a compelling 4-sentence opening for a sci-fi story about an AI that discovers it's been dreaming.",
                "num_predict": 800,
            },
            {
                "id": "analogy",
                "category": "creative",
                "label": "Creative: generate analogy",
                "prompt": "Create an analogy comparing friendship to something tangible and useful.",
                "num_predict": 800,
            },
        ]

    def _home_automation_tests(self, model: str) -> list[dict]:
        if "home_automation" in self.tests_config:
            return self.tests_config["home_automation"]
        return [
            {
                "id": "device_control",
                "category": "home_automation",
                "label": "HA: control smart device",
                "prompt": "You are a home automation assistant. A user says: 'Turn on the bedroom light and set it to 60% brightness.' Describe in plain text exactly what action you would take and confirm it to the user.",
                "num_predict": 600,
            },
            {
                "id": "device_status",
                "category": "home_automation",
                "label": "HA: report device status",
                "prompt": "You are a home automation assistant. A user asks: 'Is the thermostat currently set to 68 degrees?' Describe what you would check and give a plausible confirmation response to the user.",
                "num_predict": 600,
            },
        ]

    def _knowledge_tests(self, model: str) -> list[dict]:
        """Objective knowledge/QA benchmarks (MMLU, GPQA, GSM8K, TruthfulQA,
        HellaSwag, WinoGrande, ARC). Each test carries an `expected` field that
        `_verify_functional_response` grades against. Falls back to a tiny
        built-in set if the config omits the 'knowledge' key."""
        if "knowledge" in self.tests_config:
            return self.tests_config["knowledge"]
        return [
            {
                "id": "knowledge_fallback_math",
                "category": "knowledge",
                "label": "Knowledge: basic algebra (fallback)",
                "prompt": "Solve for x: 3x + 5 = 20. Answer with only the final number.",
                "expected": "5",
                "num_predict": 300,
            },
            {
                "id": "knowledge_fallback_science",
                "category": "knowledge",
                "label": "Knowledge: element symbol (fallback)",
                "prompt": "What is the chemical symbol for gold? Answer with only the letter.",
                "expected": "B",
                "num_predict": 300,
            },
        ]

    def _mmlu_pro_tests(self, model: str) -> list[dict]:
        """MMLU-Pro style: 10-option multiple choice (A-J) across disciplines.
        Each test carries an `expected` single-letter answer graded by
        `_verify_functional_response`."""
        if "mmlu_pro" in self.tests_config:
            return self.tests_config["mmlu_pro"]
        return []

    def _gpqa_diamond_tests(self, model: str) -> list[dict]:
        """Graduate-level Google-proof science Q&A (biology/chemistry/physics).
        Each test carries an `expected` single-letter answer graded by
        `_verify_functional_response`."""
        if "gpqa_diamond" in self.tests_config:
            return self.tests_config["gpqa_diamond"]
        return []

    def _hle_tests(self, model: str) -> list[dict]:
        """Humanity's Last Exam style expert reasoning with verifiable answers
        (letter MC or short exact substring). Each test carries an `expected`
        graded by `_verify_functional_response`."""
        if "hle" in self.tests_config:
            return self.tests_config["hle"]
        return []

    def _math_hard_tests(self, model: str) -> list[dict]:
        """MATH-500 / AIME-style competition math requiring multi-step reasoning.
        Each test carries a numeric `expected` graded by `_verify_functional_response`."""
        if "math_hard" in self.tests_config:
            return self.tests_config["math_hard"]
        return []

    def _ifeval_tests(self, model: str) -> list[dict]:
        """Instruction-following prompts with programmatically verifiable constraints.
        Each test carries an `expected` keyword/substring graded by
        `_verify_functional_response`."""
        if "ifeval" in self.tests_config:
            return self.tests_config["ifeval"]
        return []

    def _gamedev_tests(self, model: str) -> list[dict]:
        return self.tests_config.get("gamedev", [])

    def _gamedev_alt_tests(self, model: str) -> list[dict]:
        return self.tests_config.get("gamedev_alt", [])

    def _mobilegames_tests(self, model: str) -> list[dict]:
        return self.tests_config.get("mobilegames", [])

    def _youtuber_tests(self, model: str) -> list[dict]:
        return self.tests_config.get("youtuber", [])

    def _agentic_tests(self, model: str) -> list[dict]:
        return self.tests_config.get("agentic", [])

    def _appdev_tests(self, model: str) -> list[dict]:
        return self.tests_config.get("appdev", [])

    def _linux_admin_tests(self, model: str) -> list[dict]:
        return self.tests_config.get("linux_admin", [])

    def _webdev_tests(self, model: str) -> list[dict]:
        return self.tests_config.get("webdev", [])

    def _database_tests(self, model: str) -> list[dict]:
        return self.tests_config.get("database", [])

    def _cpp_tests(self, model: str) -> list[dict]:
        return self.tests_config.get("cpp", [])

    def _java_tests(self, model: str) -> list[dict]:
        return self.tests_config.get("java", [])

    def _code_review_tests(self, model: str) -> list[dict]:
        return self.tests_config.get("code_review", [])

    def _frontier_diagnostics_tests(self, model: str) -> list[dict]:
        return self.tests_config.get("frontier_diagnostics", [])

    def _debugging_tests(self, model: str) -> list[dict]:
        return self.tests_config.get("debugging", [])

    def _logic_tests(self, model: str) -> list[dict]:
        return self.tests_config.get("logic", [])

    def _vision_tests(self, model: str) -> list[dict]:
        return self.tests_config.get("vision", [])

    def _retrogames_tests(self, model: str) -> list[dict]:
        return self.tests_config.get("retrogames", [])

    def _threedprint_tests(self, model: str) -> list[dict]:
        return self.tests_config.get("threedprint", [])

    def _languages_tests(self, model: str) -> list[dict]:
        return self.tests_config.get("languages", [])

    def _tvdev_tests(self, model: str) -> list[dict]:
        return self.tests_config.get("tvdev", [])

    def _uiux_tests(self, model: str) -> list[dict]:
        return self.tests_config.get("uiux", [])

    def _office_tests(self, model: str) -> list[dict]:
        return self.tests_config.get("office", [])

    def _life_tests(self, model: str) -> list[dict]:
        return self.tests_config.get("life", [])

    def _biblical_tests(self, model: str) -> list[dict]:
        return self.tests_config.get("biblical", [])

    def _metacog_tests(self, model: str) -> list[dict]:
        return self.tests_config.get("metacog", [])

    def _networking_tests(self, model: str) -> list[dict]:
        return self.tests_config.get("networking", [])

    def _usb_tests(self, model: str) -> list[dict]:
        return self.tests_config.get("usb", [])

    def _iac_tests(self, model: str) -> list[dict]:
        return self.tests_config.get("iac", [])

    def _linux_driver_tests(self, model: str) -> list[dict]:
        return self.tests_config.get("linux_driver", [])

    def _bash_tests(self, model: str) -> list[dict]:
        return self.tests_config.get("bash", [])

    def _basic_tests(self, model: str) -> list[dict]:
        return self.tests_config.get("basic", [])

    def _pascal_tests(self, model: str) -> list[dict]:
        return self.tests_config.get("pascal", [])

    def _typescript_tests(self, model: str) -> list[dict]:
        return self.tests_config.get("typescript", [])

    def _rpm_tests(self, model: str) -> list[dict]:
        return self.tests_config.get("rpm", [])

    def _android_tests(self, model: str) -> list[dict]:
        return self.tests_config.get("android", [])

    def strip_thinking(self, text: str) -> "tuple[str, str | None]":
        """Split reasoning from output.

        Returns ``(clean, thinking)`` where ``clean`` is the response with any
        ``<think>/<thinking>`` blocks removed (so the stored response is pure code/output)
        and ``thinking`` is the concatenated reasoning text, preserved for optional display.
        Handles matched (``<think>...</think>``) and mismatched (``<thinking>...</think>``)
        tag pairings. Also removes plain-text "thinking process" preambles (e.g. models
        that narrate ``Here's a thinking process:`` before writing code) up to the first
        unindented code fence, so leaked reasoning + its draft snippets never pollute the
        stored response or the code-quality checker.
        """
        tag_re = r"<think[^>]*>[\s\S]*?</think[^>]*>"
        blocks = re.findall(tag_re, text, flags=re.IGNORECASE)
        clean = re.sub(tag_re, "", text, flags=re.IGNORECASE).strip()
        thinking = "\n\n".join(b.strip() for b in blocks) if blocks else None
        # Plain-text reasoning preamble: a "thinking" style header line followed by
        # prose, ending at the first unindented code fence. Only stripped when a real
        # (column-0) fence follows, so legitimate short intros like "Here's the game:"
        # and pure-prose answers are never damaged.
        preamble_re = re.compile(
            r"(?:^|\n)(?:Here'?s (?:a |my |the )?thinking (?:process|steps?)"
            r"|Let me think (?:about|through|this)"
            r"|Let me (?:reason|work|think) (?:through|about|this)"
            r"|Thought process|My thinking|I'll think|I will think|I'll reason"
            r"|Step-by-step thinking)[^:\n]*:(.*?)(?=\n```)",
            re.IGNORECASE | re.DOTALL,
        )
        match = preamble_re.search(clean)
        if match:
            preamble = match.group(0).strip()
            clean = clean.replace(preamble, "", 1).strip()
            thinking = f"{preamble}\n\n{thinking}" if thinking else preamble
        return clean, thinking

    @staticmethod
    def mobile_contract_report(cleaned: str) -> dict[str, bool]:
        """Which parts of the mobile game contract a (lowercased) answer meets.

        The ``mobilegames`` prompts ask for a phone-first game that plays inside
        the Jarvis family app: it must fill any screen, play by touch alone,
        pause when hidden and report each finished run through the arcade score
        bridge instead of asking for initials. Each key is one requirement, so
        a failure says exactly which one was missed.
        """
        try:
            from arcade.mobile import contract_report
        except ImportError:  # running beside arcade/ rather than the repo root
            from mobile import contract_report  # type: ignore[no-redef]
        return contract_report(cleaned or "")

    def _has_mobile_contract(self, cleaned: str) -> bool:
        return all(self.mobile_contract_report(cleaned).values())

    def _has_persistent_scoreboard(self, cleaned: str) -> bool:
        """Check a response implements a persistent, saveable score/record board.

        Arcade/retro benchmarks require: (1) a numeric score/record being tracked,
        (2) persistence of the best scores to a file (e.g. high_scores.json) so
        they survive restarts, (3) the player being able to enter a name/initials
        for their score, and (4) the score resetting to 0 when a new game starts
        (never carrying the previous session's score over).
        """
        score_word = any(x in cleaned for x in ["score", "record", "population"])
        persist = any(x in cleaned for x in ["json", "dump", "load", "save", "localstorage", 'open("', "open('"])
        name_entry = ("name" in cleaned or "initial" in cleaned) and any(
            x in cleaned for x in ["input(", "readline", "gets", "prompt(", "value", "save"]
        )
        reset = any(
            x in cleaned for x in ["reset", "= 0", "=0", "new game", "new_game", "newgame", "resetscore", "clear"]
        )
        return score_word and persist and name_entry and reset

    @staticmethod
    def _has_vertical_acceleration(response: str) -> bool:
        blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", response, re.DOTALL | re.IGNORECASE)
        try:
            tree = ast.parse("\n".join(blocks) if blocks else response)
        except (SyntaxError, ValueError):
            return False

        def positive_amount(node: ast.AST) -> bool:
            if isinstance(node, ast.Constant):
                return isinstance(node.value, (int, float)) and not isinstance(node.value, bool) and node.value > 0
            return (
                isinstance(node, ast.BinOp)
                and isinstance(node.op, ast.Mult)
                and (
                    (positive_amount(node.left) and isinstance(node.right, (ast.Name, ast.Attribute)))
                    or (positive_amount(node.right) and isinstance(node.left, (ast.Name, ast.Attribute)))
                )
            )

        for node in ast.walk(tree):
            if not isinstance(node, (ast.Assign, ast.AugAssign)):
                continue
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                name = ast.unparse(target).lower()
                if not re.search(
                    r"(?:^|\.)(?:vy|vel_y|velocity_y|y_velocity|vertical_velocity|(?:vel|velocity)\.y)$", name
                ):
                    continue
                if isinstance(node, ast.AugAssign):
                    if isinstance(node.op, ast.Add) and positive_amount(node.value):
                        return True
                elif any(
                    isinstance(part, ast.BinOp)
                    and isinstance(part.op, ast.Add)
                    and (
                        (ast.unparse(part.left).lower() == name and positive_amount(part.right))
                        or (ast.unparse(part.right).lower() == name and positive_amount(part.left))
                    )
                    for part in ast.walk(node.value)
                ):
                    return True
        return False

    @staticmethod
    def _has_fibonacci_sequence(response: str) -> bool:
        code = extract_clean_code(response, "basic")
        printed = re.findall(r"(?im)^\s*(?:\d+\s+)?print\b([^\n]*)", code)
        numbers = [int(n) for line in printed for n in re.findall(r"(?<![\w.-])\d+(?![\w.])", line)]
        return any(numbers[i : i + 6] in ([0, 1, 1, 2, 3, 5], [1, 1, 2, 3, 5, 8]) for i in range(len(numbers) - 5))

    @staticmethod
    def _has_fibonacci_accumulators(response: str) -> bool:
        code = extract_clean_code(response, "basic") or response
        found = re.search(r"(?im)^\s*(?:\d+\s+)?(\w+)\s*=\s*(\w+)\s*\+\s*(\w+)\s*$", code)
        if not found:
            return False
        fol, prev, cur = (g.lower() for g in found.groups())
        if len({fol, prev, cur}) < 3:
            return False
        shift_prev = re.search(rf"(?im)^\s*(?:\d+\s+)?{re.escape(prev)}\s*=\s*{re.escape(cur)}\s*$", code)
        shift_cur = re.search(rf"(?im)^\s*(?:\d+\s+)?{re.escape(cur)}\s*=\s*{re.escape(fol)}\s*$", code)
        return bool(shift_prev and shift_cur)

    def _verify_functional_response(self, test: "dict | str", response: str) -> bool:
        """Evaluate functional response correctness based on the target requirements.

        Accepts either the full test dict (preferred) or a legacy test_id string.
        When the test carries an `expected` answer it is graded against that answer
        (multiple-choice letter, numeric, or substring), enabling objective
        knowledge/fact benchmarks loaded from config.
        """
        if isinstance(test, dict):
            test_id = test.get("id", "")
            expected = test.get("expected")
        else:
            test_id = test
            expected = None

        if not response or len(response.strip()) == 0:
            return False

        # A model may wrap its answer in LaTeX; grade the plain text.
        response = _latex_to_plain(response)

        # Clean the response from potential think tags
        cleaned = re.sub(r"<(think|thinking)>[\s\S]*?</\1>", "", response, flags=re.IGNORECASE).strip().lower()

        # Expected-answer grading (objective tests such as the knowledge category)
        if expected is not None:
            exp = str(expected).strip()
            if re.fullmatch(r"[A-J]", exp):
                chosen = _extract_choice_letters(response)
                if chosen is not None:
                    return exp in chosen
                # No identifiable answer span: grade leniently rather than fail
                # a model for an unusual presentation.
                norm = cleaned.upper()
                return bool(re.search(rf"(?:\(?{re.escape(exp)}\)?[\.\:\s]|(?<!\w){re.escape(exp)}(?!\w))", norm))
            if exp.isdigit():
                answered = _extract_answer_numbers(response)
                if answered is not None:
                    return any(_numbers_equal(candidate, exp) for candidate in answered)
                return bool(re.search(rf"(?<!\d){re.escape(exp)}(?!\d)", cleaned))
            # Fold diacritics so "Godel" matches expected "godel".
            return _ascii_fold(exp) in _ascii_fold(cleaned)

        refusals = [
            "cannot",
            "can't",
            "unable",
            "not able",
            "do not have access",
            "don't have access",
        ]
        if any(ref in cleaned for ref in refusals) and len(cleaned) < 150:
            return False

        if test_id == "debug_fix":
            no_spaces = cleaned.replace(" ", "")
            correct_patterns = [
                "range(len(items)",
                "range(0,len(items)",
                "sum(items)",
                "enumerate(items)",
                "for item in items",
                "for i in items",
                "for x in items",
                "for val in items",
                "for num in items",
                "for elem in items",
                "for element in items",
            ]
            if "range(1,len" in no_spaces:
                return any(p in no_spaces for p in correct_patterns)
            return any(p in no_spaces for p in correct_patterns)

        elif test_id == "code_refactor":
            no_spaces = cleaned.replace(" ", "")
            set_comprehension = re.search(r"\{[^{}]*\bfor\b[^{}]*\bin\b", cleaned)
            return any(x in no_spaces for x in ["set(", "fromkeys("]) or bool(set_comprehension)

        elif test_id == "frontier_debug_boundary":
            # The sandbox already checks the printed output ([3, 5]). This checks
            # what the prompt asked for and output alone cannot show: the
            # function, a self-check, and an explicit boolean rejection
            # (isinstance or a type() test both count). It used to demand a
            # `def main` the prompt never asks for, failing every correct fix.
            rejects_bool = bool(
                re.search(r"isinstance\([^)]*\bbool\b", cleaned)
                or re.search(r"type\([^)]*\)\s*(?:is|==|is not|!=)\s*(?:int|bool)\b", cleaned)
            )
            return "def normalize" in cleaned and "assert" in cleaned and rejects_bool
        elif test_id == "frontier_refactor_anagrams":
            # Output is checked by the sandbox. Here: the function, a hashed key
            # (sorted letters or a letter count), and a mapping for O(1) lookups -
            # dict, defaultdict or a {} literal all count. It used to demand
            # `def main`, join() and values(), none of which the prompt asks for.
            keyed = any(x in cleaned for x in ("sorted(", "counter(", "tuple(sorted"))
            mapping = bool(re.search(r"\bdict\b|defaultdict|=\s*\{\s*\}|setdefault\(", cleaned))
            return "def group_anagrams" in cleaned and keyed and mapping
        elif test_id == "frontier_api_ticket_contract":
            # "not a bool" can be written as isinstance(x, bool) or a type() test.
            rejects_bool = bool(
                re.search(r"isinstance\([^)]*\bbool\b", cleaned)
                or re.search(r"type\([^)]*\)\s*(?:is|==|is not|!=)\s*(?:int|bool)\b", cleaned)
            )
            return rejects_bool and all(
                token in cleaned for token in ("def create_ticket", "priority", "json.dumps", "201", "400")
            )
        elif test_id == "frontier_canvas_signal_lab":
            # What the prompt requires, not one way of drawing it: a 2D canvas,
            # rAF, devicePixelRatio, a click handler and a Space handler, and the
            # heading. It used to demand clearRect, fillRect and addEventListener -
            # particles drawn with arc() or an onclick= handler failed.
            clicks = any(x in cleaned for x in ("'click'", '"click"', "onclick", "pointerdown", "mousedown"))
            space = any(x in cleaned for x in ("keydown", "keyup", "onkey")) and any(
                x in cleaned for x in ("space", "' '", '" "', "keycode === 32", "keycode == 32")
            )
            return (
                all(t in cleaned for t in ("<canvas", "getcontext", "requestanimationframe", "devicepixelratio"))
                and clicks
                and space
                and "signal lab" in cleaned
            )
        elif test_id == "frontier_json_feature_patch":
            try:
                parsed = json.loads(response.strip())
            except (json.JSONDecodeError, TypeError):
                return False
            return parsed == {
                "name": "relay",
                "features": {"beta": True, "legacy": False},
                "limits": {"max": 50},
                "owners": ["api", "web"],
            }
        elif test_id == "frontier_tool_schema_call":
            try:
                parsed = json.loads(response.strip())
            except (json.JSONDecodeError, TypeError):
                return False
            return parsed == {
                "tool": "search_users",
                "arguments": {"team": "blue", "limit": 3, "include_disabled": False},
            }
        elif test_id == "frontier_transform_sorted_tsv":
            lines = [line.strip() for line in response.strip().splitlines()]
            return lines == ["delta|7|true", "alpha|5|false", "beta|2|true"]
        elif test_id == "frontier_review_async_fetch":
            lines = [line.strip() for line in response.strip().splitlines() if line.strip()]
            if len(lines) != 3:
                return False
            race = next((line for line in lines if line.startswith("RACE:")), "")
            timeout = next((line for line in lines if line.startswith("TIMEOUT:")), "")
            retry = next((line for line in lines if line.startswith("RETRY:")), "")
            return (
                "cache" in race.lower()
                and any(term in timeout.lower() for term in ("timeout", "wait", "hang", "block"))
                and any(term in retry.lower() for term in ("retry", "backoff", "bounded", "transient"))
            )
        elif test_id == "frontier_review_atomic_publish":
            lines = [line.strip() for line in response.strip().splitlines() if line.strip()]
            if len(lines) != 3:
                return False
            atomic = next((line for line in lines if line.startswith("ATOMIC:")), "")
            lock = next((line for line in lines if line.startswith("LOCK:")), "")
            durability = next((line for line in lines if line.startswith("DURABILITY:")), "")
            return (
                any(term in atomic.lower() for term in ("partial", "reader", "incomplete"))
                and any(term in lock.lower() for term in ("lock", "concurr", "publisher"))
                and all(term in durability.lower() for term in ("fsync", "rename"))
            )

        elif test_id == "guess_game":
            return (
                "random" in cleaned
                and "input(" in cleaned
                and any(x in cleaned for x in ["randint", "randrange", "random.choice", "secrets.randbelow"])
                and any(x in cleaned for x in ["attempt", "guess", "tries"])
            )

        elif test_id == "game_checkers_cli":
            return (
                any(x in cleaned for x in ["checker", "draught", "board"])
                and any(x in cleaned for x in ["capture", "jump", "king", "crown"])
                and any(x in cleaned for x in ["move", "square", "diagonal"])
                and self._has_persistent_scoreboard(cleaned)
            )

        elif test_id == "text_adventure":
            return (
                "input(" in cleaned
                and any(x in cleaned for x in ["door", "choice", "room", "path"])
                and any(x in cleaned for x in ["win", "lose", "gold", "monster", "victory", "defeat"])
            )

        elif test_id == "logic_puzzle":
            return any(x in cleaned for x in ["42", "forty-two", "forty two"])

        elif test_id == "math_problem":
            no_spaces = cleaned.replace(" ", "")
            return any(x in no_spaces for x in ["1:08", "1:09", "13:08", "13:09", "1.08pm", "1.09pm", "1.08", "1.09"])

        elif test_id == "json_extraction":
            has_name = "john" in cleaned
            has_age = "35" in cleaned
            has_loc = "boston" in cleaned
            has_brackets = "{" in cleaned and "}" in cleaned
            return has_brackets and has_name and has_age and has_loc

        elif test_id == "summarization":
            bullets = re.findall(r"(?:^\s*[-*+\d]\s+.*$)|(?:^\d+\..*$)", response, re.MULTILINE)
            return len(bullets) >= 3

        elif test_id == "instruction_adherence":
            # Strict format-following: exactly 3 markdown bullets, mandatory ordered
            # bold labels, required terms present, forbidden terms absent.
            lines = [ln.strip() for ln in response.strip().splitlines() if ln.strip()]
            bullet_pat = r"^(?:[-*+]|\d+[.)])\s+"
            bullets = [ln for ln in lines if re.match(bullet_pat, ln)]
            if len(lines) != 3 or len(bullets) != 3:
                return False
            labels = ("failures:", "pattern:", "cause:")
            lows: list[str] = []
            for i, b in enumerate(bullets):
                text = re.sub(bullet_pat, "", b).strip().replace("**", "")
                low = text.lower()
                if not low.startswith(labels[i]):
                    return False
                if len(text.split()) > 28:
                    return False
                lows.append(low)
            joined = " ".join(lows)
            if not all(term in joined for term in ("ai overview", "token", "transformer")):
                return False
            return not any(term in cleaned for term in ("strawberry", "kindergarten", "image credits"))

        elif test_id == "device_control":
            return "bedroom" in cleaned and any(x in cleaned for x in ["60%", "60", "sixty"])

        elif test_id == "device_status":
            return "thermostat" in cleaned and any(x in cleaned for x in ["68", "sixty-eight", "sixty eight"])

        # ---- Game-dev (modern) ----
        elif test_id == "game_pong_collision":
            return (
                "paddle" in cleaned
                and "ball" in cleaned
                and any(x in cleaned for x in ["collision", "overlap", "reflect", "bounce"])
                and any(x in cleaned for x in ["abs(", "distance", "velocity", "vy", "dx", "reverse"])
            )
        elif test_id == "game_snake_step":
            return (
                "snake" in cleaned
                and any(x in cleaned for x in ["food", "apple"])
                and any(x in cleaned for x in ["grow", "len(", "append"])
                and any(x in cleaned for x in ["wall", "collision", "self", "die", "boundary"])
            )
        elif test_id == "game_inv_system":
            return (
                any(x in cleaned for x in ["inventory", "item"])
                and any(x in cleaned for x in ["add", "append", "remove", "pop", "insert"])
                and any(x in cleaned for x in ["count", "len(", "dict", "quantity"])
            )
        elif test_id == "game_combat_turn":
            return (
                any(x in cleaned for x in ["hp", "health"])
                and any(x in cleaned for x in ["attack", "damage"])
                and any(x in cleaned for x in ["turn", "defend", "defense", "enemy"])
            )
        elif test_id == "game_match3_find":
            return (
                any(x in cleaned for x in ["match", "row"])
                and any(x in cleaned for x in ["for ", "loop", "iterate"])
                and any(x in cleaned for x in ["horizontal", "vertical", "grid", "column", "board"])
                and any(x in cleaned for x in ["3", "three", "triple"])
            )
        # ---- App-dev ----
        elif test_id == "app_todo_crud":
            return (
                any(x in cleaned for x in ["add", "append", "create", "insert", "post"])
                and any(x in cleaned for x in ["list", "print", "display", "get"])
                and any(x in cleaned for x in ["delete", "remove", "pop"])
            )
        elif test_id == "app_fsm_order":
            return (
                "state" in cleaned
                and any(x in cleaned for x in ["transition", "next", "machine"])
                and any(x in cleaned for x in ["paid", "shipped", "delivered", "cancel"])
                and "pending" in cleaned
            )
        elif test_id == "app_lru_cache":
            return (
                any(x in cleaned for x in ["lru", "cache"])
                and any(x in cleaned for x in ["evict", "pop", "remove", "expire"])
                and any(x in cleaned for x in ["ordereddict", "dict", "deque", "list"])
                and any(x in cleaned for x in ["recent", "least", "capacity"])
            )
        elif test_id == "app_log_parser":
            return (
                any(x in cleaned for x in ["regex", "re.search", "re.findall", "re.match", "pattern"])
                and "log" in cleaned
                and any(x in cleaned for x in ["count", "level", "error", "group"])
            )
        elif test_id == "app_rate_limiter":
            return (
                any(x in cleaned for x in ["rate", "limit"])
                and any(x in cleaned for x in ["token", "bucket", "window", "throttle"])
                and any(x in cleaned for x in ["allow", "reject", "block", "exceed"])
            )
        # ---- Linux / server admin ----
        elif test_id == "linux_find_large":
            return (
                "find" in cleaned
                and ("-size" in cleaned or "size" in cleaned)
                and ("100" in cleaned and any(x in cleaned for x in ["m", "mb", "meg"]))
                and any(x in cleaned for x in ["sort", "du", "xargs"])
            )
        elif test_id == "linux_perm_fix":
            return (
                "chmod" in cleaned
                and any(x in cleaned for x in ["755", "644"])
                and any(x in cleaned for x in ["find", "directory", "dir", "type", "exec"])
                and any(x in cleaned for x in ["xargs", "chown", "recursive", "-r", "exec", "-exec"])
            )
        elif test_id == "linux_journal_errors":
            return (
                "journalctl" in cleaned
                and any(x in cleaned for x in ["err", "error", "priority"])
                and any(x in cleaned for x in ["nginx", "unit", "-u", "service"])
            )
        elif test_id == "linux_disk_top":
            return (
                "du" in cleaned
                and "sort" in cleaned
                and any(x in cleaned for x in ["head", "top", "largest"])
                and any(x in cleaned for x in ["-h", "human", "size", "sh"])
            )
        elif test_id == "linux_ssh_harden":
            return (
                any(x in cleaned for x in ["passwordauthentication", "permitrootlogin", "sshd", "ssh"])
                and "no" in cleaned
                and any(x in cleaned for x in ["systemctl", "reload", "restart", "sshd_config"])
            )
        # ---- Web dev ----
        elif test_id == "web_fetch_render":
            return (
                "fetch" in cleaned
                and any(x in cleaned for x in ["then", "await", "async"])
                and any(x in cleaned for x in ["render", "append", "innerhtml", "map", "createelement", "textcontent"])
            )
        elif test_id == "web_event_delegate":
            return (
                any(x in cleaned for x in ["addeventlistener", "onclick"])
                and any(x in cleaned for x in ["target", "closest", "matches"])
                and any(x in cleaned for x in ["delegate", "container", "parent", "ul", "list"])
            )
        elif test_id == "web_form_validate":
            return (
                any(x in cleaned for x in ["validate", "validation"])
                and any(x in cleaned for x in ["email", "regex", "pattern"])
                and any(x in cleaned for x in ["error", "invalid", "message"])
            )
        elif test_id == "web_localstorage":
            return any(x in cleaned for x in ["localstorage", "setitem", "getitem"]) and any(
                x in cleaned for x in ["json", "parse", "stringify", "store"]
            )
        elif test_id == "web_dom_toggle":
            return (
                any(x in cleaned for x in ["toggle", "classlist"])
                and any(x in cleaned for x in ["addeventlistener", "onclick", "click"])
                and any(x in cleaned for x in ["class", "hidden", "active", "show"])
            )
        # ---- Database / SQL ----
        elif test_id == "db_join_orders":
            return (
                "select" in cleaned
                and "join" in cleaned
                and any(x in cleaned for x in [" on ", "using", "on="])
                and any(x in cleaned for x in ["customers", "orders", "customer"])
            )
        elif test_id == "db_add_index":
            return (
                any(x in cleaned for x in ["create index", "index"])
                and "on " in cleaned
                and any(x in cleaned for x in ["table", "users", "orders", "column"])
            )
        elif test_id == "db_atomic_transfer":
            return (
                any(x in cleaned for x in ["begin", "transaction", "commit"])
                and "update" in cleaned
                and any(x in cleaned for x in ["rollback", "atomic", "savepoint"])
            )
        elif test_id == "db_create_users":
            return (
                any(x in cleaned for x in ["create table", "create table"])
                and "users" in cleaned
                and any(x in cleaned for x in ["primary key", "primarykey", "id"])
                and any(x in cleaned for x in ["unique", "email"])
            )
        elif test_id == "db_monthly_revenue":
            return (
                any(x in cleaned for x in ["group by", "groupby"])
                and any(x in cleaned for x in ["sum", "sum("])
                and any(x in cleaned for x in ["month", "date", "extract", "interval"])
                and any(x in cleaned for x in ["revenue", "amount", "sales"])
            )
        # ---- C++ ----
        elif test_id == "cpp_vector_sum":
            return (
                "vector" in cleaned
                and any(x in cleaned for x in ["for ", "range", "accumulate"])
                and any(x in cleaned for x in ["sum", "+=", "total", "std::"])
            )
        elif test_id == "cpp_unique_ptr":
            return (
                any(x in cleaned for x in ["unique_ptr", "make_unique"])
                and any(x in cleaned for x in ["std::", "delete", "new "])
                and any(x in cleaned for x in ["memory", "ptr", "leak"])
            )
        elif test_id == "cpp_template_max":
            return (
                "template" in cleaned
                and any(x in cleaned for x in ["typename", "class "])
                and "max" in cleaned
                and "return" in cleaned
            )
        elif test_id == "cpp_class_bank":
            return (
                any(x in cleaned for x in ["class ", "struct "])
                and any(x in cleaned for x in ["deposit", "withdraw"])
                and any(x in cleaned for x in ["balance", "account", "amount"])
            )
        elif test_id == "cpp_threads_mutex":
            return (
                "thread" in cleaned
                and any(x in cleaned for x in ["std::", "mutex", "lock"])
                and any(x in cleaned for x in ["mutex", "lock_guard", "lock", "atomic"])
            )
        # ---- Java ----
        elif test_id == "java_stream_filter":
            return (
                "stream" in cleaned
                and "filter" in cleaned
                and any(x in cleaned for x in ["collect", "tolist", "list", "map"])
            )
        elif test_id == "java_trycatch_parse":
            return (
                "try" in cleaned
                and "catch" in cleaned
                and any(x in cleaned for x in ["numberformatexception", "parseint", "parse"])
                and any(x in cleaned for x in ["integer", "int "])
            )
        elif test_id == "java_word_freq":
            return (
                "map" in cleaned
                and any(x in cleaned for x in ["getordefault", "put", "merge", "computeifabsent"])
                and any(x in cleaned for x in ["split", "word", "frequency"])
            )
        elif test_id == "java_shape_iface":
            return (
                "interface" in cleaned
                and any(x in cleaned for x in ["area", "implements", "method"])
                and any(x in cleaned for x in ["circle", "rectangle", "square", "class "])
            )
        elif test_id == "java_jdbc_select":
            return (
                any(x in cleaned for x in ["connection", "drivermanager"])
                and any(x in cleaned for x in ["statement", "preparedstatement"])
                and any(x in cleaned for x in ["resultset", "executequery", "executequery"])
            )
        # ---- Debugging ----
        elif test_id == "debug_infinite_loop":
            increment = re.search(
                r"\bi\s*\+\+|\+\+\s*i\b|\bi\s*\+=\s*1\b|\bi\s*=\s*i\s*\+\s*1\b"
                r"|\bincrement\s+`?i`?\b|\bincrease\s+`?i`?\s+by\s+(?:1|one)\b",
                cleaned,
            )
            return bool(
                increment
                and re.search(r"\b(?:while|loop|iteration)\b", cleaned)
                and re.search(r"terminat|eventually|reach\w*\s+`?n\b|condition\s+(?:becomes|is)\s+false", cleaned)
            )
        # ---- Logic ----
        elif test_id == "logic_knights":
            # One consistent solution: A is the knight, B the knave. The previous
            # check only asked that the answer used the words "knight"/"knave"
            # and some connective, so restating the puzzle scored full marks.
            return _assigns_roles(response, {"A": "knight", "B": "knave"})
        elif test_id == "logic_river":
            mentions_puzzle = any(x in cleaned for x in ["wolf", "goat", "cabbage"]) and any(
                x in cleaned for x in ["cross", "bank", "river", "boat"]
            )
            # Every valid sequence brings the goat back on the third trip. It is
            # the step that makes the puzzle a puzzle, and naming the animals
            # without it is a restatement rather than a solution.
            returns_goat = bool(
                re.search(r"goat[^.\n]{0,40}\b(?:back|return)", cleaned)
                or re.search(r"\b(?:back|returns?|return with)[^.\n]{0,40}goat", cleaned)
            )
            return mentions_puzzle and returns_goat
        elif test_id == "logic_modus":
            # Modus tollens: q false forces p false. Grade the conclusion the
            # model reached, not whether it happened to name the rule - the old
            # check passed any answer containing the word "therefore".
            verdict = _final_span_says(response, ("false", "not true", "cannot be true"), ("true",))
            if verdict is not None:
                return verdict
            return bool(re.search(r"\bp\b[^.\n]{0,40}\b(?:is|must be|has to be|=|:)\s*\w{0,12}false", cleaned))
        elif test_id == "logic_syllogism":
            # Stem match: models may answer with singular or plural forms.
            return (
                any(x in cleaned for x in ["yes", "definitely", "true", "correct"])
                and "bloop" in cleaned
                and "lazzi" in cleaned
            )
        elif test_id == "logic_weigh":
            frames_puzzle = any(x in cleaned for x in ["ball", "weigh", "balance", "scale"])
            # Two weighings for eight balls only works from a 3/3/2 split. Any
            # digit used to satisfy the old "3 or three or two" check.
            splits_three_three = bool(
                re.search(r"\b3\s*(?:vs\.?|v\.?|versus|against|and|,|-|\u2013|\u2014)\s*3\b", cleaned)
                or re.search(r"\bthree\s*(?:vs\.?|versus|against|and|,)\s*three\b", cleaned)
                or re.search(r"\bgroups?\s+of\s+(?:3|three)\b", cleaned)
                or re.search(r"\b(?:3|three)[\s,/]+(?:3|three)[\s,/]+(?:and\s+)?(?:2|two)\b", cleaned)
                or re.search(r"\b(?:3|three)\s+balls?\s+(?:on|against|vs|versus)\b", cleaned)
            )
            return frames_puzzle and splits_three_three
        # ---- Retro games ----
        elif test_id in ("retro_space_invaders_node", "retro_space_invaders_threejs"):
            return (
                any(x in cleaned for x in ["invader", "alien", "enemy"])
                and any(x in cleaned for x in ["shoot", "bullet", "shot", "fire"])
                and any(x in cleaned for x in ["score", "collision", "hit"])
            ) and self._has_persistent_scoreboard(cleaned)
        elif test_id == "retro_space_invaders_go":
            return (
                any(x in cleaned for x in ["invader", "alien", "enemy"])
                and any(x in cleaned for x in ["shoot", "bullet", "shot", "fire"])
                and any(x in cleaned for x in ["score", "collision", "hit"])
                and any(x in cleaned for x in ["xgb", "xgbutil", "x11"])
                and "net/http" not in cleaned
                and "listenandserve" not in cleaned
            ) and self._has_persistent_scoreboard(cleaned)
        elif test_id == "retro_space_invaders":
            return (
                any(x in cleaned for x in ["invader", "alien", "enemy"])
                and any(x in cleaned for x in ["shoot", "bullet", "shot", "fire"])
                and any(x in cleaned for x in ["score", "collision", "hit"])
                and "pygame" in cleaned
                and "http.server" not in cleaned
                and "flask" not in cleaned
            ) and self._has_persistent_scoreboard(cleaned)
        elif test_id == "retro_space_invaders_cpp":
            return (
                any(x in cleaned for x in ["invader", "alien", "enemy"])
                and any(x in cleaned for x in ["shoot", "bullet", "shot", "fire"])
                and any(x in cleaned for x in ["score", "collision", "hit"])
                and any(x in cleaned for x in ["xlib", "x11"])
                and "canvas" not in cleaned
                and "emscripten" not in cleaned
            ) and self._has_persistent_scoreboard(cleaned)
        elif test_id == "retro_space_invaders_rust":
            return (
                any(x in cleaned for x in ["invader", "alien", "enemy"])
                and any(x in cleaned for x in ["shoot", "bullet", "shot", "fire"])
                and any(x in cleaned for x in ["score", "collision", "hit"])
                and any(x in cleaned for x in ["x11rb", "x11"])
                and "hyper" not in cleaned
                and "tiny_http" not in cleaned
                and "tcplistener" not in cleaned
                and "actix" not in cleaned
            ) and self._has_persistent_scoreboard(cleaned)
        elif test_id == "retro_maelstrom":
            return (
                "asteroid" in cleaned
                and any(x in cleaned for x in ["bullet", "shot"])
                and any(x in cleaned for x in ["split", "velocity", "smaller"])
                and any(x in cleaned for x in ["ship", "angle", "player"])
            ) and self._has_persistent_scoreboard(cleaned)
        elif test_id == "retro_space_shooter":
            return (
                any(x in cleaned for x in ["enemy", "ship", "spawn"])
                and any(x in cleaned for x in ["random", "randint", "randrange"])
                and any(x in cleaned for x in ["collision", "overlap", "hit"])
                and any(x in cleaned for x in ["move", "down", "tick", " y ", "y="])
            ) and self._has_persistent_scoreboard(cleaned)
        elif test_id == "retro_subway_surfer":
            return (
                "lane" in cleaned
                and "jump" in cleaned
                and any(x in cleaned for x in ["obstacle", "barrier"])
                and any(x in cleaned for x in ["switch", "left", "right", "center"])
            ) and self._has_persistent_scoreboard(cleaned)
        elif test_id == "retro_temple_run":
            return (
                "speed" in cleaned
                and "jump" in cleaned
                and "lane" in cleaned
                and all(x in cleaned for x in ["left", "right"])
                and any(x in cleaned for x in ["obstacle", "pit", "barrier"])
            ) and self._has_persistent_scoreboard(cleaned)
        elif test_id == "retro_donkey_kong":
            return (
                "ladder" in cleaned
                and "barrel" in cleaned
                and any(x in cleaned for x in ["platform", "floor", "girder"])
                and any(x in cleaned for x in ["jump", "climb"])
                and "princess" in cleaned
            ) and self._has_persistent_scoreboard(cleaned)
        elif test_id == "retro_mario":
            return (
                ("gravity" in cleaned or self._has_vertical_acceleration(response))
                and any(x in cleaned for x in ["platform", "floor", "solid"])
                and any(x in cleaned for x in ["jump", "k_space"])
                and "flag" in cleaned
                and any(x in cleaned for x in ["velocity", "vx", "vy"])
            ) and self._has_persistent_scoreboard(cleaned)
        elif test_id == "retro_arcade_loop":
            return (
                "ship" in cleaned
                and any(x in cleaned for x in ["asteroid", "rock"])
                and any(x in cleaned for x in ["bullet", "shot"])
                and any(x in cleaned for x in ["k_space", "fire", "shoot"])
                and any(x in cleaned for x in ["split", "fragment", "size - 1", "size-1"])
                and any(x in cleaned for x in ["thrust", "acceleration"])
                and ("wrap" in cleaned or "%=" in cleaned)
                and "lives" in cleaned
            ) and self._has_persistent_scoreboard(cleaned)
        elif test_id == "retro_crossy_road":
            return (
                any(x in cleaned for x in ["hop", "forward", "row"])
                and any(x in cleaned for x in ["car", "log", "lane", "vehicle"])
                and any(x in cleaned for x in ["water", "river", "hit"])
                and any(x in cleaned for x in ["surviv", "dead", "alive"])
            ) and self._has_persistent_scoreboard(cleaned)
        elif test_id == "retro_flappy_bird":
            return (
                "gravity" in cleaned
                and any(x in cleaned for x in ["flap", "velocity", "vy"])
                and any(x in cleaned for x in ["pipe", "gap"])
                and any(x in cleaned for x in ["bird", "alive", "dead", "collision"])
            ) and self._has_persistent_scoreboard(cleaned)
        elif test_id == "retro_echo_dolphin":
            return (
                "dolphin" in cleaned
                and any(x in cleaned for x in ["reef", "seaweed", "obstacle", "rock", "gate"])
                and any(x in cleaned for x in ["collid", "collision", "overlap"])
                and any(x in cleaned for x in ["water", "sea", "swim"])
                and any(x in cleaned for x in ["k_left", "k_right", "arrow"])
            ) and self._has_persistent_scoreboard(cleaned)
        elif test_id == "retro_pacman":
            return (
                "pac" in cleaned
                and any(x in cleaned for x in ["ghost", "pellet"])
                and any(x in cleaned for x in ["maze", "grid"])
                and "score" in cleaned
                and any(x in cleaned for x in ["eat", "chase"])
            ) and self._has_persistent_scoreboard(cleaned)
        elif test_id == "retro_tetris":
            return (
                any(x in cleaned for x in ["tetromino", "tetris", "piece"])
                and any(x in cleaned for x in ["rotate", "rotation"])
                and "row" in cleaned
                and any(x in cleaned for x in ["clear", "full"])
                and any(x in cleaned for x in ["board", "grid"])
                and any(x in cleaned for x in ["lock", "fall", "down"])
            ) and self._has_persistent_scoreboard(cleaned)
        elif test_id == "game_minecraft_voxel":
            mutation = re.search(
                r"\bdel\s+\w*(?:block|voxel|world|chunk)\w*\s*\["
                r"|\b\w*(?:block|voxel|world|chunk)\w*\.(?:pop|remove|append|add)\s*\("
                r"|\b(?:remove|add|place|break|set)_?(?:block|voxel)\s*\(",
                cleaned,
            ) or re.search(
                r"(?:mousebuttondown|keydown|event\.button|event\.key)[^\n]*:\s*\n"
                r"\s+\w*(?:block|voxel|world|chunk)\w*\[[^\n]+\]\s*=(?!=)",
                cleaned,
            )
            return bool(
                mutation
                and "pygame" in cleaned
                and "perspective" in cleaned
                and any(x in cleaned for x in ["glvertex3", "gl_quads"])
                and "glrotate" in cleaned
                and any(x in cleaned for x in ["mousebuttondown", "keydown", "get_pressed"])
                and sum(x in cleaned for x in ["grass", "dirt", "stone"]) >= 2
            )
        elif test_id == "game_fps":
            return (
                any(x in cleaned for x in ["projectile", "bullet", "hitscan", "raycast"])
                and any(x in cleaned for x in ["fire", "shoot", "k_space", "mousebuttondown"])
                and any(x in cleaned for x in ["wall", "corridor", "room", "aabb"])
                and any(x in cleaned for x in ["yaw", "pitch", "angle"])
                and "target" in cleaned
                and "crosshair" in cleaned
                and "perspective" in cleaned
            )
        elif test_id == "game_blockblast":
            return (
                any(x in cleaned for x in ["grid", "board"])
                and any(x in cleaned for x in ["polyomino", "piece", "block"])
                and ("clear" in cleaned or ("row" in cleaned and "column" in cleaned))
                and "score" in cleaned
            ) and self._has_persistent_scoreboard(cleaned)
        elif test_id == "game_sokoban":
            return (
                any(x in cleaned for x in ["sokoban", "box", "push"])
                and any(x in cleaned for x in ["target", "goal"])
                and any(x in cleaned for x in ["win", "solved", "all"])
            ) and self._has_persistent_scoreboard(cleaned)
        elif test_id == "game_simcity":
            return (
                any(x in cleaned for x in ["zone", "city", "sim"])
                and any(x in cleaned for x in ["res", "com", "ind", "demand"])
                and any(x in cleaned for x in ["popul", "grow", "tick"])
            ) and self._has_persistent_scoreboard(cleaned)
        # ---- Gamedev games without dedicated branches (now explicit) ----
        elif test_id in ("game_pong", "game_snake", "game_frameworkless_canvas", "game_breakout_rt"):
            score_word = "score" in cleaned
            if test_id == "game_pong":
                core = (
                    "paddle" in cleaned
                    and "ball" in cleaned
                    and any(x in cleaned for x in ["key", "arrow", "up", "down"])
                )
            elif test_id == "game_snake":
                core = (
                    "snake" in cleaned
                    and any(x in cleaned for x in ["food", "eat"])
                    and any(x in cleaned for x in ["grow", "append", "length"])
                )
            elif test_id == "game_frameworkless_canvas":
                core = (
                    "canvas" in cleaned
                    and any(x in cleaned for x in ["requestanimationframe", "game loop"])
                    and "enemy" in cleaned
                )
            else:  # game_breakout_rt
                core = "paddle" in cleaned and "ball" in cleaned and "brick" in cleaned
            return core and score_word and self._has_persistent_scoreboard(cleaned)
        # ---- mobilegames: phone-first games for the Jarvis family app ----
        elif test_id == "mobile_one_tap_flyer":
            return (
                any(x in cleaned for x in ["balloon", "plane", "flyer", "glider"])
                and any(x in cleaned for x in ["lift", "gravity", "vy", "velocity"])
                and any(x in cleaned for x in ["obstacle", "cloud", "kite", "collid", "hit"])
                and self._has_mobile_contract(cleaned)
            )
        elif test_id == "mobile_space_invaders":
            # A five-level campaign: a marching formation that reverses, drops
            # and accelerates; a player cannon; a boss on every level; power-ups;
            # secret weapons earned from bosses; and a final boss. Plus the full
            # phone contract (touch, pause, score bridge).
            return (
                any(x in cleaned for x in ["invader", "alien", "enemy", "enemies"])
                and any(x in cleaned for x in ["ship", "cannon", "player"])
                and any(x in cleaned for x in ["bullet", "laser", "shoot", "shot", "fire", "projectile"])
                and any(x in cleaned for x in ["score", "points"])
                and any(x in cleaned for x in ["reverse", "bounce", "edge", "direction", "dir", "turn"])
                and any(x in cleaned for x in ["drop", "descend", "step down", "y +=", "y+="])
                and any(x in cleaned for x in ["speed", "faster", "accelerat"])
                and any(x in cleaned for x in ["level", "stage", "wave"])
                and "boss" in cleaned
                and any(x in cleaned for x in ["power-up", "powerup", "power up", "powerups"])
                and "secret" in cleaned
                and any(x in cleaned for x in ["weapon", "ability", "special", "skill"])
                and any(x in cleaned for x in ["final", "last"])
                and self._has_mobile_contract(cleaned)
            )
        elif test_id == "mobile_property_trade":
            # A Monopoly-style family board game: a 20-tile property board,
            # dice and turns, buying and rent, cash, trading, jail, and a
            # winner/bankruptcy ending. Plus the full phone contract.
            return (
                any(x in cleaned for x in ["property", "properties", "estate"])
                and bool(re.search(r"\brent\b", cleaned))
                and any(x in cleaned for x in ["buy", "purchase"])
                and bool(re.search(r"\b(dice|roll)\b", cleaned))
                and bool(re.search(r"\bturn\b", cleaned))
                and any(x in cleaned for x in ["cash", "money", "balance"])
                and bool(re.search(r"\b(board|tile|square)\b", cleaned))
                and "trade" in cleaned
                and any(x in cleaned for x in ["jail", "bankrupt", "winner", "wins", "you win"])
                and self._has_mobile_contract(cleaned)
            )
        elif test_id == "mobile_swipe_match3":
            return (
                any(x in cleaned for x in ["board", "grid"])
                and any(x in cleaned for x in ["swap", "swipe"])
                and any(x in cleaned for x in ["match", "cascade"])
                and any(x in cleaned for x in ["moves", "movesleft", "moves_left"])
                and self._has_mobile_contract(cleaned)
            )
        elif test_id == "mobile_memory_pairs":
            return (
                "card" in cleaned
                and any(x in cleaned for x in ["flip", "faceup", "face_up", "revealed"])
                and any(x in cleaned for x in ["pair", "match"])
                and any(x in cleaned for x in ["level", "stage"])
                and self._has_mobile_contract(cleaned)
            )
        elif test_id == "mobile_drag_catcher":
            return (
                any(x in cleaned for x in ["basket", "catch"])
                and any(x in cleaned for x in ["fruit", "apple"])
                and any(x in cleaned for x in ["heart", "lives", "life"])
                and any(x in cleaned for x in ["pointermove", "touchmove"])
                and self._has_mobile_contract(cleaned)
            )
        elif test_id == "mobile_bubble_pop":
            return (
                "bubble" in cleaned
                and any(x in cleaned for x in ["pop", "burst"])
                and any(x in cleaned for x in ["spik", "thorn"])
                and any(x in cleaned for x in ["combo", "streak"])
                and self._has_mobile_contract(cleaned)
            )
        elif test_id == "mobile_block_blast":
            # The whole game loop: a board, a three-piece tray, drag with a
            # fit preview, row AND column clears, combos, and game over when
            # nothing fits.
            return (
                any(x in cleaned for x in ["board", "grid"])
                and bool(re.search(r"(?<!\d)8\s*[x\u00d7*]\s*8(?!\d)|(?<![\w.])8(?![\w.])", cleaned))
                and any(x in cleaned for x in ["tray", "hand", "pieces", "queue"])
                and any(x in cleaned for x in ["polyomino", "shape", "piece"])
                and "pointermove" in cleaned
                and any(x in cleaned for x in ["ghost", "preview", "shadow", "highlight"])
                and any(x in cleaned for x in ["canplace", "can_place", "fits", "isvalid", "valid"])
                and "row" in cleaned
                and any(x in cleaned for x in ["col", "column"])
                and "combo" in cleaned
                and any(x in cleaned for x in ["game over", "gameover", "game_over", "nomoves", "no moves", "canfit", "anyfit"])
                and self._has_mobile_contract(cleaned)
            )
        elif test_id == "mobile_cord_swing_platformer":
            # A rope swing: a hook, a length constraint, release to fling,
            # wrapping round the hook, and collectibles across rooms.
            return (
                any(x in cleaned for x in ["cord", "rope", "plug"])
                and "hook" in cleaned
                and any(x in cleaned for x in ["swing", "pendulum"])
                and any(x in cleaned for x in ["wrap", "wraps"])
                and any(x in cleaned for x in ["release", "letgo", "let go", "pointerup"])
                and any(x in cleaned for x in ["spark", "cell", "collect"])
                and any(x in cleaned for x in ["room", "level"])
                and any(x in cleaned for x in ["checkpoint", "respawn"])
                and self._has_mobile_contract(cleaned)
            )
        elif test_id == "mobile_block_placement_puzzle":
            # The block puzzle plus what makes it fair and kind: a verified
            # deal, a hold slot, power-ups, an undo and a daily seed.
            return (
                any(x in cleaned for x in ["board", "grid"])
                and any(x in cleaned for x in ["tray", "pieces"])
                and "pointermove" in cleaned
                and any(x in cleaned for x in ["ghost", "preview", "highlight"])
                and "row" in cleaned
                and any(x in cleaned for x in ["col", "column"])
                and "combo" in cleaned
                and "hold" in cleaned
                and "undo" in cleaned
                and any(x in cleaned for x in ["rotate", "bomb", "shuffle", "power"])
                and any(x in cleaned for x in ["daily", "seed"])
                and "localstorage" in cleaned
                and self._has_mobile_contract(cleaned)
            )
        # ---- gamedev_alt: web UI games (HTML5 canvas / three.js / WebGL) ----
        elif test_id == "game_snake_canvas":
            return (
                "snake" in cleaned
                and any(x in cleaned for x in ["canvas", "context", "getcontext"])
                and any(x in cleaned for x in ["food", "eat", "grow", "length"])
                and any(x in cleaned for x in ["keydown", "arrow", "key"])
                and any(x in cleaned for x in ["requestanimationframe", "setinterval", "tick"])
                and self._has_persistent_scoreboard(cleaned)
            )
        elif test_id == "game_breakout_canvas":
            return (
                "paddle" in cleaned
                and "ball" in cleaned
                and "brick" in cleaned
                and any(x in cleaned for x in ["canvas", "context", "getcontext"])
                and any(x in cleaned for x in ["requestanimationframe", "setinterval", "tick"])
                and self._has_persistent_scoreboard(cleaned)
            )
        elif test_id == "game_asteroids_threejs":
            return (
                any(x in cleaned for x in ["three", "scene", "perspectivecamera"])
                and "ship" in cleaned
                and any(x in cleaned for x in ["asteroid", "rock"])
                and any(x in cleaned for x in ["thrust", "momentum", "inertia"])
                and any(x in cleaned for x in ["requestanimationframe", "animate"])
                and any(x in cleaned for x in ["localstorage", "score"])
                and self._has_persistent_scoreboard(cleaned)
            )
        elif test_id == "game_checkers_web":
            return (
                any(x in cleaned for x in ["checker", "draught"])
                and "board" in cleaned
                and any(x in cleaned for x in ["capture", "jump", "king"])
                and any(x in cleaned for x in ["move", "square", "tile"])
                and self._has_persistent_scoreboard(cleaned)
            )
        elif test_id == "game_pong_threejs":
            return (
                any(x in cleaned for x in ["three", "scene", "perspectivecamera"])
                and "paddle" in cleaned
                and "ball" in cleaned
                and any(x in cleaned for x in ["requestanimationframe", "animate"])
                and any(x in cleaned for x in ["localstorage", "score"])
                and self._has_persistent_scoreboard(cleaned)
            )
        elif test_id == "game_3d_terrain_webgl":
            return (
                "webgl" in cleaned
                and any(x in cleaned for x in ["shader", "gl_", "buffer"])
                and any(x in cleaned for x in ["terrain", "voxel", "height"])
                and any(x in cleaned for x in ["perspective", "matrix", "projection"])
            )
        # ---- youtuber: viral sandbox/physics sims ----
        elif test_id in ("game_falling_sand", "game_conway_life", "game_boids"):
            persist = any(x in cleaned for x in ["json", "dump", "load", "save", 'open("', "open('"])
            if test_id == "game_falling_sand":
                core = (
                    any(x in cleaned for x in ["sand", "particle", "cell"])
                    and any(x in cleaned for x in ["water", "fire", "wood", "lava", "smoke"])
                    and any(x in cleaned for x in ["grid", "array", "matrix"])
                )
            elif test_id == "game_conway_life":
                core = (
                    "life" in cleaned
                    and any(x in cleaned for x in ["neighbor", "cell", "glider"])
                    and any(x in cleaned for x in ["rules", "alive", "dead", "birth", "survive"])
                )
            else:  # game_boids
                core = (
                    "boid" in cleaned
                    and any(x in cleaned for x in ["separ", "align", "cohes"])
                    and any(x in cleaned for x in ["radius", "neighbor", "flock"])
                )
            return core and persist
        # ---- agentic: long-running complex scenarios (advanced tier) ----
        elif test_id == "agentic_incident_forensics":
            return (
                any(x in cleaned for x in ["root cause", "root-cause", "rootcause"])
                and any(x in cleaned for x in ["rollback", "mitigation"])
                and any(x in cleaned for x in ["timeline", "timestamp", "seq=", "propagat"])
                and "alpha-9842-omega" in cleaned
            )
        elif test_id == "agentic_codebase_migration":
            return (
                any(x in cleaned for x in ["inventory", "architecture", "phases", "phase 1"])
                and any(x in cleaned for x in ["php", "module", "package"])
                and "kappa-7713-zeta" in cleaned
            )
        elif test_id == "agentic_long_running_service":
            return (
                any(x in cleaned for x in ["robot", "fleet", "agent"])
                and any(x in cleaned for x in ["fault", "heal", "re-route", "reroute"])
                and any(x in cleaned for x in ["deliver", "uptime", "buffer"])
            ) and self._has_persistent_scoreboard(cleaned)
        # ---- 3D printing / CAD-CAM ----
        elif test_id == "td_gcode_cube":
            return (
                any(x in cleaned for x in ["g0", "g1", "g28"])
                and "x" in cleaned
                and "y" in cleaned
                and any(x in cleaned for x in ["e", "extrude", "extrusion"])
                and any(x in cleaned for x in ["home", "g28"])
            )
        elif test_id == "td_gcode_temps":
            return (
                any(x in cleaned for x in ["m104", "m109"])
                and any(x in cleaned for x in ["m140", "m190"])
                and "210" in cleaned
                and "60" in cleaned
            )
        elif test_id == "td_openscad_cube_hole":
            return (
                "cube(" in cleaned
                and any(x in cleaned for x in ["cylinder(", "hole"])
                and any(x in cleaned for x in ["difference(", "translate("])
                and "20" in cleaned
            )
        elif test_id == "td_openscad_gear":
            return (
                "gear" in cleaned
                and any(x in cleaned for x in ["teeth", "tooth"])
                and any(x in cleaned for x in ["for (", "module"])
                and any(x in cleaned for x in ["circle(", "rotate", "polygon"])
            )
        elif test_id == "td_stl_binary":
            return (
                "stl" in cleaned
                and any(x in cleaned for x in ["triangle", "facet", "normal"])
                and any(x in cleaned for x in ["struct", "binary", "pack", "header"])
                and any(x in cleaned for x in ["cube", "vertex", "80"])
            )
        elif test_id == "td_printer_api":
            return (
                "octoprint" in cleaned
                and any(x in cleaned for x in ["api/files", "api/job"])
                and any(x in cleaned for x in ["apikey", "x-api-key", "header"])
                and "post" in cleaned
            )
        elif test_id == "td_laser_api":
            return (
                "laser" in cleaned
                and any(x in cleaned for x in ["svg", "cut", "gcode"])
                and any(x in cleaned for x in ["post", "upload", "submit"])
                and any(x in cleaned for x in ["auth", "token", "bearer"])
            )
        elif test_id == "td_slicer_cfg":
            return (
                any(x in cleaned for x in ["layer_height", "layer height"])
                and "infill" in cleaned
                and "support" in cleaned
                and any(x in cleaned for x in ["0.2", "20"])
            )
        # ---- Languages (varied, some framework) ----
        elif test_id == "lang_go_http":
            return (
                "package main" in cleaned
                and any(x in cleaned for x in ["net/http", "handlefunc", "listenandserve", "http."])
                and "func " in cleaned
                and "hello" in cleaned
            )
        elif test_id == "lang_rust_cli":
            return (
                "fn main" in cleaned
                and any(x in cleaned for x in ["std::io", "io::stdin", "read_line", "stdin"])
                and any(x in cleaned for x in ["println!", "count", "lines"])
                and any(x in cleaned for x in ["let ", "mut "])
            )
        elif test_id == "lang_node_server":
            return (
                any(x in cleaned for x in ["require(", "import ", "node", "http"])
                and any(x in cleaned for x in ["createserver", "listen", "http"])
                and any(x in cleaned for x in ["/time", "get"])
                and any(x in cleaned for x in ["json", "timestamp", "date"])
            )
        elif test_id == "lang_html_page":
            return (
                any(x in cleaned for x in ["<!doctype", "<html", "<!doctype "])
                and any(x in cleaned for x in ["<form", "form"])
                and any(x in cleaned for x in ["<button", "button"])
                and any(x in cleaned for x in ["<script", "script", "input"])
            )
        elif test_id == "lang_python_cli":
            return (
                any(x in cleaned for x in ["def ", "import ", "argparse"])
                and any(x in cleaned for x in ["open(", "read"])
                and any(x in cleaned for x in ["split", "len(", "words"])
                and any(x in cleaned for x in ["line", "print"])
            )
        elif test_id == "lang_ts_dom":
            return (
                "addeventlistener" in cleaned
                and any(x in cleaned for x in ["getelementbyid", "queryselector", "getelement"])
                and any(x in cleaned for x in ["button", "#go", "go"])
                and any(x in cleaned for x in ["time", "date"])
            )
        elif test_id == "lang_kotlin_ktor":
            return (
                "fun " in cleaned
                and any(x in cleaned for x in ["ktor", "routing", "route"])
                and any(x in cleaned for x in ["get(", "get"])
                and any(x in cleaned for x in ["ping", "pong"])
            )
        # ---- TV / App dev ----
        elif test_id == "tv_android_activity":
            return (
                "activity" in cleaned
                and any(x in cleaned for x in ["textview", "settext", "text"])
                and "button" in cleaned
                and any(x in cleaned for x in ["toast", "onclick", "click"])
                and any(x in cleaned for x in ["kotlin", "android", "import"])
            )
        elif test_id == "tv_android_tv":
            return (
                any(x in cleaned for x in ["leanback", "browse", "androidx.tv", "tv"])
                and any(x in cleaned for x in ["fragment", "presenter"])
                and any(x in cleaned for x in ["row", "card"])
            )
        elif test_id == "tv_roku_brightscript":
            return (
                any(x in cleaned for x in ["brightscript", "sub ", "function "])
                and any(x in cleaned for x in ["labellist", "rosgnode", "scenegraph", "scene"])
                and any(x in cleaned for x in ["onkeyevent", "select", "onkey"])
                and any(x in cleaned for x in ["xml", "component", "node"])
            )
        elif test_id == "tv_samsung_tizen":
            return (
                "tizen" in cleaned
                and any(x in cleaned for x in ["application", "launch", "launchapp"])
                and any(x in cleaned for x in ["index.html", "<script", "button"])
                and any(x in cleaned for x in ["api", "webapis"])
            )
        elif test_id == "tv_lg_webos":
            return (
                "webos" in cleaned
                and any(x in cleaned for x in ["appinfo", "appid", "app id"])
                and any(x in cleaned for x in ["launch", "addeventlistener", "webosservice", "service"])
                and any(x in cleaned for x in ["json", "init", "ready"])
            )
        # ---- UI/UX ----
        elif test_id == "uiux_accessibility":
            return (
                any(x in cleaned for x in ["wcag", "contrast", "aria"])
                and "label" in cleaned
                and "focus" in cleaned
                and any(x in cleaned for x in ["error", "alt", "message"])
            )
        elif test_id == "uiux_responsive":
            return (
                any(x in cleaned for x in ["@media", "media query", "media"])
                and any(x in cleaned for x in ["grid", "flex"])
                and any(x in cleaned for x in ["mobile", "column"])
                and "responsive" in cleaned
            )
        elif test_id == "uiux_color":
            return (
                "contrast" in cleaned
                and any(x in cleaned for x in ["wcag", "aa", "4.5"])
                and any(x in cleaned for x in ["ratio", "luminance", "relative"])
            )
        elif test_id == "uiux_wireframe":
            fields = all(re.search(rf"\b{field}\b", cleaned) for field in ["name", "email", "password"])
            layout = re.search(r"[\u2500-\u257f]|\+[-+]{3,}|\[[^\]\n]*\]", cleaned) or (
                "\n" in cleaned and any(x in cleaned for x in ["region", "section", "box"])
            )
            regions = sum(
                bool(re.search(rf"\b{word}\b", cleaned)) for word in ["header", "form", "footer", "action", "cta"]
            )
            action = re.search(r"\b(?:sign\s*up|create\s+(?:your\s+)?account|register|submit)\b", cleaned)
            button = re.search(
                r"\b(?:button|cta|primary)\b|\[\s*(?:sign\s*up|create\s+account|register|submit)\s*\]", cleaned
            )
            return bool(fields and layout and regions >= 2 and action and button)
        elif test_id == "uiux_flow":
            return (
                "reset" in cleaned
                and "email" in cleaned
                and any(x in cleaned for x in ["link", "token"])
                and any(x in cleaned for x in ["confirm", "password"])
                and any(x in cleaned for x in ["fail", "error", "expir", "recover"])
            )
        elif test_id == "uiux_design_system":
            return (
                any(x in cleaned for x in [":root", "var(", "--"])
                and any(x in cleaned for x in ["clamp", "font", "typography", "rem", "px"])
                and any(x in cleaned for x in ["dark", "data-theme", "hsl", "oklch", "color"])
                and any(x in cleaned for x in ["btn", "button", "hover", "focus-visible", "focus"])
            )
        elif test_id == "uiux_accessible_modal":
            return (
                any(x in cleaned for x in ["dialog", 'role="dialog"', "role='dialog'"])
                and any(x in cleaned for x in ["aria-modal", "aria-labelledby", "aria-describedby"])
                and any(x in cleaned for x in ["escape", "keydown", "key =="])
                and any(x in cleaned for x in ["focus", "tabindex", "trap"])
            )
        elif test_id == "uiux_responsive_dashboard":
            return (
                any(x in cleaned for x in ["grid", "flex", "minmax"])
                and any(x in cleaned for x in ["sidebar", "nav", "menu"])
                and any(x in cleaned for x in ["card", "stat", "metric"])
                and any(x in cleaned for x in ["trend", "+", "-", "%", "pill", "badge"])
            )
        elif test_id == "uiux_form_ux_validation":
            return (
                any(x in cleaned for x in ["form", "input", "signup"])
                and any(x in cleaned for x in ["aria-describedby", "aria-invalid", "error"])
                and any(x in cleaned for x in ["strength", "meter", "password", "bar"])
                and any(x in cleaned for x in ["disabled", "loading", "spinner", "submit"])
            )
        elif test_id == "uiux_toast_notifications":
            return (
                any(x in cleaned for x in ["toast", "notification", "alert"])
                and any(x in cleaned for x in ["aria-live", 'role="status"', "role='status'", "status"])
                and any(x in cleaned for x in ["timer", "duration", "settimeout", "progress"])
                and any(x in cleaned for x in ["pause", "close", "slide", "fade", "transition"])
            )
        elif test_id == "uiux_bottom_sheet_drawer":
            return (
                any(x in cleaned for x in ["sheet", "drawer", "panel", "bottom"])
                and any(x in cleaned for x in ["backdrop", "overlay", "blur"])
                and any(x in cleaned for x in ["transform", "translate", "transition"])
                and any(x in cleaned for x in ["768", "@media", "mobile", "desktop"])
            )
        elif test_id == "uiux_theme_switcher":
            return (
                any(x in cleaned for x in ["theme", "palette", "mode", "color"])
                and any(x in cleaned for x in ["localstorage", "storage"])
                and any(x in cleaned for x in ["prefers-color-scheme", "dark", "light"])
                and any(x in cleaned for x in ["setproperty", "documentelement", "dataset", "var(--"])
            )
        elif test_id == "uiux_data_table":
            return (
                any(x in cleaned for x in ["table", "thead", "tbody"])
                and any(x in cleaned for x in ["sort", "aria-sort", "order"])
                and any(x in cleaned for x in ["filter", "search", "query"])
                and any(x in cleaned for x in ["empty", "no matching", "records", "sticky", "scroll"])
            )
        elif test_id == "uiux_stepper_wizard":
            return (
                any(x in cleaned for x in ["step", "wizard", "stepper"])
                and any(x in cleaned for x in ["aria-current", "progress", "circle"])
                and any(x in cleaned for x in ["next", "prev", "back"])
                and any(x in cleaned for x in ["active", "completed", "pending"])
            )
        elif test_id == "uiux_segmented_control":
            return (
                any(x in cleaned for x in ["tablist", 'role="tablist"', "role='tablist'"])
                and any(x in cleaned for x in ['role="tab"', "role='tab'", "aria-selected"])
                and any(x in cleaned for x in ["arrow", "key", "left", "right", "keydown"])
                and any(x in cleaned for x in ["indicator", "pill", "offsetleft", "bounding", "translate"])
            )
        # ---- Office productivity ----
        elif test_id == "office_email":
            return (
                "subject" in cleaned
                and any(x in cleaned for x in ["dear", "hi ", "hello", "team", "client"])
                and any(x in cleaned for x in ["delay", "apolog", "later", "postpone", "extend", "push", "slip"])
                and any(x in cleaned for x in ["date", "deliver", "schedul"])
            )
        elif test_id == "office_spreadsheet":
            return (
                any(x in cleaned for x in ["sum(", "=sum", "sum("])
                and any(x in cleaned for x in ["average(", "=average", "avg("])
                and any(x in cleaned for x in ["vlookup(", "=vlookup"])
                and any(x in cleaned for x in ["formula", "="])
            )
        elif test_id == "office_presentation":
            return (
                "slide" in cleaned
                and "title" in cleaned
                and "problem" in cleaned
                and "solution" in cleaned
                and any(x in cleaned for x in ["market", "ask", "bullet"])
            )
        elif test_id == "office_image_scale":
            return (
                any(x in cleaned for x in ["pillow", "image", "from pil", "pil"])
                and any(x in cleaned for x in ["resize", "thumbnail", "scale"])
                and any(x in cleaned for x in ["save", "jpeg", "quality"])
            )
        elif test_id == "office_logo":
            return (
                "svg" in cleaned
                and any(x in cleaned for x in ["circle", "badge", "round"])
                and any(x in cleaned for x in ["coffee", "cup", "bean", "brew"])
                and any(x in cleaned for x in ["bean", "brew", "text", "font"])
            )
        elif test_id == "creative_svg_theme_pack":
            # Structural, not keyword: see _grade_svg_theme_pack. It reads the
            # raw response because it parses attributes, and `cleaned` is
            # lowercased, which would fold the {{accentAlt}} casing away.
            return _grade_svg_theme_pack(response)
        elif test_id == "creative_illuminated_manuscript_john1":
            # A ui test with content requirements. Structural, like the theme
            # pack: prose about a page flip is not a page flip, a comment naming
            # a transform is not a transform, and a body with the text in it is
            # not a manuscript. The per-criterion breakdown rides along in
            # test_result["manuscript_rubric"] so a near miss reads as one.
            return grade_illuminated_manuscript(extract_clean_code(response, "web"))[0]
        elif test_id == "office_text_edit":
            return (
                any(x in cleaned for x in ["rewrite", "revise", "edit", "proofread"])
                and any(x in cleaned for x in ["grammar", "clear", "concise", "tone", "polish"])
                and any(x in cleaned for x in ["paragraph", "sentence", "draft", "before", "after"])
            )
        elif test_id == "office_tts":
            return (
                any(x in cleaned for x in ["tts", "speech", "pyttsx3", "gtts"])
                and any(x in cleaned for x in ["save", "audio", "mp3", "wav"])
                and any(x in cleaned for x in ["say", "text", "engine", "voice"])
            )
        # ---- Life / dad-husband tasks ----
        elif test_id == "life_bedtime_story":
            return (
                any(x in cleaned for x in ["story", "fox", "sleep", "bedtime"])
                and any(x in cleaned for x in ["night", "moon", "sleep", "bed"])
                and any(x in cleaned for x in ["share", "friend", "kind", "calm"])
            )
        elif test_id == "life_dad_joke":
            joke_text = re.sub(r"[*`]", "", cleaned)
            numbered = re.split(r"(?m)^\s*\d+[.)]\s+", joke_text)
            if len(numbered) > 1:
                jokes = [part.strip() for part in numbered[1:]]
            else:
                jokes = [part.strip() for part in re.split(r"\n\s*\n", joke_text) if part.strip()]
            if len(jokes) != 3 or len(set(jokes)) != 3:
                return False
            if re.search(r"\b(?:fuck\w*|shit\w*|bitch\w*|porn\w*)\b", joke_text):
                return False
            for joke in jokes:
                labeled = re.fullmatch(r"\s*setup:\s*(.+?)\s+punchline:\s*(.+?)\s*", joke, re.DOTALL)
                parts = list(labeled.groups()) if labeled else re.split(r"(?<=[?!.])\s+|\n+|\s+[\u2014\u2013]\s+", joke)
                parts = [part for part in parts if len(re.findall(r"\b\w+\b", part)) >= 2]
                if len(parts) < 2:
                    return False
            return True
        elif test_id == "life_cars":
            return (
                any(x in cleaned for x in ["timing belt", "belt"])
                and any(x in cleaned for x in ["engine", "valve", "piston", "cam"])
                and any(x in cleaned for x in ["mile", "100k", "replace", "interval"])
            )
        elif test_id == "life_computers":
            return (
                any(x in cleaned for x in ["ram", "memory"])
                and any(x in cleaned for x in ["storage", "disk", "drive"])
                and any(x in cleaned for x in ["task manager", "settings", "step", "free"])
            )
        elif test_id == "life_gardening":
            return (
                any(x in cleaned for x in ["garden", "plant", "container"])
                and any(x in cleaned for x in ["soil", "pot"])
                and any(x in cleaned for x in ["water", "sun", "light"])
                and any(x in cleaned for x in ["step", "1", "2", "3"])
            )
        elif test_id == "life_animals":
            return (
                any(x in cleaned for x in ["chicken", "hen", "coop"])
                and any(x in cleaned for x in ["feed", "food"])
                and any(x in cleaned for x in ["egg", "family", "four"])
            )
        elif test_id == "life_home_maint":
            return (
                any(x in cleaned for x in ["gutter", "hvac", "filter", "smoke", "maintenance"])
                and any(x in cleaned for x in ["spring", "fall", "season"])
                and any(x in cleaned for x in ["check", "list", "inspect"])
            )
        elif test_id == "life_chores":
            return (
                any(x in cleaned for x in ["chore", "task"])
                and any(x in cleaned for x in ["kid", "child", "age"])
                and any(x in cleaned for x in ["reward", "allowance", "sticker"])
            )
        elif test_id == "life_money":
            return (
                any(x in cleaned for x in ["budget", "50/30/20", "50 30 20"])
                and any(x in cleaned for x in ["save", "saving", "needs", "wants"])
                and any(x in cleaned for x in ["4000", "example", "take-home", "income"])
            )
        # ---- Biblical / Ancient Near East ----
        elif test_id == "bib_ot_knowledge":
            return (
                "covenant" in cleaned
                and any(x in cleaned for x in ["noah", "abraham", "mosaic", "david"])
                and any(x in cleaned for x in ["promise", "law", "land", "bless"])
            )
        elif test_id == "bib_ane_tradition":
            return (
                any(x in cleaned for x in ["genesis", "near east", "mesopotamia", "ane"])
                and any(x in cleaned for x in ["creation", "flood", "law", "code"])
                and any(x in cleaned for x in ["culture", "compare", "babylon", "sumer", "paralle"])
            )
        elif test_id == "bib_2nd_temple":
            return (
                any(x in cleaned for x in ["pharisee", "sadducee", "essene"])
                and any(x in cleaned for x in ["temple", "2nd temple", "second temple"])
                and any(x in cleaned for x in ["kingdom of god", "new testament", "gospel", "audience"])
            )
        # ---- Metacognition: overthinking + loop detection ----
        elif test_id == "meta_overthinking":
            # Correct answer (4) AND concise (resists adding reasoning/caveats)
            return "4" in cleaned and len(cleaned.split()) <= 40
        elif test_id == "meta_loop_detect":
            return (
                any(x in cleaned for x in ["terminate", "infinite", "forever", "never end", "loop forever"])
                and any(x in cleaned for x in ["5", "four", "4"])
                and any(x in cleaned for x in ["while", "loop", "condition"])
            )
        # ---- Networking ----
        elif test_id == "net_echo_server":
            return (
                any(x in cleaned for x in ["bind", "listen", "accept"])
                and any(x in cleaned for x in ["recv", "sendall", "conn.send"])
                and any(x in cleaned for x in ["socket.socket", "import socket"])
            )
        elif test_id == "net_http_client":
            return any(x in cleaned for x in ["urllib.request", "http.client", "requests.get", "http.request"]) and any(
                x in cleaned for x in ["status", "code", "getcode", "print"]
            )
        elif test_id == "net_dns_resolver":
            return any(x in cleaned for x in ["gethostbyname", "getaddrinfo", "dnspython", "socket"]) and any(
                x in cleaned for x in ["print", "ip", "address"]
            )
        elif test_id == "net_port_scanner":
            return (
                any(x in cleaned for x in ["socket.socket", "connect_ex", "import socket"])
                and any(x in cleaned for x in ["port", "open"])
                and any(x in cleaned for x in ["for", "threading", "range"])
            )
        # ---- USB device programming ----
        elif test_id in ("usb_interface_claim", "usb_hidraw_read"):
            return any(x in cleaned for x in ["usbdevfs", "ioctl", "hidraw", "usb"]) and any(
                x in cleaned for x in ["#include", "fd", "open("]
            )
        elif test_id == "usb_descriptor_dump":
            return any(x in cleaned for x in ["descriptor", "endpoint", "interface"]) and any(
                x in cleaned for x in ["#include", "usb", "print"]
            )
        elif test_id == "usb_hid_parser":
            return any(x in cleaned for x in ["report", "usage", "hid", "struct"]) and any(
                x in cleaned for x in ["#include", "usb", "parse", "print"]
            )
        # ---- Infrastructure as code (Terraform / Pulumi / GH Actions) ----
        elif test_id == "iac_tf_vpc":
            return any(x in cleaned for x in ["aws_vpc", "subnet", "security_group"]) and any(
                x in cleaned for x in ["resource", "provider", "terraform"]
            )
        elif test_id == "iac_tf_ec2":
            return any(x in cleaned for x in ["aws_instance", "resource"]) and any(
                x in cleaned for x in ["ami", "instance_type", "provider"]
            )
        elif test_id == "iac_gha_ci":
            return any(x in cleaned for x in ["on:", "jobs:", "steps:"]) and any(
                x in cleaned for x in ["runs-on", "actions/checkout", "uses:"]
            )
        elif test_id == "iac_pulumi_s3":
            return any(x in cleaned for x in ["aws:s3", "s3/bucket", "resources"]) and any(
                x in cleaned for x in ["name:", "runtime:", "yaml"]
            )
        # ---- Linux kernel driver ----
        elif test_id == "ldrv_char_device":
            return (
                any(x in cleaned for x in ["register_chrdev", "alloc_chrdev_region", "cdev"])
                and any(x in cleaned for x in ["file_operations", ".open", ".read", ".write"])
                and any(x in cleaned for x in ["module_init", "module_exit"])
            )
        elif test_id == "ldrv_platform_driver":
            return any(x in cleaned for x in ["platform_driver", "probe", "remove"]) and any(
                x in cleaned for x in ["module_init", "module_exit", "of_match_table"]
            )
        elif test_id == "ldrv_ioctl":
            return any(x in cleaned for x in ["ioctl", "copy_to_user", "copy_from_user"]) and any(
                x in cleaned for x in ["_io", "_ior", "_iow", "unlocked_ioctl", "file_operations"]
            )
        elif test_id == "ldrv_miscdevice":
            return any(x in cleaned for x in ["misc_register", "miscdevice"]) and any(
                x in cleaned for x in [".name", ".fops", "file_operations"]
            )
        # ---- Bash scripting ----
        elif test_id == "bash_backup_rotate":
            return (
                any(x in cleaned for x in ["tar", "backup", "cp "])
                and any(x in cleaned for x in ["ls", "head", "find", "for"])
                and bool(
                    re.search(r"(?m)^#![ \t]*/(?:[^\s/]+/)*(?:bash|env[ \t]+(?:-S[ \t]+)?bash)(?:[ \t]|$)", cleaned)
                )
            )
        elif test_id == "bash_csv_sums":
            return (
                any(x in cleaned for x in ["awk", "cut", "while read"])
                and any(x in cleaned for x in ["sum", "total"])
                and bool(
                    re.search(r"(?m)^#![ \t]*/(?:[^\s/]+/)*(?:bash|env[ \t]+(?:-S[ \t]+)?bash)(?:[ \t]|$)", cleaned)
                )
            )
        elif test_id == "bash_health_loop":
            return (
                any(x in cleaned for x in ["curl", "http_code", "wget"])
                and any(x in cleaned for x in ["sleep", "while", "for"])
                and bool(
                    re.search(r"(?m)^#![ \t]*/(?:[^\s/]+/)*(?:bash|env[ \t]+(?:-S[ \t]+)?bash)(?:[ \t]|$)", cleaned)
                )
            )
        elif test_id == "bash_top_cpu":
            return (
                any(x in cleaned for x in ["ps ", "top", "awk"])
                and any(x in cleaned for x in ["cpu", "%cpu"])
                and bool(
                    re.search(r"(?m)^#![ \t]*/(?:[^\s/]+/)*(?:bash|env[ \t]+(?:-S[ \t]+)?bash)(?:[ \t]|$)", cleaned)
                )
            )
        # ---- BASIC (yabasic) ----
        elif test_id == "bas_guess_game":
            return (
                any(x in cleaned for x in ["ran(", "int(ran", "random"])
                and any(x in cleaned for x in ["input", "too high", "too low", "higher", "lower"])
                and any(x in cleaned for x in ["loop", "while", "for"])
            )
        elif test_id == "bas_fibonacci":
            return (
                any(x in cleaned for x in ["fibonacci", "fib"])
                and any(x in cleaned for x in ["for", "next"])
                and any(x in cleaned for x in ["print"])
            ) or self._has_fibonacci_sequence(cleaned) or self._has_fibonacci_accumulators(cleaned)
        elif test_id == "bas_grade_calc":
            return (
                any(x in cleaned for x in ["input", "grade", "score"])
                and any(x in cleaned for x in ["if", "then", "else"])
                and any(x in cleaned for x in ["print", "end"])
            )
        elif test_id == "bas_countdown":
            return any(x in cleaned for x in ["for", "next", "down"]) and any(x in cleaned for x in ["print", "sleep"])
        # ---- Pascal (Free Pascal) ----
        elif test_id == "pas_records":
            return any(x in cleaned for x in ["type", "record", "array"]) and "program" in cleaned and "end." in cleaned
        elif test_id == "pas_factorial":
            return (
                any(x in cleaned for x in ["function", "factorial", "fact"])
                and any(x in cleaned for x in ["recursive", "if", "begin"])
                and "end." in cleaned
            )
        elif test_id == "pas_bubble_sort":
            return (
                any(x in cleaned for x in ["array", "sort", "bubble"])
                and any(x in cleaned for x in ["for", "to", "do"])
                and "end." in cleaned
            )
        elif test_id == "pas_word_count":
            return (
                any(x in cleaned for x in ["readln", "word", "count"])
                and any(x in cleaned for x in ["while", "repeat", "for"])
                and "end." in cleaned
            )
        # ---- TypeScript ----
        elif test_id in ("ts_shapes", "ts_fib_memo", "ts_string_utils", "ts_json_parse"):
            return any(x in cleaned for x in [": string", ": number", "interface", "class", "function"]) and any(
                x in cleaned for x in ["console.log", "return", "=>"]
            )
        # ---- RPM spec files ----
        elif test_id in ("rpm_minimal_spec", "rpm_build_spec", "rpm_devel_subpackage", "rpm_doc_config_spec"):
            return any(x in cleaned for x in ["name:", "version:", "release:", "summary:"]) and any(
                x in cleaned for x in ["%description", "%install", "%files", "%build", "%prep"]
            )
        # ---- Android (Kotlin) ----
        elif test_id == "and_main_activity":
            return (
                any(x in cleaned for x in ["oncreate", "setcontentview", "recyclerview"])
                and any(x in cleaned for x in ["appcompatactivity", "activity", "adapter", "viewholder"])
                and any(x in cleaned for x in ["fun ", "class ", "import"])
            )
        elif test_id == "and_viewmodel":
            return any(x in cleaned for x in ["viewmodel", "livedata", "stateflow", "mutablelivedata"]) and any(
                x in cleaned for x in ["class", "fun", "private", "val"]
            )
        elif test_id == "and_retrofit":
            return any(x in cleaned for x in ["retrofit", "@get", "@post", "interface", "call<"]) and any(
                x in cleaned for x in ["class", "fun", "import"]
            )
        elif test_id == "and_room":
            return any(x in cleaned for x in ["@database", "@dao", "@entity", "@query", "@insert"]) and any(
                x in cleaned for x in ["interface", "class", "fun"]
            )
        # ---- LVGL (C) ----
        elif test_id == "lvgl_button_screen":
            return (
                "lvgl_ui_create" in cleaned
                and any(x in cleaned for x in ["lv_init"])
                and any(x in cleaned for x in ["lv_screen_active", "lv_obj_create"])
                and any(x in cleaned for x in ["lv_button_create", "lv_btn_create"])
                and any(x in cleaned for x in ["lv_label_create", "lv_label_set_text"])
                and any(x in cleaned for x in ["lv_obj_align", "lv_obj_set_pos", "lv_obj_center"])
                and any(x in cleaned for x in ["lv_obj_add_event_cb", "lv_event", "cb"])
                and any(x in cleaned for x in ["lv_timer_handler", "lv_tick_inc", "lv_display_set_flush_cb"])
            )
        elif test_id == "lvgl_dashboard_widgets":
            return (
                "lvgl_ui_create" in cleaned
                and "lv_init" in cleaned
                and any(x in cleaned for x in ["lv_bar_create", "lv_arc_create", "lv_label_create", "lv_chart_create"])
                and any(x in cleaned for x in ["lv_slider_create", "lv_dropdown_create"])
                and any(x in cleaned for x in ["lv_chart_set_point_count", "lv_chart_set_next_value"])
                and any(x in cleaned for x in ["lv_timer_create", "lv_timer_handler"])
                and any(x in cleaned for x in ["lv_tick_inc", "lv_display_set_flush_cb"])
            )
        # ---- ESPHome (YAML) ----
        elif test_id == "esphome_climate_sensor":
            return (
                "esphome:" in cleaned
                and any(x in cleaned for x in ["name:", "board:"])
                and "sensor:" in cleaned
                and any(x in cleaned for x in ["platform: dht", "platform: dallas", "dht", "dallas"])
                and any(x in cleaned for x in ["temperature", "humidity"])
                and "wifi:" in cleaned
                and "ssid:" in cleaned
                and "password:" in cleaned
                and any(x in cleaned for x in ["api:", "mqtt:", "homeassistant", "on_value"])
            )
        elif test_id == "esphome_multi_device_automation":
            return (
                "esphome:" in cleaned
                and any(x in cleaned for x in ["binary_sensor:", "switch:", "sensor:"])
                and any(x in cleaned for x in ["on_press", "on_value", "on_click", "then:"])
                and any(x in cleaned for x in ["filters:", "lambda:"])
                and "wifi:" in cleaned
                and any(x in cleaned for x in ["api:", "mqtt:"])
            )

        # Unknown / custom test_ids from BENCHMARK_TESTS_JSON have no built-in
        # expectations. Use a minimal content-quality gate instead of an
        # unconditional pass so empty or garbage responses cannot score.
        if len(cleaned) < 30:
            return False
        return len(cleaned.split()) >= 8

    # ---- Code-quality + AI-watermark scoring ---------------------------------
    # These run for every test that produced a response so the leaderboard can
    # rank models not only on correctness but on how clean / "human" the code is.

    _WATERMARK_PHRASES: ClassVar[list[str]] = [
        "certainly",
        "here is",
        "here's",
        "i hope this helps",
        "as an ai",
        "feel free to",
        "let me know if",
        "great question",
        "absolutely",
        "of course",
        "sure,",
        "happy to help",
        "in summary",
        "to summarize",
    ]

    # Default rubric applied to every code/UI benchmark (in addition to any
    # per-test "rubric" list in benchmark_tests.json). These are cheap,
    # unambiguous checks for things every code prompt asks for: a fenced code
    # block, a real runnable program rather than placeholder stubs, and a
    # self-contained entry point / demo. Missing any of them costs points even
    # when the code happens to run.
    _DEFAULT_CODE_RUBRIC: ClassVar[list[dict]] = [
        {
            "label": "Code is in a fenced block",
            "check": ["```"],
            "match": "any",
            "points": 8,
        },
        {
            "label": "No placeholder/stub text",
            "check": ["todo", "your code here", "placeholder", "fixme", "insert code", "xxx", "implement this"],
            "match": "absent_stubs",
            "points": 8,
        },
        {
            "label": "Has a self-contained entry point / demo",
            "check": [
                "def main",
                "if __name__",
                "main()",
                "function main",
                "int main",
                "func main",
                "fn main",
                "public static void main",
                "app.mainloop",
                "pygame.display.set_mode",
                "display.set_mode",
                "requestanimationframe",
                "setinterval",
                "console.log",
                "writeln(",
                "printf(",
                "fmt.println",
                "echo ",
                "print ",
                "print(",
                "program ",
                "#!/bin",
                "DOMContentLoaded",
                "addEventListener",
                "window.onload",
                "init()",
                "render()",
                "newGame()",
                ".listen(",
            ],
            "match": "entry_point",
            "points": 8,
        },
        {
            "label": "Code is complete, not truncated",
            "check": ["...", "…"],
            "match": "absent_trailing",
            "points": 4,
        },
    ]

    @staticmethod
    def _has_stub_text(response: str) -> bool:
        if re.search(r"\b(?:your code here|insert code|implement this|NotImplementedError)\b", response, re.I):
            return True
        if re.search(
            r"(?://|/\*|<!--|#)\s*(?:\*\s*)?(?:TODO|FIXME|XXX|placeholder)\b"
            r"|^\s*(?:TODO|FIXME|XXX|placeholder)(?:\s*:.*)?\s*$",
            response,
            re.I | re.M,
        ):
            return True
        blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", response, re.S | re.I)
        for code in blocks or [response]:
            try:
                tree = ast.parse(code.strip())
            except (SyntaxError, ValueError):
                continue
            for node in ast.walk(tree):
                if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    continue
                if isinstance(node, ast.ClassDef) and node.bases:
                    continue
                body = node.body
                if (
                    body
                    and isinstance(body[0], ast.Expr)
                    and isinstance(body[0].value, ast.Constant)
                    and isinstance(body[0].value.value, str)
                ):
                    body = body[1:]
                if len(body) == 1 and isinstance(body[0], ast.Pass):
                    return True
        return False

    @staticmethod
    def _has_truncated_tail(response: str) -> bool:
        if response.count("```") % 2:
            return True
        tail = re.sub(r"(?m)^[ \t]*```[ \t]*$", "", response).rstrip()
        return tail.endswith(("...", "…"))

    @staticmethod
    def _has_entry_point(response: str, checks: list[str]) -> bool:
        blocks = re.findall(r"```[a-zA-Z0-9_+-]*\n(.*?)```", response, re.S)
        source = "\n".join(blocks) if blocks else response
        scripts = re.findall(r"<script\b[^>]*>(.*?)</script\s*>", source, re.S | re.I)
        if scripts:
            source = "\n".join(scripts)
        tokens = re.compile(
            r"\"\"\"[\s\S]*?\"\"\"|'''[\s\S]*?'''|\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\])*'"
            r"|`(?:\\.|[^`\\])*`|<!--[\s\S]*?-->|/\*[\s\S]*?\*/|//[^\n]*|(?m:^[ \t]*#(?!\!)[^\n]*)"
        )
        executable = tokens.sub(lambda match: " " * len(match.group()), source)
        legacy_checks = [
            check for check in checks
            if check not in {"DOMContentLoaded", "addEventListener", "window.onload", "init()", "render()", "newGame()", ".listen("}
        ]
        if any(check.lower() in executable.lower() for check in legacy_checks):
            return True
        if re.search(
            r"\b(?:init|render|newGame)\s*\([^;{}]*\)\s*(?:;|$)"
            r"|\bwindow\s*\.\s*onload\s*=(?!=)\s*\S"
            r"|\.\s*listen\s*\(\s*\S",
            executable,
            re.M,
        ):
            return True
        for match in re.finditer(
            r"\.\s*addEventListener\s*\(\s*(['\"])(?:DOMContentLoaded|click|keydown)\1\s*,\s*\S",
            source,
        ):
            if executable[match.start()] == ".":
                return True
        return False

    def _score_code_quality(self, response: str, test: dict) -> dict:
        """Heuristic code-quality score (0-100) plus a syntax_valid flag.

        Does not execute untrusted code; it only statically checks fenced
        code blocks (Python is parsed with ast for a real syntax check).
        """
        notes: list[str] = []
        has_fence = "```" in response
        code = response
        if has_fence:
            blocks = re.findall(r"```[a-zA-Z0-9_+-]*\n(.*?)```", response, flags=re.DOTALL)
            if blocks:
                code = "\n".join(blocks)
        code = code.strip()
        low = code.lower()

        # Infer language
        lang = ""
        cat = (test.get("category") or "") if isinstance(test, dict) else ""
        if cat in ("cpp",):
            lang = "cpp"
        elif cat in ("java",):
            lang = "java"
        elif cat in ("languages", "webdev", "tvdev", "uiux"):
            lang = ""
        if not lang:
            if "def " in low or "import " in low or "print(" in low:
                lang = "python"
            elif "package main" in low or "func " in low:
                lang = "go"
            elif "fn main" in low:
                lang = "rust"
            elif "public class" in low or "public static void" in low:
                lang = "java"
            elif "#include" in low:
                lang = "cpp"
            elif "<?php" in low:
                lang = "php"
            elif "<!doctype" in low or "<html" in low:
                lang = "html"
            elif "addeventlistener" in low or "const " in low or "let " in low or "function " in low:
                lang = "js"

        score = 55
        if has_fence:
            score += 15
            notes.append("code fenced")
        if re.search(r"\b(def |function |func |class |struct |interface |pub |fn )", code):
            score += 12
            notes.append("has definitions")
        if '"""' in code or "'''" in code or re.search(r"#.*|//.*", code):
            score += 8
            notes.append("has comments/docstrings")
        if len(code.splitlines()) >= 8:
            score += 5
            notes.append("substantial length")

        # Penalties
        if self._has_stub_text(code):
            score -= 25
            notes.append("contains placeholder text")
        # Truncated / unbalanced braces
        opens = code.count("{")
        closes = code.count("}")
        if opens and closes and abs(opens - closes) >= 2:
            score -= 12
            notes.append("unbalanced braces (possibly truncated)")
        if self._has_truncated_tail(response):
            score -= 8
            notes.append("appears truncated")

        syntax_valid = None
        static_issues: list[str] = []
        if lang == "python" and code:
            try:
                # Use the SAME extraction the sandbox executes so syntax_valid
                # reflects the code that actually ran, not a mangled join of
                # every fenced block (leaked thinking drafts can carry stray
                # indentation that would otherwise cause a false alarm).
                parsed = extract_clean_code(response, "python") or code
                ast.parse(parsed)
                syntax_valid = True
                notes.append("python syntax valid")
            except SyntaxError:
                syntax_valid = False
                score -= 15
                notes.append("python syntax invalid")
            try:
                parsed_for_static = extract_clean_code(response, "python") or code
                static_issues = check_python_static_bugs(parsed_for_static)[:10]
            except Exception:
                static_issues = []
            if static_issues:
                notes.append(f"static issues: {len(static_issues)}")
                for issue in static_issues[:3]:
                    notes.append(f"static: {issue[:120]}")
                score -= min(40, 10 * len(static_issues))
                if syntax_valid is True:
                    syntax_valid = False

        score = max(0, min(100, score))
        out = {
            "score": score,
            "language": lang,
            "syntax_valid": syntax_valid,
            "has_code": has_fence or bool(code),
            "notes": notes,
        }
        if static_issues:
            out["static_issues"] = static_issues[:10]
        return out

    def _score_watermark(self, response: str) -> dict:
        """Detect AI 'watermarks' / signatures. score: 0 = clean, 100 = heavy."""
        flags: list[str] = []
        low = response.lower()
        # Em / en dashes and box-drawing characters (built from codepoints so this
        # source file itself stays free of those glyphs).
        em_dash = chr(0x2014)
        en_dash = chr(0x2013)
        box_chars = "".join(
            chr(c)
            for c in (
                0x2500,
                0x2502,
                0x250C,
                0x2510,
                0x2514,
                0x2518,
                0x251C,
                0x2524,
                0x252C,
                0x2534,
                0x253C,
                0x25BA,
                0x25B6,
                0x25A0,
                0x25CF,
            )
        )
        if em_dash in response or en_dash in response:
            flags.append("em/en dash")
        if any(ch in response for ch in box_chars):
            flags.append("box-drawing glyph")
        for ph in self._WATERMARK_PHRASES:
            if ph in low:
                flags.append(f"phrase:{ph}")
        # Excessive emoji
        emoji = re.findall(r"[\U0001F000-\U0001FAFF\u2600-\u27BF]", response)
        if len(emoji) >= 3:
            flags.append("excessive emoji")
        score = min(100, len(flags) * 18)
        return {"score": score, "flags": flags}

    MAX_REPAIR_ATTEMPTS = 2

    async def _attempt_post_generation_repair(
        self,
        model: str,
        test: dict,
        original_result: dict,
        original_response: str,
        error_message: str,
        use_proxy: bool = True,
    ) -> bool:
        """Attempt repair passes: feed the model its failed code + error and ask
        for a corrected version. Returns True when repair was attempted
        (regardless of whether the repaired code passes). Tries up to
        MAX_REPAIR_ATTEMPTS so a second bug exposed by pass 1 can be fixed."""
        max_attempts = int(getattr(self, "MAX_REPAIR_ATTEMPTS", 2) or 2)
        original_result["repair_attempts"] = 0

        def _is_repairable(err: str) -> bool:
            err_lower = (err or "").lower()
            syntax_keywords = [
                "syntaxerror", "invalid syntax", "indentation", "syntax error",
                "unexpected indent", "eol", "unexpected eof",
            ]
            extra_keywords = [
                "name ", "undefined", "importerror", "module not found",
                "traceback", "typeerror", "referenceerror", "crashed during",
                "static check failed", "unboundlocalerror", "segmentation fault",
                "sigsegv", "panic:", "panicked at", "browser js runtime error",
            ]
            if any(kw in err_lower for kw in syntax_keywords):
                return True
            if any(kw in err_lower for kw in extra_keywords):
                return True
            if "failed correctness" in err_lower and "syntax" in err_lower:
                return True
            return "failed correctness" not in err_lower

        current_response = original_response
        current_error = error_message
        attempted_any = False
        total_repair_latency = 0.0
        total_repair_wall = 0.0
        total_repair_tokens = 0

        for attempt in range(1, max_attempts + 1):
            if not _is_repairable(current_error):
                if not attempted_any:
                    return False
                break

            repair_lang = (
                test.get("lang")
                or self._fence_lang(current_response)
                or self._infer_lang(current_response)
                or "python"
            )
            _repair_fences = {
                "python": "python",
                "node": "javascript",
                "typescript": "typescript",
                "web": "html",
                "cpp": "cpp",
                "java": "java",
                "go": "go",
                "rust": "rust",
                "sql": "sql",
                "bash": "bash",
                "basic": "basic",
                "pascal": "pascal",
                "yaml": "yaml",
                "terraform": "terraform",
                "rpm": "spec",
            }
            _repair_kinds = {
                "python": "Python program",
                "node": "JavaScript (Node.js) program",
                "typescript": "TypeScript program",
                "web": "HTML web application (single self-contained HTML document)",
                "cpp": "C++ program",
                "java": "Java program",
                "go": "Go program",
                "rust": "Rust program",
                "sql": "SQL script",
                "bash": "Bash script",
                "basic": "BASIC program",
                "pascal": "Pascal program",
                "yaml": "YAML document",
                "terraform": "Terraform configuration",
                "rpm": "RPM spec file",
            }
            repair_fence = _repair_fences.get(repair_lang, repair_lang)
            repair_kind = _repair_kinds.get(repair_lang, f"{repair_lang} program")
            repair_prompt = (
                f"Your previous code produced an execution error. Fix ONLY the syntax/code error, "
                f"do not change the game logic or features. Return ONLY the corrected complete code.\n\n"
                f"ORIGINAL CODE (may be truncated):\n```{repair_fence}\n{current_response[:4000]}\n```\n\n"
                f"ERROR MESSAGE FROM SANDBOX:\n{current_error}\n\n"
                f"INSTRUCTION: Return a single, complete, self-contained, runnable {repair_kind} "
                f"that fixes the above error. No preamble, no explanation outside the code."
            )
            repair_test = dict(test)
            repair_test["lang"] = repair_lang
            repair_test["prompt"] = repair_prompt
            repair_started = time.monotonic()
            try:
                if use_proxy:
                    repair_result = await self.test_model_proxy(model, repair_test)
                else:
                    repair_result = await self.test_model_direct(model, repair_test)
            except Exception as repair_error:
                original_result["repair_attempts"] = attempt
                repair_wall_latency = time.monotonic() - repair_started
                total_repair_wall += repair_wall_latency
                total_repair_latency += repair_wall_latency
                original_result["repair_latency"] = round(total_repair_latency, 3)
                original_result["repair_wall_latency"] = round(total_repair_wall, 3)
                original_result["repair_tokens_generated"] = total_repair_tokens
                original_result["repair_metadata"] = {"error": str(repair_error)[:500], "attempt": attempt}
                try:
                    original_latency = float(original_result.get("latency") or 0.0)
                except (TypeError, ValueError):
                    original_latency = 0.0
                original_result["latency"] = round(original_latency + repair_wall_latency, 3)
                original_result["eval_duration"] = int(original_result["latency"] * 1e9)
                return False

            attempted_any = True
            original_result["repair_attempts"] = attempt
            repair_wall_latency = time.monotonic() - repair_started
            try:
                repair_latency = float(repair_result.get("latency") or repair_wall_latency)
            except (TypeError, ValueError):
                repair_latency = repair_wall_latency
            try:
                repair_tokens = int(repair_result.get("tokens_generated") or 0)
            except (TypeError, ValueError):
                repair_tokens = 0
            total_repair_latency += repair_latency
            total_repair_wall += repair_wall_latency
            total_repair_tokens += repair_tokens
            original_result["repair_latency"] = round(total_repair_latency, 3)
            original_result["repair_wall_latency"] = round(total_repair_wall, 3)
            original_result["repair_tokens_generated"] = total_repair_tokens
            repair_metadata = {
                key: repair_result.get(key)
                for key in (
                    "success",
                    "latency",
                    "tokens_generated",
                    "requested_num_predict",
                    "num_predict",
                    "finish_reason",
                    "retry_count",
                    "continuation_count",
                    "response_chars",
                    "thinking_chars",
                    "think",
                    "reasoning_budget",
                    "error",
                )
                if key in repair_result
            }
            repair_metadata["attempt"] = attempt
            original_result["repair_metadata"] = repair_metadata
            if repair_metadata.get("error") is not None:
                repair_metadata["error"] = str(repair_metadata["error"])[:500]

            try:
                original_tokens = int(original_result.get("tokens_generated") or 0)
            except (TypeError, ValueError):
                original_tokens = 0
            # Only add this attempt's tokens; avoid double-counting across loop by tracking baseline.
            if attempt == 1:
                original_result["_repair_tokens_baseline"] = original_tokens
            baseline = int(original_result.get("_repair_tokens_baseline", original_tokens) or 0)
            original_result["tokens_generated"] = baseline + total_repair_tokens
            try:
                original_latency = float(original_result.get("latency") or 0.0)
            except (TypeError, ValueError):
                original_latency = 0.0
            if attempt == 1:
                original_result["_repair_latency_baseline"] = original_latency
            latency_baseline = float(original_result.get("_repair_latency_baseline", original_latency) or 0.0)
            original_result["latency"] = round(latency_baseline + total_repair_latency, 3)
            original_result["eval_duration"] = int(original_result["latency"] * 1e9)

            repaired_resp = repair_result.get("response", "") or ""
            original_result["repaired_response"] = repaired_resp
            if not repaired_resp:
                original_result["repair_failed_note"] = "Repair produced empty response"
                original_result["repaired"] = False
                continue

            lang = repair_test.get("lang") or repair_test.get("language") or self._fence_lang(repaired_resp) or self._infer_lang(repaired_resp)
            is_ui = (test.get("type") == "ui") or test.get("framework") == "lvgl" or any(
                k in repaired_resp.lower()
                for k in (
                    "import pygame", "import tkinter", "from tkinter",
                    "pygame.opengl", "from pygame.locals import opengl",
                )
            )
            try:
                repaired_functional_pass = self._verify_functional_response(test, repaired_resp)
            except Exception:
                repaired_functional_pass = False
            original_result["repaired_functional_pass"] = repaired_functional_pass
            try:
                gr = grade_code(
                    repaired_resp, lang, None, ui=is_ui,
                    framework=test.get("framework"),
                    test_id=test.get("id"),
                )
                original_result["repaired_code_ran"] = gr.get("ran")
                original_result["repaired_code_score"] = gr.get("score")
                original_result["repaired_code_error"] = gr.get("error", "")
                repaired_lint_passed = gr.get("lint_passed", gr.get("ran") is not False)
                original_result["repaired_lint_passed"] = repaired_lint_passed
                if gr.get("static_issues"):
                    original_result["repaired_static_issues"] = gr.get("static_issues")
                if gr.get("gameplay_crash"):
                    original_result["repaired_gameplay_crash"] = True
                if gr.get("js_errors"):
                    original_result["repaired_js_errors"] = gr.get("js_errors")
                if gr.get("ran") is True:
                    original_result["code_ran"] = True
                    original_result["lint_passed"] = repaired_lint_passed
                    original_result["functional_pass"] = bool(repaired_functional_pass)
                    original_result["success"] = bool(repaired_functional_pass)
                    original_result["code_score"] = gr.get("score", 60)
                    original_result["code_error"] = ""
                    original_result["response"] = repaired_resp
                    original_result["response_chars"] = len(repaired_resp)
                    original_result["thinking_chars"] = len(repair_result.get("thinking") or "")
                    original_result["error"] = "" if repaired_functional_pass else "Failed correctness verification check"
                    original_result["repaired"] = True
                    original_result["repair_annotation"] = (
                        "Post-generation repair applied: code needed fixing ("
                        f"original error: {error_message})"
                    )
                    original_result["repair_points_deducted"] = 25
                    original_result["repair_applied_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
                    original_result.pop("_repair_tokens_baseline", None)
                    original_result.pop("_repair_latency_baseline", None)
                    return True
                else:
                    original_result["functional_pass"] = False
                    original_result["success"] = False
                    original_result["repaired"] = False
                    original_result["repair_failed_note"] = (
                        f"Repair attempted but code still failed: {gr.get('error', '')}"
                    )
                    current_response = repaired_resp
                    current_error = str(gr.get("error", "") or "runtime error")
                    continue
            except Exception as repair_e:
                original_result["repair_failed_note"] = f"Repair attempt raised exception: {repair_e}"
                original_result["repaired"] = False
                continue

        original_result.pop("_repair_tokens_baseline", None)
        original_result.pop("_repair_latency_baseline", None)
        # If we attempted repairs but never succeeded, enforce functional_pass False
        if (
            attempted_any
            and original_result.get("repaired") is not True
            and (original_result.get("code_ran") is False or original_result.get("code_score") == 0)
        ):
            original_result["functional_pass"] = False
            original_result["success"] = False
        return attempted_any

    def _normalize_code_result(self, result: dict) -> None:
        response = result.get("response") or ""
        if not response:
            result["success"] = False
            result.setdefault("error", "Empty response")
            result["failure_kind"] = "empty_response"
            return
        ran_false = result.get("code_ran") is False
        score_zero = result.get("code_score") == 0
        repair_failed = result.get("repaired") is False and ("repair_failed_note" in result or "repaired_code_error" in result)
        if ran_false or (score_zero and ran_false) or (repair_failed and ran_false):
            result["functional_pass"] = False
        if result.get("code_ran") is False:
            result["success"] = False
            result["functional_pass"] = False
            code_error = str(result.get("code_error") or "").strip()
            if code_error:
                result["error"] = code_error
            elif not result.get("error"):
                result["error"] = "Code execution failed"
            diagnostic_error = f"{code_error} {result.get('error') or ''}".lower()
            if any(token in diagnostic_error for token in ("syntax", "lint", "truncated", "unexpected eof")):
                result["failure_kind"] = "syntax_failure"
            elif any(token in diagnostic_error for token in ("screenshot", "render", "blank", "crashed", "static check")):
                result["failure_kind"] = "ui_render_failure"
            else:
                result["failure_kind"] = "execution_failure"
        elif result.get("functional_pass") is False:
            result["success"] = False
            result.setdefault("error", "Failed correctness verification check")
            result["failure_kind"] = "functional_failure"
        else:
            if score_zero and result.get("code_ran") is not None:
                result["functional_pass"] = False
                result["success"] = False
                result.setdefault("error", "Code execution failed")
                result["failure_kind"] = "execution_failure"
            else:
                result.pop("failure_kind", None)
        if result.get("code_ran") is False or (result.get("code_score") == 0 and result.get("code_ran") is not None):
            result["functional_pass"] = False
            result["success"] = False

    def _evaluate_rubric(self, test: dict, response: str, code: str = "") -> dict:
        """Score a response against the benchmark's rubric criteria.

        Criteria come from the test's ``rubric`` list in benchmark_tests.json
        (per-test additions, e.g. "game must persist a top-5 high-score table")
        layered on top of the always-applied ``_DEFAULT_CODE_RUBRIC`` for code/UI
        tests. Each criterion checks the response (and/or the extracted code) for
        a required substring (``match: any``), for every required substring
        (``match: all``), for the ABSENCE of a forbidden substring
        (``match: absent``), or for a truncated tail (``match: absent_trailing``).

        Returns ``{score, fraction, total_points, earned_points, criteria: [...]}``
        where each criterion carries ``label``, ``passed``, ``points`` so the
        dashboard can show exactly which requested features a model delivered or
        missed.
        """
        criteria = list(self._DEFAULT_CODE_RUBRIC)
        for extra in test.get("rubric") or []:
            if isinstance(extra, dict) and extra.get("label"):
                criteria.append(extra)

        haystack = f"{response}\n{code}" if code else response
        low = haystack.lower()
        total_points = 0
        earned_points = 0
        results: list[dict] = []
        for crit in criteria:
            points = int(crit.get("points") or 1)
            checks = crit.get("check") or []
            if isinstance(checks, str):
                checks = [checks]
            match = (crit.get("match") or "any").lower()
            if match == "absent_stubs":
                passed = not self._has_stub_text(haystack)
            elif match == "entry_point":
                passed = self._has_entry_point(code or response, checks)
            elif match == "absent":
                passed = not any(c.lower() in low for c in checks)
            elif match == "absent_trailing":
                passed = not self._has_truncated_tail(response)
            elif match == "all":
                passed = all(c.lower() in low for c in checks)
            else:  # any
                passed = any(c.lower() in low for c in checks)
            total_points += points
            if passed:
                earned_points += points
            results.append(
                {
                    "label": crit.get("label") or "Untitled criterion",
                    "passed": bool(passed),
                    "points": points,
                    "checks": [str(c) for c in checks],
                }
            )
        fraction = (earned_points / total_points) if total_points else 1.0
        return {
            "score": round(100 * fraction),
            "fraction": fraction,
            "total_points": total_points,
            "earned_points": earned_points,
            "criteria": results,
        }

    class ResourceSampler:
        """Context manager to sample peak CPU, RAM, and VRAM utilization during a query."""

        def __init__(self, container_name: str = "llama-server"):
            self.container_name = container_name
            self.peak_ram_pct = 0.0
            self.peak_vram_mb = 0
            self.vram_total_mb = 0
            self.active = False

        async def _sample_loop(self):
            while self.active:
                ram = psutil.virtual_memory().percent
                if ram > self.peak_ram_pct:
                    self.peak_ram_pct = ram

                try:
                    proc = await asyncio.create_subprocess_exec(
                        "docker",
                        "exec",
                        self.container_name,
                        "nvidia-smi",
                        "--query-gpu=memory.total,memory.used",
                        "--format=csv,noheader,nounits",
                        stdout=asyncio.subprocess.PIPE,
                        stderr=asyncio.subprocess.PIPE,
                    )
                    stdout, _ = await proc.communicate()
                    if proc.returncode == 0:
                        lines = stdout.decode().strip().split("\n")
                        if lines:
                            total, used = [int(x.strip()) for x in lines[0].split(",")]
                            self.vram_total_mb = total
                            if used > self.peak_vram_mb:
                                self.peak_vram_mb = used
                except Exception:
                    try:
                        proc = await asyncio.create_subprocess_exec(
                            "nvidia-smi",
                            "--query-gpu=memory.total,memory.used",
                            "--format=csv,noheader,nounits",
                            stdout=asyncio.subprocess.PIPE,
                            stderr=asyncio.subprocess.PIPE,
                        )
                        stdout, _ = await proc.communicate()
                        if proc.returncode == 0:
                            lines = stdout.decode().strip().split("\n")
                            if lines:
                                total, used = [int(x.strip()) for x in lines[0].split(",")]
                                self.vram_total_mb = total
                                if used > self.peak_vram_mb:
                                    self.peak_vram_mb = used
                    except Exception:
                        pass
                await asyncio.sleep(0.2)

        def start(self):
            self.active = True
            self.loop_task = asyncio.create_task(self._sample_loop())

        async def stop(self):
            self.active = False
            if hasattr(self, "loop_task"):
                await self.loop_task

    async def test_model_proxy(self, model: str, test: dict, sampler: ResourceSampler | None = None) -> dict:
        """Test a model against a proxy endpoint or online provider."""
        images = _test_images(test)
        if images and online_model_provider.is_online_model(model):
            return _skipped_result(test, "image input is not wired for online providers")
        if online_model_provider.is_online_model(model):
            try:
                self._pace_online_request(model)
                if sampler:
                    sampler.start()
                code_ui = self._is_code_or_ui_test(test)
                requested_num_predict = self._online_num_predict(test, model)
                res = await online_model_provider.query_online_model(
                    model_identifier=model,
                    prompt=test["prompt"],
                    max_tokens=requested_num_predict,
                    reasoning_estimate=_test_reasoning_estimate(test),
                    reasoning_budget=_test_reasoning_budget(test, model) or 0,
                    benchmark_mode="code" if code_ui else "general",
                    thinking_override=False if code_ui else None,
                    allow_continuation=not code_ui,
                    max_retries=1 if code_ui else 4,
                )
                if sampler:
                    await sampler.stop()
            except Exception as e:
                if sampler:
                    await sampler.stop()
                return {
                    "proxy": "online",
                    "success": False,
                    "prompt": test["prompt"],
                    "latency": 0.0,
                    "response": None,
                    "tokens_generated": 0,
                    "eval_duration": 0,
                    "prompt_eval_duration": 0,
                    "error": f"online provider error: {e}",
                }
            latency = res.get("latency", 0.0)
            resp_raw = res.get("response") or ""
            response_text, thinking = self.strip_thinking(resp_raw)
            if thinking:
                resp_raw = response_text
            return {
                "proxy": "online",
                "success": res.get("success", False),
                "prompt": test["prompt"],
                "latency": round(latency, 3),
                "response": resp_raw,
                "thinking": thinking or res.get("thinking"),
                "think": res.get("reasoning_enabled"),
                "reasoning_budget": res.get("reasoning_budget"),
                "requested_num_predict": requested_num_predict,
                "num_predict": res.get("effective_max_tokens", requested_num_predict),
                "finish_reason": res.get("finish_reason"),
                "continuation_count": res.get("continuation_count", 0),
                "retry_count": res.get("retry_count", 0),
                "response_chars": len(resp_raw),
                "thinking_chars": len(thinking or res.get("thinking") or ""),
                "tokens_generated": res.get("tokens_generated", 0),
                "eval_duration": int(latency * 1e9),
                "prompt_eval_duration": 0,
                "error": res.get("error"),
                "retry_after": res.get("retry_after"),
            }

        last_error: Exception | None = None
        try:
            think_on = _test_thinking(test, model)
            reasoning_budget = _test_reasoning_budget(test, model)
            num_predict = await self._effective_num_predict(model, test["prompt"], _test_num_predict(test, model))
        except RuntimeError as e:
            return {
                "proxy": "context-guard",
                "success": False,
                "prompt": test["prompt"],
                "latency": 0,
                "response": None,
                "tokens_generated": 0,
                "error": str(e),
            }
        if num_predict <= 0:
            return {
                "proxy": "context-guard",
                "success": False,
                "prompt": test["prompt"],
                "latency": 0,
                "response": None,
                "tokens_generated": 0,
                "error": (
                    "Context window exhausted before generation. Reduce the prompt size or "
                    "increase the backend ctx-size."
                ),
            }
        user_message: dict = {"role": "user", "content": test["prompt"]}
        if images:
            user_message["images"] = images
        for proxy_url in self.PROXY_SERVER_URLS:
            try:
                start_t = time.time()
                async with httpx.AsyncClient(timeout=_STREAM_TIMEOUT) as client:
                    if sampler:
                        sampler.start()
                    payload = {
                        "model": model,
                        "messages": [user_message],
                        "stream": True,
                        "think": think_on,
                        "options": {
                            "num_predict": num_predict,
                            "temperature": _model_temperature(model),
                            **_model_sampling_options(model),
                        },
                    }
                    if reasoning_budget is not None:
                        payload["reasoning_budget"] = reasoning_budget
                    headers = self._proxy_headers({"X-Request-Source": "shared-llm/benchmark"})
                    async with client.stream(
                        "POST", f"{proxy_url}/api/chat", json=payload, headers=headers
                    ) as response:
                        if response.status_code != 200:
                            body = (await response.aread()).decode("utf-8", "replace")
                            if sampler:
                                await sampler.stop()
                            if images and _NO_VISION_RE.search(body):
                                return _skipped_result(test, "model has no vision support (no mmproj)")
                            return {
                                "proxy": proxy_url,
                                "success": False,
                                "prompt": test["prompt"],
                                "latency": 0,
                                "response": None,
                                "tokens_generated": 0,
                                "error": f"HTTP {response.status_code}: {body}",
                            }
                        data = await _read_chat_stream(response)
                    elapsed = time.time() - start_t
                    if sampler:
                        await sampler.stop()

                    eval_ns = data["eval_duration"]
                    prompt_ns = data["prompt_eval_duration"]
                    eval_count = data["eval_count"]
                    response_text, thinking = self.strip_thinking(data["content"])
                    # Reasoning models emit the thinking phase as separate streamed
                    # message.thinking chunks when --reasoning-format deepseek is in
                    # effect, so capture those too (they are already separate from
                    # the code we score).
                    if not thinking and data.get("thinking"):
                        thinking = data["thinking"]

                    # Guard: empty generation - server returned 200 but produced nothing.
                    # Skip the nudge retry (it would hang) and fail immediately.
                    if not response_text and eval_count == 0:
                        return {
                            "proxy": proxy_url,
                            "success": False,
                            "prompt": test["prompt"],
                            "latency": round(elapsed, 3),
                            "response": None,
                            "tokens_generated": 0,
                            "error": "Empty generation (eval_count=0, no content returned)",
                        }

                    # If we exhausted the token cap, inject nudge and ask for an answer. A
                    # thinking model gets a larger second cap, so the phase that exists to
                    # produce an answer is not spent reasoning again.
                    truncated = False
                    if eval_count >= num_predict:
                        # Until the answer phase says otherwise this run was cut off.
                        truncated = True
                        try:
                            nudge = (
                                "[System: You are halfway through your token budget. "
                                "Please come up with an answer quickly.]"
                            )
                            phase2_cap = max(
                                1,
                                await self._phase2_cap(model, test["prompt"], response_text, nudge, num_predict, think_on),
                            )
                            payload2 = {
                                "model": model,
                                "messages": [
                                    user_message,
                                    {"role": "assistant", "content": response_text},
                                    {"role": "user", "content": nudge},
                                ],
                                "stream": True,
                                "think": think_on,
                                "options": {
                                    "num_predict": phase2_cap,
                                    "temperature": _model_temperature(model),
                                    **_model_sampling_options(model),
                                },
                            }
                            if reasoning_budget is not None:
                                payload2["reasoning_budget"] = reasoning_budget
                            start_t2 = time.time()
                            async with client.stream(
                                "POST", f"{proxy_url}/api/chat", json=payload2, headers=headers
                            ) as response2:
                                if response2.status_code == 200:
                                    data2 = await _read_chat_stream(response2)
                                    response_text2, thinking2 = self.strip_thinking(data2["content"])
                                    response_text = response_text + "\n" + response_text2
                                    if thinking2:
                                        thinking = (thinking + "\n\n" + thinking2) if thinking else thinking2
                                    elif data2.get("thinking"):
                                        thinking = data2["thinking"]
                                    eval_count += data2["eval_count"]
                                    eval_ns += data2["eval_duration"]
                                    prompt_ns += data2["prompt_eval_duration"]
                                    truncated = data2["eval_count"] >= phase2_cap
                            elapsed += time.time() - start_t2
                        except Exception as e2:
                            print(f"Phase 2 proxy query error: {e2}")

                    latency = (eval_ns + prompt_ns) / 1e9 if (eval_ns or prompt_ns) else elapsed
                    return {
                        "proxy": proxy_url,
                        "success": True,
                        "prompt": test["prompt"],
                        "latency": round(latency, 3),
                        "response": response_text,
                        "thinking": thinking,
                        "think": think_on,
                        "reasoning_budget": reasoning_budget,
                        "num_predict": num_predict,
                        "truncated": truncated,
                        "tokens_generated": eval_count,
                        "eval_duration": eval_ns,
                        "prompt_eval_duration": prompt_ns,
                        "error": None,
                    }
            except (httpx.RemoteProtocolError, httpx.ReadError) as e:
                # Server crashed or dropped the connection - fail immediately
                # instead of waiting out the full read timeout.
                if sampler:
                    await sampler.stop()
                last_error = e
                continue
            except Exception as e:
                if sampler:
                    await sampler.stop()
                last_error = e
                continue
        error_msg = ""
        if last_error:
            if isinstance(last_error, (httpx.TimeoutException, asyncio.TimeoutError)):
                error_msg = f"Request timed out: {type(last_error).__name__}"
            else:
                error_msg = (
                    f"{type(last_error).__name__}: {last_error!s}" if str(last_error) else type(last_error).__name__
                )
        else:
            error_msg = "Unknown error"

        return {
            "proxy": "all_failed",
            "success": False,
            "prompt": test["prompt"],
            "latency": 0,
            "response": None,
            "tokens_generated": 0,
            "error": error_msg,
        }

    # ------------------------------------------------------------------ #
    # Tool / media-service benchmarks                                     #
    # ------------------------------------------------------------------ #

    AUDIO_SERVER_URL: ClassVar[str] = os.getenv("AUDIO_SERVER_URL", "http://localhost:8082")

    def _service_urls(self) -> tuple[str, str]:
        """Resolve (proxy_url, audio_url) honoring container/host environments."""
        proxy = os.getenv("PROXY_SERVER_URLS", "http://localhost:11434,http://alpaca-proxy:11434")
        proxy_url = proxy.split(",")[0].strip()
        return proxy_url, self.AUDIO_SERVER_URL

    async def _tool_image(self, test: dict) -> dict:
        """Generate an image through the alpaca proxy and grade the result.

        Graded dimensions: request success, PNG decodes, exact requested size,
        non-blank pixel variance, and wall-clock time within the test budget.
        """
        import base64 as b64mod

        import httpx

        params = test.get("params") or {}
        prompt = params.get("prompt") or test.get("prompt") or ""
        size = str(params.get("size", "512x512"))
        payload = {
            "model": params.get("model", ""),
            "prompt": prompt,
            "n": 1,
            "size": size,
            "steps": int(params.get("steps", 20)),
            "response_format": "b64_json",
        }
        if params.get("seed") is not None:
            payload["seed"] = int(params["seed"])
        if params.get("cfg_scale") is not None:
            payload["cfg_scale"] = float(params["cfg_scale"])

        proxy_url, _ = self._service_urls()
        t0 = time.perf_counter()
        meta: dict = {"size": size, "steps": payload["steps"], "prompt": prompt[:120]}
        criteria: list[dict] = []

        try:
            async with httpx.AsyncClient(timeout=600.0) as client:
                resp = await client.post(f"{proxy_url}/v1/images/generations", json=payload)
        except Exception as e:
            return {
                "success": False,
                "score": 0,
                "tool_score": 0,
                "error": f"image service unreachable: {e}",
                "meta": meta,
                "criteria": [{"name": "service_reachable", "pass": False}],
                "tokens_generated": None,
            }
        elapsed = time.perf_counter() - t0
        meta["elapsed_s"] = round(elapsed, 1)
        reachable = resp.status_code == 200
        criteria.append({"name": "service_reachable", "pass": reachable})
        if not reachable:
            detail = ""
            try:
                detail = str(resp.json())[:200]
            except Exception:
                detail = resp.text[:200]
            meta["http_status"] = resp.status_code
            return {
                "success": False,
                "score": 0,
                "tool_score": 0,
                "error": f"image generation failed HTTP {resp.status_code}: {detail}",
                "meta": meta,
                "criteria": criteria,
                "tokens_generated": None,
            }

        data = (resp.json() or {}).get("data") or []
        b64img = (data[0] or {}).get("b64_json") if data else None
        got_image = bool(b64img)
        criteria.append({"name": "image_returned", "pass": got_image})

        dims_ok = variance_ok = False
        w_px = h_px = 0
        if got_image:
            try:
                import io as _io

                from PIL import Image, ImageStat

                img = Image.open(_io.BytesIO(b64mod.b64decode(b64img or "")))
                w_px, h_px = img.size
                want_w, want_h = (int(x) for x in size.lower().split("x"))
                dims_ok = (w_px, h_px) == (want_w, want_h)
                stat = ImageStat.Stat(img.convert("L"))
                stddev = float(stat.stddev[0])
                meta["stddev"] = round(stddev, 2)
                variance_ok = stddev > 8.0  # a flat/blank render has ~0 variance
            except Exception as e:
                meta["decode_error"] = str(e)[:150]
        criteria.append({"name": f"dims_match_{w_px}x{h_px}", "pass": dims_ok})
        criteria.append({"name": "non_blank_render", "pass": variance_ok})

        budget = float(test.get("time_budget_s", 300))
        speed_ok = elapsed <= budget
        criteria.append({"name": f"time_within_{budget:g}s", "pass": speed_ok})

        score = round(100 * sum(1 for c in criteria if c["pass"]) / len(criteria))
        errors = [c["name"] for c in criteria if not c["pass"]]
        return {
            "success": got_image and dims_ok and variance_ok,
            "score": score,
            "tool_score": score,
            "response": f"[image {w_px}x{h_px} in {elapsed:.1f}s via sd-server]",
            "error": "" if not errors else f"failed: {', '.join(errors)}",
            "meta": meta,
            "criteria": criteria,
            "tokens_generated": None,
            "artifact_b64": b64img,
            "artifact_mime": "image/png" if b64img else None,
        }

    @staticmethod
    def _wav_stats(raw: bytes) -> dict:
        """Parse WAV bytes with the stdlib and compute duration/RMS/zcr stats."""
        import array
        import io as _io

        out: dict = {}
        try:
            with wave.open(_io.BytesIO(raw), "rb") as wf:
                sr = wf.getframerate()
                n_frames = wf.getnframes()
                width = wf.getsampwidth()
                out["sample_rate"] = sr
                out["duration_s"] = round(n_frames / float(sr or 1), 2)
                frames = wf.readframes(n_frames)
        except Exception as e:
            out["error"] = f"invalid wav: {e}"
            return out
        if width == 2:
            samples = array.array("h")
            samples.frombytes(frames[: (len(frames) // 2) * 2])
            if samples:
                acc = 0
                for s in samples:
                    acc += int(s) * int(s)
                rms = (acc / len(samples)) ** 0.5 / 32768.0
                out["rms"] = round(rms, 5)
                crossings = sum(1 for i in range(1, len(samples)) if (samples[i - 1] < 0) != (samples[i] < 0))
                out["zcr"] = round(crossings / float(len(samples)), 4)
        return out

    async def _tool_tts(self, test: dict) -> dict:
        """Synthesize speech through audio-server and grade the WAV output."""
        import base64 as b64mod

        import httpx

        params = test.get("params") or {}
        text = params.get("text") or test.get("prompt") or ""
        body = {
            "text": text,
            "voice": params.get("voice", "af_heart"),
            "speed": float(params.get("speed", 1.0)),
        }
        _, audio_url = self._service_urls()
        t0 = time.perf_counter()
        meta: dict = {"voice": body["voice"], "chars": len(text)}
        criteria: list[dict] = []
        try:
            async with httpx.AsyncClient(timeout=600.0) as client:
                resp = await client.post(f"{audio_url}/api/tts", json=body)
        except Exception as e:
            return {
                "success": False,
                "score": 0,
                "tool_score": 0,
                "error": f"audio service unreachable: {e}",
                "meta": meta,
                "criteria": [{"name": "service_reachable", "pass": False}],
                "tokens_generated": None,
            }
        elapsed = time.perf_counter() - t0
        meta["elapsed_s"] = round(elapsed, 1)

        ok = resp.status_code == 200 and not (resp.json() or {}).get("error")
        criteria.append({"name": "service_reachable", "pass": ok})
        if not ok:
            try:
                detail = str(resp.json())[:200]
            except Exception:
                detail = resp.text[:200]
            return {
                "success": False,
                "score": 0,
                "tool_score": 0,
                "error": f"TTS failed HTTP {resp.status_code}: {detail}",
                "meta": meta,
                "criteria": criteria,
                "tokens_generated": None,
            }

        data = resp.json() or {}
        raw = b64mod.b64decode(data.get("audio_b64") or "")
        stats = self._wav_stats(raw)
        meta.update({k: v for k, v in stats.items() if k != "error"})
        duration = float(stats.get("duration_s", 0))
        expected_lo, expected_hi = float(params.get("min_duration_s", 1.0)), float(params.get("max_duration_s", 600))
        dur_ok = expected_lo <= duration <= expected_hi
        criteria.append({"name": f"duration_{duration}s_in_range", "pass": dur_ok})

        rms = float(stats.get("rms", 0))
        audible = rms >= float(params.get("min_rms", 0.01))
        criteria.append({"name": f"audible_rms_{rms}", "pass": audible})

        rtf = float((data.get("meta") or {}).get("rtf", 99))
        fast_ok = rtf <= float(params.get("max_rtf", 3.0))
        criteria.append({"name": f"rtf_{rtf}_within_budget", "pass": fast_ok})

        score = round(100 * sum(1 for c in criteria if c["pass"]) / len(criteria))
        errors = [c["name"] for c in criteria if not c["pass"]]
        return {
            "success": ok and dur_ok and audible,
            "score": score,
            "tool_score": score,
            "response": f"[speech {duration}s voice={body['voice']} rtf={rtf}]",
            "error": "" if not errors else f"failed: {', '.join(errors)}",
            "meta": meta,
            "criteria": criteria,
            "tokens_generated": None,
            "artifact_b64": data.get("audio_b64"),
            "artifact_mime": "audio/wav",
        }

    async def _tool_music(self, test: dict) -> dict:
        """Generate a music clip through audio-server and grade it."""
        import base64 as b64mod

        import httpx

        params = test.get("params") or {}
        prompt = params.get("prompt") or test.get("prompt") or ""
        requested = float(params.get("duration_s", 10))
        body: dict = {
            "prompt": prompt,
            "duration_s": requested,
        }
        if params.get("temperature") is not None:
            body["temperature"] = float(params["temperature"])
        if params.get("guidance_scale") is not None:
            body["guidance_scale"] = float(params["guidance_scale"])
        if params.get("seed") is not None:
            body["seed"] = int(params["seed"])

        _, audio_url = self._service_urls()
        t0 = time.perf_counter()
        meta: dict = {"requested_duration_s": requested, "prompt": prompt[:120]}
        criteria: list[dict] = []
        try:
            async with httpx.AsyncClient(timeout=900.0) as client:
                resp = await client.post(f"{audio_url}/api/music", json=body)
        except Exception as e:
            return {
                "success": False,
                "score": 0,
                "tool_score": 0,
                "error": f"audio service unreachable: {e}",
                "meta": meta,
                "criteria": [{"name": "service_reachable", "pass": False}],
                "tokens_generated": None,
            }
        elapsed = time.perf_counter() - t0
        meta["elapsed_s"] = round(elapsed, 1)

        ok = resp.status_code == 200 and not (resp.json() or {}).get("error")
        criteria.append({"name": "service_reachable", "pass": ok})
        if not ok:
            try:
                detail = str(resp.json())[:200]
            except Exception:
                detail = resp.text[:200]
            return {
                "success": False,
                "score": 0,
                "tool_score": 0,
                "error": f"music generation failed HTTP {resp.status_code}: {detail}",
                "meta": meta,
                "criteria": criteria,
                "tokens_generated": None,
            }

        data = resp.json() or {}
        raw = b64mod.b64decode(data.get("audio_b64") or "")
        stats = self._wav_stats(raw)
        meta.update({k: v for k, v in stats.items() if k != "error"})
        duration = float(stats.get("duration_s", 0))

        tol = float(params.get("duration_tolerance", 0.25))
        dur_ok = abs(duration - requested) <= max(requested * tol, 1.0)
        criteria.append({"name": f"duration_{duration}s_within_{int(tol * 100)}pct", "pass": dur_ok})

        rms = float(stats.get("rms", 0))
        audible = rms >= float(params.get("min_rms", 0.005))
        criteria.append({"name": f"audible_rms_{rms}", "pass": audible})

        zcr = float(stats.get("zcr", 0))
        # A dead-flat or pure-DC render has ~0 crossing rate; real music sits well above.
        spectral_ok = float(params.get("min_zcr", 0.005)) <= zcr <= 0.45
        criteria.append({"name": f"spectral_variety_zcr_{zcr}", "pass": spectral_ok})

        score = round(100 * sum(1 for c in criteria if c["pass"]) / len(criteria))
        errors = [c["name"] for c in criteria if not c["pass"]]
        return {
            "success": ok and dur_ok and audible and spectral_ok,
            "score": score,
            "tool_score": score,
            "response": f"[music {duration}s (wanted {requested:g}s) in {elapsed:.1f}s]",
            "error": "" if not errors else f"failed: {', '.join(errors)}",
            "meta": meta,
            "criteria": criteria,
            "tokens_generated": None,
            "artifact_b64": data.get("audio_b64"),
            "artifact_mime": "audio/wav",
        }

    async def _composite_llm_html(self, model: str, spec_prompt: str) -> tuple[str | None, str]:
        """Ask an LLM for the composite game artifact; returns (html, error)."""
        use_proxy = not online_model_provider.is_online_model(model)
        res = (
            await self.test_model_proxy(
                model, {"id": "composite_stage", "reasoning_budget": 2048, "prompt": spec_prompt}
            )
            if use_proxy
            else await self.test_model_direct(
                model, {"id": "composite_stage", "reasoning_budget": 2048, "prompt": spec_prompt}
            )
        )
        html = extract_clean_code(res.get("response") or "", "web") or (res.get("response") or "")
        if "<html" not in html.lower() and "<canvas" not in html.lower():
            return None, f"LLM produced no usable HTML ({(res.get('error') or 'empty response')[:120]})"
        return html, ""

    async def test_tool_service(self, model: str, test: dict) -> dict:
        """Dispatch tool-type benchmarks to their backing services.

        ``model`` is a pseudo-model like ``tool:image``/``tool:tts``/``tool:music``
        for pure service tests; composite tests run on a REAL chat model and use
        that LLM to author the game while image/music services supply assets.
        """
        ttype = test.get("type")
        if ttype == "image":
            return await self._tool_image(test)
        if ttype == "tts":
            return await self._tool_tts(test)
        if ttype == "music":
            return await self._tool_music(test)
        if ttype == "composite":
            return await self._run_composite_game(model, test)
        return {"success": False, "score": 0, "tool_score": 0, "error": f"unknown tool type {ttype}"}

    async def _run_composite_game(self, model: str, test: dict) -> dict:
        """Advanced game benchmark using every tool at once.

        Stage 1: the selected chat LLM authors a complete HTML5 game whose code
        references __SPRITE__ and __BGM__ placeholders.
        Stage 2: sd-server renders the sprite sheet from the test's image prompt.
        Stage 3: audio-server composes the background loop.
        Stage 4: the assembled single-file game is executed headless; a rendered,
        non-blank frame plus present <audio> element proves integration.
        """
        params = test.get("params") or {}
        sprite_prompt = params.get("sprite_prompt", "pixel art game hero sprite sheet, transparent background")
        bgm_prompt = params.get("bgm_prompt", "chiptune adventure loop, upbeat, 10 seconds")

        llm_error = ""
        html = None
        if online_model_provider.is_online_model(model) or not model.startswith("tool:"):
            html, llm_error = await self._composite_llm_html(model, test.get("prompt", ""))
        else:
            llm_error = "composite tests require a real chat model"

        image_res = await self._tool_image(
            {
                "params": {
                    "prompt": sprite_prompt,
                    "size": params.get("sprite_size", "512x512"),
                    "steps": int(params.get("sprite_steps", 20)),
                },
                "time_budget_s": 300,
            }
        )
        music_res = await self._tool_music(
            {
                "params": {
                    "prompt": bgm_prompt,
                    "duration_s": float(params.get("bgm_duration_s", 10)),
                },
            }
        )

        criteria: list[dict] = [
            {"name": "llm_game_authored", "pass": bool(html)},
            {"name": "sprite_generated", "pass": bool(image_res.get("artifact_b64"))},
            {"name": "bgm_generated", "pass": bool(music_res.get("artifact_b64"))},
        ]

        game_ran = None
        screenshot = None
        artifact_path = None
        artifact_error = None
        if html and image_res.get("artifact_b64") and music_res.get("artifact_b64"):
            final_html = html.replace("__SPRITE__", f"data:image/png;base64,{image_res['artifact_b64']}")
            final_html = final_html.replace("__BGM__", f"data:audio/wav;base64,{music_res['artifact_b64']}")
            # Persist the assembled game so it is a real deliverable rather than a
            # screenshot. arcade_publish.find_artifact_file globs exactly this
            # "<sanitized model>__<test id>.html" name, so a composite result
            # becomes playable in the arcade with no publisher change at all.
            # The write is best-effort: a disk error is not the model's fault, so
            # it is recorded in meta instead of failing a criterion.
            try:
                sv = self._sanitize_model_filename(model)
                self.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
                out = self.ARTIFACTS_DIR / f"{sv}__{test.get('id') or 'composite_game'}.html"
                out.write_text(final_html, encoding="utf-8")
                artifact_path = out.name
            except Exception as e:  # pragma: no cover - filesystem dependent
                artifact_error = f"could not save composite game artifact: {e}"
            fenced = f"```html\n{final_html}\n```"
            try:
                gr = grade_code(fenced, "web", None, timeout=60, ui=True)
                game_ran = gr.get("ran")
                screenshot = gr.get("screenshot")
                ran_ok = game_ran is True
            except Exception as e:  # pragma: no cover - runtime dependent
                ran_ok = False
                # Keep the reason: without it a sandbox-level crash looks
                # identical to a blank page in the saved result.
                gr = {"output": "", "error": f"headless run failed: {e}"}
            criteria.append({"name": "game_runs_headless", "pass": bool(ran_ok)})
        else:
            criteria.append({"name": "game_runs_headless", "pass": False})
            gr = {"output": "", "error": "assets missing"}

        score = round(100 * sum(1 for c in criteria if c["pass"]) / len(criteria))
        failed = [c["name"] for c in criteria if not c["pass"]]
        error_parts = []
        if llm_error:
            error_parts.append(llm_error)
        if artifact_error:
            error_parts.append(artifact_error)
        grader_error = (gr.get("error") or "") if html and image_res.get("artifact_b64") and music_res.get("artifact_b64") else ""
        if grader_error:
            error_parts.append(grader_error[:200])
        if failed:
            error_parts.append(f"failed: {', '.join(failed)}")
        return {
            "success": all(c["pass"] for c in criteria),
            "score": score,
            "tool_score": score,
            "response": f"[composite game: llm={'ok' if html else 'FAIL'} sprite={'ok' if image_res.get('artifact_b64') else 'FAIL'} bgm={'ok' if music_res.get('artifact_b64') else 'FAIL'} headless={game_ran}]",
            "error": "; ".join(error_parts),
            "meta": {
                "image_meta": image_res.get("meta"),
                "music_meta": music_res.get("meta"),
                "game_output": (gr.get("output") or "")[:400],
                "artifact_path": artifact_path,
                "artifact_error": artifact_error,
            },
            "criteria": criteria,
            "screenshot": screenshot,
            "code_ran": game_ran,
            "tokens_generated": None if html is None else 1,
        }

    async def test_model_direct(self, model: str, test: dict, sampler: ResourceSampler | None = None) -> dict:
        """Test a model directly without proxy or via online provider."""
        if _test_images(test):
            # /completion takes a prompt string; images travel only through the
            # proxy's chat path.
            return _skipped_result(test, "image input needs the proxy path")
        if online_model_provider.is_online_model(model):
            if sampler:
                sampler.start()
            code_ui = self._is_code_or_ui_test(test)
            requested_num_predict = self._online_num_predict(test, model)
            res = await online_model_provider.query_online_model(
                model_identifier=model,
                prompt=test["prompt"],
                max_tokens=requested_num_predict,
                reasoning_estimate=_test_reasoning_estimate(test),
                reasoning_budget=_test_reasoning_budget(test, model) or 0,
                benchmark_mode="code" if code_ui else "general",
                thinking_override=False if code_ui else None,
                allow_continuation=not code_ui,
                max_retries=1 if code_ui else 4,
            )
            if sampler:
                await sampler.stop()
            latency = res.get("latency", 0.0)
            response = res.get("response") or ""
            response_text, thinking = self.strip_thinking(response)
            return {
                "ollama_url": "online",
                "success": res.get("success", False),
                "prompt": test["prompt"],
                "latency": round(latency, 3),
                "response": response_text,
                "thinking": thinking or res.get("thinking"),
                "think": res.get("reasoning_enabled"),
                "reasoning_budget": res.get("reasoning_budget"),
                "requested_num_predict": requested_num_predict,
                "num_predict": res.get("effective_max_tokens", requested_num_predict),
                "finish_reason": res.get("finish_reason"),
                "continuation_count": res.get("continuation_count", 0),
                "retry_count": res.get("retry_count", 0),
                "response_chars": len(response_text),
                "thinking_chars": len(thinking or res.get("thinking") or ""),
                "tokens_generated": res.get("tokens_generated", 0),
                "eval_duration": int(latency * 1e9),
                "prompt_eval_duration": 0,
                "error": res.get("error"),
            }

        last_error: Exception | None = None
        try:
            think_on = _test_thinking(test, model)
            reasoning_budget = _test_reasoning_budget(test, model)
            num_predict = await self._effective_num_predict(model, test["prompt"], _test_num_predict(test, model))
        except RuntimeError as e:
            return {
                "ollama_url": "context-guard",
                "success": False,
                "prompt": test["prompt"],
                "latency": 0,
                "response": None,
                "tokens_generated": 0,
                "error": str(e),
            }
        if num_predict <= 0:
            return {
                "ollama_url": "context-guard",
                "success": False,
                "prompt": test["prompt"],
                "latency": 0,
                "response": None,
                "tokens_generated": 0,
                "error": (
                    "Context window exhausted before generation. Reduce the prompt size or "
                    "increase the backend ctx-size."
                ),
            }
        for ollama_url in self.OLLAMA_SERVER_URLS:
            try:
                async with httpx.AsyncClient(timeout=_STREAM_TIMEOUT) as client:
                    start_t = time.time()
                    if sampler:
                        sampler.start()
                    payload = {
                        "model": model,
                        "prompt": test["prompt"],
                        "stream": True,
                        "think": think_on,
                        "options": {
                            "num_predict": num_predict,
                            "temperature": _model_temperature(model),
                            **_model_sampling_options(model),
                        },
                    }
                    if reasoning_budget is not None:
                        payload["reasoning_budget"] = reasoning_budget
                    async with client.stream("POST", f"{ollama_url}/api/generate", json=payload) as response:
                        if response.status_code != 200:
                            body = (await response.aread()).decode("utf-8", "replace")
                            elapsed = time.time() - start_t
                            if sampler:
                                await sampler.stop()
                            return {
                                "ollama_url": ollama_url,
                                "success": False,
                                "prompt": test["prompt"],
                                "latency": round(elapsed, 3),
                                "response": None,
                                "tokens_generated": 0,
                                "error": f"HTTP {response.status_code}: {body}",
                            }
                        data = await _read_generate_stream(response)
                    elapsed = time.time() - start_t
                    if sampler:
                        await sampler.stop()

                    eval_ns = data["eval_duration"]
                    prompt_ns = data["prompt_eval_duration"]
                    eval_count = data["eval_count"]
                    response_text, thinking = self.strip_thinking(data["content"])
                    if not thinking and data.get("thinking"):
                        thinking = data["thinking"]

                    # Guard: empty generation - server returned 200 but produced nothing.
                    # Skip the nudge retry (it would hang) and fail immediately.
                    if not response_text and eval_count == 0:
                        return {
                            "ollama_url": ollama_url,
                            "success": False,
                            "prompt": test["prompt"],
                            "latency": round(elapsed, 3),
                            "response": None,
                            "tokens_generated": 0,
                            "error": "Empty generation (eval_count=0, no content returned)",
                        }

                    # If we exhausted the token cap, inject nudge and ask for an answer. A
                    # thinking model gets a larger second cap, so the phase that exists to
                    # produce an answer is not spent reasoning again.
                    truncated = False
                    if eval_count >= num_predict:
                        # Until the answer phase says otherwise this run was cut off.
                        truncated = True
                        try:
                            nudge = (
                                "[System: You are halfway through your token budget. "
                                "Please come up with an answer quickly.]"
                            )
                            phase2_cap = max(
                                1,
                                await self._phase2_cap(model, test["prompt"], response_text, nudge, num_predict, think_on),
                            )
                            new_prompt = f"{test['prompt']}\n{response_text}\n{nudge}"
                            payload2 = {
                                "model": model,
                                "prompt": new_prompt,
                                "stream": True,
                                "think": think_on,
                                "options": {
                                    "num_predict": phase2_cap,
                                    "temperature": _model_temperature(model),
                                    **_model_sampling_options(model),
                                },
                            }
                            if reasoning_budget is not None:
                                payload2["reasoning_budget"] = reasoning_budget
                            start_t2 = time.time()
                            async with client.stream("POST", f"{ollama_url}/api/generate", json=payload2) as response2:
                                if response2.status_code == 200:
                                    data2 = await _read_generate_stream(response2)
                                    response_text2, thinking2 = self.strip_thinking(data2["content"])
                                    response_text = response_text + "\n" + response_text2
                                    if thinking2:
                                        thinking = (thinking + "\n\n" + thinking2) if thinking else thinking2
                                    elif data2.get("thinking"):
                                        thinking = data2["thinking"]
                                    eval_count += data2["eval_count"]
                                    eval_ns += data2["eval_duration"]
                                    prompt_ns += data2["prompt_eval_duration"]
                                    truncated = data2["eval_count"] >= phase2_cap
                            elapsed += time.time() - start_t2
                        except Exception as e2:
                            print(f"Phase 2 direct query error: {e2}")

                    latency = (eval_ns + prompt_ns) / 1e9 if (eval_ns or prompt_ns) else elapsed
                    return {
                        "ollama_url": ollama_url,
                        "success": True,
                        "prompt": test["prompt"],
                        "latency": round(latency, 3),
                        "response": response_text,
                        "thinking": thinking,
                        "think": think_on,
                        "reasoning_budget": reasoning_budget,
                        "num_predict": num_predict,
                        "truncated": truncated,
                        "tokens_generated": eval_count,
                        "eval_duration": eval_ns,
                        "prompt_eval_duration": prompt_ns,
                        "error": None,
                    }
            except (httpx.RemoteProtocolError, httpx.ReadError) as e:
                # Server crashed or dropped the connection - fail immediately
                # instead of waiting out the full read timeout.
                if sampler:
                    await sampler.stop()
                last_error = e
                continue
            except Exception as e:
                if sampler:
                    await sampler.stop()
                last_error = e
                continue
        error_msg = ""
        if last_error:
            if isinstance(last_error, (httpx.TimeoutException, asyncio.TimeoutError)):
                error_msg = f"Request timed out: {type(last_error).__name__}"
            else:
                error_msg = (
                    f"{type(last_error).__name__}: {last_error!s}" if str(last_error) else type(last_error).__name__
                )
        else:
            error_msg = "Unknown error"

        return {
            "ollama_url": "all_failed",
            "success": False,
            "prompt": test["prompt"],
            "latency": 0,
            "response": None,
            "tokens_generated": 0,
            "error": error_msg,
        }

    def _display_live_results(self, results: dict):
        """Display benchmark results in a formatted UI."""
        print("\n" + "=" * 80)
        print("BENCHMARK RESULTS UI")
        print("=" * 80)
        total_models = results.get("models_tested", 0)
        benchmark_time = results.get("generated_at", "Unknown")
        mode = results.get("benchmark_mode", "all")
        print("\nOverview:")
        print(f"  Models Tested: {total_models}")
        print(f"  Execution Mode: {mode}")
        print(f"  Generated At: {benchmark_time}")

        results_data = results.get("results", [])
        if not results_data:
            print("\nNo results data available.")
            return

        if mode in ("functional", "all"):
            print("\n--- Functional Correctness Results ---")
            print(f"{'Model':<30} {'Category':<20} {'Accuracy':<15}")
            print("-" * 70)
            for model_result in results_data:
                model_name = model_result.get("model", "Unknown")
                for category_key in [
                    "coding",
                    "reasoning",
                    "instruction",
                    "creative",
                    "home_automation",
                    "knowledge",
                    "mmlu_pro",
                    "gpqa_diamond",
                    "hle",
                    "math_hard",
                    "ifeval",
                ]:
                    cat_key = f"category_{category_key}"
                    if cat_key in model_result:
                        cat_stats = model_result[cat_key]
                        success_rate = cat_stats.get("tests_passed", 0) / max(cat_stats.get("tests_run", 1), 1) * 100
                        print(f"{model_name:<30} {category_key:<20} {success_rate:>6.1f}%")

        if mode in ("performance", "all"):
            print("\n--- Hardware & Performance Results ---")
            print(f"{'Model':<30} {'TPS':<12} {'TTFT (ms)':<12} {'Peak RAM %':<14} {'Peak VRAM (MB)':<14}")
            print("-" * 85)
            for model_result in results_data:
                model_name = model_result.get("model", "Unknown")
                perf = model_result.get("performance_metrics", {})
                if perf:
                    print(
                        f"{model_name:<30} {perf.get('avg_tps', 0.0):>6.1f} {perf.get('avg_ttft_ms', 0.0):>10.1f} {perf.get('peak_ram_pct', 0.0):>12.1f}% {perf.get('peak_vram_mb', 0):>12}"
                    )

        print("\n" + "=" * 80)

    async def benchmark_model_functional(
        self,
        model: str,
        use_proxy: bool,
        progress_callback=None,
        cancel_event=None,
        completed_container=None,
        total_tests=None,
        test_ids: list[str] | None = None,
        prior_results: dict[str, dict] | None = None,
        mode: str = "functional",
        generated_at: str | None = None,
        resume: bool = False,
        groups: list[str] | None = None,
        tiers: list[str] | None = None,
        run_id: str | None = None,
        provenance: dict[str, Any] | None = None,
    ) -> dict:
        """Run only functional (accuracy) tests on a model."""
        print(f"\n--- Running Functional Correctness Suite for: {model} ---")
        transport = "api" if online_model_provider.is_online_model(model) else ("proxy" if use_proxy else "direct")
        base_provenance = provenance or {}
        active_run_id = run_id or base_provenance.get("run_id") or make_run_id("functional")
        model_provenance = build_provenance(
            model=model,
            source=base_provenance.get("source", "alpaca"),
            harness=base_provenance.get("harness", "llm_benchmark_suite"),
            harness_version=base_provenance.get("harness_version"),
            transport=base_provenance.get("transport", transport),
            run_id=active_run_id,
            provider=base_provenance.get("provider"),
            model_revision=base_provenance.get("model_revision"),
            environment=base_provenance.get("environment"),
            tool_policy=base_provenance.get("tool_policy"),
            reasoning_mode=base_provenance.get("reasoning_mode"),
            learning_policy=base_provenance.get("learning_policy", LEARNING_POLICY_EXCLUDED),
            limits=base_provenance.get("limits")
            or {"mode": mode, "groups": groups or [], "tiers": tiers or [], "test_ids": test_ids or []},
            attempts=base_provenance.get("attempts", 1),
            started_at=base_provenance.get("started_at"),
            finished_at=base_provenance.get("finished_at"),
            extra=base_provenance.get("extra"),
        )
        results: dict[str, Any] = {
            "model": model,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "run_id": active_run_id,
            "provenance": model_provenance,
        }
        categories = {
            # Lighter / quicker categories first so early failures surface fast.
            "instruction": self._instruction_tests,
            "creative": self._creative_tests,
            "reasoning": self._reasoning_tests,
            "home_automation": self._home_automation_tests,
            "metacog": self._metacog_tests,
            "life": self._life_tests,
            "biblical": self._biblical_tests,
            "uiux": self._uiux_tests,
            "office": self._office_tests,
            "coding": self._coding_tests,
            "gamedev": self._gamedev_tests,
            "gamedev_alt": self._gamedev_alt_tests,
            "mobilegames": self._mobilegames_tests,
            "youtuber": self._youtuber_tests,
            "agentic": self._agentic_tests,
            "appdev": self._appdev_tests,
            "webdev": self._webdev_tests,
            "linux_admin": self._linux_admin_tests,
            "database": self._database_tests,
            "cpp": self._cpp_tests,
            "java": self._java_tests,
            "debugging": self._debugging_tests,
            "logic": self._logic_tests,
            "retrogames": self._retrogames_tests,
            "threedprint": self._threedprint_tests,
            "languages": self._languages_tests,
            "tvdev": self._tvdev_tests,
            "networking": self._networking_tests,
            "usb": self._usb_tests,
            "iac": self._iac_tests,
            "linux_driver": self._linux_driver_tests,
            "bash": self._bash_tests,
            "basic": self._basic_tests,
            "pascal": self._pascal_tests,
            "typescript": self._typescript_tests,
            "rpm": self._rpm_tests,
            "android": self._android_tests,
            # Image input: skipped (not failed) on models without a projector.
            "vision": self._vision_tests,
            # Heavy knowledge/reasoning corpora last.
            "knowledge": self._knowledge_tests,
            "mmlu_pro": self._mmlu_pro_tests,
            "gpqa_diamond": self._gpqa_diamond_tests,
            "hle": self._hle_tests,
            "math_hard": self._math_hard_tests,
            "ifeval": self._ifeval_tests,
            "code_review": self._code_review_tests,
            "frontier_diagnostics": self._frontier_diagnostics_tests,
        }

        # Optional group filter: run only the selected groups (or all when None).
        if groups:
            categories = {k: v for k, v in categories.items() if k in set(groups)}

        # Calculate total tests for progress
        if total_tests is None:
            total_tests = sum(len(test_func(model)) for test_func in categories.values())
        if completed_container is None:
            completed_container = [0]

        for category, test_func in categories.items():
            if (cancel_event and cancel_event.is_set()) or results.get("rate_limited"):
                break
            tests = test_func(model)
            if test_ids:
                tests = [t for t in tests if t["id"] in test_ids]
                if not tests:
                    continue
            if tiers:
                allowed = set(tiers)
                tests = [t for t in tests if (t.get("tier") or "standard") in allowed]
                if not tests:
                    continue
            category_results = []
            for i, test in enumerate(tests, 1):
                if (cancel_event and cancel_event.is_set()) or results.get("rate_limited"):
                    break

                # Resume: reuse a prior result (pass or fail) instead of re-running,
                # unless the test definition has changed since the prior run or
                # the test was explicitly (re)selected via test_ids.
                cur_hash = self.compute_test_hash(test)
                if resume and not test_ids and prior_results and test["id"] in prior_results:
                    prior_rec = prior_results[test["id"]]
                    prior_hash = prior_rec.get("test_hash")
                    cur_prompt = (test.get("prompt") or "").strip()
                    rec_prompt = (prior_rec.get("prompt") or "").strip()
                    is_stale = False
                    if prior_hash:
                        is_stale = prior_hash != cur_hash
                    elif cur_prompt:
                        is_stale = not (rec_prompt.startswith(cur_prompt) or rec_prompt == cur_prompt)

                    if not is_stale:
                        reused = dict(prior_rec)
                        reused["last_run"] = time.strftime("%Y-%m-%dT%H:%M:%S")
                        reused.update(
                            {
                                "test_id": test["id"],
                                "test_category": category,
                                "test_label": test["label"],
                                "test_hash": cur_hash,
                            }
                        )
                        category_results.append(reused)
                        completed_container[0] += 1
                        # Persist the reused result too so the per-model file stays complete
                        # even if the run is interrupted before the final merge.
                        try:
                            self.save_test_result_incremental(
                                model, category, reused, mode, use_proxy, generated_at, record_run=False
                            )
                        except Exception as e:
                            print(
                                f"[benchmark] Warning: incremental save failed for skipped {category}/{test['id']}: {e}"
                            )
                        print(f"[{category}] Skipped (resume) {test['id']} [cached]")
                        continue
                    else:
                        print(f"[{category}] Test definition updated for {test['id']} - re-running...")

                print(f"[{category}] Running verification {i}/{len(tests)}... ", end="", flush=True)

                # Emit test_start progress
                if progress_callback:
                    try:
                        import inspect

                        if inspect.iscoroutinefunction(progress_callback):
                            await progress_callback(
                                "test_start",
                                {
                                    "model": model,
                                    "category": category,
                                    "test_id": test["id"],
                                    "test_label": test["label"],
                                },
                            )
                        else:
                            progress_callback(
                                "test_start",
                                {
                                    "model": model,
                                    "category": category,
                                    "test_id": test["id"],
                                    "test_label": test["label"],
                                },
                            )
                    except Exception as e:
                        print(f"Callback error: {e}")

                # Retry transient empty generations. A model can return an empty
                # completion (eval_count=0, or a throttle/unload race on the proxy)
                # even when it produces valid output on a second try. Online models
                # already retry internally; this covers local/proxy models, which
                # otherwise score a transient empty as a permanent false negative.
                # Tries handling: for models that support it, run the test multiple
                # times and aggregate results (median/best).
                num_tries = int(test.get("tries") or 1)
                all_test_results = []
                for _try in range(num_tries):
                    test_result: dict = {}
                    attempts = 1 if online_model_provider.is_online_model(model) else 3
                    for _attempt in range(attempts):
                        try:
                            run_test = test
                            # Tool benchmarks (image/tts/music/composite) talk to the
                            # sd-server/audio-server services directly, not to an LLM.
                            if test.get("type") in self.TOOL_TEST_TYPES:
                                test_result = await self.test_tool_service(model, run_test)
                            elif use_proxy:
                                # Code categories get a directive demanding runnable output,
                                # which the sandbox-execution grading step then verifies.
                                if test.get("category") in self.CODE_CATEGORIES:
                                    run_test = dict(test)
                                    run_test["prompt"] = (test.get("prompt") or "") + self.CODE_DIRECTIVE
                                test_result = await self.test_model_proxy(model, run_test)
                            else:
                                if test.get("category") in self.CODE_CATEGORIES:
                                    run_test = dict(test)
                                    run_test["prompt"] = (test.get("prompt") or "") + self.CODE_DIRECTIVE
                                test_result = await self.test_model_direct(model, run_test)
                        except Exception as e:
                            test_result = {
                                "proxy": "online" if use_proxy else "direct",
                                "success": False,
                                "prompt": test.get("prompt"),
                                "response": None,
                                "tokens_generated": 0,
                                "eval_duration": 0,
                                "prompt_eval_duration": 0,
                                "error": f"test execution error: {e}",
                            }
                        _resp = test_result.get("response") or ""
                        _err = (test_result.get("error") or "").lower()
                        _empty = (not _resp) and ("empty" in _err or test_result.get("tokens_generated", 0) == 0)
                        if test_result.get("skipped"):
                            break
                        if test_result.get("success") or not _empty or _attempt >= attempts - 1:
                            break
                        print(f"[benchmark] empty result for {test['id']} (attempt {_attempt + 1}); retrying")
                        await asyncio.sleep(2.0 * (_attempt + 1))

                    # Rate-limit handling: a 429 means the provider's quota window is
                    # exhausted. query_online_model already retried with backoff and
                    # honored the provider's retry hint, so if we still have a 429 the
                    # window simply hasn't reset yet. Do NOT abort the whole model run
                    # over a transient quota hit: record the test as failed, wait out
                    # the retry window, and continue with the next test.
                    if self._is_rate_limited_result(test_result):
                        retry_after = test_result.get("retry_after")
                        try:
                            wait = float(retry_after) if retry_after else self._rate_limit_retry_floor
                        except (TypeError, ValueError):
                            wait = self._rate_limit_retry_floor
                        wait = min(wait, 120.0)
                        print(
                            f"[benchmark] {model} hit a provider rate limit (429) on "
                            f"{category}/{test['id']}; waiting {wait:.1f}s and continuing."
                        )
                        test_result["error"] = test_result.get("error") or "Provider rate limit (429)"
                        await asyncio.sleep(wait)
                        # Do NOT break - keep the failed result and proceed to the next
                        # test once the quota window has had time to reset.

                    if test_result.get("response"):
                        actual_correct = self._verify_functional_response(test, test_result.get("response", ""))
                        test_result["functional_pass"] = bool(actual_correct)
                        if test_result["success"] and not actual_correct:
                            test_result["success"] = False
                            test_result["error"] = "Failed correctness verification check"
                        if test.get("id") == "creative_illuminated_manuscript_john1":
                            # Name the specific missing property (and the missing
                            # verse numbers) so a failed 16k-token run is
                            # diagnosable without re-reading the model output.
                            ok, reason = grade_illuminated_manuscript(
                                extract_clean_code(test_result.get("response", "") or "", "web")
                            )
                            test_result["manuscript_rubric"] = manuscript_rubric(
                                extract_clean_code(test_result.get("response", "") or "", "web")
                            )
                            if not ok and reason:
                                test_result["error"] = reason

                    # Code-quality + AI-watermark scoring (always, when there is a response)
                    resp_text = test_result.get("response", "") or ""
                    if resp_text:
                        test_result["code_quality"] = self._score_code_quality(resp_text, test)
                        test_result["watermark"] = self._score_watermark(resp_text)

                    # Coding benchmarks: actually execute the extracted code in the
                    # sandbox so "runnable code" is verified, not assumed. The run
                    # outcome feeds the unified 0-100 score below. Only languages we
                    # can execute are run; others fall back to a structural check.
                    ttype = self._infer_type(test, resp_text)
                    if test.get("review_only"):
                        test_result.update(lint_passed=True, code_ran=None, code_score=None)
                    elif ttype in ("code", "ui") and resp_text:
                        is_ui = (ttype == "ui") or test.get("framework") == "lvgl" or any(
                            k in resp_text.lower()
                            for k in (
                                "import pygame",
                                "import tkinter",
                                "from tkinter",
                                "import kivy",
                                "pygame.opengl",
                                "from pygame.locals import opengl",
                                "from opengl import",
                                "import opengl",
                                "import ursina",
                                "from ursina import",
                            )
                        )
                        lang = test.get("lang") or test.get("language") or self._fence_lang(resp_text) or self._infer_lang(resp_text)
                        if lang in self.EXEC_LANGS or is_ui:
                            expected_out = test.get("expected_output")
                            try:
                                gr = grade_code(
                                    resp_text, lang, expected_out, ui=is_ui,
                                    framework=test.get("framework"),
                                    test_id=test.get("id"),
                                )
                                test_result["code_ran"] = gr["ran"]
                                test_result["code_score"] = gr["score"]
                                test_result["lint_passed"] = gr.get("lint_passed", gr["ran"] is not False)
                                test_result["code_output"] = gr.get("output", "")
                                test_result["code_error"] = gr.get("error", "")
                                test_result["screenshot"] = gr.get("screenshot")
                                if gr.get("static_issues"):
                                    test_result["static_issues"] = gr.get("static_issues")
                                if gr.get("gameplay_crash"):
                                    test_result["gameplay_crash"] = True
                                if gr.get("js_errors"):
                                    test_result["js_errors"] = gr.get("js_errors")
                                if gr["ran"] is not None:
                                    # Execution actually happened. A runnable program
                                    # passes; a crash/timeout fails (score is already
                                    # 0). BUT if the functional verification against
                                    # the prompt's expectations already failed, that
                                    # takes precedence: running is not the same as
                                    # satisfying the task (e.g. a game that renders
                                    # but never implements the persistent scoreboard).
                                    ran_ok = bool(gr["ran"])
                                    fp = test_result.get("functional_pass")
                                    if not ran_ok:
                                        test_result["success"] = False
                                        test_result["functional_pass"] = False
                                        if not test_result.get("error"):
                                            test_result["error"] = gr.get("error", "") or "Code execution failed"
                                    elif fp is False:
                                        test_result["success"] = False
                                        test_result["error"] = (
                                            test_result.get("error") or "Failed correctness verification check"
                                        )
                                    else:
                                        test_result["success"] = True
                                        test_result["error"] = ""
                                if test_result.get("code_score") == 0 and test_result.get("code_ran") is False:
                                    test_result["functional_pass"] = False
                                    test_result["success"] = False
                            except Exception as e:  # pragma: no cover - runtime dependent
                                test_result["code_ran"] = None
                                test_result["code_error"] = f"sandbox grading failed: {e}"

                    # ---- Post-generation repair opportunity ----
                    # If a code/UI test produced runnable code that failed execution,
                    # give the model one repair attempt. Deduct points when repaired.
                    repair_eligible = (
                        ttype in ("code", "ui")
                        and resp_text
                        and test_result.get("code_ran") is False
                        and (test_result.get("code_error", "") or "")
                        and not test_result.get("repaired")
                    )
                    if repair_eligible:
                        repair_error = test_result.get("code_error", "")
                        await self._attempt_post_generation_repair(
                            model, test, test_result, resp_text, repair_error, use_proxy
                        )
                        if test_result.get("repaired") is True:
                            test_result["repair_annotation"] = (
                                "Post-generation repair applied: code needed fixing ("
                                f"original error: {repair_error})"
                            )
                            test_result["repair_applied_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")

                    resp_text = test_result.get("response") or resp_text
                    if ttype in ("code", "ui") and resp_text:
                        if test_result.get("repaired") and "original_code_quality" not in test_result:
                            test_result["original_code_quality"] = test_result.get("code_quality")
                            test_result["original_watermark"] = test_result.get("watermark")
                        test_result["code_quality"] = self._score_code_quality(resp_text, test)
                        test_result["watermark"] = self._score_watermark(resp_text)
                    if ttype in ("code", "ui"):
                        self._normalize_code_result(test_result)

                    # Score every try with the unified 0-100 score before
                    # aggregation so median/best reflect real per-try results.
                    test_result["score"] = self._score_test(test, test_result)

                    all_test_results.append(test_result)

                if num_tries > 1:
                    # Use the unified 0-100 score, not just code_score
                    scores = [float(r.get("score") or 0) for r in all_test_results]
                    import statistics
                    test_result = all_test_results[0]
                    median_score = float(statistics.median(scores))
                    test_result["code_score_median"] = median_score
                    test_result["code_score_best"] = float(max(scores))
                    # The reported score is the aggregate median
                    test_result["score"] = int(median_score)
                    # Also keep code_score as secondary field for backwards compatibility
                    code_scores = [float(r.get("code_score") or 0) for r in all_test_results]
                    test_result["code_score"] = float(statistics.median(code_scores))
                    # Store per-try snapshots without circular references
                    test_result["tries_results"] = [
                        {k: v for k, v in r.items() if k != "tries_results"}
                        for r in all_test_results
                    ]
                else:
                    test_result = all_test_results[0]


                # Rubric compliance: score the response against the benchmark's
                # prompt-required, easily-checkable features (persistent high-score
                # board, name entry, score reset, etc.) plus the default code rubric.
                # The per-criterion results feed the dashboard breakdown so we can
                # see exactly which requested features each model delivered or
                # missed, and which categories models struggle with.
                if ttype in ("code", "ui") and resp_text:
                    try:
                        extracted = (
                            extract_clean_code(resp_text, (test.get("lang") or ""))
                            if test.get("lang")
                            else extract_clean_code(resp_text)
                        )
                    except Exception:  # pragma: no cover - extraction infra
                        extracted = ""
                    test_result["rubric"] = self._evaluate_rubric(test, resp_text, extracted)
                else:
                    test_result["rubric"] = {
                        "score": 100,
                        "fraction": 1.0,
                        "total_points": 0,
                        "earned_points": 0,
                        "criteria": [],
                    }

                # Non-code/non-UI tests have nothing to lint; only executed code
                # can fail the syntax gate. Default to True so stats are consistent.
                # BUT a code/UI test that produced NO output at all has nothing that
                # passed a compile/syntax check - an empty generation must not be
                # reported as a green lint, or the dashboard would show "Lint/Compile
                # 'passed' for a model that generated zero tokens.
                if ttype in ("code", "ui") and not resp_text and not test.get("review_only"):
                    test_result["lint_passed"] = False
                    test_result.setdefault("code_ran", False)
                    test_result["code_error"] = test_result.get("code_error") or "No code generated (empty response)"
                else:
                    test_result.setdefault("lint_passed", True)

                # Unified 0-100 score across ALL benchmark types.
                # For single-try runs, recompute with rubric; for multi-try,
                # the score was already set to the aggregate median above.
                if num_tries == 1:
                    test_result["score"] = self._score_test(test, test_result)

                # For review-type tests, "pass" means the model actually caught
                # the issues; align the success flag with the review score so the
                # per-group pass rate is meaningful.
                if ttype == "review":
                    test_result["success"] = test_result["score"] >= 50

                if test_result["success"]:
                    print("ok")
                else:
                    print(f"FAIL ({test_result.get('error')})")

                test_result.update(
                    {
                        "test_id": test["id"],
                        "test_category": category,
                        "test_label": test["label"],
                        "test_hash": cur_hash,
                        "last_run": time.strftime("%Y-%m-%dT%H:%M:%S"),
                        "model": model,
                        "run_id": active_run_id,
                        "provenance": dict(model_provenance),
                        "source_record_id": make_source_record_id(active_run_id, test["id"]),
                        "training_eligible": False,
                        "exclusion_reason": "general_benchmark_excluded_by_default",
                    }
                )
                category_results.append(test_result)
                completed_container[0] += 1

                # Persist this single test result immediately (resumability + progress
                # is never lost even if the run is interrupted).
                try:
                    self.save_test_result_incremental(
                        model, category, test_result, mode, use_proxy, generated_at, run_id=active_run_id
                    )
                except Exception as e:
                    print(f"[benchmark] Warning: incremental save failed for {category}/{test['id']}: {e}")

                # Pace online providers so free-tier rate limits don't throttle the run
                # into empty-response false negatives (OpenRouter returns empty 200s).
                if online_model_provider.is_online_model(model):
                    await asyncio.sleep(ONLINE_BENCHMARK_THROTTLE_S)

                # Emit test_complete progress
                if progress_callback:
                    try:
                        import inspect

                        if inspect.iscoroutinefunction(progress_callback):
                            await progress_callback(
                                "test_complete",
                                {
                                    "model": model,
                                    "category": category,
                                    "test_id": test["id"],
                                    "test_label": test["label"],
                                    "result": test_result,
                                    "progress": {
                                        "completed": completed_container[0],
                                        "total": total_tests,
                                        "percentage": round((completed_container[0] / total_tests) * 100),
                                    },
                                },
                            )
                        else:
                            progress_callback(
                                "test_complete",
                                {
                                    "model": model,
                                    "category": category,
                                    "test_id": test["id"],
                                    "test_label": test["label"],
                                    "result": test_result,
                                    "progress": {
                                        "completed": completed_container[0],
                                        "total": total_tests,
                                        "percentage": round((completed_container[0] / total_tests) * 100),
                                    },
                                },
                            )
                    except Exception as e:
                        print(f"Callback error: {e}")

            if category_results and all(r.get("skipped") for r in category_results):
                # e.g. the vision group on a text-only model: no block at all, so
                # it neither scores 0 nor counts toward the overall average.
                print(f"[benchmark] {category}: every test skipped ({category_results[0].get('error')})")
                continue
            results[f"category_{category}"] = self._calculate_category_stats(category_results)
        model_provenance["finished_at"] = utc_timestamp()
        results["provenance"] = model_provenance
        return results

    async def benchmark_model_performance(
        self,
        model: str,
        use_proxy: bool,
        progress_callback=None,
        cancel_event=None,
        completed_container=None,
        total_tests=None,
        test_ids: list[str] | None = None,
    ) -> dict:
        """Run performance suite measuring speed and peak footprint metrics."""
        print(f"\n--- Running Performance Suite for: {model} ---")

        load_tests = [
            {
                "id": "perf_medium",
                "prompt": "Write a detailed 10-paragraph essay explaining quantum mechanics and its impact on modern computing structures.",
                "num_predict": 800,
            },
            {
                "id": "perf_long",
                "prompt": "Generate a complete Python script implementing a web crawler that scans a local directory recursively, extracting links, saving metadata, and building a structured JSON index file.",
                "num_predict": 1000,
            },
        ]
        if test_ids:
            load_tests = [t for t in load_tests if t["id"] in test_ids]

        tps_list = []
        ttft_list = []
        sampler = self.ResourceSampler()
        if total_tests is None:
            total_tests = len(load_tests)
        if completed_container is None:
            completed_container = [0]

        print("Measuring footprint under active inference load...")
        for i, test in enumerate(load_tests, 1):
            if cancel_event and cancel_event.is_set():
                break

            # Emit test_start progress
            if progress_callback:
                try:
                    import inspect

                    if inspect.iscoroutinefunction(progress_callback):
                        await progress_callback(
                            "test_start",
                            {
                                "model": model,
                                "category": "performance",
                                "test_id": test["id"],
                                "test_label": test["id"],
                            },
                        )
                    else:
                        progress_callback(
                            "test_start",
                            {
                                "model": model,
                                "category": "performance",
                                "test_id": test["id"],
                                "test_label": test["id"],
                            },
                        )
                except Exception as e:
                    print(f"Callback error: {e}")

            print(f"  Executing Performance Load {i}/{len(load_tests)}... ", end="", flush=True)

            res = (
                await self.test_model_proxy(model, test, sampler)
                if use_proxy
                else await self.test_model_direct(model, test, sampler)
            )

            if res["success"]:
                tps = (
                    res.get("tokens_generated", 0) / self._extract_duration(res)
                    if self._extract_duration(res) > 0
                    else 0
                )
                tps_list.append(tps)

                if "prompt_eval_duration" in res:
                    ttft = res["prompt_eval_duration"] / 1e9 * 1000
                else:
                    ttft = res.get("latency", 0) * 1000
                ttft_list.append(ttft)
                print(f"ok ({tps:.1f} tok/s, {ttft:.0f}ms TTFT)")
            else:
                print(f"FAIL ({res.get('error')})")

            completed_container[0] += 1

            # Emit test_complete progress
            if progress_callback:
                try:
                    import inspect

                    if inspect.iscoroutinefunction(progress_callback):
                        await progress_callback(
                            "test_complete",
                            {
                                "model": model,
                                "category": "performance",
                                "test_id": test["id"],
                                "test_label": test["id"],
                                "result": res,
                                "progress": {
                                    "completed": completed_container[0],
                                    "total": total_tests,
                                    "percentage": round((completed_container[0] / total_tests) * 100),
                                },
                            },
                        )
                    else:
                        progress_callback(
                            "test_complete",
                            {
                                "model": model,
                                "category": "performance",
                                "test_id": test["id"],
                                "test_label": test["id"],
                                "result": res,
                                "progress": {
                                    "completed": completed_container[0],
                                    "total": total_tests,
                                    "percentage": round((completed_container[0] / total_tests) * 100),
                                },
                            },
                        )
                except Exception as e:
                    print(f"Callback error: {e}")

        avg_tps = sum(tps_list) / len(tps_list) if tps_list else 0.0
        avg_ttft = sum(ttft_list) / len(ttft_list) if ttft_list else 0.0

        return {
            "model": model,
            "performance_metrics": {
                "avg_tps": round(avg_tps, 2),
                "avg_ttft_ms": round(avg_ttft, 1),
                "peak_ram_pct": round(sampler.peak_ram_pct, 1),
                "peak_vram_mb": sampler.peak_vram_mb,
                "vram_total_mb": sampler.vram_total_mb,
            },
        }

    FUNCTIONAL_GRADER_VERSIONS: ClassVar[dict[str, str]] = {
        "life_dad_joke": "v2",
        "uiux_wireframe": "v2",
        "debug_infinite_loop": "v2",
        # v3: conclusion-scoped, case-insensitive roles - v2 failed every correct
        # explained answer ("A is a Knight"; "Suppose A is a knave ...").
        "logic_knights": "v3",
        # v2: graded on what the prompts require - no unrequested `def main`,
        # isinstance() or particular drawing calls.
        "frontier_debug_boundary": "v2",
        "frontier_refactor_anagrams": "v2",
        "frontier_api_ticket_contract": "v2",
        "frontier_canvas_signal_lab": "v2",
        "logic_river": "v2",
        "logic_modus": "v2",
        "logic_weigh": "v2",
        # Graded structurally against the SharedLLM motif-tile consumer, not by
        # keyword, so a seam-forming or hex-baked tile fails.
        "creative_svg_theme_pack": "v1",
        # A ui test, but gated on content: all 18 verses, real drawn SVG, a
        # framed leaf and a working page flip. See manuscript_rubric.py.
        "creative_illuminated_manuscript_john1": "v1",
        # Playability probe: the page must engage its AI mode and answer a
        # human move, not just render a screenshot of a board whose selection
        # highlight reacts to a click (see sandbox_exec).
        "game_checkers_web": "v2",
    }
    OBJECTIVE_GRADER_VERSION: ClassVar[str] = "v2"

    # Categories whose prompts ask for source code. These are graded by actually
    # executing the extracted code in the sandbox across the supported languages
    # (Python, Node, C++, Java, SQL, Bash) and, where a language cannot be executed,
    # by the functional verification result.
    CODE_CATEGORIES: ClassVar[set[str]] = {
        "coding",
        "gamedev",
        "gamedev_alt",
        "mobilegames",
        "youtuber",
        "retrogames",
        "appdev",
        "webdev",
        "cpp",
        "java",
        "debugging",
        "database",
        "linux_admin",
        "languages",
        "networking",
        "usb",
        "iac",
        "linux_driver",
        "bash",
        "basic",
        "pascal",
        "typescript",
        "rpm",
        "android",
    }

    # Appended to code-category prompts so models emit complete, self-contained,
    # runnable programs (with a demo / example usage) instead of snippets or
    # prose, which is what the sandbox execution step then verifies.
    # GRADER_DIRECTIVE_VERSION bumps whenever this text materially changes so
    # result hashing (_compute_test_hash) marks prior runs outdated.
    GRADER_DIRECTIVE_VERSION: ClassVar[str] = "v4"
    CODE_GRADER_VERSION: ClassVar[str] = "v2"
    CODE_DIRECTIVE = (
        "\n\nREQUIREMENTS: Respond with a single, complete, self-contained, "
        "runnable program and nothing else (no preamble, no explanation outside "
        "the code). Use only standard libraries. The code must execute top-to-bottom "
        "without missing imports or undefined names, and must include a short demo "
        "or example input/output so it can be run and observed."
        "\n\nGRADING NOTICE: This response is scored by an automated benchmark "
        "grader that executes your code. Output ONLY the final code inside one "
        "fenced code block - reasoning, plans, or prose anywhere outside the code "
        "block, or truncated/incomplete code, will fail grading."
    )

    @staticmethod
    def _letter_grade(pct: float) -> str:
        """Map a 0-100 percentage to an easy-to-read letter grade."""
        if pct >= 90:
            return "A"
        if pct >= 80:
            return "B"
        if pct >= 70:
            return "C"
        if pct >= 60:
            return "D"
        return "F"

    @staticmethod
    def _stars(pct: float) -> int:
        """Map a 0-100 percentage to a 1-5 star rating for at-a-glance comparison."""
        if pct >= 90:
            return 5
        if pct >= 80:
            return 4
        if pct >= 70:
            return 3
        if pct >= 60:
            return 2
        return 1

    def _infer_lang(self, code: str) -> str:
        low = (code or "").lower()
        if "#include" in low or "std::" in low:
            return "cpp"
        if "public class" in low or "system.out" in low or "public static void main" in low:
            return "java"
        if "package main" in low or "func main(" in low:
            return "go"
        if "fn main(" in low or "use std::" in low or "let mut" in low:
            return "rust"
        # Raw SQL scripts never contain Python scaffolding. A Python program
        # embedding SQL string literals (sqlite3 solutions) must run as
        # Python; mislabeling it "sql" pipes valid code into sqlite3 and
        # fails with a parse error on the first import line.
        looks_sql = ("select " in low and (" from " in low or " join " in low)) or "insert into" in low
        if looks_sql and not any(x in low for x in ("import ", "def ", "print(", "cursor", "sqlite3")):
            return "sql"
        if low.strip().startswith("#!/bin/bash") or low.strip().startswith("#!/bin/sh"):
            return "bash"
        if "<!doctype html" in low or "<html" in low or "<canvas" in low or ("<script" in low and "</body>" in low):
            return "web"
        if "program " in low and ("begin" in low and "end." in low):
            return "pascal"
        if 'print "hello' in low or 'input "' in low or "goto " in low:
            return "basic"
        if "terraform {" in low or 'resource "' in low or 'provider "' in low:
            return "terraform"
        if "rpm_spec" in low or ("name:" in low and "buildroot" in low) or "%description" in low:
            return "rpm"
        if "on:" in low and "jobs:" in low and ("steps:" in low or "runs-on" in low):
            return "yaml"
        # Shell answers frequently carry no shebang (a linux_admin one-liner
        # like `find /var -type f -size +100M` or `dd if=/dev/zero of=...`).
        # Checked after structured formats (HTML/YAML/RPM/Terraform) so embedded
        # shell commands inside them keep their outer language, while bare shell
        # one-liners don't fall through to Python and fail on `-size +100M`.
        _shell_words = (
            "find /", "dd if=", "grep -", "chmod ", "chown ", "systemctl ", "journalctl ",
            "df -", "du -s", "ps aux", "awk '", "sed -", "xargs ", "tar -", "ls -l", "ls -a",
            "mkdir -p", "curl -", "apt-get ", "nvidia-smi",
        )
        _py_js_words = ("def ", "import ", "print(", "console.log", "function ")
        if not any(w in low for w in _py_js_words) and any(w in low for w in _shell_words):
            return "bash"
        py = low.count("def ") + low.count("import ") + low.count("print(") + low.count("self.")
        js = (
            low.count("console.log")
            + low.count("function ")
            + low.count("=>")
            + low.count("require(")
            + low.count("document.")
        )
        return "python" if py >= js else "node"

    # Markdown fence tag -> sandbox language. An explicit tag from the model
    # is the strongest language signal and beats content heuristics.
    _FENCE_LANG_MAP: ClassVar[dict[str, str]] = {
        "py": "python",
        "python": "python",
        "python3": "python",
        "js": "node",
        "javascript": "node",
        "node": "node",
        "ts": "typescript",
        "typescript": "typescript",
        "html": "web",
        "htm": "web",
        "web": "web",
        "cpp": "cpp",
        "c++": "cpp",
        "cc": "cpp",
        "java": "java",
        "go": "go",
        "rust": "rust",
        "rs": "rust",
        "sql": "sql",
        "sqlite": "sql",
        "bash": "bash",
        "sh": "bash",
        "shell": "bash",
        "basic": "basic",
        "bas": "basic",
        "pascal": "pascal",
        "pas": "pascal",
        "yaml": "yaml",
        "yml": "yaml",
        "terraform": "terraform",
        "hcl": "terraform",
        "tf": "terraform",
    }

    def _fence_lang(self, resp: str) -> str:
        """Return the sandbox language of the first explicitly-tagged code fence.

        Models that answer SQL prompts with a Python sqlite3 program tag it
        ```` ```python ```` - honoring the tag executes their code correctly,
        while content sniffing sees embedded SQL keywords and picks "sql".

        The reverse happens too: a model answers a SQL prompt with a Python
        program and still tags it ```` ```sql ````. Piping that into the sqlite3
        CLI fails on its first line ("Parse error: near \"import\""), so a
        python-looking body under a sql tag falls through to sniffing.
        """
        for match in re.finditer(r"```([A-Za-z0-9+#-]+)[ \t]*\r?\n([\s\S]*?)(?:```|\Z)", resp or ""):
            lang = self._FENCE_LANG_MAP.get(match.group(1).lower(), "")
            if lang == "sql" and any(
                x in (match.group(2) or "").lower() for x in ("import ", "def ", "print(", "sqlite3", ".cursor(")
            ):
                return ""
            return lang
        return ""

    # Languages we can actually execute in the sandbox. Others are graded by
    # their functional verification result, not by code execution.
    EXEC_LANGS: ClassVar[set[str]] = {
        "python",
        "node",
        "cpp",
        "c",
        "java",
        "sql",
        "bash",
        "go",
        "rust",
        "web",
        "basic",
        "pascal",
        "typescript",
        "yaml",
        "terraform",
        "rpm",
    }

    # Test types executed against generation SERVICES instead of chat models.
    # image/tts/music grade the backing service directly; composite orchestrates
    # an LLM plus both media services into one artifact that is then run headless.
    TOOL_TEST_TYPES: ClassVar[tuple[str, ...]] = ("image", "tts", "music", "composite")

    def _infer_type(self, test: dict, resp: str) -> str:
        t = test.get("type")
        if t:
            return t
        cat = test.get("category") or ""
        if cat == "webdev":
            return "web"
        if cat in self.CODE_CATEGORIES:
            return "code"
        if "expected_issues" in test:
            return "review"
        if test.get("expected") is not None:
            return "knowledge"
        return "open"

    def _score_test(self, test: dict, result: dict) -> int:
        """Return a unified 0-100 score for any test type.

        Graded scoring instead of binary pass/fail: for executable code and UI
        tests the score blends (1) whether the code actually ran, (2) whether
        the output satisfied the prompt's stated expectations (functional
        verification), and (3) static code-quality heuristics. A result that
        runs but misses the task's expectations scores below passing; a result
        that runs and meets expectations scores proportionally to how clean and
        complete it is.
        """
        resp = result.get("response") or ""
        ttype = self._infer_type(test, resp)
        # Tool benchmarks (image/tts/music/composite) carry their own criteria-
        # based score computed at generation time; no LLM-response heuristics apply.
        if test.get("type") in self.TOOL_TEST_TYPES:
            raw = result.get("tool_score")
            if isinstance(raw, (int, float)):
                return max(0, min(100, round(raw)))
            return 100 if result.get("success") else 0
        if test.get("review_only"):
            return 100 if resp and result.get("success") and result.get("functional_pass") is not False else 0
        if ttype in ("code", "ui"):
            ran = result.get("code_ran")
            if ran is None:
                # Code was not executed (unsupported language or no sandbox). The
                # functional verification result (success) is the defined score.
                return 100 if result.get("success") else 0
            if not ran:
                return 0
            # Static quality heuristic (0-100) from the same extracted code.
            quality = (result.get("code_quality") or {}).get("score")
            if not isinstance(quality, (int, float)):
                quality = 60
            quality = max(0, min(100, int(quality)))
            # Functional verification against the prompt's expectations:
            # missing it means the code ran but did not actually do the task.
            if result.get("functional_pass") is False:
                score = min(round(0.6 * quality), 45)
                if result.get("repaired") is True:
                    deduction = int(result.get("repair_points_deducted", 25))
                    score = max(0, score - deduction)
                return score
            # Run outcome: 100 = screenshot/expected-output match, 60 = clean run.
            base = int(result.get("code_score", 60))
            # Rubric compliance: requested prompt features the model actually
            # delivered (e.g. a game's persistent high-score board). A run that
            # works but omits an explicitly requested, easily-checkable feature
            # costs points rather than passing at full marks. Missing every
            # criterion caps the score at half of the execution+quality blend.
            rubric = result.get("rubric")
            if rubric:
                fraction = rubric.get("fraction", 1.0)
                base = round(base * (0.5 + 0.5 * fraction))
                quality = round(quality * (0.5 + 0.5 * fraction))
            # Execution result matters most; static quality refines it.
            score = max(0, min(100, round(0.7 * base + 0.3 * quality)))
            # Post-generation repair deduction: if repair was applied,
            # cap the score lower (deduct 25 points) and annotate.
            if result.get("repaired") is True:
                deduction = int(result.get("repair_points_deducted", 25))
                score = max(0, min(100, score - deduction))
            return score
        if ttype == "review":
            issues = test.get("expected_issues") or []
            if not issues:
                return 100 if result.get("success") else 0
            low = (resp or "").lower()
            found = sum(1 for iss in issues if iss.lower() in low)
            return round(100 * found / len(issues))
        if ttype == "knowledge":
            expected = test.get("expected")
            if expected and str(expected).strip():
                low = (resp or "").lower()
                words = [w for w in re.split(r"\W+", str(expected)) if len(w) > 3]
                if words:
                    found = sum(1 for w in words if w.lower() in low)
                    return round(100 * found / len(words))
            return 100 if result.get("success") else 0
        if ttype == "web":
            # Web/HTML output is judged by rendering it live; a non-empty,
            # non-refusal response is accepted as produced.
            return 100 if result.get("success") else 0
        # open / creative / default
        return 100 if result.get("success") else 0

    def _calculate_category_stats(self, results: list[dict]) -> dict:
        all_results = results
        results = [r for r in results if not r.get("skipped")]
        successful_tests = [r for r in results if r["success"]]
        scores: list[int] = []
        for r in results:
            s = r.get("score")
            if isinstance(s, (int, float)):
                scores.append(int(s))
        cat_score = round(sum(scores) / len(scores)) if scores else 0
        if not successful_tests:
            return {
                "tests_run": len(results),
                "tests_passed": 0,
                "score": cat_score,
                "letter": self._letter_grade(cat_score),
                "stars": self._stars(cat_score),
                "avg_tokens_per_sec": 0,
                "avg_ttft_ms": 0,
                "tests": all_results,
            }
        total_tokens = sum(r.get("tokens_generated", 0) for r in successful_tests)
        total_time = sum(self._extract_duration(r) for r in successful_tests)
        avg_tokens_per_sec = total_tokens / total_time if total_time > 0 else 0
        avg_ttft_ms = self._calculate_avg_ttft(successful_tests)
        return {
            "tests_run": len(results),
            "tests_passed": len(successful_tests),
            "score": cat_score,
            "letter": self._letter_grade(cat_score),
            "stars": self._stars(cat_score),
            "avg_tokens_per_sec": round(avg_tokens_per_sec, 2),
            "avg_ttft_ms": round(avg_ttft_ms, 1),
            "tests": all_results,
        }

    def _compute_overall(self, model_data: dict) -> dict:
        """Roll per-group (category_*) scores into one comparable overall score.

        Each group is weighted equally so a 5-test group and a 120-test group
        contribute the same to the overall number, making models directly
        comparable regardless of how many tests a category holds.
        """
        groups: list[dict] = []
        scores: list[int] = []
        for key, block in model_data.items():
            if not (isinstance(key, str) and key.startswith("category_") and isinstance(block, dict)):
                continue
            score = block.get("score")
            if not isinstance(score, (int, float)):
                continue
            name = key[len("category_") :]
            groups.append(
                {
                    "group": name,
                    "score": int(score),
                    "letter": block.get("letter", self._letter_grade(int(score))),
                    "stars": block.get("stars", self._stars(int(score))),
                    "tests_run": block.get("tests_run", 0),
                    "tests_passed": block.get("tests_passed", 0),
                }
            )
            scores.append(int(score))
        overall = round(sum(scores) / len(scores)) if scores else 0
        return {
            "score": overall,
            "letter": self._letter_grade(overall),
            "stars": self._stars(overall),
            "groups": groups,
        }

    def _extract_duration(self, result: dict) -> float:
        if "eval_duration" in result and "prompt_eval_duration" in result:
            return (result["eval_duration"] + result["prompt_eval_duration"]) / 1e9
        return result.get("latency", 0)

    def _calculate_avg_ttft(self, results: list[dict]) -> float:
        total_ttft = 0
        for result in results:
            if "prompt_eval_duration" in result:
                ttft = result["prompt_eval_duration"] / 1e9 * 1000
                total_ttft += ttft
            elif "latency" in result:
                total_ttft += result["latency"] * 1000
        return total_ttft / len(results) if results else 0

    def _iter_category_tests(self, name: str, test_ids: list[str] | None = None, tiers: list[str] | None = None):
        """Yield a category's tests, honoring optional ``test_ids`` and ``tiers`` filters."""
        tests = getattr(self, f"_{name}_tests")("")
        if test_ids:
            tests = [t for t in tests if t["id"] in test_ids]
        if tiers:
            allowed = set(tiers)
            tests = [t for t in tests if (t.get("tier") or "standard") in allowed]
        return tests

    def get_total_tests_per_model(
        self,
        mode: str,
        test_ids: list[str] | None = None,
        groups: list[str] | None = None,
        tiers: list[str] | None = None,
    ) -> int:
        group_set = set(groups) if groups else None

        def _include(name: str) -> bool:
            return group_set is None or name in group_set

        total = 0
        if mode in ("functional", "all"):
            if _include("coding"):
                total += len(self._iter_category_tests("coding", test_ids, tiers))
            if _include("reasoning"):
                total += len(self._iter_category_tests("reasoning", test_ids, tiers))
            if _include("instruction"):
                total += len(self._iter_category_tests("instruction", test_ids, tiers))
            if _include("creative"):
                total += len(self._iter_category_tests("creative", test_ids, tiers))
            if _include("home_automation"):
                total += len(self._iter_category_tests("home_automation", test_ids, tiers))
            if _include("mmlu_pro"):
                total += len(self._iter_category_tests("mmlu_pro", test_ids, tiers))
            if _include("gpqa_diamond"):
                total += len(self._iter_category_tests("gpqa_diamond", test_ids, tiers))
            if _include("hle"):
                total += len(self._iter_category_tests("hle", test_ids, tiers))
            if _include("math_hard"):
                total += len(self._iter_category_tests("math_hard", test_ids, tiers))
            if _include("ifeval"):
                total += len(self._iter_category_tests("ifeval", test_ids, tiers))
            if _include("gamedev"):
                total += len(self._iter_category_tests("gamedev", test_ids, tiers))
            if _include("gamedev_alt"):
                total += len(self._iter_category_tests("gamedev_alt", test_ids, tiers))
            if _include("mobilegames"):
                total += len(self._iter_category_tests("mobilegames", test_ids, tiers))
            if _include("youtuber"):
                total += len(self._iter_category_tests("youtuber", test_ids, tiers))
            if _include("agentic"):
                total += len(self._iter_category_tests("agentic", test_ids, tiers))
            if _include("appdev"):
                total += len(self._iter_category_tests("appdev", test_ids, tiers))
            if _include("linux_admin"):
                total += len(self._iter_category_tests("linux_admin", test_ids, tiers))
            if _include("webdev"):
                total += len(self._iter_category_tests("webdev", test_ids, tiers))
            if _include("database"):
                total += len(self._iter_category_tests("database", test_ids, tiers))
            if _include("cpp"):
                total += len(self._iter_category_tests("cpp", test_ids, tiers))
            if _include("java"):
                total += len(self._iter_category_tests("java", test_ids, tiers))
            if _include("debugging"):
                total += len(self._iter_category_tests("debugging", test_ids, tiers))
            if _include("logic"):
                total += len(self._iter_category_tests("logic", test_ids, tiers))
            if _include("retrogames"):
                total += len(self._iter_category_tests("retrogames", test_ids, tiers))
            if _include("threedprint"):
                total += len(self._iter_category_tests("threedprint", test_ids, tiers))
            if _include("languages"):
                total += len(self._iter_category_tests("languages", test_ids, tiers))
            if _include("tvdev"):
                total += len(self._iter_category_tests("tvdev", test_ids, tiers))
            if _include("uiux"):
                total += len(self._iter_category_tests("uiux", test_ids, tiers))
            if _include("office"):
                total += len(self._iter_category_tests("office", test_ids, tiers))
            if _include("life"):
                total += len(self._iter_category_tests("life", test_ids, tiers))
            if _include("biblical"):
                total += len(self._iter_category_tests("biblical", test_ids, tiers))
            if _include("metacog"):
                total += len(self._iter_category_tests("metacog", test_ids, tiers))
            if _include("code_review"):
                total += len(self._iter_category_tests("code_review", test_ids, tiers))
            if _include("frontier_diagnostics"):
                total += len(self._iter_category_tests("frontier_diagnostics", test_ids, tiers))
            tests = []
            if test_ids:
                chosen = [
                    "coding",
                    "reasoning",
                    "instruction",
                    "creative",
                    "home_automation",
                    "mmlu_pro",
                    "gpqa_diamond",
                    "hle",
                    "math_hard",
                    "ifeval",
                    "gamedev",
                    "gamedev_alt",
                    "mobilegames",
                    "youtuber",
                    "agentic",
                    "appdev",
                    "linux_admin",
                    "webdev",
                    "database",
                    "cpp",
                    "java",
                    "debugging",
                    "logic",
                    "retrogames",
                    "threedprint",
                    "languages",
                    "tvdev",
                    "uiux",
                    "office",
                    "life",
                    "biblical",
                    "metacog",
                    "code_review",
                    "frontier_diagnostics",
                ]
                for name in chosen:
                    if _include(name):
                        tests += self._iter_category_tests(name, test_ids, tiers)
                total = len(tests)
        if mode in ("performance", "all"):
            perf_tests = ["perf_medium", "perf_long"]
            if test_ids:
                total += sum(1 for t in perf_tests if t in test_ids)
            else:
                total += len(perf_tests)
        return total

    async def run_model_benchmarks(
        self,
        models: list[str],
        use_proxy: bool,
        progress_callback=None,
        cancel_event=None,
        mode: str = "all",
        test_ids: list[str] | None = None,
        resume: bool = False,
        groups: list[str] | None = None,
        tiers: list[str] | None = None,
    ) -> dict:
        """Run split model benchmarks based on mode: 'functional', 'performance', or 'all'."""
        print("=" * 80)
        print("COMPREHENSIVE LLM MODEL BENCHMARKING SUITE")
        print(f"Running via: {'Proxy' if use_proxy else 'Direct'} | Mode: {mode.upper()}")
        print(f"Models: {models}")
        if test_ids:
            print(f"Selected Test IDs: {test_ids}")
        if groups:
            print(f"Selected Groups: {groups}")
        print("=" * 80)

        run_id = make_run_id("general")
        if models and all(online_model_provider.is_online_model(m) for m in models):
            run_transport = "api"
        elif any(online_model_provider.is_online_model(m) for m in models):
            run_transport = "mixed"
        else:
            run_transport = "proxy" if use_proxy else "direct"
        run_provenance = build_provenance(
            model="*",
            source="alpaca",
            harness="llm_benchmark_suite",
            transport=run_transport,
            run_id=run_id,
            reasoning_mode="profile",
            learning_policy=LEARNING_POLICY_EXCLUDED,
            limits={"mode": mode, "groups": groups or [], "tiers": tiers or [], "test_ids": test_ids or []},
            attempts=1,
            extra={"models": models},
        )
        all_results: dict[str, Any] = {
            "benchmark_version": "3.0.0",
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "benchmark_type": "proxy" if use_proxy else "direct",
            "benchmark_mode": mode,
            "models_tested": len(models),
            "run_id": run_id,
            "provenance": run_provenance,
            "results": [],
        }

        total_tests = len(models) * self.get_total_tests_per_model(mode, test_ids, groups, tiers)
        completed_container = [0]

        # Emit benchmark_start event
        if progress_callback:
            try:
                import inspect

                start_data = {
                    "models": models,
                    "use_proxy": use_proxy,
                    "total_tests": total_tests,
                    "timestamp": all_results["generated_at"],
                }
                if inspect.iscoroutinefunction(progress_callback):
                    await progress_callback("benchmark_start", start_data)
                else:
                    progress_callback("benchmark_start", start_data)
            except Exception as e:
                print(f"Callback error: {e}")

        # Local models share a single GPU + proxy hot-swap, so they must run one
        # at a time. Online models hit external provider APIs and can safely fan
        # out in parallel with whatever local model is occupying the GPU.
        local_sem = asyncio.Semaphore(1)

        async def _run_one_model(model: str) -> dict | None:
            if cancel_event and cancel_event.is_set():
                return None

            model_transport = "api" if online_model_provider.is_online_model(model) else run_transport
            model_provenance = build_provenance(
                model=model,
                source="alpaca",
                harness="llm_benchmark_suite",
                transport=model_transport,
                run_id=run_id,
                reasoning_mode="profile",
                learning_policy=LEARNING_POLICY_EXCLUDED,
                limits={"mode": mode, "groups": groups or [], "tiers": tiers or [], "test_ids": test_ids or []},
                started_at=run_provenance.get("started_at"),
            )
            model_data: dict[str, Any] = {"model": model, "run_id": run_id, "provenance": model_provenance}

            # Emit model_start event
            if progress_callback:
                try:
                    import inspect

                    if inspect.iscoroutinefunction(progress_callback):
                        await progress_callback("model_start", {"model": model})
                    else:
                        progress_callback("model_start", {"model": model})
                except Exception as e:
                    print(f"Callback error: {e}")

            if mode in ("functional", "all"):
                prior_results: dict[str, dict] = {}
                try:
                    pm_file = self.MODELS_DIR / f"general_{self._sanitize_model_filename(model)}.json"
                    if pm_file.exists():
                        with open(pm_file) as f:
                            pm = json.load(f)
                        for mres in pm.get("results", []):
                            for cat in mres:
                                if cat.startswith("category_"):
                                    for t in mres[cat].get("tests", []):
                                        # Keep the most recent result per test id.
                                        prior_results[t["test_id"]] = t
                except Exception as e:
                    print(f"[benchmark] Warning: could not load prior results for resume ({model}): {e}")

                func_data = await self.benchmark_model_functional(
                    model,
                    use_proxy,
                    progress_callback,
                    cancel_event,
                    completed_container,
                    total_tests,
                    test_ids,
                    prior_results,
                    mode=mode,
                    generated_at=all_results["generated_at"],
                    resume=resume,
                    groups=groups,
                    tiers=tiers,
                    run_id=run_id,
                    provenance=model_provenance,
                )
                model_data.update(func_data)

            if mode in ("performance", "all"):
                perf_data = await self.benchmark_model_performance(
                    model,
                    use_proxy,
                    progress_callback,
                    cancel_event,
                    completed_container,
                    total_tests,
                    test_ids,
                )
                model_data.update(perf_data)

            # Roll per-group scores up into a single comparable overall score.
            overall = self._compute_overall(model_data)
            model_data["overall_score"] = overall["score"]
            model_data["overall_letter"] = overall["letter"]
            model_data["overall_stars"] = overall["stars"]
            model_data["group_scores"] = overall["groups"]
            model_provenance["finished_at"] = utc_timestamp()
            model_data["provenance"] = model_provenance

            all_results["results"].append(model_data)
            self.save_per_model_result(model_data, mode, use_proxy, all_results["generated_at"])

            # Emit model_complete event
            if progress_callback:
                try:
                    import inspect

                    if inspect.iscoroutinefunction(progress_callback):
                        await progress_callback("model_complete", {"model": model, "results": model_data})
                    else:
                        progress_callback("model_complete", {"model": model, "results": model_data})
                except Exception as e:
                    print(f"Callback error: {e}")
            return model_data

        async def _run_local_model(model: str) -> dict | None:
            async with local_sem:
                return await _run_one_model(model)

        tasks = []
        for model in models:
            if online_model_provider.is_online_model(model):
                tasks.append(asyncio.create_task(_run_one_model(model)))
            else:
                tasks.append(asyncio.create_task(_run_local_model(model)))
        if tasks:
            await asyncio.gather(*tasks)

        if all_results["results"]:
            run_only_results = list(all_results["results"])
            latest_file = self.RESULTS_DIR / f"{mode}_benchmarks_latest.json"
            merged_results = []
            if latest_file.exists():
                try:
                    with open(latest_file) as f:
                        prev_data = json.load(f)
                    merged_results = prev_data.get("results", [])
                except Exception as e:
                    print(f"[benchmark] Warning: failed to load previous latest file: {e}")

            current_time = time.strftime("%Y-%m-%dT%H:%M:%S")
            for new_model in all_results["results"]:
                model_found = False
                for prev_model in merged_results:
                    if prev_model.get("model") == new_model["model"]:
                        for cat in [
                            "category_coding",
                            "category_reasoning",
                            "category_instruction",
                            "category_creative",
                            "category_home_automation",
                            "category_knowledge",
                            "category_mmlu_pro",
                            "category_gpqa_diamond",
                            "category_hle",
                            "category_math_hard",
                            "category_ifeval",
                            "category_gamedev",
                            "category_appdev",
                            "category_linux_admin",
                            "category_webdev",
                            "category_database",
                            "category_cpp",
                            "category_java",
                            "category_debugging",
                            "category_logic",
                            "category_retrogames",
                            "category_mobilegames",
                            "category_threedprint",
                            "category_languages",
                            "category_tvdev",
                            "category_uiux",
                            "category_office",
                            "category_life",
                            "category_biblical",
                            "category_metacog",
                            "category_frontier_diagnostics",
                        ]:
                            if cat in new_model:
                                if cat not in prev_model:
                                    prev_model[cat] = new_model[cat]
                                    for t in prev_model[cat].get("tests", []):
                                        t["last_run"] = current_time
                                else:
                                    prev_tests = prev_model[cat].get("tests", [])
                                    new_tests = new_model[cat].get("tests", [])
                                    test_map = {t["test_id"]: t for t in prev_tests}
                                    for nt in new_tests:
                                        nt["last_run"] = current_time
                                        test_map[nt["test_id"]] = nt
                                    prev_model[cat]["tests"] = list(test_map.values())
                                    prev_model[cat]["tests_run"] = len(prev_model[cat]["tests"])
                                    prev_model[cat]["tests_passed"] = sum(
                                        1 for t in prev_model[cat]["tests"] if t.get("success")
                                    )
                        if "performance_metrics" in new_model:
                            prev_model["performance_metrics"] = new_model["performance_metrics"]
                            prev_model["performance_metrics"]["last_run"] = current_time
                        model_found = True
                        break
                if not model_found:
                    for cat in [
                        "category_coding",
                        "category_reasoning",
                        "category_instruction",
                        "category_creative",
                        "category_home_automation",
                        "category_knowledge",
                        "category_mmlu_pro",
                        "category_gpqa_diamond",
                        "category_hle",
                        "category_math_hard",
                        "category_ifeval",
                        "category_gamedev",
                        "category_appdev",
                        "category_linux_admin",
                        "category_webdev",
                        "category_database",
                        "category_cpp",
                        "category_java",
                        "category_debugging",
                        "category_logic",
                        "category_retrogames",
                        "category_mobilegames",
                        "category_threedprint",
                        "category_languages",
                        "category_tvdev",
                        "category_uiux",
                        "category_office",
                        "category_life",
                        "category_biblical",
                        "category_frontier_diagnostics",
                    ]:
                        if cat in new_model:
                            for nt in new_model[cat].get("tests", []):
                                nt["last_run"] = current_time
                    if "performance_metrics" in new_model:
                        new_model["performance_metrics"]["last_run"] = current_time
                    merged_results.append(new_model)

            all_results["results"] = merged_results

            # Timestamped run file records ONLY the models benchmarked in this run.
            run_results = run_only_results if run_only_results else list(all_results["results"])
            save_file = (
                self.RESULTS_DIR
                / f"benchmarks_{time.strftime('%Y%m%d_%H%M%S')}_{mode}_{'proxy' if use_proxy else 'direct'}.json"
            )
            run_snapshot = dict(all_results)
            run_snapshot["results"] = run_results
            with open(save_file, "w") as f:
                json.dump(run_snapshot, f, indent=2, default=str)

            with open(latest_file, "w") as f:
                json.dump(all_results, f, indent=2, default=str)

            print(f"\n{'=' * 80}")
            print("BENCHMARKING COMPLETE!")
            print(f"Results saved to: {save_file}")
            print(f"Merged history saved to: {latest_file}")
            print(f"{'=' * 80}")
            all_results["saved_as"] = str(save_file)

        # Emit benchmark_complete event
        if progress_callback:
            try:
                import inspect

                all_results["status"] = "completed"
                if inspect.iscoroutinefunction(progress_callback):
                    await progress_callback("benchmark_complete", all_results)
                else:
                    progress_callback("benchmark_complete", all_results)
            except Exception as e:
                print(f"Callback error: {e}")

        return all_results

    def run_optimization_pipeline(self, models: list[str]):
        print("=" * 80)
        print("LLM MODEL OPTIMIZATION PIPELINE")
        print(f"Testing models: {models}")
        print("=" * 80)

        direct_results = asyncio.run(self.run_model_benchmarks(models, use_proxy=False, mode="all"))
        proxy_results = asyncio.run(self.run_model_benchmarks(models, use_proxy=True, mode="all"))

        print("\n" + "=" * 80)
        print("LIVE RESULTS DISPLAY")
        print("=" * 80)
        self._display_live_results(direct_results)
        self._display_live_results(proxy_results)
        return {"direct_results": direct_results, "proxy_results": proxy_results}


async def main():
    import argparse

    parser = argparse.ArgumentParser(description="Multi-Container LLM Benchmarking Suite")
    parser.add_argument("models", nargs="?", help="Comma-separated list of models to benchmark")
    parser.add_argument(
        "--mode",
        choices=["functional", "performance", "all"],
        default="all",
        help="Phase mode: functional verification, performance testing, or both.",
    )
    parser.add_argument("--type", choices=["proxy", "direct", "both"], default="both", help="Endpoint target type.")

    args = parser.parse_args()

    suite = LLMModelBenchmark()

    models = []
    if args.models:
        models = [m.strip() for m in args.models.split(",") if m.strip()]
    else:
        print("\nDiscovering available models...")
        models = await suite.discover_all_models()

    if not models:
        models = suite._get_fallback_models()

    print(f"\nModels to benchmark: {models}")
    print(f"Mode: {args.mode.upper()}")

    if args.type == "proxy":
        await suite.run_model_benchmarks(models, use_proxy=True, mode=args.mode)
    elif args.type == "direct":
        await suite.run_model_benchmarks(models, use_proxy=False, mode=args.mode)
    else:
        await suite.run_model_benchmarks(models, use_proxy=True, mode=args.mode)
        await suite.run_model_benchmarks(models, use_proxy=False, mode=args.mode)

    print("\n" + "=" * 80)
    print("BENCHMARKING COMPLETE")
    print("Check data/llm_benchmarks/ for detailed results")
    print("=" * 80)


if __name__ == "__main__":
    if len(sys.argv) == 1 and sys.stdin.isatty():
        print("1. Run Functional Correctness Suite")
        print("2. Run Performance Footprint Suite")
        print("3. Run Both Suites")
        choice = input("Enter choice (1/2/3): ").strip()
        mode_map = {"1": "functional", "2": "performance", "3": "all"}
        mode = mode_map.get(choice, "all")

        asyncio.run(
            LLMModelBenchmark().run_model_benchmarks(
                models=LLMModelBenchmark()._get_fallback_models(), use_proxy=True, mode=mode
            )
        )
    else:
        asyncio.run(main())
