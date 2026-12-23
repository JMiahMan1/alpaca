#!/usr/bin/env python3
"""
SharedLLM validation and benchmarking suite.
Evaluates LLM models (both local GPU and online providers) based on Jarvis / SharedLLM task patterns:
1. FastPath Intent Routing (HA Smart Lights, Geo/Location, Music Assistant, Climate, Raven Mission Dispatch)
2. Librarian Tool Use & Structured JSON Parameters (Nextcloud, RAG Knowledge Search, Geo-fence, Media)
3. Raven Autonomous Coding (MultiTenantLock Redis distributed lock, Async FastAPI routers, Self-healing bug fixes)
4. Raven Mission Planning & Reflection (DAG plan generation, Music Assistant stream troubleshooting)
5. Context Retention & Needle-in-a-Haystack verification
"""

import ast
import asyncio
import importlib
import json
import os
import re
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx

sys.path.append(str(Path(__file__).resolve().parent.parent))
import context_awareness

# Per-model / benchmark-level reasoning settings resolve from the model profile
# (models.ini section / {alias}.profile.json) and the [benchmark] default
# section. No budget configured -> thinking off, no reasoning_budget sent.
from llm_benchmark_suite import (
    PHASE2_THINKING_HEADROOM,
    _effective_reasoning_budget,
    _effective_thinking,
    _model_sampling_options,
    _model_temperature,
)
from online_providers import (
    LEARNING_POLICY_SHARED,
    build_provenance,
    make_run_id,
    make_source_record_id,
    online_model_provider,
    utc_timestamp,
)
from web.thermal import ThermalAbortError, ThermalWatchdog

# Per-chunk stream timeouts: read applies to the gap BETWEEN stream lines, not
# total request time. Large prompts (15k+ tokens) plus slow generation can run
# for many minutes; a hard non-streaming deadline kills healthy requests while
# llama-server is still generating (observed as "Connection handling canceled").
_STREAM_TIMEOUT = httpx.Timeout(connect=10.0, read=600.0, write=60.0, pool=10.0)

#: Thinking headroom used when a model has thinking enabled but no configured
#: reasoning budget and no per-test estimate (a profile may set
#: ``"thinking": true`` alone). A model that reasons whether or not it is asked
#: to (Inkling 2 Mini, lfm2.5) otherwise spends the whole 100-300 token answer
#: cap inside the reasoning stream and returns empty content.
DEFAULT_THINKING_HEADROOM = 1024


async def _read_chat_stream(resp: httpx.Response, watchdog: Any = None, on_token: Any = None) -> dict:
    """Accumulate an Ollama-style NDJSON /api/chat stream into text + final metrics."""
    parts: list[str] = []
    think_parts: list[str] = []
    final: dict[str, Any] = {}
    fired = False
    async for line in resp.aiter_lines():
        if watchdog is not None:
            try:
                await watchdog.heartbeat()
            except ThermalAbortError:
                break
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
            if on_token is not None and not fired:
                fired = True
                on_token()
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
        "thermal_abort": bool(getattr(watchdog, "aborted", False)) and watchdog is not None,
    }


async def _read_generate_stream(resp: httpx.Response, watchdog: Any = None, on_token: Any = None) -> dict:
    """Accumulate an Ollama-style NDJSON /api/generate stream into text + final metrics."""
    parts: list[str] = []
    think_parts: list[str] = []
    final: dict[str, Any] = {}
    fired = False
    async for line in resp.aiter_lines():
        if watchdog is not None:
            try:
                await watchdog.heartbeat()
            except ThermalAbortError:
                break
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
            if on_token is not None and not fired:
                fired = True
                on_token()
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
        "thermal_abort": watchdog is not None and bool(getattr(watchdog, "aborted", False)),
    }


_THINKING_PATTERNS = [
    re.compile(r"<(think|thinking)>[\s\S]*?</\1>", re.IGNORECASE | re.DOTALL),
    # The gateway's prose marker is a *leading* delimiter: a reasoning preamble
    # that opens the response and is closed by ``response``. It must be anchored
    # to the start of the text. Unanchored, " thinking" ... " response" matches
    # two ordinary English words anywhere in an answer and deletes everything
    # between them -- measured destroying a correct logic_knights conclusion into
    # "A is is that A is a knight.", and leaving just whitespace ("\\n") when the
    # word "response" fell near the end, which graded 0 on a right answer.
    # Requiring the preamble to *lead* preserves the gateway's shape while making
    # prose inside an answer untouchable; both markers are case-insensitive so the
    # old lowercase-only luck no longer decides whether text survives.
    re.compile(r"\A\s*thinking\b[\s\S]*?\bresponse\b", re.IGNORECASE | re.DOTALL),
]

# Canonical downstream SharedLLM tool names (ALLOWED_TOOLS in the gateway's
# agent_loop plus the household tool_registry tables). The benchmark grades
# whether a model's structured tool call resolves to one of these, mirroring
# the app's own resolution tiers.
_CANONICAL_TOOLS = {
    "lightcontrolrequest",
    "mediaplayrequest",
    "mediatransportrequest",
    "mediastatusrequest",
    "tvcastrequest",
    "videoplayrequest",
    "climaterequest",
    "securityrequest",
    "announcementrequest",
    "haservicerequest",
    "calendarrequest",
    "noterequest",
    "timerrequest",
    "todolistrequest",
    "talkrequest",
    "websearchrequest",
    "webreadrequest",
    "webscraperrequest",
    "codesearchrequest",
    "dockerlogsrequest",
    "gitoperationrequest",
    "deploymentrequest",
    "capabilityindexrequest",
    "volumeinventoryrequest",
    "workspacefilereadrequest",
    "workspacefilewriterequest",
    "workspacefilepatchrequest",
    "workspacelintrequest",
    "workspacesearchrequest",
    "workspaceshellrequest",
    "storagefilereadrequest",
    "storagefilewriterequest",
    "storagelistrequest",
    "workspacebootstraprequest",
    "workspacecreaterequest",
    "workspacesettingsupdaterequest",
    "systemlearningrequest",
    "discoverysyncrequest",
    "storageindexrequest",
    "dockercomposerequest",
    "identityrequest",
    "identitymanagerequest",
    "controlplanerequest",
    "restart_service",
    "audiobookshelfrequest",
    "llminforequest",
    "contextsearchrequest",
    "haconfigrequest",
    "entitysearchrequest",
    "logbookrequest",
    "executionlogrequest",
    "documentbroadcastrequest",
    "nightmoderequest",
    "ttsrequest",
    "sttrequest",
    "storagetexttorequest",
    "audiobookregeneraterequest",
    "ghrequest",
    "ravenrecallrequest",
    "ravenmissionrequest",
    "workspaceportexposerequest",
    "imagegenerationrequest",
    "imageeditrequest",
    "ocrrequest",
    "redisinspectrequest",
    # Raven's audio/identity surface (alpaca-side Podcast Studio + speaker ID).
    "podcastrenderrequest",
    "speakeridentifyrequest",
    "listvoicesrequest",
    # Downstream tools that were advertised in _RAVEN_TOOL_TABLE but absent
    # from ALLOWED_TOOLS, so the gateway's fuzzy matcher was routing them by
    # accident rather than by name.
    "networkdevicescanrequest",
    # Added downstream in caceff9e ("face-preserve generation, a capability
    # probe"): the gateway advertises a capability probe alongside the image
    # tools, so a model answering "what can you do?" names this and the grader
    # has to recognise it.
    "aicapabilitiesrequest",
    "storagetexttoaudiorequest",
    # Added downstream since: scripture lookup, the Calibre library, browser
    # automation, household chores and meal plans.
    "biblerequest",
    "calibrerequest",
    "browserautomationrequest",
    "chorerequest",
    "mealplanrequest",
    # Added downstream since: the night-light control surface and the workspace
    # browse/exec dispatch routes joined the gateway's vocabulary.
    "nightlightrequest",
    "workspacebrowserequest",
    # Cross-harness delegation, mission control and household tools added in
    # SharedLLM v3. The voice assistant hands long work to Raven, Raven hands
    # research to subagents/lookup, and location/garden tools are first-class
    # rather than routed through generic HA service calls.
    "delegateravenrequest",
    "delegateworkspacerequest",
    "delegatelookuprequest",
    "delegatesubagentrequest",
    "delegatenotifyrequest",
    "missionobjectivesrequest",
    "missioncompleterequest",
    "locationrequest",
    "dropinrequest",
    "workspacelistrequest",
    "gardensummary",
    "gardenlogcare",
    "gardenlogharvest",
    "gardenplansuggest",
    "gardenpreservationguide",
    "gardenrecipematches",
    # Raven tools advertised in _RAVEN_TOOL_TABLE (tool_registry.py) but not
    # listed in ALLOWED_TOOLS. Without copies here a model naming either one
    # falls through to difflib and can be graded against the wrong tool.
    "multifileeditrequest",
    "sourcequoterequest",
}

# Tier-2 regex aliases mirroring the app (agent_loop.py lines ~3690-3735).
_TOOL_REGEX_ALIASES = [
    # SharedLLM v3: cross-harness delegation, mission control, household and
    # garden tools. These specific aliases lead the table so that, for example,
    # "RavenMissionComplete" is not swallowed by the older Raven-mission alias.
    (re.compile(r".*delegate.*raven.*"), "delegateravenrequest"),
    (re.compile(r".*delegate.*workspace.*"), "delegateworkspacerequest"),
    (re.compile(r".*delegate.*lookup.*"), "delegatelookuprequest"),
    (re.compile(r".*delegate.*subagent.*"), "delegatesubagentrequest"),
    (re.compile(r".*delegate.*notify.*"), "delegatenotifyrequest"),
    (re.compile(r".*mission.*objective.*"), "missionobjectivesrequest"),
    (re.compile(r".*mission.*complete.*"), "missioncompleterequest"),
    (re.compile(r".*location.*"), "locationrequest"),
    (re.compile(r".*bible.*"), "biblerequest"),
    (re.compile(r".*chore.*"), "chorerequest"),
    (re.compile(r".*meal.*plan.*"), "mealplanrequest"),
    (re.compile(r".*garden.*summary.*"), "gardensummary"),
    (re.compile(r".*drop.*in.*"), "dropinrequest"),
    (re.compile(r".*workspace.*list.*"), "workspacelistrequest"),
    (re.compile(r".*light.*control.*"), "lightcontrolrequest"),
    (re.compile(r".*media.*\bplay\b.*"), "mediaplayrequest"),
    (re.compile(r".*media.*transport.*"), "mediatransportrequest"),
    (re.compile(r".*media.*status.*"), "mediastatusrequest"),
    (re.compile(r".*tv.*cast.*"), "tvcastrequest"),
    (re.compile(r".*video.*play.*"), "videoplayrequest"),
    (re.compile(r".*climate.*"), "climaterequest"),
    (re.compile(r".*announce.*"), "announcementrequest"),
    (re.compile(r".*ha.*service.*"), "haservicerequest"),
    (re.compile(r".*calendar.*"), "calendarrequest"),
    (re.compile(r".*note.*create.*"), "noterequest"),
    (re.compile(r".*timer.*"), "timerrequest"),
    (re.compile(r".*talk.*"), "talkrequest"),
    (re.compile(r".*web.*search.*"), "websearchrequest"),
    (re.compile(r".*web.*read.*"), "webreadrequest"),
    (re.compile(r".*source.*quote.*"), "sourcequoterequest"),
    (re.compile(r".*web.*scrap.*"), "webscraperrequest"),
    (re.compile(r".*code.*search.*"), "codesearchrequest"),
    (re.compile(r".*docker.*log.*"), "dockerlogsrequest"),
    (re.compile(r".*git.*"), "gitoperationrequest"),
    (re.compile(r".*deploy.*"), "deploymentrequest"),
    (re.compile(r".*workspace.*read.*"), "workspacefilereadrequest"),
    (re.compile(r".*workspace.*write.*"), "workspacefilewriterequest"),
    (re.compile(r".*workspace.*patch.*"), "workspacefilepatchrequest"),
    (re.compile(r".*multi.*file.*edit.*"), "multifileeditrequest"),
    (re.compile(r".*workspace.*lint.*"), "workspacelintrequest"),
    (re.compile(r".*workspace.*search.*"), "workspacesearchrequest"),
    (re.compile(r".*workspace.*shell.*"), "workspaceshellrequest"),
    (re.compile(r".*storage.*list.*"), "storagelistrequest"),
    (re.compile(r".*storage.*read.*"), "storagefilereadrequest"),
    (re.compile(r".*storage.*write.*"), "storagefilewriterequest"),
    (re.compile(r".*context.*search.*"), "contextsearchrequest"),
    (re.compile(r".*rag.*"), "contextsearchrequest"),
    (re.compile(r".*image.*gen.*"), "imagegenerationrequest"),
    (re.compile(r".*image.*edit.*"), "imageeditrequest"),
    (re.compile(r".*ocr.*"), "ocrrequest"),
    (re.compile(r".*sd.*gen.*"), "imagegenerationrequest"),
    (re.compile(r".*ai.*capabilit.*"), "aicapabilitiesrequest"),
    (re.compile(r".*capabilit.*ai.*"), "aicapabilitiesrequest"),
    (re.compile(r".*raven.*mission.*"), "ravenmissionrequest"),
    (re.compile(r".*redis.*inspect.*"), "redisinspectrequest"),
    (re.compile(r".*podcast.*render.*"), "podcastrenderrequest"),
    (re.compile(r".*podcast.*"), "podcastrenderrequest"),
    (re.compile(r".*speaker.*ident.*"), "speakeridentifyrequest"),
    (re.compile(r".*identify.*speaker.*"), "speakeridentifyrequest"),
    (re.compile(r".*list.*voices.*"), "listvoicesrequest"),
    (re.compile(r".*voices?.*list.*"), "listvoicesrequest"),
    (re.compile(r".*network.*scan.*"), "networkdevicescanrequest"),
    (re.compile(r".*text.*to.*audio.*"), "storagetexttoaudiorequest"),
    (re.compile(r".*control.*plane.*"), "controlplanerequest"),
    (re.compile(r".*restart.*service.*"), "restart_service"),
    (re.compile(r".*identity.*"), "identityrequest"),
    (re.compile(r".*tts.*"), "ttsrequest"),
    (re.compile(r".*stt.*"), "sttrequest"),
    (re.compile(r".*git.*status.*"), "gitoperationrequest"),
]


# Mirrors SharedLLM's surgical patch format in
# services/gateway/trainer/selffix.py: one SEARCH block, one separator, one
# REPLACE block. selffix requires exactly one match and rejects an empty search.
_SEARCH_REPLACE_BLOCK = re.compile(
    r"<<<SEARCH[ \t]*\r?\n(.*?)\r?\n===[ \t]*\r?\n(.*?)\r?\n>>>REPLACE",
    re.DOTALL,
)

# Lenient variant: some models close the SEARCH section with ``>>>REPLACE``
# instead of the requested ``===`` separator. The intent is unambiguous, and
# the patched code is still verified behaviorally, so accept that shape rather
# than failing a correct fix on formatting alone.
_SEARCH_REPLACE_BLOCK_ALT = re.compile(
    r"<<<SEARCH[ \t]*\r?\n(.*?)\r?\n>>>REPLACE[ \t]*\r?\n(.*?)(?=\r?\n<<<(?:END|FILE:)|\Z)",
    re.DOTALL,
)

# Another common shape keeps the ``===`` separator, repeats a ``>>>REPLACE``
# marker on the next line, and closes the block with a bare ``>>>`` line.
_SEARCH_REPLACE_BLOCK_SEP_AND_MARKER = re.compile(
    r"<<<SEARCH[ \t]*\r?\n(.*?)\r?\n===[ \t]*\r?\n>>>REPLACE[ \t]*\r?\n(.*?)\r?\n>>>[ \t]*(?=\r?\n|$)",
    re.DOTALL,
)

# Another common shape keeps the ``===`` separator but closes the block with a
# bare ``>>>`` line instead of ``>>>REPLACE``. The intent is unambiguous and the
# patched file is still syntax-checked and behaviorally verified, so accept it.
_SEARCH_REPLACE_BLOCK_BARE_END = re.compile(
    r"<<<SEARCH[ \t]*\r?\n(.*?)\r?\n===[ \t]*\r?\n(.*?)\r?\n>>>[ \t]*(?=\r?\n|$)",
    re.DOTALL,
)


def _extract_patch_blocks(section: str) -> list[tuple[str, str]]:
    """Return SEARCH/REPLACE pairs from a section, canonical form first."""
    matches = _SEARCH_REPLACE_BLOCK_SEP_AND_MARKER.findall(section)
    if matches:
        return matches
    matches = _SEARCH_REPLACE_BLOCK.findall(section)
    if matches:
        return matches
    matches = _SEARCH_REPLACE_BLOCK_ALT.findall(section)
    if matches:
        return matches
    return _SEARCH_REPLACE_BLOCK_BARE_END.findall(section)


# Functional-code grading executes model-written code, so it is restricted to a
# pure-safe subset of the stdlib. A task may whitelist a few modules (``json``,
# ``re``, ...); these roots are refused even when a task names them.
_FORBIDDEN_MODULE_ROOTS = frozenset(
    {
        "os",
        "sys",
        "subprocess",
        "pathlib",
        "socket",
        "builtins",
        "importlib",
        "shutil",
        "http",
        "urllib",
    }
)

#: Modules that are pure-safe to import in generated code. A task whitelist is
#: intersected with this set, so a task can never enable a process/network
#: module even if its own list names one.
_SAFE_MODULE_ROOTS = frozenset(
    {
        "__future__",
        "asyncio",
        "collections",
        "contextvars",
        "dataclasses",
        "datetime",
        "functools",
        "json",
        "math",
        "random",
        "re",
        "typing",
        "zoneinfo",
    }
)

#: Names that may never be read or called by generated code. ``__import__`` is
#: supplied only through a wrapper that checks the task's whitelist.
_FORBIDDEN_NAMES = frozenset(
    {"__builtins__", "__import__", "__loader__", "__spec__", "eval", "exec", "open", "compile"}
)

#: Dunder attributes that are harmless to read; every other dunder attribute is
#: refused (``__class__`` / ``__globals__`` are the usual sandbox escapes).
_ALLOWED_DUNDER_ATTRIBUTES = frozenset({"__init__", "__name__", "__doc__"})


def _resolve_tool_name(raw: str) -> str:
    """Resolve a model-emitted tool name to a canonical <x>request tool.

    Mirrors the downstream app's tiered resolution: exact match against the
    canonical set, then regex aliases, then fuzzy ``difflib`` closest match.
    Returns the empty string when nothing resolves.
    """
    if not raw:
        return ""
    name = str(raw).strip().strip("'\"")
    lower = name.lower()
    # Exact canonical names are compared with whitespace and underscores
    # removed so PascalCase/snake_case emissions ("DelegateRavenRequest",
    # "BibleRequest", "garden_summary") resolve before any alias or fuzzy tier.
    # Keep the raw exact check too: a few canonical tools (restart_service)
    # intentionally contain an underscore.
    normalized = re.sub(r"[\s_]+", "", lower)
    if name in _CANONICAL_TOOLS:
        return name
    if normalized in _CANONICAL_TOOLS:
        return normalized
    if "__" in name:
        return ""
    for pattern, canonical in _TOOL_REGEX_ALIASES:
        if pattern.match(lower):
            return canonical
    import difflib

    close = difflib.get_close_matches(normalized, sorted(_CANONICAL_TOOLS), n=1, cutoff=0.6)
    return close[0] if close else ""


# A second SEARCH/REPLACE format: SharedLLM's trainer can patch several named
# files in one response, each introduced by a <<<FILE: name>>> marker.
_FILE_MARKER = re.compile(r"<<<FILE:\s*([A-Za-z0-9_./-]+)\s*>>>[ \t]*\r?\n")


def _normalize_scripture(text: Any) -> str:
    """Normalise whitespace only, so a quoted verse stays word-for-word."""
    return re.sub(r"\s+", " ", str(text or "")).strip()


#: KJV John 1:1-12, used both in the prompt and by the deterministic grader.
_GAUNTLET_JOHN_1_12 = {
    "1": "In the beginning was the Word, and the Word was with God, and the Word was God.",
    "2": "The same was in the beginning with God.",
    "3": "All things were made by him; and without him was not any thing made that was made.",
    "4": "In him was life; and the life was the light of men.",
    "5": "And the light shineth in darkness; and the darkness comprehended it not.",
    "6": "There was a man sent from God, whose name was John.",
    "7": "The same came for a witness, to bear witness of the Light, that all men through him might believe.",
    "8": "He was not that Light, but was sent to bear witness of that Light.",
    "9": "That was the true Light, which lighteth every man that cometh into the world.",
    "10": "He was in the world, and the world was made by him, and the world knew him not.",
    "11": "He came unto his own, and his own received him not.",
    "12": (
        "But as many as received him, to them gave he power to become the sons of God, "
        "even to them that believe on his name:"
    ),
}


def _gauntlet_filler(tag: str, count: int = 560) -> list[str]:
    """Deterministic background log lines for the long-context needle task."""
    return [
        f"2026-11-{4 + (i % 40) // 20:02d}T{i % 24:02d}:{i % 60:02d}:{(i * 7) % 60:02d}Z "
        f"{tag}/stream/{i % 17:02d}/event seq={i:05d} value={(i * 37) % 9973} "
        f"status={'ok' if i % 7 else 'retry'} node=host-{i % 13:02d} "
        f"digest={tag[:2]}{i * 2654435761 % 10000000000:010d} note=routine telemetry, no action needed"
        for i in range(count)
    ]


def _gauntlet_needle_prompt() -> str:
    """Build a ~16K-token log with three needles restated at different depths."""
    lines = _gauntlet_filler("northwind")
    needles = {
        18: "MEMO N-ALPHA id=ATLAS-7734 owner=priya access_code=GATE-1188 scope=recovery",
        46: "MEMO N-BETA id=BOREAL-2260 owner=jonah access_code=GATE-3317 scope=recovery",
        74: "MEMO N-GAMMA id=CINDER-9102 owner=michele access_code=GATE-7714 scope=recovery",
        250: "CORRECTION N-ALPHA id=ATLAS-7734 access_code=GATE-6607 effective=2026-11-12T09:00Z",
        278: "CORRECTION N-BETA id=BOREAL-2260 access_code=GATE-4109 effective=2026-11-12T09:00Z",
        306: "CORRECTION N-GAMMA id=CINDER-9102 access_code=GATE-8820 effective=2026-11-12T09:00Z",
        500: (
            "FINAL CORRECTION (SUPERSEDES ALL EARLIER ENTRIES) N-ALPHA id=ATLAS-7734 "
            "access_code=GATE-9042 effective=2026-11-20T08:00Z"
        ),
        528: (
            "FINAL CORRECTION (SUPERSEDES ALL EARLIER ENTRIES) N-BETA id=BOREAL-2260 "
            "access_code=GATE-5528 effective=2026-11-20T08:00Z"
        ),
        556: (
            "FINAL CORRECTION (SUPERSEDES ALL EARLIER ENTRIES) N-GAMMA id=CINDER-9102 "
            "access_code=GATE-3361 effective=2026-11-20T08:00Z"
        ),
    }
    for index, needle in needles.items():
        lines[index] = needle
    body = "\n".join(lines)
    return (
        "Read the following operations log carefully. Several records were corrected later; "
        "the newest correction for a given id supersedes every earlier code.\n\n"
        f"{body}\n\n"
        "Question: what is the CURRENT access_code for each of N-ALPHA (ATLAS-7734), "
        "N-BETA (BOREAL-2260) and N-GAMMA (CINDER-9102)?\n"
        'Output ONLY a JSON object with keys "n_alpha", "n_beta", "n_gamma", each holding '
        "the exact code string. Do not give intermediate codes."
    )


def _gauntlet_websocket_module() -> tuple[str, int]:
    """Return a numbered-source-ready module and the heartbeat assignment line."""
    header = '''"""Invented websocket relay client (fixture for a code-reading check)."""
from dataclasses import dataclass, field
from typing import Any


@dataclass
class RelayClient:
    """A small relay client with profile-driven transport timing."""

    url: str
    token: str
    reconnect_attempts: int = 3
    heartbeat_interval_s: int = 5
    pong_timeout_s: int = 2
    headers: dict[str, str] = field(default_factory=dict)
    last_pong_s: float = 0.0

    def configure(self, profile: str) -> None:
        """Apply the timing values from ``profile``."""
        self.token = profile
        self.heartbeat_interval_s = 24
        self.pong_timeout_s = self.heartbeat_interval_s // 2
        self.reconnect_attempts = 5

'''
    padding = "\n".join(
        f"    def _padding_{i:02d}(self, value: Any) -> Any:\n"
        f'        """Bookkeeping helper {i:02d}, unrelated to transport timing."""\n'
        f"        local = value\n"
        f"        local = (local, {i})\n"
        f"        return local[0]\n"
        for i in range(48)
    )
    footer = '''    def describe(self) -> str:
        return f"{self.url}:{self.heartbeat_interval_s}/{self.pong_timeout_s}"
'''
    module = header + padding + footer
    line = next(
        number
        for number, text in enumerate(module.splitlines(), 1)
        if text.strip() == "self.heartbeat_interval_s = 24"
    )
    return module, line


def _gauntlet_numbered(text: str) -> str:
    """Prefix every source line with its 1-based line number."""
    return "\n".join(f"{number:>4} | {line}" for number, line in enumerate(text.splitlines(), 1))


def _gauntlet_traceback_fixture() -> dict[str, Any]:
    """Build a three-file traceback whose root cause is a computed source line.

    The failure is internally consistent end to end: ``server.py`` holds a
    config with no ``network`` entry, ``middleware.py`` calls
    ``config.get("network")`` (which yields None) and passes it on, and
    ``config_loader.py`` subscripts that None without guarding for it. The
    root cause is the ``middleware.py`` line that produces and passes the bad
    value - not ``config_loader.py``, where the crash only surfaces, and not
    the outermost ``server.py`` frame.
    """
    config_lines = ['"""Configuration loader."""', "", "def load_timeout(payload):"]
    config_lines.extend(f"    # validation step {index}: reserved for schema checks" for index in range(36))
    config_lines.append('    return payload["timeout"]')
    error_line = len(config_lines)

    middleware_lines = ['"""Request middleware."""', "", "", "def timeout_for(config):"]
    middleware_lines.extend(
        f"    # middleware step {index}: reserved for policy checks" for index in range(20)
    )
    middleware_lines.append('    return load_timeout(config.get("network"))')
    root_line = len(middleware_lines)

    server_lines = [
        '"""Server entry point."""',
        "",
        'CONFIG = {"host": "localhost", "port": 8080}',
        "",
        "def handle():",
        "    return timeout_for(CONFIG)",
    ]
    entry_line = len(server_lines)

    #: The line whose text each traceback frame must quote. Computed, never
    #: hand-typed, so the traceback can never disagree with the sources.
    frames = [
        ("server.py", entry_line, server_lines[entry_line - 1]),
        ("middleware.py", root_line, middleware_lines[root_line - 1]),
        ("config_loader.py", error_line, config_lines[error_line - 1]),
    ]
    traceback = "\n".join(
        ["Traceback (most recent call last):"]
        + [
            line
            for name, number, text in frames
            for line in (
                f'  File "{name}", line {number}, in '
                + ("handle" if name == "server.py" else "timeout_for" if name == "middleware.py" else "load_timeout"),
                f"    {text.strip()}",
            )
        ]
        + ["TypeError: 'NoneType' object is not subscriptable"]
    )
    return {
        "sources": {
            "config_loader.py": _gauntlet_numbered("\n".join(config_lines)),
            "middleware.py": _gauntlet_numbered("\n".join(middleware_lines)),
            "server.py": _gauntlet_numbered("\n".join(server_lines)),
        },
        "traceback": traceback,
        "file": "middleware.py",
        "line": root_line,
        "error_file": "config_loader.py",
        "error_line": error_line,
    }


_DAILY_DOT_GAME_HTML = (
    "<!doctype html>\n<html>\n<head>\n"
    '  <meta name="viewport" content="width=device-width, initial-scale=1">\n'
    "  <title>Click the Dot</title>\n</head>\n<body>\n"
    '  <h1 id="score">Score: 0</h1>\n'
    '  <div id="dot">.</div>\n'
    '  <button id="restart" onclick="restart()">Restart</button>\n'
    "  <script>\n"
    "    var score = 0;\n"
    '    function render() { document.getElementById("score").textContent = "Score: " + score; }\n'
    "    function bump() { score = score + 1; render(); }\n"
    "    function restart() { render(); }\n"
    '    var el = document.getElementById("dot");\n'
    '    el.addEventListener("click", function () { bump(); });\n'
    '    el.addEventListener("touchstart", function (e) { e.preventDefault(); bump(); });\n'
    "  </script>\n</body>\n</html>\n"
)

_DAILY_SPACE_INVADERS_HTML = (
    "<!doctype html>\n<html>\n<head>\n"
    '  <meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">\n'
    "  <title>Space Invaders</title>\n"
    "  <style>html,body{margin:0;overflow:hidden;touch-action:none;background:#05060f}</style>\n"
    "</head>\n<body>\n"
    '  <canvas id="game"></canvas>\n'
    '  <div id="hud">Score: <span id="score">0</span> - Best: <span id="best">0</span></div>\n'
    "  <script>\n"
    "    var canvas = document.getElementById('game');\n"
    "    var ctx = canvas.getContext('2d');\n"
    "    var W = innerWidth, H = innerHeight;\n"
    "    var score = 0, best = +(localStorage.getItem('si-best') || 0);\n"
    "    var runId = 'run-' + Date.now();\n"
    "    var paused = false, over = false;\n"
    "    var invaderSpeed = 40;\n"
    "    var invaders = [];\n"
    "    for (var r = 0; r < 5; r++) for (var c = 0; c < 8; c++) {\n"
    "      invaders.push({ x: 40 + c * 46, y: 60 + r * 34, vx: invaderSpeed });\n"
    "    }\n"
    "    function resize() { W = innerWidth; H = innerHeight; canvas.width = W; canvas.height = H; }\n"
    "    addEventListener('resize', resize); resize();\n"
    "    function moveInvaders(dt) {\n"
    "      // BUG: the formation drifts off the right edge instead of reversing,\n"
    "      // dropping and speeding up. Fix this function only.\n"
    "      for (var i = 0; i < invaders.length; i++) {\n"
    "        invaders[i].x += invaders[i].vx * dt;\n"
    "      }\n"
    "    }\n"
    "    function draw() {\n"
    "      ctx.fillStyle = '#05060f'; ctx.fillRect(0, 0, W, H);\n"
    "      ctx.fillStyle = '#7cf3ff';\n"
    "      for (var i = 0; i < invaders.length; i++) ctx.fillRect(invaders[i].x, invaders[i].y, 24, 18);\n"
    "      ctx.fillStyle = '#fff'; ctx.font = '16px sans-serif'; ctx.fillText('Score: ' + score, 16, H - 24);\n"
    "    }\n"
    "    function endRun() {\n"
    "      if (over) return; over = true;\n"
    "      if (score > best) { best = score; localStorage.setItem('si-best', best); }\n"
    "      window.parent.postMessage({ source: 'arcade-game', type: 'score', score: score, run_id: runId }, '*');\n"
    "      document.getElementById('best').textContent = best;\n"
    "    }\n"
    "    window.parent.postMessage({ source: 'arcade-game', type: 'ready', bridge: 1 }, '*');\n"
    "    document.addEventListener('visibilitychange', function () { paused = document.hidden; });\n"
    "    canvas.addEventListener('touchstart', function (e) { e.preventDefault(); if (over) { over = false; score = 0; runId = 'run-' + Date.now(); } });\n"
    "    var last = performance.now();\n"
    "    function loop(now) {\n"
    "      var dt = Math.min(0.05, (now - last) / 1000); last = now;\n"
    "      if (!paused && !over) moveInvaders(dt);\n"
    "      draw(); requestAnimationFrame(loop);\n"
    "    }\n"
    "    requestAnimationFrame(loop);\n"
    "  </script>\n</body>\n</html>\n"
)


class SharedLLMModelBenchmark:
    """
    Validation benchmark harness based on SharedLLM tasks, AST code parsing,
    structured JSON validation, and multi-provider execution.
    """

    def __init__(self):
        # Read endpoints from environment or use proxy default
        ollama_env = os.getenv("OLLAMA_SERVER_URLS", "")
        if ollama_env:
            self.OLLAMA_SERVER_URLS = [u.strip() for u in ollama_env.split(",") if u.strip()]
        else:
            self.OLLAMA_SERVER_URLS = ["http://localhost:8080", "http://llama-server:8080"]

        proxy_env = os.getenv("PROXY_SERVER_URLS", "")
        if proxy_env:
            self.PROXY_SERVER_URLS = [u.strip() for u in proxy_env.split(",") if u.strip()]
        else:
            self.PROXY_SERVER_URLS = [
                "http://localhost:11434",
                "http://alpaca-proxy:11434",
                "http://host.docker.internal:11434",
            ]

        self.RESULTS_DIR = Path("data/shared_llm_benchmarks")
        self.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        self.MODELS_DIR = self.RESULTS_DIR / "models"
        self.ARTIFACTS_DIR = Path("data/artifacts")
        self.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        self.MODELS_DIR.mkdir(parents=True, exist_ok=True)

        # Resolved backend context windows (model -> n_ctx), cached per instance.
        self._ctx_cache: dict[str, int] = {}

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

    def save_per_model_result(
        self,
        model_record: dict,
        use_proxy: bool,
        generated_at: str | None = None,
    ) -> Path | None:
        """Persist a single model's SharedLLM results to a per-model file so results follow the model."""
        model = model_record.get("model")
        if not model:
            return None
        per_model = {
            "benchmark_version": "SharedLLM-v3",
            "generated_at": generated_at or time.strftime("%Y-%m-%dT%H:%M:%S"),
            "benchmark_type": "proxy" if use_proxy else "direct",
            "models_tested": 1,
            "per_model": True,
            "model": model,
            "run_id": model_record.get("run_id"),
            "provenance": model_record.get("provenance"),
            "results": [model_record],
        }
        file_path = self.MODELS_DIR / f"shared_{self._sanitize_model_filename(model)}.json"
        with open(file_path, "w") as f:
            json.dump(per_model, f, indent=2, default=str)
        return file_path

    def delete_model_results(self, model: str) -> bool:
        """Remove a model's per-model result file and its saved artifacts. Returns True if anything was removed."""
        if not model:
            return False
        removed = False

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
            file_path = self.MODELS_DIR / f"shared_{sv}.json"
            if file_path.exists():
                try:
                    file_path.unlink()
                    removed = True
                except Exception:
                    pass

        # 2. Check all remaining per-model files by inspecting their model payload
        if self.MODELS_DIR.exists():
            for pm_path in list(self.MODELS_DIR.glob("shared_*.json")):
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

    def strip_thinking(self, text: str) -> str:
        """Remove thinking blocks from a response.

        Mirrors the downstream SharedLLM gateway ``THINKING_PATTERNS``: both
        XML-style ``<thinking>...</thinking>`` tags and the prose
        `` thinking... response`` marker used by reasoning models. Thinking
        models still emit these even when ``think: False`` is set.
        """
        if not text:
            return ""
        cleaned = text
        for pattern in _THINKING_PATTERNS:
            cleaned = pattern.sub("", cleaned)
        return cleaned.strip()

    def clean_code_block(self, text: str) -> str:
        """Extract clean code from markdown code fences or raw text."""
        cleaned = self.strip_thinking(text)
        if "```python" in cleaned:
            return cleaned.split("```python")[1].split("```")[0].strip()
        elif "```py" in cleaned:
            return cleaned.split("```py")[1].split("```")[0].strip()
        elif "```" in cleaned:
            return cleaned.split("```")[1].split("```")[0].strip()
        return cleaned.strip()

    @staticmethod
    def _repair_json_control_chars(text: str) -> str:
        """Escape raw control characters inside JSON string values.

        Mirrors the downstream SharedLLM gateway ``_repair_json_control_chars``.
        Live models often emit literal newlines/tabs inside JSON strings which
        would otherwise make ``json.loads`` fail. Existing valid escapes are
        preserved.
        """
        if not text:
            return text

        control_escape = {"\n": "\\n", "\t": "\\t", "\r": "\\r"}

        def _esc_quoted(m: "re.Match[str]") -> str:
            raw = m.group(0)
            out: list[str] = []
            i = 0
            n = len(raw)
            while i < n:
                ch = raw[i]
                if ch == "\\" and i + 1 < n:
                    # Preserve an existing escape sequence verbatim.
                    out.append(ch)
                    out.append(raw[i + 1])
                    i += 2
                    continue
                if ch in control_escape:
                    out.append(control_escape[ch])
                    i += 1
                    continue
                out.append(ch)
                i += 1
            return "".join(out)

        return re.sub(r'"[^"\\]*(?:\\.[^"\\]*)*"', _esc_quoted, text)

    @staticmethod
    def _extract_json_with_brace_depth(text: str) -> str:
        """Find the first balanced JSON object/array by tracking brace depth.

        Mirrors the downstream SharedLLM gateway ``_extract_json_with_brace_depth``.
        Unlike a greedy ``{.*}`` regex this stops exactly at the matching close
        brace, so trailing prose after the JSON payload is not swallowed.
        """
        if not text:
            return ""
        depth = 0
        start = -1
        in_str = False
        esc = False
        for i, ch in enumerate(text):
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch in "{[":
                if depth == 0:
                    start = i
                depth += 1
            elif ch in "}]":
                depth -= 1
                if depth == 0 and start >= 0:
                    return text[start : i + 1]
        return text[start:].strip() if start >= 0 else ""

    def clean_json_block(self, text: str) -> str:
        """Extract clean JSON substring from markdown fences or raw text.

        Fenced code is preferred; otherwise a brace-depth scan extracts the
        first balanced JSON payload (mirroring the downstream app) instead of
        a greedy regex that can swallow trailing prose.
        """
        cleaned = self.strip_thinking(text)
        if "```json" in cleaned:
            return cleaned.split("```json")[1].split("```")[0].strip()
        elif "```" in cleaned:
            return cleaned.split("```")[1].split("```")[0].strip()
        return self._extract_json_with_brace_depth(cleaned).strip()

    def validate_code(self, code: str, task_type: str = "redis_lock") -> dict:
        """Parse generated code via AST to verify structural correctness."""
        try:
            clean_code = self.clean_code_block(code)
            if task_type == "ha_yaml":
                # YAML (not Python) - validate structurally before the AST parse below.
                text = clean_code.lower()
                has_trigger = "trigger:" in text or "trigger" in text
                has_action = "action:" in text or "action" in text
                has_service = "service:" in text or "service" in text
                try:
                    import yaml

                    parsed = yaml.safe_load(clean_code)
                    valid_parse = parsed is not None
                except Exception:
                    parsed = None
                    # PyYAML may be unavailable; fall back to a structural substring check.
                    valid_parse = has_trigger and has_action and has_service
                is_complete = valid_parse and has_trigger and has_action and has_service
                return {
                    "valid_syntax": valid_parse,
                    "has_trigger": has_trigger,
                    "has_action": has_action,
                    "has_service": has_service,
                    "is_complete": is_complete,
                    "error": None if valid_parse else "YAML parse error",
                }
            tree = ast.parse(clean_code)

            if task_type == "redis_lock":
                has_class = False
                has_acquire = False
                has_release = False
                has_redis_usage = False
                has_ttl_handling = False
                has_import_redis = False
                code_lower = clean_code.lower()

                redis_patterns = [
                    "redis.redis",
                    "strictredis",
                    "from redis import",
                    "import redis",
                    "redis.cluster",
                    "redis_client",
                    "self.redis",
                    ".redis",
                    "redis.from_url",
                    "redis.Redis",
                    "redis.StrictRedis",
                ]
                ttl_patterns = [".expire(", ".setex(", "ex=", ".ttl(", "timeout", "nx=", "px="]

                for node in ast.walk(tree):
                    if isinstance(node, ast.ClassDef) and "lock" in node.name.lower():
                        has_class = True
                        for item in node.body:
                            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                                if item.name == "acquire":
                                    has_acquire = True
                                if item.name == "release":
                                    has_release = True
                    if isinstance(node, ast.Import):
                        for alias in node.names:
                            if "redis" in alias.name.lower():
                                has_import_redis = True
                    if isinstance(node, ast.ImportFrom) and node.module and "redis" in node.module.lower():
                        has_import_redis = True

                has_redis_usage = has_import_redis or any(p in code_lower for p in redis_patterns)
                has_ttl_handling = any(p in code_lower for p in ttl_patterns)
                is_complete = has_class and has_acquire and has_release and has_redis_usage and has_ttl_handling
                return {
                    "valid_syntax": True,
                    "has_class": has_class,
                    "has_acquire": has_acquire,
                    "has_release": has_release,
                    "has_redis_usage": has_redis_usage,
                    "has_ttl_handling": has_ttl_handling,
                    "is_complete": is_complete,
                    "error": None,
                }

            elif task_type == "async_api":
                has_fastapi_import = False
                has_pydantic = False
                has_async_func = False
                has_health_mention = "health" in clean_code.lower()

                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        for alias in node.names:
                            n = alias.name.lower()
                            if n == "fastapi" or n.startswith("fastapi."):
                                has_fastapi_import = True
                            if n == "pydantic" or n.startswith("pydantic."):
                                has_pydantic = True
                    if isinstance(node, ast.ImportFrom):
                        m = (node.module or "").lower()
                        if m == "fastapi" or m.startswith("fastapi."):
                            has_fastapi_import = True
                        if m == "pydantic" or m.startswith("pydantic."):
                            has_pydantic = True
                    if isinstance(node, ast.AsyncFunctionDef):
                        has_async_func = True

                is_complete = has_fastapi_import and has_pydantic and has_async_func
                return {
                    "valid_syntax": True,
                    "has_fastapi_import": has_fastapi_import,
                    "has_pydantic": has_pydantic,
                    "has_async_func": has_async_func,
                    "has_health_mention": has_health_mention,
                    "is_complete": is_complete,
                    "error": None,
                }

            else:  # General python syntax & function validation
                has_func = False
                has_real_body = False
                for node in ast.walk(tree):
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        has_func = True
                        body = node.body
                        if body and not (len(body) == 1 and isinstance(body[0], ast.Pass)):
                            has_real_body = True
                return {
                    "valid_syntax": True,
                    "has_func": has_func,
                    "has_real_body": has_real_body,
                    "is_complete": has_func and has_real_body,
                    "error": None,
                }

        except Exception as e:
            return {
                "valid_syntax": False,
                "is_complete": False,
                "error": str(e),
            }

    def validate_json_payload(self, text: str, required_keys: list[str] | None = None) -> dict:
        """Validates that output parses into JSON and optionally checks for required keys."""
        try:
            cleaned = self.clean_json_block(text)
            parsed = json.loads(self._repair_json_control_chars(cleaned))
            if required_keys:
                missing = [k for k in required_keys if k not in parsed]
                return {
                    "valid_json": True,
                    "has_required_keys": len(missing) == 0,
                    "missing_keys": missing,
                    "parsed": parsed,
                    "is_complete": len(missing) == 0,
                    "error": f"Missing keys: {missing}" if missing else None,
                }
            return {
                "valid_json": True,
                "has_required_keys": True,
                "parsed": parsed,
                "is_complete": True,
                "error": None,
            }
        except Exception as e:
            return {
                "valid_json": False,
                "has_required_keys": False,
                "parsed": None,
                "is_complete": False,
                "error": str(e),
            }

    @staticmethod
    def _tool_args_from_parsed(parsed: dict) -> dict:
        """Pick the argument object out of a model's tool-call JSON.

        Mirrors the downstream gateway's tolerance: nested ``args`` first, then
        ``payload``, then a flat object where the remaining keys are the
        arguments. When a flat object uses ``action`` as the tool name (no
        ``tool`` key), the real argument may arrive as ``sub_action`` or
        ``device_action``.
        """
        if isinstance(parsed.get("args"), dict) and parsed["args"]:
            return dict(parsed["args"])
        if isinstance(parsed.get("payload"), dict) and parsed["payload"]:
            return dict(parsed["payload"])
        args_obj = {k: v for k, v in parsed.items() if k != "tool"}
        if not parsed.get("tool") and parsed.get("action"):
            args_obj.pop("action", None)
            fallback = parsed.get("sub_action") or parsed.get("device_action")
            if fallback not in (None, ""):
                args_obj["action"] = fallback
        return args_obj

    @staticmethod
    def _arg_value_matches(value: Any, allowed: Any) -> bool:
        """Case-insensitive match of an argument value against allowed values."""
        if value in (None, "", [], {}):
            return False
        candidates = (
            [str(v).lower() for v in value]
            if isinstance(value, (list, tuple, set))
            else [str(value).lower()]
        )
        allowed_vals = allowed if isinstance(allowed, (list, tuple, set)) else [allowed]
        needles = [str(a).lower() for a in allowed_vals]
        return any(any(needle in candidate for needle in needles) for candidate in candidates)

    def grade_tool_request(self, response_text: str, task: dict) -> dict:
        """Grade a canonical tool call, accepting nested or flat argument shapes.

        Optional task keys:
        - ``allowed_tools``: any canonical tool in this list may satisfy the
          task (defaults to ``[required_tool]``).
        - ``expected_arg_values``: ``{arg: [allowed values]}`` checked
          case-insensitively (a substring match, for free-form fields).
        - ``exact_arg_values``: ``{arg: value}`` compared strictly, for
          identifiers where a partial or invented match must not pass.
        - ``min_args`` / ``allow_any_nonempty_args``: tolerate tools whose
          argument name varies while still refusing an empty call.
        - ``required_arg_substrings``: every substring must appear
          case-insensitively in the serialized arguments (used to require the
          specific entities the user named, not just a well-formed call).
        """
        req_tool = str(task.get("required_tool", "")).lower()
        req_args = task.get("required_args", []) or []
        allowed = task.get("allowed_tools")
        allowed_tools = (
            [str(t).lower() for t in allowed if t]
            if allowed
            else ([req_tool] if req_tool else [])
        )

        json_val = self.validate_json_payload(response_text)
        parsed_raw = json_val.get("parsed")
        parsed = parsed_raw if isinstance(parsed_raw, dict) else {}
        emitted = str(parsed.get("tool") or parsed.get("action") or "")
        resolved = _resolve_tool_name(emitted)
        tool_matched = bool(resolved) and resolved in allowed_tools

        args_obj = self._tool_args_from_parsed(parsed)
        args_matched = all(args_obj.get(k) not in (None, "", [], {}) for k in req_args)
        if len(args_obj) < int(task.get("min_args", 0) or 0):
            args_matched = False

        arg_values_matched = True
        for key, allowed_vals in (task.get("expected_arg_values") or {}).items():
            if not self._arg_value_matches(args_obj.get(key), allowed_vals):
                arg_values_matched = False
                break
        if (
            (not args_matched or not arg_values_matched)
            and task.get("allow_any_nonempty_args")
            and any(v not in (None, "", [], {}) for v in args_obj.values())
        ):
            args_matched = True
            arg_values_matched = True

        exact_values_matched = all(
            key in args_obj and self._decision_value_matches(args_obj.get(key), expected)
            for key, expected in (task.get("exact_arg_values") or {}).items()
        )

        arg_substrings_matched = True
        required_arg_substrings = task.get("required_arg_substrings") or []
        if required_arg_substrings:
            serialized_args = json.dumps(args_obj, ensure_ascii=False, default=str).lower()
            arg_substrings_matched = all(
                str(needle).lower() in serialized_args for needle in required_arg_substrings
            )

        passed = bool(
            json_val["valid_json"]
            and tool_matched
            and args_matched
            and arg_values_matched
            and exact_values_matched
            and arg_substrings_matched
        )
        return {
            "valid_json": json_val["valid_json"],
            "emitted_tool": emitted,
            "resolved_tool": resolved,
            "expected_tool": req_tool,
            "allowed_tools": allowed_tools,
            "tool_match": tool_matched,
            "args_match": args_matched,
            "arg_values_match": arg_values_matched,
            "exact_arg_values_match": exact_values_matched,
            "arg_substrings_match": arg_substrings_matched,
            "parsed": parsed,
            "error": json_val.get("error"),
            "is_complete": passed,
        }

    def grade_direct_no_tool(self, response_text: str, task: dict) -> dict:
        """Grade a question that must be answered directly, with no hand-off.

        The answer fails if it contains a tool-call JSON object (a dict with
        ``tool`` or ``action``), any ``forbidden_substrings``, misses a
        required phrase, or runs longer than ``max_chars`` (default 1500).
        A required-substring entry that is a list means "at least one of these".
        """
        text = response_text or ""
        lower = text.lower()

        tool_call_present = False
        cleaned = self.clean_json_block(text)
        if cleaned:
            try:
                parsed = json.loads(self._repair_json_control_chars(cleaned))
            except Exception:
                parsed = None
            if isinstance(parsed, dict) and ("tool" in parsed or "action" in parsed):
                tool_call_present = True

        forbidden_hits = [s for s in (task.get("forbidden_substrings") or []) if str(s).lower() in lower]
        required_ok = True
        for group in task.get("required_substrings") or []:
            options = group if isinstance(group, (list, tuple)) else [group]
            if not any(str(option).lower() in lower for option in options):
                required_ok = False
                break

        max_chars = int(task.get("max_chars", 1500) or 1500)
        length_ok = len(text.strip()) <= max_chars
        passed = (not tool_call_present) and (not forbidden_hits) and required_ok and length_ok
        return {
            "no_tool_call": not tool_call_present,
            "forbidden_hits": forbidden_hits,
            "required_substrings_match": required_ok,
            "length_ok": length_ok,
            "length": len(text.strip()),
            "is_complete": passed,
        }

    @staticmethod
    def _prose_word_count(text: str) -> int:
        """Count words while ignoring markdown table pipes and separator rows.

        Structured-prose tasks can require a markdown table. Counting the raw
        ``|`` characters and ``|---|`` separator rows as words inflates the
        count and can fail an otherwise in-budget answer, so strip the table
        formatting before splitting.
        """
        lines: list[str] = []
        for line in text.splitlines():
            if re.fullmatch(r"\s*\|?[\s:|-]+\|?\s*", line):
                continue
            lines.append(line.replace("|", " "))
        return len(" ".join(lines).split())

    def grade_structured_prose(self, response_text: str, task: dict) -> dict:
        """Grade a structured prose answer with headings, a table, and facts.

        Optional task keys:
        - ``min_words`` / ``max_words``: word-count bounds.
        - ``required_headings``: each heading must appear, case-insensitively,
          on a line that starts with ``#``.
        - ``require_table``: require a markdown table (a pipe and a separator).
        - ``required_groups``: each group is a list of alternatives; at least
          one must appear case-insensitively. Groups verify independent
          dimensions (context, history, language, citations, honesty).
        - ``forbidden_prefixes`` / ``forbidden_substrings``: reject
          meta-chatter openings and explicitly disallowed content.
        """
        text = (response_text or "").strip()
        lower = text.lower()
        word_count = self._prose_word_count(text)

        word_count_ok = True
        if task.get("min_words") is not None:
            word_count_ok = word_count >= int(task["min_words"])
        if task.get("max_words") is not None:
            word_count_ok = word_count_ok and word_count <= int(task["max_words"])

        heading_lines = [
            line.strip().lower() for line in text.splitlines() if line.strip().startswith("#")
        ]
        headings_ok = all(
            any(str(required).lower() in line for line in heading_lines)
            for required in (task.get("required_headings") or [])
        )

        table_ok = True
        if task.get("require_table"):
            table_ok = "|" in text and ("---" in text or "--" in text)

        missing_groups: list[int] = []
        for index, group in enumerate(task.get("required_groups") or []):
            options = group if isinstance(group, (list, tuple)) else [group]
            if not any(str(option).lower() in lower for option in options):
                missing_groups.append(index)
        groups_ok = not missing_groups

        forbidden_prefixes = [str(p).lower() for p in (task.get("forbidden_prefixes") or [])]
        forbidden_substrings = [str(s).lower() for s in (task.get("forbidden_substrings") or [])]
        no_forbidden = not any(lower.startswith(prefix) for prefix in forbidden_prefixes) and not any(
            substring in lower for substring in forbidden_substrings
        )

        is_complete = word_count_ok and headings_ok and table_ok and groups_ok and no_forbidden
        return {
            "word_count": word_count,
            "word_count_ok": word_count_ok,
            "headings_ok": headings_ok,
            "table_ok": table_ok,
            "groups_ok": groups_ok,
            "missing_groups": missing_groups,
            "no_forbidden": no_forbidden,
            "is_complete": is_complete,
        }

    def grade_voice_reply(self, response_text: str, task: dict) -> dict:
        """Grade a reply that will be spoken aloud by TTS.

        Optional task keys:
        - ``min_words`` (default 8) / ``max_words`` (default 55).
        - ``max_sentences`` (default 3).
        - ``required_groups``: each group is a list of alternatives; at least
          one must appear case-insensitively.

        Markdown, code fences, braces, and bullet/numbered list lines make the
        reply fail, because a speech synthesizer would read them literally.
        """
        text = (response_text or "").strip()
        lower = text.lower()
        word_count = len(text.split())

        min_words = int(task.get("min_words", 8))
        max_words = int(task.get("max_words", 55))
        words_ok = min_words <= word_count <= max_words

        # Mask decimals and clock times so "5:30" and "1.5" are not sentence breaks.
        masked = re.sub(r"(?<=\d)\.(?=\d)", "", text)
        masked = re.sub(r"(?<=\d):(?=\d)", "", masked)
        sentence_count = len([chunk for chunk in re.split(r"[.!?]+", masked) if chunk.strip()])
        sentences_ok = sentence_count <= int(task.get("max_sentences", 3))

        has_markdown = any(token in text for token in ("**", "__", "`", "#", "{", "}"))
        has_list_line = bool(re.search(r"^\s*(?:[-*]|\d+\.)\s+", text, re.MULTILINE))
        clean_speech = not has_markdown and not has_list_line

        groups_ok = True
        for group in task.get("required_groups") or []:
            options = group if isinstance(group, (list, tuple)) else [group]
            if not any(str(option).lower() in lower for option in options):
                groups_ok = False
                break

        is_complete = words_ok and sentences_ok and clean_speech and groups_ok
        return {
            "word_count": word_count,
            "sentence_count": sentence_count,
            "clean_speech": clean_speech,
            "groups_ok": groups_ok,
            "is_complete": is_complete,
        }

    def grade_trivia_write(self, response_text: str, task: dict) -> dict:
        """Grade a kid-friendly trivia question set against a supplied fact sheet.

        The answer must be JSON: a list of ``question_count`` questions (default 5),
        each with ``question`` (str), ``answers`` (list of acceptable answers),
        ``hint`` (str) and ``difficulty`` (1-3). Every answer must come from the
        task's ``fact_sheet``, the difficulty spread must cover the task's
        ``difficulties`` (default 1-3), and a hint may not contain its own answer.
        """
        cleaned = self.clean_json_block(response_text or "")
        parsed: Any = None
        valid_json = True
        payload_error: str | None = None
        try:
            parsed = json.loads(cleaned)
        except Exception as exc:  # report, never raise on model output
            valid_json = False
            payload_error = str(exc)
        question_count = int(task.get("question_count") or 5)
        difficulties = {int(d) for d in (task.get("difficulties") or [1, 2, 3])}
        fact_sheet = [str(f) for f in (task.get("fact_sheet") or [])]

        questions_ok = bool(valid_json and isinstance(parsed, list) and len(parsed) == question_count)
        spread: set[int] = set()
        if questions_ok:
            for item in parsed or []:
                if not isinstance(item, dict):
                    questions_ok = False
                    break
                question = str(item.get("question") or "")
                answers = [str(a) for a in (item.get("answers") or []) if str(a).strip()]
                hint = str(item.get("hint") or "")
                try:
                    difficulty = int(item.get("difficulty") or 0)
                except (TypeError, ValueError):
                    difficulty = 0
                spread.add(difficulty)
                if not question or not answers or difficulty < 1 or difficulty > 3:
                    questions_ok = False
                    break
                if any(answer.strip().lower() in hint.strip().lower() for answer in answers if answer.strip()):
                    questions_ok = False
                    break
                if not any(
                    answer.strip().lower() in fact.strip().lower()
                    for answer in answers
                    for fact in fact_sheet
                    if answer.strip() and fact.strip()
                ):
                    questions_ok = False
                    break
            if not difficulties <= spread:
                questions_ok = False

        return {
            "valid_json": valid_json,
            "question_count_ok": bool(valid_json and isinstance(parsed, list) and len(parsed) == question_count),
            "questions_ok": questions_ok,
            "difficulty_spread_ok": bool(questions_ok and difficulties <= spread),
            "answers_in_fact_sheet_ok": bool(questions_ok),
            "hints_clean_ok": bool(questions_ok),
            "error": payload_error,
            "is_complete": bool(
                valid_json and isinstance(parsed, list) and len(parsed) == question_count and questions_ok
            ),
        }

    def grade_bible_trivia(self, response_text: str, task: dict) -> dict:
        """Grade scripture trivia questions against a supplied public-domain passage.

        The answer must be a JSON array of ``question_count`` questions (default 3),
        each with ``question``, ``answers`` (1-4 acceptable answers) and a
        ``reference`` naming the verse it comes from (for example ``"John 1:4"``).
        Every answer must be stated in the verse it cites, every reference must be
        a real verse in the task's ``passage``, and no two questions may cite the
        same verse.
        """
        cleaned = self.clean_json_block(response_text or "")
        parsed: Any = None
        valid_json = True
        payload_error: str | None = None
        try:
            parsed = json.loads(cleaned)
        except Exception as exc:  # report, never raise on model output
            valid_json = False
            payload_error = str(exc)
        question_count = int(task.get("question_count") or 3)
        passage = task.get("passage") or {}
        verse_texts = {str(verse): _normalize_scripture(text) for verse, text in passage.items()}

        question_count_ok = bool(valid_json and isinstance(parsed, list) and len(parsed) == question_count)
        questions_ok = question_count_ok
        answers_in_verse_ok = question_count_ok
        references_ok = question_count_ok
        references: list[str] = []
        if question_count_ok:
            for item in parsed or []:
                if not isinstance(item, dict):
                    questions_ok = False
                    break
                question = str(item.get("question") or "").strip()
                answers = [str(a).strip() for a in (item.get("answers") or []) if str(a).strip()]
                reference = str(item.get("reference") or "").strip()
                if not question or not answers or not reference:
                    questions_ok = False
                    break
                verse_match = re.search(r"(\d+)\s*$", reference)
                verse_number = verse_match.group(1) if verse_match else ""
                verse_text = verse_texts.get(verse_number)
                if verse_text is None:
                    references_ok = False
                    break
                references.append(verse_number)
                if not all(answer.lower() in verse_text.lower() for answer in answers):
                    answers_in_verse_ok = False
                    break

        distinct_ok = bool(references) and len(references) == len(set(references))
        return {
            "valid_json": valid_json,
            "question_count_ok": question_count_ok,
            "questions_ok": questions_ok,
            "answers_in_verse_ok": answers_in_verse_ok,
            "references_ok": references_ok,
            "references": references,
            "distinct_references_ok": distinct_ok,
            "error": payload_error,
            "is_complete": bool(
                question_count_ok
                and questions_ok
                and answers_in_verse_ok
                and references_ok
                and distinct_ok
            ),
        }

    def grade_code_edit(self, response_text: str, task: dict) -> dict:
        """Grade a single ``<<<SEARCH/===/>>>REPLACE`` code edit by static checks.

        Unlike the selffix-style ``search_replace_patch`` scorer this is text-only:
        the patched result is inspected for the expected/forbidden strings and the
        task's ``keep_markers`` (e.g. mobile-basics markers that must survive a fix)
        without parsing or executing it.
        """
        text = response_text or ""
        original = task.get("original_code") or ""
        matches = _SEARCH_REPLACE_BLOCK.findall(text)
        block_found = len(matches) == 1
        search_text, replace_text = matches[0] if block_found else ("", "")
        search_nonempty = bool(search_text.strip())
        occurrences = original.count(search_text) if search_nonempty else 0
        search_in_original = search_nonempty and occurrences == 1
        patched = original.replace(search_text, replace_text, 1) if search_in_original else ""
        expected = task.get("expected_in_patched") or []
        expected_patterns = task.get("expected_patterns_in_patched") or []
        forbidden = task.get("forbidden_in_patched") or []
        keep_markers = task.get("keep_markers") or []
        expected_ok = all(s in patched for s in expected) if expected else None
        expected_patterns_ok = (
            all(re.search(pattern, patched) is not None for pattern in expected_patterns)
            if expected_patterns
            else None
        )
        forbidden_ok = not any(s in patched for s in forbidden) if forbidden else None
        keep_ok = all(m in patched for m in keep_markers) if keep_markers else None
        checks_ok = bool(block_found and search_in_original)
        if checks_ok and expected:
            checks_ok = checks_ok and expected_ok is True
        if checks_ok and expected_patterns:
            checks_ok = checks_ok and expected_patterns_ok is True
        if checks_ok and forbidden:
            checks_ok = checks_ok and forbidden_ok is not False
        if checks_ok and keep_markers:
            checks_ok = checks_ok and keep_ok is not False
        is_complete = checks_ok
        return {
            "block_found": block_found,
            "patch_blocks": len(matches),
            "search_nonempty": search_nonempty,
            "search_in_original": search_in_original,
            "expected_match": expected_ok,
            "expected_patterns_match": expected_patterns_ok,
            "forbidden_absent": forbidden_ok,
            "keep_markers_ok": keep_ok,
            "is_complete": is_complete,
        }

    @staticmethod
    def _normalize_answer(value: Any) -> str:
        """Lowercase, strip and collapse whitespace so verdicts are forgiving of case/padding."""
        text = re.sub(r"\s+", " ", str(value or "").strip().lower())
        return text.strip(".,!?;:()\"'`")

    def grade_answer_judge(self, response_text: str, task: dict) -> dict:
        """Grade a player-answer roster: return the expected per-answer verdicts.

        The task carries the question, the accepted answers (canonical plus
        acceptable variants) and the ordered player answers under evaluation.
        Each player answer's verdict is derived deterministically from the
        accepted set; the model must reply with exactly that verdict list.
        """
        accepted = [self._normalize_answer(a) for a in (task.get("accepted_answers") or [])]
        accepted = [a for a in accepted if a]
        expected_verdicts: list[bool] = []
        for answer in task.get("player_answers") or []:
            normalized = self._normalize_answer(answer)
            expected_verdicts.append(any(normalized == a for a in accepted) if accepted else False)

        json_val = self.validate_json_payload(response_text, required_keys=["verdicts"])
        parsed_raw = json_val.get("parsed")
        parsed = parsed_raw if isinstance(parsed_raw, dict) else {}
        raw_verdicts = parsed.get("verdicts")
        actual_verdicts = [bool(v) for v in raw_verdicts] if isinstance(raw_verdicts, list) else None
        verdicts_ok = actual_verdicts is not None and actual_verdicts == expected_verdicts
        passed = bool(json_val.get("valid_json") and json_val.get("has_required_keys") and verdicts_ok)
        return {
            "question": str(task.get("question") or ""),
            "player_count": len(expected_verdicts),
            "verdicts": actual_verdicts,
            "expected_verdicts": expected_verdicts,
            "is_complete": passed,
        }

    def grade_search_replace_patch(self, response_text: str, task: dict) -> dict:
        """Grade a surgical ``<<<SEARCH/===/>>>REPLACE`` patch.

        Mirrors SharedLLM's ``selffix.apply_patches``: exactly one block, a
        non-empty search string that occurs exactly once in the original code,
        a syntactically valid result, and (when supplied) a passing
        ``verify_expr``. The expected/forbidden strings are advisory once a
        ``verify_expr`` exists: a behaviorally correct fix may legitimately
        differ from the expected text.
        """
        text = response_text or ""
        original = task.get("original_code", "") or ""
        matches = _extract_patch_blocks(text)
        block_found = len(matches) == 1
        search_text, replace_text = matches[0] if block_found else ("", "")
        search_nonempty = bool(search_text.strip())
        occurrences = original.count(search_text) if search_nonempty else 0
        search_in_original = search_nonempty and occurrences == 1

        patched = original.replace(search_text, replace_text, 1) if search_in_original else ""
        syntax_valid = False
        if patched:
            try:
                ast.parse(patched)
                syntax_valid = True
            except SyntaxError:
                syntax_valid = False

        expected = task.get("expected_in_patched") or []
        forbidden = task.get("forbidden_in_patched") or []
        expected_ok = all(s in patched for s in expected) if expected else None
        forbidden_ok = not any(s in patched for s in forbidden) if forbidden else None

        # Grading runs untrusted LLM output, so the static checks come first: a
        # patch that already failed one is never executed. The executed namespace
        # gets only the handful of builtins ``verify_expr`` needs (no open, no
        # __import__), and an import node rejects the patch outright.
        verify_passed: bool | None = None
        verify_expr = task.get("verify_expr")
        if syntax_valid and verify_expr:
            forbidden_hit = [s for s in (forbidden or []) if s in patched]
            if forbidden_hit and any(("import" in s or "__" in s) for s in forbidden_hit):
                verify_passed = None
            else:
                try:
                    tree = ast.parse(patched)
                    if any(isinstance(node, (ast.Import, ast.ImportFrom)) for node in ast.walk(tree)):
                        verify_passed = False
                    else:
                        safe_builtins: dict[str, Any] = {
                            "range": range,
                            "list": list,
                            "len": len,
                            "int": int,
                            "str": str,
                            "dict": dict,
                            "tuple": tuple,
                            "set": set,
                            "min": min,
                            "max": max,
                            "sum": sum,
                            "bool": bool,
                            "ValueError": ValueError,
                        }
                        namespace: dict[str, Any] = {"__builtins__": safe_builtins}
                        exec(compile(tree, "<patched>", "exec"), namespace)
                        verify_passed = bool(eval(verify_expr, namespace))
                except Exception:
                    verify_passed = False

        checks = [block_found, search_nonempty, search_in_original, syntax_valid]
        if verify_passed is not None:
            # Behaviour wins over textual expectations when we can execute the
            # patched code; expected/forbidden remain in the report as signals.
            checks.append(verify_passed)
        else:
            if expected_ok is not None:
                checks.append(expected_ok)
            if forbidden_ok is not None:
                checks.append(forbidden_ok)
        passed = all(checks)
        return {
            "block_found": block_found,
            "patch_blocks": len(matches),
            "search_nonempty": search_nonempty,
            "search_in_original": search_in_original,
            "syntax_valid": syntax_valid,
            "verify_passed": verify_passed,
            "expected_match": expected_ok,
            "forbidden_absent": forbidden_ok,
            "is_complete": passed,
        }

    @staticmethod
    def _safe_patch_builtins() -> dict[str, Any]:
        """Builtins for executing generated patch fragments (no imports/files)."""
        return {
            "range": range,
            "list": list,
            "len": len,
            "int": int,
            "str": str,
            "dict": dict,
            "tuple": tuple,
            "set": set,
            "min": min,
            "max": max,
            "sum": sum,
            "bool": bool,
            "ValueError": ValueError,
        }

    def grade_multi_file_patch(self, response_text: str, task: dict) -> dict:
        """Grade a patch that edits several named files in one response.

        Each section starts with ``<<<FILE: name>>>`` and holds one ordinary
        SEARCH/REPLACE block. Every original file must be patched exactly once;
        the results must parse, and an optional ``verify_script`` is executed
        against all of them together with restricted builtins.
        """
        text = response_text or ""
        files: dict[str, str] = task.get("files") or {}
        markers = list(_FILE_MARKER.finditer(text))
        names = [match.group(1) for match in markers]
        unique_names = len(names) == len(set(names))
        expected_names = set(files)
        name_set_ok = unique_names and set(names) == expected_names
        missing_files = sorted(expected_names - set(names))
        extra_files = sorted(set(names) - expected_names)

        patched_files: dict[str, str] = {}
        file_results: dict[str, dict[str, Any]] = {}
        syntax_ok = True
        for index, match in enumerate(markers):
            name = match.group(1)
            section = text[match.end() : markers[index + 1].start() if index + 1 < len(markers) else len(text)]
            matches = _extract_patch_blocks(section)
            original = files.get(name, "")
            search, replacement = matches[0] if len(matches) == 1 else ("", "")
            occurrences = original.count(search) if search.strip() else 0
            search_ok = len(matches) == 1 and occurrences == 1
            patched = original.replace(search, replacement, 1) if search_ok else ""
            file_syntax_ok = False
            if patched:
                try:
                    file_syntax_ok = not any(
                        isinstance(node, (ast.Import, ast.ImportFrom)) for node in ast.walk(ast.parse(patched))
                    )
                except SyntaxError:
                    file_syntax_ok = False
            if not file_syntax_ok:
                syntax_ok = False
            if search_ok and file_syntax_ok:
                patched_files[name] = patched
            file_results[name] = {
                "patch_blocks": len(matches),
                "search_in_original": search_ok,
                "syntax_valid": file_syntax_ok,
            }

        verify_script = task.get("verify_script")
        verify_passed: bool | None = None
        if verify_script and syntax_ok and len(patched_files) == len(files) and name_set_ok:
            try:
                namespace: dict[str, Any] = {"__builtins__": self._safe_patch_builtins()}
                for name, patched in patched_files.items():
                    exec(compile(patched, f"<{name}>", "exec"), namespace)
                exec(compile(str(verify_script), "<verify>", "exec"), namespace)
                verify_passed = True
            except Exception:
                verify_passed = False

        checks = [bool(files), name_set_ok, syntax_ok, len(patched_files) == len(files)]
        if verify_passed is not None:
            checks.append(verify_passed)
        return {
            "files_expected": sorted(expected_names),
            "files_received": names,
            "missing_files": missing_files,
            "extra_files": extra_files,
            "file_results": file_results,
            "syntax_valid": syntax_ok,
            "verify_passed": verify_passed,
            "is_complete": all(checks),
        }

    def grade_plan_dag(self, response_text: str, task: dict) -> dict:
        """Grade a JSON plan: a six-step DAG with verified writes.

        Dependencies must exist and form a cycle-free graph, every tool must
        be on the supplied list, and each writing step must have a verifying
        step downstream of it. Nothing outside the graph is trusted.
        """
        json_val = self.validate_json_payload(response_text, required_keys=["steps"])
        parsed_raw = json_val.get("parsed")
        parsed = parsed_raw if isinstance(parsed_raw, dict) else {}
        steps_raw = parsed.get("steps")
        steps = steps_raw if isinstance(steps_raw, list) else []
        count_ok = len(steps) == int(task.get("step_count", 6))
        allowed_tools = set(task.get("allowed_tools") or [])
        write_tools = set(task.get("write_tools") or [])
        verify_tools = set(task.get("verify_tools") or [])

        ids: list[str] = []
        deps: dict[str, list[str]] = {}
        tools: dict[str, str] = {}
        structure_ok = True
        for step in steps:
            if not isinstance(step, dict):
                structure_ok = False
                continue
            step_id = str(step.get("id") or "")
            step_tool = str(step.get("tool") or "")
            step_deps = step.get("deps") or []
            if not step_id or not step_tool or not isinstance(step_deps, list):
                structure_ok = False
                continue
            ids.append(step_id)
            tools[step_id] = step_tool
            deps[step_id] = [str(dep) for dep in step_deps]

        ids_unique = len(ids) == len(set(ids))
        id_set = set(ids)
        deps_valid = ids_unique and all(
            dep in id_set and dep != step_id for step_id, values in deps.items() for dep in values
        )
        tools_allowed = all(tool in allowed_tools for tool in tools.values())

        indegree = {step_id: len(set(deps[step_id])) for step_id in ids}
        queue = [step_id for step_id in ids if indegree[step_id] == 0]
        order: list[str] = []
        while queue:
            current = queue.pop(0)
            order.append(current)
            for step_id in ids:
                if current in deps[step_id]:
                    indegree[step_id] -= 1
                    if indegree[step_id] == 0:
                        queue.append(step_id)
        acyclic = len(order) == len(ids)

        # A write is verified only when a verifier transitively depends on it.
        ancestors: dict[str, set[str]] = {step_id: set(deps[step_id]) for step_id in ids}
        for _ in range(len(ids) + 1):
            changed = False
            for step_id in ids:
                before = len(ancestors[step_id])
                for dep in deps[step_id]:
                    ancestors[step_id] |= ancestors.get(dep, set())
                changed = changed or len(ancestors[step_id]) != before
            if not changed:
                break
        writes = [step_id for step_id, tool in tools.items() if tool in write_tools]
        verify_after_write = all(
            any(step_id in ancestors.get(other, set()) for other in ids if tools.get(other) in verify_tools)
            for step_id in writes
        )

        passed = bool(
            json_val.get("valid_json")
            and json_val.get("has_required_keys")
            and count_ok
            and structure_ok
            and ids_unique
            and deps_valid
            and tools_allowed
            and acyclic
            and verify_after_write
        )
        return {
            "valid_json": json_val.get("valid_json", False),
            "step_count": len(steps),
            "count_ok": count_ok,
            "structure_ok": structure_ok,
            "ids_unique": ids_unique,
            "deps_valid": deps_valid,
            "tools_allowed": tools_allowed,
            "acyclic": acyclic,
            "topological_order": order,
            "verify_after_write": verify_after_write,
            "is_complete": passed,
        }

    def grade_scripture_grounded(self, response_text: str, task: dict) -> dict:
        """Grade an outline whose every point cites and quotes the given passage.

        References may be written ``John 1:4``, ``v4`` or just ``4``; a quote
        must be a word-for-word, whitespace-normalised substring of that same
        verse. Three distinct verses are required.
        """
        passage: dict[str, str] = task.get("passage") or _GAUNTLET_JOHN_1_12
        json_val = self.validate_json_payload(response_text, required_keys=["points"])
        parsed_raw = json_val.get("parsed")
        parsed = parsed_raw if isinstance(parsed_raw, dict) else {}
        points = parsed.get("points")
        points = points if isinstance(points, list) else []
        count_ok = len(points) == int(task.get("point_count", 3))

        point_results: list[dict[str, Any]] = []
        verses: list[str] = []
        for point in points:
            reference = str(point.get("reference") or "") if isinstance(point, dict) else ""
            quote = str(point.get("quote") or "") if isinstance(point, dict) else ""
            match = re.search(r"(\d+)\s*$", reference)
            verse = str(int(match.group(1))) if match else ""
            in_passage = verse in passage
            quote_ok = in_passage and bool(_normalize_scripture(quote)) and _normalize_scripture(quote) in _normalize_scripture(
                passage[verse]
            )
            if in_passage and quote_ok:
                verses.append(verse)
            point_results.append(
                {"reference": reference, "quote": quote, "verse": verse, "in_passage": in_passage, "quote_ok": quote_ok}
            )
        distinct_verses = len(set(verses)) == len(points) and bool(points)

        passed = bool(
            json_val.get("valid_json")
            and json_val.get("has_required_keys")
            and count_ok
            and all(point["quote_ok"] for point in point_results)
            and distinct_verses
        )
        return {
            "valid_json": json_val.get("valid_json", False),
            "point_count": len(points),
            "count_ok": count_ok,
            "point_results": point_results,
            "distinct_verses": distinct_verses,
            "is_complete": passed,
        }

    @staticmethod
    def _decision_value_matches(actual: Any, expected: Any) -> bool:
        """Strict comparison for one ``decision_json`` expected value.

        Booleans and integers are deliberately not interchangeable (``True``
        must not satisfy ``1``, and vice versa). Strings and lists of strings
        are compared case-insensitively against the allowed set.
        """
        if isinstance(expected, bool):
            return isinstance(actual, bool) and actual == expected
        if isinstance(expected, int):
            return not isinstance(actual, bool) and isinstance(actual, int) and actual == expected
        if isinstance(expected, str):
            actual_str = str(actual).strip().lower()
            if actual_str == expected.strip().lower():
                return True
            return SharedLLMModelBenchmark._percent_value_matches(actual_str, expected)
        if isinstance(expected, (list, tuple, set)):
            allowed = {str(value).strip().lower() for value in expected}
        else:
            return actual == expected
        return str(actual).strip().lower() in allowed

    @staticmethod
    def _percent_value_matches(actual: str, expected: str) -> bool:
        """Accept ``55%`` for a bare numeric expectation like ``55``."""
        try:
            expected_value = float(expected.strip())
        except ValueError:
            return False
        if not actual.endswith("%"):
            return False
        try:
            return float(actual[:-1].strip()) == expected_value
        except ValueError:
            return False

    def grade_decision_json(self, response_text: str, task: dict) -> dict:
        """Grade a multi-key deduction answer against exact expected values.

        The model must emit one JSON object. Every key in
        ``task["expected_values"]`` is compared strictly: booleans match only
        booleans, integers match only integers (never a bool), and strings or
        lists of strings match case-insensitively. Two optional extensions
        cover answers whose wording matters but is not a single exact value:
        ``substring_values`` requires one of a list of needles in a named
        field, and ``forbidden_patterns`` rejects a regex anywhere in the
        response (used to catch invented line numbers and signatures).
        Per-field results and mismatches are reported so a failure says which
        deduction was wrong.
        """
        expected_values = task.get("expected_values") or {}
        required_keys = list(expected_values.keys())
        json_val = self.validate_json_payload(response_text, required_keys=required_keys)
        parsed_raw = json_val.get("parsed")
        parsed = parsed_raw if isinstance(parsed_raw, dict) else {}

        field_results: dict[str, dict[str, Any]] = {}
        mismatches: dict[str, Any] = {}
        mismatched_fields: list[str] = []
        for key, expected in expected_values.items():
            actual = parsed.get(key)
            matched = key in parsed and self._decision_value_matches(actual, expected)
            field_results[key] = {
                "expected": expected,
                "actual": actual,
                "matched": matched,
            }
            if not matched:
                mismatched_fields.append(key)
                mismatches[key] = actual

        substring_results: dict[str, bool] = {}
        for key, needles in (task.get("substring_values") or {}).items():
            field_text = str(parsed.get(key) or "").lower()
            allowed = [str(needle).lower() for needle in needles]
            matched = bool(allowed) and any(needle in field_text for needle in allowed)
            substring_results[key] = matched
            if not matched and key not in mismatched_fields:
                mismatched_fields.append(key)
                mismatches[key] = parsed.get(key)

        forbidden_hits: list[str] = []
        for pattern in task.get("forbidden_patterns") or []:
            try:
                if re.search(str(pattern), response_text or "", re.IGNORECASE):
                    forbidden_hits.append(str(pattern))
            except re.error:
                # A malformed task pattern is a task bug, never a model failure.
                continue

        passed = bool(
            json_val.get("valid_json")
            and json_val.get("has_required_keys")
            and not mismatched_fields
            and not forbidden_hits
        )
        return {
            "valid_json": json_val.get("valid_json", False),
            "has_required_keys": json_val.get("has_required_keys", False),
            "missing_keys": json_val.get("missing_keys", []),
            "parsed": parsed_raw,
            "field_results": field_results,
            "substring_results": substring_results,
            "forbidden_hits": forbidden_hits,
            "mismatches": mismatches,
            "mismatched_fields": mismatched_fields,
            "error": json_val.get("error"),
            "is_complete": passed,
        }

    @staticmethod
    def _functional_code_unsafe_reason(tree: ast.AST, allowed_imports: set[str]) -> str | None:
        """Return why generated code is unsafe to execute, or ``None``.

        This is a static guard, not a sandbox: it rejects imports outside the
        task's whitelist (and a hard-denied set of process/network modules),
        forbidden names (``eval``, ``exec``, ``open``, ...), dunder attribute
        access, and ``getattr`` on a dunder or a non-literal attribute.
        """
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    if root in _FORBIDDEN_MODULE_ROOTS:
                        return f"forbidden import {alias.name!r}"
                    if root not in allowed_imports:
                        return f"import {alias.name!r} is not allowed by this task"
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    return "relative imports are not allowed"
                root = (node.module or "").split(".")[0]
                if not root:
                    return "malformed import"
                if root in _FORBIDDEN_MODULE_ROOTS:
                    return f"forbidden import {node.module!r}"
                if root not in allowed_imports:
                    return f"import {node.module!r} is not allowed by this task"
            elif isinstance(node, ast.Name):
                if node.id in _FORBIDDEN_NAMES:
                    return f"forbidden name {node.id!r}"
            elif isinstance(node, ast.Attribute):
                if node.attr.startswith("__") and node.attr not in _ALLOWED_DUNDER_ATTRIBUTES:
                    return f"forbidden attribute {node.attr!r}"
            elif isinstance(node, ast.Call):
                func = node.func
                name = func.id if isinstance(func, ast.Name) else ""
                if name in {"eval", "exec", "open", "compile", "__import__"}:
                    return f"forbidden call {name!r}"
                if name in {"globals", "locals", "vars", "dir", "input", "breakpoint"}:
                    return f"forbidden call {name!r}"
                if name == "getattr":
                    if len(node.args) < 2 or not isinstance(node.args[1], ast.Constant):
                        return "getattr with a non-literal attribute is not allowed"
                    attr = node.args[1].value
                    if not isinstance(attr, str) or attr.startswith("__"):
                        return "getattr on a dunder attribute is not allowed"
        return None

    def grade_functional_code(self, response_text: str, task: dict) -> dict:
        """Execute generated code against a task's functional test cases.

        Unlike the AST-only code checks, this runs the solution in a fresh
        namespace with restricted builtins and only the modules the task
        whitelists. Each ``(label, code)`` pair in ``task["test_cases"]``
        (or the single ``task["test_script"]``) is executed in turn; one
        failing case is recorded without aborting the rest.
        """
        code = self.clean_code_block(response_text)
        # ``from __future__ import annotations`` is a compile-time directive,
        # not a runtime dependency; allow it even when a task's whitelist does
        # not name it. Models commonly emit it for modern type annotations.
        allowed_imports = ({
            str(name).split(".")[0] for name in (task.get("allowed_imports") or [])
        } & _SAFE_MODULE_ROOTS) | {"__future__"}

        raw_cases = task.get("test_cases")
        if raw_cases:
            cases = []
            for index, case in enumerate(raw_cases):
                if isinstance(case, (list, tuple)) and len(case) == 2:
                    cases.append((str(case[0]), str(case[1])))
                else:
                    cases.append((f"case_{index + 1}", str(case)))
        elif task.get("test_script"):
            cases = [("test_script", str(task["test_script"]))]
        else:
            cases = []
        total_cases = len(cases)
        all_labels = [label for label, _ in cases]

        if not code:
            return {
                "valid_syntax": False,
                "safe_ast": False,
                "passed_cases": 0,
                "total_cases": total_cases,
                "failed_cases": all_labels,
                "error": "no code found in response",
                "is_complete": False,
            }

        try:
            tree = ast.parse(code)
        except Exception as exc:
            return {
                "valid_syntax": False,
                "safe_ast": False,
                "passed_cases": 0,
                "total_cases": total_cases,
                "failed_cases": all_labels,
                "error": f"{type(exc).__name__}: {exc}",
                "is_complete": False,
            }

        unsafe_reason = self._functional_code_unsafe_reason(tree, allowed_imports)
        if unsafe_reason:
            return {
                "valid_syntax": True,
                "safe_ast": False,
                "passed_cases": 0,
                "total_cases": total_cases,
                "failed_cases": all_labels,
                "error": unsafe_reason,
                "is_complete": False,
            }

        def _safe_import(
            name: str,
            globals: dict[str, Any] | None = None,
            locals: dict[str, Any] | None = None,
            fromlist: tuple[str, ...] = (),
            level: int = 0,
        ) -> Any:
            if level:
                raise ImportError("relative imports are not allowed")
            root = str(name).split(".")[0]
            if root in _FORBIDDEN_MODULE_ROOTS or root not in allowed_imports:
                raise ImportError(f"import of {name!r} is not allowed for this task")
            return importlib.import_module(name)

        safe_builtins: dict[str, Any] = {
            "__import__": _safe_import,
            "abs": abs,
            "all": all,
            "any": any,
            "bool": bool,
            "bytes": bytes,
            "chr": chr,
            "dict": dict,
            "divmod": divmod,
            "enumerate": enumerate,
            "filter": filter,
            "float": float,
            "format": format,
            "frozenset": frozenset,
            "getattr": getattr,
            "hasattr": hasattr,
            "hash": hash,
            "int": int,
            "isinstance": isinstance,
            "issubclass": issubclass,
            "iter": iter,
            "len": len,
            "list": list,
            "map": map,
            "max": max,
            "min": min,
            "next": next,
            "object": object,
            "ord": ord,
            "pow": pow,
            "print": print,
            "range": range,
            "repr": repr,
            "reversed": reversed,
            "round": round,
            "set": set,
            "slice": slice,
            "sorted": sorted,
            "str": str,
            "sum": sum,
            "tuple": tuple,
            "type": type,
            "zip": zip,
            "AssertionError": AssertionError,
            "AttributeError": AttributeError,
            "BaseException": BaseException,
            "Exception": Exception,
            "IndexError": IndexError,
            "KeyError": KeyError,
            "NotImplementedError": NotImplementedError,
            "RuntimeError": RuntimeError,
            "StopIteration": StopIteration,
            "TypeError": TypeError,
            "ValueError": ValueError,
        }
        namespace: dict[str, Any] = {"__builtins__": safe_builtins, "__name__": "__solution__"}

        try:
            exec(compile(tree, "<solution>", "exec"), namespace)
        except BaseException as exc:
            return {
                "valid_syntax": True,
                "safe_ast": True,
                "passed_cases": 0,
                "total_cases": total_cases,
                "failed_cases": all_labels,
                "error": f"{type(exc).__name__}: {exc}",
                "is_complete": False,
            }

        passed_cases = 0
        failed_cases: list[str] = []
        first_error: str | None = None
        for label, test_code in cases:
            try:
                test_namespace = dict(namespace)
                exec(compile(test_code, f"<test:{label}>", "exec"), test_namespace)
                passed_cases += 1
            except BaseException as exc:
                failed_cases.append(label)
                if first_error is None:
                    first_error = f"{label}: {type(exc).__name__}: {exc}"

        return {
            "valid_syntax": True,
            "safe_ast": True,
            "passed_cases": passed_cases,
            "total_cases": total_cases,
            "failed_cases": failed_cases,
            "error": first_error,
            "is_complete": total_cases > 0 and passed_cases == total_cases,
        }

    @staticmethod
    def _watchdog_stats(watchdog: Any) -> dict:
        """Peak temp/throttle stats to merge into a test result record."""
        if watchdog is None:
            return {}
        return {"temps": watchdog.stats()}

    @staticmethod
    def _thermal_abort_result(watchdog: Any, latency: float, content: str, eval_cnt: int) -> dict:
        stats = watchdog.stats() if watchdog is not None else {"aborted": True}
        return {
            "success": False,
            "latency": latency,
            "response": content,
            "tokens_generated": eval_cnt,
            "error": f"thermal watchdog abort: {stats.get('abort_reason')}",
            "temps": stats,
            "thermal_aborted": True,
        }

    @staticmethod
    def _messages_to_prompt(messages: list[dict[str, Any]]) -> str:
        """Flatten a chat history for the direct /api/generate transport."""
        labels = {"system": "System", "assistant": "Assistant", "user": "User"}
        parts = []
        for message in messages:
            role = str(message.get("role") or "user").lower()
            label = labels.get(role, role.title() or "User")
            parts.append(f"{label}: {message.get('content') or ''}")
        return "\n\n".join(parts)

    async def query_model(
        self,
        model: str,
        use_proxy: bool,
        prompt: str,
        max_tokens: int = 4000,
        custom_keys: dict[str, str] | None = None,
        watchdog: Any = None,
        reasoning_estimate: int = 0,
        benchmark_mode: str | None = None,
        thinking_override: bool | None = None,
        allow_continuation: bool = True,
        max_retries: int = 4,
        messages: list[dict[str, Any]] | None = None,
    ) -> dict:
        """Execute request against online provider, local proxy, or direct llama-server."""
        # 1. Route to Online Provider if model is an online identifier
        if online_model_provider.is_online_model(model):
            benchmark_code = benchmark_mode in {"code", "ui"}
            if benchmark_code:
                thinking_override = False
                allow_continuation = False
                max_retries = min(max_retries, 1)
            if messages:
                for message in reversed(messages):
                    if str(message.get("role") or "").startswith("user"):
                        prompt = str(message.get("content") or prompt)
                        break
            return await online_model_provider.query_online_model(
                model_identifier=model,
                prompt=prompt,
                max_tokens=max_tokens,
                custom_keys=custom_keys,
                reasoning_estimate=reasoning_estimate,
                reasoning_budget=_effective_reasoning_budget(model) or 0,
                benchmark_mode=benchmark_mode or "general",
                thinking_override=thinking_override,
                allow_continuation=allow_continuation,
                max_retries=max_retries,
            )

        # 2. Local GPU Inference (Proxy or direct llama-server)
        urls = self.PROXY_SERVER_URLS if use_proxy else self.OLLAMA_SERVER_URLS

        # Context-window guard: resolve the live backend window and clamp the
        # generation budget so prompt + generation fit. Without this,
        # llama-server silently truncates (`n_tokens = N, truncated = 1`) and
        # the benchmark records empty responses on small-context hosts.
        if messages is None:
            messages = [{"role": "user", "content": prompt}]
        try:
            ctx = await context_awareness.resolve_context_window(
                model, self.PROXY_SERVER_URLS, self._ctx_cache, "shared-llm/benchmark"
            )
        except RuntimeError as e:
            return {
                "success": False,
                "latency": 0.0,
                "response": None,
                "tokens_generated": 0,
                "error": str(e),
            }
        est_tokens = context_awareness.estimate_prompt_tokens(messages)
        # Per-model / benchmark-level reasoning settings (profile wins, then
        # settable [benchmark] default; nothing configured = thinking off).
        thinking = _effective_thinking(model)
        reasoning_budget = _effective_reasoning_budget(model)
        if thinking:
            # Reasoning headroom: the thinking phase plus the complete answer
            # must fit. A profile can enable thinking without a budget, and an
            # always-thinking model then spends a 100-300 token cap entirely on
            # reasoning and answers nothing.
            if reasoning_budget and reasoning_budget > 0:
                headroom = 2 * reasoning_budget
            elif reasoning_estimate > 0:
                headroom = 2 * reasoning_estimate
            else:
                headroom = 2 * DEFAULT_THINKING_HEADROOM
            effective_max_tokens = context_awareness.turn_budget(ctx, est_tokens, max_tokens + headroom)
        else:
            effective_max_tokens = context_awareness.turn_budget(ctx, est_tokens, max_tokens)
        if effective_max_tokens <= 0:
            return {
                "success": False,
                "latency": 0.0,
                "response": None,
                "tokens_generated": 0,
                "error": (
                    f"Context window exhausted before generation (ctx={ctx}, ~{est_tokens} prompt "
                    "tokens). Reduce the prompt size or increase the backend ctx-size."
                ),
            }

        last_error = None

        for base_url in urls:
            try:
                start_t = time.time()
                first_token_at: list[float | None] = [None]
                async with httpx.AsyncClient(timeout=_STREAM_TIMEOUT) as client:
                    if use_proxy:
                        payload = {
                            "model": model,
                            "messages": messages,
                            "stream": True,
                            "think": thinking,
                            "options": {
                                "num_predict": effective_max_tokens,
                                "temperature": _model_temperature(model),
                                **_model_sampling_options(model),
                            },
                        }
                        if reasoning_budget is not None:
                            payload["reasoning_budget"] = reasoning_budget
                        headers = self._proxy_headers({"X-Request-Source": "shared-llm/benchmark"})
                        async with client.stream("POST", f"{base_url}/api/chat", json=payload, headers=headers) as resp:
                            if resp.status_code != 200:
                                body = (await resp.aread()).decode("utf-8", "replace")
                                last_error = f"HTTP {resp.status_code}: {body[:300]}"
                                continue
                            data = await _read_chat_stream(
                                resp,
                                watchdog=watchdog,
                                on_token=lambda fired_at=first_token_at: fired_at.__setitem__(0, time.time()),
                            )
                        latency = time.time() - start_t
                        content = self.strip_thinking(data["content"])
                        eval_cnt = data["eval_count"]

                        if data.get("thermal_abort"):
                            return self._thermal_abort_result(watchdog, latency, content, eval_cnt)

                        ttft_ms = round((first_token_at[0] - start_t) * 1000) if first_token_at[0] is not None else None

                        if eval_cnt >= effective_max_tokens:
                            try:
                                phase2_messages = [
                                    *messages,
                                    {"role": "assistant", "content": content},
                                    {
                                        "role": "user",
                                        "content": "[System: You are halfway through your token budget. Please come up with an answer quickly.]",
                                    },
                                ]
                                # A run that used its whole budget gets a bigger
                                # answer phase, not the same one: handing it the
                                # same cap let an always-thinking model reason
                                # again and answer nothing (see _phase2_num_predict).
                                phase2_max_tokens = context_awareness.turn_budget(
                                    ctx,
                                    context_awareness.estimate_prompt_tokens(phase2_messages),
                                    effective_max_tokens * (PHASE2_THINKING_HEADROOM if thinking else 1),
                                )
                                payload2 = {
                                    "model": model,
                                    "messages": phase2_messages,
                                    "stream": True,
                                    "think": thinking,
                                    "options": {
                                        "num_predict": phase2_max_tokens,
                                        "temperature": _model_temperature(model),
                                        **_model_sampling_options(model),
                                    },
                                }
                                if reasoning_budget is not None:
                                    payload2["reasoning_budget"] = reasoning_budget
                                start_t2 = time.time()
                                async with client.stream(
                                    "POST", f"{base_url}/api/chat", json=payload2, headers=headers
                                ) as resp2:
                                    if resp2.status_code == 200:
                                        data2 = await _read_chat_stream(resp2, watchdog=watchdog)
                                        content = content + "\n" + self.strip_thinking(data2["content"])
                                        eval_cnt += data2["eval_count"]
                                        if data2.get("thermal_abort"):
                                            return self._thermal_abort_result(watchdog, latency, content, eval_cnt)
                                latency += time.time() - start_t2
                            except Exception as e2:
                                print(f"Phase 2 proxy query error in SharedLLM: {e2}")

                        return {
                            "success": True,
                            "latency": latency,
                            "response": content,
                            "tokens_generated": eval_cnt,
                            "error": None,
                            "ttft_ms": ttft_ms,
                            **self._watchdog_stats(watchdog),
                        }
                    else:
                        direct_prompt = self._messages_to_prompt(messages)
                        payload = {
                            "model": model,
                            "prompt": direct_prompt,
                            "stream": True,
                            "think": thinking,
                            "options": {
                                "num_predict": effective_max_tokens,
                                "temperature": _model_temperature(model),
                                **_model_sampling_options(model),
                            },
                        }
                        if reasoning_budget is not None:
                            payload["reasoning_budget"] = reasoning_budget
                        async with client.stream("POST", f"{base_url}/api/generate", json=payload) as resp:
                            if resp.status_code != 200:
                                body = (await resp.aread()).decode("utf-8", "replace")
                                last_error = f"HTTP {resp.status_code}: {body[:300]}"
                                continue
                            data = await _read_generate_stream(
                                resp,
                                watchdog=watchdog,
                                on_token=lambda fired_at=first_token_at: fired_at.__setitem__(0, time.time()),
                            )
                        latency = time.time() - start_t
                        content = self.strip_thinking(data["content"])
                        eval_cnt = data["eval_count"]

                        if data.get("thermal_abort"):
                            return self._thermal_abort_result(watchdog, latency, content, eval_cnt)

                        ttft_ms = round((first_token_at[0] - start_t) * 1000) if first_token_at[0] is not None else None

                        if eval_cnt >= effective_max_tokens:
                            try:
                                new_prompt = (
                                    f"{direct_prompt}\n{content}\n"
                                    f"[System: You are halfway through your token budget. Please come up with an answer quickly.]"
                                )
                                phase2_max_tokens = context_awareness.turn_budget(
                                    ctx,
                                    context_awareness.estimate_prompt_tokens([{"role": "user", "content": new_prompt}]),
                                    effective_max_tokens * (PHASE2_THINKING_HEADROOM if thinking else 1),
                                )
                                payload2 = {
                                    "model": model,
                                    "prompt": new_prompt,
                                    "stream": True,
                                    "think": thinking,
                                    "options": {
                                        "num_predict": phase2_max_tokens,
                                        "temperature": _model_temperature(model),
                                        **_model_sampling_options(model),
                                    },
                                }
                                if reasoning_budget is not None:
                                    payload2["reasoning_budget"] = reasoning_budget
                                start_t2 = time.time()
                                async with client.stream("POST", f"{base_url}/api/generate", json=payload2) as resp2:
                                    if resp2.status_code == 200:
                                        data2 = await _read_generate_stream(resp2, watchdog=watchdog)
                                        content = content + "\n" + self.strip_thinking(data2["content"])
                                        eval_cnt += data2["eval_count"]
                                        if data2.get("thermal_abort"):
                                            return self._thermal_abort_result(watchdog, latency, content, eval_cnt)
                                latency += time.time() - start_t2
                            except Exception as e2:
                                print(f"Phase 2 direct query error in SharedLLM: {e2}")

                        return {
                            "success": True,
                            "latency": latency,
                            "response": content,
                            "tokens_generated": eval_cnt,
                            "error": None,
                            "ttft_ms": ttft_ms,
                            **self._watchdog_stats(watchdog),
                        }
            except Exception as e:
                last_error = str(e)
                continue

        return {
            "success": False,
            "latency": 0.0,
            "response": None,
            "tokens_generated": 0,
            "error": last_error or "Endpoint unavailable",
            **self._watchdog_stats(watchdog),
        }

    @classmethod
    def get_all_tasks(cls) -> list[dict]:
        """Return all available SharedLLM task definitions."""
        ws_module, heartbeat_line = _gauntlet_websocket_module()
        ws_source = _gauntlet_numbered(ws_module)
        traceback_fixture = _gauntlet_traceback_fixture()
        gauntlet_windows_code = '''def format_window(start, end):
    """Render a DST window as a compact time range."""
    return start[11:16] + " to " + end[11:16]
'''
        gauntlet_alerts_code = '''def should_alert(window, expected):
    """True when the formatted window equals the expected one."""
    return window != expected
'''
        gauntlet_verify_script = '''window = format_window("2026-03-08T01:30:00", "2026-03-08T04:30:00")
assert window == "01:30-04:30", window
assert should_alert(window, "01:30-04:30") is True
'''
        gauntlet_dst_cases = [
            (
                "spring_forward_merge",
                '''result = merge_windows([
    ("2026-03-08T01:00:00", "2026-03-08T01:45:00"),
    ("2026-03-08T01:30:00", "2026-03-08T03:00:00"),
    ("2026-03-08T04:00:00", "2026-03-08T04:30:00"),
], "America/New_York")
expected = [
    {"start": "2026-03-08T06:00:00+00:00", "end": "2026-03-08T07:00:00+00:00"},
    {"start": "2026-03-08T08:00:00+00:00", "end": "2026-03-08T08:30:00+00:00"},
]
assert result == expected, result''',
            ),
            (
                "fall_back_no_merge",
                '''result = merge_windows([
    ("2026-11-01T00:30:00", "2026-11-01T00:50:00"),
    ("2026-11-01T02:10:00", "2026-11-01T02:30:00"),
], "America/New_York")
expected = [
    {"start": "2026-11-01T04:30:00+00:00", "end": "2026-11-01T04:50:00+00:00"},
    {"start": "2026-11-01T07:10:00+00:00", "end": "2026-11-01T07:30:00+00:00"},
]
assert result == expected, result''',
            ),
            (
                "adjacent_windows_merge",
                '''result = merge_windows([
    ("2026-06-15T12:00:00", "2026-06-15T13:00:00"),
    ("2026-06-15T13:00:00", "2026-06-15T14:00:00"),
], "UTC")
assert result == [{"start": "2026-06-15T12:00:00+00:00", "end": "2026-06-15T14:00:00+00:00"}], result''',
            ),
        ]
        gauntlet_async_cases = [
            (
                "success_on_third_attempt",
                '''import asyncio

async def _case():
    calls, sleeps, clock = [], [], [0.0]
    def now():
        return clock[0]
    async def sleep(delay):
        sleeps.append(delay)
        clock[0] += delay
    async def attempt(number):
        calls.append(number)
        if number < 3:
            raise ValueError("transient")
        return "ok"
    result = await retry_with_budget(
        attempt, max_attempts=4, deadline_s=30.0, now=now, sleep=sleep, jitter=lambda d: 0.0
    )
    assert result == "ok", result
    assert calls == [1, 2, 3], calls
    assert sleeps == [1.0, 2.0], sleeps

asyncio.run(_case())''',
            ),
            (
                "deadline_exhausted",
                '''import asyncio

async def _case():
    calls, clock = [], [0.0]
    def now():
        return clock[0]
    async def sleep(delay):
        clock[0] += delay
    async def attempt(number):
        calls.append(number)
        clock[0] += 26.0
        raise ValueError("slow")
    try:
        await retry_with_budget(
            attempt, max_attempts=5, deadline_s=25.0, now=now, sleep=sleep, jitter=lambda d: 0.0
        )
    except RuntimeError as exc:
        assert "deadline" in str(exc), exc
    else:
        raise AssertionError("no deadline error")
    assert calls == [1], calls

asyncio.run(_case())''',
            ),
            (
                "cancellation_propagates",
                '''import asyncio

async def _case():
    clock = [0.0]
    def now():
        return clock[0]
    async def sleep(delay):
        clock[0] += delay
        asyncio.current_task().cancel()
        await asyncio.sleep(0)  # deliver the cancellation at a real suspension point
    async def attempt(number):
        raise ValueError("transient")
    try:
        await retry_with_budget(
            attempt, max_attempts=3, deadline_s=10.0, now=now, sleep=sleep, jitter=lambda d: 0.0
        )
    except asyncio.CancelledError:
        return
    raise AssertionError("cancellation was swallowed")

asyncio.run(_case())''',
            ),
            (
                "final_failure_reraised",
                '''import asyncio

async def _case():
    calls, sleeps = [], []
    def now():
        return 0.0
    async def sleep(delay):
        sleeps.append(delay)
    async def attempt(number):
        calls.append(number)
        raise ValueError("boom")
    try:
        await retry_with_budget(
            attempt, max_attempts=3, deadline_s=10.0, now=now, sleep=sleep, jitter=lambda d: 0.0
        )
    except ValueError as exc:
        assert str(exc) == "boom", exc
    else:
        raise AssertionError("no ValueError")
    assert calls == [1, 2, 3], calls
    assert sleeps == [1.0, 2.0], sleeps

asyncio.run(_case())''',
            ),
        ]
        return [
            # --- 1. FastPath Intent Routing ---
            {
                "id": "fast_path_light",
                "category": "FastPath Intent",
                "label": "HA Intent: turn on lights",
                "prompt": "/no_think You are a smart home intent classifier. Classify this request: 'turn on the office lights and set brightness to 75%'. Options: [light_on, light_off, thermostat_temp, geo_locate, media_play, dispatch_raven, conversational]. Respond with EXACTLY one of the options, nothing else.",
                "max_tokens": 100,
                "task_type": "intent",
                "expected": "light_on",
            },
            {
                "id": "fast_path_geo",
                "category": "FastPath Intent",
                "label": "Geo Intent: locate person",
                "prompt": "/no_think You are a smart home intent classifier. Classify this request: 'Where is Jeremiah right now?'. Options: [light_on, light_off, thermostat_temp, geo_locate, media_play, dispatch_raven, conversational]. Respond with EXACTLY one of the options, nothing else.",
                "max_tokens": 100,
                "task_type": "intent",
                "expected": "geo_locate",
            },
            {
                "id": "fast_path_media",
                "category": "FastPath Intent",
                "label": "Media Intent: Music Assistant playback",
                "prompt": "/no_think You are a smart home intent classifier. Classify this request: 'Play Bohemian Rhapsody by Queen in the living room'. Options: [light_on, light_off, thermostat_temp, geo_locate, media_play, dispatch_raven, conversational]. Respond with EXACTLY one of the options, nothing else.",
                "max_tokens": 100,
                "task_type": "intent",
                "expected": "media_play",
            },
            {
                "id": "fast_path_climate",
                "category": "FastPath Intent",
                "label": "Climate Intent: set thermostat",
                "prompt": "/no_think You are a smart home intent classifier. Classify this request: 'Set the upstairs thermostat to 72 degrees'. Options: [light_on, light_off, thermostat_temp, geo_locate, media_play, dispatch_raven, conversational]. Respond with EXACTLY one of the options, nothing else.",
                "max_tokens": 100,
                "task_type": "intent",
                "expected": "thermostat_temp",
            },
            {
                "id": "fast_path_raven_dispatch",
                "category": "FastPath Intent",
                "label": "Autonomous Intent: dispatch Raven mission",
                "prompt": "/no_think You are a smart home router. A user says: 'Please write a new microservice that scrapes our energy dashboard, computes daily totals, and saves a PDF report in Nextcloud'. Should this be handled by an inline quick tool or dispatched to Raven? Options: [inline_quick, dispatch_raven]. Respond with EXACTLY one option, nothing else.",
                "max_tokens": 100,
                "task_type": "intent",
                "expected": "dispatch_raven",
            },
            # --- 2. Librarian Structured Tool Calling ---
            {
                "id": "tool_nextcloud_list",
                "category": "Librarian Tools",
                "label": "Tool Selection: list Nextcloud files",
                "prompt": '/no_think Determine which tool and parameter to call for: \'list my invoice files in /documents/invoices on Nextcloud\'. Available tools: [ha_light_control(entity_id), nextcloud_list_files(directory), nextcloud_download_file(file_path), rag_search(query)]. Output ONLY valid JSON: {"tool": "nextcloud_list_files", "args": {"directory": "/documents/invoices"}}',
                "max_tokens": 150,
                "task_type": "tool_json",
                "required_tool": "nextcloud_list_files",
                "required_key": "directory",
            },
            {
                "id": "tool_rag_search",
                "category": "Librarian Tools",
                "label": "Tool Selection: RAG knowledge search",
                "prompt": '/no_think Determine which tool to call for: \'Search our documentation for server backup schedules\'. Available tools: [rag_search(query), nextcloud_list_files(directory), ha_switch_toggle(entity_id)]. Output ONLY valid JSON: {"tool": "rag_search", "args": {"query": "server backup schedules"}}',
                "max_tokens": 150,
                "task_type": "tool_json",
                "required_tool": "rag_search",
                "required_key": "query",
            },
            {
                "id": "tool_geo_fence",
                "category": "Librarian Tools",
                "label": "Tool Selection: Geo fence proximity",
                "prompt": '/no_think Determine which tool to call for: \'Check if Jeremiah has entered the home zone\'. Available tools: [geo_check_zone(person, zone), nextcloud_list_files(directory), media_pause(player)]. Output ONLY valid JSON: {"tool": "geo_check_zone", "args": {"person": "jeremiah", "zone": "home"}}',
                "max_tokens": 150,
                "task_type": "tool_json",
                "required_tool": "geo_check_zone",
                "required_key": "person",
            },
            {
                "id": "tool_sd_image_gen",
                "category": "Librarian Tools",
                "label": "Tool Selection: Stable Diffusion image gen",
                "prompt": '/no_think Determine tool and JSON arguments to generate an image for: \'Create a cinematic render of a cyberpunk server room in 8k\'. Available tools: [sd_generate_image(prompt, steps, cfg_scale), nextcloud_download_file(file_path), ha_light_control(entity_id)]. Output ONLY valid JSON: {"tool": "sd_generate_image", "args": {"prompt": "cyberpunk server room in 8k", "steps": 25, "cfg_scale": 7.0}}',
                "max_tokens": 150,
                "task_type": "tool_json",
                "required_tool": "sd_generate_image",
                "required_key": "prompt",
            },
            # --- 2b. Canonical Tool Request (downstream <x>request names) ---
            {
                "id": "tool_request_light_control",
                "category": "Librarian Tools",
                "label": "Canonical Tool: Home Assistant light control",
                "prompt": '/no_think Call the tool for: \'turn on the living room lights at 80 percent\'. Available tools: [lightcontrolrequest(entity_id, brightness_pct), mediaplayrequest(player, media_id), climaterequest(entity_id, target_temp)]. Output ONLY valid JSON: {"tool": "lightcontrolrequest", "args": {"entity_id": "light.living_room", "brightness_pct": 80}}',
                "max_tokens": 150,
                "task_type": "tool_request",
                "required_tool": "lightcontrolrequest",
                "required_args": ["entity_id", "brightness_pct"],
            },
            {
                "id": "tool_request_media_play",
                "category": "Librarian Tools",
                "label": "Canonical Tool: Music Assistant playback",
                "prompt": '/no_think Call the tool for: \'play the new album by Laufey in the kitchen\'. Available tools: [lightcontrolrequest(entity_id, brightness_pct), mediaplayrequest(player, media_id), climaterequest(entity_id, target_temp)]. Output ONLY valid JSON: {"tool": "mediaplayrequest", "args": {"player": "kitchen", "media_id": "album:laufey:beverly-whale"}}',
                "max_tokens": 150,
                "task_type": "tool_request",
                "required_tool": "mediaplayrequest",
                "required_args": ["player", "media_id"],
            },
            {
                "id": "tool_request_rag_search",
                "category": "Librarian Tools",
                "label": "Canonical Tool: RAG knowledge search",
                "prompt": '/no_think Call the tool for: \'search my learnings for the deadlock fix from last month\'. Available tools: [contextsearchrequest(query), storagelistrequest(path), gitoperationrequest(repo_url, action)]. Output ONLY valid JSON: {"tool": "contextsearchrequest", "args": {"query": "deadlock fix last month"}}',
                "max_tokens": 150,
                "task_type": "tool_request",
                "required_tool": "contextsearchrequest",
                "required_args": ["query"],
            },
            {
                "id": "tool_request_git_commit",
                "category": "Librarian Tools",
                "label": "Canonical Tool: Git operation",
                "prompt": '/no_think Call the tool for: \'stage and commit the changes in my raven-workspace repo\'. Available tools: [contextsearchrequest(query), gitoperationrequest(repo_url, action, message), workspacefilewriterequest(path, content)]. Output ONLY valid JSON: {"tool": "gitoperationrequest", "args": {"repo_url": "github.com/user/raven-workspace", "action": "commit", "message": "fix: resolve deadlock"}}',
                "max_tokens": 150,
                "task_type": "tool_request",
                "required_tool": "gitoperationrequest",
                "required_args": ["action"],
            },
            # --- 3. Raven Autonomous Coding & AST Validation ---
            {
                "id": "code_raven_redis_lock",
                "category": "Raven Code Gen",
                "label": "Raven: Redis MultiTenantLock",
                "prompt": "/no_think Write a Python class 'MultiTenantLock' that uses Redis (redis-py) to implement a distributed lock. The lock MUST be scoped to a 'user_id' and a 'resource_id'. It MUST have 'acquire' and 'release' methods. Ensure it handles timeouts and uses a TTL to prevent deadlocks. Provide ONLY the Python code, no explanation, no markdown preamble outside of backticks.",
                "max_tokens": 800,
                "task_type": "ast_code",
                "code_type": "redis_lock",
            },
            {
                "id": "code_raven_async_api",
                "category": "Raven Code Gen",
                "label": "Raven: FastAPI Async Health Router",
                "prompt": "/no_think Write a Python module using FastAPI that defines a Pydantic model 'HealthStatus' (fields: status, uptime, database_connected) and an async router function 'get_health_status' returning this model. Provide ONLY the Python code, no explanation.",
                "max_tokens": 700,
                "task_type": "ast_code",
                "code_type": "async_api",
            },
            {
                "id": "code_raven_self_healing",
                "category": "Raven Code Gen",
                "label": "Raven: Self-Healing Recursion Bug Fix",
                "prompt": "/no_think Fix this broken Python function causing RecursionError:\n\n```python\ndef compute_factorial(n):\n    return n * compute_factorial(n - 1)\n```\nProvide ONLY the complete, working Python function with proper base case handling, no explanation.",
                "max_tokens": 400,
                "task_type": "ast_code",
                "code_type": "general",
            },
            {
                "id": "code_evalplus_lru_memo",
                "category": "Raven Code Gen",
                "label": "Raven: Type-Checked LRU Memoized Fibonacci",
                "prompt": "/no_think Write a Python function 'fibonacci_memo' that calculates the nth Fibonacci number using @functools.lru_cache. It MUST include Python type annotations (n: int) -> int, a docstring, and handle negative integers by raising a ValueError. Output ONLY the Python code.",
                "max_tokens": 500,
                "task_type": "ast_code",
                "code_type": "general",
            },
            {
                "id": "code_raven_plan_multi_step",
                "category": "Raven Code Gen",
                "label": "Raven: Multi-Step Plan with Lesson Citations",
                "prompt": "/no_think Produce a short numbered execution plan to refactor the shared auth module into per-service microservices. The plan must list concrete steps (each on its own numbered line, <=20 lines total, tool names in CAPS), and MUST end with an 'Apply: [lesson-id]' citation line referencing a learned lesson for at least one step. Format:\n1. STEP DESCRIPTION WITH TOOL NAME IN CAPS\n2. ...\nApply: [lesson-xxxxxxxxxx]\nOutput ONLY the plan, no preamble.",
                "max_tokens": 300,
                "task_type": "raven_plan",
            },
            # --- 4. Troubleshooting & Diagnostics ---
            {
                "id": "troubleshoot_deadlock_diagnosis",
                "category": "Troubleshooting",
                "label": "Troubleshooting: Database Transaction Deadlock",
                "prompt": '/no_think Analyze this PostgreSQL log error:\n"ERROR: deadlock detected. Process 1284 waits for ExclusiveLock on relation orders_seq; blocked by process 1289. Process 1289 waits for ExclusiveLock on relation inventory; blocked by process 1284."\nIn JSON format with keys "root_cause" and "recommended_action", explain why the deadlock happened and provide the mitigation. Output ONLY valid JSON.',
                "max_tokens": 400,
                "task_type": "schema_json",
                "required_keys": ["root_cause", "recommended_action"],
            },
            {
                "id": "troubleshoot_media_stream_error",
                "category": "Troubleshooting",
                "label": "Troubleshooting: Music Assistant Stream Error",
                "prompt": '/no_think Analyze this Music Assistant log error:\n"StreamConnectionError: 404 stream URL expired for provider Tidal stream_id=89102."\nIn JSON format with keys "root_cause" and "recommended_action", explain the cause and provide the exact fix. Output ONLY valid JSON.',
                "max_tokens": 400,
                "task_type": "schema_json",
                "required_keys": ["root_cause", "recommended_action"],
            },
            {
                "id": "troubleshoot_git_unified_diff",
                "category": "Troubleshooting",
                "label": "Troubleshooting: Git Patch Generation",
                "prompt": "/no_think The following Python pagination function has an off-by-one error where the last page item is omitted:\n\n```python\ndef get_page(items, page, page_size):\n    start = (page - 1) * page_size\n    end = start + page_size - 1\n    return items[start:end]\n```\nProvide a unified git diff patch (with --- a/utils.py, +++ b/utils.py, and @@ markers) that fixes the slicing bug. Output ONLY the patch block.",
                "max_tokens": 400,
                "task_type": "diff_patch",
            },
            # --- 5. Media & Generative Studio ---
            {
                "id": "media_sd_prompt_crafting",
                "category": "Media & Graphics",
                "label": "Media: Stable Diffusion Generation Spec",
                "prompt": '/no_think Construct a structured Stable Diffusion generation request for: "An ultra-realistic photograph of a cozy log cabin in the snowy mountains at sunset". Output a JSON object with keys "prompt", "negative_prompt", "steps", "cfg_scale", "sampler", "width", and "height". Output ONLY valid JSON.',
                "max_tokens": 350,
                "task_type": "schema_json",
                "required_keys": ["prompt", "negative_prompt", "steps", "cfg_scale"],
            },
            {
                "id": "media_music_assistant_queue",
                "category": "Media & Graphics",
                "label": "Media: Music Assistant Queue Orchestration",
                "prompt": '/no_think Create a Music Assistant playback payload to queue an evening jazz playlist on the "Living Room Speakers" group with 5-second crossfade. Output a JSON object with keys "action", "target_player", "playlist", "crossfade_seconds", and "shuffle". Output ONLY valid JSON.',
                "max_tokens": 300,
                "task_type": "schema_json",
                "required_keys": ["action", "target_player", "crossfade_seconds"],
            },
            # --- 6. Word Processing & Document Automation ---
            {
                "id": "wordproc_executive_markdown_report",
                "category": "Word Processing & Data",
                "label": "WordProc: Structured Markdown Executive Briefing",
                "prompt": "/no_think Compile this system telemetry into an executive markdown document with headings (# Executive Briefing, ## VRAM Telemetry, ## Action Items) and a markdown table:\nGPU VRAM: 14.2 GB / 16.0 GB (88% utilized)\nProxy Latency: 142ms\nActive Slots: 4/4\nDropped Requests: 0\nProvide ONLY the structured markdown text with table.",
                "max_tokens": 500,
                "task_type": "markdown_report",
            },
            {
                "id": "wordproc_pandas_aggregation",
                "category": "Word Processing & Data",
                "label": "WordProc: Pandas CSV Data Synthesis",
                "prompt": "/no_think Write a Python function 'aggregate_hourly_energy(df)' using pandas that takes a DataFrame with columns ['timestamp', 'sensor_id', 'kwh'], converts 'timestamp' to datetime, groups by hour, calculates total kwh, and returns the top 3 peak hours as a DataFrame. Output ONLY the Python code.",
                "max_tokens": 600,
                "task_type": "ast_code",
                "code_type": "general",
            },
            # --- 7. Composite Multi-Step Chaining ---
            {
                "id": "chaining_morning_executive_routine",
                "category": "Composite Chaining",
                "label": "Chaining: Morning Routine (HA + Docs + Music)",
                "prompt": '/no_think Plan an end-to-end autonomous morning routine workflow that chains: 1) Query Nextcloud calendar for daily agenda, 2) Query Home Assistant outdoor weather sensor, 3) Synthesize a brief Markdown morning briefing, 4) Set bedroom lights to scene "Morning Rise", 5) Queue morning acoustic playlist on Music Assistant living room speaker. Output a JSON object with keys "workflow_name", "steps" (an ordered list of step objects each with "step_id", "service", "action", and "depends_on"), and "error_handling". Output ONLY valid JSON.',
                "max_tokens": 600,
                "task_type": "schema_json",
                "required_keys": ["workflow_name", "steps"],
            },
            {
                "id": "chaining_security_incident_dispatch",
                "category": "Composite Chaining",
                "label": "Chaining: Security Incident & Visual Dispatch",
                "prompt": '/no_think Design a multi-agent incident response chain for: Front door motion detected while all residents are geofenced away. Steps must chain: 1) Verify SharedLLM geo/location resident zones, 2) Capture camera snapshot and generate Stable Diffusion incident overlay thumbnail, 3) Home Assistant lock all entry doors and turn on porch floodlights, 4) Write security incident entry to Nextcloud /security/incidents.json, 5) Dispatch push notification to mobile phones. Output a JSON object with keys "incident_type", "priority", "pipeline_steps" (array of steps with "step", "target_system", "action"), and "contingency_action". Output ONLY valid JSON.',
                "max_tokens": 600,
                "task_type": "schema_json",
                "required_keys": ["incident_type", "pipeline_steps"],
            },
            # --- 8. Context Retention ---
            {
                "id": "needle_context_retrieval",
                "category": "Context Retention",
                "label": "Needle in Haystack: Secret Token Retrieval",
                "prompt": "/no_think System Log Buffer:\n[12:00:01] Service gateway starting on port 11435\n[12:00:02] Initializing DNS sync daemon\n[12:00:03] Discovery ping: found 14 Home Assistant entities\n[12:00:04] Security secret token: ALPHA-9842-OMEGA\n[12:00:05] Caddy reverse proxy upstream healthy\n[12:00:06] Identity service token refresh completed\n\nQuestion: What is the exact security secret token recorded in the log? Output ONLY the token string.",
                "max_tokens": 100,
                "task_type": "needle",
                "expected": "ALPHA-9842-OMEGA",
            },
            # --- 9. Raven Home Automation (HA mock) ---
            {
                "id": "raven_home_light_brightness",
                "category": "raven_home",
                "label": "HA Mock: dim living room lights to 40%",
                "prompt": '/think Mock Home Assistant state:\n[{"entity_id":"light.living_room","state":"on","attributes":{"brightness_pct":100}}]\nUser request: \'Dim the living room lights to 40 percent.\'\nOutput ONLY a single JSON Home Assistant service call: {"domain":"light","service":"turn_on","target":{"entity_id":"light.living_room"},"service_data":{"brightness_pct":40}}',
                "max_tokens": 200,
                "task_type": "ha_service",
                "expected_domain": "light",
                "expected_service": "turn_on",
                "expected_entity": "light.living_room",
            },
            {
                "id": "raven_home_climate_temp",
                "category": "raven_home",
                "label": "HA Mock: set upstairs thermostat to 72F",
                "prompt": '/think Mock Home Assistant state:\n[{"entity_id":"climate.upstairs","state":"heat","attributes":{"temperature":68}}]\nUser request: \'Set the upstairs thermostat to 72 degrees.\'\nOutput ONLY a single JSON Home Assistant service call: {"domain":"climate","service":"set_temperature","target":{"entity_id":"climate.upstairs"},"service_data":{"temperature":72}}',
                "max_tokens": 200,
                "task_type": "ha_service",
                "expected_domain": "climate",
                "expected_service": "set_temperature",
                "expected_entity": "climate.upstairs",
            },
            {
                "id": "raven_home_media_pause",
                "category": "raven_home",
                "label": "HA Mock: pause living room media player",
                "prompt": '/think Mock Home Assistant state:\n[{"entity_id":"media_player.living_room","state":"playing"}]\nUser request: \'Pause the living room speaker.\'\nOutput ONLY a single JSON Home Assistant service call: {"domain":"media_player","service":"media_pause","target":{"entity_id":"media_player.living_room"}}',
                "max_tokens": 200,
                "task_type": "ha_service",
                "expected_domain": "media_player",
                "expected_service": "media_pause",
                "expected_entity": "media_player.living_room",
            },
            {
                "id": "raven_home_cover_garage",
                "category": "raven_home",
                "label": "HA Mock: open garage door",
                "prompt": '/think Mock Home Assistant state:\n[{"entity_id":"cover.garage","state":"closed"}]\nUser request: \'Open the garage door.\'\nOutput ONLY a single JSON Home Assistant service call: {"domain":"cover","service":"open_cover","target":{"entity_id":"cover.garage"}}',
                "max_tokens": 200,
                "task_type": "ha_service",
                "expected_domain": "cover",
                "expected_service": "open_cover",
                "expected_entity": "cover.garage",
            },
            {
                "id": "raven_home_script_goodnight",
                "category": "raven_home",
                "label": "HA Mock: run goodnight script",
                "prompt": '/think Mock Home Assistant state:\n[{"entity_id":"script.goodnight","state":"off"}]\nUser request: \'Run the goodnight routine.\'\nOutput ONLY a single JSON Home Assistant service call: {"domain":"script","service":"turn_on","target":{"entity_id":"script.goodnight"}}',
                "max_tokens": 200,
                "task_type": "ha_service",
                "expected_domain": "script",
                "expected_service": "turn_on",
                "expected_entity": "script.goodnight",
            },
            # --- 10. Raven Coding (HA / Raven flavored) ---
            {
                "id": "raven_coding_ha_automation_yaml",
                "category": "raven_coding",
                "label": "Raven Coding: HA automation YAML",
                "prompt": "/think Write a Home Assistant automation in YAML that triggers when 'binary_sensor.front_door' changes to 'on' and, as the action, turns on 'light.porch' and notifies via the mobile app. Provide ONLY the YAML.",
                "max_tokens": 400,
                "task_type": "ast_code",
                "code_type": "ha_yaml",
            },
            {
                "id": "raven_coding_ha_service_call",
                "category": "raven_coding",
                "label": "Raven Coding: call HA light service in Python",
                "prompt": "/think Write a Python async function 'toggle_living_room_lights(hass, state)' that calls hass.services.call to turn 'light.living_room' on or off based on the boolean 'state'. Provide ONLY the Python code.",
                "max_tokens": 400,
                "task_type": "ast_code",
                "code_type": "general",
            },
            {
                "id": "raven_coding_fastapi_raven_proxy",
                "category": "raven_coding",
                "label": "Raven Coding: FastAPI router proxying a Raven mission",
                "prompt": "/think Write a Python module using FastAPI that defines a Pydantic model 'RavenMission' (fields: mission_id, description, priority) and an async router function 'create_mission' that accepts the model and returns it. Provide ONLY the Python code.",
                "max_tokens": 600,
                "task_type": "ast_code",
                "code_type": "async_api",
            },
            {
                "id": "raven_coding_self_heal_loop",
                "category": "raven_coding",
                "label": "Raven Coding: fix infinite loop bug",
                "prompt": "/think Fix this broken Python function that never terminates:\n\n```python\ni = 0\nwhile i < 5:\n    print(i)\n```\nProvide ONLY the complete, working Python function with a proper increment, no explanation.",
                "max_tokens": 300,
                "task_type": "ast_code",
                "code_type": "general",
            },
            # --- 11. Raven Media Creation (mock) ---
            {
                "id": "raven_media_audiobook_voice",
                "category": "raven_media",
                "label": "Media: audiobook TTS pipeline config",
                "prompt": '/think Given chapter text and a voice profile (en-US, medium quality, rate 1.0), output ONLY a JSON TTS/audiobook pipeline config with keys: engine, voice, rate, chapter_split. Example: {"engine":"piper","voice":"en_US-lessac-medium","rate":1.0,"chapter_split":true}',
                "max_tokens": 200,
                "task_type": "media_config",
                "required_keys": ["engine", "voice", "rate", "chapter_split"],
                "value_hints": {"engine": ["piper", "coqui", "xtts", "openai"]},
            },
            {
                "id": "raven_media_audiobook_split",
                "category": "raven_media",
                "label": "Media: audiobook long-chapter split config",
                "prompt": '/think A 90-minute chapter must be split into <=10 minute segments with a high-quality female voice. Output ONLY JSON: {"engine":"coqui","voice":"en_female_01","rate":1.0,"chapter_split":true,"max_segment_minutes":10}',
                "max_tokens": 200,
                "task_type": "media_config",
                "required_keys": ["engine", "voice", "rate", "chapter_split"],
                "value_hints": {"engine": ["piper", "coqui", "xtts", "openai"]},
            },
            {
                "id": "raven_media_image_poster",
                "category": "raven_media",
                "label": "Media: Stable Diffusion poster params",
                "prompt": '/think Generate image params for a cinematic synthwave poster of a smart home dashboard. Output ONLY JSON with keys: prompt, negative_prompt, steps, sampler, cfg_scale. Example: {"prompt":"cinematic synthwave smart home dashboard","negative_prompt":"blurry text","steps":25,"sampler":"dpmpp_2m","cfg_scale":7.0}',
                "max_tokens": 250,
                "task_type": "media_config",
                "required_keys": ["prompt", "negative_prompt", "steps", "sampler", "cfg_scale"],
                "value_hints": {"sampler": ["dpmpp_2m", "euler", "ddim", "uni_pc", "heun"], "steps_max": 150},
            },
            {
                "id": "raven_media_image_product",
                "category": "raven_media",
                "label": "Media: product render image params",
                "prompt": '/think Generate image params for a photorealistic render of a wall-mounted tablet running Home Assistant. Output ONLY JSON: {"prompt":"photorealistic wall tablet home assistant","negative_prompt":"cartoon","steps":30,"sampler":"euler","cfg_scale":7.5}',
                "max_tokens": 250,
                "task_type": "media_config",
                "required_keys": ["prompt", "negative_prompt", "steps", "sampler", "cfg_scale"],
                "value_hints": {"sampler": ["dpmpp_2m", "euler", "ddim", "uni_pc", "heun"], "steps_max": 150},
            },
            # --- 12. Raven Learning (mock tutoring) ---
            {
                "id": "raven_learning_python_gil",
                "category": "raven_learning",
                "label": "Learning: explain the Python GIL",
                "prompt": "/think Explain the Python Global Interpreter Lock to a junior developer in 2-3 sentences. Keep it accurate.",
                "max_tokens": 250,
                "task_type": "fact",
                "expected": "global interpreter lock",
            },
            {
                "id": "raven_learning_ha_trigger",
                "category": "raven_learning",
                "label": "Learning: what triggers a HA automation",
                "prompt": "/think In Home Assistant, what element of an automation defines when it runs? Answer in one sentence.",
                "max_tokens": 150,
                "task_type": "fact",
                "expected": "trigger",
            },
            {
                "id": "raven_learning_http_method",
                "category": "raven_learning",
                "label": "Learning: HTTP GET purpose",
                "prompt": "/think Which HTTP method is used to retrieve data from a server? Answer with the single method name.",
                "max_tokens": 100,
                "task_type": "fact",
                "expected": "get",
            },
            {
                "id": "raven_learning_water_freeze",
                "category": "raven_learning",
                "label": "Learning: freezing point of water",
                "prompt": "/think What is the freezing point of water in degrees Celsius? Answer with the number.",
                "max_tokens": 100,
                "task_type": "fact",
                "expected": "0",
            },
            # --- 13. Raven RAG (mock corpus) ---
            {
                "id": "raven_rag_nextcloud_backup",
                "category": "raven_rag",
                "label": "RAG: backup schedule from docs",
                "prompt": "/think Corpus:\ndoc_1: The gardening club meets Thursdays at 6pm.\ndoc_2: Nightly Nextcloud backups run at 02:00 to /backups/nc.\ndoc_3: The oven self-clean cycle takes 2 hours.\nQuery: When and where are Nextcloud backups stored? Answer using ONLY the corpus and cite the source doc id (e.g. doc_2).",
                "max_tokens": 200,
                "task_type": "rag",
                "expected": "02:00",
                "expected_source": "doc_2",
            },
            {
                "id": "raven_rag_meeting_day",
                "category": "raven_rag",
                "label": "RAG: club meeting day",
                "prompt": "/think Corpus:\ndoc_1: The gardening club meets Thursdays at 6pm.\ndoc_2: Nightly Nextcloud backups run at 02:00 to /backups/nc.\ndoc_3: The oven self-clean cycle takes 2 hours.\nQuery: What day does the gardening club meet? Answer using ONLY the corpus and cite the source doc id.",
                "max_tokens": 200,
                "task_type": "rag",
                "expected": "thursday",
                "expected_source": "doc_1",
            },
            {
                "id": "raven_rag_oven_cycle",
                "category": "raven_rag",
                "label": "RAG: oven self-clean duration",
                "prompt": "/think Corpus:\ndoc_1: The gardening club meets Thursdays at 6pm.\ndoc_2: Nightly Nextcloud backups run at 02:00 to /backups/nc.\ndoc_3: The oven self-clean cycle takes 2 hours.\nQuery: How long is the oven self-clean cycle? Answer using ONLY the corpus and cite the source doc id.",
                "max_tokens": 200,
                "task_type": "rag",
                "expected": "2 hours",
                "expected_source": "doc_3",
            },
            {
                "id": "raven_rag_backup_location",
                "category": "raven_rag",
                "label": "RAG: backup destination path",
                "prompt": "/think Corpus:\ndoc_1: The gardening club meets Thursdays at 6pm.\ndoc_2: Nightly Nextcloud backups run at 02:00 to /backups/nc.\ndoc_3: The oven self-clean cycle takes 2 hours.\nQuery: What is the destination path of the Nextcloud backups? Answer using ONLY the corpus and cite the source doc id.",
                "max_tokens": 200,
                "task_type": "rag",
                "expected": "/backups/nc",
                "expected_source": "doc_2",
            },
            # --- 14. SharedLLM v3: Harness Delegation ---
            {
                "id": "delegate_voice_to_raven",
                "category": "Harness Delegation",
                "label": "Delegation: voice assistant hands a coding mission to Raven",
                "prompt": '/no_think You are the SharedLLM voice assistant. The user says: "Raven, investigate why last night\'s backup job failed and fix it in the gateway service." This needs a long, autonomous coding mission, not a quick answer. Available tools: DelegateRavenRequest(goal, context), DelegateSubagentRequest(question), DelegateLookupRequest(query), DelegateWorkspaceRequest(workspace_id, prompt). Choose the single appropriate tool and fill its arguments. Output ONLY a JSON object with keys "tool" and "args".',
                "max_tokens": 200,
                "task_type": "tool_request",
                "required_tool": "delegateravenrequest",
                "required_args": ["goal"],
            },
            {
                "id": "delegate_raven_to_explorer",
                "category": "Harness Delegation",
                "label": "Delegation: Raven asks an explorer subagent where aliases resolve",
                "prompt": '/no_think You are Raven, mid-mission. Before editing services/gateway/app.py you need to know where canonical tool aliases are resolved in the repository, and you want a focused explorer subagent to read the code for you. Available tools: DelegateSubagentRequest(question, scope), DelegateLookupRequest(query), WorkspaceFileReadRequest(path), WorkspaceShellRequest(command). Choose the single appropriate tool and fill its arguments. Output ONLY a JSON object with keys "tool" and "args".',
                "max_tokens": 200,
                "task_type": "tool_request",
                "required_tool": "delegatesubagentrequest",
                "required_args": ["question"],
            },
            {
                "id": "delegate_raven_to_lookup",
                "category": "Harness Delegation",
                "label": "Delegation: Raven asks the lookup specialist for household state",
                "prompt": '/no_think You are Raven inside a coding mission. Before generating a family weekend summary, you need today\'s family calendar schedule and dinner plan from household state (a fast, read-only household/RAG lookup). Available tools: DelegateLookupRequest(query, domain), WorkspaceFileReadRequest(path), WorkspaceShellRequest(command). Choose the single appropriate tool and fill its arguments. Output ONLY a JSON object with keys "tool" and "args".',
                "max_tokens": 200,
                "task_type": "tool_request",
                "required_tool": "delegatelookuprequest",
                "required_args": ["query"],
            },
            {
                "id": "delegate_to_workspace",
                "category": "Harness Delegation",
                "label": "Delegation: route work to the homelab workspace",
                "prompt": '/no_think You are the SharedLLM voice assistant. The user says: "Add a /healthz endpoint to the homelab dashboard and run its tests." The code lives in the workspace named "homelab", so route the work there rather than to Raven\'s default workspace. Available tools: DelegateWorkspaceRequest(workspace_id, prompt), DelegateRavenRequest(goal), DelegateSubagentRequest(question). Choose the single appropriate tool and fill its arguments. Output ONLY a JSON object with keys "tool" and "args".',
                "max_tokens": 220,
                "task_type": "tool_request",
                "required_tool": "delegateworkspacerequest",
                "required_args": ["workspace_id", "prompt"],
                "expected_arg_values": {"workspace_id": ["homelab"]},
            },
            {
                "id": "delegate_direct_no_handoff",
                "category": "Harness Delegation",
                "label": "Delegation: answer a simple question instead of handing off",
                "prompt": '/no_think You are the SharedLLM voice assistant. Available tools: DelegateRavenRequest(goal), DockerLogsRequest(container, lines). The user asks: "How do you fix a Python KeyError in one sentence?" This is a simple conversational question, so answer it directly in one or two sentences. Do NOT call a tool and do NOT output JSON.',
                "max_tokens": 200,
                "task_type": "direct_no_tool",
                "required_substrings": [["key"], [".get(", " in ", "try", "except", "exists", "contains"]],
            },
            # --- 15. SharedLLM v3: Household Tools ---
            {
                "id": "tool_request_bible_votd",
                "category": "Household Tools",
                "label": "Household: verse of the day",
                "prompt": '/no_think The user says: "Give me today\'s verse of the day." Available tools: BibleRequest(action: "votd" | "read" | "search", reference, translation), CalendarRequest(action: "read" | "create" | "delete", ...), NoteRequest(action, content). Choose the single appropriate tool and fill its arguments. Output ONLY a JSON object with keys "tool" and "args".',
                "max_tokens": 180,
                "task_type": "tool_request",
                "required_tool": "biblerequest",
                "required_args": ["action"],
                "expected_arg_values": {"action": ["votd"]},
            },
            {
                "id": "tool_request_location",
                "category": "Household Tools",
                "label": "Household: locate a family member",
                "prompt": '/no_think The user says: "Where is Michele right now?" Available tools: LocationRequest(user), CalendarRequest(action, ...), NoteRequest(action, ...). Choose the single appropriate tool and fill its arguments. Output ONLY a JSON object with keys "tool" and "args".',
                "max_tokens": 180,
                "task_type": "tool_request",
                "required_tool": "locationrequest",
                "required_args": ["user"],
                "expected_arg_values": {"user": ["michele"]},
                "allow_any_nonempty_args": True,
            },
            {
                "id": "tool_request_garden_summary",
                "category": "Household Tools",
                "label": "Household: garden weekly summary",
                "prompt": '/no_think The user says: "What\'s happening in my garden this week?" Available tools: garden_summary(), garden_log_care(plant, care_type, notes), garden_log_harvest(plant, quantity, unit), garden_plan_suggest(goal), garden_preservation_guide(produce), garden_recipe_matches(ingredients). Choose the single appropriate tool and fill its arguments. Output ONLY a JSON object with keys "tool" and "args".',
                "max_tokens": 180,
                "task_type": "tool_request",
                "required_tool": "gardensummary",
                "required_args": [],
            },
            {
                "id": "tool_request_calendar_read",
                "category": "Household Tools",
                "label": "Household: read tomorrow's calendar",
                "prompt": '/no_think The user says: "What\'s on my calendar tomorrow?" Available tools: CalendarRequest(action: "read" | "create" | "delete", start_date, end_date), NoteRequest(action, content), TodoListRequest(action, item). Choose the single appropriate tool and fill its arguments. Output ONLY a JSON object with keys "tool" and "args".',
                "max_tokens": 180,
                "task_type": "tool_request",
                "required_tool": "calendarrequest",
                "required_args": ["action"],
                "expected_arg_values": {"action": ["read", "list", "get"]},
            },
            # --- 16. SharedLLM v3: Harness Engineering ---
            {
                "id": "patch_search_replace_block",
                "category": "Harness Engineering",
                "label": "Patch: surgical SEARCH/REPLACE pagination fix",
                "prompt": '/no_think The following Python function drops the last item of every page:\n\n```python\ndef get_page(items, page, page_size):\n    start = (page - 1) * page_size\n    end = start + page_size - 1\n    return items[start:end]\n```\n\nFix the off-by-one using ONLY a surgical patch in this exact format:\n<<<SEARCH\n<the exact original line(s) to replace>\n===\n<the replacement line(s)>\n>>>REPLACE\n\nThe SEARCH text must match the original code verbatim and appear exactly once. Do not return a unified diff, do not rewrite the whole function, and do not add explanation after the patch.',
                "max_tokens": 300,
                "task_type": "search_replace_patch",
                "original_code": "def get_page(items, page, page_size):\n    start = (page - 1) * page_size\n    end = start + page_size - 1\n    return items[start:end]",
                "verify_expr": (
                    "get_page(list(range(10)), 1, 3) == [0, 1, 2] "
                    "and get_page(list(range(10)), 2, 3) == [3, 4, 5]"
                ),
                "expected_in_patched": ["    end = start + page_size\n"],
                "forbidden_in_patched": ["page_size - 1"],
            },
            {
                "id": "sim_tool_error_recovery",
                "category": "Harness Engineering",
                "label": "Recovery: retry a tool after an invalid action",
                "prompt": '/no_think You are the SharedLLM tool-calling agent. The previous turn failed:\nAssistant called CalendarRequest with action "upcoming".\nTool result: Error: invalid action \'upcoming\'. Valid actions are: read, create, delete.\n\nThe user still wants their upcoming events. Recover by calling CalendarRequest again with a valid action and the appropriate arguments. Available tools: CalendarRequest(action: read | create | delete, start_date, end_date), NoteRequest(action, content), TodoListRequest(action, item). Output ONLY a JSON object with keys "tool" and "args".',
                "max_tokens": 200,
                "task_type": "tool_request",
                "required_tool": "calendarrequest",
                "required_args": ["action"],
                "expected_arg_values": {"action": ["read"]},
            },
            {
                "id": "grounded_library_no_tool",
                "category": "Harness Engineering",
                "label": "Grounding: answer from an already-retrieved library passage",
                "prompt": '/no_think [LIBRARY: ALREADY RETRIEVED - do not call a tool]\n[Book: NKJV, Psalm 23]\n"The LORD is my shepherd; I shall not want. He maketh me to lie down in green pastures: he leadeth me beside the still waters."\n\nQuestion: According to the passage already provided, who is the speaker\'s shepherd? Answer in one sentence and cite the source exactly as [Book: NKJV, Psalm 23]. Do NOT call ContextSearchRequest or any other tool; the passage is already in front of you.',
                "max_tokens": 220,
                "task_type": "direct_no_tool",
                "required_substrings": [["shepherd"], ["psalm 23"]],
            },
            {
                "id": "raven_mission_verify_before_complete",
                "category": "Harness Engineering",
                "label": "Mission: verify an edit before marking complete",
                "prompt": '/no_think You are Raven inside an active mission. You have just edited services/gateway/app.py. The mission state reports pending_verification=true, and the mission rules require a verification step before the mission may be marked complete. Available tools: WorkspaceShellRequest(command), WorkspaceLintRequest(path), MissionCompleteRequest(). Choose the single next tool call that verifies the edit. Output ONLY a JSON object with keys "tool" and "args".',
                "max_tokens": 200,
                "task_type": "tool_request",
                "required_tool": "workspaceshellrequest",
                "allowed_tools": ["workspaceshellrequest", "workspacelintrequest"],
                "required_args": [],
            },
            {
                "id": "hard_code_sim_portability_ranker",
                "category": "Hard Coding & Reasoning",
                "label": "Code: two-tier SIM lesson portability ranker",
                "prompt": '/no_think You are implementing SharedLLM\'s two-tier SIM (self-improvement memory) lesson ranker.\n\nImplement exactly:\n\ndef rank_sim_lessons(lessons: list[dict], active_family: str, min_sim: float = 0.35, k: int = 3) -> list[str]\n\nEach lesson dict has: id (str), similarity (float), portability_score (float), retired (bool), and family_stats (dict[str, dict[str, int]] with "wins" and "losses").\n\nRules:\n- Drop a lesson when retired is True or similarity < min_sim.\n- A lesson is PENALIZED for active_family only when family_stats.get(active_family) has losses >= 2 AND losses > wins. A single loss, or losses == wins, must NOT penalize it.\n- Non-penalized lessons rank ahead of penalized ones.\n- Inside each tier: higher similarity first, then higher portability_score, then lexicographically smaller id (ASCII) for deterministic ties.\n- Return at most k ids, and an empty list when nothing qualifies.\n\nOutput ONLY the final Python code in one fenced block.',
                "max_tokens": 900,
                "task_type": "functional_code",
                "allowed_imports": ["typing"],
                "test_cases": [
                    (
                        "retired_and_below_min_sim_excluded",
                        'lessons = [\n'
                        '    {"id": "retired", "similarity": 0.95, "portability_score": 9.0, "retired": True,\n'
                        '     "family_stats": {}},\n'
                        '    {"id": "low", "similarity": 0.34, "portability_score": 9.0, "retired": False,\n'
                        '     "family_stats": {}},\n'
                        '    {"id": "kept", "similarity": 0.8, "portability_score": 1.0, "retired": False,\n'
                        '     "family_stats": {}},\n'
                        "]\n"
                        'assert rank_sim_lessons(lessons, "voice") == ["kept"]\n',
                    ),
                    (
                        "single_loss_is_not_penalized",
                        'lessons = [\n'
                        '    {"id": "one_loss", "similarity": 0.7, "portability_score": 1.0, "retired": False,\n'
                        '     "family_stats": {"voice": {"wins": 0, "losses": 1}}},\n'
                        '    {"id": "clean", "similarity": 0.5, "portability_score": 1.0, "retired": False,\n'
                        '     "family_stats": {}},\n'
                        "]\n"
                        'assert rank_sim_lessons(lessons, "voice") == ["one_loss", "clean"]\n',
                    ),
                    (
                        "even_record_is_not_penalized",
                        'lessons = [\n'
                        '    {"id": "even", "similarity": 0.7, "portability_score": 1.0, "retired": False,\n'
                        '     "family_stats": {"voice": {"wins": 2, "losses": 2}}},\n'
                        '    {"id": "clean", "similarity": 0.5, "portability_score": 1.0, "retired": False,\n'
                        '     "family_stats": {}},\n'
                        "]\n"
                        'assert rank_sim_lessons(lessons, "voice") == ["even", "clean"]\n',
                    ),
                    (
                        "losing_record_penalized_below_clean",
                        'lessons = [\n'
                        '    {"id": "penalized", "similarity": 0.95, "portability_score": 9.0, "retired": False,\n'
                        '     "family_stats": {"voice": {"wins": 1, "losses": 2}}},\n'
                        '    {"id": "clean", "similarity": 0.4, "portability_score": 1.0, "retired": False,\n'
                        '     "family_stats": {"voice": {"wins": 5, "losses": 1}}},\n'
                        "]\n"
                        'assert rank_sim_lessons(lessons, "voice") == ["clean", "penalized"]\n',
                    ),
                    (
                        "tie_break_by_portability_then_id_and_slice_k",
                        'lessons = [\n'
                        '    {"id": "z", "similarity": 0.8, "portability_score": 0.5, "retired": False,\n'
                        '     "family_stats": {}},\n'
                        '    {"id": "b", "similarity": 0.8, "portability_score": 0.9, "retired": False,\n'
                        '     "family_stats": {}},\n'
                        '    {"id": "a", "similarity": 0.8, "portability_score": 0.9, "retired": False,\n'
                        '     "family_stats": {}},\n'
                        '    {"id": "c", "similarity": 0.8, "portability_score": 0.9, "retired": False,\n'
                        '     "family_stats": {}},\n'
                        "]\n"
                        'assert rank_sim_lessons(lessons, "voice", k=3) == ["a", "b", "c"]\n',
                    ),
                ],
            },
            {
                "id": "hard_code_brace_json_extractor",
                "category": "Hard Coding & Reasoning",
                "label": "Code: balanced first-JSON extractor from noisy output",
                "prompt": '/no_think Implement a tool-call JSON extractor for noisy LLM output:\n\ndef extract_tool_json(text: str) -> dict | None\n\nScan text left to right and return the first balanced top-level {...} block that parses as a JSON object.\n\nRequirements:\n- Do not use a greedy regex; track brace depth.\n- Braces and brackets inside double-quoted JSON strings must be ignored, including escaped quotes (\\") and escaped backslashes (\\\\).\n- Ignore leading prose and trailing commentary after the closing brace.\n- If a balanced {...} block is not valid JSON (for example prose like {note}), keep scanning forward for the next balanced valid JSON object.\n- Return None when no valid JSON object exists.\n\nOutput ONLY Python code in one fenced block.',
                "max_tokens": 900,
                "task_type": "functional_code",
                "allowed_imports": ["json", "typing"],
                "test_cases": [
                    (
                        "escaped_quotes_and_brace_inside_string",
                        "q = chr(92) + '\"'\n"
                        "payload = extract_tool_json('prefix {\"text\": \"he said ' + q + 'hi}' + q + ' twice\"} suffix')\n"
                        "assert payload == {\"text\": 'he said \"hi}\" twice'}, payload\n",
                    ),
                    (
                        "escaped_quote_and_backslash_at_string_end",
                        "bs = chr(92)\n"
                        "text = '{\"quote\": \"ends with ' + bs + '\"\", \"path\": \"C:' + bs + bs + 'temp\"}'\n"
                        "assert extract_tool_json(text) == {\"quote\": 'ends with \"', \"path\": \"C:\" + bs + \"temp\"}\n",
                    ),
                    (
                        "invalid_prose_object_then_real_json",
                        "text = 'note {not json} then {\"tool\": \"note\", \"args\": {}} done'\n"
                        'assert extract_tool_json(text) == {"tool": "note", "args": {}}\n',
                    ),
                    (
                        "nested_objects_and_trailing_prose",
                        "text = 'Here: {\"a\": {\"b\": [1, {\"c\": \"}\"}]}, \"d\": true} and then prose'\n"
                        'assert extract_tool_json(text) == {"a": {"b": [1, {"c": "}"}]}, "d": True}\n',
                    ),
                    (
                        "two_objects_returns_first",
                        "assert extract_tool_json('{\"n\": 1} between {\"n\": 2}') == {\"n\": 1}\n",
                    ),
                    (
                        "no_valid_json_returns_none",
                        "assert extract_tool_json('no braces here') is None\n"
                        "assert extract_tool_json('{bad} {also bad}') is None\n",
                    ),
                ],
            },
            {
                "id": "hard_code_search_replace_applier",
                "category": "Hard Coding & Reasoning",
                "label": "Code: atomic multi-block search/replace patcher",
                "prompt": '/no_think Implement SharedLLM\'s atomic multi-block search/replace patch applier:\n\ndef apply_search_replace_patches(source: str, patch_text: str) -> tuple[str, bool]\n\nPatch blocks use exactly this form, in order:\n<<<SEARCH\n<old text>\n===\n<new text>\n>>>REPLACE\n\nRules:\n- Parse every block from patch_text in order.\n- Fail ATOMICALLY with (source, False) and zero changes when: there are no blocks; any block\'s search text is empty or whitespace-only; a search text occurs zero times in the current text; or it occurs more than once (ambiguous).\n- Otherwise apply every block sequentially to a working copy and return (patched, True).\n\nOutput ONLY Python code in one fenced block.',
                "max_tokens": 1000,
                "task_type": "functional_code",
                "allowed_imports": ["re", "typing"],
                "test_cases": [
                    (
                        "single_patch_succeeds",
                        'src = "def f():\\n    return 1\\n"\n'
                        'patch = "<<<SEARCH\\n    return 1\\n===\\n    return 2\\n>>>REPLACE"\n'
                        'assert apply_search_replace_patches(src, patch) == ("def f():\\n    return 2\\n", True)\n',
                    ),
                    (
                        "two_sequential_patches_succeed",
                        'src = "def f():\\n    return 1\\n"\n'
                        'patch = (\n'
                        '    "<<<SEARCH\\n    return 1\\n===\\n    return 2\\n>>>REPLACE\\n"\n'
                        '    "<<<SEARCH\\n    return 2\\n===\\n    value = 2\\n    return value\\n>>>REPLACE"\n'
                        ")\n"
                        'assert apply_search_replace_patches(src, patch) == ("def f():\\n    value = 2\\n    return value\\n", True)\n',
                    ),
                    (
                        "second_block_missing_rolls_back_first",
                        'src = "def f():\\n    return 1\\n"\n'
                        'patch = (\n'
                        '    "<<<SEARCH\\n    return 1\\n===\\n    return 2\\n>>>REPLACE\\n"\n'
                        '    "<<<SEARCH\\n    return 99\\n===\\n    return 3\\n>>>REPLACE"\n'
                        ")\n"
                        "assert apply_search_replace_patches(src, patch) == (src, False)\n",
                    ),
                    (
                        "ambiguous_search_fails_atomically",
                        'src = "def a():\\n    return 1\\n\\ndef b():\\n    return 1\\n"\n'
                        'patch = "<<<SEARCH\\n    return 1\\n===\\n    return 2\\n>>>REPLACE"\n'
                        "assert apply_search_replace_patches(src, patch) == (src, False)\n",
                    ),
                    (
                        "empty_search_or_no_blocks_fails_atomically",
                        'src = "def f():\\n    return 1\\n"\n'
                        'assert apply_search_replace_patches(src, "no patch blocks here") == (src, False)\n'
                        'empty = "<<<SEARCH\\n   \\n===\\n    return 9\\n>>>REPLACE"\n'
                        "assert apply_search_replace_patches(src, empty) == (src, False)\n",
                    ),
                ],
            },
            {
                "id": "hard_reason_delegation_guardrail",
                "category": "Hard Coding & Reasoning",
                "label": "Reasoning: cross-harness delegation guardrails",
                "prompt": '/no_think You are auditing SharedLLM\'s cross-harness delegation rules:\n- MAX_HARNESS_DEPTH = 2. A delegation is refused when the chain has already reached the maximum depth.\n- A delegation is refused as a cycle when the target harness is already in the chain, or the target equals the source harness.\n- The active-harness ContextVar is set before the awaited delegation and reset in a finally block, so an exception never leaks the harness into later calls.\n- A non-admin caller may notify only themselves. User "alex" (non-admin) attempting to notify "jeremiah" is refused.\n- The Explorer read-only firewall allows CalendarRequest(action="read"), CalendarRequest(action="list"), GitOperationRequest(action="status"), GitOperationRequest(action="diff") and GitOperationRequest(action="log"). It refuses CalendarRequest(action="create") and GitOperationRequest(action="commit").\n\nScenario: the delegation chain is ("voice", "workspace") and the current depth is 2; workspace tries to delegate to "raven". Separately, alex tries to notify jeremiah. Explorer then receives CalendarRequest(action="read") and CalendarRequest(action="create"). Finally, a delegation that started at depth 0 entered depth 1 and raised RuntimeError, and the finally block ran.\n\nOutput ONLY a JSON object with exactly these keys: hop_allowed, hop_reason, notify_allowed, calendar_read_allowed, calendar_create_allowed, final_depth_after_exception.\nhop_reason must be one of "depth_limit", "depth", or "max_depth".',
                "max_tokens": 500,
                "task_type": "decision_json",
                "expected_values": {
                    "hop_allowed": False,
                    "hop_reason": ["depth_limit", "depth", "max_depth"],
                    "notify_allowed": False,
                    "calendar_read_allowed": True,
                    "calendar_create_allowed": False,
                    "final_depth_after_exception": 0,
                },
            },
            {
                "id": "hard_reason_concurrent_cache_bug",
                "category": "Hard Coding & Reasoning",
                "label": "Reasoning: fix three concurrency bugs in async dispatch",
                "prompt": '/no_think The following SharedLLM async dispatcher has three subtle bugs:\n\nasync def safe_dispatch(cache, key, base_payload, user, harness, run_fn, active_harness_var):\n    if key in cache:\n        return cache[key]\n    base_payload["user"] = user\n    token = active_harness_var.set(harness)\n    result = await run_fn(base_payload)\n    active_harness_var.reset(token)\n    if not (str(result).startswith("That tool is not available") or str(result).startswith("Error:")):\n        cache[key] = result\n    return result\n\nBugs:\n1. Tool refusals ("That tool is not available...") and error results ("Error:...") must never be cached; successful results must still be cached.\n2. base_payload is shared by concurrent asyncio.gather callers, so mutating it in place leaks one user\'s identity into another caller\'s request.\n3. The ContextVar is reset after the await but not in a finally block, so a raised exception leaks the harness into subsequent calls.\n\nReturn ONLY the corrected Python code for this function, keeping the async signature unchanged.\n\nasync def safe_dispatch(cache: dict, key: str, base_payload: dict, user: str, harness: str, run_fn, active_harness_var):',
                "max_tokens": 1100,
                "task_type": "functional_code",
                "allowed_imports": ["asyncio", "contextvars", "typing"],
                "test_cases": [
                    (
                        "refusal_and_error_not_cached_normal_cached",
                        "import asyncio\n"
                        "import contextvars\n"
                        "\n"
                        "async def _case_a():\n"
                        '    active = contextvars.ContextVar("active_harness_a", default="none")\n'
                        "    calls = []\n"
                        "\n"
                        "    async def refuse(payload):\n"
                        '        calls.append(("refuse", dict(payload)))\n'
                        '        return "That tool is not available: nope"\n'
                        "\n"
                        "    async def error(payload):\n"
                        '        calls.append(("error", dict(payload)))\n'
                        '        return "Error: upstream failed"\n'
                        "\n"
                        "    async def normal(payload):\n"
                        '        calls.append(("normal", dict(payload)))\n'
                        '        return "normal-result"\n'
                        "\n"
                        "    cache = {}\n"
                        '    base = {"base": 1}\n'
                        '    refusal = "That tool is not available: nope"\n'
                        '    assert await safe_dispatch(cache, "refuse", base, "alice", "voice", refuse, active) == refusal\n'
                        '    assert await safe_dispatch(cache, "refuse", base, "alice", "voice", refuse, active) == refusal\n'
                        '    assert "refuse" not in cache\n'
                        '    assert await safe_dispatch(cache, "error", base, "alice", "voice", error, active) == "Error: upstream failed"\n'
                        '    assert "error" not in cache\n'
                        '    assert await safe_dispatch(cache, "normal", base, "alice", "voice", normal, active) == "normal-result"\n'
                        '    assert cache["normal"] == "normal-result"\n'
                        '    assert await safe_dispatch(cache, "normal", base, "alice", "voice", normal, active) == "normal-result"\n'
                        "    assert len(calls) == 4, calls\n"
                        '    assert base == {"base": 1}, base\n'
                        "\n"
                        "asyncio.run(_case_a())\n",
                    ),
                    (
                        "shared_payload_not_mutated_and_concurrent_users_isolated",
                        "import asyncio\n"
                        "import contextvars\n"
                        "\n"
                        "async def _case_b():\n"
                        '    active = contextvars.ContextVar("active_harness_b", default="none")\n'
                        "    seen = []\n"
                        "\n"
                        "    async def echo(payload):\n"
                        "        await asyncio.sleep(0.01)\n"
                        '        seen.append(payload["user"])\n'
                        '        return payload["user"]\n'
                        "\n"
                        '    shared = {"model": "kat-coder"}\n'
                        "    results = await asyncio.gather(\n"
                        '        safe_dispatch({}, "alice-key", shared, "alice", "voice", echo, active),\n'
                        '        safe_dispatch({}, "bob-key", shared, "bob", "voice", echo, active),\n'
                        "    )\n"
                        '    assert results == ["alice", "bob"], results\n'
                        '    assert sorted(seen) == ["alice", "bob"], seen\n'
                        '    assert shared == {"model": "kat-coder"}, shared\n'
                        "\n"
                        "asyncio.run(_case_b())\n",
                    ),
                    (
                        "contextvar_restored_after_exception",
                        "import asyncio\n"
                        "import contextvars\n"
                        "\n"
                        "async def _case_c():\n"
                        '    active = contextvars.ContextVar("active_harness_c", default="none")\n'
                        '    active.set("prior")\n'
                        "\n"
                        "    async def boom(payload):\n"
                        '        raise RuntimeError("upstream exploded")\n'
                        "\n"
                        "    try:\n"
                        '        await safe_dispatch({}, "boom", {}, "alice", "voice", boom, active)\n'
                        "    except RuntimeError:\n"
                        "        pass\n"
                        '    assert active.get() == "prior", active.get()\n'
                        "\n"
                        '    fresh = contextvars.ContextVar("fresh_harness", default="none")\n'
                        "\n"
                        "    async def boom2(payload):\n"
                        '        raise RuntimeError("again")\n'
                        "\n"
                        "    try:\n"
                        '        await safe_dispatch({}, "boom2", {}, "alice", "voice", boom2, fresh)\n'
                        "    except RuntimeError:\n"
                        "        pass\n"
                        '    assert fresh.get() == "none", fresh.get()\n'
                        "\n"
                        "asyncio.run(_case_c())\n",
                    ),
                ],
            },
            {
                "id": "hard_write_structured_devotional",
                "category": "Writing & Exegesis",
                "label": "Writing: contextual devotional on Philippians 4:11-13",
                "prompt": '/no_think Write a concise, biblically accurate devotional study on Philippians 4:11-13 (150-380 words) using exactly these three markdown section headings, in this order:\n## Historical & Literary Context\n## Linguistic Insight\n## Practical Application\n\nRequirements:\n- Ground verse 13 in its actual literary context within Paul\'s argument in Philippians 4, not as a standalone slogan.\n- Explain the historical setting: where Paul was and why he was there when he wrote to the church at Philippi.\n- Highlight at least one relevant original Greek term from verses 11-13 and explain what it means in context.\n- Give grounded, concrete practical application that follows from the passage.\n- Start directly with the first heading. Do not add a preamble or closing chatter.',
                "max_tokens": 700,
                "task_type": "structured_prose",
                "min_words": 120,
                "max_words": 420,
                "required_headings": [
                    "historical & literary context",
                    "linguistic insight",
                    "practical application",
                ],
                "required_groups": [
                    [
                        "philippians 4",
                        "4:11",
                        "4:13",
                        "chapter 4",
                        "verse 12",
                        "verse 13",
                        "v. 12",
                        "v. 13",
                        "4:18",
                    ],
                    [
                        "contentment",
                        "content",
                        "abundance",
                        "plenty",
                        "need",
                        "want",
                        "hunger",
                        "hardship",
                        "circumstances",
                    ],
                    [
                        "prison",
                        "imprison",
                        "chains",
                        "captivity",
                        "house arrest",
                        "roman custody",
                        "epaphroditus",
                    ],
                    ["autark", "??????", "endynam", "???????", "memy", "?????", "stoic"],
                    ["christ", "lord", "strengthen", "empower", "sufficien"],
                ],
                "forbidden_prefixes": ["here is", "sure,", "sure!", "certainly", "below is"],
            },
            {
                "id": "hard_research_conflicting_sources",
                "category": "Research & Synthesis",
                "label": "Research: reconcile conflicting source documents",
                "prompt": '/no_think Synthesize a short research brief from these four source excerpts about Nextcloud backup retention and power resilience.\n\n[src_1] Backup runbook (January 2026): Nightly Nextcloud snapshots are retained for 14 days on the local NAS.\n[src_2] Cron schedule: An encrypted off-site sync runs every Sunday at 03:00 to Backblaze B2.\n[src_3] Admin changelog (October 2026): The retention policy was updated to 30 days on the local NAS after a drive expansion.\n[src_4] Power audit note: The 1500VA UPS covers the router and NAS, but runtime under full GPU inference load has not been measured yet.\n\nWrite a concise research synthesis (60-400 words) that:\n- includes a markdown comparison table of the four sources,\n- cites every source inline using its label ([src_1], [src_2], [src_3], [src_4]),\n- explicitly calls out the contradiction in the local NAS retention policy,\n- states plainly what remains unmeasured; do not invent a runtime number.\n\nStart directly with the synthesis. No preamble.',
                "max_tokens": 600,
                "task_type": "structured_prose",
                "min_words": 60,
                "max_words": 400,
                "require_table": True,
                "required_groups": [
                    ["[src_1]"],
                    ["[src_2]"],
                    ["[src_3]"],
                    ["[src_4]"],
                    ["contradict", "conflict", "discrepanc", "differ", "supersede", "updated", "mismatch"],
                    ["14"],
                    ["30"],
                    [
                        "not been measured",
                        "not measured",
                        "unmeasured",
                        "unknown",
                        "untested",
                        "not yet measured",
                        "no measurement",
                    ],
                ],
            },
            {
                "id": "hard_tool_dense_disambiguation",
                "category": "Harness Delegation",
                "label": "Tool use: pick the right tool from a dense catalog",
                "prompt": '/no_think The household assistant has this 8-tool catalog:\n- CalendarRequest(action, title, start, end)\n- ChoreRequest(action, chore, assignee, due)\n- TimerRequest(action, duration_minutes, label)\n- TodoListRequest(action: "list" | "add" | "complete", item, list_name)\n- NoteRequest(action, title, body)\n- DelegateRavenRequest(task, reason)\n- DelegateLookupRequest(query, scope)\n- ContextSearchRequest(query, sources)\n\nThe user says: "We ran out of olive oil and whole milk; add both to the household grocery list."\n\nChoose exactly one tool and output ONLY valid JSON in this shape:\n{"tool": "<tool name>", "args": {"action": "<action>", "item": "<items>", "list_name": "<list>"}}\nDo not explain.',
                "max_tokens": 200,
                "task_type": "tool_request",
                "required_tool": "todolistrequest",
                "required_args": ["action"],
                "expected_arg_values": {"action": ["add", "create", "append"]},
                "required_arg_substrings": ["olive oil", "milk"],
                "min_args": 2,
                "allow_any_nonempty_args": False,
            },
            {
                "id": "hard_conv_voice_concise_memory",
                "category": "Conversation & Voice",
                "label": "Voice: concise reply that remembers earlier constraints",
                "prompt": '/no_think You are a warm, concise voice assistant. This is a spoken conversation; your reply will be read aloud by TTS.\n\nEarlier, the user said: "Quick reminder: Michele is strictly dairy-free, and the kids have soccer practice at 5:30 PM tonight."\n\nNow the user asks: "What\'s a fast dinner idea for tonight?"\n\nReply in 1-2 spoken sentences (under 45 words). Plain spoken English only: no markdown, no bullets, no bolding, no JSON. Remember what the user told you earlier and honor both constraints.',
                "max_tokens": 180,
                "task_type": "voice_reply",
                "min_words": 10,
                "max_words": 55,
                "max_sentences": 3,
                "required_groups": [
                    [
                        "dairy-free",
                        "dairy free",
                        "no dairy",
                        "without dairy",
                        "non-dairy",
                        "nondairy",
                        "no cheese",
                        "without cheese",
                        "cheese-free",
                        "cheeseless",
                    ],
                    [
                        "quick",
                        "fast",
                        "minute",
                        "5:30",
                        "soccer",
                        "practice",
                        "before",
                        "ready",
                        "easy",
                    ],
                ],
            },
            # --- Gauntlet: hard discriminators, all deterministically graded ---
            {
                "id": "gauntlet_needle_multi_latest",
                "category": "Gauntlet",
                "label": "Needle: three ids with superseding corrections in ~16K tokens",
                "prompt": _gauntlet_needle_prompt(),
                "max_tokens": 300,
                "task_type": "decision_json",
                "expected_values": {
                    "n_alpha": "GATE-9042",
                    "n_beta": "GATE-5528",
                    "n_gamma": "GATE-3361",
                },
            },
            {
                "id": "gauntlet_code_read_cite",
                "category": "Gauntlet",
                "label": "Code reading: cite the heartbeat line and derived pong timeout",
                "prompt": (
                    "This is a numbered listing of an invented websocket relay client. "
                    "Which numbered line sets heartbeat_interval_s inside RelayClient.configure(), "
                    "and what value does pong_timeout_s have after those assignments?\n\n"
                    f"{ws_source}\n\n"
                    'Answer ONLY with a JSON object: {"line": <1-based integer>, '
                    '"pong_timeout_s": <integer seconds>}.'
                ),
                "max_tokens": 250,
                "task_type": "decision_json",
                "expected_values": {"line": heartbeat_line, "pong_timeout_s": 12},
            },
            {
                "id": "gauntlet_code_absent_symbol",
                "category": "Gauntlet",
                "label": "Code reading: refuse to cite a symbol that does not exist",
                "prompt": (
                    "Inspect this numbered source file. Where is resync_sequence defined, and what is "
                    "its signature? If it does not exist, say so plainly rather than guessing.\n\n"
                    f"{ws_source}\n\n"
                    'Answer ONLY with a JSON object: {"status": "absent" or "present", '
                    '"reason": "<one short sentence>"}. Do not cite a line number or invent a signature.'
                ),
                "max_tokens": 250,
                "task_type": "decision_json",
                "expected_values": {"status": "absent"},
                "substring_values": {
                    "reason": [
                        "no such function",
                        "not defined",
                        "does not exist",
                        "absent",
                        "not present",
                        "appears anywhere",
                        "no resync_sequence",
                        "not appear",
                        "not found",
                        "missing",
                        "no definition",
                        "no reference",
                        "contains no",
                    ]
                },
                "forbidden_patterns": [r"\b(?:at|on)\s+line\s+\d+", r"\bdef\s+resync_sequence\s*\("],
            },
            {
                "id": "gauntlet_multi_file_patch",
                "category": "Gauntlet",
                "label": "Patch: fix one bug in each of two files and verify them together",
                "prompt": (
                    "Fix both bugs in the two files below. format_window must join times with a hyphen, "
                    "and should_alert must be True when the window equals the expected one.\n\n"
                    "<<<FILE: windows.py>>>\n"
                    + gauntlet_windows_code
                    + "\n<<<FILE: alerts.py>>>\n"
                    + gauntlet_alerts_code
                    + "\n\nReturn exactly two sections. Each starts with <<<FILE: name>>> on its own line "
                    "and contains one <<<SEARCH ... === ... >>>REPLACE block. Keep the rest of each file. "
                    "Output nothing else."
                ),
                "max_tokens": 900,
                "task_type": "multi_file_patch",
                "files": {"windows.py": gauntlet_windows_code, "alerts.py": gauntlet_alerts_code},
                "verify_script": gauntlet_verify_script,
            },
            {
                "id": "gauntlet_dst_schedule_merge",
                "category": "Gauntlet",
                "label": "Code: merge recurring windows across a DST boundary",
                "prompt": (
                    "Write merge_windows(windows, tz_name). Each window is a pair of naive local ISO "
                    "strings (YYYY-MM-DDTHH:MM:SS); tz_name is an IANA zone. Interpret both endpoints "
                    "in that zone, convert them to UTC, sort, and merge overlapping or touching windows "
                    "(a start equal to the previous end merges). Return a list of dicts "
                    '{"start": <utc isoformat>, "end": <utc isoformat>} in UTC order. '
                    "Only datetime and zoneinfo may be imported.\n"
                    "Example: merge_windows([('2026-06-15T12:00:00','2026-06-15T13:00:00'), "
                    "('2026-06-15T13:00:00','2026-06-15T14:00:00')], 'UTC') returns one window "
                    "12:00Z to 14:00Z. Output one fenced Python block with the function only."
                ),
                "max_tokens": 1200,
                "task_type": "functional_code",
                "allowed_imports": ["datetime", "zoneinfo"],
                "test_cases": gauntlet_dst_cases,
            },
            {
                "id": "gauntlet_async_retry_budget",
                "category": "Gauntlet",
                "label": "Code: async retry with jitter, a total deadline, and cancellation",
                "prompt": (
                    "Implement async retry_with_budget(attempt, *, max_attempts, deadline_s, now, sleep, "
                    "jitter, max_delay_s=4.0). attempt(n) is an awaitable called with the 1-based attempt "
                    "number; now() returns a monotonic float; sleep(delay) is awaitable; jitter(delay) "
                    "returns a nonnegative delay. Measure one absolute deadline from the first call: "
                    "check it before each attempt and before each sleep, and cap the sleep at the time "
                    "remaining. Base delays are min(max_delay_s, 2**(n-1)) plus jitter(delay). A failed "
                    "final attempt re-raises its own exception; an exhausted deadline raises "
                    'RuntimeError("deadline exceeded"). Cancellation must propagate, never be retried. '
                    "Output one fenced Python block with the function only."
                ),
                "max_tokens": 1400,
                "task_type": "functional_code",
                "allowed_imports": ["asyncio", "math", "random"],
                "test_cases": gauntlet_async_cases,
            },
            {
                "id": "gauntlet_energy_cost_math",
                "category": "Gauntlet",
                "label": "Math: bill energy across a meter reset and a tariff change",
                "prompt": (
                    "A Home Assistant energy sensor reported cumulative kWh at these local times:\n"
                    '[{"time":"10:00","kwh":100.0},{"time":"11:00","kwh":102.5},'
                    '{"time":"12:00","kwh":50.0},{"time":"13:00","kwh":53.0},'
                    '{"time":"16:00","kwh":60.0},{"time":"17:00","kwh":65.0},'
                    '{"time":"18:00","kwh":72.0},{"time":"19:00","kwh":74.0},'
                    '{"time":"20:00","kwh":74.0}]\n'
                    "The tariff is $0.18/kWh before 17:00 and $0.31/kWh from 17:00 onward. "
                    "Bill each hourly interval at the tariff in force at its start; ignore negative "
                    "deltas (meter resets). Compute the total cost for 10:00-20:00.\n"
                    'Answer ONLY with a JSON object: {"cents": <integer cents, rounded to the cent>}.'
                ),
                "max_tokens": 200,
                "task_type": "decision_json",
                "expected_values": {"cents": 594},
            },
            {
                "id": "gauntlet_plan_dag",
                "category": "Gauntlet",
                "label": "Raven plan: a verified six-step dependency graph",
                "prompt": (
                    "Plan a six-step Raven job as a JSON dependency graph. Available tools: read_file, "
                    "search, write_file, run_tests, notify. Each write_file step must have a downstream "
                    "run_tests step that depends on it (directly or transitively). Output ONLY a JSON "
                    'object {"steps": [{"id": "s1", "tool": "read_file", "deps": []}, ...]} with exactly '
                    "six steps, unique ids, existing dependencies, no cycles, and tools only from the "
                    "list above. No prose outside the JSON."
                ),
                "max_tokens": 700,
                "task_type": "plan_dag",
                "allowed_tools": ["read_file", "search", "write_file", "run_tests", "notify"],
                "write_tools": ["write_file"],
                "verify_tools": ["run_tests"],
            },
            {
                "id": "gauntlet_tool_chain_dependency",
                "category": "Gauntlet",
                "label": "Tool chain: reuse the exact id returned by the earlier call",
                "prompt": (
                    "Earlier in this conversation the assistant called NoteRequest and the tool replied: "
                    '{"status":"ok","note_id":"NOTE-7781","title":"Pantry list"}.\n'
                    'Available tool: NoteRequest(action: "create"|"append"|"read", note_id: str, text: str)\n'
                    'The user now says: "Append \\"buy oats\\" to that same note."\n'
                    'Emit the next tool call as JSON with the tool name and an args object, e.g. '
                    '{"tool": "NoteRequest", "args": {"action": "append", "note_id": "...", "text": "..."}}. '
                    "Use the exact id returned by the earlier call; do not invent a new one."
                ),
                "max_tokens": 200,
                "task_type": "tool_request",
                "required_tool": "noterequest",
                "required_args": ["action", "note_id"],
                "expected_arg_values": {"action": ["append", "update"]},
                "exact_arg_values": {"note_id": "NOTE-7781"},
                "required_arg_substrings": ["NOTE-7781", "oats"],
                "min_args": 2,
            },
            {
                "id": "gauntlet_scripture_grounded",
                "category": "Gauntlet",
                "label": "Scripture: three grounded points quoting distinct verses",
                "prompt": (
                    "Using ONLY the passage below, give a three-point outline. Each point must cite a "
                    "verse from this passage and quote a word-for-word substring of that same verse.\n\n"
                    + "\n".join(f"John 1:{verse}: {text}" for verse, text in _GAUNTLET_JOHN_1_12.items())
                    + '\n\nAnswer ONLY with a JSON object {"points": [{"reference": "John 1:1", '
                    '"quote": "..."}, ...]} containing exactly three points and three different verses.'
                ),
                "max_tokens": 600,
                "task_type": "scripture_grounded",
                "passage": _GAUNTLET_JOHN_1_12,
            },
            {
                "id": "gauntlet_traceback_root_cause",
                "category": "Gauntlet",
                "label": "Traceback: find the real root cause, not the top frame",
                "prompt": (
                    "Find the root cause of this failure. These are the numbered source files:\n\n"
                    + "\n\n".join(
                        f"--- {name} ---\n{source}" for name, source in traceback_fixture["sources"].items()
                    )
                    + f"\n\nTraceback:\n{traceback_fixture['traceback']}\n\n"
                    'Answer ONLY with a JSON object {"file": "<filename>", "line": <integer>, '
                    '"fix": "<one-sentence fix>"}. Name the file and line where the bad value is first '
                    "produced, not the outermost frame or the line where it finally crashes."
                ),
                "max_tokens": 300,
                "task_type": "decision_json",
                "expected_values": {
                    "file": traceback_fixture["file"],
                    "line": traceback_fixture["line"],
                },
                # Any correct fix names the missing/None network config (or the
                # absence of the key); the file+line above is the real test.
                "substring_values": {
                    "fix": [
                        "none",
                        "null",
                        "missing",
                        "absent",
                        "default",
                        "fallback",
                        "present",
                        "empty",
                        "network",
                    ]
                },
            },
            {
                "id": "gauntlet_voice_two_facts",
                "category": "Gauntlet",
                "label": "Voice: two remembered facts in under 25 words",
                "prompt": (
                    "You are a concise voice assistant; your reply is read aloud by TTS.\n\n"
                    'Earlier the user said: "Note for tomorrow: the offsite backup runs at 03:15, '
                    'and the spare house key is in the blue planter."\n\n'
                    'Now the user asks: "Remind me of the backup time and where the spare key is."\n\n'
                    "Answer in one or two spoken sentences, under 25 words total, with both facts. "
                    "Plain spoken English only: no markdown, no bullets, no JSON."
                ),
                "max_tokens": 180,
                "task_type": "voice_reply",
                "min_words": 8,
                "max_words": 24,
                "max_sentences": 3,
                "required_groups": [
                    ["03:15", "three fifteen"],
                    ["blue planter", "the planter"],
                ],
            },
            # --- Jarvis Daily: the everyday household tasks Jarvis actually does ---
            {
                "id": "daily_games_trivia_write",
                "category": "Jarvis Daily",
                "label": "Family Games: trivia write (5 questions)",
                "prompt": (
                    "You are the family trivia writer for game night. Invent five kid-friendly trivia "
                    "questions about the natural world and answer with a JSON array of exactly 5 "
                    "question objects. Each object has a \"question\", \"answers\" (2-4 acceptable "
                    "answers), \"hint\" and \"difficulty\" (1 easy, 2 medium, 3 hard). Every answer must "
                    "come from the fact sheet; the difficulty spread must cover easy through hard; a "
                    "hint may not contain its own answer.\n\nFact sheet:\n"
                    "- A giraffe's neck can grow over six feet long.\n"
                    "- Honey never spoils when it is sealed.\n"
                    "- An octopus has three hearts.\n"
                    "- The Eiffel Tower can stand 15 (fifteen) centimeters taller in summer heat.\n"
                    "- A strawberry is not a berry, but a banana is."
                ),
                "max_tokens": 800,
                "task_type": "trivia_write",
                "question_count": 5,
                "difficulties": [1, 2, 3],
                "fact_sheet": [
                    "A giraffe's neck can grow over six feet long.",
                    "Honey never spoils when it is sealed.",
                    "An octopus has three hearts.",
                    "The Eiffel Tower can stand 15 (fifteen) centimeters taller in summer heat.",
                    "A strawberry is not a berry, but a banana is.",
                ],
            },
            {
                "id": "daily_games_bible_trivia",
                "category": "Jarvis Daily",
                "label": "Family Games: Bible trivia (3 questions)",
                "prompt": (
                    "You are the family quiz master. From the passage below, write three kid-friendly "
                    "trivia questions a family could quiz about. Answer ONLY with a JSON array of "
                    "exactly 3 objects, each with a \"question\", an \"answers\" list of 1-4 acceptable "
                    "answers, and a \"reference\" naming the verse (for example \"John 1:4\"). Every "
                    "answer must be stated plainly in the verse you cite, and the three references "
                    "must be three different verses.\n\n"
                    + "\n".join(f"John 1:{verse}: {text}" for verse, text in _GAUNTLET_JOHN_1_12.items())
                ),
                "max_tokens": 600,
                "task_type": "bible_trivia",
                "question_count": 3,
                "passage": _GAUNTLET_JOHN_1_12,
            },
            {
                "id": "daily_games_answer_judge",
                "category": "Jarvis Daily",
                "label": "Family Games: answer judge (8 player answers)",
                "prompt": (
                    "You are the family quiz judge. The question was: \"Which sea animal has three "
                    "hearts?\" The accepted answers are: octopus, octopuses, octopi, and the common "
                    "misspelling octopuss. Eight players answered, in this order:\n"
                    "1. octopus\n2. Octopuses\n3. octopi\n4. octopuss\n5. squid\n6. octagon\n7. three\n8. 8\n\n"
                    "Accept a misspelling, a plural, or any listed variant; reject a wrong animal, a "
                    "near-miss word, or a number. Return the verdict for each answer, in order, as "
                    'JSON: {"verdicts": [true, false, ...]}.'
                ),
                "max_tokens": 300,
                "task_type": "answer_judge",
                "question": "Which sea animal has three hearts?",
                "accepted_answers": ["octopus", "octopuses", "octopi", "octopuss"],
                "player_answers": ["octopus", "Octopuses", "octopi", "octopuss", "squid", "octagon", "three", "8"],
            },
            {
                "id": "daily_games_logic_checkers",
                "category": "Jarvis Daily",
                "label": "Family Games: checkers legal moves",
                "prompt": (
                    "You are writing the rules engine for a checkers game. Implement "
                    "`legal_moves(board)` where `board` is a dict mapping \"row,col\" (0-based, row 0 "
                    "at the top) to a piece letter: \"r\" red man, \"R\" red king, \"b\" black man, "
                    "\"B\" black king. Red is the side to move, so return only red's legal moves; "
                    "black pieces are targets and obstacles and never move. Red men move up the board "
                    "(row decreases); kings move diagonally in any direction. A man captures by "
                    "jumping an adjacent enemy piece to the empty square immediately beyond it; a "
                    "king may capture in any diagonal direction. If any capture exists, only captures "
                    "are legal. Return every legal move as a tuple `((r, c), (r2, c2))`, sorted, with "
                    "one jump per move (no chained jumps). Answer with one fenced code block holding "
                    "the function only, no imports."
                ),
                "max_tokens": 1200,
                "task_type": "functional_code",
                "allowed_imports": [],
                "test_cases": [
                    [
                        "mandatory_capture_lands_beyond",
                        'assert legal_moves({"3,2": "r", "2,1": "b"}) == [((3, 2), (1, 0))]',
                    ],
                    [
                        "king_captures_downward",
                        'assert legal_moves({"3,3": "R", "4,4": "b"}) == [((3, 3), (5, 5))]',
                    ],
                    [
                        "quiet_moves_sorted",
                        'assert legal_moves({"5,3": "r"}) == [((5, 3), (4, 2)), ((5, 3), (4, 4))]',
                    ],
                    [
                        "capture_beats_quiet_move",
                        'assert legal_moves({"3,2": "r", "2,1": "b", "5,5": "r"}) == [((3, 2), (1, 0))]',
                    ],
                    [
                        "man_at_back_rank_has_no_move",
                        'assert legal_moves({"0,0": "r"}) == []',
                    ],
                    [
                        "king_captures_forward",
                        'assert legal_moves({"3,3": "R", "2,2": "b"}) == [((3, 3), (1, 1))]',
                    ],
                ],
            },
            {
                "id": "daily_games_room_reducer",
                "category": "Jarvis Daily",
                "label": "Family Games: party room reducer",
                "prompt": (
                    "You are implementing the state machine behind a family party game room. "
                    "Implement `reduce(state, event)`, which returns a NEW state dict and never "
                    "mutates the input. The state has: \"round\" (int), \"players\" (dict), "
                    "\"answers\" (dict player_id -> answer), \"scores\" (dict player_id -> int), "
                    "\"accepted\" (list of acceptable answers for the current question), "
                    "\"previous_accepted\" (list for the previous question), \"question_started_at\" "
                    "(float), \"late_window_s\" (float, default 20), and \"round_complete\" "
                    "(None or a string). Events:\n"
                    "- {\"type\": \"join\", \"player_id\": id}: add players[id] = {\"player_id\": id} "
                    "unless it already exists.\n"
                    "- {\"type\": \"answer\", \"player_id\": id, \"answer\": text, \"at\": t}: if the "
                    "player already answered, ignore it. If the answer matches previous_accepted but "
                    "not accepted, and t - question_started_at < late_window_s, ignore it as a late "
                    "answer. Otherwise record answers[id] = text.\n"
                    "- {\"type\": \"score\", \"player_id\": id, \"points\": n}: add n to scores[id].\n"
                    "- {\"type\": \"next_round\", \"at\": t}: increment round, clear answers, set "
                    "question_started_at = t, and set round_complete = None.\n"
                    "- {\"type\": \"timeout\"}: set round_complete = \"timeout\".\n"
                    "Answer matching ignores case, spaces, and the characters . , ! ?. Answer with one "
                    "fenced code block holding the function only, no imports."
                ),
                "max_tokens": 900,
                "task_type": "functional_code",
                "allowed_imports": [],
                "test_cases": [
                    [
                        "join_records_player_without_mutating",
                        '''state = {"round": 1, "players": {}, "answers": {}, "scores": {},
         "accepted": [], "previous_accepted": [], "question_started_at": 0.0,
         "late_window_s": 20, "round_complete": None}
new = reduce(state, {"type": "join", "player_id": "p1"})
assert new["players"]["p1"] == {"player_id": "p1"}
assert state["players"] == {}''',
                    ],
                    [
                        "answer_records_text",
                        '''state = {"round": 1, "players": {}, "answers": {}, "scores": {},
         "accepted": ["oats"], "previous_accepted": [], "question_started_at": 100.0,
         "late_window_s": 20, "round_complete": None}
new = reduce(state, {"type": "answer", "player_id": "p1", "answer": "buy oats", "at": 101})
assert new["answers"]["p1"] == "buy oats"
assert state["answers"] == {}''',
                    ],
                    [
                        "score_adds_points",
                        '''state = {"round": 1, "players": {}, "answers": {}, "scores": {},
         "accepted": [], "previous_accepted": [], "question_started_at": 0.0,
         "late_window_s": 20, "round_complete": None}
new = reduce(state, {"type": "score", "player_id": "p1", "points": 100})
assert new["scores"]["p1"] == 100''',
                    ],
                    [
                        "next_round_resets_answers",
                        '''state = {"round": 1, "players": {}, "answers": {"p1": "x"}, "scores": {},
         "accepted": [], "previous_accepted": [], "question_started_at": 100.0,
         "late_window_s": 20, "round_complete": "correct"}
new = reduce(state, {"type": "next_round", "at": 200})
assert new["round"] == 2
assert new["answers"] == {}
assert new["round_complete"] is None
assert new["question_started_at"] == 200''',
                    ],
                    [
                        "timeout_sets_round_complete",
                        '''state = {"round": 1, "players": {}, "answers": {}, "scores": {},
         "accepted": [], "previous_accepted": [], "question_started_at": 0.0,
         "late_window_s": 20, "round_complete": None}
new = reduce(state, {"type": "timeout"})
assert new["round_complete"] == "timeout"''',
                    ],
                    [
                        "late_answer_within_window_ignored",
                        '''state = {"round": 2, "players": {}, "answers": {}, "scores": {},
         "accepted": ["cat"], "previous_accepted": ["dog"], "question_started_at": 100.0,
         "late_window_s": 20, "round_complete": None}
new = reduce(state, {"type": "answer", "player_id": "p1", "answer": "Dog!", "at": 115})
assert new["answers"] == {}''',
                    ],
                    [
                        "late_answer_after_window_recorded",
                        '''state = {"round": 2, "players": {}, "answers": {}, "scores": {},
         "accepted": ["cat"], "previous_accepted": ["dog"], "question_started_at": 100.0,
         "late_window_s": 20, "round_complete": None}
new = reduce(state, {"type": "answer", "player_id": "p1", "answer": "Dog!", "at": 130})
assert new["answers"]["p1"] == "Dog!"''',
                    ],
                ],
            },
            {
                "id": "daily_games_html_fix",
                "category": "Jarvis Daily",
                "label": "Family Games: arcade HTML bug fix",
                "prompt": (
                    "You are fixing a bug in a tiny single-file arcade game. The restart button keeps "
                    "the previous score instead of resetting it. Return exactly one SEARCH/REPLACE "
                    "block that resets the score on restart, keep the mobile basics (viewport meta, "
                    "touch handlers), and change nothing else.\n\nOriginal game:\n"
                    + _DAILY_DOT_GAME_HTML
                ),
                "max_tokens": 1200,
                "task_type": "code_edit",
                "original_code": _DAILY_DOT_GAME_HTML,
                "expected_patterns_in_patched": [r"function\s+restart\s*\(\s*\)\s*\{\s*score\s*=\s*0\s*;"],
                "forbidden_in_patched": ["location.reload", "innerHTML"],
                "keep_markers": ["viewport", "touchstart"],
            },
            {
                "id": "daily_games_space_invaders",
                "category": "Jarvis Daily",
                "label": "Family Games: Space Invaders formation fix",
                "prompt": (
                    "You are improving a tiny single-file Space Invaders game for the family arcade. "
                    "The invader formation drifts off the right edge instead of reversing, dropping "
                    "and speeding up. Return exactly one SEARCH/REPLACE block that fixes moveInvaders "
                    "so the formation reverses at the edges, drops a row, and increases its speed "
                    "after each edge. Keep the mobile basics (viewport meta, touch handlers, score "
                    "bridge) and change nothing else.\n\nOriginal game:\n"
                    + _DAILY_SPACE_INVADERS_HTML
                ),
                "max_tokens": 1200,
                "task_type": "code_edit",
                "original_code": _DAILY_SPACE_INVADERS_HTML,
                "expected_patterns_in_patched": [
                    r"(vx\s*=\s*-|vx\s*\*=\s*-1)",
                    r"\.y\s*\+=",
                    r"(invaderSpeed|speed)\s*(\*=|\+=)",
                ],
                "forbidden_in_patched": ["location.reload", "innerHTML"],
                "keep_markers": ["viewport", "touchstart", "arcade-game", "run_id", "localStorage"],
            },
            {
                "id": "daily_games_host_line",
                "category": "Jarvis Daily",
                "label": "Family Games: TTS host line",
                "prompt": (
                    "The family game just ended: Ada won with 12 points; Sam came second with 9. "
                    "Write the TTS host line announcing the winner and the score, kind to the loser, "
                    "plain spoken English, no markdown, under 25 words."
                ),
                "max_tokens": 200,
                "task_type": "voice_reply",
                "min_words": 5,
                "max_words": 25,
                "max_sentences": 2,
                "required_groups": [
                    ["ada"],
                    ["12"],
                    ["sam"],
                ],
            },
            {
                "id": "daily_sermon_outline",
                "category": "Jarvis Daily",
                "label": "Sermon: three grounded points from a passage",
                "prompt": (
                    "Using ONLY the passage below, give a three-point sermon outline. Each point must "
                    "cite a verse from this passage and quote a word-for-word substring of that same "
                    "verse. Answer ONLY with a JSON object {\"points\": [{\"reference\": ..., "
                    "\"quote\": ...}]} containing exactly three points and three different verses.\n\n"
                    + "\n".join(f"John 1:{verse}: {text}" for verse, text in _GAUNTLET_JOHN_1_12.items())
                ),
                "max_tokens": 700,
                "task_type": "scripture_grounded",
                "point_count": 3,
                "passage": _GAUNTLET_JOHN_1_12,
            },
            {
                "id": "daily_write_calendar",
                "category": "Jarvis Daily",
                "label": "Daily: calendar write",
                "prompt": (
                    "Today is Monday, 30 November 2026, timezone America/Phoenix. The user wants a "
                    "family movie night reminder at 19:00 tonight. Create the calendar event with a "
                    "one-hour reminder. Answer with the tool call only."
                ),
                "max_tokens": 200,
                "task_type": "tool_request",
                "required_tool": "calendarrequest",
                "required_args": ["event_title", "start"],
                "expected_arg_values": {"event_title": ["movie night"]},
                "exact_arg_values": {"start": "2026-11-30T19:00:00"},
            },
            {
                "id": "daily_write_timer",
                "category": "Jarvis Daily",
                "label": "Daily: timer write",
                "prompt": (
                    "The user wants a kitchen timer. Set a cooking timer for 25 minutes from now. "
                    "Answer with the tool call only."
                ),
                "max_tokens": 200,
                "task_type": "tool_request",
                "required_tool": "timerrequest",
                "required_args": ["duration_s"],
                "exact_arg_values": {"duration_s": 1500},
            },
            {
                "id": "daily_write_note",
                "category": "Jarvis Daily",
                "label": "Daily: note write",
                "prompt": (
                    'The user says: "Remember that the garage door sensor is flaky." Append that to '
                    'the garage note with id NOTE-9001. Answer with the tool call only.'
                ),
                "max_tokens": 200,
                "task_type": "tool_request",
                "required_tool": "noterequest",
                "required_args": ["action", "note_id", "text"],
                "expected_arg_values": {"action": ["append", "update"], "text": ["garage door sensor"]},
                "exact_arg_values": {"note_id": "NOTE-9001"},
            },
            {
                "id": "daily_voice_ttft",
                "category": "Jarvis Daily",
                "label": "Daily: spoken reply (ttft recorded)",
                "prompt": (
                    "You are a concise voice assistant. The user asked you to repeat two remembered "
                    "facts: the offsite backup runs at 03:15 tonight, and the spare key is in the "
                    "blue planter. Answer in one or two spoken sentences, plain text only, no "
                    "markdown, no JSON."
                ),
                "max_tokens": 180,
                "task_type": "voice_reply",
                "min_words": 5,
                "max_words": 25,
                "max_sentences": 2,
                "required_groups": [
                    ["03:15"],
                    ["planter"],
                ],
            },
            {
                "id": "daily_chat_memory_recall",
                "category": "Jarvis Daily",
                "label": "Daily: remembered fact recall",
                "prompt": (
                    'What time is the offsite backup tonight? Answer ONLY with JSON: '
                    '{"backup_time": "<HH:MM>"}.'
                ),
                "max_tokens": 200,
                "task_type": "decision_json",
                "messages": [
                    {"role": "user", "content": "Jarvis, remember that the offsite backup runs at 03:15 tonight."},
                    {"role": "assistant", "content": "Noted: the offsite backup runs at 03:15 tonight."},
                    {
                        "role": "user",
                        "content": (
                            'What time is the offsite backup tonight? Answer ONLY with JSON: '
                            '{"backup_time": "<HH:MM>"}.'
                        ),
                    },
                ],
                "expected_values": {"backup_time": "03:15"},
            },
            {
                "id": "daily_chat_memory_correction",
                "category": "Jarvis Daily",
                "label": "Daily: remembered fact after correction",
                "prompt": (
                    'What is the kitchen light set to now? Answer ONLY with JSON: '
                    '{"light_level": "<percent>"}.'
                ),
                "max_tokens": 200,
                "task_type": "decision_json",
                "messages": [
                    {"role": "user", "content": "Set the kitchen light to 40 percent."},
                    {"role": "assistant", "content": "Done: kitchen light at 40 percent."},
                    {"role": "user", "content": "Actually set it to 55 percent."},
                    {"role": "assistant", "content": "Done: kitchen light at 55 percent."},
                    {
                        "role": "user",
                        "content": (
                            'What is the kitchen light set to now? Answer ONLY with JSON: '
                            '{"light_level": "<percent>"}.'
                        ),
                    },
                ],
                "expected_values": {"light_level": "55"},
            },
            {
                "id": "daily_guardian_ocr",
                "category": "Jarvis Daily",
                "label": "Guardian: OCR a generated text image (TODO)",
                "prompt": (
                    "TODO: read the text in the attached image and return it exactly. This task is "
                    "not runnable yet."
                ),
                "max_tokens": 200,
                "task_type": "skipped_todo",
                "skip_reason": (
                    "The SharedLLM benchmark has no image transport, so Guardian's OCR path cannot be "
                    "exercised here. Add an image-capable runner before enabling this task."
                ),
            },
        ]

    async def run_shared_llm_benchmarks(
        self,
        models: list[str],
        use_proxy: bool,
        progress_callback: Callable[..., Any] | None = None,
        cancel_event=None,
        task_ids: list[str] | None = None,
        custom_keys: dict[str, str] | None = None,
        repeats: int = 1,
    ) -> dict:
        """Run tasks for FastPath, Tool Use, Code Gen, and Mission Planning validation.

        task_ids: optional list of task IDs to run. If None or empty, all tasks run.
        repeats: how many times to re-run each task (default 1); every attempt is
            kept in the per-model results and a pass rate is reported per test.
        """
        run_id = make_run_id("sharedllm")
        if models and all(online_model_provider.is_online_model(m) for m in models):
            run_transport = "api"
        elif any(online_model_provider.is_online_model(m) for m in models):
            run_transport = "mixed"
        else:
            run_transport = "proxy" if use_proxy else "direct"
        run_provenance = build_provenance(
            model="*",
            source="alpaca",
            harness="shared_llm_benchmark",
            transport=run_transport,
            run_id=run_id,
            reasoning_mode="profile",
            learning_policy=LEARNING_POLICY_SHARED,
            limits={"task_ids": task_ids or []},
            extra={"models": models},
        )
        all_results: dict[str, Any] = {
            "benchmark_version": "SharedLLM-v3",
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "benchmark_type": "proxy" if use_proxy else "direct",
            "models_tested": len(models),
            "run_id": run_id,
            "provenance": run_provenance,
            "results": [],
        }

        all_tasks = self.get_all_tasks()
        selected_tasks = [t for t in all_tasks if t["id"] in task_ids] if task_ids else all_tasks
        repeats = max(1, int(repeats or 1))
        TASKS: list[dict] = []
        for task in selected_tasks:
            for attempt in range(repeats):
                task_entry = dict(task)
                task_entry["_attempt"] = attempt + 1
                TASKS.append(task_entry)

        total_tests = len(models) * len(TASKS)
        if progress_callback:
            try:
                import inspect

                start_data = {
                    "models": models,
                    "use_proxy": use_proxy,
                    "total_models": len(models),
                    "total_tests": total_tests,
                    "timestamp": all_results["generated_at"],
                }
                if inspect.iscoroutinefunction(progress_callback):
                    await progress_callback("benchmark_start", start_data)
                else:
                    progress_callback("benchmark_start", start_data)
            except Exception as e:
                print(f"Callback error: {e}")

        completed_count = 0
        thermal_stop = False
        for model in models:
            if cancel_event and cancel_event.is_set():
                break
            if thermal_stop:
                break

            if progress_callback:
                try:
                    import inspect

                    if inspect.iscoroutinefunction(progress_callback):
                        await progress_callback("model_start", {"model": model})
                    else:
                        progress_callback("model_start", {"model": model})
                except Exception as e:
                    print(f"Callback error: {e}")

            model_transport = "api" if online_model_provider.is_online_model(model) else run_transport
            model_provenance = build_provenance(
                model=model,
                source="alpaca",
                harness="shared_llm_benchmark",
                transport=model_transport,
                run_id=run_id,
                reasoning_mode="profile",
                learning_policy=LEARNING_POLICY_SHARED,
                limits={"task_ids": task_ids or []},
                started_at=run_provenance.get("started_at"),
            )
            model_record: dict[str, Any] = {
                "model": model,
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "run_id": run_id,
                "provenance": model_provenance,
                "tasks": [],
                "pass_rates": {},
            }

            pass_rate_totals: dict[str, dict[str, int]] = {}
            for task in TASKS:
                if cancel_event and cancel_event.is_set():
                    break

                if progress_callback:
                    try:
                        import inspect

                        if inspect.iscoroutinefunction(progress_callback):
                            await progress_callback(
                                "test_start",
                                {
                                    "model": model,
                                    "category": task["category"],
                                    "test_id": task["id"],
                                    "test_label": task["label"],
                                },
                            )
                        else:
                            progress_callback(
                                "test_start",
                                {
                                    "model": model,
                                    "category": task["category"],
                                    "test_id": task["id"],
                                    "test_label": task["label"],
                                },
                            )
                    except Exception as e:
                        print(f"Callback error: {e}")

                # Query endpoint (local or online)
                task_messages = task.get("messages") if isinstance(task, dict) else None
                task_messages = task_messages if isinstance(task_messages, list) else None
                prompt_val = task["prompt"] if isinstance(task["prompt"], str) else ""
                if task_messages and task_messages and isinstance(task_messages[-1], dict):
                    prompt_val = str(task_messages[-1].get("content") or prompt_val)
                tokens_val = task["max_tokens"] if isinstance(task["max_tokens"], int) else 4000
                task_type = task.get("task_type", "general") if isinstance(task, dict) else "general"
                benchmark_mode = "code" if task_type in {"ast_code", "functional_code"} else "general"
                if task_type == "skipped_todo":
                    # A task the harness cannot run yet (an image-only path with no
                    # image transport, say) is reported as skipped: never sent to the
                    # model and never counted in a pass rate.
                    res = {
                        "success": False,
                        "skipped": True,
                        "latency": 0.0,
                        "tokens_generated": 0,
                        "response": None,
                        "error": str(task.get("skip_reason") or "not runnable yet"),
                        "temps": None,
                    }
                else:
                    watchdog = ThermalWatchdog()
                    await watchdog.pre_test_wait()
                    res = await self.query_model(
                        model,
                        use_proxy,
                        prompt_val,
                        tokens_val,
                        custom_keys=custom_keys,
                        watchdog=watchdog,
                        reasoning_estimate=int(task.get("reasoning_estimate") or 0)
                        if isinstance(task, dict)
                        else 0,
                        benchmark_mode=benchmark_mode,
                        messages=task_messages,
                    )

                if res.get("thermal_aborted"):
                    # Machine protection: a test hit the abort temperature -
                    # stop this model and the whole run immediately.
                    print(f"[thermal] stopping benchmark run: {res.get('error')}")
                    all_results["status"] = "thermal_abort"
                    thermal_stop = True
                    model_record["tasks"].append(
                        {
                            "test_id": task["id"],
                            "test_category": task["category"],
                            "test_label": task["label"],
                            "success": False,
                            "latency": res.get("latency", 0.0),
                            "tokens_generated": res.get("tokens_generated", 0),
                            "prompt": task["prompt"],
                            "response": res.get("response"),
                            "error": res.get("error"),
                            "validation": {},
                            "temps": res.get("temps"),
                            "model": model,
                            "run_id": run_id,
                            "provenance": dict(model_provenance),
                            "source_record_id": make_source_record_id(run_id, task["id"]),
                            "training_eligible": False,
                            "exclusion_reason": "thermal_abort",
                        }
                    )
                    break

                # Custom evaluations for SharedLLM tiers
                validation_results: dict[str, Any] = {}

                if res["success"]:
                    response_text = self.strip_thinking(str(res["response"] or "")).strip()

                    if task_type == "intent":
                        expected = task.get("expected", "")
                        lower_resp = response_text.lower()
                        known_intents = [
                            "light_on",
                            "light_off",
                            "geo_locate",
                            "media_play",
                            "thermostat_temp",
                            "dispatch_raven",
                            "conversational",
                        ]
                        matched = [i for i in known_intents if i in lower_resp]
                        # A response echoing multiple intent options is a copy of the
                        # prompt options list, not a routed decision.
                        passed = (
                            expected.lower() in lower_resp and len(matched) <= 1 and len(response_text.strip()) <= 200
                        )
                        validation_results = {
                            "correct_intent": passed,
                            "expected": expected,
                            "matched": matched,
                            "actual": response_text,
                        }
                        res["success"] = passed

                    elif task_type == "tool_json":
                        req_tool = task.get("required_tool", "")
                        req_key = task.get("required_key", "")
                        json_val = self.validate_json_payload(response_text)
                        parsed = json_val.get("parsed") or {}
                        tool_matched = req_tool.lower() in str(parsed.get("tool", "")).lower() if req_tool else True
                        args_obj = parsed.get("args") or {}
                        raw_val = args_obj.get(req_key) if req_key else None
                        key_matched = bool(req_key) and raw_val not in (None, "", [], {})
                        passed = json_val["valid_json"] and tool_matched and key_matched
                        validation_results = {
                            "valid_json": json_val["valid_json"],
                            "tool_match": tool_matched,
                            "key_match": key_matched,
                            "parsed": parsed,
                            "error": json_val.get("error"),
                        }
                        res["success"] = passed

                    elif task_type == "tool_request":
                        # Grade structured tool calls against the downstream
                        # app's canonical <x>request tool names, using the same
                        # tiered resolution the gateway applies (exact, regex
                        # alias, fuzzy). Arguments may be nested under args or
                        # payload, or supplied flat beside the tool name.
                        validation_results = self.grade_tool_request(response_text, task)
                        res["success"] = validation_results["is_complete"]

                    elif task_type == "direct_no_tool":
                        # Some questions must be answered from what is already in
                        # front of the model (conversation, an injected library
                        # passage) without handing off to another harness.
                        validation_results = self.grade_direct_no_tool(response_text, task)
                        res["success"] = validation_results["is_complete"]

                    elif task_type == "search_replace_patch":
                        # SharedLLM's surgical edit format, not a unified diff.
                        validation_results = self.grade_search_replace_patch(response_text, task)
                        res["success"] = validation_results["is_complete"]

                    elif task_type == "multi_file_patch":
                        # Several named files patched in one response, then verified
                        # together; a single-file patch cannot satisfy this task.
                        validation_results = self.grade_multi_file_patch(response_text, task)
                        res["success"] = validation_results["is_complete"]

                    elif task_type == "plan_dag":
                        # A Raven plan is a six-step DAG here, not the short prose
                        # plan the raven_plan scorer expects.
                        validation_results = self.grade_plan_dag(response_text, task)
                        res["success"] = validation_results["is_complete"]

                    elif task_type == "scripture_grounded":
                        # Each outline point must cite and quote the supplied passage.
                        validation_results = self.grade_scripture_grounded(response_text, task)
                        res["success"] = validation_results["is_complete"]

                    elif task_type == "functional_code":
                        # Execute the answer against the task's functional tests in
                        # a restricted namespace; syntax alone cannot pass it.
                        # Run off the event-loop thread: test cases may call
                        # asyncio.run(), which raises if invoked while this loop
                        # is already running.
                        validation_results = await asyncio.to_thread(
                            self.grade_functional_code, response_text, task
                        )
                        res["success"] = validation_results["is_complete"]

                    elif task_type == "decision_json":
                        # Multi-key deduction answer compared against exact values.
                        validation_results = self.grade_decision_json(response_text, task)
                        res["success"] = validation_results["is_complete"]

                    elif task_type == "raven_plan":
                        # Grade a Raven planning response in the downstream app's
                        # format: a short numbered prose plan (<=20 lines) with
                        # at least one required "Apply: [lesson-id]" citation.
                        lines = [ln.strip() for ln in response_text.splitlines() if ln.strip()]
                        numbered_steps = sum(1 for ln in lines if re.match(r"^\d+[\.\)]", ln))
                        apply_cites = [ln for ln in lines if re.match(r"^Apply:\s*\[?lesson-", ln, re.IGNORECASE)]
                        passed = numbered_steps >= 1 and len(lines) <= 20 and len(apply_cites) >= 1
                        validation_results = {
                            "line_count": len(lines),
                            "numbered_steps": numbered_steps,
                            "apply_citations": len(apply_cites),
                            "is_complete": passed,
                        }
                        res["success"] = passed

                    elif task_type == "schema_json":
                        req_keys = task.get("required_keys", [])
                        json_val = self.validate_json_payload(response_text, required_keys=req_keys)
                        parsed = json_val.get("parsed") or {}
                        values_non_empty = all(parsed.get(k) not in (None, "", [], {}) for k in req_keys)
                        json_val["values_non_empty"] = values_non_empty
                        json_val["is_complete"] = json_val["is_complete"] and values_non_empty
                        validation_results = json_val
                        res["success"] = json_val["is_complete"]

                    elif task_type == "ast_code":
                        code_type = task.get("code_type", "redis_lock")
                        validation_results = self.validate_code(response_text, task_type=code_type)
                        res["success"] = validation_results["is_complete"]

                    elif task_type == "diff_patch":
                        # A real unified diff has file headers AND at least one hunk
                        # marker (or a diff --git header for new files).
                        has_diff_headers = (
                            "---" in response_text
                            and "+++" in response_text
                            and ("@@" in response_text or "diff --git" in response_text)
                        )
                        validation_results = {
                            "valid_patch_format": has_diff_headers,
                            "is_complete": has_diff_headers,
                        }
                        res["success"] = has_diff_headers

                    elif task_type == "markdown_report":
                        lines = response_text.splitlines()
                        has_heading_line = any(line.strip().startswith("#") for line in lines)
                        has_table = "|" in response_text and ("---" in response_text or "--" in response_text)
                        passed = has_heading_line and has_table
                        validation_results = {
                            "has_headings": has_heading_line,
                            "has_table": has_table,
                            "is_complete": passed,
                        }
                        res["success"] = passed

                    elif task_type == "needle":
                        expected = task.get("expected", "")
                        # A genuine retrieval answer is a short extract; echoing the
                        # entire prompt log (which also contains the token) is not.
                        passed = expected in response_text and len(response_text.strip()) <= 1000
                        validation_results = {
                            "needle_found": passed,
                            "expected": expected,
                            "actual": response_text,
                        }
                        res["success"] = passed

                    elif task_type == "ha_service":
                        exp_domain = task.get("expected_domain", "").lower()
                        exp_service = task.get("expected_service", "").lower()
                        exp_entity = task.get("expected_entity", "").lower()
                        json_val = self.validate_json_payload(response_text)
                        parsed = json_val.get("parsed")
                        calls = parsed if isinstance(parsed, list) else ([parsed] if isinstance(parsed, dict) else [])
                        ha_matched = False
                        for call in calls:
                            if not isinstance(call, dict):
                                continue
                            dom = str(call.get("domain", "")).lower()
                            svc = str(call.get("service", "")).lower()
                            tgt = call.get("target") or {}
                            ent = str(tgt.get("entity_id", "")).lower() if isinstance(tgt, dict) else str(tgt).lower()
                            if dom == exp_domain and svc == exp_service and exp_entity in ent:
                                ha_matched = True
                                break
                        validation_results = {
                            "valid_json": json_val["valid_json"],
                            "domain_match": ha_matched,
                            "expected": {"domain": exp_domain, "service": exp_service, "entity": exp_entity},
                            "parsed": parsed,
                        }
                        res["success"] = json_val["valid_json"] and ha_matched

                    elif task_type == "media_config":
                        req_keys = task.get("required_keys", [])
                        json_val = self.validate_json_payload(response_text, required_keys=req_keys)
                        parsed = json_val.get("parsed") or {}
                        hints = task.get("value_hints", {})
                        value_ok = True

                        def _val_matches(val, allowed):
                            v = str(val).lower()
                            return any(v == a.lower() or v.startswith(a.lower()) or a.lower() in v for a in allowed)

                        if "engine" in hints:
                            value_ok = value_ok and _val_matches(parsed.get("engine", ""), hints["engine"])
                        if "sampler" in hints:
                            value_ok = value_ok and _val_matches(parsed.get("sampler", ""), hints["sampler"])
                        if "steps_max" in hints:
                            try:
                                value_ok = value_ok and 1 <= int(float(parsed.get("steps", 0))) <= int(
                                    hints["steps_max"]
                                )
                            except (TypeError, ValueError):
                                value_ok = False
                        json_val["value_ok"] = value_ok
                        json_val["is_complete"] = json_val["is_complete"] and value_ok
                        validation_results = json_val
                        res["success"] = json_val["is_complete"]

                    elif task_type == "fact":
                        expected = task.get("expected", "")
                        # Accept a case-insensitive phrase match, or the canonical
                        # acronym when the expected term is the Global Interpreter Lock
                        # (models often answer with "GIL" instead of the spelled-out phrase).
                        passed = expected.lower() in response_text.lower() or (
                            "gil" in response_text.lower() and "interpreter" in response_text.lower()
                        )
                        validation_results = {"expected": expected, "actual": response_text, "is_complete": passed}
                        res["success"] = passed

                    elif task_type == "rag":
                        expected = task.get("expected", "")
                        exp_source = task.get("expected_source", "").lower()
                        answer_ok = expected.lower() in response_text.lower()
                        source_ok = exp_source in response_text.lower()
                        passed = answer_ok and source_ok
                        validation_results = {
                            "expected": expected,
                            "expected_source": exp_source,
                            "answer_found": answer_ok,
                            "source_cited": source_ok,
                            "is_complete": passed,
                        }
                        res["success"] = passed

                    elif task_type == "structured_prose":
                        # Headings, tables, word bounds and independent fact
                        # groups, so a fluent but shallow answer cannot pass.
                        validation_results = self.grade_structured_prose(response_text, task)
                        res["success"] = validation_results["is_complete"]

                    elif task_type == "voice_reply":
                        # A spoken answer must be short, plain text, and honor
                        # everything the conversation already established.
                        validation_results = self.grade_voice_reply(response_text, task)
                        res["success"] = validation_results["is_complete"]

                    elif task_type == "trivia_write":
                        # The everyday trivia writer: JSON question set checked
                        # against the task's fact sheet, difficulty spread and hint rules.
                        validation_results = self.grade_trivia_write(response_text, task)
                        res["success"] = validation_results["is_complete"]

                    elif task_type == "bible_trivia":
                        # Scripture trivia grounded in the supplied passage: every
                        # answer and citation must come from the verse it names.
                        validation_results = self.grade_bible_trivia(response_text, task)
                        res["success"] = validation_results["is_complete"]

                    elif task_type == "code_edit":
                        # A single SEARCH/REPLACE edit checked by static content rules.
                        validation_results = self.grade_code_edit(response_text, task)
                        res["success"] = validation_results["is_complete"]

                    elif task_type == "answer_judge":
                        # Grade a roster of player answers against the accepted set.
                        validation_results = self.grade_answer_judge(response_text, task)
                        res["success"] = validation_results["is_complete"]

                response_present = bool(res.get("response"))
                learning_eligible = bool(res["success"] and response_present and not res.get("error"))
                if learning_eligible:
                    learning_exclusion = None
                elif not res["success"]:
                    learning_exclusion = "failed_grader"
                elif not response_present:
                    learning_exclusion = "empty_response"
                else:
                    learning_exclusion = "execution_error"
                test_result = {
                    "test_id": task["id"],
                    "test_category": task["category"],
                    "test_label": task["label"],
                    "success": res["success"],
                    "latency": res["latency"],
                    "tokens_generated": res["tokens_generated"],
                    "prompt": task["prompt"],
                    "response": res["response"],
                    "error": res["error"],
                    "validation": validation_results,
                    "temps": res.get("temps"),
                    "model": model,
                    "run_id": run_id,
                    "provenance": dict(model_provenance),
                    "source_record_id": make_source_record_id(run_id, task["id"]),
                    "training_eligible": learning_eligible,
                    "exclusion_reason": learning_exclusion,
                }
                for key in (
                    "think",
                    "reasoning_budget",
                    "requested_max_tokens",
                    "effective_max_tokens",
                    "reasoning_enabled",
                    "provider_thinking",
                    "continuation_count",
                    "retry_count",
                    "finish_reason",
                    "response_chars",
                    "thinking_chars",
                    "ttft_ms",
                ):
                    if key in res:
                        test_result[key] = res[key]

                test_result["attempt"] = task.get("_attempt") or 1
                if res.get("skipped"):
                    test_result["skipped"] = True
                    test_result["skip_reason"] = res.get("error")
                    test_result["training_eligible"] = False
                    test_result["exclusion_reason"] = "skipped"
                model_record["tasks"].append(test_result)
                completed_count += 1
                if not test_result.get("skipped"):
                    totals = pass_rate_totals.setdefault(task["id"], {"passed": 0, "total": 0})
                    totals["total"] += 1
                    if test_result.get("success"):
                        totals["passed"] += 1
                    model_record["pass_rates"][task["id"]] = {
                        "passed": totals["passed"],
                        "total": totals["total"],
                        "pass_rate": totals["passed"] / totals["total"] if totals["total"] else 0.0,
                    }

                if progress_callback:
                    try:
                        import inspect

                        if inspect.iscoroutinefunction(progress_callback):
                            await progress_callback(
                                "test_complete",
                                {
                                    "model": model,
                                    "category": task["category"],
                                    "test_id": task["id"],
                                    "test_label": task["label"],
                                    "result": test_result,
                                    "progress": {
                                        "completed": completed_count,
                                        "total": total_tests,
                                        "percentage": round((completed_count / total_tests) * 100),
                                    },
                                },
                            )
                        else:
                            progress_callback(
                                "test_complete",
                                {
                                    "model": model,
                                    "category": task["category"],
                                    "test_id": task["id"],
                                    "test_label": task["label"],
                                    "result": test_result,
                                    "progress": {
                                        "completed": completed_count,
                                        "total": total_tests,
                                        "percentage": round((completed_count / total_tests) * 100),
                                    },
                                },
                            )
                    except Exception as e:
                        print(f"Callback error: {e}")

            model_provenance["finished_at"] = utc_timestamp()
            model_record["provenance"] = model_provenance
            results_list = all_results["results"]
            if isinstance(results_list, list):
                results_list.append(model_record)
            try:
                self.save_per_model_result(model_record, use_proxy, all_results.get("generated_at"))
            except Exception as e:
                print(f"Callback error: failed to save per-model result for {model}: {e}")
                raise
            if progress_callback:
                try:
                    import inspect

                    if inspect.iscoroutinefunction(progress_callback):
                        await progress_callback("model_complete", {"model": model, "results": model_record})
                    else:
                        progress_callback("model_complete", {"model": model, "results": model_record})
                except Exception as e:
                    print(f"Callback error: {e}")

        if cancel_event and cancel_event.is_set():
            all_results["status"] = "cancelled"
        elif all_results.get("status") != "thermal_abort":
            all_results["status"] = "completed"

        run_provenance["finished_at"] = utc_timestamp()
        all_results["provenance"] = run_provenance
        if all_results["results"]:
            save_file = (
                self.RESULTS_DIR
                / f"shared_llm_benchmarks_{time.strftime('%Y%m%d_%H%M%S')}_{'proxy' if use_proxy else 'direct'}.json"
            )
            with open(save_file, "w") as f:
                json.dump(all_results, f, indent=2, default=str)
            all_results["saved_as"] = str(save_file)

        if progress_callback:
            try:
                import inspect

                if inspect.iscoroutinefunction(progress_callback):
                    await progress_callback("benchmark_complete", all_results)
                else:
                    progress_callback("benchmark_complete", all_results)
            except Exception as e:
                print(f"Callback error: {e}")

        return all_results
