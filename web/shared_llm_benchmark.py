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


async def _read_chat_stream(resp: httpx.Response, watchdog: Any = None) -> dict:
    """Accumulate an Ollama-style NDJSON /api/chat stream into text + final metrics."""
    parts: list[str] = []
    think_parts: list[str] = []
    final: dict[str, Any] = {}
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


async def _read_generate_stream(resp: httpx.Response, watchdog: Any = None) -> dict:
    """Accumulate an Ollama-style NDJSON /api/generate stream into text + final metrics."""
    parts: list[str] = []
    think_parts: list[str] = []
    final: dict[str, Any] = {}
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
# agent_loop). The benchmark grades whether a model's structured tool call
# resolves to one of these, mirroring the app's own resolution tiers.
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
    (re.compile(r".*web.*scrap.*"), "webscraperrequest"),
    (re.compile(r".*code.*search.*"), "codesearchrequest"),
    (re.compile(r".*docker.*log.*"), "dockerlogsrequest"),
    (re.compile(r".*git.*"), "gitoperationrequest"),
    (re.compile(r".*deploy.*"), "deploymentrequest"),
    (re.compile(r".*workspace.*read.*"), "workspacefilereadrequest"),
    (re.compile(r".*workspace.*write.*"), "workspacefilewriterequest"),
    (re.compile(r".*workspace.*patch.*"), "workspacefilepatchrequest"),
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
          case-insensitively.
        - ``min_args`` / ``allow_any_nonempty_args``: tolerate tools whose
          argument name varies while still refusing an empty call.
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

        passed = bool(json_val["valid_json"] and tool_matched and args_matched and arg_values_matched)
        return {
            "valid_json": json_val["valid_json"],
            "emitted_tool": emitted,
            "resolved_tool": resolved,
            "expected_tool": req_tool,
            "allowed_tools": allowed_tools,
            "tool_match": tool_matched,
            "args_match": args_matched,
            "arg_values_match": arg_values_matched,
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

    def grade_search_replace_patch(self, response_text: str, task: dict) -> dict:
        """Grade a surgical ``<<<SEARCH/===/>>>REPLACE`` patch.

        Mirrors SharedLLM's ``selffix.apply_patches``: exactly one block, a
        non-empty search string that occurs exactly once in the original code,
        a syntactically valid result, and (when supplied) a passing
        ``verify_expr`` plus the expected/forbidden strings.
        """
        text = response_text or ""
        original = task.get("original_code", "") or ""
        matches = _SEARCH_REPLACE_BLOCK.findall(text)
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
        already_failed = expected_ok is False or forbidden_ok is False
        if syntax_valid and verify_expr and not already_failed:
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
            checks.append(verify_passed)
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
    ) -> dict:
        """Execute request against online provider, local proxy, or direct llama-server."""
        # 1. Route to Online Provider if model is an online identifier
        if online_model_provider.is_online_model(model):
            benchmark_code = benchmark_mode in {"code", "ui"}
            if benchmark_code:
                thinking_override = False
                allow_continuation = False
                max_retries = min(max_retries, 1)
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
                async with httpx.AsyncClient(timeout=_STREAM_TIMEOUT) as client:
                    if use_proxy:
                        payload = {
                            "model": model,
                            "messages": [{"role": "user", "content": prompt}],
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
                            data = await _read_chat_stream(resp, watchdog=watchdog)
                        latency = time.time() - start_t
                        content = self.strip_thinking(data["content"])
                        eval_cnt = data["eval_count"]

                        if data.get("thermal_abort"):
                            return self._thermal_abort_result(watchdog, latency, content, eval_cnt)

                        if eval_cnt >= effective_max_tokens:
                            try:
                                phase2_messages = [
                                    {"role": "user", "content": prompt},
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
                            **self._watchdog_stats(watchdog),
                        }
                    else:
                        payload = {
                            "model": model,
                            "prompt": prompt,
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
                            data = await _read_generate_stream(resp, watchdog=watchdog)
                        latency = time.time() - start_t
                        content = self.strip_thinking(data["content"])
                        eval_cnt = data["eval_count"]

                        if data.get("thermal_abort"):
                            return self._thermal_abort_result(watchdog, latency, content, eval_cnt)

                        if eval_cnt >= effective_max_tokens:
                            try:
                                new_prompt = (
                                    f"{prompt}\n{content}\n"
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
                "prompt": '/no_think You are Raven inside a coding mission. Before generating a family weekend summary, you need today\'s family calendar schedule and dinner plan from household state — a fast, read-only household/RAG lookup. Available tools: DelegateLookupRequest(query, domain), WorkspaceFileReadRequest(path), WorkspaceShellRequest(command). Choose the single appropriate tool and fill its arguments. Output ONLY a JSON object with keys "tool" and "args".',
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
        ]

    async def run_shared_llm_benchmarks(
        self,
        models: list[str],
        use_proxy: bool,
        progress_callback: Callable[..., Any] | None = None,
        cancel_event=None,
        task_ids: list[str] | None = None,
        custom_keys: dict[str, str] | None = None,
    ) -> dict:
        """Run tasks for FastPath, Tool Use, Code Gen, and Mission Planning validation.

        task_ids: optional list of task IDs to run. If None or empty, all tasks run.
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
        TASKS = [t for t in all_tasks if t["id"] in task_ids] if task_ids else all_tasks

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
            }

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
                prompt_val = task["prompt"] if isinstance(task["prompt"], str) else ""
                tokens_val = task["max_tokens"] if isinstance(task["max_tokens"], int) else 4000
                task_type = task.get("task_type", "general") if isinstance(task, dict) else "general"
                benchmark_mode = "code" if task_type == "ast_code" else "general"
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
                    response_text = self.strip_thinking(res["response"] or "").strip()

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
                ):
                    if key in res:
                        test_result[key] = res[key]

                model_record["tasks"].append(test_result)
                completed_count += 1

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
