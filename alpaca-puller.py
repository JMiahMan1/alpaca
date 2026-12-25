import argparse
import configparser
import contextlib
import hashlib
import json
import os
import re
import signal
import ssl
import struct
import sys
import time
from pathlib import Path
from urllib.parse import unquote, urlparse

import httpx

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None


OLLAMA_REGISTRY = os.getenv("OLLAMA_REGISTRY", "https://registry.ollama.ai/v2")
OLLAMA_AUTH_URL = os.getenv(
    "OLLAMA_AUTH_URL",
    "https://ollama.com/v2/auth/token?scope=repository:{repo}:pull&service=registry.ollama.ai",
)
MODELS_DIR = os.getenv("MODELS_DIR", "/usr/share/ollama/.ollama/models")
ROUTER_MODELS_DIR = os.getenv(
    "ROUTER_MODELS_DIR",
    str(Path(__file__).resolve().parent / ".alpaca-router"),
)
# The Prism ML fork has its own llama-server image and must never share a
# models.ini (or profile overlays) with the main engine. Inside the containers
# both routers are mounted by absolute path; on the host they are siblings of
# this script.
PRISM_ROUTER_MODELS_DIR = os.getenv(
    "PRISM_ROUTER_MODELS_DIR",
    "/router-models-prism"
    if Path("/.dockerenv").exists()
    else str(Path(__file__).resolve().parent / ".alpaca-router-prism"),
)
# Additive llama.cpp engine for vision/OCR models. It has its own router dir
# but shares the main server image and model store; its profile declares
# engine=vision so the proxy routes it. VISION_GPU_MODE decides whether it is
# isolated on the CPU, a full GPU peer, or auto-selects a hidden GPU twin.
VISION_ROUTER_MODELS_DIR = os.getenv(
    "VISION_ROUTER_MODELS_DIR",
    "/router-models-vision"
    if Path("/.dockerenv").exists()
    else str(Path(__file__).resolve().parent / ".alpaca-router-vision"),
)
ENGINE_MAIN = "main"
ENGINE_PRISM = "prism"
ENGINE_VISION = "vision"
ENGINE_BASALT = "basalt"
ENGINE_STRATA = "strata"
ENGINE_IK_LLAMA = "ik_llama"
ENGINE_PXA = "pxa"
SUPPORTED_ENGINES = (
    ENGINE_MAIN,
    ENGINE_PRISM,
    ENGINE_VISION,
    ENGINE_BASALT,
    ENGINE_STRATA,
    ENGINE_IK_LLAMA,
    ENGINE_PXA,
)

# The vision engine's GPU use is a service-wide setting, not a profile key.
# ``auto`` writes both a CPU preset and a hidden GPU twin; the proxy picks one
# at load time. ``cpu``/``gpu`` write only the matching preset.
VISION_GPU_MODES = ("auto", "cpu", "gpu")
GPU_VARIANT_SUFFIX = "@gpu"


def vision_gpu_mode() -> str:
    """Vision GPU mode, read at call time so `.env` and tests are honoured."""
    mode = str(os.getenv("VISION_GPU_MODE", "auto") or "auto").strip().lower()
    return mode if mode in VISION_GPU_MODES else "auto"
# The Prism fork is a different llama.cpp build. Only these b12232 preset keys
# are safe in its [*] defaults; main-only keys are dropped with a log line.
PRISM_INI_DEFAULT_KEYS = {
    "ctx-size",
    "n-gpu-layers",
    "flash-attn",
    "cache-type-k",
    "cache-type-v",
    "ubatch-size",
    "batch-size",
    "parallel",
    "temperature",
    "temp",
    "top-p",
    "top-k",
    "min-p",
    "presence-penalty",
    "spec-type",
    "spec-draft-n-min",
    "spec-draft-n-max",
    "spec-draft-p-min",
    "jinja",
    "load-mode",
    # Server-level reasoning defaults are real llama-server preset options.
    # The fork applies them at load time, so they belong in [*] and in a
    # model's section (a profile's reasoning-budget is copied through below).
    "reasoning-budget",
    "reasoning-format",
}
# slot-save-path is a per-model opt-in, not a [*] default: a fork inherited
# it from [*] and then saved checkpoints into its own mount while the proxy
# looked in the main engine's dir. Models whose alias carries one of these
# tokens opt back in with slot-save-path = /slots-cache; every other model
# (Inkling, for instance) lets the writing engine pick its own dir.
SLOT_SAVE_PATH_TOKENS = ("qwen4", "qwen3.5", "qwen3.6", "qwen3-6", "kwaipilot", "bonsai")
SLOT_SAVE_PATH_VALUE = "/slots-cache"


def _uses_main_slot_save_path(alias: str) -> bool:
    """True when a router alias opts into the main engine's slot cache dir."""
    name = alias.lower()
    return any(token in name for token in SLOT_SAVE_PATH_TOKENS)


# Router paths llama-server itself sees, per engine (models.ini entries are
# written from the container's point of view, never the host's).
_ENGINE_CONTAINER_DIRS = {
    ENGINE_MAIN: "/router-models",
    ENGINE_PRISM: "/router-models-prism",
    ENGINE_VISION: "/router-models-vision",
    ENGINE_BASALT: "/router-models-basalt",
    ENGINE_STRATA: "/router-models-strata",
    ENGINE_IK_LLAMA: "/router-models-ik-llama",
    ENGINE_PXA: "/router-models-pxa",
}
_ENGINE = ENGINE_MAIN
HUGGING_FACE_BASE = os.getenv("HUGGING_FACE_BASE", "https://huggingface.co")


def _load_dotenv(env_path):
    if not env_path.exists():
        return
    with open(env_path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "=" in line:
                key, _, value = line.partition("=")
                key = key.strip()
                value = value.strip().strip("\"'")
                os.environ.setdefault(key, value)


def _find_dotenv():
    for candidate in [
        Path.cwd() / ".env",
        Path(__file__).resolve().parent / ".env",
    ]:
        if candidate.exists():
            return candidate
    parent = Path(__file__).resolve().parent
    for _ in range(5):
        parent = parent.parent
        candidate = parent / ".env"
        if candidate.exists():
            return candidate
    return None


dotenv_path = _find_dotenv()
if dotenv_path:
    _load_dotenv(dotenv_path)
    # The constants above are read before .env is loaded; pick up a Prism
    # override from it without changing how main's ROUTER_MODELS_DIR behaves.
    PRISM_ROUTER_MODELS_DIR = os.getenv("PRISM_ROUTER_MODELS_DIR", PRISM_ROUTER_MODELS_DIR)
    VISION_ROUTER_MODELS_DIR = os.getenv("VISION_ROUTER_MODELS_DIR", VISION_ROUTER_MODELS_DIR)

HUGGING_FACE_TOKEN = os.getenv("HUGGING_FACE_TOKEN") or os.getenv("HF_TOKEN")
_STOPPED = False
_CURRENT_MODEL = ""


def set_engine(engine):
    """Select which llama.cpp engine's router dir/ini/profiles this process writes.

    Called by the CLI dispatch before any router work; direct callers (tests and
    other scripts) can use it the same way. The default is always ``main``.
    """
    global _ENGINE
    if engine not in SUPPORTED_ENGINES:
        raise ValueError(f"Unknown engine {engine!r}; expected one of {', '.join(SUPPORTED_ENGINES)}")
    _ENGINE = engine


def get_engine():
    return _ENGINE


def engine_router_dir(engine=None):
    """Host-side router directory for ``engine`` (monkeypatch-friendly)."""
    engine = engine or _ENGINE
    if engine == ENGINE_PRISM:
        # Read the env at call time too: a .env loaded after the constants, or
        # a caller that sets the variable before invoking the CLI, must win.
        return Path(os.getenv("PRISM_ROUTER_MODELS_DIR") or PRISM_ROUTER_MODELS_DIR)
    if engine == ENGINE_VISION:
        return Path(os.getenv("VISION_ROUTER_MODELS_DIR") or VISION_ROUTER_MODELS_DIR)
    return Path(ROUTER_MODELS_DIR)


def engine_ini_path(engine=None):
    return engine_router_dir(engine) / "models.ini"


def engine_container_dir(engine=None):
    """Path llama-server sees for the engine's router directory."""
    engine = engine or _ENGINE
    return _ENGINE_CONTAINER_DIRS[engine]


def engine_profile_path(router_path, image=False):
    """Profile overlay next to a router entry (in that engine's router dir)."""
    stem = router_path.name if image else router_path.stem
    return router_path.with_name(f"{stem}.profile.json")


def _container_to_host_path(path):
    """Map a path llama-server sees to the same file on the host, or None.

    Router links written by pull/import are relative (``../models/blobs/...``),
    which dangles in another engine's router dir. Profiles, however, carry
    container paths such as ``/router-models/companions/mmproj-F16.gguf``, so a
    companion-backed model has to be resolved through the same mounts the
    containers use before deciding whether it exists.
    """
    p = Path(path)
    if not p.is_absolute():
        return None
    parts = p.parts
    mappings = [("/models", Path(MODELS_DIR))]
    mappings.extend(
        (container_dir, engine_router_dir(engine)) for engine, container_dir in _ENGINE_CONTAINER_DIRS.items()
    )
    for container_dir, host_dir in mappings:
        container_parts = Path(container_dir).parts
        if parts[: len(container_parts)] == container_parts:
            return host_dir.joinpath(*parts[len(container_parts) :])
    return None


def _resolve_router_link(link):
    """The file a router entry points at, resolving container paths on the host.

    A link can be relative (the normal manifest-backed case), absolute (a
    companion-backed model, so the same link works from every engine's router
    dir), or point at a path that only exists inside a container. Returning None
    means it cannot be followed from here, which keeps the old "keep its ini
    section" behavior instead of dropping a model.
    """
    if not link.is_symlink():
        return link if link.exists() else None
    raw = os.readlink(link)
    target = Path(raw)
    if target.is_absolute():
        if target.exists():
            return target
        mapped = _container_to_host_path(target)
        return mapped if mapped is not None and mapped.exists() else None
    direct = link.parent / target
    if direct.exists():
        return direct
    normalized = os.path.normpath(str(target))
    prefix = f"..{os.sep}models"
    if normalized == prefix or normalized.startswith(prefix + os.sep):
        mapped = Path(MODELS_DIR) / normalized[len(prefix) :].lstrip(os.sep)
        if mapped.exists():
            return mapped
    return None


def profile_engine_for_stem(stem, engine=ENGINE_PRISM):
    """The engine a profile declares in ``engine``'s router, or None."""
    path = engine_profile_path(engine_router_dir(engine) / f"{stem}.gguf")
    try:
        with open(path, encoding="utf-8") as f:
            declared = json.load(f).get("engine")
    except Exception:
        return None
    return declared if declared in SUPPORTED_ENGINES else None


def declared_engine_for_stem(stem):
    """The engine a model is assigned to, looking in every router dir."""
    for engine in SUPPORTED_ENGINES:
        declared = profile_engine_for_stem(stem, engine)
        if declared:
            return declared
    return None


def model_eligible_for_engine(model_name):
    """Whether reindexing the selected engine should touch this local model."""
    stem = Path(router_filename_for_model_name(normalize_model_name(model_name))).stem
    declared = declared_engine_for_stem(stem)
    # An unannotated model belongs to main. A model annotated for a different
    # engine is invisible to every other reindex, so sections stay isolated.
    return declared == get_engine() if declared else get_engine() == ENGINE_MAIN


def _signal_handler(signum, frame):
    """Handle SIGTERM/SIGINT for graceful download interruption."""
    global _STOPPED
    _STOPPED = True


signal.signal(signal.SIGTERM, _signal_handler)
signal.signal(signal.SIGINT, _signal_handler)


def _should_stop():
    """Check if download should be stopped (signal or marker file)."""
    if _STOPPED:
        return True
    if not _CURRENT_MODEL:
        return False
    # Check for stop marker file: .alpaca-stop/{model_name}
    safe_name = _CURRENT_MODEL.replace("/", "_").replace(":", "_")
    router_dir = os.getenv("ROUTER_MODELS_DIR")
    stop_dirs = [
        Path.cwd() / ".alpaca-stop",
        Path(__file__).resolve().parent / ".alpaca-stop",
    ]
    if router_dir:
        stop_dirs.append(Path(router_dir) / ".alpaca-stop")
    for stop_dir in stop_dirs:
        if stop_dir.exists():
            stop_file = stop_dir / safe_name
            if stop_file.is_file():
                return True
    return False


def _clear_stop_marker(model_name):
    """Remove any lingering stop-marker so a previous cancel/stop does not
    permanently block future pulls of this model. See AGENTS.md 'Clean Stop
    Markers' gotcha. Safe to call when no marker exists."""
    safe_name = model_name.replace("/", "_").replace(":", "_")
    stop_dirs = [
        Path.cwd() / ".alpaca-stop",
        Path(__file__).resolve().parent / ".alpaca-stop",
    ]
    router_dir = os.getenv("ROUTER_MODELS_DIR")
    if router_dir:
        stop_dirs.append(Path(router_dir) / ".alpaca-stop")
    for stop_dir in stop_dirs:
        with contextlib.suppress(OSError):
            (stop_dir / safe_name).unlink(missing_ok=True)


MODEL_LAYER_MEDIA_TYPE = "application/vnd.ollama.image.model"
MODEL_GGUF_MEDIA_TYPE = "application/vnd.ollama.image.model+gguf"
MANIFEST_MEDIA_TYPE = "application/vnd.docker.distribution.manifest.v2+json"
CONFIG_MEDIA_TYPE = "application/vnd.docker.container.image.v1+json"


def normalize_model_name(model_name):
    return model_name if ":" in model_name else f"{model_name}:latest"


def sanitize_model_component(value):
    value = re.sub(r"[^A-Za-z0-9._-]+", "-", value.strip())
    value = value.strip("-.")
    return value or "model"


def _read_gguf_metadata(path: str) -> dict:
    """Parse only the metadata header from a GGUF file (fast, no full load)."""
    meta: dict = {}
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            return meta
        struct.unpack("<I", f.read(4))
        struct.unpack("<Q", f.read(8))
        kv_count = struct.unpack("<Q", f.read(8))[0]

        for _ in range(kv_count):
            key_len = struct.unpack("<Q", f.read(8))[0]  # uint64, not uint32
            key = f.read(key_len).decode("utf-8", errors="replace")
            val_type = struct.unpack("<I", f.read(4))[0]

            # GGUF value types: 0=uint8,1=int8,2=uint16,3=int16,4=uint32,
            # 5=int32,6=float32,7=bool,8=str,9=array,10=uint64,11=int64,12=float64
            if val_type == 8:  # string
                str_len = struct.unpack("<Q", f.read(8))[0]
                val = f.read(str_len).decode("utf-8", errors="replace")
                meta[key] = val
            elif val_type in (0, 1, 4, 5, 10, 11):  # integer types
                fmt = {0: "<B", 1: "<b", 4: "<I", 5: "<i", 10: "<Q", 11: "<q"}
                val = struct.unpack(fmt[val_type], f.read(struct.calcsize(fmt[val_type])))[0]
                meta[key] = val
            elif val_type == 7:  # bool
                meta[key] = struct.unpack("<?", f.read(1))[0]
            elif val_type == 6:  # float32
                meta[key] = struct.unpack("<f", f.read(4))[0]
            elif val_type == 12:  # float64
                meta[key] = struct.unpack("<d", f.read(8))[0]
            elif val_type == 9:  # array
                arr_type = struct.unpack("<I", f.read(4))[0]
                arr_len = struct.unpack("<Q", f.read(8))[0]
                # Skip array contents - we only care about scalar metadata
                if arr_type == 8:  # array of strings
                    for _ in range(arr_len):
                        sl = struct.unpack("<Q", f.read(8))[0]
                        f.read(sl)
                else:
                    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
                    skip = arr_len * sizes.get(arr_type, 0)
                    f.read(skip)
            else:
                # Unknown type - skip conservatively
                break

    return meta


def _model_size_params(meta: dict) -> int:
    """Return total parameter count from GGUF metadata, or 0 if unknown."""
    pc = meta.get("general.parameter_count", 0)
    if isinstance(pc, int) and pc > 0:
        return pc
    label = meta.get("general.size_label", "")
    if isinstance(label, str):
        m = re.match(r"(\d+(?:\.\d+)?)\s*[Bb]", label)
        if m:
            return int(float(m.group(1)) * 1_000_000_000)
    return 0


_FA_UNSUPPORTED_ARCHS = {
    "mamba",
    "rwkv",
    "rwkv6",
    "wavtokenizer",
}


def _supports_flash_attn(meta: dict) -> bool:
    arch = meta.get("general.architecture", "").lower()
    if not arch:
        return False
    return arch not in _FA_UNSUPPORTED_ARCHS


#: MiB per card the fitting leaves free for a built-in draft model, whose memory it does not count.
FIT_TARGET_WITH_DRAFT = "2048"


def _moe_placement(engine: str, profile: dict, has_draft: bool) -> dict[str, str]:
    """How a mixture-of-experts model is laid out over the cards and the processor.

    The main engine measures the cards it finds and fills them (``fit``); a fixed
    number of layers left most of two cards empty (Dec 2026: 22 tokens a second with
    7.5 of 24 GB used, 72 when fitted). It only fits what nobody has set, so a profile
    with its own numbers keeps them.
    """
    if engine != ENGINE_MAIN:
        return {"n-cpu-moe": "40"}
    if "n-cpu-moe" in profile:
        return {}
    if "n-gpu-layers" in profile and str(profile["n-gpu-layers"]) != "auto":
        # Layers were chosen, the experts were not: they stay in memory.
        return {"cpu-moe": "true"}
    placement = {"n-gpu-layers": "auto", "fit": "on"}
    if has_draft:
        placement["fit-target"] = FIT_TARGET_WITH_DRAFT
    return placement


def _is_moe(meta: dict) -> bool:
    for key, val in meta.items():
        if key.endswith(".expert_count") and isinstance(val, int) and val > 0:
            return True
        if key.endswith(".expert_used_count") and isinstance(val, int) and val > 0:
            return True
    arch = meta.get("general.architecture", "")
    return "moe" in arch.lower()


def _image_model_family_for_router_entry(entry):
    """Return the model_family for a router .gguf entry if it is an image model, else None.

    Matches the router filename against local Ollama manifests and inspects the
    config blob's ``model_family``/``families`` - the authoritative signal written by
    the puller for Stable Diffusion imports (e.g. ``stable-diffusion``). This reliably
    catches models like ``qwen-image`` whose GGUF architecture is not literally "sd".
    """
    entry_name = entry.name
    try:
        for model_name, _path, manifest in iter_local_models():
            if not manifest:
                continue
            if router_filename_for_model_name(model_name) != entry_name:
                continue
            config = manifest.get("config", {})
            digest = config.get("digest")
            cfg = {}
            if digest:
                cfg_path = blob_path_for_digest(digest)
                if cfg_path.exists():
                    try:
                        cfg = json.loads(cfg_path.read_text())
                    except Exception:
                        cfg = {}
            family = cfg.get("model_family")
            families = cfg.get("families") or []
            known_image_families = {"stable-diffusion", "qwen-image", "flux", "sdxl", "sd3", "wan"}
            if (
                family in known_image_families
                or any(f in known_image_families for f in families)
                or (family and ("image" in family.lower() or "diffusion" in family.lower()))
            ):
                return family or "stable-diffusion"
    except Exception as e:
        if isinstance(e, PermissionError):
            print(
                f"Warning: Manifest access permission denied ({e}). Ensure container/process has read access.",
                file=sys.stderr,
            )
        return None
    return None


def _detect_sd_family(repo, filename):
    """Best-effort detection of an image/SD model family from a Hugging Face
    repo/file reference. Returns one of 'qwen-image', 'flux', 'stable-diffusion'
    or None for plain LLM GGUFs."""
    name_lower = f"{repo}/{filename}".lower()
    if "qwen-image" in name_lower or "qwen_image" in name_lower:
        return "qwen-image"
    if "flux" in name_lower:
        return "flux"
    if any(
        kw in name_lower
        for kw in [
            "stable-diffusion",
            "sdxl",
            "sd1.",
            "sd2.",
            "sd3",
            "sd-",
            "illustrious",
            "pony",
            "photoreal",
        ]
    ):
        return "stable-diffusion"
    return None


def create_model_profile(router_path, manifest=None, repo=None, filename=None):
    """Create a companion ``.profile.json`` for a freshly pulled model.

    This makes the model appear in the dashboard profiles UI, and (for
    image/SD models) lets the sd-server load it. Image models get a specific
    ``model_family`` plus a default ``gpu_layers``; LLM models get an (initially
    empty) overlay profile that mirrors the behaviour of benchmark-generated
    profiles. No-op if a profile already exists, so re-pulls and manual edits
    are preserved.
    """
    if not router_path or not (router_path.exists() or router_path.is_symlink()):
        return

    # Prefer a specific family from the source reference, then fall back to the
    # manifest's recorded model_family (reliable for Ollama pulls).
    family = None
    if repo and filename:
        family = _detect_sd_family(repo, filename)
    if family is None and manifest is not None:
        cfg = {}
        config = manifest.get("config", {})
        digest = config.get("digest")
        if digest:
            cfg_path = blob_path_for_digest(digest)
            if cfg_path.exists():
                try:
                    cfg = json.loads(cfg_path.read_text())
                except Exception:
                    cfg = {}
        fam = cfg.get("model_family")
        if fam and fam != "gguf":
            family = fam

    if family:
        # Image/SD models: name the profile after the full symlink so the proxy's
        # iter_router_sd_models() (entry.path + ".profile.json") discovers it.
        profile_path = engine_profile_path(router_path, image=True)
        content = {"model_family": family}
        if family in ("qwen-image", "flux", "stable-diffusion"):
            content["gpu_layers"] = os.environ.get("SD_GPU_LAYERS", "40")
    else:
        # LLM models: name the profile after the symlink stem (alias.profile.json).
        profile_path = engine_profile_path(router_path)
        content = {}
        if _ENGINE != ENGINE_MAIN:
            # The profile is the per-model record of which engine owns it;
            # models.ini stays a valid llama-server preset file (no engine key).
            content["engine"] = _ENGINE

    if profile_path.exists():
        return
    try:
        profile_path.write_text(json.dumps(content, indent=2) + "\n")
        with contextlib.suppress(Exception):
            os.chmod(profile_path, 0o666)
        print(f"Created model profile: {profile_path.name}")
    except Exception as e:
        print(f"Warning: could not create model profile {profile_path}: {e}", file=sys.stderr)


SCAN_LOCK_NAME = ".settings-scan.lock"
SCAN_LOCK_STALE_S = 3600


def settings_scan_active(router_dir: Path) -> bool:
    """True while settings_scan.py owns models.ini (its lock is fresh). The scan
    rewrites the whole file from memory, so a concurrent writer's change would be
    silently undone - or would undo the scan's."""
    lock = Path(router_dir) / SCAN_LOCK_NAME
    try:
        return time.time() - lock.stat().st_mtime < SCAN_LOCK_STALE_S
    except OSError:
        return False


# Profile overlay keys consumed by the proxy/web/SD harnesses rather than
# llama-server's --models-preset parser (which rejects unknown keys and crash-loops).
# `engine` selects the router/llama-server fork and belongs only in the profile.
_HARNESS_ONLY_PROFILE_KEYS = frozenset(
    {
        "model",
        "engine",
        "thinking",
        "think",
        # The proxy reads these per-model values from the profile and maps the
        # effort onto the template's named levels before injecting it as
        # chat_template_kwargs.reasoning_effort. ``thinking-off-effort`` keeps
        # thinking on at a reduced effort when think=False would leak reasoning
        # into content. llama-server's preset parser would reject these keys
        # and crash-loop.
        "reasoning-effort",
        "reasoning-effort-levels",
        "thinking-off-effort",
        "reasoning-mode",
        "model_family",
        "extra_args",
        "extra-args",
        "vae",
        "clip_l",
        "t5xxl",
        "llm",
        "llm_vision",
        "llm-vision",
        "llm_vision_path",
        "gpu_layers",
        "n_gpu_layers",
        "n_cpu_moe",
        "mlock",
        "no-mmap",
    }
)


def _is_harness_only_profile_key(key: str) -> bool:
    return key in _HARNESS_ONLY_PROFILE_KEYS or key.startswith("bench-verified")


def _reasoning_default_lines() -> list[str]:
    """Return the [*] reasoning defaults from the Settings-UI environment.

    These used to be server command line flags (--reasoning-budget /
    --reasoning-format). The llama.cpp router lets the command line override a
    model's preset, so those flags silently overrode every model's own
    reasoning-budget in its section. Written into ``[*]`` they are a default
    that a model section overrides, which is what a per-model budget means.

    An unset or malformed value is skipped with a warning, never raised: the
    one-shot indexer must exit 0, and a value the preset parser rejects would
    crash-loop the engine. Compose still requires both variables for the
    services that generate models.ini.
    """
    lines: list[str] = []
    raw_budget = os.getenv("LLAMA_REASONING_BUDGET", "").strip()
    if not raw_budget:
        print(
            "Warning: LLAMA_REASONING_BUDGET is not set; models.ini [*] gets no default "
            "reasoning budget (set it in .env via the Settings UI).",
            file=sys.stderr,
        )
    else:
        try:
            budget = int(raw_budget)
        except ValueError:
            print(
                f"Warning: LLAMA_REASONING_BUDGET={raw_budget!r} is not an integer; "
                "models.ini [*] gets no default reasoning budget.",
                file=sys.stderr,
            )
        else:
            lines.append(f"reasoning-budget = {budget}")

    fmt = os.getenv("LLAMA_REASONING_FORMAT", "").strip()
    if not fmt:
        print(
            "Warning: LLAMA_REASONING_FORMAT is not set; models.ini [*] gets no default "
            "reasoning format (set it in .env via the Settings UI).",
            file=sys.stderr,
        )
    else:
        lines.append(f"reasoning-format = {fmt}")
    return lines


def update_models_ini():
    """Scan the selected engine's router directory and regenerate its models.ini."""
    router_dir = engine_router_dir()
    ini_path = engine_ini_path()
    container_dir = engine_container_dir()
    if settings_scan_active(router_dir):
        # Skip, never fail: the container's one-shot indexer runs this at
        # startup, and the stack waits for it to exit 0.
        print(
            "Warning: a settings scan is running and owns models.ini; it was NOT regenerated. "
            "Reindex again when the scan finishes.",
            file=sys.stderr,
        )
        return False

    # Load runtime exclusions
    mtp_incompatible = set()
    mtp_inc_file = router_dir / ".mtp_incompatible_models.json"
    if mtp_inc_file.exists():
        try:
            with open(mtp_inc_file) as f:
                mtp_incompatible = set(json.load(f))
        except Exception:
            pass

    safe_settings = set()
    safe_file = router_dir / ".safe_settings_models.json"
    if safe_file.exists():
        try:
            with open(safe_file) as f:
                safe_settings = set(json.load(f))
        except Exception:
            pass

    default_lines = [
        "load-mode = mmap",
        "batch-size = 1024",
        "ubatch-size = 1024",
        "parallel = 2",
        "kv-unified = true",
        "n-gpu-layers = 99",
        "temperature = 0.6",
    ]
    # Server-wide reasoning defaults, overridable per model. Written here (not
    # passed as command line flags) so a model's own reasoning-budget wins.
    default_lines.extend(_reasoning_default_lines())
    if get_engine() in (ENGINE_PRISM, ENGINE_VISION):
        engine = get_engine()
        # Both additive engines use the same conservative allow-list so a main
        # preset key cannot crash-loop their server. In CPU mode vision's
        # default must not claim VRAM; in gpu/auto mode the normal GPU default
        # stays and auto adds a hidden @gpu twin beside each model section.
        allowed = PRISM_INI_DEFAULT_KEYS
        filtered_defaults = []
        for line in default_lines:
            key = line.split("=", 1)[0].strip()
            if key in allowed:
                filtered_defaults.append(line)
            else:
                print(f"{engine} models.ini: dropping main-only [*] key {key}", file=sys.stderr)
        if engine == ENGINE_VISION and vision_gpu_mode() == "cpu":
            filtered_defaults = [
                "n-gpu-layers = 0" if line.startswith("n-gpu-layers") else line for line in filtered_defaults
            ]
            if not any(line.startswith("n-gpu-layers") for line in filtered_defaults):
                filtered_defaults.append("n-gpu-layers = 0")
        default_lines = filtered_defaults

    content = [
        "# models.ini - Per-model presets for llama-server router mode",
        "",
        "[*]",
    ]
    # NOTE (2026-09): llama.cpp removed --mlock/--mmap/--no-mmap; the
    # preset parser hard-fails on those keys. load-mode selects the
    # replacement (mlock = pin pages, mmap = demand-paged file mapping).
    # Default to mmap: a pinned 17.3 GiB GGUF inside a cgroup memory cap
    # cannot be reclaimed, so the cgroup sits at memory.max, memory
    # pressure spikes and systemd-oomd SIGKILLs llama-server mid-load
    # (exit 137 -> the 503 queue_timeout). mmap keeps the weights in
    # reclaimable page cache instead.
    # Global default sampling temperature (timeless). Per-model profile
    # temperatures override this; benchmarks fail loudly without either.
    content.extend(default_lines)
    content.append("")

    # Preserve user-authored benchmark-wide defaults ([benchmark] section) that
    # the reindexer does not derive, e.g. reasoning-budget / thinking used by
    # the benchmark harnesses.
    preexisting_sections = {}
    existing_ini = configparser.ConfigParser(delimiters=("=",))
    with contextlib.suppress(Exception):
        existing_ini.read(ini_path)
    kept_unresolved: list[str] = []
    try:
        cp = configparser.ConfigParser(delimiters=("=",))
        cp.read(ini_path)
        for sec in ("benchmark", "benchmarks"):
            if cp.has_section(sec):
                items = dict(cp[sec])
                if items:
                    preexisting_sections[sec] = items
    except Exception as e:
        print(f"Warning: could not read existing [benchmark] section: {e}", file=sys.stderr)
    for sec, items in preexisting_sections.items():
        content.append(f"[{sec}]")
        for k, v in items.items():
            content.append(f"{k} = {v}")
        content.append("")

    split_alias_for_shard: dict[str, str] = {}
    split_canonical_aliases: set[str] = set()
    if router_dir.exists():
        for model_name, _manifest_path, manifest in iter_local_models():
            if not model_eligible_for_engine(model_name):
                continue
            layer = model_layer(manifest)
            digest = layer.get("digest")
            if not digest:
                continue
            split_first = _find_split_first_shard(router_dir, blob_path_for_digest(digest))
            if split_first is not None:
                canonical_alias = Path(router_filename_for_model_name(model_name)).stem
                split_alias_for_shard[split_first.stem] = canonical_alias
                split_canonical_aliases.add(canonical_alias)

    if router_dir.exists():
        for entry in sorted(router_dir.iterdir()):
            if entry.suffix == ".gguf":
                split_parts = _split_gguf_parts(entry.stem)
                if split_parts is not None and split_parts[1] > 1:
                    # Secondary shards (00002-of-0000N ..) are discovered by
                    # llama.cpp from shard 1 and are never standalone models.
                    continue
                if split_parts is None and entry.stem in split_canonical_aliases:
                    # A stale non-split symlink (e.g. Model--latest.gguf) next
                    # to split shards would fail llama-server with "invalid
                    # split file name"; the first shard represents this alias.
                    continue
                alias = split_alias_for_shard.get(entry.stem, entry.stem)
                declared_engine = declared_engine_for_stem(alias)
                if declared_engine is None and alias != entry.stem:
                    declared_engine = declared_engine_for_stem(entry.stem)
                if declared_engine is not None and declared_engine != get_engine():
                    # Each router dir only holds its own engine's models,
                    # including one whose profile is written just after the
                    # ini during import. An unannotated link still belongs to
                    # main, so a fresh clone's startup reindex keeps working.
                    continue
                resolved = _resolve_router_link(entry)
                if resolved is None:
                    # Router links are relative to the CONTAINER layout
                    # (../models/blobs = /models). Run on the host, every one of
                    # them dangles, and dropping their sections wiped models.ini
                    # down to the one model whose link happened to resolve. A
                    # link we cannot follow from here keeps its existing section.
                    if existing_ini.has_section(alias):
                        content.append(f"[{alias}]")
                        content.extend(
                            f"{k} = {v}"
                            for k, v in existing_ini[alias].items()
                            if not _is_harness_only_profile_key(k)
                        )
                        content.append("")
                        kept_unresolved.append(alias)
                    continue

                if "projector" in alias.lower() or "mmproj" in alias.lower():
                    continue

                # Skip stable-diffusion / image-generation models in the llama-server
                # models.ini. These must never be registered as llama.cpp LLMs - they
                # are handled exclusively by the sd-server. The authoritative signal is
                # the model's Ollama manifest `model_family` (set to "stable-diffusion"
                # by the puller for SD imports); we fall back to a GGUF arch/keyword
                # heuristic only when no manifest is available.
                is_sd = False
                try:
                    manifest_family = _image_model_family_for_router_entry(entry)
                    if manifest_family:
                        is_sd = True
                    else:
                        meta = _read_gguf_metadata(str(resolved))
                        arch = meta.get("general.architecture", "").lower()
                        if (
                            arch in ("sd", "stable-diffusion", "flux", "qwen-image", "qwen_image", "wan", "diffusion")
                            or "image" in arch
                            or "diffusion" in arch
                            or any(
                                kw in entry.name.lower() or kw in alias.lower()
                                for kw in [
                                    "stable-diffusion",
                                    "sdxl",
                                    "sd1.",
                                    "sd2.",
                                    "sd3",
                                    "flux",
                                    "pony",
                                    "photoreal",
                                    "sd-",
                                    "illustrious",
                                    "qwen-image",
                                    "qwen_image",
                                    "wan-2",
                                    "wan_2",
                                ]
                            )
                        ):
                            is_sd = True
                except Exception:
                    pass
                if is_sd:
                    continue

                is_moe = False
                param_count = 0
                flash_attn = False
                projector_path = None

                # Look for a projector file for this model
                for p_entry in router_dir.iterdir():
                    if p_entry.suffix == ".gguf" and p_entry != entry:
                        p_name = p_entry.name.lower()
                        if "projector" in p_name or "mmproj" in p_name:
                            stem_clean = entry.stem.lower().replace("--latest", "").replace("--latest-gguf", "")
                            p_clean = p_entry.stem.lower()
                            if (
                                stem_clean in p_clean
                                or p_clean.startswith(stem_clean)
                                or len(list(router_dir.glob("*projector*.gguf"))) == 1
                                or len(list(router_dir.glob("*mmproj*.gguf"))) == 1
                            ):
                                projector_path = f"{container_dir}/{p_entry.name}"
                                break

                try:
                    meta = _read_gguf_metadata(str(resolved))
                    is_moe = _is_moe(meta)
                    param_count = _model_size_params(meta)
                    flash_attn = _supports_flash_attn(meta)
                except Exception as e:
                    print(
                        f"Warning: could not read model metadata for {entry.name}: {e}",
                        file=sys.stderr,
                    )

                small_model = param_count > 0 and param_count < 9_000_000_000
                is_mtp_capable = ("mtp" in entry.name.lower() or "mtp" in alias.lower()) and (
                    entry.name not in mtp_incompatible and alias not in mtp_incompatible
                )
                is_safe = alias in safe_settings or entry.name in safe_settings

                profile_file = router_dir / f"{alias}.profile.json"
                profile = {}
                if profile_file.exists():
                    try:
                        with open(profile_file) as pf:
                            profile = json.load(pf)
                    except Exception as e:
                        print(
                            f"Warning: could not read model profile for {alias}: {e}",
                            file=sys.stderr,
                        )

                model_settings = {}
                if projector_path:
                    model_settings["mmproj"] = projector_path
                if is_safe or small_model:
                    model_settings["ctx-size"] = "8192"
                    model_settings["cache-type-k"] = "f16"
                    model_settings["cache-type-v"] = "f16"
                else:
                    if not is_moe:
                        model_settings["ctx-size"] = "32768"
                    else:
                        model_settings["ctx-size"] = "98304"
                    model_settings["cache-type-k"] = "q4_0"
                    model_settings["cache-type-v"] = "q4_0"

                if is_safe:
                    model_settings["flash-attn"] = "off"
                elif flash_attn:
                    model_settings["flash-attn"] = "on"
                else:
                    model_settings["flash-attn"] = "off"

                if is_moe:
                    model_settings.update(_moe_placement(get_engine(), profile, is_mtp_capable))
                    if is_mtp_capable:
                        model_settings["spec-type"] = "draft-mtp"
                        model_settings["spec-draft-n-max"] = "3"
                    else:
                        model_settings["spec-type"] = "none"
                        model_settings["spec-draft-n-max"] = "0"
                else:
                    model_settings["spec-type"] = "none"
                    model_settings["spec-draft-n-max"] = "0"

                if profile:
                    # Strip harness-only overlay keys (thinking, SD paths,
                    # bench-verified*, legacy mlock/no-mmap) that llama-server's
                    # --models-preset parser rejects and crash-loops on.
                    unpin = False
                    for k, v in profile.items():
                        if k in ("mlock", "no-mmap"):
                            if str(v).lower() == "false":
                                unpin = True
                            continue
                        if _is_harness_only_profile_key(k):
                            continue
                        # reasoning-budget / reasoning-format are llama-server
                        # options, not harness keys: a profile's value becomes
                        # this model's own preset on either engine (server-level
                        # reasoning caps cannot be applied per request).
                        model_settings[k] = str(v)
                    if unpin and "load-mode" not in model_settings:
                        # Old mlock=false/no-mmap=false meant plain mmap.
                        model_settings["load-mode"] = "mmap"

                if "slot-save-path" not in model_settings and _uses_main_slot_save_path(alias):
                    # These models keep their checkpoints in the main engine's
                    # slot cache dir; every other model (Inkling, ...) lets
                    # the writing engine choose its own dir.
                    model_settings["slot-save-path"] = SLOT_SAVE_PATH_VALUE

                if get_engine() == ENGINE_VISION:
                    # A migrated profile may carry settings from its old engine.
                    # cpu/auto write a public CPU section; the hidden GPU twin
                    # below is what auto selects when the card is free.
                    gpu_settings = dict(model_settings)
                    if flash_attn and not is_safe:
                        gpu_settings["flash-attn"] = "on"
                    else:
                        gpu_settings["flash-attn"] = "off"
                    if vision_gpu_mode() == "gpu":
                        model_settings = gpu_settings
                        model_settings["n-gpu-layers"] = "99"
                    else:
                        model_settings["n-gpu-layers"] = "0"
                        model_settings["flash-attn"] = "off"

                if str(model_settings.get("n-gpu-layers", "")).strip() == "0":
                    # A CPU-configured section must not touch the GPU at all:
                    # `device = none` makes llama.cpp register no GPU device, so
                    # the model cannot allocate (or displace a resident model's)
                    # VRAM. Without it, a CUDA context still reserves ~300 MiB
                    # and KV/compute buffers may land on the card.
                    model_settings["device"] = "none"

                content.append(f"[{alias}]")
                content.append(f"model = {container_dir}/{entry.name}")
                for k, v in model_settings.items():
                    content.append(f"{k} = {v}")

                if get_engine() == ENGINE_VISION and vision_gpu_mode() == "auto":
                    # Hidden twin: no router symlink is made, so the public
                    # model list stays exactly one entry per GGUF. The proxy
                    # resolves this section at load time and rewrites learned
                    # settings here instead of touching the public profile.
                    gpu_settings["n-gpu-layers"] = "99"
                    content.append(f"[{alias}{GPU_VARIANT_SUFFIX}]")
                    content.append(f"model = {container_dir}/{entry.name}")
                    for k, v in gpu_settings.items():
                        content.append(f"{k} = {v}")

                content.append("")

    temp_ini = ini_path.with_suffix(".ini.tmp")
    # Ensure the router directory exists so the atomic replace below cannot
    # fail when the directory is missing (e.g. a fresh checkout or a removed
    # model whose router dir was deleted).
    ini_path.parent.mkdir(parents=True, exist_ok=True)
    with open(temp_ini, "w", encoding="utf-8") as f:
        f.write("\n".join(content))
    with contextlib.suppress(Exception):
        os.chmod(temp_ini, 0o666)
    os.replace(temp_ini, ini_path)
    with contextlib.suppress(Exception):
        os.chmod(ini_path, 0o666)
    print(f"Updated models preset configuration at {ini_path}")
    if kept_unresolved:
        print(
            f"Warning: kept {len(kept_unresolved)} section(s) whose router link does not resolve from here "
            f"({', '.join(kept_unresolved)}); reindex inside the container (docker compose run --rm "
            "alpaca-indexer) to rebuild them.",
            file=sys.stderr,
        )


def get_model_info(model_name):
    normalized = normalize_model_name(model_name)
    name, tag = normalized.rsplit(":", 1)
    repo = f"library/{name}" if "/" not in name else name
    manifest_path = Path(MODELS_DIR) / "manifests" / "registry.ollama.ai" / repo / tag
    return repo, tag, manifest_path


def manifest_path_for_local_name(local_name):
    return get_model_info(local_name)[2]


def model_layer(manifest):
    for layer in manifest.get("layers", []):
        media_type = layer.get("mediaType", "")
        if media_type.startswith(MODEL_LAYER_MEDIA_TYPE):
            return layer
    return {}


def normalized_model_parts(model_name):
    normalized = normalize_model_name(model_name)
    name, tag = normalized.rsplit(":", 1)
    return name, tag


def router_filename_for_model_name(model_name):
    name, tag = normalized_model_parts(model_name)
    flattened = f"{name}--{tag}".replace("/", "--")
    ext = ".safetensors" if "safetensors" in model_name.lower() or "safetensors" in tag.lower() else ".gguf"
    return f"{sanitize_model_component(flattened)}{ext}"


def router_models_dir():
    return engine_router_dir()


def router_model_path_for_name(model_name):
    return router_models_dir() / router_filename_for_model_name(model_name)


def model_blobs(manifest):
    layers = manifest.get("layers", [])
    config = manifest.get("config", {})
    for layer in [config, *layers]:
        digest = layer.get("digest")
        if digest:
            yield digest


def blob_path_for_digest(digest):
    return Path(MODELS_DIR) / "blobs" / digest.replace(":", "-")


def load_manifest(manifest_path):
    with open(manifest_path, encoding="utf-8") as handle:
        return json.load(handle)


def write_manifest_atomic(manifest_path, manifest):
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = manifest_path.with_suffix(f"{manifest_path.suffix}.tmp")
    with open(temp_path, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
    os.replace(temp_path, manifest_path)


def is_model_complete(manifest):
    for layer in [manifest.get("config", {}), *manifest.get("layers", [])]:
        digest = layer.get("digest")
        if not digest:
            continue
        blob_path = blob_path_for_digest(digest)
        if not blob_path.exists():
            return False
        if blob_path.stat().st_size != layer.get("size", 0):
            return False
    return True


_SPLIT_GGUF_RE = re.compile(r"^(.+)-(\d{5})-of-(\d{5})$")


def _split_gguf_parts(stem: str) -> tuple[str, int, int] | None:
    """Return ``(prefix, shard_index, shard_total)`` for a split GGUF stem."""
    match = _SPLIT_GGUF_RE.match(stem)
    if not match:
        return None
    shard_index = int(match.group(2))
    shard_total = int(match.group(3))
    if shard_total < 2 or shard_index < 1 or shard_index > shard_total:
        return None
    return match.group(1), shard_index, shard_total


def _find_split_first_shard(router_dir: Path, blob_path: Path) -> Path | None:
    """Find an existing ``*-00001-of-NNNNN.gguf`` router link pointing to ``blob_path``."""
    if not router_dir.exists():
        return None
    target_name = blob_path.name
    try:
        resolved_blob = blob_path.resolve() if blob_path.exists() else None
    except OSError:
        resolved_blob = None
    for entry in sorted(router_dir.iterdir()):
        if entry.suffix != ".gguf":
            continue
        parts = _split_gguf_parts(entry.stem)
        if parts is None or parts[1] != 1:
            continue
        if entry.is_symlink():
            try:
                if Path(os.readlink(entry)).name == target_name:
                    return entry
            except OSError:
                pass
        if resolved_blob is not None:
            resolved_entry = _resolve_router_link(entry)
            if resolved_entry is not None and resolved_entry == resolved_blob:
                return entry
    return None


def ensure_router_symlink(model_name, manifest):
    layer = model_layer(manifest)
    digest = layer.get("digest")
    if not digest:
        raise RuntimeError(f"Model {normalize_model_name(model_name)} has no GGUF model layer.")

    blob_path = blob_path_for_digest(digest)
    if not blob_path.exists():
        raise RuntimeError(f"Missing blob for {normalize_model_name(model_name)}: {blob_path}")

    router_path = router_model_path_for_name(model_name)
    router_path.parent.mkdir(parents=True, exist_ok=True)
    split_first = _find_split_first_shard(router_path.parent, blob_path)
    if split_first is not None:
        # llama.cpp requires split GGUFs to be loaded via their
        # *-00001-of-NNNNN.gguf filename; a non-split --latest.gguf symlink
        # triggers "invalid split file name" on load.
        if router_path != split_first and (router_path.exists() or router_path.is_symlink()):
            router_path.unlink()
        return split_first

    relative_target = os.path.relpath(blob_path, start=router_path.parent)

    if router_path.exists() or router_path.is_symlink():
        if router_path.is_symlink() and os.readlink(router_path) == relative_target:
            return router_path
        router_path.unlink()

    os.symlink(relative_target, router_path)
    return router_path


def iter_local_models():
    manifest_root = Path(MODELS_DIR) / "manifests" / "registry.ollama.ai"
    if not manifest_root.exists():
        return

    for path in manifest_root.rglob("*"):
        if not path.is_file() or "sha256" in path.name:
            continue
        try:
            manifest = load_manifest(path)
        except (OSError, json.JSONDecodeError):
            continue
        if not is_model_complete(manifest):
            continue

        rel = path.relative_to(manifest_root)
        parts = rel.parts
        if len(parts) < 2:
            continue
        tag = parts[-1]
        name = "/".join(parts[:-1])
        if name.startswith("library/"):
            name = name[8:]
        yield normalize_model_name(f"{name}:{tag}"), path, manifest


def manifest_response(repo, tag, client, insecure=False):
    headers = {}
    url = f"{OLLAMA_REGISTRY}/{repo}/manifests/{tag}"
    if insecure and url.startswith("https://"):
        url = "http://" + url[len("https://") :]

    resp = client.get(url)
    if resp.status_code == 401:
        auth_url = OLLAMA_AUTH_URL.format(repo=repo)
        token_resp = client.get(auth_url)
        token_resp.raise_for_status()
        token = token_resp.json().get("token")
        if not token:
            raise RuntimeError("Registry auth succeeded but no token was returned.")
        headers["Authorization"] = f"Bearer {token}"
        resp = client.get(url, headers=headers)
    resp.raise_for_status()
    return resp, headers


def download_blob(client, repo, digest, expected_size, headers):
    blob_path = blob_path_for_digest(digest)
    blob_path.parent.mkdir(parents=True, exist_ok=True)

    current_size = 0
    if blob_path.exists():
        current_size = blob_path.stat().st_size
        if current_size == expected_size:
            print(f"Layer {digest[:12]} already complete.")
            return
        if current_size > expected_size:
            print(f"Layer {digest[:12]} is larger than expected. Restarting...")
            blob_path.unlink()
            current_size = 0
        else:
            print(f"Resuming layer {digest[:12]} from {current_size // 1024 // 1024} MB...")

    blob_url = f"{OLLAMA_REGISTRY}/{repo}/blobs/{digest}"
    request_headers = dict(headers)
    if current_size > 0:
        request_headers["Range"] = f"bytes={current_size}-"

    with client.stream("GET", blob_url, headers=request_headers) as response:
        if response.status_code == 416:
            print(f"Layer {digest[:12]} verified.")
            return

        mode = "ab" if response.status_code == 206 else "wb"
        if response.status_code == 200 and current_size > 0:
            print("Server does not support resume. Restarting download...")
            current_size = 0
        response.raise_for_status()

        total = int(response.headers.get("Content-Length", 0)) + current_size
        if tqdm:
            with (
                open(blob_path, mode) as handle,
                tqdm(
                    total=total,
                    initial=current_size,
                    unit_divisor=1024,
                    unit="B",
                    unit_scale=True,
                    desc=f"Pulling {digest[:12]}",
                ) as bar,
            ):
                for chunk in response.iter_bytes():
                    if _should_stop():
                        print(f"\nDownload interrupted: {digest[:12]} ({blob_path.stat().st_size} bytes)")
                        return
                    handle.write(chunk)
                    bar.update(len(chunk))
        else:
            downloaded = current_size
            with open(blob_path, mode) as handle:
                for chunk in response.iter_bytes():
                    if _should_stop():
                        print(f"\nDownload interrupted: {digest[:12]} ({blob_path.stat().st_size} bytes)")
                        return
                    handle.write(chunk)
                    downloaded += len(chunk)
                    if total > 0:
                        sys.stdout.write(f"\rProgress {digest[:12]}: {downloaded / total * 100:.1f}%")
                        sys.stdout.flush()
            print()

    final_size = blob_path.stat().st_size
    if final_size != expected_size:
        raise RuntimeError(f"Layer {digest[:12]} downloaded with size {final_size}, expected {expected_size}.")


def choose_source(model_name, source):
    if source != "auto":
        return source
    if model_name.startswith(("hf://", "https://huggingface.co/", "https://hf.co/")):
        return "huggingface"
    name = model_name.split(":")[0] if ":" in model_name else model_name
    if "/" in name and "gguf" in name.lower():
        return "huggingface"
    return "ollama"


def parse_huggingface_ref(model_name):
    if model_name.startswith("hf://"):
        parsed = urlparse(model_name)
        full_path = parsed.netloc + "/" + parsed.path.lstrip("/")
        path_parts = [part for part in full_path.split("/") if part]
        # Hugging Face repos are always owner/name; anything after that is a
        # path within the repo (e.g. hf://owner/name/vae/file.safetensors).
        if len(path_parts) >= 3:
            repo = "/".join(path_parts[:2])
            filename = "/".join(path_parts[2:])
        elif len(path_parts) == 2:
            repo = path_parts[0]
            filename = path_parts[1]
        else:
            raise ValueError("Expected hf://<owner>/<repo>/<filename> for Hugging Face pulls.")
        if not repo or not filename:
            raise ValueError("Expected hf://<repo>/<filename> for Hugging Face pulls.")
        return repo, filename

    if model_name.startswith(("https://huggingface.co/", "https://hf.co/")):
        parsed = urlparse(model_name)
        parts = [part for part in parsed.path.split("/") if part]
        if "resolve" not in parts:
            raise ValueError("Expected a Hugging Face resolve URL ending in the filename.")
        resolve_index = parts.index("resolve")
        if resolve_index < 2 or resolve_index + 2 >= len(parts):
            raise ValueError("Could not parse repository and filename from Hugging Face URL.")
        repo = "/".join(parts[:resolve_index])
        filename = "/".join(parts[resolve_index + 2 :])
        return repo, unquote(filename)

    if ":" in model_name and "/" in model_name:
        repo, filename = model_name.split(":", 1)
        if filename:
            return repo, filename

    raise ValueError(
        "For Hugging Face pulls, use one of: hf://repo/filename, https://huggingface.co/repo/resolve/main/filename, or repo:filename."
    )


def huggingface_headers():
    headers = {"User-Agent": "alpaca-puller/1.0"}
    if HUGGING_FACE_TOKEN:
        headers["Authorization"] = f"Bearer {HUGGING_FACE_TOKEN}"
    return headers


def download_with_progress(client, url, headers, label, output_path, expected_total=None):
    max_retries = 3
    for attempt in range(max_retries):
        # Re-read the actual on-disk size at the start of each attempt so a
        # partial download from a previous (failed) attempt resumes from the
        # correct offset instead of corrupting the file.
        current_size = output_path.stat().st_size if output_path.exists() else 0
        request_headers = dict(headers)
        if current_size > 0:
            request_headers["Range"] = f"bytes={current_size}-"
            print(f"Resuming {label} from {current_size // 1024 // 1024} MB...")

        try:
            with client.stream("GET", url, headers=request_headers) as response:
                if response.status_code == 416:
                    print(f"{label} already complete according to server.")
                    return output_path

                mode = "ab" if response.status_code == 206 else "wb"
                if response.status_code == 200 and current_size > 0:
                    print("Server does not support resume. Restarting download...")
                    current_size = 0

                if response.status_code >= 400:
                    body = response.read()
                    raise httpx.HTTPStatusError(
                        f"{response.status_code}: {body.decode(errors='ignore')}",
                        request=response.request,
                        response=response,
                    )

                total = int(response.headers.get("Content-Length", 0)) + current_size
                if tqdm:
                    with (
                        open(output_path, mode) as handle,
                        tqdm(
                            total=total if total > 0 else None,
                            initial=current_size,
                            unit_divisor=1024,
                            unit="B",
                            unit_scale=True,
                            desc=label,
                        ) as bar,
                    ):
                        for chunk in response.iter_bytes():
                            if _should_stop():
                                print(f"\nDownload interrupted: {label} ({output_path.stat().st_size} bytes)")
                                return None
                            handle.write(chunk)
                            bar.update(len(chunk))
                else:
                    downloaded = current_size
                    with open(output_path, mode) as handle:
                        for chunk in response.iter_bytes():
                            if _should_stop():
                                print(f"\nDownload interrupted: {label} ({output_path.stat().st_size} bytes)")
                                return None
                            handle.write(chunk)
                            downloaded += len(chunk)
                            if total > 0:
                                sys.stdout.write(f"\rProgress {label}: {downloaded / total * 100:.1f}%")
                                sys.stdout.flush()
                    if total > 0:
                        print()

                return output_path
        except (httpx.ReadError, httpx.RemoteProtocolError, ssl.SSLError) as exc:
            if attempt == max_retries - 1:
                raise
            print(f"\nDownload interrupted ({exc}). Retrying {attempt + 1}/{max_retries}...")
            time.sleep(2 * (attempt + 1))


def list_huggingface_files(repo):
    url = f"{HUGGING_FACE_BASE}/api/models/{repo}"
    try:
        resp = httpx.get(url, headers=huggingface_headers(), timeout=30.0)
        resp.raise_for_status()
        return resp.json()
    except Exception:
        return []


def resolve_huggingface_filename(repo, requested_filename):
    supported_exts = (".gguf", ".safetensors", ".ckpt", ".bin")
    if requested_filename.endswith(supported_exts):
        return requested_filename
    model_info = list_huggingface_files(repo)
    if not model_info or not isinstance(model_info, dict):
        return requested_filename
    siblings = model_info.get("siblings", [])
    files = [s.get("rfilename", "") for s in siblings if s.get("rfilename", "").endswith(supported_exts)]
    if not files:
        return requested_filename
    target_stem = requested_filename.replace(" ", "").replace("_", "").lower()
    exact_match = None
    best_match = None
    for fname in files:
        stem = Path(fname).stem.replace(" ", "").replace("_", "").lower()
        if stem == target_stem:
            exact_match = fname
            break
        if target_stem in stem and best_match is None:
            best_match = fname
    if exact_match:
        return exact_match
    if best_match:
        return best_match
    for ext in supported_exts:
        fallback = f"{repo.rsplit('/', 1)[-1]}-{requested_filename}{ext}"
        for fname in files:
            if fname == fallback:
                return fname
    return files[0]


def huggingface_blob_url(repo, filename):
    encoded_parts = [part for part in filename.split("/") if part]
    return f"{HUGGING_FACE_BASE.rstrip('/')}/{repo}/resolve/main/" + "/".join(encoded_parts)


def hash_file(path):
    hasher = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            hasher.update(chunk)
    return f"sha256:{hasher.hexdigest()}"


def write_json_blob(payload):
    encoded = json.dumps(payload, indent=2, sort_keys=True).encode("utf-8")
    digest = f"sha256:{hashlib.sha256(encoded).hexdigest()}"
    blob_path = blob_path_for_digest(digest)
    blob_path.parent.mkdir(parents=True, exist_ok=True)
    if not blob_path.exists():
        blob_path.write_bytes(encoded)
    return digest, len(encoded)


def write_text_blob(text):
    encoded = text.encode("utf-8")
    digest = f"sha256:{hashlib.sha256(encoded).hexdigest()}"
    blob_path = blob_path_for_digest(digest)
    blob_path.parent.mkdir(parents=True, exist_ok=True)
    if not blob_path.exists():
        blob_path.write_bytes(encoded)
    return digest, len(encoded)


def infer_local_name_from_huggingface(repo, filename):
    repo_name = sanitize_model_component(repo.rsplit("/", 1)[-1])
    file_name = sanitize_model_component(Path(filename).stem)
    return f"{repo_name}/{file_name}:latest"


def partial_download_path(kind, key):
    key_hash = hashlib.sha256(key.encode("utf-8")).hexdigest()
    partial_dir = Path(MODELS_DIR) / "partials" / kind
    partial_dir.mkdir(parents=True, exist_ok=True)
    return partial_dir / f"{key_hash}.part"


def download_to_partial_file(client, url, headers, label, partial_path):
    current_size = partial_path.stat().st_size if partial_path.exists() else 0
    request_headers = dict(headers)
    if current_size > 0:
        request_headers["Range"] = f"bytes={current_size}-"
        print(f"Resuming {label} from {current_size // 1024 // 1024} MB...")

    with client.stream("GET", url, headers=request_headers) as response:
        if response.status_code == 416:
            print(f"{label} already complete according to server.")
            return partial_path

        mode = "ab" if response.status_code == 206 else "wb"
        if response.status_code == 200 and current_size > 0:
            print("Server does not support resume. Restarting download...")
            current_size = 0
        response.raise_for_status()

        total = int(response.headers.get("Content-Length", 0)) + current_size
        if tqdm:
            with (
                open(partial_path, mode) as handle,
                tqdm(
                    total=total if total > 0 else None,
                    initial=current_size,
                    unit_divisor=1024,
                    unit="B",
                    unit_scale=True,
                    desc=label,
                ) as bar,
            ):
                for chunk in response.iter_bytes():
                    if _should_stop():
                        print(f"\nDownload interrupted: {label} ({partial_path.stat().st_size} bytes)")
                        return None
                    handle.write(chunk)
                    bar.update(len(chunk))
        else:
            downloaded = current_size
            with open(partial_path, mode) as handle:
                for chunk in response.iter_bytes():
                    if _should_stop():
                        print(f"\nDownload interrupted: {label} ({partial_path.stat().st_size} bytes)")
                        return None
                    handle.write(chunk)
                    downloaded += len(chunk)
                    if total > 0:
                        sys.stdout.write(f"\rProgress {label}: {downloaded / total * 100:.1f}%")
                        sys.stdout.flush()
            if total > 0:
                print()

    return partial_path


def _manifest_and_register(local_name, manifest_path, digest, blob_path, config, register, repo, filename):
    """Write the Ollama manifest for a GGUF blob already in the store, then (unless ``register`` is
    false) the router link, the models.ini section and the profile. Shared by every GGUF import."""
    config_digest, config_size = write_json_blob(config)
    blob_size = blob_path.stat().st_size
    template_digest, template_size = write_text_blob("{{ .Prompt }}")
    params_digest, params_size = write_text_blob("{}")
    manifest = {
        "schemaVersion": 2,
        "mediaType": MANIFEST_MEDIA_TYPE,
        "config": {
            "mediaType": CONFIG_MEDIA_TYPE,
            "digest": config_digest,
            "size": config_size,
        },
        "layers": [
            {
                "mediaType": MODEL_LAYER_MEDIA_TYPE,
                "digest": digest,
                "size": blob_size,
            },
            {
                "mediaType": "application/vnd.ollama.image.template",
                "digest": template_digest,
                "size": template_size,
            },
            {
                "mediaType": "application/vnd.ollama.image.params",
                "digest": params_digest,
                "size": params_size,
            },
        ],
    }
    write_manifest_atomic(manifest_path, manifest)
    if not register:
        # Blob + manifest only. The router link, models.ini section and
        # profile come from a later reindex - inside the container, whose
        # paths the links are relative to - so a running settings scan
        # (which owns models.ini) is never raced.
        print(f"\nDownloaded {normalize_model_name(local_name)} (not registered; run a reindex to register it)")
        return 0
    router_path = ensure_router_symlink(local_name, manifest)
    update_models_ini()
    create_model_profile(router_path, manifest=manifest, repo=repo, filename=filename)
    print(f"Registered router model: {router_path.name}")
    print(f"\nSuccessfully imported {normalize_model_name(local_name)}")
    return 0



def import_huggingface_gguf(model_name, local_name=None, insecure=False, no_resume=False, register=True):
    if insecure:
        raise RuntimeError("--insecure is only supported for Ollama registry pulls.")

    repo, filename = parse_huggingface_ref(model_name)
    filename = resolve_huggingface_filename(repo, filename)
    local_name = local_name or infer_local_name_from_huggingface(repo, filename)
    manifest_path = manifest_path_for_local_name(local_name)
    url = huggingface_blob_url(repo, filename)
    headers = huggingface_headers()
    partial_path = partial_download_path("huggingface", f"{repo}:{filename}")

    print(f"Importing Hugging Face GGUF: {repo}/{filename}")
    print(f"Local Ollama model name: {normalize_model_name(local_name)}")
    if no_resume and partial_path.exists():
        print("Ignoring partial download and starting fresh.")
        partial_path.unlink()
    client = httpx.Client(
        timeout=httpx.Timeout(300.0, connect=30.0, read=300.0),
        follow_redirects=True,
    )

    try:
        download_with_progress(client, url, headers, f"Importing {Path(filename).name}", partial_path)
        if _should_stop():
            print(f"\nInterrupted: {local_name} ({partial_path.stat().st_size} bytes downloaded).")
            return 1
        digest = hash_file(partial_path)
        blob_path = blob_path_for_digest(digest)
        blob_path.parent.mkdir(parents=True, exist_ok=True)
        if blob_path.exists():
            existing_size = blob_path.stat().st_size
            incoming_size = partial_path.stat().st_size
            if existing_size != incoming_size:
                raise RuntimeError(
                    f"Blob digest collision with mismatched size at {blob_path} ({existing_size} != {incoming_size})."
                )
            partial_path.unlink(missing_ok=True)
        else:
            os.replace(partial_path, blob_path)

        def is_stable_diffusion_model(repo_name: str, file_name: str) -> bool:
            name_lower = f"{repo_name}/{file_name}".lower()
            sd_keywords = [
                "stable-diffusion",
                "sdxl",
                "sd1.",
                "sd2.",
                "sd3",
                "flux",
                "pony",
                "photoreal",
                "sd-",
                "illustrious",
                "safetensors",
                "qwen-image",
                "qwen_image",
            ]
            return any(kw in name_lower for kw in sd_keywords)

        is_sd = is_stable_diffusion_model(repo, filename)
        is_safetensors = filename.endswith(".safetensors")
        config = {
            "model_format": "safetensors" if is_safetensors else "gguf",
            "model_family": "stable-diffusion" if is_sd else "gguf",
            "families": ["stable-diffusion" if is_sd else "gguf"],
            "general.source": "huggingface",
            "general.source_repo": repo,
            "general.source_file": filename,
        }
        return _manifest_and_register(local_name, manifest_path, digest, blob_path, config, register, repo, filename)
    finally:
        client.close()


def pull_ollama_model(model_name, insecure=False, no_resume=False):
    repo, tag, manifest_path = get_model_info(model_name)
    print(f"Resolving model: {repo}:{tag}...")
    client = httpx.Client(timeout=httpx.Timeout(60.0, read=None), follow_redirects=True)

    try:
        response, headers = manifest_response(repo, tag, client, insecure=insecure)
        manifest = response.json()
        # Clear partial blobs when no_resume is requested
        if no_resume:
            for layer in [manifest.get("config", {}), *manifest.get("layers", [])]:
                digest = layer.get("digest")
                if digest:
                    blob_path = blob_path_for_digest(digest)
                    if blob_path.exists():
                        blob_size = blob_path.stat().st_size
                        expected = layer.get("size", 0)
                        if blob_size != expected:
                            blob_path.unlink()
                            print(f"Removed incomplete blob {digest[:12]} ({blob_size} bytes)")
        for layer in [manifest.get("config", {}), *manifest.get("layers", [])]:
            digest = layer.get("digest")
            if not digest:
                continue
            if _should_stop():
                print(
                    f"\nInterrupted: {model_name} (downloaded {sum(layer.get('size', 0) for layer in manifest.get('layers', []))} bytes)."
                )
                return 1
            download_blob(client, repo, digest, layer.get("size", 0), headers)
            if _should_stop():
                print(
                    f"\nInterrupted: {model_name} (downloaded {sum(layer.get('size', 0) for layer in manifest.get('layers', []))} bytes)."
                )
                return 1
        write_manifest_atomic(manifest_path, manifest)
        router_path = ensure_router_symlink(model_name, manifest)
        update_models_ini()
        create_model_profile(router_path, manifest=manifest)
        print(f"Registered router model: {router_path.name}")
        print(f"\nSuccessfully pulled {normalize_model_name(model_name)}")
        return 0
    finally:
        client.close()


def companion_replace_is_safe(existing: Path, incoming: Path) -> bool:
    """Replacing a companion is only safe when it is the same file (a re-pull);
    a different size means a different file that another model may use."""
    try:
        return existing.stat().st_size == incoming.stat().st_size
    except OSError:
        return False


def pull_companion(model_name, no_resume=False, local_name=None):
    try:
        repo, filename = parse_huggingface_ref(model_name)
    except ValueError as exc:
        print(f"Error parsing Hugging Face ref: {exc}")
        return 1
    filename = resolve_huggingface_filename(repo, filename)
    url = huggingface_blob_url(repo, filename)
    headers = huggingface_headers()

    # Companions always go into .alpaca-router/companions/ so the reindexer
    # can discover them relative to the router directory, and so the container
    # can access them at /router-models/companions/ without needing /models/.
    router_dir = Path(ROUTER_MODELS_DIR)
    companions_dir = router_dir / "companions"
    try:
        companions_dir.mkdir(parents=True, exist_ok=True)
    except Exception as e:
        print(f"Error creating companions directory: {e}")
        return 1

    # Keep companions flat in companions/ even when the HF path has subdirs
    # (e.g. vae/foo.safetensors) so discovery globs keep working. --name picks
    # the filename: generic upstream names (mmproj-F16.gguf) collide across
    # models, and companions are shared by every model that names them.
    output_path = companions_dir / Path(local_name or filename).name

    print(f"Downloading companion file: {repo}/{filename}")
    print(f"Destination: {output_path}")

    partial_path = partial_download_path("companion", f"{repo}:{filename}")
    if no_resume and partial_path.exists():
        with contextlib.suppress(Exception):
            partial_path.unlink()

    client = httpx.Client(
        timeout=httpx.Timeout(300.0, connect=30.0, read=300.0),
        follow_redirects=True,
    )
    try:
        download_with_progress(client, url, headers, f"Companion {filename}", partial_path)
        if _should_stop():
            print(f"\nInterrupted: companion download ({partial_path.stat().st_size} bytes downloaded).")
            return 1

        # Move partial file to final companion location. A same-named file of a
        # different size is another model's companion (every vision repo ships
        # an "mmproj-F16.gguf"); replacing it would silently break that model.
        if output_path.exists():
            if not companion_replace_is_safe(output_path, partial_path):
                print(
                    f"Error: {output_path.name} already exists with a different size and may belong to "
                    "another model. Re-run with --name <distinct-filename>."
                )
                return 1
            with contextlib.suppress(Exception):
                output_path.unlink()
        try:
            os.replace(partial_path, output_path)
        except OSError:
            # Cross-device (partials live on /models, companions on
            # /router-models - different mounts inside the container).
            import shutil

            shutil.copy2(partial_path, output_path)
            with contextlib.suppress(Exception):
                partial_path.unlink()
        except Exception as e:
            print(f"Error moving companion file: {e}")
            return 1

        with contextlib.suppress(Exception):
            os.chmod(output_path, 0o666)
        print(f"Successfully downloaded companion file: {output_path.name}")

        # If this looks like a VL/LLM GGUF (not a projector/VAE), create a router
        # symlink and profile.json so the reindexer wires up mmproj automatically.
        fn_lower = filename.lower()
        is_vl_model = (
            fn_lower.endswith(".gguf")
            and "mmproj" not in fn_lower
            and "projector" not in fn_lower
            and "vae" not in fn_lower
            and "clip" not in fn_lower
        )
        if is_vl_model:
            # Derive a clean router alias: keep only alphanumeric, dots, dashes
            stem = Path(filename).stem
            alias = re.sub(r"[^A-Za-z0-9._-]", "-", stem).lower()
            # Collapse duplicate dashes and convert single dashes to double (router convention)
            alias = re.sub(r"-+", "--", alias).strip("-")
            symlink_path = router_dir / f"{alias}.gguf"
            if not symlink_path.exists():
                try:
                    symlink_path.symlink_to(f"companions/{filename}")
                    with contextlib.suppress(Exception):
                        os.chmod(symlink_path, 0o666)
                    print(f"Created router symlink: {symlink_path.name} -> companions/{filename}")
                except Exception as e:
                    print(f"Warning: could not create router symlink: {e}")

            # Find the mmproj file in companions if one exists
            mmproj_candidates = sorted(companions_dir.glob("*mmproj*.gguf")) + sorted(
                companions_dir.glob("*projector*.gguf")
            )
            mmproj_rel = None
            if mmproj_candidates:
                mmproj_rel = f"/router-models/companions/{mmproj_candidates[0].name}"

            profile_path = router_dir / f"{alias}.profile.json"
            if not profile_path.exists():
                profile: dict = {
                    "ctx-size": "8192",
                    "n-gpu-layers": "99",
                    "kv-unified": "false",
                    "flash-attn": "on",
                    "cache-type-k": "f16",
                    "cache-type-v": "f16",
                    "spec-type": "none",
                    "spec-draft-n-max": "0",
                }
                if mmproj_rel:
                    profile["mmproj"] = mmproj_rel
                try:
                    profile_path.write_text(json.dumps(profile, indent=2) + "\n")
                    with contextlib.suppress(Exception):
                        os.chmod(profile_path, 0o666)
                    print(f"Created VL model profile: {profile_path.name}")
                except Exception as e:
                    print(f"Warning: could not write profile: {e}")

        return 0
    except Exception as e:
        print(f"Error downloading companion file: {e}")
        return 1
    finally:
        client.close()


def import_local_gguf(path, local_name, register=True, keep_source=False):
    """Import a GGUF file that is already on this machine into the store under ``local_name``.

    The file is hashed and moved into the blob store (``keep_source`` copies it instead), so it
    must be on the same filesystem as the models directory for a move to cost no extra space.
    The manifest, router link, models.ini section and profile are written exactly as a pull's.
    """
    src = Path(path)
    if not src.is_file() or src.suffix != ".gguf":
        raise RuntimeError(f"{src} is not a .gguf file")
    with open(src, "rb") as f:
        if f.read(4) != b"GGUF":
            raise RuntimeError(f"{src} does not start with the GGUF magic")
    manifest_path = manifest_path_for_local_name(local_name)
    print(f"Importing local GGUF: {src}")
    print(f"Local Ollama model name: {normalize_model_name(local_name)}")
    digest = hash_file(src)
    blob_path = blob_path_for_digest(digest)
    blob_path.parent.mkdir(parents=True, exist_ok=True)
    if blob_path.exists():
        if blob_path.stat().st_size != src.stat().st_size:
            raise RuntimeError(f"Blob digest collision with mismatched size at {blob_path}.")
        if not keep_source:
            src.unlink()
    elif keep_source:
        import shutil

        shutil.copy2(src, blob_path)
    else:
        os.replace(src, blob_path)
    config = {
        "model_format": "gguf",
        "model_family": "gguf",
        "families": ["gguf"],
        "general.source": "local",
        "general.source_file": src.name,
    }
    return _manifest_and_register(local_name, manifest_path, digest, blob_path, config, register, "local", src.name)


def pull_model(
    model_name, source="auto", local_name=None, insecure=False, no_resume=False, companion=False, register=True
):
    global _CURRENT_MODEL
    _CURRENT_MODEL = model_name
    # Defensive: clear any stale stop marker left by a previous cancel so this
    # pull is not immediately aborted (AGENTS.md stop-marker gotcha).
    try:
        _clear_stop_marker(model_name)
        if companion:
            return pull_companion(model_name, no_resume=no_resume, local_name=local_name)

        resolved_source = choose_source(model_name, source)
        if resolved_source == "huggingface":
            result = import_huggingface_gguf(
                model_name, local_name=local_name, insecure=insecure, no_resume=no_resume, register=register
            )
        else:
            if not register:
                raise RuntimeError("--download-only is supported for Hugging Face GGUF imports only.")
            result = pull_ollama_model(model_name, insecure=insecure, no_resume=no_resume)
        if result == 0 and register:
            reindex_models()
        return result
    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code if exc.response is not None else "unknown"
        print(f"Error: request failed ({status})")
        return 1
    except httpx.ReadTimeout:
        print("\nTimeout reached while pulling. Please run the command again to resume.")
        return 1
    except Exception as exc:
        print(f"\nError pulling model: {exc}")
        return 1
    finally:
        _CURRENT_MODEL = ""
        # Clean up the stop marker on completion/cancel/failure so it cannot
        # block a future pull of the same model.
        _clear_stop_marker(model_name)


def blob_referenced_elsewhere(digest, current_manifest_path):
    manifest_root = Path(MODELS_DIR) / "manifests" / "registry.ollama.ai"
    if not manifest_root.exists():
        return False

    for path in manifest_root.rglob("*"):
        if not path.is_file() or path == current_manifest_path or "sha256" in path.name:
            continue
        try:
            manifest = load_manifest(path)
        except (OSError, json.JSONDecodeError):
            continue
        if digest in set(model_blobs(manifest)):
            return True
    return False


def reindex_models():
    count = 0
    indexed_stems = set()
    for model_name, _manifest_path, manifest in iter_local_models():
        if not model_eligible_for_engine(model_name):
            continue
        router_path = ensure_router_symlink(model_name, manifest)
        indexed_stems.add(router_path.stem)
        print(f"Indexed {normalize_model_name(model_name)} -> {router_path.name}")
        count += 1

    # Models stored as companions have no Ollama manifest, so the loop above can
    # never see them; their router link is the only record. Index a link that
    # resolves from here (a shared companion, or a blob link) so moving such a
    # model to the vision engine gets a real [section] instead of an empty ini.
    link_only = 0
    router_dir = engine_router_dir()
    if router_dir.exists():
        for entry in sorted(router_dir.iterdir()):
            if entry.suffix != ".gguf" or entry.stem in indexed_stems:
                continue
            split_parts = _split_gguf_parts(entry.stem)
            if split_parts is not None and split_parts[1] > 1:
                continue
            alias = entry.stem
            if "projector" in alias.lower() or "mmproj" in alias.lower():
                continue
            declared_engine = declared_engine_for_stem(alias)
            if declared_engine is not None and declared_engine != get_engine():
                continue
            if _resolve_router_link(entry) is None:
                continue
            indexed_stems.add(alias)
            print(f"Indexed {alias} (existing router link)")
            link_only += 1

    total = count + link_only
    if total == 0:
        print("No complete local models found to index.")
        return 0
    update_models_ini()
    print(f"Indexed {total} model(s) for llama-server router discovery.")
    return 0


def migrate_model_engine(model_name, target_engine=ENGINE_VISION):
    """Move one model's router link, profile and ini section to another engine.

    Idempotent: a model already on the target engine is only reindexed. Companion
    files (mmproj / VL GGUFs under ``companions/``) are deliberately never moved,
    renamed or deleted - sd-server shares them with the main engine.

    The move is transactional: the target engine is staged and validated first
    (its link resolves from here and reindex writes the section), and only then
    is the source engine emptied. Any failure restores the original files and
    exits non-zero, so the model is never left unusable on both engines.
    """
    if target_engine not in SUPPORTED_ENGINES:
        print(f"Error: unknown engine {target_engine}.", file=sys.stderr)
        return 1
    filename = router_filename_for_model_name(model_name)
    stem = Path(filename).stem
    source_engine = declared_engine_for_stem(stem) or ENGINE_MAIN
    source_dir = engine_router_dir(source_engine)
    target_dir = engine_router_dir(target_engine)
    target_dir.mkdir(parents=True, exist_ok=True)
    source_link = source_dir / filename
    target_link = target_dir / filename
    source_profile = engine_profile_path(source_link)
    target_profile = engine_profile_path(target_link)

    if source_engine == target_engine:
        print(f"{normalize_model_name(model_name)} is already on the {target_engine} engine.")
        previous = _ENGINE
        try:
            set_engine(target_engine)
            reindex_models()
        finally:
            set_engine(previous)
        return 0

    # Preserve the GGUF overlay, changing only the engine marker; preset keys
    # stay exactly as the owner set them (update_models_ini forces CPU settings
    # for the vision engine when it writes the target section).
    profile = {}
    for path in (source_profile, target_profile):
        try:
            with open(path, encoding="utf-8") as f:
                profile.update(json.load(f))
        except Exception:
            pass
    if target_engine == ENGINE_MAIN:
        profile.pop("engine", None)
    else:
        profile["engine"] = target_engine

    # A companion-backed model keeps its GGUF under the main router's shared
    # companions/ dir. Rewrite the link so the target engine can follow it: a
    # main link stays relative to its own router dir, another engine points at
    # the container path the profiles already use (/router-models/companions/).
    source_present = source_link.exists() or source_link.is_symlink()
    resolved = _resolve_router_link(source_link) if source_present else None
    companions_dir = Path(engine_router_dir(ENGINE_MAIN)) / "companions"
    companion_file = None
    if resolved is not None:
        try:
            if resolved.resolve().is_relative_to(companions_dir.resolve()):
                companion_file = resolved.name
        except (OSError, ValueError):
            companion_file = None
    if companion_file and target_engine == ENGINE_PRISM:
        print(
            f"Error: {normalize_model_name(model_name)} is stored under companions/, which the "
            f"{ENGINE_PRISM} engine has no mount for. Migrate to {ENGINE_VISION} instead.",
            file=sys.stderr,
        )
        return 1
    container_companion = (
        f"{engine_container_dir(ENGINE_MAIN)}/companions/{companion_file}" if companion_file else None
    )

    if target_link.exists() and not target_link.is_symlink():
        print(f"Error: refusing to overwrite {target_link}: it is not a symlink.", file=sys.stderr)
        return 1

    def _snapshot_link(path):
        if path.is_symlink():
            return os.readlink(path)
        if path.exists():
            return True
        return None

    stash = {
        "target_link": _snapshot_link(target_link),
        "target_profile": target_profile.read_bytes() if target_profile.exists() else None,
        "source_link": _snapshot_link(source_link),
        "source_profile": source_profile.read_bytes() if source_profile.exists() else None,
        "target_touched": False,
        "source_touched": False,
    }

    def rollback():
        # Restore the pre-migration files; the source reindex afterwards rebuilds
        # the source ini from them so no stale section survives.
        if stash["target_touched"]:
            if target_link.is_symlink() or target_link.exists():
                target_link.unlink()
            snap = stash["target_link"]
            if isinstance(snap, str):
                os.symlink(snap, target_link)
        if stash["target_profile"] is not None:
            target_profile.write_bytes(stash["target_profile"])
        elif target_profile.exists():
            target_profile.unlink()
        if stash["source_touched"]:
            snap = stash["source_link"]
            if isinstance(snap, str):
                os.symlink(snap, source_link)
            if stash["source_profile"] is not None:
                source_profile.write_bytes(stash["source_profile"])
        try:
            set_engine(source_engine)
            reindex_models()
        except Exception:
            pass

    previous = _ENGINE
    try:
        if source_present:
            if companion_file:
                link_target = (
                    f"companions/{companion_file}" if target_engine == ENGINE_MAIN else container_companion
                )
            else:
                link_target = os.readlink(source_link) if source_link.is_symlink() else str(source_link.resolve())
            if target_link.is_symlink() and os.readlink(target_link) == link_target:
                pass
            else:
                if target_link.is_symlink() or target_link.exists():
                    target_link.unlink()
                os.symlink(link_target, target_link)
                stash["target_touched"] = True

        try:
            with open(target_profile, "w", encoding="utf-8") as f:
                json.dump(profile, f, indent=2)
                f.write("\n")
        except Exception as exc:
            raise RuntimeError(f"could not write {target_profile}: {exc}") from exc

        # Validate the target engine BEFORE removing anything from the source:
        # reindex writes the ini, and a missing section (or a link that does not
        # resolve from here) means the target llama-server could not use it.
        set_engine(target_engine)
        reindex_models()
        section = f"[{stem}]"
        ini_path = engine_ini_path()
        ini_text = ini_path.read_text(encoding="utf-8") if ini_path.exists() else ""
        if not any(line.strip() == section for line in ini_text.splitlines()):
            raise RuntimeError(f"{ini_path} has no {section} section")
        if _resolve_router_link(target_link) is None:
            raise RuntimeError(f"{target_link} does not resolve from here")

        # Commit: only now remove the model from the source engine.
        if source_present:
            source_link.unlink()
        if source_profile.exists() and source_profile != target_profile:
            source_profile.unlink()
        set_engine(source_engine)
        reindex_models()
    except Exception as exc:
        rollback()
        print(
            f"Error: migrating {normalize_model_name(model_name)} to the {target_engine} engine failed: "
            f"{exc}. The original router state was restored; nothing was moved.",
            file=sys.stderr,
        )
        return 1
    finally:
        set_engine(previous)
    print(
        f"Migrated {normalize_model_name(model_name)} from {source_engine} to {target_engine}. "
        "Companion files were left in place."
    )
    return 0


def remove_model(model_name):
    _repo, _tag, manifest_path = get_model_info(model_name)
    if not manifest_path.exists():
        print(f"Error: Model {normalize_model_name(model_name)} not found locally.")
        return 1

    try:
        manifest = load_manifest(manifest_path)
    except (OSError, json.JSONDecodeError) as exc:
        print(f"Error: Could not read manifest {manifest_path}: {exc}")
        return 1

    print(f"Removing model {normalize_model_name(model_name)}...")
    manifest_path.unlink()
    print(f"Deleted manifest: {manifest_path}")

    router_path = router_model_path_for_name(model_name)
    if router_path.exists() or router_path.is_symlink():
        router_path.unlink()
        print(f"Deleted router index: {router_path}")
        # Remove any companion profile overlays for this model so they don't
        # linger as stale profiles in the dashboard after the model is gone.
        for prof_ext in (".profile.json", ".gguf.profile.json", ".safetensors.profile.json"):
            prof_path = router_path.with_name(router_path.stem + prof_ext)
            if prof_path.exists():
                prof_path.unlink()
                print(f"Deleted router profile: {prof_path}")

    # Always regenerate models.ini from the current router dir so a deleted
    # model's section cannot linger as a stale entry (whether or not its
    # symlink was still present).
    update_models_ini()

    for digest in model_blobs(manifest):
        blob_path = blob_path_for_digest(digest)
        if not blob_path.exists():
            continue
        if blob_referenced_elsewhere(digest, manifest_path):
            print(f"Keeping shared blob: {digest[:12]}")
            continue
        try:
            blob_path.unlink()
            print(f"Deleted blob: {digest[:12]}")
        except OSError as exc:
            print(f"Could not delete blob {digest[:12]}: {exc}")

    print(f"Successfully removed {normalize_model_name(model_name)}")
    return 0


def remove_model_benchmarks(model_name):
    """Delete per-model benchmark result files for a removed model (general + SharedLLM)."""
    normalized = normalize_model_name(model_name)
    sanitized = re.sub(r"[/:.]", "_", normalized)
    removed = []
    for suite_dir, prefix in (
        (Path("data/llm_benchmarks/models"), "general"),
        (Path("data/shared_llm_benchmarks/models"), "shared"),
    ):
        file_path = suite_dir / f"{prefix}_{sanitized}.json"
        if file_path.exists():
            file_path.unlink()
            removed.append(str(file_path))
            print(f"Deleted benchmark results: {file_path}")
    return removed


def _add_engine_argument(parser):
    parser.add_argument(
        "--engine",
        choices=SUPPORTED_ENGINES,
        default=ENGINE_MAIN,
        help="llama.cpp engine whose router dir, models.ini and profiles to write (default: main).",
    )


def build_parser():
    parser = argparse.ArgumentParser(description="Pull, reindex, or remove models in Ollama storage format.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    pull_parser = subparsers.add_parser("pull", help="Download a model into the local Ollama store.")
    pull_parser.add_argument(
        "model",
        help=(
            "Ollama model name, or a Hugging Face GGUF reference such as "
            "hf://repo/file.gguf, repo:file.gguf, or a huggingface.co resolve URL."
        ),
    )
    pull_parser.add_argument(
        "--source",
        choices=("auto", "ollama", "huggingface"),
        default="auto",
        help="Choose the upstream source. Defaults to auto-detect.",
    )
    pull_parser.add_argument(
        "--name",
        help=(
            "Local Ollama model name to create for Hugging Face imports, for example qwen3:35b-q4; "
            "with --companion, the filename to save it as (e.g. mmproj-gemma-4-26B-F16.gguf)."
        ),
    )
    pull_parser.add_argument(
        "--insecure",
        action="store_true",
        help="Allow HTTP access to the configured Ollama registry endpoint.",
    )
    pull_parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Ignore any partial downloads and start from scratch.",
    )
    pull_parser.add_argument(
        "--companion",
        action="store_true",
        help="Download as a companion file (VAE, CLIP, etc.) and save to companion directory.",
    )
    pull_parser.add_argument(
        "--download-only",
        action="store_true",
        help=(
            "Hugging Face GGUF: store the blob and manifest but do not register it (no router link, "
            "no models.ini change). Use while a settings scan runs; reindex in the container afterwards."
        ),
    )
    _add_engine_argument(pull_parser)

    migrate_parser = subparsers.add_parser(
        "migrate",
        help="Move a model's router link, section and profile to another engine (companions stay put).",
    )
    migrate_parser.add_argument("model", help="Local model name, for example qwen2.5-vl:7b.")
    migrate_parser.add_argument(
        "--to",
        choices=SUPPORTED_ENGINES,
        default=ENGINE_VISION,
        help="Target engine (default: vision).",
    )

    remove_parser = subparsers.add_parser("remove", help="Remove a local model manifest and unshared blobs.")
    remove_parser.add_argument("model", help="Local model name, for example tinyllama or qwen3:35b-q4.")
    remove_parser.add_argument(
        "--remove-benchmarks",
        action="store_true",
        help="Also delete the model's saved benchmark result files (general and SharedLLM per-model files).",
    )

    import_parser = subparsers.add_parser("import", help="Import a GGUF file already on this machine.")
    import_parser.add_argument("path", help="Path to the .gguf file (same filesystem as the models directory).")
    import_parser.add_argument("--name", required=True, help="Local model name, for example my-model:mix.")
    import_parser.add_argument("--keep-source", action="store_true", help="Copy instead of moving the file.")
    import_parser.add_argument("--download-only", action="store_true",
                               help="Store blob + manifest only; register later with a reindex.")
    _add_engine_argument(import_parser)
    reindex_parser = subparsers.add_parser(
        "reindex",
        help="Create or refresh llama-server router symlinks for all complete local models.",
    )
    _add_engine_argument(reindex_parser)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    # The engine decides every router/ini/profile path below, so select it
    # before dispatch touches any of them. Commands without --engine mean main.
    set_engine(getattr(args, "engine", ENGINE_MAIN))
    if args.command == "pull":
        if args.companion and get_engine() != ENGINE_MAIN:
            print("Error: --companion is main-only (companion files are shared with sd-server).", file=sys.stderr)
            return 1
        return pull_model(
            args.model,
            source=args.source,
            local_name=args.name,
            insecure=args.insecure,
            no_resume=args.no_resume,
            companion=args.companion,
            register=not args.download_only,
        )
    if args.command == "import":
        return import_local_gguf(args.path, args.name, register=not args.download_only, keep_source=args.keep_source)
    if args.command == "reindex":
        return reindex_models()
    if args.command == "migrate":
        return migrate_model_engine(args.model, args.to)
    if args.command == "remove":
        result = remove_model(args.model)
        if args.remove_benchmarks:
            remove_model_benchmarks(args.model)
        return result
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
