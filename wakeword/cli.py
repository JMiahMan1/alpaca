"""Command line entry point: one command per pipeline step.

Run ``python -m wakeword --help`` for the list. Every command takes
``--data-dir`` (or ``WAKEWORD_DATA_DIR``) so the training box keeps children's
audio outside the checkout.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from wakeword.child_shift import shift_directory
from wakeword.config import (
    ENV_FAMILY_TOKEN,
    data_root,
    ensure_layout,
    features_dir,
    models_dir,
    negatives_dir,
    positives_dir,
    shifted_dir,
)
from wakeword.evaluate import evaluate, format_table, write_report
from wakeword.family import import_family_clips
from wakeword.features import feature_recipe, run_feature_generation, write_recipe
from wakeword.negatives import NEAR_PHRASES, download_negative_features
from wakeword.package import package_model
from wakeword.proxy import COMPOSE_STEP, home_model_status, pause_home_model, resume_home_model
from wakeword.train import (
    DEFAULT_CHECKPOINT_STEPS,
    DEFAULT_NEGATIVE_WEIGHT,
    DEFAULT_QUIET_WINDOW,
    DEFAULT_TRAIN_STEPS,
    QuietWindow,
    build_training_config,
    default_paths,
    ensure_quiet_or_raise,
    read_gpu_memory,
    run_training,
    write_training_config,
)
from wakeword.tts import (
    DEFAULT_BLENDS,
    KOKORO_VOICES,
    SPEEDS,
    TEXTS,
    TTSClient,
    all_blend_pairs,
    generate_positives,
    plan_variants,
)
from wakeword.upstream import MICROWAKEWORD_COMMIT, ensure_microwakeword


def _csv(value: str | None) -> list[str] | None:
    if not value:
        return None
    return [part.strip() for part in value.split(",") if part.strip()]


def _speeds(value: str | None) -> list[float] | None:
    parts = _csv(value)
    return [float(part) for part in parts] if parts else None


def _root(args: argparse.Namespace) -> Path:
    root = data_root(args.data_dir)
    ensure_layout(root)
    return root


def _print(value) -> None:
    print(json.dumps(value, indent=2, sort_keys=True))


def _add_tts_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--audio-url", default=None, help="audio-server base URL (env AUDIO_SERVER_URL)")
    parser.add_argument("--texts", default=None, help="comma separated phrasings (default: plan list)")
    parser.add_argument("--speeds", default=None, help="comma separated speeds 0.8..1.3")
    parser.add_argument("--voices", default=None, help="comma separated Kokoro voices (default: all)")
    parser.add_argument("--blends", default=None, help="comma separated voice pairs, or 'all'/'none'")
    parser.add_argument("--piper-voices", default=None, help="comma separated installed Piper names")
    parser.add_argument("--min-interval", type=float, default=0.25, help="seconds between TTS requests")
    parser.add_argument("--limit", type=int, default=None, help="stop after this many new clips")
    parser.add_argument("--force", action="store_true", help="regenerate clips that already exist")
    parser.add_argument("--dry-run", action="store_true", help="print the plan; no network calls")


def _tts_variants(args: argparse.Namespace):
    voices = _csv(args.voices) or list(KOKORO_VOICES)
    if args.blends == "all":
        blends = all_blend_pairs(voices)
    elif args.blends in (None, "none"):
        blends = [] if args.blends == "none" else list(DEFAULT_BLENDS)
    else:
        blends = _csv(args.blends) or []
    return plan_variants(
        voices=voices,
        texts=_csv(args.texts) or list(TEXTS),
        speeds=_speeds(args.speeds) or list(SPEEDS),
        blends=blends,
        piper_voices=_csv(args.piper_voices) or (),
    )


def cmd_positives(args: argparse.Namespace) -> int:
    root = _root(args)
    variants = _tts_variants(args)
    summary = generate_positives(
        positives_dir(root),
        variants,
        TTSClient(args.audio_url),
        min_interval=args.min_interval,
        limit=args.limit,
        force=args.force,
        dry_run=args.dry_run,
    )
    _print(summary)
    return 0 if not summary.get("failed") else 1


def cmd_shift(args: argparse.Namespace) -> int:
    root = _root(args)
    result = shift_directory(
        args.input or positives_dir(root),
        args.output or shifted_dir(root),
        fraction=args.fraction,
        seed=args.seed,
        force=args.force,
        dry_run=args.dry_run,
    )
    _print(result)
    return 0


def cmd_import_family(args: argparse.Namespace) -> int:
    root = _root(args)
    report = import_family_clips(
        args.source,
        root,
        eval_fraction=args.eval_fraction,
        eval_only=_csv(args.eval_only) or (),
        token=os.getenv(args.token_env or ENV_FAMILY_TOKEN) if (args.token_env or ENV_FAMILY_TOKEN) else None,
        force=args.force,
    )
    _print({key: report[key] for key in ("counts", "people", "eval_only", "already_imported") if key in report})
    return 0


def cmd_negatives(args: argparse.Namespace) -> int:
    root = _root(args)
    result: dict[str, object] = {}
    if args.download:
        result["download"] = download_negative_features(
            negatives_dir(root), dry_run=args.dry_run
        )
    if args.near or not args.download:
        variants = plan_variants(
            voices=_csv(args.voices) or list(KOKORO_VOICES),
            texts=tuple(_csv(args.near_phrases) or NEAR_PHRASES),
            speeds=_speeds(args.speeds) or list(SPEEDS),
            blends=[],
            piper_voices=_csv(args.piper_voices) or (),
        )
        result["near_phrases"] = generate_positives(
            negatives_dir(root) / "near_phrases",
            variants,
            TTSClient(args.audio_url),
            min_interval=args.min_interval,
            limit=args.limit,
            force=args.force,
            dry_run=args.dry_run,
            manifest_name="near_phrases.jsonl",
        )
    _print(result)
    failed = bool(result.get("near_phrases", {}).get("failed")) if isinstance(result.get("near_phrases"), dict) else False
    return 0 if not failed else 1


def _materialise_samples(root: Path) -> Path:
    """A single folder of positives + shifted clips for the recipe's Clips()."""
    target = features_dir(root) / "samples"
    target.mkdir(parents=True, exist_ok=True)
    for existing in target.iterdir():
        if existing.is_symlink() or existing.is_file():
            existing.unlink()
    for folder in (positives_dir(root), shifted_dir(root)):
        if not folder.is_dir():
            continue
        for wav in sorted(folder.glob("*.wav")):
            link = target / wav.name
            if link.exists():
                continue
            try:
                link.symlink_to(wav.resolve())
            except OSError:
                link.write_bytes(wav.read_bytes())
    return target


def cmd_features(args: argparse.Namespace) -> int:
    root = _root(args)
    samples = _materialise_samples(root)
    recipe = feature_recipe(
        samples,
        negatives_dir(root),
        _csv(args.impulse_paths) or [str(root / "ambient" / "rirs")],
        _csv(args.background_paths) or [str(root / "ambient" / "noise")],
        _csv(args.tv_speech_paths) or [str(negatives_dir(root) / "tv")],
    )
    recipe["output_dir"] = str(root / "generated_augmented_features")
    path = write_recipe(features_dir(root), recipe)
    print(f"wrote feature recipe: {path}")
    print(f"samples: {len(list(samples.glob('*.wav')))} linked from positives + shifted")
    if args.run:
        mww = Path(args.microwakeword_dir or (models_dir(root) / "microWakeWord"))
        if not args.dry_run and not (mww / ".git").is_dir():
            ensure_microwakeword(mww)
        code = run_feature_generation(path, mww, dry_run=args.dry_run)
        return code
    if args.dry_run:
        print(f"would run the generated feature script against {args.microwakeword_dir or models_dir(root) / 'microWakeWord'}")
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    root = _root(args)
    paths = default_paths(root)
    config_path = Path(args.config).expanduser() if args.config else paths["config"]
    config = build_training_config(
        train_dir=args.train_dir or paths["train_dir"],
        train_root=root,
        negative_root=paths["negative_root"],
        tv_negative=Path(args.tv_negative).expanduser() if args.tv_negative else paths["tv_negative"],
        steps=args.steps,
        checkpoint_steps=args.checkpoint_steps,
        negative_class_weight=args.negative_weight,
    )
    write_training_config(config_path, config)
    print(f"wrote training config: {config_path}")
    window = QuietWindow.parse(args.window)
    mww = Path(args.microwakeword_dir or (models_dir(root) / "microWakeWord"))
    if not args.dry_run:
        ensure_quiet_or_raise(window, force=args.force)
        if not (mww / ".git").is_dir():
            ensure_microwakeword(mww, commit=args.commit or MICROWAKEWORD_COMMIT)
    free = total = None
    if not args.dry_run and not args.skip_gpu_check:
        free, total = read_gpu_memory()
    plan = run_training(
        mww,
        config_path,
        window,
        force=args.force,
        resume=not args.no_resume,
        dry_run=args.dry_run,
        free_mb=free,
        total_mb=total,
    )
    _print({key: plan[key] for key in ("window", "max_runtime_s", "resume", "exit_code", "home_model") if key in plan})
    return int(plan.get("exit_code", 0) or 0)


def cmd_evaluate(args: argparse.Namespace) -> int:
    root = _root(args)
    scores = json.loads(Path(args.scores).expanduser().read_text(encoding="utf-8"))
    if args.max_fa is not None:
        scores["max_false_accepts_per_hour"] = args.max_fa
    report = evaluate(scores)
    out = Path(args.out).expanduser() if args.out else root / "reports" / "evaluation.json"
    write_report(report, out)
    print(format_table(report["cutoff_table"]))
    selected = report["selected"]
    print(
        f"\nselected cutoff {selected['cutoff']:.4f} window {selected['window']}: "
        f"{selected['false_accepts_per_hour']:.3f} FA/h"
    )
    print(f"verdict: {'SHIP' if report['verdict']['ship'] else 'DO NOT SHIP'}")
    for reason in report["verdict"]["reasons"]:
        print(f"  - {reason}")
    print(f"report: {out}")
    return 0


def cmd_package(args: argparse.Namespace) -> int:
    root = _root(args)
    cutoff = args.cutoff
    window = args.window
    if args.from_report:
        report = json.loads(Path(args.from_report).expanduser().read_text(encoding="utf-8"))
        selected = report.get("selected") or report
        cutoff = float(selected["cutoff"])
        window = int(selected["window"])
    result = package_model(
        args.tflite,
        args.out or (models_dir(root) / "package"),
        model_id=args.model_id,
        cutoff=cutoff,
        window=window,
        author=args.author,
        website=args.website,
        gateway_url=args.gateway_url,
        extra={"config": args.config or "", "training_commit": MICROWAKEWORD_COMMIT},
    )
    _print(result)
    print("\nUpload with:\n" + result["upload_curl"])
    return 0


def cmd_proxy(args: argparse.Namespace) -> int:
    env_path = args.env or ".env"
    if args.proxy_command == "pause":
        result = pause_home_model(env_path, args.state)
        print(f"saved the home model line to {result['state']}: {result['saved']!r}")
        print(f"Restart the proxy with: {COMPOSE_STEP}")
    elif args.proxy_command == "resume":
        result = resume_home_model(env_path, args.state)
        if result["resumed"]:
            print(f"restored the home model line from {result['state']}: {result['restored']!r}")
            print(f"Restart the proxy with: {COMPOSE_STEP}")
        else:
            print(result["message"])
    else:
        result = home_model_status(env_path, args.state)
        _print({key: result[key] for key in ("paused", "env", "state", "current", "saved")})
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m wakeword", description=__doc__)
    parser.add_argument("--data-dir", default=None, help="private data dir (env WAKEWORD_DATA_DIR)")
    sub = parser.add_subparsers(dest="command", required=True)

    positives = sub.add_parser("positives", help="generate TTS positives (resumable)")
    _add_tts_args(positives)
    positives.set_defaults(func=cmd_positives)

    shift = sub.add_parser("shift", help="child pitch/formant shifted copies")
    shift.add_argument("--input", default=None)
    shift.add_argument("--output", default=None)
    shift.add_argument("--fraction", type=float, default=1.0 / 3.0)
    shift.add_argument("--seed", type=int, default=0)
    shift.add_argument("--force", action="store_true")
    shift.add_argument("--dry-run", action="store_true")
    shift.set_defaults(func=cmd_shift)

    family = sub.add_parser("import-family", help="import the gateway's wake-voice tar.gz")
    family.add_argument("--source", required=True, help="tar.gz path or https URL")
    family.add_argument("--token-env", default=ENV_FAMILY_TOKEN, help="env var holding the bearer token")
    family.add_argument("--eval-fraction", type=float, default=0.30)
    family.add_argument("--eval-only", default=None, help="comma separated people held out entirely")
    family.add_argument("--force", action="store_true")
    family.set_defaults(func=cmd_import_family)

    negatives = sub.add_parser("negatives", help="near phrases and Hugging Face features")
    _add_tts_args(negatives)
    negatives.add_argument("--near", action="store_true", help="generate near phrases (default)")
    negatives.add_argument("--download", action="store_true", help="download kahrendt/microwakeword features")
    negatives.add_argument("--near-phrases", default=None, help="comma separated phrases")
    negatives.set_defaults(func=cmd_negatives)

    features = sub.add_parser("features", help="augmentation + feature generation recipe")
    features.add_argument("--impulse-paths", default=None)
    features.add_argument("--background-paths", default=None)
    features.add_argument("--tv-speech-paths", default=None)
    features.add_argument("--run", action="store_true", help="execute the generated script (CPU)")
    features.add_argument("--microwakeword-dir", default=None)
    features.add_argument("--dry-run", action="store_true")
    features.set_defaults(func=cmd_features)

    train = sub.add_parser("train", help="guarded MixedNet training")
    train.add_argument("--window", default=DEFAULT_QUIET_WINDOW, help="local quiet window, HH:MM-HH:MM")
    train.add_argument("--force", action="store_true", help="ignore the quiet window")
    train.add_argument("--steps", type=int, default=DEFAULT_TRAIN_STEPS)
    train.add_argument("--checkpoint-steps", type=int, default=DEFAULT_CHECKPOINT_STEPS)
    train.add_argument("--negative-weight", type=float, default=DEFAULT_NEGATIVE_WEIGHT)
    train.add_argument("--no-resume", action="store_true")
    train.add_argument("--config", default=None)
    train.add_argument("--train-dir", default=None)
    train.add_argument("--tv-negative", default=None)
    train.add_argument("--microwakeword-dir", default=None)
    train.add_argument("--commit", default=None)
    train.add_argument("--skip-gpu-check", action="store_true")
    train.add_argument("--dry-run", action="store_true")
    train.set_defaults(func=cmd_train)

    evaluate_cmd = sub.add_parser("evaluate", help="FA/h, false rejects and ship verdict")
    evaluate_cmd.add_argument("--scores", required=True, help="scores JSON")
    evaluate_cmd.add_argument("--out", default=None)
    evaluate_cmd.add_argument("--max-fa", type=float, default=None)
    evaluate_cmd.set_defaults(func=cmd_evaluate)

    package = sub.add_parser("package", help="HomeHub manifest + tflite + sha256")
    package.add_argument("--tflite", required=True)
    package.add_argument("--out", default=None)
    package.add_argument("--model-id", default="hey_jarvis_family")
    package.add_argument("--cutoff", type=float, default=0.90)
    package.add_argument("--window", type=int, default=4)
    package.add_argument("--from-report", default=None)
    package.add_argument("--author", default="The household")
    package.add_argument("--website", default="")
    package.add_argument("--config", default=None)
    package.add_argument("--gateway-url", default=None, help="Jarvis gateway base URL (env JARVIS_URL)")
    package.set_defaults(func=cmd_package)

    proxy = sub.add_parser("proxy", help="pause, resume or inspect the household home model")
    proxy_sub = proxy.add_subparsers(dest="proxy_command", required=True)
    for name, help_text in (
        ("pause", "save PROXY_HOME_MODEL and blank it"),
        ("resume", "restore the saved PROXY_HOME_MODEL line"),
        ("status", "show whether the pause is in effect"),
    ):
        action = proxy_sub.add_parser(name, help=help_text)
        action.add_argument("--env", default=None, help="path to .env (default: ./.env)")
        action.add_argument(
            "--state",
            default=None,
            help="pause state file (default: <env dir>/<env name>.wakeword-paused)",
        )
    proxy.set_defaults(func=cmd_proxy)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
