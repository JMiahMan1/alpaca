"""Import harness session history into the curator's local data folder.

Run on the host by a person (not inside the container job sandbox):

    python3 -m curator.history_import --folder <project folder>

It copies only sessions whose recorded working directory is inside the given
folder, redacted line by line, to:

    data/curator/history/<harness>/<session_id>.jsonl

The readers read only there. This keeps private conversations of other tools
out of the job container (confine limits writes only, not reads).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from .api import _redact_line

HISTORY_ROOT = Path("data/curator/history")


def _safe_json_loads(text: str) -> Any | None:
    try:
        return json.loads(text)
    except (json.JSONDecodeError, ValueError):
        return None


def _inside(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _iter_claude_sessions() -> Iterable[tuple[Path, str, str]]:
    """Yield (path, session_id, cwd) for Claude Code sessions."""
    projects_dir = Path.home() / ".claude" / "projects"
    if not projects_dir.is_dir():
        return []
    out = []
    for project_entry in projects_dir.iterdir():
        if not project_entry.is_dir():
            continue
        for session_file in project_entry.glob("*.jsonl"):
            cwd = ""
            try:
                with session_file.open("r", encoding="utf-8", errors="replace") as fh:
                    for line in fh:
                        line = line.strip()
                        if not line:
                            continue
                        row = _safe_json_loads(line)
                        if not isinstance(row, dict):
                            continue
                        row_cwd = row.get("cwd")
                        if isinstance(row_cwd, str) and row_cwd:
                            cwd = row_cwd
                            break
            except Exception:
                continue
            out.append((session_file, session_file.stem, cwd))
    return out


def _iter_codex_sessions() -> Iterable[tuple[Path, str, str]]:
    """Yield (path, session_id, cwd) for Codex sessions."""
    sessions_dir = Path.home() / ".codex" / "sessions"
    if not sessions_dir.is_dir():
        return []
    out = []
    for path in sessions_dir.glob("**/rollout-*.jsonl"):
        session_id = path.stem
        cwd = ""
        try:
            with path.open("r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    row = _safe_json_loads(line)
                    if not isinstance(row, dict):
                        continue
                    if str(row.get("type") or "") == "session_meta":
                        meta = row.get("payload")
                        if isinstance(meta, dict):
                            sid = meta.get("id")
                            if isinstance(sid, str) and sid:
                                session_id = sid
                            meta_cwd = meta.get("cwd")
                            if isinstance(meta_cwd, str) and meta_cwd:
                                cwd = meta_cwd
                        break
        except Exception:
            continue
        out.append((path, session_id, cwd))
    return out


def _redact_json_line(line: str) -> str:
    """Redact a JSONL line by redacting string values recursively."""
    row = _safe_json_loads(line)
    if row is None:
        return _redact_line(line)
    return json.dumps(_redact_value(row), ensure_ascii=False)


def _redact_value(value: Any) -> Any:
    if isinstance(value, str):
        return _redact_line(value)
    if isinstance(value, list):
        return [_redact_value(v) for v in value]
    if isinstance(value, dict):
        return {k: _redact_value(v) for k, v in value.items()}
    return value


def import_sessions(folder: Path, history_root: Path = HISTORY_ROOT) -> dict[str, int]:
    """Copy sessions whose cwd is inside folder into history_root.

    Returns counts: taken, left_out.
    """
    folder = folder.resolve()
    taken = 0
    left_out = 0
    sources: list[tuple[str, Iterable[tuple[Path, str, str]]]] = [
        ("claude_code", _iter_claude_sessions()),
        ("codex", _iter_codex_sessions()),
    ]
    for harness, sessions in sources:
        dest_dir = history_root / harness
        dest_dir.mkdir(parents=True, exist_ok=True)
        for src_path, session_id, cwd in sessions:
            if not cwd or not _inside(Path(cwd).resolve(), folder):
                left_out += 1
                continue
            dest = dest_dir / f"{session_id}.jsonl"
            try:
                with src_path.open("r", encoding="utf-8", errors="replace") as inp, dest.open(
                    "w", encoding="utf-8"
                ) as out:
                    for line in inp:
                        line = line.rstrip("\n")
                        if not line:
                            continue
                        out.write(_redact_json_line(line))
                        out.write("\n")
                taken += 1
            except Exception:
                left_out += 1
    return {"taken": taken, "left_out": left_out}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Import harness session history for a project folder.")
    parser.add_argument("--folder", required=True, help="project folder; only sessions whose cwd is inside this folder are copied")
    parser.add_argument("--history-root", default=str(HISTORY_ROOT), help="destination root (default: data/curator/history)")
    args = parser.parse_args(argv)
    folder = Path(args.folder).expanduser().resolve()
    if not folder.is_dir():
        print(f"error: folder is not a directory: {folder}", file=sys.stderr)
        return 2
    result = import_sessions(folder, history_root=Path(args.history_root))
    print(f"taken={result['taken']} left_out={result['left_out']} dest={Path(args.history_root)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
