"""Reusable one-shot code execution for benchmark grading.

Runs a snippet of Python or Node inside the locked-down ``alpaca-sandbox``
container (no network, non-root, memory/pid limits) and returns whether it ran,
its combined output, and the exit code. This is the grading counterpart to the
interactive terminal in ``web/app.py``: same image, same safety posture, but
captures output once instead of streaming it.

For graphical / UI code (e.g. pygame) the ``ui=True`` path launches the program
under a virtual X framebuffer (Xvfb) and captures a screenshot so the rendered
UI can be inspected ("see the UI").

The functions degrade gracefully: if Docker is unavailable they return
``ran=None`` so callers can fall back to a structural score.
"""

from __future__ import annotations

import ast
import base64
import builtins
import contextlib
import importlib
import io
import json
import os
import re
import shlex
import struct
import tarfile
import textwrap
import threading
import time
import uuid
from pathlib import Path
from typing import Any, cast

SANDBOX_IMAGE = "alpaca-sandbox:latest"

# TypeScript: the image has tsc + node but no @types/node, so every idiomatic
# Node program (`import fs = require('fs')`) failed the syntax gate with
# "Cannot find module 'fs'" and an EMPTY message (tsc's output was discarded by
# `>/dev/null 2>&1`). This shim declares the Node globals and modules as any, so
# a real type error still fails while a missing type package no longer does.
_TS_NODE_SHIM = """\
declare var require: any;
declare var module: any;
declare var process: any;
declare var __dirname: string;
declare var __filename: string;
declare var global: any;
declare var Buffer: any;
declare module 'fs';
declare module 'path';
declare module 'os';
declare module 'readline';
declare module 'crypto';
declare module 'http';
declare module 'url';
declare module 'child_process';
"""

# Sample input piped to CLI programs that read stdin. Interactive games
# (guess_game, text_adventure, game_checkers_cli, etc.) call input()/readline
# and would otherwise crash with EOFError because exec_run attaches no stdin.
# This gives them a handful of plausible responses so they can complete a
# typical playthrough; programs that ignore stdin are unaffected.
_SAMPLE_STDIN = (
    "\n".join(
        [
            "5",
            "7",
            "1",
            "10",
            "12",
            "3",
            "2",
            "0",
            "42",
            "50",
            "20",
            "15",
            "Alice",
            "Bob",
            "gold",
            "black",
            "left",
            "right",
            "up",
            "down",
            "a3",
            "b4",
            "c1",
            "d2",
            "1 1",
            "2 2",
            "3 3",
            "4 4",
            "5 5",
            "6 6",
            "7 7",
            "8 8",
            "n",
            "y",
            "yes",
            "no",
            "restart",
            "start",
            "q",
            "quit",
            "exit",
            "1",
            "2",
            "3",
            "n",
            "n",
            "y",
            "2",
            "3",
            "0",
            "12",
            "n",
            "e",
        ]
    )
    * 3
    + "\n"
)

try:  # pragma: no cover - present in both web and sandbox images
    import PIL.Image as _PILImage
except Exception:  # pragma: no cover - fall back to "unknown content"
    _PILImage = None  # type: ignore[assignment]


#: Luminance-weighted distance from the frame's background at which a pixel
#: counts as ink. 12/255 is wide enough to survive JPEG ringing and PNG
#: colour-profile rounding but narrow enough that paper texture does not
#: count as a drawn mark.
_INK_DELTA = 12.0

#: Fraction of the frame that must differ from its background colour before a
#: frame counts as rendered.
#:
#: Variance and colour-count alone cannot tell a designed page from a page with
#: one line of text on it: anti-aliasing produces hundreds of distinct greys, so
#: a single line clears both. Measured on the real benchmark screenshots in
#: ``docs/screenshots`` (1024x768, background = the frame's modal colour):
#:
#:   game_falling_sand.png   0.00% ink   (uniform black - already blank)
#:   one line of text        0.33% ink   <- passed the old check
#:   game_pong.png           1.80% ink   <- a sparse but genuinely rendered game
#:   retro_space_invaders.png 7.92% ink
#:   dashboard_home.png     15.53% ink
#:
#: 1% sits between the sparse real frame and the one-line page, with ~1.8x
#: headroom below the sparsest real screenshot. The cheap alternative of
#: checking *where* the ink is does not work: ``game_pong`` puts ink in only
#: 2 of 9 grid cells, the same as a one-line page.
_MIN_INK_COVERAGE = 0.01


def _frame_ink_coverage(png_bytes: bytes) -> float | None:
    """Fraction of a downscaled frame that differs from its background colour.

    Returns None when the frame cannot be read, so callers can tell "no ink"
    apart from "could not measure". ``getdata`` is deprecated in Pillow 14 and
    both spellings are tried so this keeps working across the upgrade.
    """
    if not png_bytes or _PILImage is None:
        return None
    try:
        with io.BytesIO(png_bytes) as buf:
            img = _PILImage.open(buf).convert("RGB")
            img = img.resize((max(1, img.width // 4), max(1, img.height // 4)))
        pixels: list[tuple[int, int, int]]
        try:
            pixels = cast("list[tuple[int, int, int]]", list(img.get_flattened_data()))
        except AttributeError:  # Pillow < 14
            pixels = cast("list[tuple[int, int, int]]", list(img.getdata()))
        if not pixels:
            return None
        counts: dict[tuple[int, int, int], int] = {}
        for px in pixels:
            counts[px] = counts.get(px, 0) + 1
        background = max(counts, key=lambda k: counts[k])
        br, bg, bb = background
        ink = 0
        for px, count in counts.items():
            delta = 0.2126 * abs(px[0] - br) + 0.7152 * abs(px[1] - bg) + 0.0722 * abs(px[2] - bb)
            if delta > _INK_DELTA:
                ink += count
        return ink / len(pixels)
    except Exception:  # pragma: no cover - malformed PNG is not a rendered UI
        return None


def _screenshot_has_content(png_bytes: bytes) -> bool:
    """Return True when a captured PNG shows a rendered, non-blank frame.

    A UI program that crashes instantly (or never opens a window) still leaves a
    screenshot behind: the virtual X display shows a blank/black 1024x768 frame,
    so ``scrot`` captures a uniform image. Real content (sprites, text, colored
    geometry) produces measurable pixel variance, more than a couple of distinct
    colors, and enough ink to be worth looking at. We downscale the image for
    speed and measure all three signals.

    Returns True when content is detected, False for a blank/black frame, and
    True (indeterminate) when PIL is unavailable so we never reject a real UI.
    """
    if not png_bytes:
        return False
    if _PILImage is None:
        return True
    try:
        with io.BytesIO(png_bytes) as buf:
            img = _PILImage.open(buf).convert("RGB")
            img = img.resize((max(1, img.width // 4), max(1, img.height // 4)))
        pixels: list[tuple[int, int, int]]
        try:
            pixels = cast("list[tuple[int, int, int]]", list(img.get_flattened_data()))
        except AttributeError:  # Pillow < 14
            pixels = cast("list[tuple[int, int, int]]", list(img.getdata()))
        if not pixels:
            return False
        luma = [0.2126 * r + 0.7152 * g + 0.0722 * b for r, g, b in pixels]
        mean = sum(luma) / len(luma)
        stddev = (sum((x - mean) ** 2 for x in luma) / len(luma)) ** 0.5
        unique = len({px for px in pixels})
        if not (stddev >= 2.0 or unique >= 5):
            return False
        coverage = _frame_ink_coverage(png_bytes)
        # Variance and colour count may have said "something is here" while the
        # frame is still too sparse to be a rendered UI - see _MIN_INK_COVERAGE.
        return coverage is None or coverage >= _MIN_INK_COVERAGE
    except Exception:  # pragma: no cover - malformed PNG is not a rendered UI
        return False


# Console/error markers that indicate a web page's JavaScript failed at runtime.
# Chromium surfaces these on stderr with --enable-logging=stderr; a page that
# throws during its game loop is a broken game even if the static HTML overlay
# (title screen, buttons) still painted a screenshot.

_PY_DUNDER_MODULE_NAMES = {
    "__name__", "__file__", "__doc__", "__package__", "__spec__",
    "__cached__", "__builtins__", "__annotations__", "__loader__",
}


def _py_collect_imported_names(tree: ast.Module) -> tuple[set[str], bool]:
    """Return (imported_names, star_import_unresolved).

    star_import_unresolved is True when a `from X import *` target cannot be
    imported in the current environment, which means we must skip undefined-name
    warnings for the whole file to avoid false positives.
    """
    names: set[str] = set()
    star_unresolved = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                names.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if any(alias.name == "*" for alias in node.names):
                mod = node.module
                if mod:
                    try:
                        m = importlib.import_module(mod)
                        exported = getattr(m, "__all__", None)
                        if exported is None:
                            exported = [n for n in dir(m) if not n.startswith("_")]
                        names.update(str(n) for n in exported)
                    except Exception:
                        star_unresolved = True
                else:
                    star_unresolved = True
            else:
                for alias in node.names:
                    names.add(alias.asname or alias.name)
    return names, star_unresolved


def _py_add_target_names(target: ast.AST, out: set[str] | _PyScope) -> None:
    """Collect names bound by an assignment/for/with/except target."""
    if isinstance(out, _PyScope):
        out = out.assigned
    if isinstance(target, ast.Name):
        out.add(target.id)
    elif isinstance(target, (ast.Tuple, ast.List)):
        for elt in target.elts:
            _py_add_target_names(elt, out)
    elif isinstance(target, ast.Starred):
        _py_add_target_names(target.value, out)
    # Attribute/Subscript stores do not bind local names.


def _py_walk_annotation_names(node: ast.AST, out: set[str]) -> None:
    # Not used for binding; helper placeholder if needed.
    for _ in ast.walk(node):
        pass


def _py_names_in_expr(node: ast.AST | None) -> set[str]:
    if node is None:
        return set()
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


def _py_collect_match_pattern_names(pattern: ast.AST, out: set[str] | _PyScope) -> None:
    if isinstance(out, _PyScope):
        out = out.assigned
    if isinstance(pattern, ast.MatchAs):
        if pattern.name is not None:
            out.add(pattern.name)
        if pattern.pattern is not None:
            _py_collect_match_pattern_names(pattern.pattern, out)
    elif isinstance(pattern, ast.MatchOr):
        for p in pattern.patterns:
            _py_collect_match_pattern_names(p, out)
    elif isinstance(pattern, ast.MatchMapping):
        for p in pattern.patterns:
            _py_collect_match_pattern_names(p, out)
        if pattern.rest is not None:
            out.add(pattern.rest)
    elif isinstance(pattern, ast.MatchClass):
        for p in pattern.patterns:
            _py_collect_match_pattern_names(p, out)
        for p in pattern.kwd_patterns:
            _py_collect_match_pattern_names(p, out)
    elif isinstance(pattern, ast.MatchSequence):
        for p in pattern.patterns:
            _py_collect_match_pattern_names(p, out)
    elif isinstance(pattern, ast.MatchStar) and pattern.name is not None:
        out.add(pattern.name)


class _PyScope:
    def __init__(self, name: str, kind: str, parent: _PyScope | None = None):
        self.name = name
        self.kind = kind  # module, function, class, comp
        self.parent = parent
        self.assigned: set[str] = set()
        self.used: set[tuple[str, int]] = set()  # (name, lineno)
        self.globals_decl: set[str] = set()
        self.nonlocals_decl: set[str] = set()
        self.params: set[str] = set()
        self.children: list[_PyScope] = []

    def is_local_or_known(self, name: str, module_globals: set[str], builtins_set: set[str]) -> bool:
        if name in self.assigned or name in self.params or name in self.globals_decl or name in self.nonlocals_decl:
            return True
        if self.kind == "module":
            return name in module_globals or name in builtins_set or name in _PY_DUNDER_MODULE_NAMES
        # class scope: class body names do not leak to nested functions, but
        # for lookups from inside the class body itself this scope's assigned counts.
        if self.kind == "function":
            # walk up to module
            p = self.parent
            while p is not None:
                if name in p.assigned or name in p.params:
                    if p.kind == "class":
                        # class scope names are NOT visible to nested function bodies
                        pass
                    else:
                        return True
                if p.kind == "module":
                    break
                p = p.parent
            return name in module_globals or name in builtins_set or name in _PY_DUNDER_MODULE_NAMES
        if self.kind == "class":
            # class body sees module globals/builtins and own assigned
            return name in module_globals or name in builtins_set or name in _PY_DUNDER_MODULE_NAMES
        if self.kind == "comp":
            p = self.parent
            while p is not None:
                if name in p.assigned or name in p.params:
                    if p.kind == "class":
                        pass
                    else:
                        return True
                if p.kind == "module":
                    break
                p = p.parent
            return name in module_globals or name in builtins_set or name in _PY_DUNDER_MODULE_NAMES
        return name in module_globals or name in builtins_set or name in _PY_DUNDER_MODULE_NAMES


def _py_scope_defines_local(self: _PyScope, name: str) -> bool:
    return name in self.assigned or name in self.params


def _py_collect_scope(tree: ast.Module) -> tuple[_PyScope, set[str]]:
    """Build a scope tree and return (module_scope, module_globals)."""
    module_scope = _PyScope("<module>", "module")

    def visit(node: ast.AST, scope: _PyScope) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            scope.assigned.add(node.name)
            fn_scope = _PyScope(node.name, "function", scope)
            scope.children.append(fn_scope)
            # defaults evaluated in outer scope
            for d in list(node.args.defaults) + [d for d in node.args.kw_defaults if d is not None]:
                visit(d, scope)
            # decorators evaluated in outer scope
            for dec in node.decorator_list:
                visit(dec, scope)
            # params
            args = node.args
            for a in list(args.posonlyargs) + list(args.args) + list(args.kwonlyargs):
                fn_scope.params.add(a.arg)
                # annotation ignored
            if args.vararg:
                fn_scope.params.add(args.vararg.arg)
            if args.kwarg:
                fn_scope.params.add(args.kwarg.arg)
            # return annotation ignored
            for stmt in node.body:
                visit(stmt, fn_scope)
            return

        if isinstance(node, ast.ClassDef):
            scope.assigned.add(node.name)
            for dec in node.decorator_list:
                visit(dec, scope)
            for base in node.bases:
                visit(base, scope)
            for kw in node.keywords:
                visit(kw.value, scope)
            cls_scope = _PyScope(node.name, "class", scope)
            scope.children.append(cls_scope)
            for stmt in node.body:
                visit(stmt, cls_scope)
            return

        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            comp_scope = _PyScope("<comp>", "comp", scope)
            scope.children.append(comp_scope)
            # In Py3, outermost iterable evaluated in enclosing scope
            # but target names are in comp scope.
            if isinstance(node, ast.DictComp):
                gens = node.generators
                # first generator iterable in outer scope
                if gens:
                    visit(gens[0].iter, scope)
                    _py_add_target_names(gens[0].target, comp_scope)
                    for ifn in gens[0].ifs:
                        visit(ifn, comp_scope)
                    for g in gens[1:]:
                        visit(g.iter, comp_scope)
                        _py_add_target_names(g.target, comp_scope)
                        for ifn in g.ifs:
                            visit(ifn, comp_scope)
                visit(node.key, comp_scope)
                visit(node.value, comp_scope)
            else:
                gens = node.generators
                if gens:
                    visit(gens[0].iter, scope)
                    _py_add_target_names(gens[0].target, comp_scope)
                    for ifn in gens[0].ifs:
                        visit(ifn, comp_scope)
                    for g in gens[1:]:
                        visit(g.iter, comp_scope)
                        _py_add_target_names(g.target, comp_scope)
                        for ifn in g.ifs:
                            visit(ifn, comp_scope)
                visit(node.elt, comp_scope)
            return

        if isinstance(node, ast.Lambda):
            fn_scope = _PyScope("<lambda>", "function", scope)
            scope.children.append(fn_scope)
            for d in list(node.args.defaults) + [d for d in node.args.kw_defaults if d is not None]:
                visit(d, scope)
            args = node.args
            for a in list(args.posonlyargs) + list(args.args) + list(args.kwonlyargs):
                fn_scope.params.add(a.arg)
            if args.vararg:
                fn_scope.params.add(args.vararg.arg)
            if args.kwarg:
                fn_scope.params.add(args.kwarg.arg)
            visit(node.body, fn_scope)
            return

        if isinstance(node, ast.Name):
            if isinstance(node.ctx, (ast.Store, ast.Del)):
                scope.assigned.add(node.id)
            elif isinstance(node.ctx, ast.Load):
                scope.used.add((node.id, getattr(node, "lineno", 0)))
            return

        if isinstance(node, ast.Global):
            scope.globals_decl.update(node.names)
            return
        if isinstance(node, ast.Nonlocal):
            scope.nonlocals_decl.update(node.names)
            return

        if isinstance(node, ast.arg):
            # annotation is ignored
            return

        if isinstance(node, ast.AnnAssign):
            # annotation must be ignored (forward refs)
            if isinstance(node.target, ast.Name):
                scope.assigned.add(node.target.id)
            else:
                visit(node.target, scope)
            if node.value is not None:
                visit(node.value, scope)
            return

        if isinstance(node, ast.AugAssign):
            # target is read+written; mark as used (load) and assigned
            if isinstance(node.target, ast.Name):
                scope.used.add((node.target.id, getattr(node, "lineno", 0)))
                scope.assigned.add(node.target.id)
            else:
                visit(node.target, scope)
            visit(node.value, scope)
            return

        if isinstance(node, ast.NamedExpr):
            # walrus binds in current scope (simplified; conservative for comps)
            if isinstance(node.target, ast.Name):
                scope.assigned.add(node.target.id)
            else:
                visit(node.target, scope)
            visit(node.value, scope)
            return

        if isinstance(node, ast.For):
            visit(node.iter, scope)
            _py_add_target_names(node.target, scope)
            for stmt in node.body:
                visit(stmt, scope)
            for stmt in node.orelse:
                visit(stmt, scope)
            return
        if isinstance(node, ast.AsyncFor):
            visit(node.iter, scope)
            _py_add_target_names(node.target, scope)
            for stmt in node.body:
                visit(stmt, scope)
            for stmt in node.orelse:
                visit(stmt, scope)
            return

        if isinstance(node, ast.With):
            for item in node.items:
                visit(item.context_expr, scope)
                if item.optional_vars is not None:
                    _py_add_target_names(item.optional_vars, scope)
            for stmt in node.body:
                visit(stmt, scope)
            return
        if isinstance(node, ast.AsyncWith):
            for item in node.items:
                visit(item.context_expr, scope)
                if item.optional_vars is not None:
                    _py_add_target_names(item.optional_vars, scope)
            for stmt in node.body:
                visit(stmt, scope)
            return

        if isinstance(node, ast.Try):
            for stmt in node.body:
                visit(stmt, scope)
            for handler in node.handlers:
                if handler.type is not None:
                    visit(handler.type, scope)
                if handler.name:
                    scope.assigned.add(handler.name)
                for stmt in handler.body:
                    visit(stmt, scope)
            for stmt in node.orelse:
                visit(stmt, scope)
            for stmt in node.finalbody:
                visit(stmt, scope)
            return

        if isinstance(node, ast.Match):
            visit(node.subject, scope)
            for case in node.cases:
                _py_collect_match_pattern_names(case.pattern, scope)
                if case.guard is not None:
                    visit(case.guard, scope)
                for stmt in case.body:
                    visit(stmt, scope)
            return

        if isinstance(node, ast.Import):
            for alias in node.names:
                scope.assigned.add(alias.asname or alias.name.split(".")[0])
            return
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name == "*":
                    # handled at module level
                    continue
                scope.assigned.add(alias.asname or alias.name)
            return

        # Generic walk for other nodes, but avoid descending into annotations
        # on args/returns/AnnAssign which we already handled.
        for child in ast.iter_child_nodes(node):
            visit(child, scope)

    for stmt in tree.body:
        visit(stmt, module_scope)

    # module globals are assigned names at module scope + imports
    module_globals = set(module_scope.assigned) | set(_PY_DUNDER_MODULE_NAMES)
    return module_scope, module_globals

def _py_function_scopes(scope: _PyScope) -> list[_PyScope]:
    out: list[_PyScope] = []
    if scope.kind == "function":
        out.append(scope)
    for child in scope.children:
        out.extend(_py_function_scopes(child))
    return out


def _py_all_scopes(scope: _PyScope) -> list[_PyScope]:
    out = [scope]
    for child in scope.children:
        out.extend(_py_all_scopes(child))
    return out


def _py_collect_load_store_lines(fn_node: ast.AST) -> tuple[dict[str, list[int]], dict[str, list[int]], set[str], set[str]]:
    """Collect load/store line numbers for names in a function's direct scope.

    Does not descend into nested FunctionDef/ClassDef/Lambda/comp scopes for
    loads/stores (those are handled by their own scope analysis).
    """
    loads: dict[str, list[int]] = {}
    stores: dict[str, list[int]] = {}
    augassigned: set[str] = set()
    global_or_nonlocal: set[str] = set()

    def add(d: dict[str, list[int]], name: str, lineno: int) -> None:
        d.setdefault(name, []).append(lineno)

    def walk(node: ast.AST, in_nested: bool = False) -> None:
        if in_nested:
            return
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda,
                             ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            # don't descend into nested scopes
            return
        if isinstance(node, ast.Global):
            global_or_nonlocal.update(node.names)
            return
        if isinstance(node, ast.Nonlocal):
            global_or_nonlocal.update(node.names)
            return
        if isinstance(node, ast.AugAssign):
            if isinstance(node.target, ast.Name):
                add(loads, node.target.id, getattr(node, "lineno", 0))
                add(stores, node.target.id, getattr(node, "lineno", 0))
                augassigned.add(node.target.id)
            else:
                walk(node.target)
            walk(node.value)
            return
        if isinstance(node, ast.AnnAssign):
            # annotation ignored
            if isinstance(node.target, ast.Name):
                add(stores, node.target.id, getattr(node, "lineno", 0))
            else:
                walk(node.target)
            if node.value is not None:
                walk(node.value)
            return
        if isinstance(node, ast.NamedExpr):
            if isinstance(node.target, ast.Name):
                add(stores, node.target.id, getattr(node, "lineno", 0))
            else:
                walk(node.target)
            walk(node.value)
            return
        if isinstance(node, ast.Name):
            ln = getattr(node, "lineno", 0)
            if isinstance(node.ctx, ast.Load):
                add(loads, node.id, ln)
            elif isinstance(node.ctx, (ast.Store, ast.Del)):
                add(stores, node.id, ln)
            return
        if isinstance(node, (ast.For, ast.AsyncFor)):
            walk(node.iter)
            # target binds
            for n in ast.walk(node.target):
                if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)):
                    add(stores, n.id, getattr(n, "lineno", getattr(node, "lineno", 0)))
            for s in node.body:
                walk(s)
            for s in node.orelse:
                walk(s)
            return
        if isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                walk(item.context_expr)
                if item.optional_vars is not None:
                    for n in ast.walk(item.optional_vars):
                        if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)):
                            add(stores, n.id, getattr(n, "lineno", getattr(node, "lineno", 0)))
            for s in node.body:
                walk(s)
            return
        if isinstance(node, ast.Try):
            for s in node.body:
                walk(s)
            for h in node.handlers:
                if h.type is not None:
                    walk(h.type)
                if h.name:
                    add(stores, h.name, getattr(h, "lineno", 0))
                for s in h.body:
                    walk(s)
            for s in node.orelse:
                walk(s)
            for s in node.finalbody:
                walk(s)
            return
        if isinstance(node, ast.Match):
            walk(node.subject)
            for case in node.cases:
                # pattern names
                names: set[str] = set()
                _py_collect_match_pattern_names(case.pattern, names)
                for nm in names:
                    add(stores, nm, getattr(case.pattern, "lineno", getattr(node, "lineno", 0)))
                if case.guard is not None:
                    walk(case.guard)
                for s in case.body:
                    walk(s)
            return
        # default: walk children but skip nested scopes
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda,
                                  ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
                continue
            # also skip arg annotations / returns by not visiting them (we never visit args)
            walk(child)

    # walk function body only (not args/returns/decorators)
    if isinstance(fn_node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        for stmt in fn_node.body:
            walk(stmt)
    return loads, stores, augassigned, global_or_nonlocal


def _py_top_level_func_arities(tree: ast.Module) -> dict[str, tuple[int, int | None, bool, bool]]:
    """Return {name: (min_pos, max_pos_or_None, has_vararg, has_kwonly)} for top-level defs."""
    out: dict[str, tuple[int, int | None, bool, bool]] = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            args = node.args
            pos = list(args.posonlyargs) + list(args.args)
            n_defaults = len(args.defaults)
            min_pos = len(pos) - n_defaults
            has_vararg = args.vararg is not None
            max_pos = None if has_vararg else len(pos)
            has_kwonly = bool(args.kwonlyargs) or args.kwarg is not None
            out.setdefault(node.name, (min_pos, max_pos, has_vararg, has_kwonly))
    return out


def check_python_static_bugs(code: str) -> list[str]:
    """Static checks for common hidden Python runtime crashes.

    Uses stdlib ast + builtins only. Returns a list of issue strings.
    Zero false positives on valid Python idioms is a design goal.
    """
    issues: list[str] = []
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        lineno = getattr(e, "lineno", "?")
        msg = getattr(e, "msg", str(e))
        return [f"SyntaxError L{lineno}: {msg}"]
    except Exception:
        # Do not false-positive on weird parse edge cases
        return []

    imported_names, star_unresolved = _py_collect_imported_names(tree)
    module_scope, module_globals = _py_collect_scope(tree)
    module_globals.update(imported_names)
    builtins_set = set(dir(builtins))

    # UnboundLocalError / F823 checks per function scope
    for fn_node in ast.walk(tree):
        if not isinstance(fn_node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        loads, stores, augassigned, gnl = _py_collect_load_store_lines(fn_node)
        # params
        args = fn_node.args
        params: set[str] = set()
        for a in list(args.posonlyargs) + list(args.args) + list(args.kwonlyargs):
            params.add(a.arg)
        if args.vararg:
            params.add(args.vararg.arg)
        if args.kwarg:
            params.add(args.kwarg.arg)

        for name, store_lines in stores.items():
            if name in params or name in gnl:
                continue
            if name not in module_globals:
                # only flag when bound in module scope (per spec)
                continue
            load_lines = loads.get(name, [])
            if name in augassigned:
                # AugAssign like score += 1 without global when module has score
                # This is the explicit case from spec.
                lineno = min(store_lines) if store_lines else 0
                issues.append(
                    f"UnboundLocalError L{lineno}: local variable '{name}' is referenced before assignment (missing global/nonlocal)"
                )
                continue
            if not load_lines:
                continue
            first_load = min(load_lines)
            first_store = min(store_lines)
            if first_load <= first_store:
                issues.append(
                    f"UnboundLocalError L{first_load}: local variable '{name}' is referenced before assignment (missing global/nonlocal)"
                )

    # Undefined names (skip if star import unresolved)
    if not star_unresolved:
        for scope in _py_all_scopes(module_scope):
            for name, lineno in scope.used:
                if name in _PY_DUNDER_MODULE_NAMES:
                    continue
                if name in builtins_set:
                    continue
                if scope.is_local_or_known(name, module_globals, builtins_set):
                    continue
                # Avoid duplicate spam: keep first lineno per (name, scope)
                issues.append(f"NameError L{lineno}: undefined name '{name}'")

    # Top-level local function arity mismatch
    arities = _py_top_level_func_arities(tree)
    # collect names that are shadowed at module level by non-function assignments/imports in confusing ways?
    # We only check simple Name calls where callee is a top-level def name.
    module_assigned_nonfunc = set()
    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.For, ast.AsyncFor, ast.With, ast.AsyncWith, ast.Try)):
            # could shadow; be conservative
            for n in ast.walk(node):
                if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
                    module_assigned_nonfunc.add(n.id)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                module_assigned_nonfunc.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name != "*":
                    module_assigned_nonfunc.add(alias.asname or alias.name)
    # Also skip names that are assigned as locals in any scope (shadowing)
    locally_assigned: set[str] = set()
    for scope in _py_all_scopes(module_scope):
        if scope.kind != "module":
            locally_assigned.update(scope.assigned)
            locally_assigned.update(scope.params)

    for call in ast.walk(tree):
        if not isinstance(call, ast.Call):
            continue
        if not isinstance(call.func, ast.Name):
            continue
        fname = call.func.id
        if fname not in arities:
            continue
        if fname in module_assigned_nonfunc or fname in locally_assigned:
            continue
        if call.keywords:
            # skip calls with keyword args (conservative)
            continue
        if any(isinstance(a, ast.Starred) for a in call.args):
            continue
        # skip if any keyword is like **kwargs (represented in keywords with arg None) - already handled
        if any(k.arg is None for k in call.keywords):
            continue
        min_pos, max_pos, has_vararg, _has_kw = arities[fname]
        npos = len(call.args)
        if has_vararg:
            if npos < min_pos:
                issues.append(
                    f"TypeError L{getattr(call, 'lineno', 0)}: '{fname}()' called with {npos} positional args but expects at least {min_pos}"
                )
        else:
            if max_pos is not None and (npos < min_pos or npos > max_pos):
                expected = str(min_pos) if min_pos == max_pos else f"{min_pos}..{max_pos}"
                issues.append(
                    f"TypeError L{getattr(call, 'lineno', 0)}: '{fname}()' called with {npos} positional args but expects {expected}"
                )

    # Deduplicate while preserving order
    seen: set[str] = set()
    out: list[str] = []
    for issue in issues:
        if issue in seen:
            continue
        seen.add(issue)
        out.append(issue)
    return out
_WEB_JS_ERROR_MARKERS = (
    "uncaught ",
    "referenceerror",
    "typeerror",
    "syntaxerror",
    "is not defined",
    "failed to load resource",
    "err_file_not_found",
    "three is not defined",
    "[error:console",
    "[alpaca_js_error]",
    "unhandledrejection",
)


# Native X11 GUI toolchain. Sandbox containers have no network, so compiled GUI
# languages build against dependencies baked into the image: Xlib/ALSA headers,
# the Go module cache (/usr/local/go-mod-cache, usable as a file proxy), and
# the cargo registry (/usr/local/cargo). Prompts pin the exact import paths
# and crate versions below; anything not in the cache fails the build honestly.
# The sandbox has no audio hardware, so prompts require audio init to be
# optional (game must run video-only when opening the device fails).
_GO_OFFLINE_ENV = (
    "GOPROXY=file:///usr/local/go-mod-cache/cache/download "
    "GOSUMDB=off GOFLAGS=-mod=mod GOMODCACHE=/usr/local/go-mod-cache"
)


# RMS energy threshold (16-bit PCM units) for the grade-path audio check:
# digital black measures 0; any real tone/music/noise measures in the
# hundreds-to-thousands. 30 sits far above dither/quantization noise while
# catching quiet title music. Only ambient audio inside the screenshot window
# counts - a game silent until first keypress measures absent (honest: the
# grader cannot play it).
_AUDIO_PRESENT_RMS = 30.0


def _audio_rms(raw: bytes) -> float:
    """RMS energy of raw s16le mono PCM bytes (0.0 for empty/undecodable)."""
    if not raw or len(raw) < 2:
        return 0.0
    n = len(raw) // 2
    try:
        samples = struct.unpack(f"<{n}h", raw[: n * 2])
    except struct.error:  # pragma: no cover - defensive
        return 0.0
    return (sum(s * s for s in samples) / n) ** 0.5


# Grade-path audio capture (no ffmpeg/streaming here - just record the null
# sink monitor to a file for the RMS check in _run_ui). Starts AFTER the
# build prelude (recording a multi-minute cold cargo build would waste ~13MB
# of disk) and stops right after the screenshot. Best-effort: pre-audio
# images lack pulseaudio/parec, so the toolchain is probed and the outcome
# (ok / reason) lands in /tmp/audio_state for the Python side to report
# honestly instead of scoring silence as "no audio".
_AUDIO_GRADE_SETUP = (
    "PAREC_PID=\n"
    "if command -v pulseaudio >/dev/null 2>&1 && command -v parec >/dev/null 2>&1 "
    "&& command -v pactl >/dev/null 2>&1; then\n"
    "export XDG_RUNTIME_DIR=/tmp/pulse-$(id -u)\n"
    "mkdir -p \"$XDG_RUNTIME_DIR\"\n"
    "printf 'pcm.!default { type pulse }\\nctl.!default { type pulse }\\n' > ~/.asoundrc\n"
    "pulseaudio --start --exit-idle-time=-1 >/dev/null 2>&1\n"
    "for i in 1 2 3 4 5 6 7 8 9 10; do pactl info >/dev/null 2>&1 && break; sleep 0.5; done\n"
    "pactl load-module module-null-sink sink_name=game_sink sink_properties=device.description=GameAudio "
    "rate=44100 >/dev/null 2>&1\n"
    "pactl set-default-sink game_sink >/dev/null 2>&1\n"
    "parec -d game_sink.monitor --format=s16le --rate=22050 --channels=1 /tmp/audio.raw >/dev/null 2>&1 &\n"
    "PAREC_PID=$!\n"
    "echo ok > /tmp/audio_state\n"
    "else\n"
    "echo no-pulseaudio-toolchain > /tmp/audio_state\n"
    "fi\n"
)


# Xvfb needs a moment to create its socket; a bare `sleep 1` is racy (a fast
# cold-cache-or-warm build can start the app before the socket exists, and
# XOpenDisplay then fails silently -> no window, blank screenshot). Poll for
# the socket instead (<=5s).
_XVFB_WAIT = "for i in 1 2 3 4 5 6 7 8 9 10; do [ -S /tmp/.X11-unix/X99 ] && break; sleep 0.5; done\n"


# Virtual audio chain for served UI sessions. Sandbox containers have no sound
# card, so games play into a PulseAudio null sink ("game_sink"). This setup
# snippet only starts the daemon + sink and redirects ALSA clients (Go oto,
# Rust rodio) into Pulse via ~/.asoundrc (needs libasound2-plugins);
# SDL/pygame finds the server via XDG_RUNTIME_DIR.
# The MP3 encoder is NOT started here: it is lazy (see _AUDIO_FFMPEG_SH /
# ensure_audio_encoder). A persistent ffmpeg would open the Pulse input while
# no listener is connected and swallow live audio into a server-side backlog,
# then firehose minutes of stale audio at the next client (~3-4x wire speed),
# so heard audio would drift minutes behind play. A freshly started reader
# always joins at the live edge, so each listener gets a fresh encoder.
# MP3 (not Ogg) so it plays in every desktop/mobile browser incl. Safari.
# The wrapper runs once per container (ui_restart only relaunches the app),
# so no idempotency guard is needed.
_AUDIO_PORT = 8090
_AUDIO_SETUP = (
    "export XDG_RUNTIME_DIR=/tmp/pulse-$(id -u)\n"
    "mkdir -p \"$XDG_RUNTIME_DIR\"\n"
    "printf 'pcm.!default { type pulse }\\nctl.!default { type pulse }\\n' > ~/.asoundrc\n"
    "pulseaudio --start --exit-idle-time=-1 >/dev/null 2>&1\n"
    "for i in 1 2 3 4 5 6 7 8 9 10; do pactl info >/dev/null 2>&1 && break; sleep 0.5; done\n"
    "pactl load-module module-null-sink sink_name=game_sink sink_properties=device.description=GameAudio "
    "rate=44100 >/dev/null 2>&1\n"
    "pactl set-default-sink game_sink >/dev/null 2>&1\n"
)

# Single-shot MP3 encoder for the game_sink monitor (started on demand by
# ensure_audio_encoder, NOT by the serve wrapper). Serves exactly one
# listener on container port 8090 then exits (``-listen 1`` without a restart
# loop): the browser closing/pausing the stream ends the encoder, so no
# backlog can accrue between listeners and idle containers burn no CPU.
# Started via ``/bin/bash -c`` as user ``sandbox`` with ``exec`` so the
# ffmpeg process itself is the exec session leader (clean cmdline containing
# "audio.mp3", reaped by the container runtime on exit).
_AUDIO_FFMPEG_SH = (
    "export XDG_RUNTIME_DIR=/tmp/pulse-$(id -u); "
    "exec ffmpeg -hide_banner -loglevel error -probesize 32 -analyzeduration 1 "
    "-f pulse -sample_rate 44100 -channels 2 -fragment_size 3528 -i game_sink.monitor "
    "-c:a libmp3lame -b:a 96k -ac 2 -ar 44100 -reservoir 0 "
    "-f mp3 -avioflags direct -flush_packets 1 -listen 1 "
    f"http://0.0.0.0:{_AUDIO_PORT}/audio.mp3"
)


def ensure_audio_encoder(container_id: str) -> bool:
    """Start a serving container's MP3 audio encoder (fire-and-forget).

    The encoder binds the container's port 8090, so at most one can run: if a
    previous listener's encoder is still alive this start fails with
    EADDRINUSE and exits harmlessly; if none is running this one binds and
    serves the next connection from the live edge. Either way the caller just
    proceeds to connect (with a short retry covering encoder boot). Returns
    True if the start was issued, False when the container is gone or docker
    is unreachable. Never raises.
    """
    client, container = _ui_container(container_id)
    if container is None:
        return False
    try:
        container.exec_run(
            ["/bin/bash", "-c", _AUDIO_FFMPEG_SH],
            user="sandbox",
            workdir="/tmp",
            detach=True,
        )
        return True
    except Exception:
        return False
    finally:
        with contextlib.suppress(Exception):
            if client is not None:
                client.close()



def _go_build_sh(src: str, out: str) -> str:
    """Shell snippet: build a single-file Go GUI program offline into ``out``.

    Scaffolds a throwaway module (``go mod init`` + ``tidy`` resolves imports
    against the baked module cache). Assumes the cleaned source is at ``src``.
    """
    return (
        f"rm -rf /tmp/gomod && mkdir -p /tmp/gomod && cp {src} /tmp/gomod/main.go"
        f" && cd /tmp/gomod && go mod init game >/dev/null 2>&1"
        f" && {_GO_OFFLINE_ENV} go mod tidy >/tmp/go_build.log 2>&1"
        f" && {_GO_OFFLINE_ENV} go build -o {out} . >>/tmp/go_build.log 2>&1"
    )


_RUST_TOML = (
    '[package]\nname = "game"\nversion = "0.1.0"\nedition = "2021"\n'
    '\n[dependencies]\nx11rb = "0.13"\nrodio = "0.20"\n'
)


def _rust_build_sh(src: str, profile: str = "debug") -> str:
    """Shell snippet: build a single-file Rust GUI program offline.

    Scaffolds a cargo project with the baked x11rb/rodio crates. ``debug`` for
    grading (faster build), ``release`` for serving (smoother play). Returns
    the snippet; the binary lands at /tmp/cargoproj/target/<profile>/game.
    """
    flag = " --release" if profile == "release" else ""
    return (
        f"rm -rf /tmp/cargoproj && mkdir -p /tmp/cargoproj/src && cp {src} /tmp/cargoproj/src/main.rs"
        f" && printf '%s' '{_RUST_TOML}' > /tmp/cargoproj/Cargo.toml"
        f" && cd /tmp/cargoproj && cargo build --offline{flag} >/tmp/cargo_build.log 2>&1"
    )


def _rust_bin(profile: str = "debug") -> str:
    return f"/tmp/cargoproj/target/{profile}/game"


def _guarded_native_build(build_sh: str, log: str, binary: str, run_cmd: str) -> str:
    """Chain an offline native build with its run, surfacing build failures.

    The build itself logs to ``log`` (keeps UI stdout clean), but the tail is
    always echoed so a failed build shows the compiler error in the run output
    instead of dying as a silent blank frame. ``test -x`` keeps a failed
    build from exec'ing a stale binary left by a previous run.
    """
    return f"{build_sh}; tail -5 {log} 2>/dev/null; test -x {binary} && {run_cmd}"


_CPP_GUI_LIBS = "-lX11 -lasound"


def _cpp_build_sh(src: str, out: str, log: str) -> str:
    """Shell snippet: compile a single-file X11 C++ program offline.

    Libraries come AFTER the source file: GNU ld resolves symbols
    left-to-right, so ``-lX11`` before the source silently discards the
    library and the link dies with undefined references (a blank frame
    in the grader, not a loud error).
    """
    return f"g++ -std=c++17 -O2 -o {out} {src} {_CPP_GUI_LIBS} >{log} 2>&1"


def _c_build_sh(src: str, out: str, log: str) -> str:
    """Shell snippet: compile a single-file X11 C program offline."""
    return f"gcc -std=gnu11 -O2 -o {out} {src} -lX11 -lm >{log} 2>&1"


def _lvgl_build_sh(src: str, out: str, log: str) -> str:
    """Shell snippet: compile a single-file LVGL UI against the baked liblvgl.

    The model supplies only ``void lvgl_ui_create(void)``; the generic SDL main
    at /usr/local/share/lvgl_main.c owns lv_init, the SDL display/input devices,
    and the timer loop so the grader can screenshot the rendered UI under Xvfb.
    """
    return (
        "gcc -std=gnu11 -O2 -DLV_CONF_INCLUDE_SIMPLE -I/usr/local/include/lvgl "
        f"-o {out} {src} /usr/local/share/lvgl_main.c "
        f"-L/usr/local/lib -llvgl -lSDL2 -lm -lpthread >{log} 2>&1"
    )


def _lint_html_js(container, code: str) -> tuple[bool, str]:
    """Syntax-check a web page and reject truncated/broken output.

    Returns ``(ok, error)``. Token-budget cutoff frequently truncates an HTML
    response mid-``<script>``, leaving the start-screen overlay intact but the
    game code itself syntactically broken. ``node --check`` on each inline
    script catches exactly that, and structural checks reject a page that is
    missing its closing tags entirely.
    """
    low = code.lower()
    if "<script" in low and low.count("<script") != low.count("</script>"):
        return False, "HTML truncated: unclosed <script> tag"
    if "<html" in low and "</html>" not in low:
        return False, "HTML truncated: missing </html>"
    if "<body" in low and "</body>" not in low:
        return False, "HTML truncated: missing </body>"
    inline = re.findall(r"<script(?![^>]*\bsrc=)[^>]*>(.*?)</script>", code, re.S | re.I)
    for i, js in enumerate(inline):
        if not js.strip():
            continue
        _put_file(container, f"/tmp/lint_{i}.js", js.encode("utf-8"))
        try:
            ec, out = container.exec_run(
                ["node", "--check", f"/tmp/lint_{i}.js"], stdout=True, stderr=True, tty=False, demux=False
            )
        except Exception:  # pragma: no cover - lint infra failure shouldn't fail the benchmark
            continue
        if ec != 0:
            txt = out.decode("utf-8", "replace") if isinstance(out, (bytes, bytearray)) else str(out)
            low = txt.lower()
            if ec == 127 or "command not found" in low or "not found" in low:
                continue
            return False, f"JS syntax error in inline script {i}: {txt.strip()[:300]}"
    return True, ""


def _tool_available(container, tool: str) -> bool:
    try:
        ec, _ = container.exec_run(["bash", "-c", f"command -v {shlex.quote(tool)} >/dev/null 2>&1"], stdout=True, stderr=True, tty=False, demux=False)
        return ec == 0
    except Exception:
        return False


def _lint_code(container, code: str, lang: str) -> tuple[bool | None, str]:
    """Run a language-appropriate syntax check inside the container.

    Returns ``(ok, error)``. A syntax error means the model's code is malformed
    or truncated (common when it burns its whole token budget mid-generation),
    so the benchmark must fail rather than grade a partial run. Compiled
    languages (go/rust/java/sql) are skipped: their compiler already fails the
    build when the code is broken.
    """
    if lang in ("html", "htm", "web"):
        return _lint_html_js(container, code)
    if lang in ("python", "py"):
        fname, check = "/tmp/lint.py", ["python3", "-m", "py_compile", "/tmp/lint.py"]
    elif lang in ("node", "js", "javascript"):
        if not _tool_available(container, "node"):
            return True, ""
        fname, check = "/tmp/lint.js", ["node", "--check", "/tmp/lint.js"]
    elif lang in ("bash", "sh"):
        if not _tool_available(container, "bash"):
            return True, ""
        fname, check = "/tmp/lint.sh", ["bash", "-n", "/tmp/lint.sh"]
    elif lang == "cpp":
        fname, check = "/tmp/lint.cpp", ["bash", "-c", "g++ -std=c++17 -fsyntax-only /tmp/lint.cpp"]
    elif lang in ("basic", "bas"):
        return None, ""
    elif lang in ("pascal", "pas"):
        fname, check = "/tmp/lint.pas", ["bash", "-c", "fpc -S2 -o/tmp/lint_pas /tmp/lint.pas >/dev/null 2>&1"]
    elif lang in ("typescript", "ts"):
        if not _tool_available(container, "tsc"):
            return True, ""
        fname = "/tmp/lint.ts"
        _put_file(container, "/tmp/ts_shim.d.ts", _TS_NODE_SHIM.encode("utf-8"))
        check = [
            "bash",
            "-c",
            "tsc --target ES2020 --module commonjs --noEmit --skipLibCheck "
            "/tmp/lint.ts /tmp/ts_shim.d.ts >/tmp/tsc_lint.log 2>&1 "
            "|| { cat /tmp/tsc_lint.log; exit 1; }",
        ]
    elif lang in ("yaml", "yml"):
        fname, check = (
            "/tmp/lint.yaml",
            ["bash", "-c", "python3 -c \"import yaml,sys; yaml.safe_load(open('/tmp/lint.yaml'))\" >/dev/null 2>&1"],
        )
    elif lang == "terraform":
        fname, check = (
            "/tmp/lint.tf",
            [
                "bash",
                "-c",
                "python3 -c \"import sys; s=open('/tmp/lint.tf').read(); assert s.count('{')==s.count('}'), 'unbalanced braces'; assert 'resource' in s or 'variable' in s or 'provider' in s, 'no terraform blocks'\" >/dev/null 2>&1",
            ],
        )
    elif lang == "rpm":
        fname, check = "/tmp/lint.spec", ["bash", "-c", "rpmspec -P /tmp/lint.spec >/dev/null 2>&1"]
    else:
        return True, ""
    _put_file(container, fname, code.encode("utf-8"))
    try:
        ec, out = container.exec_run(check, stdout=True, stderr=True, tty=False, demux=False)
    except Exception:  # pragma: no cover - lint infra failure shouldn't fail the benchmark
        return True, ""
    if ec == 0:
        return True, ""
    txt = out.decode("utf-8", "replace") if isinstance(out, (bytes, bytearray)) else str(out)
    low = txt.lower()
    if ec == 127 or "command not found" in low or "not found" in low:
        return True, ""
    return False, txt.strip()[:300]


def _collect_web_js_errors(output: str, limit: int = 10) -> list[str]:
    errs: list[str] = []
    for line in (output or "").splitlines():
        low = line.lower()
        if "dbus" in low or "gpu" in low or "gl_" in low or "fontconfig" in low:
            continue
        if any(marker in low for marker in _WEB_JS_ERROR_MARKERS):
            s = line.strip()[:300]
            if s and s not in errs:
                errs.append(s)
            if len(errs) >= limit:
                break
    return errs


def _find_web_js_error(output: str) -> str | None:
    """Return the first line of chromium stderr that looks like a real JS error.

    Chromium logs page console/JS errors to stderr when run with
    ``--enable-logging=stderr``. Ignore the dbus/GL noise that headless
    chromium always prints; only genuine JS failures (Uncaught, ReferenceError,
    failed resource loads, "three is not defined", etc.) are treated as a
    broken game.
    """
    errs = _collect_web_js_errors(output, limit=1)
    return errs[0] if errs else None


_CODE_FIRST_LINE_STARTERS = {
    "python": ("import ", "from ", "def ", "class ", "async def", "if __name__", "#!/", "@"),
    "html": ("<!doctype", "<html", "<head", "<script", "<style", "<body", "<!--"),
    "javascript": ("const ", "let ", "var ", "function ", "import ", "export ", "require(", "//", "'use strict'"),
    "node": ("const ", "let ", "var ", "function ", "import ", "export ", "require(", "//", "'use strict'", "#!/"),
    "typescript": ("const ", "let ", "var ", "function ", "import ", "export ", "require(", "//"),
    "rust": ("use ", "fn ", "mod ", "struct ", "enum ", "#!["),
    "go": ("package ", "import ", "import (", "func ", "//"),
    "cpp": ("#include", "int main", "using namespace", "class ", "//"),
    "c": ("#include", "int main", "void ", "//"),
}
_DEFAULT_CODE_STARTERS = _CODE_FIRST_LINE_STARTERS["python"]


def _block_starts_like_code(block: str, lang: str) -> bool:
    """Heuristic: does a fenced block's first non-empty line look like real code for ``lang``?

    Used to prefer executable code blocks over plan/reasoning snippets that some
    models wrap in fences.
    """
    starters = _CODE_FIRST_LINE_STARTERS.get(lang.lower(), _DEFAULT_CODE_STARTERS)
    for line in block.splitlines():
        stripped = line.strip().lower()
        if not stripped:
            continue
        return stripped.startswith(starters)
    return False


# Rust `use` imports name a crate/module path (`use x11rb::...;`), never an
# English sentence: a bare startswith("use ") would also match prose like
# "use the arrow keys...". Require a path separator, brace, alias, or the
# trailing semicolon so only real imports anchor the start of extracted code.
_RUST_USE_RE = re.compile(r"^use\s+[a-z_][\w:]*(\s*::|;|\s*\{|\s+as\s+)")


def extract_clean_code(text: str, lang: str = "python") -> str:
    """Extract pure, executable code from an LLM response.

    1. Removes <think>/<thinking> reasoning tags.
    2. Extracts from markdown code fences if present (```python, ```js, etc.),
       preferring blocks whose first line looks like real code over fenced
       plan/reasoning snippets.
    3. Handles truncated fences (generation hit the token cap before the
       closing ```) by taking content from the last fence marker to EOF.
    4. Strips conversational prose preambles and postambles if no fences exist,
       using strict syntax indicators so reasoning/markdown prose is never
       mistaken for code.
    5. Preserves legitimate code comments (#, //, /* */, docstrings).
    """
    if not text:
        return ""

    # 1. Strip think blocks
    cleaned = re.sub(r"<think[^>]*>[\s\S]*?</think[^>]*>", "", text, flags=re.IGNORECASE).strip()

    # 2. Check for markdown code fences (complete pairs only)
    fence_patterns = [
        rf"```(?:{lang}|{lang.lower()}|python3|py|javascript|js|node|html|htm|web|cpp|c\+\+|c|kotlin|java|sql|bash|sh|basic|bas|pascal|pas|typescript|ts|yaml|yml|terraform|hcl|spec|rpm)?\s*\n([\s\S]*?)```",
        r"```[\w+-]*\s*\n([\s\S]*?)```",
        r"```([\s\S]*?)```",
    ]
    for pat in fence_patterns:
        matches = re.findall(pat, cleaned, flags=re.IGNORECASE)
        if not matches:
            continue
        # Prefer blocks that start like real code for this language (some models
        # fence their planning notes before the actual implementation).
        coded = [m for m in matches if _block_starts_like_code(m, lang)]
        best = max(coded or matches, key=len)
        if best.strip():
            return textwrap.dedent(best).strip()

    # 2b. Truncated final fence: generation hit the token cap before the closing
    # ``` arrived (common on long game outputs at n_predict caps like 8000).
    # Take everything after the last opening fence marker to EOF.
    trunc = re.search(r"```[\w+-]*[ \t]*\r?\n([\s\S]+)$", cleaned)
    if trunc and len(trunc.group(1).strip().splitlines()) >= 3:
        return textwrap.dedent(trunc.group(1)).strip()

    # 3. Clean leading/trailing non-code lines if no markdown code fences.
    # Strict syntax-only indicators: loose ones like "#", "for ", "while ",
    # "const " matched markdown headings and reasoning bullets, injecting
    # thinking prose into extracted code (seen as lint.py SyntaxErrors).
    lines = cleaned.splitlines()
    start_idx = 0
    code_indicators = (
        "import ",
        "from ",
        "def ",
        "class ",
        "async def",
        "if __name__",
        "#!/",
        "#include",
        "use std::",
        "fn main(",
        "pub fn",
        "<!doctype",
        "<html",
        "<script",
        "<style",
        "function ",
        "require(",
        "'use strict'",
        "package ",
        "public class",
        "using namespace",
        "impl ",
        "extern crate",
    )
    for idx, line in enumerate(lines):
        stripped = line.strip().lower()
        if not stripped:
            continue
        if any(stripped.startswith(ind) for ind in code_indicators):
            start_idx = idx
            break
        if _RUST_USE_RE.match(stripped):
            start_idx = idx
            break
        if any(
            stripped.startswith(lead)
            for lead in (
                "here is",
                "here's",
                "sure",
                "below is",
                "this is",
                "the following",
                "certainly",
                "okay",
            )
        ):
            continue

    end_idx = len(lines)
    for idx in range(len(lines) - 1, start_idx - 1, -1):
        stripped = lines[idx].strip().lower()
        if not stripped:
            continue
        if any(
            stripped.startswith(sign)
            for sign in (
                "hope this",
                "let me know",
                "feel free",
                "this code",
                "explanation:",
                "note:",
                "in this code",
            )
        ):
            end_idx = idx
        else:
            break

    extracted = "\n".join(lines[start_idx:end_idx]).strip()
    return textwrap.dedent(extracted).strip() if extracted else cleaned.strip()


def _put_file(container, path: str, data: bytes) -> None:
    tar_bytes = io.BytesIO()
    with tarfile.open(fileobj=tar_bytes, mode="w") as tf:
        info = tarfile.TarInfo(name=os.path.basename(path))
        info.size = len(data)
        tf.addfile(info, io.BytesIO(data))
    container.put_archive("/tmp", tar_bytes.getvalue())


def _read_file(container, path: str) -> bytes | None:
    try:
        stream, _ = container.get_archive(path)
        with io.BytesIO() as buf:
            for chunk in stream:
                buf.write(chunk)
            buf.seek(0)
            with tarfile.open(fileobj=buf) as tf:
                member = tf.getmembers()[0]
                ef = tf.extractfile(member)
                return ef.read() if ef is not None else None
    except Exception:
        return None


_CLI_FIXTURE_LANGS = {
    "bash_backup_rotate": ("bash", "sh"),
    "bash_csv_sums": ("bash", "sh"),
    "bash_health_loop": ("bash", "sh"),
    "net_http_client": ("python", "py"),
    "net_echo_server": ("python", "py"),
    "bas_grade_calc": ("basic", "bas"),
}
_BASIC_STDIN = {
    "bas_guess_game": "".join(f"{n}\n" for n in range(1, 101)),
    "bas_fibonacci": "8\n",
}
CLI_FIXTURE_TEST_IDS = frozenset(_CLI_FIXTURE_LANGS) | frozenset(_BASIC_STDIN)
_CLI_FIXTURE_RUNNER = r'''
import http.server
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import tarfile
import tempfile
import threading
import time


def execute(command, args=(), stdin="", expected=0):
    completed = subprocess.run(command + list(args), input=stdin, text=True,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=15)
    print(completed.stdout, end="", flush=True)
    assert completed.returncode == expected, f"expected exit {expected}, got {completed.returncode}"
    return completed.stdout


def backup(command, root):
    source, dest = root / "source files", root / "backup files"
    source.mkdir()
    payload = source / "sample.txt"
    payload.write_text("fixture backup contents\n")
    output = execute(command, (str(source), str(dest)))
    assert "Backup complete:" in output, "missing backup success message"
    archives = list(dest.glob("backup-*.tar.gz"))
    assert len(archives) == 1, "expected one archive in newly created destination"
    archive = archives[0]
    assert re.fullmatch(r"backup-\d{8}-\d{6}\.tar\.gz", archive.name), "invalid archive name"
    with tarfile.open(archive) as bundle:
        members = [m for m in bundle.getmembers() if m.isfile() and m.name.endswith("sample.txt")]
        assert len(members) == 1, "source file missing from backup"
        assert bundle.extractfile(members[0]).read() == payload.read_bytes(), "backup content mismatch"
    archive.unlink()
    old = []
    for i in range(7):
        path = dest / f"backup-20000101-00000{i}.tar.gz"
        with tarfile.open(path, "w:gz") as bundle:
            bundle.add(payload, arcname="sample.txt")
        os.utime(path, (946684800 + i, 946684800 + i))
        old.append(path)
    execute(command, (str(source), str(dest)))
    remaining = set(dest.glob("backup-*.tar.gz"))
    assert len(remaining) == 5 and set(old[3:]) <= remaining, "rotation did not retain newest five"
    failure = execute(command, (str(root / "missing source"), str(dest)), expected=1)
    assert "Backup failed" in failure, "missing tar failure diagnostic"


def csv_sums(command, root):
    path = root / "numeric data.csv"
    path.write_text("name,a,b,c\nalpha,2,3\nbeta,-1,4,8\ngamma,5.5,,2\n")
    output = execute(command, (str(path),))
    totals = {int(n): float(v) for n, v in re.findall(r"Column\s+(\d+)\s+total:\s*([-+\d.eE]+)", output)}
    assert totals == {2: 6.5, 3: 7.0, 4: 10.0}, f"incorrect column totals: {totals}"
    failure = execute(command, (str(root / "missing.csv"),), expected=1)
    assert failure.strip(), "missing file error diagnostic"


def http_fixture(command, test_id):
    body = b"alpaca local HTTP fixture\n" + b"0123456789" * 40
    requests = []
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            requests.append(self.path)
            status = 503 if self.path == "/down" or (self.path == "/retry" and requests.count("/retry") < 3) else 200
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        def log_message(self, *args):
            pass
    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_port}"
    try:
        if test_id == "net_http_client":
            output = execute(command, stdin=url + "/body\n")
            assert requests == ["/body"], "client did not fetch local endpoint"
            assert re.search(r"\b200\b", output), "missing HTTP status"
            assert re.search(rf"\b{len(body)}\b", output), "incorrect body length"
            assert body[:300].decode() in output, "missing body preview"
        else:
            output = execute(command, (url + "/retry",))
            assert requests == ["/retry"] * 3, "expected two failures then success"
            assert "Endpoint is healthy" in output, "missing healthy message"
            assert re.findall(r"Attempt\s+(\d+):\s*HTTP\s+(\d+)", output) == [
                ("1", "503"), ("2", "503"), ("3", "200")], "incorrect attempt reporting"
            requests.clear()
            output = execute(command, (url + "/down",), expected=1)
            assert requests == ["/down"] * 5, "expected exactly five failed attempts"
            assert "Endpoint is DOWN" in output, "missing DOWN message"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def echo_server(command, root):
    with (root / "server.log").open("w+") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            deadline = time.monotonic() + 5
            connection = None
            while connection is None and time.monotonic() < deadline:
                assert process.poll() is None, "echo server exited before accepting clients"
                try:
                    connection = socket.create_connection(("127.0.0.1", 9000), timeout=0.2)
                except OSError:
                    time.sleep(0.05)
            assert connection is not None, "echo server never listened on localhost:9000"
            for index in range(2):
                if index:
                    connection = socket.create_connection(("127.0.0.1", 9000), timeout=2)
                with connection:
                    connection.settimeout(2)
                    for payload in (b"echo fixture\x00\xff", b"second message\n" * 40):
                        connection.sendall(payload)
                        received = b""
                        while len(received) < len(payload):
                            chunk = connection.recv(len(payload) - len(received))
                            assert chunk, "echo connection closed prematurely"
                            received += chunk
                        assert received == payload, "echoed bytes differ"
            process.send_signal(signal.SIGINT)
            assert process.wait(timeout=3) == 0, "echo server did not exit cleanly on KeyboardInterrupt"
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=2)
            log.seek(0)
            print(log.read(), end="", flush=True)


def basic_grade(command):
    for score, grade in ((95, "A"), (85, "B"), (75, "C"), (65, "D"), (55, "F")):
        output = execute(command, stdin=f"{score}\n")
        assert re.search(rf"Score:\s*{score}(?:\.0+)?\s+Grade:\s*{grade}\b", output), "incorrect grade"
    output = execute(command, stdin="-1\n101\n85\n")
    assert output.lower().count("invalid score") >= 2, "invalid scores not rejected"
    assert re.search(r"Grade:\s*B\b", output), "did not recover after invalid scores"


def main():
    test_id, command = sys.argv[1], json.loads(sys.argv[2])
    with tempfile.TemporaryDirectory(prefix="alpaca-fixture-") as directory:
        root = Path(directory)
        os.chdir(root)
        if test_id == "bash_backup_rotate":
            backup(command, root)
        elif test_id == "bash_csv_sums":
            csv_sums(command, root)
        elif test_id in ("bash_health_loop", "net_http_client"):
            http_fixture(command, test_id)
        elif test_id == "net_echo_server":
            echo_server(command, root)
        elif test_id == "bas_grade_calc":
            basic_grade(command)
        else:
            raise ValueError("unknown execution fixture")
    print("CLI fixture behavior passed", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"CLI fixture failed: {error}", file=sys.stderr, flush=True)
        sys.exit(1)
'''


def run_code_once(
    code: str,
    lang: str = "python",
    timeout: int = 30,
    ui: bool = False,
    test_id: str | None = None,
    framework: str | None = None,
) -> dict[str, Any]:
    """Execute ``code`` once and capture the result.

    Returns a dict with keys: ``ran`` (bool|None), ``exit_code`` (int|None),
    ``output`` (str), ``error`` (str), ``lang`` (str), and ``screenshot``
    (base64 str, only for UI/web runs that captured a frame).

    ``lang="web"`` (or ``"html"``/``"htm"``) renders the response with
    headless Chromium and screenshots it, so HTML5/Canvas/WebGL/three.js
    games are graded on a real render rather than a blank frame.
    """
    result: dict[str, Any] = {
        "ran": None,
        "exit_code": None,
        "output": "",
        "error": "",
        "lang": lang,
        "screenshot": None,
        "lint_passed": True,
    }
    if test_id in _CLI_FIXTURE_LANGS and (ui or lang not in _CLI_FIXTURE_LANGS[test_id]):
        result.update(ran=False, exit_code=1, error="execution fixture incompatible with language/UI mode")
        return result
    try:
        import docker
    except Exception as e:  # pragma: no cover - environment dependent
        result["error"] = f"docker unavailable: {e}"
        return result

    cleaned_code = extract_clean_code(code, lang)
    if not cleaned_code:
        result["ran"] = False
        result["exit_code"] = 1
        result["error"] = "no executable code found in response"
        return result

    if lang in ("python", "py"):
        static_issues = check_python_static_bugs(cleaned_code)
        if static_issues:
            result["lint_passed"] = False
            result["ran"] = False
            result["exit_code"] = 1
            result["static_issues"] = static_issues[:10]
            result["error"] = "Static check failed (hidden runtime crash):\n" + "\n".join(static_issues[:8])
            return result

    if lang in ("python", "py"):
        ext, bin_ = "py", "python3"
        cmd = [bin_, f"/tmp/code.{ext}"]
    elif lang in ("node", "js", "javascript"):
        ext, bin_ = "js", "node"
        cmd = [bin_, f"/tmp/code.{ext}"]
    elif lang in ("html", "htm", "web"):
        ext, bin_ = "html", "chromium"
        cmd = ["bash", "/tmp/render_web.sh"]
    elif lang == "cpp":
        ext, bin_ = "cpp", "g++"
        cmd = ["bash", "-c", "g++ -std=c++17 -O2 -o /tmp/a.out /tmp/code.cpp -lX11 -lasound && /tmp/a.out"]
    elif lang == "c":
        ext, bin_ = "c", "gcc"
        cmd = ["bash", "-c", "gcc -std=gnu11 -O2 -o /tmp/a.out /tmp/code.c -lm && /tmp/a.out"]
    elif lang == "go":
        ext, bin_ = "go", "go"
        cmd = ["bash", "-c", "cd /tmp && GO111MODULE=off go build -o /tmp/a.out code.go && /tmp/a.out"]
    elif lang == "rust":
        ext, bin_ = "rs", "rustc"
        cmd = ["bash", "-c", "rustc -O -o /tmp/a.out /tmp/code.rs && /tmp/a.out"]
    elif lang == "java":
        ext, bin_ = "java", "javac"
        match = re.search(r"public\s+class\s+([A-Za-z0-9_$]+)", code)
        class_name = match.group(1) if match else "Main"
        cmd = [
            "bash",
            "-c",
            f"cd /tmp && cp code.java {class_name}.java && javac {class_name}.java && java {class_name}",
        ]
    elif lang == "sql":
        ext, bin_ = "sql", "sqlite3"
        cmd = ["bash", "-c", "sqlite3 :memory: < /tmp/code.sql"]
    elif lang in ("bash", "sh"):
        ext, bin_ = "sh", "bash"
        cmd = ["bash", "/tmp/code.sh"]
    elif lang in ("basic", "bas"):
        ext, bin_ = "bas", "yabasic"
        cmd = ["yabasic", "/tmp/code.bas"]
    elif lang in ("pascal", "pas"):
        ext, bin_ = "pas", "fpc"
        cmd = [
            "bash",
            "-c",
            "cd /tmp && fpc -S2 -o/tmp/pascal_out code.pas >/tmp/fpc_build.log 2>&1 && /tmp/pascal_out",
        ]
    elif lang in ("typescript", "ts"):
        ext, bin_ = "ts", "tsc"
        cmd = [
            "bash",
            "-c",
            "cd /tmp && tsc --target ES2020 --module commonjs --skipLibCheck "
            "code.ts ts_shim.d.ts >/tmp/tsc_build.log 2>&1 && node /tmp/code.js",
        ]
    elif lang in ("yaml", "yml"):
        ext, bin_ = "yaml", "python3"
        cmd = ["bash", "-c", "python3 -c \"import yaml,sys; yaml.safe_load(open('/tmp/code.yaml')); print('YAML OK')\""]
    elif lang == "terraform":
        ext, bin_ = "tf", "python3"
        cmd = [
            "bash",
            "-c",
            "python3 -c \"import sys; s=open('/tmp/code.tf').read(); print('terraform config OK, bytes=', len(s))\"",
        ]
    elif lang == "rpm":
        ext, bin_ = "spec", "rpmspec"
        cmd = ["bash", "-c", "rpmspec -P /tmp/code.spec"]
    else:
        result["error"] = f"unsupported language for execution: {lang}"
        return result

    client = None
    container = None
    # Toolchain RSS: bare rustc/go builds fit in 256m, but a cargo offline
    # build (x11rb+rodio) and a Go module build need headroom. One-shot
    # containers on a 30GB host: 2g/1g caps are still tightly bounded.
    grade_mem = "2g" if lang == "rust" else ("1g" if lang == "go" else "256m")
    try:
        client = docker.DockerClient(base_url="unix:///var/run/docker.sock")
        container = client.containers.run(
            SANDBOX_IMAGE,
            command=["sleep", "300"],
            detach=True,
            tty=False,
            stdin_open=True,
            network_mode="none",
            mem_limit=grade_mem,
            pids_limit=1024 if ui else 128,
            user="sandbox",
            working_dir="/tmp",
            name=f"alpaca-grade-{uuid.uuid4().hex[:8]}",
            remove=False,
        )

        # Syntax gate: reject truncated/malformed code BEFORE running it, so a
        # token-budget cutoff (unclosed </script>, missing </html>, invalid JS)
        # fails the benchmark instead of grading a broken partial render.
        lint_ok, lint_err = _lint_code(container, cleaned_code, lang)
        result["lint_passed"] = lint_ok
        if lint_ok is False:
            result["ran"] = False
            result["exit_code"] = 1
            result["error"] = f"syntax/lint error: {lint_err}"
            return result

        if ui:
            if lang in ("html", "htm", "web"):
                return _run_web_ui(container, cleaned_code, timeout, result, test_id=test_id)
            # Native compiled GUI: build AND run under Xvfb. The bare
            # toolchain command never opens a window (blank frame, false
            # fail), and single-file go/rust builds cannot resolve GUI
            # crates - scaffold the offline module/cargo project first.
            # The build runs in the FOREGROUND inside _run_ui (a cold cargo
            # build takes minutes; backgrounding it would screenshot an
            # empty display while the compiler is still running).
            launch = None
            build = None
            if lang == "cpp":
                build = (
                    _cpp_build_sh("/tmp/code.cpp", "/tmp/a.out", "/tmp/cpp_build.log"),
                    "/tmp/cpp_build.log",
                    "/tmp/a.out",
                )
                launch = "/tmp/a.out"
            elif lang == "go":
                build = (
                    _go_build_sh("/tmp/code.go", "/tmp/a.out"),
                    "/tmp/go_build.log",
                    "/tmp/a.out",
                )
                launch = "/tmp/a.out"
            elif lang == "rust":
                build = (
                    _rust_build_sh("/tmp/code.rs"),
                    "/tmp/cargo_build.log",
                    _rust_bin(),
                )
                launch = _rust_bin()
            elif lang == "c":
                if framework == "lvgl":
                    build = (
                        _lvgl_build_sh("/tmp/code.c", "/tmp/a.out", "/tmp/lvgl_build.log"),
                        "/tmp/lvgl_build.log",
                        "/tmp/a.out",
                    )
                else:
                    build = (
                        _c_build_sh("/tmp/code.c", "/tmp/a.out", "/tmp/c_build.log"),
                        "/tmp/c_build.log",
                        "/tmp/a.out",
                    )
                launch = "/tmp/a.out"
            return _run_ui(container, cleaned_code, ext, bin_, timeout, result, launch=launch, build=build)

        if lang in ("html", "htm", "web"):
            return _run_web_ui(container, cleaned_code, timeout, result, test_id=test_id)

        _put_file(container, f"/tmp/code.{ext}", cleaned_code.encode("utf-8"))
        if lang in ("typescript", "ts"):
            # The lint gate writes this too; write it again so a build never
            # depends on the lint step having run.
            _put_file(container, "/tmp/ts_shim.d.ts", _TS_NODE_SHIM.encode("utf-8"))

        # Pipe sample input to CLI programs that read stdin (interactive
        # games call input()/readline; without this they crash with EOFError
        # because exec_run attaches no stdin).
        stdin_redirect = lang not in ("sql",)
        if test_id in _CLI_FIXTURE_LANGS:
            _put_file(container, "/tmp/cli_fixture.py", _CLI_FIXTURE_RUNNER.encode("utf-8"))
            cmd = ["python3", "/tmp/cli_fixture.py", test_id, json.dumps(cmd)]
        elif stdin_redirect:
            stdin = _BASIC_STDIN.get(test_id or "", _SAMPLE_STDIN) if lang in ("basic", "bas") else _SAMPLE_STDIN
            _put_file(container, "/tmp/stdin.txt", stdin.encode("utf-8"))
            if cmd[0] == "bash" and cmd[1] == "-c":
                cmd = ["bash", "-c", f"{cmd[2]} < /tmp/stdin.txt"]
            else:
                cmd = ["bash", "-c", f"{shlex.join(cmd)} < /tmp/stdin.txt"]

        holder: dict = {}

        def _exec():
            try:
                ec, out = container.exec_run(
                    cmd,
                    stdout=True,
                    stderr=True,
                    tty=False,
                    demux=False,
                )
                holder["exit_code"] = ec
                holder["output"] = out.decode("utf-8", "replace") if isinstance(out, (bytes, bytearray)) else str(out)
            except Exception as e:  # pragma: no cover - runtime dependent
                holder["error"] = str(e)

        t = threading.Thread(target=_exec, daemon=True)
        t.start()
        t.join(timeout)
        if t.is_alive():
            result["ran"] = False
            result["exit_code"] = 124
            result["error"] = "execution timed out"
            return result

        result["exit_code"] = holder.get("exit_code")
        result["output"] = holder.get("output", "")
        result["error"] = holder.get("error", "")
        result["ran"] = result["exit_code"] == 0
        return result
    except Exception as e:  # pragma: no cover - runtime dependent
        result["error"] = str(e)
        return result
    finally:
        with contextlib.suppress(Exception):
            if container is not None:
                container.remove(force=True)
        with contextlib.suppress(Exception):
            if client is not None:
                client.close()


# Markers (any language) of a program that serves its UI over HTTP instead of
# opening a desktop window. Such programs paint nothing under Xvfb, so the
# grader must load the served page in Chromium rather than screenshot X.
_HTTP_SERVER_MARKERS = (
    ".listen(",
    "listen(",
    "http.server",
    "net/http",
    "createserver",
    "tcplistener",
    "tcp listener",
    "serve_forever",
    "app.run(",
    "httpserver",
)


def _looks_like_http_server(code: str) -> bool:
    """True when the program serves its UI over HTTP (any language)."""
    low = (code or "").lower()
    return any(m in low for m in _HTTP_SERVER_MARKERS)


def _http_server_port(code: str) -> int:
    """Port the program serves on (default 8080)."""
    for line in (code or "").splitlines():
        low = line.lower()
        if any(k in low for k in ("listen", "port", "serve", "bind")):
            for m in re.finditer(r"(?<!\d)(\d{4,5})(?!\d)", line):
                port = int(m.group(1))
                if 1024 <= port <= 65535:
                    return port
    return 8080


def _ui_launch_shell(code: str, lang: str, ext: str, bin_: str) -> str:
    """Shell command that starts a UI program (desktop window or HTTP server).

    Unlike the bare ``{bin_} /tmp/code.{ext}`` invocation, compiled languages
    are built first and the resulting binary is executed - running only the
    toolchain (``go`` with no subcommand, a bare ``rustc``/``g++`` compile)
    never starts the program and grades a blank frame.
    """
    if lang == "go":
        return "cd /tmp && GO111MODULE=off go build -o /tmp/a.out code.go && /tmp/a.out"
    if lang == "rust":
        return "rustc -O -o /tmp/a.out /tmp/code.rs && /tmp/a.out"
    if lang == "cpp":
        return "g++ -std=c++17 -O2 -o /tmp/a.out /tmp/code.cpp && /tmp/a.out"
    if lang == "java":
        match = re.search(r"public\s+class\s+([A-Za-z0-9_$]+)", code)
        class_name = match.group(1) if match else "Main"
        return f"cd /tmp && cp code.java {class_name}.java && javac {class_name}.java && java {class_name}"
    return f"{bin_} /tmp/code.{ext}"


def _http_ready_shell(port: int) -> str:
    return (
        "READY=0\n"
        "for i in $(seq 1 20); do\n"
        "  kill -0 $SRV_PID 2>/dev/null || break\n"
        f"  if (echo > /dev/tcp/localhost/{port}) >/dev/null 2>&1; then READY=1; break; fi\n"
        "  sleep 0.5\n"
        "done\n"
    )


def _http_capture_shell(port: int, timeout: int) -> str:
    capture_delay = max(2, min(timeout - 3, 8))
    return (
        f"timeout {timeout} chromium --headless --no-sandbox --disable-gpu "
        "--disable-dev-shm-usage --hide-scrollbars --force-device-scale-factor=1 "
        "--enable-logging=stderr --window-size=1024,768 --screenshot=/tmp/out.png "
        f"--virtual-time-budget={capture_delay * 1000} http://localhost:{port}/ "
        ">>/tmp/ui_stdout.txt 2>&1\n"
        "exit $?\n"
    )


_PLAY_PYGAME_PATH = Path(os.path.join(os.path.dirname(__file__), "tools", "play_pygame.py"))


def _is_pygame_code(ext: str, code: str) -> bool:
    """Return True when ``code`` is a Python pygame program with a game loop.

    Minimal setup code that only imports pygame and sets a display mode is not
    considered a pygame game for the purpose of diverting to the headless UI path;
    the normal Xvfb UI flow should handle it so that screenshot assertions (e.g.
    ``Xvfb :99``) can fire.
    """
    if ext not in ("py", "python"):
        return False
    # Minimal setup-only code: just import + display set_mode, no game loop.
    if any(tok in code for tok in ("import pygame", "from pygame", "pygame.")):
        # Require at least one actual game-loop pattern so that bare display
        # initialisation without a loop is not classified as a pygame game.
        game_loop_toks = (
            "pygame.event.pump",
            "pygame.display.flip",
            "pygame.display.update",
            "clock.tick",
            "while True",
            "for i in range",
        )
        if not any(tok in code for tok in game_loop_toks):
            return False
    return True


def _parse_play_pygame_result(output: str) -> dict[str, Any] | None:
    """Extract the trailing JSON report printed by ``tools/play_pygame.py``."""
    for line in reversed((output or "").splitlines()):
        stripped = line.strip()
        if not (stripped.startswith("{") and stripped.endswith("}")):
            continue
        try:
            data = json.loads(stripped)
        except Exception:
            continue
        if isinstance(data, dict) and {"frames", "moving", "error"} <= data.keys():
            return data
    return None


def _run_pygame_ui(
    container,
    code: str,
    timeout: int,
    result: dict[str, Any],
) -> dict[str, Any]:
    """Run a Python pygame game via ``tools/play_pygame.py`` headless."""
    if not _PLAY_PYGAME_PATH.exists():
        result["ran"] = False
        result["ui_rendered"] = False
        result["error"] = f"missing pygame player script: {_PLAY_PYGAME_PATH}"
        return result

    needs_gl = "OPENGL" in code
    play_wall_s = min(55.0, max(5.0, float(timeout) - 5.0))
    if needs_gl:
        display_setup = (
            "Xvfb :99 -screen 0 1024x768x24 >/dev/null 2>&1 &\n"
            "XVFB_PID=$!\n"
            f"{_XVFB_WAIT}"
            "export DISPLAY=:99\n"
        )
        display_teardown = "kill -9 $XVFB_PID 2>/dev/null || true\n"
    else:
        display_setup = "export SDL_VIDEODRIVER=dummy\n"
        display_teardown = ""

    wrapper = (
        "#!/bin/bash\n"
        "export SDL_AUDIODRIVER=dummy\n"
        f"{display_setup}"
        f"{_AUDIO_GRADE_SETUP}"
        f"python3 /tmp/play_pygame.py /tmp/code.py /tmp/out --max-wall-s {play_wall_s:.1f} >/tmp/ui_stdout.txt 2>&1\n"
        "PLAY_EC=$?\n"
        "echo $PLAY_EC > /tmp/app_exit_code\n"
        "for SHOT in /tmp/out-900.png /tmp/out-500.png /tmp/out-240.png /tmp/out-30.png; do\n"
        '  if [ -f "$SHOT" ]; then cp "$SHOT" /tmp/out.png; break; fi\n'
        "done\n"
        "kill $PAREC_PID 2>/dev/null || true\n"
        f"{display_teardown}"
        "exit $PLAY_EC\n"
    )

    _put_file(container, "/tmp/play_pygame.py", _PLAY_PYGAME_PATH.read_bytes())
    _put_file(container, "/tmp/code.py", code.encode("utf-8"))
    _put_file(container, "/tmp/run_ui.sh", wrapper.encode("utf-8"))

    holder: dict[str, Any] = {}

    def _exec() -> None:
        try:
            ec, out = container.exec_run(
                ["timeout", "--kill-after=2", str(timeout), "bash", "/tmp/run_ui.sh"],
                stdout=True,
                stderr=True,
                tty=False,
                demux=False,
            )
            holder["exit_code"] = ec
            holder["output"] = out.decode("utf-8", "replace") if isinstance(out, (bytes, bytearray)) else str(out)
        except Exception as e:  # pragma: no cover - runtime dependent
            holder["error"] = str(e)

    t = threading.Thread(target=_exec, daemon=True)
    t.start()
    t.join(timeout + 5)
    if t.is_alive():
        result["exit_code"] = 124
        result["error"] = "Pygame UI execution timed out"
        result["timed_out"] = True
        result["ran"] = False
        result["ui_rendered"] = False
        return result

    raw_out = _read_file(container, "/tmp/ui_stdout.txt") or b""
    result["output"] = raw_out.decode("utf-8", "replace") if isinstance(raw_out, (bytes, bytearray)) else str(raw_out)
    png = _read_file(container, "/tmp/out.png")
    if png:
        result["screenshot"] = base64.b64encode(png).decode("ascii")
    result["exit_code"] = holder.get("exit_code")
    result["error"] = holder.get("error", "")

    play_info = _parse_play_pygame_result(result["output"])
    if play_info is not None:
        result["frames"] = play_info.get("frames", 0)
        result["moving"] = play_info.get("moving", 0)
        result["ended"] = bool(play_info.get("ended", False))
        play_err = str(play_info.get("error") or "").strip()
        if play_info.get("timed_out"):
            result["timed_out"] = True
    else:
        play_err = ""

    if png is not None:
        try:
            rendered = _screenshot_has_content(png)
        except Exception:  # pragma: no cover - guard against image decode surprises
            rendered = True
        result["ui_rendered"] = rendered
        result["ran"] = rendered
    else:
        result["ui_rendered"] = False
        result["ran"] = result["exit_code"] == 0 and not play_err and play_info is not None

    if play_err:
        result["ran"] = False
        result["gameplay_crash"] = True
        result["error"] = "Crashed during interactive gameplay smoke test:\n" + play_err[-2000:]
    elif result.get("exit_code") not in (0, None) and not result.get("error"):
        tail = (result["output"] or "").strip()[-2000:]
        result["ran"] = False
        result["gameplay_crash"] = True
        result["error"] = "Crashed during interactive gameplay smoke test:\n" + tail

    audio_state = ((_read_file(container, "/tmp/audio_state") or b"").decode("utf-8", "replace")).strip()
    if audio_state == "ok":
        result["audio_rms"] = _audio_rms(_read_file(container, "/tmp/audio.raw") or b"")
        result["audio_present"] = result["audio_rms"] >= _AUDIO_PRESENT_RMS
        result["audio_error"] = ""
    else:
        result["audio_rms"] = 0.0
        result["audio_present"] = False
        result["audio_error"] = audio_state or "audio capture unavailable"
    return result


def _run_ui(
    container,
    code: str,
    ext: str,
    bin_: str,
    timeout: int,
    result: dict[str, Any],
    launch: str | None = None,
    build: tuple[str, str, str] | None = None,
) -> dict[str, Any]:
    """Launch ``code`` under Xvfb and capture a screenshot of the rendered UI.

    ``build`` is an optional ``(build_sh, build_log, binary)`` triple for
    compiled languages: the build runs in the foreground (a cold cargo build
    takes minutes - screenshotting before it finishes yields a false blank),
    its log tail lands in the run output, and ``test -x`` keeps a failed
    build from exec'ing a stale binary.
    """
    if _is_pygame_code(ext, code):
        return _run_pygame_ui(container, code, timeout, result)
    capture_delay = max(2, min(timeout - 3, 8))
    # Compiled languages must be built AND run; the bare toolchain command
    # never starts the program (no window opens, blank frame, false fail).
    start_cmd = launch or f"{bin_} /tmp/code.{ext}"
    if bin_ == "node":
        return _run_http_ui(container, code, ext, start_cmd, _http_server_port(code), timeout, result)
    if build is not None:
        build_sh, build_log, binary = build
        prelude = (
            ": > /tmp/ui_stdout.txt\n"
            f"{build_sh}\n"
            f"tail -5 {build_log} >>/tmp/ui_stdout.txt 2>/dev/null\n"
        )
        run_line = f"test -x {binary} && {start_cmd} >>/tmp/ui_stdout.txt 2>&1 &\n"
    else:
        prelude = ""
        run_line = f"{start_cmd} >/tmp/ui_stdout.txt 2>&1 &\n"
    compiled = ext in ("go", "rs", "cpp", "c")
    http_probe = ""
    if compiled:
        port = _http_server_port(code)
        http_probe = (
            "SRV_PID=$PY_PID\n"
            "trap 'kill -9 $SRV_PID $XVFB_PID $PAREC_PID 2>/dev/null' EXIT\n"
            f"{_http_ready_shell(port)}"
            'if [ "$READY" = "1" ]; then\n'
            "  touch /tmp/http_ui\n"
            "  if [ -f /usr/local/share/three.min.js ]; then cp /usr/local/share/three.min.js /tmp/three.min.js; fi\n"
            f"{_http_capture_shell(port, timeout)}"
            "fi\n"
        )
    gameplay_smoke = (
        "GAMEPLAY_CRASH=0\n"
        "if kill -0 $PY_PID 2>/dev/null; then\n"
        "  if command -v xdotool >/dev/null 2>&1; then\n"
        "    export DISPLAY=:99\n"
        "    WIN_ID=$(xdotool search --onlyvisible --name '' 2>/dev/null | head -n 1)\n"
        "    if [ -n \"$WIN_ID\" ]; then xdotool windowactivate --sync \"$WIN_ID\" >/dev/null 2>&1 || true; fi\n"
        "    xdotool key --clearmodifiers Return >/dev/null 2>&1 || true; sleep 0.2\n"
        "    xdotool key --clearmodifiers space >/dev/null 2>&1 || true; sleep 0.2\n"
        "    for K in Left Right Up Down w a s d space; do\n"
        "      xdotool key --clearmodifiers $K >/dev/null 2>&1 || true; sleep 0.2\n"
        "    done\n"
        "    sleep 0.3\n"
        "  fi\n"
        "fi\n"
        "if ! kill -0 $PY_PID 2>/dev/null; then\n"
        "  wait $PY_PID 2>/dev/null\n"
        "  APP_EC=$?\n"
        "  echo $APP_EC > /tmp/app_exit_code\n"
        "  if [ \"$APP_EC\" != \"0\" ]; then GAMEPLAY_CRASH=1; fi\n"
        "fi\n"
        "if [ \"$GAMEPLAY_CRASH\" = \"0\" ]; then\n"
        "  if grep -Eq 'Traceback \\(most recent call last\\):|panic:|panicked at|Segmentation fault|SIGSEGV|AddressSanitizer' /tmp/ui_stdout.txt 2>/dev/null; then\n"
        "    GAMEPLAY_CRASH=1\n"
        "    echo 1 > /tmp/app_exit_code\n"
        "  fi\n"
        "fi\n"
        "if [ \"$GAMEPLAY_CRASH\" = \"1\" ]; then\n"
        "  echo 1 > /tmp/gameplay_crash\n"
        "  tail -n 40 /tmp/ui_stdout.txt > /tmp/gameplay_crash_tail.txt 2>/dev/null || true\n"
        "fi\n"
    )
    wrapper = (
        "#!/bin/bash\n"
        "Xvfb :99 -screen 0 1024x768x24 >/dev/null 2>&1 &\n"
        "XVFB_PID=$!\n"
        f"{_XVFB_WAIT}"
        "export DISPLAY=:99\n"
        f"{prelude}"
        f"{_AUDIO_GRADE_SETUP}"
        f"{run_line}"
        "PY_PID=$!\n"
        f"{http_probe}"
        f"sleep {capture_delay}\n"
        "scrot -o /tmp/out.png 2>/dev/null\n"
        f"{gameplay_smoke}"
        "kill $PAREC_PID 2>/dev/null\n"
        "kill -9 $PY_PID 2>/dev/null\n"
        "kill -9 $XVFB_PID 2>/dev/null\n"
    )
    _put_file(container, "/tmp/code." + ext, code.encode("utf-8"))
    _put_file(container, "/tmp/run_ui.sh", wrapper.encode("utf-8"))
    holder: dict = {}

    def _exec():
        try:
            ec, out = container.exec_run(
                (["timeout", "--kill-after=2", str(timeout)] if compiled else []) + ["bash", "/tmp/run_ui.sh"],
                stdout=True,
                stderr=True,
                tty=False,
                demux=False,
            )
            holder["exit_code"] = ec
            holder["output"] = out.decode("utf-8", "replace") if isinstance(out, (bytes, bytearray)) else str(out)
        except Exception as e:  # pragma: no cover - runtime dependent
            holder["error"] = str(e)

    t = threading.Thread(target=_exec, daemon=True)
    t.start()
    t.join(timeout + 5)
    result["output"] = _read_file(container, "/tmp/ui_stdout.txt") or b""
    result["output"] = (
        result["output"].decode("utf-8", "replace") if isinstance(result["output"], bytes) else str(result["output"])
    )
    png = _read_file(container, "/tmp/out.png")
    if png:
        result["screenshot"] = base64.b64encode(png).decode("ascii")
    result["exit_code"] = holder.get("exit_code")
    result["error"] = holder.get("error", "")
    gameplay_crash = _read_file(container, "/tmp/gameplay_crash")
    gameplay_tail_b = _read_file(container, "/tmp/gameplay_crash_tail.txt") or b""
    gameplay_tail = gameplay_tail_b.decode("utf-8", "replace") if isinstance(gameplay_tail_b, (bytes, bytearray)) else str(gameplay_tail_b)
    if compiled and _read_file(container, "/tmp/http_ui") is not None:
        if t.is_alive():
            result["exit_code"] = 124
            result["error"] = "HTTP UI execution timed out"
        return _http_ui_result(result, png, _http_server_port(code))
    # A GUI app that launches and renders is a working UI. A blank/black frame
    # (instant crash, never-opened window) must NOT count as rendered: the
    # screenshot exists, but it contains no content to grade.
    if png is not None:
        try:
            rendered = _screenshot_has_content(png)
        except Exception:  # pragma: no cover - guard against image decode surprises
            rendered = True
        result["ui_rendered"] = rendered
        # The wrapper script backgrounds the app, so its exit code is always 0
        # regardless of whether the game itself crashed. Rendered content is
        # the only trustworthy success signal when a screenshot exists.
        result["ran"] = rendered
    else:
        result["ui_rendered"] = False
        result["ran"] = result["exit_code"] == 0
    if gameplay_crash is not None and str(gameplay_crash).strip() not in ("", "b''", "None") and gameplay_crash != b"":
        tail = (gameplay_tail or "").strip()
        if not tail:
            tail = ((result.get("output") or "").strip())[-2000:]
        result["ran"] = False
        result["gameplay_crash"] = True
        result["error"] = "Crashed during interactive gameplay smoke test:\n" + tail[-2000:]
    # Measured audio check (replaces the honor-system AUDIO prompt clause for
    # native apps): the wrapper records the null-sink monitor while the app
    # runs; RMS energy above _AUDIO_PRESENT_RMS means the game audibly played.
    audio_state = ((_read_file(container, "/tmp/audio_state") or b"").decode("utf-8", "replace")).strip()
    if audio_state == "ok":
        result["audio_rms"] = _audio_rms(_read_file(container, "/tmp/audio.raw") or b"")
        result["audio_present"] = result["audio_rms"] >= _AUDIO_PRESENT_RMS
        result["audio_error"] = ""
    else:
        result["audio_rms"] = 0.0
        result["audio_present"] = False
        result["audio_error"] = audio_state or "audio capture unavailable"
    return result



_WEB_ERROR_TRAP_JS = r"""
<script>
(function(){
  window.__alpacaErrors = [];
  function push(msg){
    try {
      var s = String(msg || 'unknown error');
      window.__alpacaErrors.push(s);
      var m = document.getElementById('__alpaca_error_marker__');
      if (!m) {
        m = document.createElement('div');
        m.id = '__alpaca_error_marker__';
        m.style.display = 'none';
        (document.documentElement || document.body || document.head).appendChild(m);
      }
      m.setAttribute('data-errors', JSON.stringify(window.__alpacaErrors.slice(0, 10)));
      console.error('[ALPACA_JS_ERROR] ' + s);
    } catch (e) {
      try { console.error('[ALPACA_JS_ERROR] ' + String(msg)); } catch (_) {}
    }
  }
  window.onerror = function(message, source, lineno, colno, error){
    var name = (error && error.name) ? error.name : 'Error';
    var msg = (error && error.message) ? error.message : message;
    push(name + ': ' + msg + ' @' + lineno + ':' + colno);
  };
  window.addEventListener('unhandledrejection', function(ev){
    var r = ev && ev.reason;
    var name = (r && r.name) ? r.name : 'UnhandledRejection';
    var msg = (r && r.message) ? r.message : String(r);
    push(name + ': ' + msg);
  });
  function fireKey(key){
    try {
      var opts = {key:key, code:key, bubbles:true, cancelable:true};
      if (key === 'Enter') { opts.key='Enter'; opts.code='Enter'; opts.keyCode=13; opts.which=13; }
      if (key === ' ') { opts.key=' '; opts.code='Space'; opts.keyCode=32; opts.which=32; }
      if (key === 'ArrowLeft') { opts.code='ArrowLeft'; opts.keyCode=37; opts.which=37; }
      if (key === 'ArrowRight') { opts.code='ArrowRight'; opts.keyCode=39; opts.which=39; }
      var targets = [window, document, document.body || document.documentElement];
      for (var i=0;i<targets.length;i++){
        var t = targets[i];
        if (!t) continue;
        t.dispatchEvent(new KeyboardEvent('keydown', opts));
        t.dispatchEvent(new KeyboardEvent('keyup', opts));
      }
    } catch (e) {}
  }
  function clickEl(el){
    try {
      if (!el) return;
      var r = el.getBoundingClientRect ? el.getBoundingClientRect() : {left:0,top:0,width:0,height:0};
      var x = r.left + (r.width || 0) / 2;
      var y = r.top + (r.height || 0) / 2;
      var opts = {bubbles:true, cancelable:true, clientX:x, clientY:y, button:0, view:window};
      ['pointerdown','mousedown','pointerup','mouseup','click'].forEach(function(type){
        try {
          var C = (type.indexOf('pointer')===0 && window.PointerEvent) ? window.PointerEvent : MouseEvent;
          el.dispatchEvent(new C(type, opts));
        } catch (e) {}
      });
    } catch (e) {}
  }
  function syntheticInteraction(){
    try {
      var btns = Array.prototype.slice.call(document.querySelectorAll('button, [role="button"], input[type="button"], input[type="submit"], a'));
      var start = null;
      for (var i=0;i<btns.length;i++){
        var t = (btns[i].innerText || btns[i].value || '').trim().toLowerCase();
        if (/start|play|new game|begin|run|restart/.test(t)) { start = btns[i]; break; }
      }
      if (start) clickEl(start);
      else if (btns.length) clickEl(btns[0]);
      var canvas = document.querySelector('canvas');
      if (canvas) clickEl(canvas);
      fireKey('Enter');
      fireKey(' ');
      fireKey('ArrowLeft');
      fireKey('ArrowRight');
    } catch (e) {}
  }
  window.addEventListener('load', function(){
    setTimeout(syntheticInteraction, 250);
    setTimeout(syntheticInteraction, 900);
  });
})();
</script>
"""


def _inject_web_error_trap(html: str) -> str:
    """Inject JS error trap + synthetic interaction into an HTML document."""
    if not isinstance(html, str):
        return html
    marker = "__alpaca_error_marker__"
    if marker in html:
        return html
    lower = html.lower()
    head_idx = lower.find("<head")
    if head_idx != -1:
        gt = lower.find(">", head_idx)
        if gt != -1:
            return html[: gt + 1] + _WEB_ERROR_TRAP_JS + html[gt + 1 :]
    html_idx = lower.find("<html")
    if html_idx != -1:
        gt = lower.find(">", html_idx)
        if gt != -1:
            return html[: gt + 1] + "<head>" + _WEB_ERROR_TRAP_JS + "</head>" + html[gt + 1 :]
    return _WEB_ERROR_TRAP_JS + html
def _run_web_ui(
    container, code: str, timeout: int, result: dict[str, Any], test_id: str | None = None
) -> dict[str, Any]:
    """Render an HTML/JS game with headless Chromium and screenshot it.

    Unlike the Xvfb path (which needs a windowing toolkit and can only show a
    black frame for web content), Chromium executes the page's own Canvas/WebGL
    code and paints the real output, so HTML5/three.js games get a genuine
    render that ``_screenshot_has_content`` can grade.
    """
    capture_delay = max(2, min(timeout - 3, 8))
    instrumented_code = _inject_web_error_trap(code)
    wrapper = (
        "#!/bin/bash\n"
        "cd /tmp\n"
        # Make the bundled three.js available to code.html when referenced as
        # <script src="three.min.js">. Copy from the image; ignore if absent.
        "if [ -f /usr/local/share/three.min.js ]; then cp /usr/local/share/three.min.js /tmp/three.min.js; fi\n"
        "timeout 25 chromium --headless --no-sandbox --disable-gpu "
        "--disable-dev-shm-usage --hide-scrollbars --force-device-scale-factor=1 "
        "--enable-logging=stderr --window-size=1024,768 --screenshot=/tmp/out.png "
        f"--virtual-time-budget={capture_delay * 1000} file:///tmp/code.html "
        ">/tmp/ui_stdout.txt 2>&1\n"
    )
    _put_file(container, "/tmp/code.html", instrumented_code.encode("utf-8"))
    _put_file(container, "/tmp/render_web.sh", wrapper.encode("utf-8"))
    holder: dict = {}

    def _exec():
        try:
            ec, out = container.exec_run(
                ["bash", "/tmp/render_web.sh"],
                stdout=True,
                stderr=True,
                tty=False,
                demux=False,
            )
            holder["exit_code"] = ec
            holder["output"] = out.decode("utf-8", "replace") if isinstance(out, (bytes, bytearray)) else str(out)
        except Exception as e:  # pragma: no cover - runtime dependent
            holder["error"] = str(e)

    t = threading.Thread(target=_exec, daemon=True)
    t.start()
    t.join(timeout + 5)
    result["output"] = _read_file(container, "/tmp/ui_stdout.txt") or b""
    result["output"] = (
        result["output"].decode("utf-8", "replace") if isinstance(result["output"], bytes) else str(result["output"])
    )
    png = _read_file(container, "/tmp/out.png")
    if png:
        result["screenshot"] = base64.b64encode(png).decode("ascii")
    result["exit_code"] = holder.get("exit_code")
    result["error"] = holder.get("error", "")
    js_errors = _collect_web_js_errors(result.get("output", ""))
    if js_errors:
        result["js_errors"] = js_errors[:10]
    if png is not None:
        try:
            rendered = _screenshot_has_content(png)
        except Exception:  # pragma: no cover - guard against image decode surprises
            rendered = True
        result["ui_rendered"] = rendered
        result["ran"] = rendered
        # A page can paint a static overlay (title screen, buttons) while its
        # game-loop JavaScript crashed, which would otherwise pass the
        # screenshot check. Fail it when the console shows a real JS error.
        if js_errors:
            result["ran"] = False
            result["ui_rendered"] = False
            result["gameplay_crash"] = True
            result["error"] = "Browser JS runtime error: JS console error\n" + "\n".join(js_errors[:8])
    else:
        result["ui_rendered"] = False
        result["ran"] = result["exit_code"] == 0
        if js_errors and not result.get("error"):
            result["gameplay_crash"] = True
            result["error"] = "Browser JS runtime error: JS console error\n" + "\n".join(js_errors[:8])
    if test_id == "game_checkers_web":
        _checkers_playability_probe(container, code, timeout, result)
    return result


_CHECKERS_PROBE_HTML = r"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>checkers probe</title></head>
<body style="margin:0">
<div id="__probe">PENDING</div>
<iframe id="game" style="width:1024px;height:768px;border:0"></iframe>
<script>
(function () {
  var facts = {playable: false, reason: "probe did not finish", ai_mode: false,
               ai_control: null, board: false, canvases: 0, cells: 0, pieces: 0,
               human_move: false, ai_moved: false, log: [], js_errors: []};
  var iframe = document.getElementById("game");
  var probe = document.getElementById("__probe");
  var GAME_HTML = __GAME_HTML_JSON__;
  var errors = [];
  var done = false;
  function log(m) { facts.log.push(String(m)); if (facts.log.length > 30) facts.log.shift(); }
  function finish() {
    if (done) return;
    done = true;
    facts.js_errors = errors.slice(0, 5);
    var s = JSON.stringify(facts).replace(/[^\x00-\x7F]/g, "?");
    try { probe.textContent = "RESULT:" + btoa(s); }
    catch (e) { probe.textContent = "RESULT_ERR"; }
  }
  function sleep(ms) { return new Promise(function (r) { setTimeout(r, ms); }); }
  function txt(doc) { return ((doc.body && doc.body.innerText) || "").replace(/\s+/g, " ").slice(0, 400); }
  function sig(doc) {
    var parts = [];
    var sel = "[class*=select],[class*=valid],[class*=highlight],[class*=move],[class*=capture],[class*=active],[class*=turn],[class*=score],[class*=piece],[class*=token],[class*=checker],[class*=square],[class*=cell]";
    var els = doc.querySelectorAll(sel);
    for (var i = 0; i < els.length && i < 200; i++) parts.push(els[i].className || "");
    var cs = doc.querySelectorAll("canvas");
    for (var c = 0; c < cs.length; c++) {
      try { parts.push(cs[c].toDataURL()); } catch (e) {}
    }
    parts.push(txt(doc));
    return parts.join("|");
  }
  async function stableSig(doc) {
    var a = sig(doc); await sleep(90); var b = sig(doc);
    return (a === b) ? a : b;
  }
  function fire(win, el, type, x, y) {
    try {
      var Ctor = (type.indexOf("pointer") === 0 && win.PointerEvent) ? win.PointerEvent : win.MouseEvent;
      el.dispatchEvent(new Ctor(type, {bubbles: true, cancelable: true, clientX: x, clientY: y, view: win, button: 0, detail: 1}));
    } catch (e) {}
  }
  function clickAt(win, el, x, y) {
    ["pointerdown", "mousedown", "pointerup", "mouseup", "click"].forEach(function (type) {
      fire(win, el, type, x, y);
    });
  }
  function clickEl(win, el) {
    try {
      var tag = (el.tagName || "").toUpperCase();
      // A real button already turns one .click() into one activation. Firing
      // pointer/mouse events as well would activate it twice, which silently
      // flipped a two-state mode toggle straight back to where it started.
      if (tag === "BUTTON" || tag === "A" || tag === "INPUT") { el.click(); return; }
      var r = el.getBoundingClientRect();
      clickAt(win, el, r.left + r.width / 2, r.top + r.height / 2);
    } catch (e) {}
  }
  function findAiControl(doc) {
    var sels = doc.querySelectorAll("select");
    for (var i = 0; i < sels.length; i++) {
      var opts = sels[i].options || [];
      for (var j = 0; j < opts.length; j++) {
        if (/ai|computer|pve|pvc|robot/i.test((opts[j].textContent || "") + " " + (opts[j].value || ""))) {
          return {kind: "select", el: sels[i], value: opts[j].value, label: (opts[j].textContent || "").trim()};
        }
      }
    }
    var btns = doc.querySelectorAll("button,[role=button],a,input[type=button],input[type=submit]");
    for (var k = 0; k < btns.length; k++) {
      var t = (btns[k].textContent || btns[k].value || "").trim();
      if (/vs\s*ai|human\s*vs\s*ai|human\s*vs\s*computer|computer|pve|pvc|robot|ai\s*opponent/i.test(t)) {
        return {kind: "button", el: btns[k], label: t};
      }
    }
    for (var m = 0; m < btns.length; m++) {
      var t2 = (btns[m].textContent || "").trim();
      if (/mode/i.test(t2)) return {kind: "toggle", el: btns[m], label: t2};
    }
    return null;
  }
  function boardPoints(doc) {
    var pts = [];
    var cs = doc.querySelectorAll("canvas");
    for (var c = 0; c < cs.length; c++) {
      var cv = cs[c], rect = cv.getBoundingClientRect();
      if (rect.width < 120 || rect.height < 120) continue;
      var img = null;
      try { img = cv.getContext("2d").getImageData(0, 0, cv.width, cv.height); } catch (e) {}
      for (var gy = 0; gy < 8; gy++) {
        for (var gx = 0; gx < 8; gx++) {
          var col = null;
          if (img) {
            var px = Math.floor((gx + 0.5) * cv.width / 8), py = Math.floor((gy + 0.5) * cv.height / 8);
            var idx = (py * cv.width + px) * 4;
            col = [img.data[idx], img.data[idx + 1], img.data[idx + 2]];
          }
          pts.push({el: cv, x: rect.left + (gx + 0.5) * rect.width / 8,
                    y: rect.top + (gy + 0.5) * rect.height / 8, r: gy, c: gx, color: col});
        }
      }
    }
    if (pts.length) return pts;
    var cells = doc.querySelectorAll("[class*=cell],[class*=square],[class*=tile],[data-r],[data-row]");
    if (cells.length >= 32) {
      for (var i = 0; i < cells.length; i++) {
        var b = cells[i].getBoundingClientRect();
        pts.push({el: cells[i], x: b.left + b.width / 2, y: b.top + b.height / 2, r: Math.floor(i / 8), c: i % 8, color: null});
      }
    }
    return pts;
  }
  function diagonals(pts, r, c) {
    var want = [[r - 1, c - 1], [r - 1, c + 1], [r + 1, c - 1], [r + 1, c + 1]];
    var out = [];
    for (var i = 0; i < want.length; i++) {
      for (var j = 0; j < pts.length; j++) {
        if (pts[j].r === want[i][0] && pts[j].c === want[i][1]) { out.push(pts[j]); break; }
      }
    }
    return out;
  }
  async function run(doc, win) {
    var canvases = doc.querySelectorAll("canvas");
    var cells = doc.querySelectorAll("[class*=cell],[class*=square],[class*=tile]");
    var pieces = doc.querySelectorAll("[class*=piece],[class*=token],[class*=checker],[class*=disc],[class*=man]");
    facts.canvases = canvases.length; facts.cells = cells.length; facts.pieces = pieces.length;
    facts.board = (canvases.length > 0) || (cells.length >= 32);
    if (!facts.board) { facts.reason = "no board (0 canvases, " + cells.length + " cells)"; return finish(); }

    var ctl = findAiControl(doc);
    if (ctl) {
      facts.ai_control = ctl.kind + ":" + ctl.label;
      if (ctl.kind === "select") {
        try {
          ctl.el.value = ctl.value;
          ctl.el.dispatchEvent(new win.Event("change", {bubbles: true}));
          ctl.el.dispatchEvent(new win.Event("input", {bubbles: true}));
          facts.ai_mode = true;
        } catch (e) { log("select failed: " + e); }
      } else {
        clickEl(win, ctl.el);
        await sleep(300);
        if (ctl.kind === "toggle") {
          if (/ai|computer|pvc|pve/i.test(ctl.el.textContent || "")) facts.ai_mode = true;
          else {
            clickEl(win, ctl.el);
            await sleep(300);
            if (/ai|computer|pvc|pve/i.test(ctl.el.textContent || "")) facts.ai_mode = true;
            facts.ai_control = ctl.kind + ":" + ctl.label + " -> " + (ctl.el.textContent || "").trim();
          }
        } else { facts.ai_mode = true; }
      }
      await sleep(300);
    }
    log("ai_mode=" + facts.ai_mode + " ctl=" + (facts.ai_control || "none"));

    var base = await stableSig(doc);
    var pts = boardPoints(doc);
    if (!pts.length) { facts.reason = "no clickable board points"; return finish(); }
    var counts = {}, colors = [];
    pts.forEach(function (p) { if (p.color) { colors.push(p.color); var k = p.color.join(","); counts[k] = (counts[k] || 0) + 1; } });
    var ranked = Object.keys(counts).sort(function (a, b) { return counts[b] - counts[a]; });
    var empty = ranked.length ? ranked[0].split(",").map(Number) : null;
    function isPiece(p) {
      if (!p.color || !empty) return true;
      return Math.abs(p.color[0] - empty[0]) + Math.abs(p.color[1] - empty[1]) + Math.abs(p.color[2] - empty[2]) > 60;
    }
    var order = [];
    [5, 0, 6, 1, 7, 2].forEach(function (r) {
      for (var c = 0; c < 8; c++) {
        for (var i = 0; i < pts.length; i++) {
          if (pts[i].r === r && pts[i].c === c && isPiece(pts[i])) { order.push(pts[i]); break; }
        }
      }
    });
    if (!order.length) order = pts.slice(0, 16);
    log("points=" + pts.length + " pieces=" + order.length);

    var limit = Math.min(order.length, 14);
    var sawHumanMove = false;
    for (var oi = 0; oi < limit; oi++) {
      var o = order[oi];
      var dests = diagonals(pts, o.r, o.c);
      for (var di = 0; di < dests.length; di++) {
        var dst = dests[di];
        clickAt(win, o.el, o.x, o.y);
        await sleep(130);
        var s1 = sig(doc);
        clickAt(win, dst.el, dst.x, dst.y);
        await sleep(320);
        var s2 = sig(doc);
        if (s2 === s1 || s2 === base) continue;
        sawHumanMove = true;
        facts.human_move = true;
        log("moved r" + o.r + "," + o.c + " -> " + dst.r + "," + dst.c);
        for (var w = 0; w < 10; w++) {
          await sleep(250);
          var s3 = sig(doc);
          if (s3 !== s2) {
            facts.ai_moved = true; facts.playable = true;
            facts.reason = "the AI answered a human move";
            return finish();
          }
        }
        base = s2;
      }
    }
    if (sawHumanMove) {
      facts.reason = "the human move went through but the AI never answered";
      return finish();
    }
    facts.reason = facts.ai_mode
      ? "no piece could be moved: the game offers no legal first move"
      : "no piece could be moved and no AI mode control was found";
    finish();
  }
  iframe.onload = function () {
    try {
      var doc = iframe.contentDocument || iframe.contentWindow.document;
      var win = iframe.contentWindow;
      win.addEventListener("error", function (e) {
        errors.push((e.message || e.error || "error") + " @" + (e.lineno || 0));
      });
      setTimeout(function () { run(doc, win).catch(function (e) { facts.reason = "probe error: " + e; finish(); }); }, 700);
    } catch (e) {
      facts.reason = "iframe access failed: " + e;
      finish();
    }
  };
  iframe.srcdoc = GAME_HTML;
  setTimeout(function () { if (!done) { facts.reason = facts.reason || "timeout"; finish(); } }, 45000);
})();
</script>
</body></html>
"""


def _checkers_playability_probe(container, code: str, timeout: int, result: dict[str, Any]) -> None:
    """Check that a generated checkers page can actually be played against the AI.

    The static keyword check cannot tell a playable game from a screenshot of
    one. This renders the page in a same-origin iframe, switches it into its AI
    mode, plays one human move by clicking a piece and then a diagonal
    destination, and requires the board to change a second time: the AI's
    reply. It runs only for ``test_id == "game_checkers_web"`` and fails the run
    (``ran=False``) when no legal first move can be made or the AI never answers,
    with the probe's reason in the error.
    """
    if result.get("ran") is False:
        return
    try:
        game_json = json.dumps(code).replace("</", "<\\/")
    except Exception:  # pragma: no cover - defensive
        return
    page = _CHECKERS_PROBE_HTML.replace("__GAME_HTML_JSON__", game_json)
    script = (
        "#!/bin/bash\n"
        "cd /tmp\n"
        "timeout 75 chromium --headless --no-sandbox --disable-gpu "
        "--disable-dev-shm-usage --virtual-time-budget=45000 "
        "--dump-dom file:///tmp/checkers_probe.html "
        ">/tmp/probe_dom.html 2>/tmp/probe_stderr.txt\n"
    )
    _put_file(container, "/tmp/checkers_probe.html", page.encode("utf-8"))
    _put_file(container, "/tmp/render_probe.sh", script.encode("utf-8"))
    holder: dict = {}

    def _exec():
        try:
            ec, out = container.exec_run(
                ["bash", "/tmp/render_probe.sh"],
                stdout=True,
                stderr=True,
                tty=False,
                demux=False,
            )
            holder["exit_code"] = ec
            holder["output"] = out.decode("utf-8", "replace") if isinstance(out, (bytes, bytearray)) else str(out)
        except Exception as e:  # pragma: no cover - runtime dependent
            holder["error"] = str(e)

    t = threading.Thread(target=_exec, daemon=True)
    t.start()
    t.join(max(timeout + 20, 80))
    raw_dom = _read_file(container, "/tmp/probe_dom.html") or b""
    dom = raw_dom.decode("utf-8", "replace") if isinstance(raw_dom, (bytes, bytearray)) else str(raw_dom)
    facts = None
    match = re.search(r'id="__probe"[^>]*>(.*?)</div>', dom, re.S)
    if match:
        text = match.group(1).strip()
        if text.startswith("RESULT:"):
            try:
                facts = json.loads(base64.b64decode(text[len("RESULT:") :]).decode("utf-8"))
            except Exception:
                facts = None
    if not isinstance(facts, dict):
        # The probe harness itself did not report (e.g. chromium unavailable):
        # do not fail a game for our own tooling's silence.
        result["playability"] = {"probe": "unavailable"}
        return
    result["playability"] = facts
    if facts.get("playable") is not True:
        reason = facts.get("reason") or "no interaction response"
        prior = result.get("error") or ""
        result["error"] = (prior + "; " if prior else "") + f"checkers: game is not playable: {reason}"
        result["ran"] = False


def _run_http_ui(
    container,
    code: str,
    ext: str,
    launch: str,
    port: int,
    timeout: int,
    result: dict[str, Any],
) -> dict[str, Any]:
    """Start an HTTP-server program and screenshot its served page."""
    wrapper = (
        "#!/bin/bash\n"
        "cd /tmp\n"
        # Make the bundled three.js available when the served page references
        # <script src="three.min.js"> (same best-effort as the static path).
        "if [ -f /usr/local/share/three.min.js ]; then cp /usr/local/share/three.min.js /tmp/three.min.js; fi\n"
        f"{launch} >/tmp/ui_stdout.txt 2>&1 &\n"
        "SRV_PID=$!\n"
        "trap 'kill -9 $SRV_PID 2>/dev/null' EXIT\n"
        f"{_http_ready_shell(port)}"
        'if [ "$READY" != "1" ]; then exit 7; fi\n'
        f"{_http_capture_shell(port, timeout)}"
    )
    _put_file(container, f"/tmp/code.{ext}", code.encode("utf-8"))
    _put_file(container, "/tmp/run_http.sh", wrapper.encode("utf-8"))
    holder: dict = {}

    def _exec():
        try:
            ec, out = container.exec_run(
                ["timeout", "--kill-after=2", str(timeout), "bash", "/tmp/run_http.sh"],
                stdout=True,
                stderr=True,
                tty=False,
                demux=False,
            )
            holder["exit_code"] = ec
            holder["output"] = out.decode("utf-8", "replace") if isinstance(out, (bytes, bytearray)) else str(out)
        except Exception as e:  # pragma: no cover - runtime dependent
            holder["error"] = str(e)

    t = threading.Thread(target=_exec, daemon=True)
    t.start()
    t.join(timeout + 5)
    if t.is_alive():
        holder["exit_code"] = 124
        holder["error"] = "HTTP UI execution timed out"
    result["output"] = _read_file(container, "/tmp/ui_stdout.txt") or b""
    result["output"] = (
        result["output"].decode("utf-8", "replace") if isinstance(result["output"], bytes) else str(result["output"])
    )
    png = _read_file(container, "/tmp/out.png")
    if png:
        result["screenshot"] = base64.b64encode(png).decode("ascii")
    result["exit_code"] = holder.get("exit_code")
    result["error"] = holder.get("error", "")
    return _http_ui_result(result, png, port)


def _http_ui_result(result: dict[str, Any], png: bytes | None, port: int) -> dict[str, Any]:
    result["ui_rendered"] = bool(png and _screenshot_has_content(png))
    result["ran"] = result["ui_rendered"] and result["exit_code"] == 0 and not result["error"]
    js_errors = _collect_web_js_errors(result.get("output", ""))
    if js_errors:
        result["js_errors"] = js_errors[:10]
        result["ran"] = False
        result["ui_rendered"] = False
        result["gameplay_crash"] = True
        result["error"] = "Browser JS runtime error: JS console error\n" + "\n".join(js_errors[:8])
    elif not result["error"]:
        if result["exit_code"] in (124, 137):
            result["error"] = "HTTP UI execution timed out"
        elif result["exit_code"] == 7:
            result["error"] = f"HTTP server did not become ready on port {port}"
        elif result["exit_code"] != 0:
            result["error"] = f"HTTP UI execution failed (exit code {result['exit_code']})"
        elif not result["ui_rendered"]:
            result["error"] = "UI render failed: blank screenshot" if png else "UI render failed: no screenshot"
    return result


def grade_code(
    code: str,
    lang: str = "python",
    expected_output: str | None = None,
    timeout: int = 30,
    ui: bool = False,
    test_id: str | None = None,
    framework: str | None = None,
) -> dict:
    """Run ``code`` and translate the outcome into a 0-100 score.

    Scoring: 0 if it fails to run, 60 for a clean run, plus up to 40 more when
    the output matches ``expected_output`` (or when no expectation is supplied,
    the clean run is accepted as correct). For ``ui=True`` runs, a screenshot
    showing actual rendered content (non-blank frame) counts as a working UI
    (score 100); a blank/black frame - an app that crashed before drawing -
    fails the run.
    """
    if ui and lang in ("rust", "go", "cpp", "c"):
        # Cold offline builds (cargo/go modules) and the LVGL link need minutes.
        timeout = max(timeout, 300)
    elif ui and lang in ("python", "py") and _is_pygame_code("py", code):
        # Play pygame games longer while keeping the wall-clock cap at 60 s.
        timeout = max(timeout, 60)
    fixture_args = {"test_id": test_id} if test_id in CLI_FIXTURE_TEST_IDS else {}
    # The checkers playability probe needs the test id; forward it for UI runs
    # without disturbing the CLI fixture/stdin mapping for other tests.
    ui_args = {"test_id": test_id} if ui and test_id == "game_checkers_web" else {}
    run = run_code_once(code, lang, timeout, ui=ui, framework=framework, **ui_args, **fixture_args)
    ran = run.get("ran")
    out = run.get("output", "")
    lint_passed = run.get("lint_passed")
    error = run.get("error", "") if not ran else ""
    if ran is False and not error:
        if lint_passed is False:
            error = "syntax/lint error"
        elif run.get("exit_code") in (124, 137):
            error = "execution timed out"
        elif run.get("exit_code") not in (0, None):
            error = f"runtime error: process exited with code {run['exit_code']}"
        elif ui and run.get("ui_rendered") is False:
            error = "UI render failed: blank screenshot" if run.get("screenshot") else "UI render failed: no screenshot"
        else:
            error = "runtime error: execution failed"
        if out.strip():
            error = f"{error}\n{out.strip()}"
    result = {
        "ran": ran,
        "score": None if ran is None else 0,
        "output": out,
        "error": error,
        "exit_code": run.get("exit_code"),
        "screenshot": run.get("screenshot"),
        "lint_passed": lint_passed,
        "run_error": error if ran is False and lint_passed is not False else "",
        "ui_rendered": run.get("ui_rendered"),
    }
    if run.get("static_issues"):
        result["static_issues"] = run.get("static_issues")
    if run.get("gameplay_crash"):
        result["gameplay_crash"] = True
    if run.get("js_errors"):
        result["js_errors"] = run.get("js_errors")
    for key in ("frames", "moving", "ended", "timed_out"):
        if key in run:
            result[key] = run[key]
    if ran:
        score = 100
        if ui:
            score = 100 if run.get("screenshot") else 60
        elif expected_output and expected_output.strip():
            score = 60 + (40 if expected_output.strip() in out else 0)
        result["score"] = score
    return result


def serve_app(code: str, lang: str = "html", port: int = 8080, timeout: int = 600) -> dict[str, Any]:
    """Run ``code`` as a long-lived web server and publish it on a host port.

    Returns a dict with ``container_id`` and the assigned ``host_port``. The
    caller builds the browser URL from ``host_port`` and their own host name -
    the server never assumes ``localhost`` (the dashboard may be accessed from a
    remote machine on the LAN or over the internet). The port is published on
    all interfaces so it is reachable remotely. Unlike the one-shot grader, this
    container stays up (bridge network, published port) so the rendered
    web/Node/Python app can actually be viewed.

    Only use this for code the user explicitly asked to view; it intentionally
    enables networking (the grading sandbox does not).
    """
    result: dict[str, Any] = {"container_id": None, "host_port": None, "error": ""}
    try:
        import docker
    except Exception as e:  # pragma: no cover - environment dependent
        result["error"] = f"docker unavailable: {e}"
        return result

    if lang in ("html", "htm", "web"):
        fname, cmd = "index.html", ["python3", "-m", "http.server", str(port), "--directory", "/tmp"]
    elif lang in ("node", "js", "javascript"):
        fname, cmd = "app.js", ["node", "/tmp/app.js"]
    elif lang in ("python", "py"):
        fname, cmd = "app.py", ["python3", "/tmp/app.py"]
    else:
        result["error"] = f"unsupported language for serving: {lang}"
        return result

    client = None
    container = None
    try:
        client = docker.DockerClient(base_url="unix:///var/run/docker.sock")
        container = client.containers.run(
            SANDBOX_IMAGE,
            command=["sleep", str(timeout + 60)],
            detach=True,
            tty=False,
            stdin_open=False,
            network_mode="bridge",
            ports={f"{port}/tcp": None},
            mem_limit="256m",
            pids_limit=128,
            user="sandbox",
            working_dir="/tmp",
            name=f"alpaca-serve-{uuid.uuid4().hex[:8]}",
            remove=False,
        )
        cleaned_code = extract_clean_code(code, lang)
        _put_file(container, f"/tmp/{fname}", cleaned_code.encode("utf-8"))
        # Launch the server in the background inside the running container.
        container.exec_run(cmd, detach=True)
        # Give the server a moment to bind, then read the published port.
        time.sleep(2)
        container.reload()
        port_info = (container.ports or {}).get(f"{port}/tcp")
        host_port = port_info[0]["HostPort"] if port_info else None
        result["container_id"] = container.id
        result["host_port"] = host_port
    except Exception as e:  # pragma: no cover - runtime dependent
        result["error"] = str(e)
    finally:
        with contextlib.suppress(Exception):
            if client is not None:
                client.close()
    return result


def stop_serve(container_id: str) -> dict[str, Any]:
    """Stop and remove a serving container started by ``serve_app``."""
    try:
        import docker

        client = docker.DockerClient(base_url="unix:///var/run/docker.sock")
        try:
            c = client.containers.get(container_id)
            c.remove(force=True)
        except docker.errors.NotFound:
            pass
        finally:
            client.close()
        return {"stopped": True}
    except Exception as e:  # pragma: no cover - runtime dependent
        return {"stopped": False, "error": str(e)}


_UI_LAUNCH_LOCK = threading.Lock()
_ARCADE_SESSION_PREFIX = "alpaca-arcade-"
#: Stopped arcade containers are removed after this grace period. Running
#: sessions are never touched, so cleanup cannot interrupt a game in progress.
_ARCADE_REAP_GRACE_S = 300
_ARCADE_REAP_INTERVAL_S = 300
_ARCADE_REAPER_STARTED = False
_ARCADE_REAPER_LOCK = threading.Lock()
_ARCADE_REAPER_WAKE = threading.Event()


def _container_age_s(stamp: str, now: float | None = None) -> float | None:
    """Age of a Docker RFC3339 timestamp, or None when it is unset/invalid."""
    if not stamp or stamp.startswith("0001-"):
        return None
    try:
        from datetime import datetime

        parsed = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
        return (now if now is not None else time.time()) - parsed.timestamp()
    except (TypeError, ValueError):
        return None


def reap_arcade_sessions(
    *, grace_s: float = _ARCADE_REAP_GRACE_S, now: float | None = None
) -> dict[str, Any]:
    """Remove *stopped* arcade sandbox containers; never a running game.

    Each code-game launch creates its own uniquely named container and exits
    after its timeout. Docker keeps exited containers around unless something
    removes them, so this sweep deletes only containers that are already
    stopped (and have been for ``grace_s``). A live noVNC game is untouched.
    """
    result: dict[str, Any] = {"removed": 0, "kept": 0, "error": ""}
    try:
        import docker
    except Exception as e:  # pragma: no cover - environment dependent
        result["error"] = f"docker unavailable: {e}"
        return result
    client = None
    try:
        client = docker.DockerClient(base_url="unix:///var/run/docker.sock")
        for container in client.containers.list(all=True, filters={"name": _ARCADE_SESSION_PREFIX}):
            if not container.name.startswith(_ARCADE_SESSION_PREFIX):
                continue
            with contextlib.suppress(Exception):
                container.reload()
            state = (getattr(container, "attrs", {}) or {}).get("State") or {}
            status = state.get("Status") or getattr(container, "status", "")
            if status not in ("exited", "dead", "created"):
                result["kept"] += 1
                continue
            attrs = getattr(container, "attrs", {}) or {}
            # Docker reports "0001-01-01T00:00:00Z" for a container that has
            # never started. _container_age_s returns None for that sentinel,
            # so fall through to the next timestamp and finally Created.
            age = None
            for stamp in (
                state.get("FinishedAt"),
                state.get("StartedAt"),
                attrs.get("Created"),
            ):
                age = _container_age_s(str(stamp or ""), now)
                if age is not None:
                    break
            if age is None or age < grace_s:
                result["kept"] += 1
                continue
            try:
                container.remove(force=True)
                result["removed"] += 1
            except Exception as e:
                result["error"] = str(e)[:200]
                result["kept"] += 1
    except Exception as e:  # pragma: no cover - runtime dependent
        result["error"] = str(e)[:200]
    finally:
        if client is not None:
            with contextlib.suppress(Exception):
                client.close()
    return result


def _arcade_reaper_loop() -> None:
    # Wait before the first sweep so the launch that started this thread is up.
    while not _ARCADE_REAPER_WAKE.wait(60):
        try:
            out = reap_arcade_sessions()
            if out.get("removed"):
                print(f"[arcade] removed {out['removed']} stopped sandbox session(s)", flush=True)
        except Exception as e:  # pragma: no cover - defensive
            print(f"[arcade] sandbox cleanup failed: {e}", flush=True)
        _ARCADE_REAPER_WAKE.wait(_ARCADE_REAP_INTERVAL_S)


def ensure_arcade_reaper() -> None:
    """Start the stopped-session sweeper once, lazily after a launch."""
    global _ARCADE_REAPER_STARTED
    if _ARCADE_REAPER_STARTED:
        return
    with _ARCADE_REAPER_LOCK:
        if _ARCADE_REAPER_STARTED:
            return
        _ARCADE_REAPER_STARTED = True
        threading.Thread(target=_arcade_reaper_loop, name="arcade-sandbox-reaper", daemon=True).start()


def serve_ui(
    code: str,
    lang: str = "python",
    timeout: int = 600,
    name: str = "alpaca-ui",
    exclusive: bool = False,
) -> dict[str, Any]:
    """Run ``code`` as a graphical (X11) app and stream it to the browser.

    Launches the code inside a sandbox container under a virtual X display
    (Xvfb), then serves the live display through x11vnc + websockify/noVNC so it
    can be viewed and interacted with in an HTML iframe. Returns ``container_id``,
    the published ``host_port`` (websockify), and a ``url`` (noVNC client page)
    suitable for embedding in an iframe.

    The container stays up (bridge network, published port) until stopped via
    ``stop_serve``. Only use this for code the user explicitly asked to view; it
    intentionally enables networking (the grading sandbox does not).

    ``name`` is the exact container name (default ``alpaca-ui``). Ordinary
    launches serialize replacement and setup under a shared lock. ``exclusive``
    additionally removes same-prefix legacy sessions. Names starting with
    ``alpaca-arcade-`` are independent sessions: they bypass the lock, never
    replace existing containers, and are excluded from replacement sweeps.
    """
    result: dict[str, Any] = {"container_id": None, "host_port": None, "audio_host_port": None, "error": ""}
    try:
        import docker
    except Exception as e:  # pragma: no cover - environment dependent
        result["error"] = f"docker unavailable: {e}"
        return result

    if lang in ("python", "py"):
        fname = "code.py"
        http_game = False
        app_cmd, serve_mem = "python3 /tmp/code.py", "256m"
    elif lang in ("node", "js", "javascript"):
        fname = "app.js"
        http_game = True
        app_cmd, serve_mem = "", "256m"
    elif lang in ("go"):
        # Native X11 GUI: module-aware offline build, run under Xvfb.
        fname = "code.go"
        http_game = False
        app_cmd = _guarded_native_build(
            _go_build_sh("/tmp/code.go", "/tmp/app"), "/tmp/go_build.log", "/tmp/app", "/tmp/app"
        )
        serve_mem = "1g"
    elif lang in ("rust"):
        # Native X11 GUI: cargo project over baked crates, release binary.
        fname = "code.rs"
        http_game = False
        app_cmd = _guarded_native_build(
            _rust_build_sh("/tmp/code.rs", "release"),
            "/tmp/cargo_build.log",
            _rust_bin("release"),
            _rust_bin("release"),
        )
        serve_mem = "2g"
    elif lang in ("cpp", "c++", "cxx"):
        # Native X11 GUI: link X11/ALSA, run under Xvfb.
        fname = "code.cpp"
        http_game = False
        app_cmd = _guarded_native_build(
            _cpp_build_sh("/tmp/code.cpp", "/tmp/app", "/tmp/cpp_build.log"), "/tmp/cpp_build.log", "/tmp/app", "/tmp/app"
        )
        serve_mem = "256m"
    else:
        result["error"] = f"unsupported language for UI serving: {lang}"
        return result

    if http_game:
        # HTTP-rendered game: start HTTP server, then Chromium in Xvfb
        # renders the page visually so it can be streamed via noVNC.
        http_server = (
            "node /tmp/app.js"
            if lang in ("node", "js", "javascript")
            else "/tmp/app"
        )
        wrapper = (
            "#!/bin/bash\n"
            "Xvfb :99 -screen 0 1024x768x24 >/dev/null 2>&1 &\n"
            "XVFB_PID=$!\n"
            f"{_XVFB_WAIT}"
            "export DISPLAY=:99\n"
            f"{_AUDIO_SETUP}"
            "x11vnc -display :99 -rfbport 5900 -nopw -forever -shared >/dev/null 2>&1 &\n"
            "VNC_PID=$!\n"
            "websockify --web /usr/share/novnc 6080 127.0.0.1:5900 >/dev/null 2>&1 &\n"
            "WS_PID=$!\n"
            "sleep 1\n"
            f"{http_server} >/tmp/ui_stdout.txt 2>&1 &\n"
            "HTTP_PID=$!\n"
            "sleep 2\n"
            "chromium --no-sandbox --disable-gpu --window-size=1024x768 "
            "--start-fullscreen --no-first-run http://localhost:8080 "
            ">/dev/null 2>&1 &\n"
            "APP_PID=$!\n"
            "echo $APP_PID > /tmp/app.pid\n"
            "wait $APP_PID\n"
            "echo $? > /tmp/app.exitcode\n"
            "sleep infinity\n"
        )
    else:
        # Native X11 app (e.g. pygame, Xlib C++, xgb Go, x11rb Rust): compile
        # first (no-op for interpreted langs), then run directly under Xvfb.
        wrapper = (
            "#!/bin/bash\n"
            "Xvfb :99 -screen 0 1024x768x24 >/dev/null 2>&1 &\n"
            "XVFB_PID=$!\n"
            f"{_XVFB_WAIT}"
            "export DISPLAY=:99\n"
            f"{_AUDIO_SETUP}"
            "x11vnc -display :99 -rfbport 5900 -nopw -forever -shared >/dev/null 2>&1 &\n"
            "VNC_PID=$!\n"
            "websockify --web /usr/share/novnc 6080 127.0.0.1:5900 >/dev/null 2>&1 &\n"
            "WS_PID=$!\n"
            "sleep 1\n"
            f"{app_cmd} >/tmp/ui_stdout.txt 2>&1 &\n"
            "APP_PID=$!\n"
            "echo $APP_PID > /tmp/app.pid\n"
            "wait $APP_PID\n"
            "echo $? > /tmp/app.exitcode\n"
            "sleep infinity\n"
        )

    client = None
    container = None
    arcade_session = name.startswith(_ARCADE_SESSION_PREFIX)
    try:
        client = docker.DockerClient(base_url="unix:///var/run/docker.sock")
        with contextlib.nullcontext() if arcade_session else _UI_LAUNCH_LOCK:
            if exclusive and not arcade_session:
                with contextlib.suppress(Exception):
                    for c in client.containers.list(all=True, filters={"name": name}):
                        if not c.name.startswith(_ARCADE_SESSION_PREFIX) and (
                            c.name == name or c.name.startswith(name + "-")
                        ):
                            with contextlib.suppress(Exception):
                                c.remove(force=True)
            elif not arcade_session:
                with contextlib.suppress(Exception):
                    client.containers.get(name).remove(force=True)
            container = client.containers.run(
                SANDBOX_IMAGE,
                command=["sleep", str(timeout + 60)],
                detach=True,
                tty=False,
                stdin_open=False,
                network_mode="bridge",
                ports={"6080/tcp": None, f"{_AUDIO_PORT}/tcp": None},
                mem_limit=serve_mem,
                pids_limit=128,
                user="sandbox",
                working_dir="/tmp",
                name=name,
                labels={"alpaca.arcade.session": "1"} if arcade_session else None,
                remove=False,
            )
            cleaned_code = extract_clean_code(code, lang)
            _put_file(container, f"/tmp/{fname}", cleaned_code.encode("utf-8"))
            _put_file(container, "/tmp/run_ui.sh", wrapper.encode("utf-8"))
            # Launch the Xvfb + VNC + app pipeline in the background.
            container.exec_run(["/bin/bash", "/tmp/run_ui.sh"], detach=True)
            # Give the services a moment to bind, then read the published port.
            time.sleep(3)
            container.reload()
            port_info = (container.ports or {}).get("6080/tcp")
            host_port = port_info[0]["HostPort"] if port_info else None
            audio_info = (container.ports or {}).get(f"{_AUDIO_PORT}/tcp")
            audio_host_port = audio_info[0]["HostPort"] if audio_info else None
            result["container_id"] = container.id
            result["host_port"] = host_port
            result["audio_host_port"] = audio_host_port
            if arcade_session and container.id:
                ensure_arcade_reaper()
    except Exception as e:  # pragma: no cover - runtime dependent
        result["error"] = str(e)
    finally:
        with contextlib.suppress(Exception):
            if client is not None:
                client.close()
    return result


def _ui_container(container_id: str):
    """Connect to the docker socket and fetch a running UI container (or None)."""
    try:
        import docker

        client = docker.DockerClient(base_url="unix:///var/run/docker.sock")
        try:
            return client, client.containers.get(container_id)
        except Exception:
            client.close()
            return None, None
    except Exception:  # pragma: no cover - environment dependent
        return None, None


def ui_exec(container_id: str, command: str, timeout: int = 15) -> dict[str, Any]:
    """Run an arbitrary shell command inside the UI container for troubleshooting."""
    result: dict[str, Any] = {"output": "", "exit_code": None, "error": ""}
    client, container = _ui_container(container_id)
    if container is None:
        result["error"] = f"container {container_id} not found"
        return result
    try:
        code, out = container.exec_run(
            ["/bin/bash", "-c", command],
            user="sandbox",
            workdir="/tmp",
            environment={"DISPLAY": ":99"},
            demux=True,
        )
        stdout = (
            (out[0] or b"").decode("utf-8", errors="replace")
            if isinstance(out, tuple)
            else (out or b"").decode("utf-8", errors="replace")
        )
        stderr = (out[1] or b"").decode("utf-8", errors="replace") if isinstance(out, tuple) else ""
        result["output"] = stdout + (("\n[stderr]\n" + stderr) if stderr else "")
        result["exit_code"] = code
    except Exception as e:  # pragma: no cover - runtime dependent
        result["error"] = str(e)
    finally:
        with contextlib.suppress(Exception):
            if client is not None:
                client.close()
    return result


def ui_status(container_id: str) -> dict[str, Any]:
    """Report the UI container + app runtime state (pid, exit code, stdout tail)."""
    result: dict[str, Any] = {
        "running": False,
        "app_pid": None,
        "app_exitcode": None,
        "stdout_tail": "",
        "host_port": None,
        "error": "",
    }
    client, container = _ui_container(container_id)
    if container is None:
        result["error"] = f"container {container_id} not found"
        return result
    try:
        container.reload()
        result["running"] = container.status == "running"
        port_info = (container.ports or {}).get("6080/tcp")
        result["host_port"] = port_info[0]["HostPort"] if port_info else None
        app_pid = (
            container.exec_run(["cat", "/tmp/app.pid"], user="sandbox").output.decode("utf-8", errors="replace").strip()
        )
        result["app_pid"] = app_pid if app_pid.isdigit() else None
        exitcode = (
            container.exec_run(["cat", "/tmp/app.exitcode"], user="sandbox")
            .output.decode("utf-8", errors="replace")
            .strip()
        )
        result["app_exitcode"] = int(exitcode) if exitcode.lstrip("-").isdigit() else None
        tail = container.exec_run(
            ["bash", "-c", "tail -c 4000 /tmp/ui_stdout.txt 2>/dev/null || echo '(no stdout yet)'"],
            user="sandbox",
        ).output.decode("utf-8", errors="replace")
        result["stdout_tail"] = tail
    except Exception as e:  # pragma: no cover - runtime dependent
        result["error"] = str(e)
    finally:
        with contextlib.suppress(Exception):
            if client is not None:
                client.close()
    return result


def ui_screenshot(container_id: str) -> dict[str, Any]:
    """Capture the current Xvfb :99 framebuffer and return it as a PNG (base64)."""
    result: dict[str, Any] = {"image": None, "error": ""}
    client, container = _ui_container(container_id)
    if container is None:
        result["error"] = f"container {container_id} not found"
        return result
    try:
        _, out = container.exec_run(
            [
                "/bin/bash",
                "-c",
                "DISPLAY=:99 scrot -o /tmp/ui_shot.png 2>/dev/null && base64 -w0 /tmp/ui_shot.png || echo SCROT_FAIL",
            ],
            user="sandbox",
        )
        data = (out or b"").decode("utf-8", errors="replace").strip()
        if data == "SCROT_FAIL" or not data:
            result["error"] = "screenshot capture failed"
        else:
            result["image"] = data
    except Exception as e:  # pragma: no cover - runtime dependent
        result["error"] = str(e)
    finally:
        with contextlib.suppress(Exception):
            if client is not None:
                client.close()
    return result


def ui_restart(container_id: str) -> dict[str, Any]:
    """Kill the running app and relaunch ``/tmp/code.py`` (or app.js) on the same X display."""
    result: dict[str, Any] = {"restarted": False, "error": ""}
    client, container = _ui_container(container_id)
    if container is None:
        result["error"] = f"container {container_id} not found"
        return result
    try:
        lang_check = container.exec_run(["ls", "/tmp/app.js"], user="sandbox").exit_code
        fname, bin_ = ("app.js", "node") if lang_check == 0 else ("code.py", "python3")
        cmd = (
            "if [ -f /tmp/app.pid ]; then kill -9 $(cat /tmp/app.pid) 2>/dev/null; fi; "
            "rm -f /tmp/app.exitcode; "
            f"{bin_} /tmp/{fname} >/tmp/ui_stdout.txt 2>&1 & "
            "echo $! > /tmp/app.pid; echo STARTED"
        )
        code, out = container.exec_run(
            ["/bin/bash", "-c", cmd],
            user="sandbox",
            environment={"DISPLAY": ":99"},
        )
        result["restarted"] = code == 0 and b"STARTED" in (out or b"")
        if not result["restarted"]:
            result["error"] = (out or b"").decode("utf-8", errors="replace")
    except Exception as e:  # pragma: no cover - runtime dependent
        result["error"] = str(e)
    finally:
        with contextlib.suppress(Exception):
            if client is not None:
                client.close()
    return result
