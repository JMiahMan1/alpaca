#!/usr/bin/env python3
"""Draws the dice of the family games: one strip of pictures per number, a tumbling die that comes to rest on it.

An old TV shows a cube of page elements with torn edges, so the die is drawn beforehand, in light and
shade, and every screen plays the same pictures. argv: outdir"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

FRAMES, SIZE, SS, BLUR = 16, 240, 2, 6
HALF, ROUND = 1.0, 0.24
PIPS = {1: [(0, 0)], 2: [(-1, -1), (1, 1)], 3: [(-1, -1), (0, 0), (1, 1)], 4: [(-1, -1), (1, 1), (-1, 1), (1, -1)],
        5: [(-1, -1), (1, 1), (-1, 1), (1, -1), (0, 0)], 6: [(-1, -1), (1, 1), (-1, 1), (1, -1), (-1, 0), (1, 0)]}


def rot(axis, a):
    axis = np.array(axis, float)
    axis /= np.linalg.norm(axis)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(a) * k + (1 - np.cos(a)) * k @ k


def faces(up):
    """The number on each side, opposite sides adding up to seven, with ``up`` on top."""
    sides = [n for n in range(1, 7) if n not in (up, 7 - up)]
    return {(1, 1): up, (1, -1): 7 - up, (2, 1): sides[0], (2, -1): 7 - sides[0], (0, 1): sides[1], (0, -1): 7 - sides[1]}


def sdf(p):
    q = np.abs(p) - (HALF - ROUND)
    return np.linalg.norm(np.maximum(q, 0), axis=-1) + np.minimum(q.max(-1), 0) - ROUND


def draw(up, r):
    n = SIZE * SS
    # The camera looks down at the table, a little from the front: the top is what counts, the front gives depth.
    tilt = np.radians(58)
    fwd = np.array([0, -np.sin(tilt), -np.cos(tilt)])
    right, upv = np.array([1.0, 0, 0]), np.array([0, np.cos(tilt), -np.sin(tilt)])
    y, x = np.mgrid[0:n, 0:n]
    u, v = (x + .5) / n * 2 - 1, 1 - (y + .5) / n * 2
    eye = -fwd * 9.0
    d = fwd + (u[..., None] * right + v[..., None] * upv) * (1.92 / 9.0)
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    o, d = eye @ r, d @ r  # into the die's own space
    t = np.full((n, n), 6.6)
    dist = np.full((n, n), 9.0)
    for _ in range(26):
        dist = sdf(o + d * t[..., None])
        t += dist
    hit = (dist < .004) & (t < 12)
    p = o + d * t[..., None]
    e = 1e-3
    nor = np.stack([sdf(p + np.eye(3)[i] * e) - sdf(p - np.eye(3)[i] * e) for i in range(3)], -1)
    nor /= np.linalg.norm(nor, axis=-1, keepdims=True) + 1e-9
    col = np.empty((n, n, 3))
    col[:] = (1.0, .975, .90)
    side = np.abs(p).argmax(-1)
    for (axis, sign), num in faces(up).items():
        on = (side == axis) & (np.sign(np.take_along_axis(p, side[..., None], -1)[..., 0]) == sign)
        a, b = [i for i in range(3) if i != axis]
        for px, py in PIPS[num]:
            rad = .27 if num == 1 else .185
            q = np.stack([p[..., a] - px * .48, p[..., b] - py * .48], -1)
            dd = np.linalg.norm(q, axis=-1)
            cover = np.clip((rad - dd) / .02 + .5, 0, 1) * on
            ink = np.array((.80, .07, .14) if num == 1 else (.13, .09, .33))
            col = col * (1 - cover[..., None]) + ink * cover[..., None]
            # A pip is a small hollow: its slope catches the light on the far side.
            slope = cover * np.clip(dd / rad, 0, 1) ** 2 * .85
            nor[..., a] -= slope * q[..., 0] / rad
            nor[..., b] -= slope * q[..., 1] / rad
    nor /= np.linalg.norm(nor, axis=-1, keepdims=True) + 1e-9
    world = nor @ r.T
    view = -(d @ r.T)
    key = np.array([-.45, .82, .38])
    key /= np.linalg.norm(key)
    half = key + view
    half /= np.linalg.norm(half, axis=-1, keepdims=True)
    diff = np.clip(world @ key, 0, 1)
    sky = .5 + .5 * world[..., 1]
    spec = np.clip((world * half).sum(-1), 0, 1) ** 60
    warm, cool = np.array((1.0, .955, .86)), np.array((.80, .74, .80))
    lit = col * (warm * (.74 * diff)[..., None] + cool * (.20 + .28 * sky)[..., None]) + spec[..., None] * .55
    return np.concatenate([np.clip(lit, 0, 1) * hit[..., None], hit[..., None]], -1)


def frame(job):
    up, k = job
    out = 0
    for b in range(BLUR):
        t = min(1.0, (k + b * .075) / (FRAMES - 1))
        left = (1 - t) ** 2.0
        r = rot((.35, .1, 1), 2.35 * np.pi * left) @ rot((1, .2, .1), 1.5 * np.pi * left) @ rot((0, 1, 0), np.radians(-14) + 1.1 * left)
        out = out + draw(up, r)
        if k == FRAMES - 1:
            break
    out = out / (b + 1)
    out = out.reshape(SIZE, SS, SIZE, SS, 4).mean((1, 3))
    rgb = (out[..., :3] / np.maximum(out[..., 3:], 1e-6)) ** (1 / 1.12)
    return up, k, (np.concatenate([np.clip(rgb, 0, 1), out[..., 3:]], -1) * 255 + .5).astype("uint8")


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    strips = {n: Image.new("RGBA", (SIZE * FRAMES, SIZE)) for n in range(1, 7)}
    with ProcessPoolExecutor(12) as pool:
        for up, k, px in pool.map(frame, [(n, k) for n in range(1, 7) for k in range(FRAMES)]):
            strips[up].paste(Image.fromarray(px), (k * SIZE, 0))
    for n, im in strips.items():
        im.save(out / f"die-{n}.webp", quality=86, method=6)
