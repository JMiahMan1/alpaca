"""Shared image ops for the alpaca edit stack (deterministic, no external deps).

fill_band_deterministic: seamless blank-panel synthesis for text-line removal.
  Vertical interpolation between the two clean gap rows (preserves the
  diagonal glare streak), plus per-column local texture matching from a clean
  panel strip, plus soft edge ramps. Never blends original glyph pixels.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def fill_band_deterministic(
    image: Image.Image,
    y0: int,
    y1: int,
    gap_above: int,
    gap_below: int,
    texture_rows: tuple[int, int] | None = None,
    seed: int = 7,
) -> Image.Image:
    """Replace rows [y0, y1) with synthesized panel content.

    gap_above / gap_below: clean (glyph-free) row indices flanking the band;
    the per-column tone is a linear blend of those two rows, which keeps the
    glare streak continuous through the band. texture_rows: clean strip used
    to match local noise level per column.
    """
    a = np.asarray(image.convert("RGB")).astype(float)
    h, w, _ = a.shape
    y0, y1 = max(0, y0), min(h, y1)
    if gap_above < 0 or gap_below >= h or gap_above >= gap_below:
        raise ValueError("gap rows must bracket the band")

    tr0, tr1 = texture_rows or (gap_below, min(gap_below + 6, h))
    rows = a[y1 : y1 + (y1 - y0)] if y1 + (y1 - y0) <= h else a[tr0:tr1]
    band_h = y1 - y0

    base = np.empty((band_h, w, 3), dtype=float)
    t = np.linspace(0.0, 1.0, band_h)
    for k in range(band_h):
        base[k] = a[gap_above] * (1.0 - t[k]) + a[gap_below] * t[k]

    local_std = np.zeros((band_h, w, 1), dtype=float)
    strip = rows.astype(float)
    if strip.shape[0] >= 3:
        for k in range(band_h):
            for ch in range(3):
                col = strip[:, :, ch]
                spread = col.std(axis=0)
                local_std[k, :, 0] = np.minimum(spread, 6.0)

    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, 1.0, (band_h, w, 3)) * local_std

    edge = np.minimum(np.arange(band_h), np.arange(band_h)[::-1])
    edge = np.clip(edge / 3.0, 0.0, 1.0)[:, None, None]
    fill = np.clip(base + noise * edge, 0, 255)

    out = a.copy()
    out[y0:y1] = fill
    return Image.fromarray(np.clip(out, 0, 255).astype("uint8"))


def _font(path: str | None, size: int) -> Any:
    try:
        return ImageFont.truetype(path or "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf", size)
    except OSError:
        # No usable font file. Pillow still ships one as a TrueType face, and
        # load_default() has taken a `size` argument since 10.1 -- without it
        # the requested size is silently dropped and every composed image gets
        # a fixed ~11px line, which is what the web container (no fonts-*
        # package) would otherwise always render.
        try:
            return ImageFont.load_default(size=size)
        except TypeError:  # Pillow < 10.1
            return ImageFont.load_default()


def _largest_fit(draw: Any, text: str, path: str | None, width: float, height: int) -> tuple[str, Any]:
    """The text broken into the lines, and the font, that make it largest inside ``width`` x ``height``."""
    def wrapped(font: Any) -> str:
        lines: list[str] = []
        for paragraph in text.splitlines() or [""]:
            line = ""
            for word in paragraph.split(" "):
                longer = f"{line} {word}" if line else word
                if line and draw.textlength(longer, font=font) > width:
                    lines.append(line)
                    line = word
                else:
                    line = longer
            lines.append(line)
        return "\n".join(lines)

    size = max(10, int(height * 0.85))
    while True:
        font = _font(path, size)
        lines = wrapped(font)
        left, top, right, bottom = draw.textbbox((0, 0), lines, font=font)
        if size <= 8 or (right - left <= width and bottom - top <= max(height, 1)):
            return lines, font
        size = max(8, int(size * 0.94))


def _luminance(rgb: Any) -> Any:
    c = np.asarray(rgb, dtype="float64")[..., :3] / 255
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return c @ np.array([0.2126, 0.7152, 0.0722])


def _outline_for(image: Image.Image, box: tuple[int, int, int, int], color: tuple[int, int, int]) -> Any:
    """Black or white for the edge of the letters when part of the picture behind them is too close in
    brightness to read them (contrast below 3 to 1, the usual minimum for large text), else None."""
    behind = np.asarray(image.crop(box).convert("RGB"))
    if not behind.size:
        return None
    ink = float(_luminance(color))
    there = _luminance(behind)
    contrast = (np.maximum(there, ink) + 0.05) / (np.minimum(there, ink) + 0.05)
    if np.mean(contrast < 3) < 0.1:
        return None
    return (0, 0, 0) if ink > 0.18 else (255, 255, 255)


def draw_text(
    image: Image.Image,
    text: str,
    band: tuple[int, int],
    font_path: str | None = None,
    font_size: int | None = None,
    color: tuple[int, int, int] = (255, 255, 255),
    align: str = "center",
    seed: int = 7,
) -> Image.Image:
    """Draw text centered in a horizontal band.

    Without a font size the text is as large as the band allows and is broken into lines where that lets it
    be larger; it never runs off the sides of the picture.
    """
    out = image.convert("RGB")
    draw = ImageDraw.Draw(out)
    y0, y1 = band
    band_h = y1 - y0
    if font_size:
        font = _font(font_path, font_size)
    else:
        text, font = _largest_fit(draw, text, font_path, out.width * 0.92, band_h)
    bbox = draw.textbbox((0, 0), text, font=font, align=align)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    x = (out.width - tw) / 2 - bbox[0]
    if align == "left":
        x = 0.0
    y = (y0 + y1) / 2 - th / 2 - bbox[1]
    box = (int(x + bbox[0]), int(y + bbox[1]), int(x + bbox[2]) + 1, int(y + bbox[3]) + 1)
    outline = _outline_for(out, box, color)
    width = max(1, round(getattr(font, "size", th) / 22)) if outline else 0
    draw.text((x, y), text, font=font, fill=color, align=align, stroke_width=width, stroke_fill=outline)
    return out
