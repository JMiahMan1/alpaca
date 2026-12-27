"""Draws the picture in the middle of the Jubilee board: Jerusalem at dawn, as one small SVG file."""
import itertools
import pathlib
import random
import sys

W, H = 1100, 692
r = random.Random(7)
o = []
def add(s): o.append(s)
def path(d, fill, extra=""): add(f'<path d="{d}" fill="{fill}"{extra}/>')

add(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" preserveAspectRatio="xMidYMid slice"><defs>'
    '<linearGradient id="s" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#160c44"/><stop offset=".34" stop-color="#37207d"/><stop offset=".52" stop-color="#7a3a8c"/>'
    '<stop offset=".64" stop-color="#d9736b"/><stop offset=".72" stop-color="#ffc06a"/></linearGradient>'
    '<radialGradient id="g" cx=".5" cy=".5" r=".5"><stop offset="0" stop-color="#fff3c4" stop-opacity=".95"/><stop offset=".3" stop-color="#ffd27a" stop-opacity=".55"/><stop offset="1" stop-color="#ffb35c" stop-opacity="0"/></radialGradient>'
    '<linearGradient id="c" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#4b2560"/><stop offset="1" stop-color="#241043"/></linearGradient>'
    '<linearGradient id="d" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#241043"/><stop offset=".45" stop-color="#170a33"/><stop offset="1" stop-color="#10062a"/></linearGradient></defs>')
add(f'<rect width="{W}" height="{H}" fill="url(#s)"/>')
for _ in range(120):
    y = 330 * r.random() ** 1.5
    add(f'<circle cx="{r.uniform(0, W):.0f}" cy="{y:.0f}" r="{r.choice((.9, 1.1, 1.5, 2.1))}" fill="#fff6d8" opacity="{(1 - y / 380) * r.uniform(.45, 1):.2f}"/>')
add('<ellipse cx="550" cy="478" rx="430" ry="230" fill="url(#g)"/>')
def hill(base, amp, step, color, op=1.0):
    x, pts = -20, []
    while x < W + step:
        pts.append((x, base - amp * r.random()))
        x += step
    d = f"M{pts[0][0]} {H}L{pts[0][0]} {pts[0][1]:.0f}"
    for a, b in itertools.pairwise(pts):
        m = (a[0] + b[0]) / 2
        d += f"C{m:.0f} {a[1]:.0f} {m:.0f} {b[1]:.0f} {b[0]} {b[1]:.0f}"
    path(d + f"V{H}Z", color, f' opacity="{op}"')
hill(470, 56, 150, "#a4506f", .75)
hill(492, 40, 110, "#6d3468")
# the city: houses with flat roofs and domes behind the wall
x = 150
while x < 950:
    w, h = r.randint(34, 66), r.randint(34, 92) + int(46 * max(0, 1 - abs(x - 550) / 260))
    y = 560 - h
    add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="url(#c)"/><rect x="{x - 2}" y="{y - 5}" width="{w + 4}" height="6" fill="#5b3070"/>')
    if r.random() < .38:
        path(f"M{x + 6} {y - 5}a{w / 2 - 6} {w / 2 - 6} 0 0 1 {w - 12} 0Z", "#8a4d74")
    for _ in range(r.randint(1, 3)):
        add(f'<rect x="{x + r.randint(6, w - 13)}" y="{y + r.randint(8, max(9, h - 44))}" width="6" height="10" rx="3" fill="#ffd27a"/>')
    x += w + r.choice((0, 0, 3, 8))
# the temple on its hill
path("M470 560V420H630V560Z", "#3a1c56")
path("M462 420H638V408H462Z", "#f2b866")
path("M478 408L550 372L622 408Z", "#c98352")
for k in range(5):
    add(f'<rect x="{484 + k * 29}" y="424" width="13" height="80" fill="#e8b071" opacity=".85"/>')
add('<rect x="538" y="440" width="24" height="64" rx="12" fill="#ffe6a3"/>')
# the wall with its towers and gate
wall = "M-10 700V540"
for _ in range(56):
    wall += "h10v-9h10v9"
path(wall + "V700Z", "url(#d)")
for tx in (90, 330, 716, 956):
    d = f"M{tx} 600V508"
    for _ in range(3):
        d += "h9v-10h9v10"
    path(d + "V600Z", "#2b1450")
    add(f'<rect x="{tx + 23}" y="530" width="8" height="16" rx="4" fill="#ffd27a"/>')
path("M512 600V566a38 38 0 0 1 76 0V600Z", "#a4623f")
path("M522 600V568a28 28 0 0 1 56 0V600Z", "#3a1748")
# palms in the corners
def palm(x, y, s):
    path(f"M{x - 5 * s} {y}C{x - 2 * s} {y - 50 * s} {x + 2 * s} {y - 90 * s} {x + 12 * s} {y - 130 * s}L{x + 18 * s} {y - 129 * s}C{x + 10 * s} {y - 88 * s} {x + 7 * s} {y - 50 * s} {x + 7 * s} {y}Z", "#0d0524")
    cx, cy = x + 15 * s, y - 130 * s
    for ax, ay, bx, by in ((-34, -34, -72, 4), (-42, -8, -62, 38), (34, -36, 74, 0), (44, -8, 62, 40), (-14, -46, -44, -44), (16, -48, 50, -42)):
        path(f"M{cx} {cy}Q{cx + ax * s} {cy + ay * s} {cx + bx * s} {cy + by * s}Q{cx + ax * .55 * s} {cy + ay * .3 * s} {cx} {cy}Z", "#0d0524")
palm(48, 692, 1.35)
palm(1036, 692, 1.2)
palm(120, 700, .85)
add("</svg>")
pathlib.Path(sys.argv[1]).write_text("".join(o), encoding="utf-8")
