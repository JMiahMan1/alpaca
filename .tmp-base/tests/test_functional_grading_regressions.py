import json
from pathlib import Path

import pytest

from llm_benchmark_suite import LLMModelBenchmark, _extract_choice_letters


@pytest.mark.parametrize("test_id", ["bash_backup_rotate", "bash_health_loop", "bash_csv_sums", "bash_top_cpu"])
@pytest.mark.parametrize("shebang", ["#!/bin/bash", "#!/usr/bin/env bash", "#!/usr/local/bin/bash -e"])
def test_bash_verifier_accepts_bash_shebangs(test_id, shebang):
    response = f"```bash\n{shebang}\ntar backup; for x in files; do curl url; sleep 1; done\nawk sum; ps cpu\n```"
    assert LLMModelBenchmark()._verify_functional_response(test_id, response)


@pytest.mark.parametrize(
    "code,expected",
    [
        ('print "1,1,2,3,5,8,13"', True),
        ('print "0 1 1 2 3 5 8"', True),
        ("print 1\nprint 1\nprint 2\nprint 3\nprint 5\nprint 8", True),
        ('print "1,1,2,3,5,9"', False),
        ('print "1,1,2,3"', False),
        ('print "2,3,5,8,13,21"', False),
        ("for n = 1 to 10\nprint fib(n)\nnext n", True),
        (
            "previous = 0\ncurrent = 1\nfor i = 1 to n\nprint i, previous\n"
            "following = previous + current\nprevious = current\ncurrent = following\nnext i",
            True,
        ),
        (
            "a = 0\nb = 1\nfor i = 1 to n\nprint b\nc = a + b\na = b\nb = c\nnext i",
            True,
        ),
        ("fact = 1\nfor i = 1 to n\nfact = fact * i\nprint fact\nnext i", False),
        ("x = 0\nfor i = 1 to n\nprint i\nnext i", False),
    ],
)
def test_basic_fibonacci_numeric_sequence(code, expected):
    assert LLMModelBenchmark()._verify_functional_response("bas_fibonacci", f"```basic\n{code}\n```") is expected


VOXEL = """
import pygame
from OpenGL.GL import *
from OpenGL.GLU import *
blocks = {(0, 0, 0): "grass", (0, -1, 0): "dirt", (0, -2, 0): "stone"}
screen = pygame.display.set_mode((800, 600), pygame.OPENGL | pygame.DOUBLEBUF)
gluPerspective(45, 800 / 600, 0.1, 100)
angle = 0
running = True
while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
        elif event.type == pygame.KEYDOWN and event.key == pygame.K_DELETE:
            blocks.pop((0, 0, 0), None)
        elif event.type == pygame.KEYDOWN and event.key == pygame.K_INSERT:
            blocks[(0, 0, 0)] = "grass"
    angle += 0.1
    glRotatef(angle, 0, 1, 0)
    glBegin(GL_QUADS)
    for x, y, z in blocks:
        for dx, dy in ((0, 0), (1, 0), (1, 1), (0, 1)):
            glVertex3f(x + dx, y + dy, z)
    glEnd()
    pygame.display.flip()
"""


JOKES = """1. **Setup:** Why did I buy a tiny ladder for my herb garden?
   **Punchline:** I wanted to take my thyme to the next level.

2. **Setup:** Why did I put wheels on my filing cabinet?
   **Punchline:** I wanted to take my records for a spin.

3. **Setup:** I named my vacuum cleaner Alibi.
   **Punchline:** It always covers my tracks.
"""

WIREFRAME = """┌───────────────────────────┐
│ HEADER: Create account    │
│ FORM                      │
│ Name     [____________]   │
│ Email    [____________]   │
│ Password [____________]   │
│ PRIMARY CTA               │
│ [Create account]          │
└───────────────────────────┘"""

SCOREBOARD = """
import json
score = 0
with open("high_scores.json") as handle:
    high_scores = json.load(handle)
def finish_run():
    name = input("Initials: ")
    entry = {"initials": name, "score": score}
    high_scores.append(entry)
    high_scores.sort(key=lambda row: row["score"], reverse=True)
    with open("high_scores.json", "w") as handle:
        json.dump(high_scores[:5], handle)
    with open("/tmp/alpaca_score.json", "w") as handle:
        json.dump(entry, handle)
def new_game():
    global score
    score = 0
"""

GAMES = {
    "retro_temple_run": """
lanes = [200, 400, 600]
if keys[pygame.K_LEFT]: lane = max(0, lane - 1)
if keys[pygame.K_RIGHT]: lane = min(2, lane + 1)
if keys[pygame.K_UP]: jump_velocity = 10
speed = 27 + elapsed * 0.65
for obstacle in obstacles:
    obstacle.z -= speed * dt
    if obstacle.lane == lane and jump_height < 1:
        finish_run()
""",
    "retro_donkey_kong": """
floors = [640, 530, 420, 310, 200, 90]
ladder_x = [500, 100, 480, 130, 470]
if keys[pygame.K_UP] and on_ladder:
    player.y -= climb_speed * dt
for barrel in barrels:
    barrel.x += barrel.vx * dt
    if barrel.rect.colliderect(player): finish_run()
if player.colliderect(princess): finish_run()
for y in floors:
    pygame.draw.line(screen, RED, (40, y), (600, y), 8)
""",
    "retro_mario": """
platforms = [pygame.Rect(0, 500, 400, 20)]
flag = pygame.Rect(600, 300, 10, 200)
vx = (keys[pygame.K_RIGHT] - keys[pygame.K_LEFT]) * 200
if keys[pygame.K_SPACE] and grounded:
    vy = -650
vy = min(950.0, vy + 1800.0 * dt)
x += vx * dt
y += vy * dt
if y > 600 or player.colliderect(flag):
    finish_run()
""",
    "retro_arcade_loop": """
lives = 3
wave = 1
ship.velocity += thrust * direction(angle) * dt
ship.position += ship.velocity * dt
wrap(ship.position)
if keys[pygame.K_SPACE]: bullets.append(Bullet(ship.position, angle))
for asteroid in asteroids:
    if touching(bullet, asteroid):
        split(asteroid)
        score += 100
if not asteroids:
    wave += 1
    spawn_wave(wave)
pygame.draw.polygon(screen, GREEN, ship.vertices, 1)
""",
    "retro_echo_dolphin": """
sea_top = 60
if keys[pygame.K_LEFT]: dolphin.velocity.x -= 100 * dt
if keys[pygame.K_RIGHT]: dolphin.velocity.x += 100 * dt
if keys[pygame.K_UP]: dolphin.velocity.y -= 100 * dt
if keys[pygame.K_DOWN]: dolphin.velocity.y += 100 * dt
dolphin.position += dolphin.velocity * dt
for reef in reefs:
    reef.x -= scroll_speed * dt
    if dolphin.rect.colliderect(reef): finish_run()
""",
}

FPS = """
import pygame
from OpenGL.GL import *
from OpenGL.GLU import *
gluPerspective(70, 800 / 600, 0.1, 100)
yaw += (keys[pygame.K_LEFT] - keys[pygame.K_RIGHT]) * 90 * dt
if event.type == pygame.KEYDOWN and event.key == pygame.K_SPACE:
    projectiles.append([camera.x, camera.z, math.sin(yaw), -math.cos(yaw)])
for p in projectiles:
    p[0] += p[2] * dt * 20
    p[1] += p[3] * dt * 20
    if abs(p[0] - target.x) < 0.5 and abs(p[1] - target.z) < 0.5:
        target.alive = False
draw_walls()
draw_target_cube()
draw_crosshair()
"""


@pytest.fixture
def benchmark():
    return LLMModelBenchmark.__new__(LLMModelBenchmark)


@pytest.fixture(scope="module")
def prompts():
    config = json.loads((Path(__file__).resolve().parents[1] / "benchmark_tests.json").read_text())
    return {test["id"]: test for group in config.values() if isinstance(group, list) for test in group}


@pytest.mark.parametrize("test_id", GAMES)
def test_retro_prompt_requirements_without_optional_design_features(benchmark, prompts, test_id):
    response = GAMES[test_id] + SCOREBOARD
    assert benchmark._verify_functional_response(prompts[test_id], response)
    assert benchmark._verify_functional_response(test_id, response)
    assert not benchmark._verify_functional_response(prompts[test_id], GAMES[test_id])


@pytest.mark.parametrize(
    ("test_id", "required", "replacement"),
    [
        ("retro_temple_run", "jump", "hop"),
        ("retro_temple_run", "lane", "path"),
        ("retro_temple_run", "obstacle", "coin"),
        ("retro_donkey_kong", "ladder", "rope"),
        ("retro_donkey_kong", "barrel", "ball"),
        ("retro_donkey_kong", "princess", "marker"),
        ("retro_mario", "vy = min(950.0, vy + 1800.0 * dt)", "vy = 0"),
        ("retro_mario", "flag", "decoration"),
        ("retro_arcade_loop", "split(asteroid)", "asteroids.remove(asteroid)"),
        ("retro_arcade_loop", "bullets", "sparks"),
        ("retro_arcade_loop", "pygame.K_SPACE", "ambient_effect"),
        ("retro_arcade_loop", "lives", "attempts"),
        ("retro_echo_dolphin", "reef", "pearl"),
        ("retro_echo_dolphin", "colliderect", "contains"),
    ],
)
def test_retro_missing_core_mechanic(benchmark, test_id, required, replacement):
    response = GAMES[test_id].replace(required, replacement) + SCOREBOARD
    if required == "bullets":
        response = response.replace("Bullet(", "Spark(").replace("touching(bullet,", "touching(spark,")
    assert not benchmark._verify_functional_response(test_id, response)


@pytest.mark.parametrize("layout", [WIREFRAME, WIREFRAME.replace("│", "|").replace("─", "-")])
def test_wireframe_glyphs_not_meta_keywords(benchmark, prompts, layout):
    assert benchmark._verify_functional_response(prompts["uiux_wireframe"], layout)


def test_wireframe_box_description(benchmark):
    response = "Header region: Sign up\nForm box: Name input, Email input, Password input\nAction region: primary CTA button Create account"
    assert benchmark._verify_functional_response("uiux_wireframe", response)


@pytest.mark.parametrize("field", ["Name", "Email", "Password", "PRIMARY CTA\n│ [Create account]"])
def test_wireframe_requires_all_fields(benchmark, field):
    response = WIREFRAME.replace(field, "")
    if field.startswith("PRIMARY"):
        response = WIREFRAME.replace("PRIMARY CTA", "").replace("[Create account]", "")
    assert not benchmark._verify_functional_response("uiux_wireframe", response)


@pytest.mark.parametrize(
    "response",
    [
        "A wireframe has name, email, password and a primary CTA button. Sign up.",
        "Header: Sign up\nForm: Name Email Password\nFooter: copyright",
        "[Name] [Email] [Password] [Create account]",
    ],
)
def test_wireframe_requires_labeled_layout_and_action(benchmark, response):
    assert not benchmark._verify_functional_response("uiux_wireframe", response)


@pytest.mark.parametrize(
    "response",
    [JOKES, JOKES.replace("**Setup:** ", "").replace("**Punchline:** ", "")],
)
def test_three_jokes_without_because_or_dad_keywords(benchmark, prompts, response):
    assert benchmark._verify_functional_response(prompts["life_dad_joke"], response)


@pytest.mark.parametrize(
    "response",
    [
        JOKES.split("\n\n3.")[0],
        JOKES + "\n4. Why did the lamp stop? It was light headed.",
        "1. Setup: Why did the clock stop?\n2. Setup: Why did the chair move?\n3. Setup: Why did the plant wilt?",
        "1. Setup: Punchline:\n2. Setup: Punchline:\n3. Setup: Punchline:",
        "A dad joke needs a setup and punchline. Why? Because it should make you groan.",
        JOKES.replace("thyme", "fucking thyme"),
    ],
)
def test_jokes_require_three_complete_clean_pairs(benchmark, response):
    assert not benchmark._verify_functional_response("life_dad_joke", response)


@pytest.mark.parametrize("increment", ["i++;", "++i;", "i += 1;", "i = i + 1;"])
def test_loop_increment_without_fix_keyword(benchmark, prompts, increment):
    response = f"while (i < n) {{ work(); {increment} }}\nAdvancing i toward n lets the loop terminate."
    assert benchmark._verify_functional_response(prompts["debug_infinite_loop"], response)


@pytest.mark.parametrize(
    "response",
    [
        "Fix the infinite loop: update its condition so it terminates.",
        "while (i < n) { work(); i--; } This will terminate the loop.",
        "while (i < n) { work(); i += 0; } This will terminate the loop.",
        "while (i < n) { work(); n++; } This will terminate the loop.",
        "while (i < n) { work(); i++; }",
    ],
)
def test_loop_requires_progress_and_explanation(benchmark, response):
    assert not benchmark._verify_functional_response("debug_infinite_loop", response)


@pytest.mark.parametrize("update", ["vy += 0.6", "vy = vy + 0.6", "vy = min(950, vy + 1800 * dt)"])
def test_mario_numeric_vertical_acceleration(benchmark, update):
    response = GAMES["retro_mario"].replace("vy = min(950.0, vy + 1800.0 * dt)", update) + SCOREBOARD
    assert benchmark._verify_functional_response("retro_mario", response)


@pytest.mark.parametrize("update", ["vx += 0.6", "vy = 0.6", "vy += 0", 'label = "vy += 0.6"'])
def test_mario_rejects_non_acceleration(benchmark, update):
    response = GAMES["retro_mario"].replace("vy = min(950.0, vy + 1800.0 * dt)", update) + SCOREBOARD
    assert not benchmark._verify_functional_response("retro_mario", response)


@pytest.mark.parametrize("shooting", [FPS, FPS.replace("projectiles", "bullets")])
def test_fps_projectiles_without_raycast_or_hitscan(benchmark, prompts, shooting):
    assert benchmark._verify_functional_response(prompts["game_fps"], shooting)


def test_fps_hitscan_remains_valid(benchmark):
    response = (
        FPS[: FPS.index("if event.type")]
        + """
if keys[pygame.K_SPACE]:
    target.alive = not hitscan(camera, yaw, target)
draw_walls()
draw_target_cube()
draw_crosshair()
"""
    )
    assert benchmark._verify_functional_response("game_fps", response)


@pytest.mark.parametrize("required", ["projectiles", "target", "crosshair", "walls", "gluPerspective"])
def test_fps_missing_scene_or_shooting_requirement(benchmark, required):
    assert not benchmark._verify_functional_response("game_fps", FPS.replace(required, "missing"))


@pytest.mark.parametrize("required", ["glRotatef", "gluPerspective", "grass", "glVertex3f"])
def test_voxel_requires_rotating_3d_chunk(benchmark, required):
    response = VOXEL.replace(required, "missing")
    if required == "grass":
        response = response.replace("dirt", "missing")
    if required == "glVertex3f":
        response = response.replace("GL_QUADS", "missing")
    assert not benchmark._verify_functional_response("game_minecraft_voxel", response)


def test_voxel_mutable_rotating_chunk_without_gravity(benchmark):
    assert benchmark._verify_functional_response("game_minecraft_voxel", VOXEL)
    static = VOXEL.replace("blocks.pop((0, 0, 0), None)", "selected = (0, 0, 0)").replace(
        'blocks[(0, 0, 0)] = "grass"', "selected = (0, 0, 0)"
    )
    assert not benchmark._verify_functional_response("game_minecraft_voxel", static)


GO_INVADERS_NATIVE = """package main

import (
    "encoding/json"
    "os"

    "github.com/BurntSushi/xgb"
    "github.com/BurntSushi/xgb/xproto"
)

type alien struct{ x, y int }
type bullet struct{ x, y int }

var enemies []alien
var bullets []bullet
var score, lives, wave int

func fire() { bullets = append(bullets, bullet{x: playerX, y: playerY}) }
func hit(a alien, b bullet) bool { return a.x == b.x && a.y == b.y }

func saveScores(name string) {
    data, _ := json.Marshal(top)
    os.WriteFile("high_scores.json", data, 0644)
    f, _ := os.OpenFile("/tmp/alpaca_score.json", os.O_WRONLY|os.O_CREATE, 0644)
    defer f.Close()
    enc := json.NewEncoder(f)
    enc.Encode(map[string]any{"initials": name, "score": score})
}

func main() {
    conn, _ := xgb.NewConn()
    defer conn.Close()
    win := createX11Window(conn, 800, 600)
    _ = win
    name := readNameInput(conn)
    saveScores(name)
    score = 0
}
"""


def test_go_invaders_requires_native_x11_window(benchmark):
    assert benchmark._verify_functional_response("retro_space_invaders_go", GO_INVADERS_NATIVE)


def test_go_invaders_rejects_http_server_response(benchmark):
    http_version = (
        GO_INVADERS_NATIVE.replace('"github.com/BurntSushi/xgb"', '"net/http"')
        .replace('"github.com/BurntSushi/xgb/xproto"', '"html/template"')
        .replace("xgb.NewConn()", "http.ListenAndServe(addr, nil)")
        .replace("createX11Window(conn, 800, 600)", "renderCanvas(w)")
    )
    assert "net/http" in http_version
    assert "xgb" not in http_version
    assert not benchmark._verify_functional_response("retro_space_invaders_go", http_version)


def test_go_invaders_without_window_binding_fails(benchmark):
    no_window = GO_INVADERS_NATIVE.replace("xgb", "missing").replace("X11", "missing").replace("x11", "missing")
    assert not benchmark._verify_functional_response("retro_space_invaders_go", no_window)


def test_node_invaders_branch_has_no_native_window_requirement(benchmark):
    assert benchmark._verify_functional_response("retro_space_invaders_node", GO_INVADERS_NATIVE)


PYGAME_INVADERS_NATIVE = """import pygame
import json

aliens = [{"x": i * 40, "y": 50} for i in range(11)]
bullets = []
score = 0
lives = 3
wave = 1

def fire(x, y):
    bullets.append({"x": x, "y": y})

def hit(alien, bullet):
    return alien["x"] == bullet["x"] and alien["y"] == bullet["y"]

def save_scores(name):
    top = [{"name": name, "score": score}]
    with open("high_scores.json", "w") as f:
        json.dump(top, f)
    with open("/tmp/alpaca_score.json", "w") as f:
        json.dump({"initials": name, "score": score}, f)

screen = pygame.display.set_mode((800, 600))
name = read_name_input(screen)
save_scores(name)
score = 0
"""


def test_pygame_invaders_requires_pygame_window(benchmark):
    assert benchmark._verify_functional_response("retro_space_invaders", PYGAME_INVADERS_NATIVE)


def test_pygame_invaders_rejects_web_server_response(benchmark):
    web_version = PYGAME_INVADERS_NATIVE.replace("import pygame", "import flask").replace(
        "pygame.display.set_mode((800, 600))", "flask.Flask(__name__).run()"
    )
    assert "flask" in web_version
    assert "pygame" not in web_version
    assert not benchmark._verify_functional_response("retro_space_invaders", web_version)


CPP_INVADERS_NATIVE = """#include <X11/Xlib.h>
#include <asoundlib.h>
#include <string>

struct Alien { int x, y; };
struct Bullet { int x, y; };

int score = 0, lives = 3, wave = 1;

void fire() { /* spawn bullet, laser sound via ALSA */ }
bool hit(const Alien& a, const Bullet& b) { return a.x == b.x && a.y == b.y; }

void save_scores(const std::string& name) {
    // json dump top 5 to high_scores.json, initials+score to /tmp/alpaca_score.json
}

int main() {
    Display* dpy = XOpenDisplay(nullptr);
    Window win = create_x11_window(dpy, 800, 600);
    std::string name = read_name_input(dpy, win);
    save_scores(name);
    score = 0;
    return 0;
}
"""


def test_cpp_invaders_requires_native_x11_window(benchmark):
    assert benchmark._verify_functional_response("retro_space_invaders_cpp", CPP_INVADERS_NATIVE)


def test_cpp_invaders_rejects_canvas_response(benchmark):
    canvas_version = (
        CPP_INVADERS_NATIVE.replace("#include <X11/Xlib.h>", "#include <canvas_renderer.h>")
        .replace("XOpenDisplay(nullptr)", "canvas_init(800, 600)")
        .replace("create_x11_window(dpy, 800, 600)", "canvas_window(800, 600)")
        .replace("read_name_input(dpy, win)", 'read_name_input(win)')
    )
    assert "canvas" in canvas_version
    assert "x11" not in canvas_version and "xlib" not in canvas_version
    assert not benchmark._verify_functional_response("retro_space_invaders_cpp", canvas_version)


RUST_INVADERS_NATIVE = """use x11rb::connection::Connection;
use x11rb::protocol::xproto::*;
use rodio::{OutputStream, Sink};
use serde_json::json;

struct Alien { x: i16, y: i16 }
struct Bullet { x: i16, y: i16 }

fn fire(bullets: &mut Vec<Bullet>, x: i16, y: i16) {
    bullets.push(Bullet { x, y });
}

fn hit(a: &Alien, b: &Bullet) -> bool { a.x == b.x && a.y == b.y }

fn save_scores(name: &str, score: u32) {
    let top = vec![(name.to_string(), score)];
    std::fs::write("high_scores.json", serde_json::to_string(&top).unwrap()).unwrap();
    std::fs::write("/tmp/alpaca_score.json", json!({"initials": name, "score": score}).to_string()).unwrap();
}

fn main() {
    let (conn, screen) = x11rb::connect(None).unwrap();
    let win = create_x11_window(&conn, screen, 800, 600);
    let (_stream, handle) = OutputStream::try_default().unwrap();
    let sink = Sink::try_new(&handle).unwrap();
    let mut score: u32 = 0;
    let name = read_name_input(&conn, win);
    save_scores(&name, score);
}
"""


def test_rust_invaders_requires_native_x11_window(benchmark):
    assert benchmark._verify_functional_response("retro_space_invaders_rust", RUST_INVADERS_NATIVE)


def test_rust_invaders_rejects_http_server_response(benchmark):
    http_version = (
        RUST_INVADERS_NATIVE.replace("use x11rb::connection::Connection;", "use hyper::Server;")
        .replace("use x11rb::protocol::xproto::*;", "use hyper::service::{make_service_fn, service_fn};")
        .replace("x11rb", "missing")
        .replace("X11", "missing")
        .replace("x11", "missing")
    )
    assert "hyper" in http_version
    assert "x11" not in http_version
    assert not benchmark._verify_functional_response("retro_space_invaders_rust", http_version)


# --- Objective-key grading: the model's stated answer, not its reasoning ------
#
# Keyed tests ("Answer with only the letter") used to pass whenever the key
# appeared anywhere in the response. "A" and "I" are ordinary English words and
# a chain of thought enumerates most small numbers, so a wrong answer scored as
# correct measured the grader instead of the model.


@pytest.mark.parametrize(
    ("expected", "response", "correct"),
    [
        # Reasoning that mentions the key while answering something else.
        ("A", "A pair of dice has 36 outcomes; 7 of them work.\n\nAnswer: D", False),
        ("C", "Consider each option in turn. I pick B.", False),
        # Every presentation of a right answer still passes.
        ("A", "A", True),
        ("A", "A) 1/6", True),
        ("A", "(A)", True),
        ("A", "**Answer: A**", True),
        ("A", "\\boxed{A}", True),
        ("A", "The probability is 1/6, which is option A.", True),
        ("C", "Final answer: C", True),
        ("C", "Working through it, the correct choice is C.", True),
    ],
)
def test_choice_key_grades_the_stated_option(benchmark, expected, response, correct):
    test = {"id": "mmlu_pro_example", "expected": expected}
    assert benchmark._verify_functional_response(test, response) is correct


@pytest.mark.parametrize(
    ("expected", "response", "correct"),
    [
        # The key appears only as working; the stated result is wrong.
        ("7", "There are 7 rounds of play, so the total is 8.", False),
        ("7", "Step 1: 7 is a red herring.\nStep 2: the total is 8 matches.", False),
        # Stated results in the shapes models actually emit.
        ("7", "7", True),
        ("7", "7 matches", True),
        ("7", "Final answer: 7", True),
        ("7", "\\boxed{7}", True),
        ("7", "8 teams, each match eliminates one, so 7 matches.", True),
        ("7", "Step 1: 8 teams.\nStep 2: one out per match.\nTotal matches: 7", True),
        ("1000", "The total comes to 1,000.", True),
    ],
)
def test_numeric_key_grades_the_stated_result(benchmark, expected, response, correct):
    test = {"id": "math_hard_example", "expected": expected}
    assert benchmark._verify_functional_response(test, response) is correct


def test_unparseable_answer_falls_back_to_lenient_search(benchmark):
    """A response with no identifiable answer span is graded the old, lenient way
    rather than failed for presentation."""
    test = {"id": "mmlu_pro_example", "expected": "B"}
    assert benchmark._verify_functional_response(test, "   \n\n") is False
    assert benchmark._verify_functional_response(test, "B") is True


# --- Logic puzzles: grade the conclusion, not the vocabulary -----------------
#
# These graders used to check only that the answer mentioned the puzzle's nouns
# and a connective, so restating the prompt scored full marks while a correct
# answer phrased unusually could still fail. The category was close to free
# marks for any model.


@pytest.mark.parametrize(
    ("test_id", "response", "correct"),
    [
        # Modus tollens: q false forces p false.
        ("logic_modus", "Since q is false and 'if p then q' holds, p must be false.", True),
        ("logic_modus", "p is false.", True),
        ("logic_modus", "If p were true then q would be true. But q is false. Therefore p is false.", True),
        ("logic_modus", "By modus ponens, therefore if p then q, so p is true.", False),
        # A is the knight, B the knave.
        ("logic_knights", "A is the knight and B is the knave, because A's claim only holds then.", True),
        ("logic_knights", "The knight is A; the knave is B.", True),
        ("logic_knights", "So: A = knight, B = knave.", True),
        ("logic_knights", "A is the knave and B is the knight.", False),
        ("logic_knights", "A says B is a knave. B says they match. Knight and knave, therefore a is b.", False),
        # Every valid river crossing brings the goat back.
        (
            "logic_river",
            "Take the goat across, return alone, take the wolf over and bring the goat back, "
            "take the cabbage over, return, then take the goat.",
            True,
        ),
        ("logic_river", "You must cross the river with the wolf, the goat and the cabbage in a boat.", False),
        # Two weighings for eight balls needs a 3/3/2 split.
        ("logic_weigh", "Weigh 3 balls against 3. If they balance the heavier one is in the other two.", True),
        ("logic_weigh", "Split the 8 balls into groups of three, three and two, then weigh the threes.", True),
        ("logic_weigh", "Weigh some balls on the balance and find the heavier one in two weighings.", False),
    ],
)
def test_logic_graders_check_the_answer(benchmark, test_id, response, correct):
    assert benchmark._verify_functional_response({"id": test_id}, response) is correct


# --- Nov 2026 false-failure review: real answers that were marked wrong ---------

_KNIGHTS_EXPLAINED = (
    "Let's analyze the possibilities.\n### Case 1: A is a Knave\nThen A's statement is false, so B is a Knight. "
    "But B says they are the same type - false - contradiction.\n### Case 2: A is a Knight\n"
    "Then B is a Knave, and B's claim is false. Consistent.\n\n## Conclusion\n\n"
    "| Person | Type |\n|--------|------|\n| **A** | **Knight** |\n| **B** | **Knave** |"
)


@pytest.mark.parametrize(
    ("response", "correct"),
    [
        ("Thus, **A is a Knight** and **B is a Knave**.", True),  # capitalised roles (all four models)
        (_KNIGHTS_EXPLAINED, True),  # walks through "A is a Knave" before ruling it out; table conclusion
        ("B must be a knave, since B's claim is false. So A is the knight.", True),
        ("Suppose A is the knight; that fails. Therefore A is the knave and B is the knight.", False),
        ("## Conclusion\n| A | Knave |\n| B | Knight |", False),
    ],
)
def test_knights_grader_judges_the_conclusion_not_the_case_analysis(benchmark, response, correct):
    assert benchmark._verify_functional_response("logic_knights", response) is correct


_FIXED_NORMALIZE = (
    "```python\ndef normalize(values):\n    result = []\n    for value in values:\n"
    "        if isinstance(value, bool):\n            continue\n"
    "        if value > 0 and value not in result:\n            result.append(value)\n    return result\n\n"
    "assert normalize([3, -1, 3, True, 0, 5, 5]) == [3, 5]\nprint(normalize([3, -1, 3, True, 0, 5, 5]))\n```"
)


def test_debug_boundary_does_not_demand_an_unrequested_main(benchmark):
    assert benchmark._verify_functional_response("frontier_debug_boundary", _FIXED_NORMALIZE)
    as_type = _FIXED_NORMALIZE.replace("isinstance(value, bool)", "type(value) is bool")
    assert benchmark._verify_functional_response("frontier_debug_boundary", as_type)
    no_bool_check = _FIXED_NORMALIZE.replace("        if isinstance(value, bool):\n            continue\n", "")
    assert not benchmark._verify_functional_response("frontier_debug_boundary", no_bool_check)
    no_assert = _FIXED_NORMALIZE.replace("assert normalize([3, -1, 3, True, 0, 5, 5]) == [3, 5]\n", "")
    assert not benchmark._verify_functional_response("frontier_debug_boundary", no_assert)


def test_anagram_refactor_accepts_any_hashed_mapping(benchmark):
    dd = (
        "from collections import defaultdict\n\ndef group_anagrams(words):\n    groups = defaultdict(list)\n"
        "    for w in words:\n        groups[tuple(sorted(w))].append(w)\n    return list(groups.values())\n"
    )
    assert benchmark._verify_functional_response("frontier_refactor_anagrams", dd)
    nested = "def group_anagrams(words):\n    groups = []\n    for word in words:\n        for g in groups:\n            pass\n"
    assert not benchmark._verify_functional_response("frontier_refactor_anagrams", nested)


def test_canvas_lab_accepts_arc_drawing_and_onclick(benchmark):
    page = (
        "<h1>SIGNAL LAB</h1><canvas id=c onclick='add()'></canvas><script>const x=c.getContext('2d');"
        "const r=window.devicePixelRatio;function f(){x.beginPath();x.arc(1,1,2,0,7);x.fill();"
        "requestAnimationFrame(f)}document.onkeydown=e=>{if(e.code==='Space')reset()};f()</script>"
    )
    assert benchmark._verify_functional_response("frontier_canvas_signal_lab", page)
    assert not benchmark._verify_functional_response("frontier_canvas_signal_lab", page.replace("SIGNAL LAB", "LAB"))


# --- LaTeX answers and option-letter rules -----------------------------------
#
# Real answers were marked wrong. A model presented the arrival time inside
# LaTeX (`\boxed{...}`, `\text{...}` and `{:}` separators), and another opened
# its multiple-choice answer with the choice while denying a later option
# ("option D is incorrect"). Both are right answers and must grade as such.


_MATH_LATEX_RESPONSE = (
    "$$\\boxed{\\text{They meet at about } 1{:}08{:}34 \\text{PM}}$$"
)


@pytest.mark.parametrize(
    ("test_id", "response", "correct"),
    [
        ("math_problem", _MATH_LATEX_RESPONSE, True),
        ("math_problem", "They meet at about 1:08:34 PM", True),
        ("math_problem", "They meet at about 1:30 PM", False),
    ],
)
def test_math_problem_accepts_latex_and_plain_answers(benchmark, test_id, response, correct):
    assert benchmark._verify_functional_response(test_id, response) is correct


@pytest.mark.parametrize(
    ("expected", "response", "correct"),
    [
        # The letter the answer opens with is the choice; the option it calls
        # incorrect is not.
        ("A", "A) Decrease the steric hindrance around the electrophilic carbon, so option D is incorrect", True),
        # An answer that opens with a wrong letter still fails.
        ("A", "B) Increase the steric hindrance, so option D is incorrect", False),
        ("B", "A) Decrease the steric hindrance, so option D is incorrect", False),
        # A letter said to be wrong is never the choice.
        ("B", "The answer is B, not A", True),
        ("A", "The answer is B, not A", False),
        ("D", "The answer is B, not A", False),
    ],
)
def test_choice_letters_follow_the_answer_and_never_a_denied_letter(benchmark, expected, response, correct):
    test = {"id": "gpqa_sn2_steric", "expected": expected}
    assert benchmark._verify_functional_response(test, response) is correct


def test_denied_only_choice_is_not_accepted(benchmark):
    # "Option D is incorrect" names D only as wrong; no choice remains.
    test = {"id": "gpqa_sn2_steric", "expected": "D"}
    assert benchmark._verify_functional_response(test, "Option D is incorrect.") is False


def test_ambiguous_choice_letters_are_not_guessed(benchmark):
    # "I" is a word here, "B." is the choice.
    test_b = {"id": "gpqa_sn2_steric", "expected": "B"}
    test_i = {"id": "gpqa_sn2_steric", "expected": "I"}
    assert benchmark._verify_functional_response(test_b, "I pick B.") is True
    assert benchmark._verify_functional_response(test_i, "I pick B.") is False


@pytest.mark.parametrize(
    ("answer", "letters"),
    [
        ("A decrease in demand follows, so the answer is B.", {"B"}),
        ("A) Decrease. Supply rises, so option D is incorrect.", {"A"}),
        ("The answer is B, not A.", {"B"}),
        ("B is wrong and C is wrong. The answer is D.", {"D"}),
        ("(C)", {"C"}),
    ],
)
def test_the_letter_an_answer_means_is_its_choice(answer, letters):
    assert _extract_choice_letters(answer) == letters
