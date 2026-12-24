"""Plays one model-made pygame headless: starts it, presses keys, saves pictures. Runs in a sealed container."""
import os, sys, random, runpy, json, traceback
GL = "OPENGL" in open(sys.argv[1]).read()
os.environ.update(SDL_AUDIODRIVER="dummy", **({} if GL else {"SDL_VIDEODRIVER": "dummy"}))
import pygame
src, out = sys.argv[1], sys.argv[2]; random.seed(4)
SHOTS, END = {30, 240, 500, 900}, 960; n = 0; held = {}; info = {"frames": 0, "error": "", "moving": 0}; last = None
KEYS = [pygame.K_LEFT, pygame.K_RIGHT, pygame.K_UP, pygame.K_DOWN, pygame.K_SPACE, pygame.K_a, pygame.K_d, pygame.K_w]
real_pressed, real_flip, real_update = pygame.key.get_pressed, pygame.display.flip, pygame.display.update
class Pressed:
    def __getitem__(self, k): return k in held
    def __len__(self): return 512
pygame.key.get_pressed = lambda: Pressed()
pygame.time.Clock = type("Clock", (), {"tick": lambda s, f=60: int(1000 / (f or 60)), "tick_busy_loop": lambda s, f=60: 16, "get_fps": lambda s: 60.0, "get_time": lambda s: 16, "get_rawtime": lambda s: 5})
base = pygame.time.get_ticks
pygame.time.get_ticks = lambda: int(n * 1000 / 60) + 1000
pygame.time.wait = pygame.time.delay = lambda ms: ms
def tap(k): 
    held[k] = n + random.randint(6, 40)
    pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=k, mod=0, unicode=" " if k == pygame.K_SPACE else "", scancode=0))
def picture():
    s = pygame.display.get_surface()
    if not (s and s.get_flags() & pygame.OPENGL): return s
    from OpenGL.GL import glReadPixels, GL_RGB, GL_UNSIGNED_BYTE, glPixelStorei, GL_PACK_ALIGNMENT
    glPixelStorei(GL_PACK_ALIGNMENT, 1); w, h = s.get_size()
    d = glReadPixels(0, 0, w, h, GL_RGB, GL_UNSIGNED_BYTE)
    return pygame.transform.flip(pygame.image.frombytes(bytes(d), (w, h), "RGB"), False, True)
def step(*a):
    global n, last
    n += 1; info["frames"] = n; s = picture() if n % 30 == 0 else pygame.display.get_surface()
    if s and n % 30 == 0:
        b = pygame.image.tobytes(pygame.transform.smoothscale(pygame.Surface.convert(s, 24), (64, 48)), "RGB")
        info["moving"] += b != last; last = b
    if n in SHOTS and s: pygame.image.save(s, f"{out}-{n}.png")
    for k in [k for k, t in held.items() if t < n]:
        del held[k]; pygame.event.post(pygame.event.Event(pygame.KEYUP, key=k, mod=0, scancode=0))
    if n == 40:
        for k in (pygame.K_RETURN, pygame.K_SPACE): tap(k)
        if s: pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=s.get_rect().center)); pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=s.get_rect().center))
    if n > 50 and n % 14 == 0: tap(random.choice(KEYS))
    if n >= END: print(json.dumps(info)); sys.stdout.flush(); os._exit(0)
pygame.display.flip = lambda: (step(), real_flip())
pygame.display.update = lambda *a: (real_update(*a), step())
# A title screen may wait for a key without drawing: looking for events counts as a frame then.
drawn = -1
def polled(real):
    def f(*a, **k):
        global drawn
        if drawn == n: step()
        drawn = n
        return real(*a, **k)
    return f
pygame.event.get, pygame.event.poll = polled(pygame.event.get), polled(pygame.event.poll)
real_wait = pygame.event.wait
def wait(*a, **k):
    while not pygame.event.peek(): step()
    return real_wait(*a, **k)
pygame.event.wait = wait
try: runpy.run_path(src, run_name="__main__"); info["error"] = "ended by itself"
except SystemExit: info["error"] = "ended by itself"
except BaseException as e: info["error"] = "".join(traceback.format_exception_only(e)).strip()[:200]
print(json.dumps(info))
