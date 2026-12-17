import io
import tarfile

import pytest

import sandbox_exec
from sandbox_exec import check_python_static_bugs


def _minimal_png_bytes() -> bytes:
    # Tiny valid PNG-like payload is not needed; _screenshot_has_content only
    # checks bytes in some paths, but we mock _screenshot_has_content in tests.
    return b"\x89PNG\r\n\x1a\nfake"


def test_check_python_static_bugs_catches_name_error_patterns():
    code = """
def bird_hits_pipe(bird, pipes):
    for pipe in pipes:
        if bird.collides(pipe):
            return True
    return False

def update():
    if bird_hits_pipe(bird, pipe_list):
        pass
"""
    issues = check_python_static_bugs(code)
    assert any("undefined name 'pipe_list'" in i for i in issues)

    code2 = """
def save_records():
    with open('x.txt', 'w') as f:
        for r in records:
            f.write(str(r))
save_records()
"""
    issues2 = check_python_static_bugs(code2)
    assert any("undefined name 'records'" in i for i in issues2)

    code3 = """
def save_scores(scores):
    pass

def main():
    save_scores(SCORFILE)
"""
    issues3 = check_python_static_bugs(code3)
    assert any("SCORFILE" in i for i in issues3)


def test_check_python_static_bugs_catches_unboundlocal_and_arity():
    code = """
score = 0
def add():
    score += 1
"""
    issues = check_python_static_bugs(code)
    assert any("UnboundLocalError" in i and "score" in i for i in issues)

    code2 = """
def foo(a, b):
    return a + b

foo(1)
"""
    issues2 = check_python_static_bugs(code2)
    assert any("TypeError" in i and "foo()" in i for i in issues2)


def test_check_python_static_bugs_zero_false_positives_common_idioms():
    code = r'''
from math import *
import os
from collections import defaultdict as dd

class Game:
    def __init__(self):
        self.score = 0
    def update(self, x):
        return self.score + x

def outer(items):
    total = 0
    for i in items:
        total += i
    squares = [x * x for x in items if x > 0]
    mapping = {k: v for k, v in enumerate(items)}
    f = lambda y: y + 1
    try:
        1 / 1
    except Exception as e:
        msg = str(e)
    with open(os.devnull, 'w') as fh:
        fh.write('')
    return squares, mapping, f(total), dd(int), msg

value: int = 3

def annotated(x: "Game") -> "Game":
    return x

if __name__ == "__main__":
    print(outer([1, 2, 3]))
'''
    issues = check_python_static_bugs(code)
    assert issues == []


def test_check_python_static_bugs_syntax_error():
    issues = check_python_static_bugs('def x(:\n    pass')
    assert len(issues) == 1
    assert issues[0].startswith('SyntaxError L')


class _FakeContainer:
    def __init__(self):
        self.files = {}
        self.commands = []

    def exec_run(self, cmd, **kwargs):
        self.commands.append(cmd)
        # simulate success
        return 0, b""

    def put_archive(self, path, data):
        self.files[path] = data

    def get_archive(self, path):
        # return file if present
        if path not in self.files:
            raise FileNotFoundError(path)
        return io.BytesIO(self.files[path]), {}

    def remove(self, force=False):
        return None


def _make_tar_bytes(name, content: bytes) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode='w') as tf:
        info = tarfile.TarInfo(name=name)
        info.size = len(content)
        tf.addfile(info, io.BytesIO(content))
    return buf.getvalue()


def test_run_ui_includes_xdotool_burst_and_crash_detection(monkeypatch):
    container = _FakeContainer()

    # capture files written
    writes = {}

    def fake_put_file(cont, path, data):
        writes[path] = data

    def fake_read_file(cont, path):
        if path == '/tmp/out.png':
            return b'PNG'
        if path == '/tmp/ui_stdout.txt':
            return b'Traceback (most recent call last):\nRuntimeError: boom\n'
        if path == '/tmp/gameplay_crash':
            return b'1'
        if path == '/tmp/gameplay_crash_tail.txt':
            return b'Traceback (most recent call last):\nRuntimeError: boom\n'
        if path == '/tmp/audio_state':
            return b'no-pulseaudio-toolchain'
        return None

    monkeypatch.setattr(sandbox_exec, '_put_file', fake_put_file)
    monkeypatch.setattr(sandbox_exec, '_read_file', fake_read_file)
    monkeypatch.setattr(sandbox_exec, '_screenshot_has_content', lambda b: True)

    result = {'ran': None, 'exit_code': None, 'output': '', 'error': ''}
    out = sandbox_exec._run_ui(container, "print('hi')", 'py', 'python3', 30, result)

    script = writes['/tmp/run_ui.sh'].decode('utf-8', 'replace')
    assert 'xdotool key --clearmodifiers Return' in script
    assert 'xdotool key --clearmodifiers space' in script
    for key in ['Left', 'Right', 'Up', 'Down', 'w', 'a', 's', 'd']:
        assert key in script
    assert 'Escape' not in script
    assert "key --clearmodifiers q" not in script
    assert 'gameplay_crash' in script
    assert "panic:" in script
    assert "panicked at" in script
    assert "Segmentation fault" in script
    assert "SIGSEGV" in script
    assert "AddressSanitizer" in script

    assert out['ran'] is False
    assert out.get('gameplay_crash') is True
    assert 'Crashed during interactive gameplay smoke test:' in out['error']
    assert 'Traceback' in out['error']


def test_run_web_ui_injects_trap_and_fails_on_js_error(monkeypatch):
    container = _FakeContainer()
    writes = {}

    def fake_put_file(cont, path, data):
        writes[path] = data

    def fake_read_file(cont, path):
        if path == '/tmp/out.png':
            return b'PNG'
        if path == '/tmp/ui_stdout.txt':
            return b'[ALPACA_JS_ERROR] ReferenceError: startGame is not defined @10:5\n'
        return None

    monkeypatch.setattr(sandbox_exec, '_put_file', fake_put_file)
    monkeypatch.setattr(sandbox_exec, '_read_file', fake_read_file)
    monkeypatch.setattr(sandbox_exec, '_screenshot_has_content', lambda b: True)

    result = {'ran': None, 'exit_code': None, 'output': '', 'error': ''}
    out = sandbox_exec._run_web_ui(container, "<html><head></head><body><canvas id='c'></canvas></body></html>", 10, result)

    html = writes['/tmp/code.html'].decode('utf-8', 'replace')
    assert '__alpaca_error_marker__' in html
    assert 'window.onerror' in html
    assert "unhandledrejection" in html
    assert 'syntheticInteraction' in html
    assert "ArrowLeft" in html
    assert "ArrowRight" in html

    assert out['ran'] is False
    assert out.get('gameplay_crash') is True
    assert out.get('js_errors')
    assert 'Browser JS runtime error:' in out['error']
    assert 'ReferenceError' in out['error']


def test_grade_code_propagates_static_issues(monkeypatch):
    monkeypatch.setattr(sandbox_exec, 'extract_clean_code', lambda code, lang=None: code)
    # No docker needed: static check runs before docker.
    code = "def f():\n    return missing_name\n"
    gr = sandbox_exec.grade_code(code, 'python')
    assert gr['ran'] is False
    assert gr['lint_passed'] is False
    assert gr.get('static_issues')
    assert 'Static check failed (hidden runtime crash):' in gr['error']


def test_static_js_ts_bash_lint_graceful(monkeypatch):
    # Missing tool should be skipped gracefully.
    class C:
        def exec_run(self, cmd, **kwargs):
            if isinstance(cmd, list) and cmd[:2] == ['bash', '-c'] and 'command -v' in cmd[2]:
                return 1, b''
            return 127, b'node: command not found'

        def put_archive(self, path, data):
            return True

    c = C()
    ok, _err = sandbox_exec._lint_code(c, "console.log('hi')", 'javascript')
    assert ok is True
    ok2, _err2 = sandbox_exec._lint_code(c, "echo hi", 'bash')
    assert ok2 is True
    ok3, _err3 = sandbox_exec._lint_code(c, "const x: number = 1;", 'typescript')
    assert ok3 is True


def test_two_pass_repair_and_functional_pass_fix():
    # This test is a pure logic test on the repair method shape by simulating
    # the behavior contract: after failed repair with ran False/score 0,
    # functional_pass must be False.
    # We test normalize_code_result directly.
    from llm_benchmark_suite import LLMModelBenchmark

    b = LLMModelBenchmark.__new__(LLMModelBenchmark)
    result = {
        'response': 'print(1)',
        'code_ran': False,
        'code_score': 0,
        'code_error': 'Static check failed (hidden runtime crash):\nNameError L1: undefined name x',
        'functional_pass': True,
        'success': True,
        'repaired': False,
        'repair_failed_note': 'Repair attempted but code still failed: still broken',
    }
    b._normalize_code_result(result)
    assert result['functional_pass'] is False
    assert result['success'] is False


@pytest.mark.asyncio
async def test_two_pass_repair_loop_succeeds_on_second_attempt(monkeypatch):
    from llm_benchmark_suite import LLMModelBenchmark

    b = LLMModelBenchmark.__new__(LLMModelBenchmark)
    b.MAX_REPAIR_ATTEMPTS = 2

    calls = {'n': 0}

    async def fake_test_model_proxy(model, test):
        calls['n'] += 1
        return {
            'response': f"```python\nprint('fixed{calls['n']}')\n```",
            'latency': 0.1,
            'tokens_generated': 10,
            'thinking': '',
        }

    def fake_grade_code(code, lang, expected_output=None, ui=False, framework=None, test_id=None):
        # First repair fails, second succeeds.
        if "fixed1" in code:
            return {'ran': False, 'score': 0, 'lint_passed': False, 'error': "NameError: name 'y' is not defined", 'output': ''}
        return {'ran': True, 'score': 100, 'lint_passed': True, 'error': '', 'output': 'ok'}

    monkeypatch.setattr('llm_benchmark_suite.grade_code', fake_grade_code)
    b.test_model_proxy = fake_test_model_proxy
    b._verify_functional_response = lambda test, resp: True
    b._fence_lang = lambda resp: 'python'
    b._infer_lang = lambda resp: 'python'

    original_result = {
        'response': "```python\nprint(x)\n```",
        'code_ran': False,
        'code_score': 0,
        'functional_pass': False,
        'success': False,
        'latency': 1.0,
        'tokens_generated': 5,
    }
    test = {'id': 't1', 'type': 'code', 'lang': 'python', 'prompt': 'print x'}

    attempted = await b._attempt_post_generation_repair(
        'm', test, original_result, original_result['response'], "NameError: name 'x' is not defined", True
    )

    assert attempted is True
    assert calls['n'] == 2
    assert original_result.get('repair_attempts') == 2
    assert original_result.get('repaired') is True
    assert original_result.get('code_ran') is True
    assert original_result.get('functional_pass') is True
    assert original_result.get('success') is True
