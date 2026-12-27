"""A cancelled job's card offers the same "Fix it, keep the work" button as a rejected one."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CURATOR_JS = ROOT / "web/static/js/curator.js"


def run_node(code):
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js required for curator frontend tests")
    script = (
        "const assert = require('node:assert/strict');\n"
        f"const c = require({json.dumps(str(CURATOR_JS))});\n"
        + code
        + "\n"
    )
    result = subprocess.run([node, "-e", script], capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stdout + result.stderr


def test_cancelled_job_renders_fix_it_keep_the_work_button():
    run_node(
        """
assert.match(c.rejectionBlock({id: 'job_cancelled', state: 'cancelled'}), /Fix it, keep the work/);
assert.match(c.rejectionBlock({id: 'job_cancelled', state: 'cancelled'}), /data-continue-job="job_cancelled"/);
"""
    )


def test_rejected_job_renders_the_button_as_before():
    run_node(
        """
assert.match(c.rejectionBlock({id: 'job_rejected', state: 'rejected', rejection: {reason: 'the spinner never stops'}}), /Fix it, keep the work/);
assert.match(c.rejectionBlock({id: 'job_rejected', state: 'rejected', rejection: {reason: 'the spinner never stops'}}), /data-continue-job="job_rejected"/);
"""
    )


def test_open_job_renders_no_rejection_block():
    run_node(
        """
assert.equal(c.rejectionBlock({id: 'job_running', state: 'running'}), '');
assert.equal(c.rejectionBlock(null), '');
"""
    )
