"""Only what a provider said may shut a model out, never what the model itself printed."""

import pytest

from curator.probes import classify_output, provider_words

WORK = """$ cat pyproject.toml
You should consider upgrading via the 'pip install --upgrade pip' command.
assert response.status_code == 403, "forbidden"
$ python3 -m pytest -q
E   assert quota == 3
"""


@pytest.mark.parametrize(("end", "state"), [
    ("# The output was truncated\ncat /tmp/run.out\nEEEEE\n", "unknown"),
    ("\x1b[91m\x1b[1mError: \x1b[0mPayment required: add a paid plan\n", "paid_only"),
    ("Error: Rate limit exceeded for model x (limit: 0 input tokens per minute on Free Tier). Please upgrade your tier\n",
     "paid_only"),
    ("! retrying (attempt 10): Provider request failed with HTTP 429: too many requests\n> build\n$ ls\nweb\n", "rate_limited"),
    ("The free usage limit of this model is reached\n", "quota_exhausted"),
])
def test_the_work_of_a_model_is_no_refusal(end, state):
    assert classify_output(provider_words(WORK + end), 1).state == state
