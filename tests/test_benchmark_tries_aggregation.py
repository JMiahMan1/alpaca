"""Hermetic unit tests for the multi-try tries aggregation contract.

Exercises the production aggregation path (LLMModelBenchmark._aggregate_tries)
with stubbed per-try results scored via _score_test (rubric/lint already
applied to each stub, mirroring the per-try lifecycle). No pygame, sandbox,
or network required.
"""

import json
import statistics

import pytest

from llm_benchmark_suite import LLMModelBenchmark


def _make_try(code_score, rubric_fraction, resp_text="print('hello')"):
    return {
        "code_score": code_score,
        "code_ran": True,
        "functional_pass": True,
        "rubric": {"fraction": rubric_fraction, "score": 100},
        "response": resp_text,
        "success": True,
    }


class TestBenchmarkTriesAggregation:
    @pytest.fixture
    def bm(self):
        return LLMModelBenchmark.__new__(LLMModelBenchmark)

    def _scored_tries(self, bm, test, specs):
        results = [_make_try(code_score=cs, rubric_fraction=rf) for cs, rf in specs]
        for r in results:
            r["score"] = bm._score_test(test, r)
        return results

    def test_per_try_own_score_retained(self, bm):
        test = {"id": "test_agg", "type": "code"}
        all_test_results = self._scored_tries(bm, test, [(100, 1.0), (80, 0.5), (60, 0.0)])
        per_try_scores = [r["score"] for r in all_test_results]

        base = LLMModelBenchmark._aggregate_tries(all_test_results, "code")

        for i, expected in enumerate(per_try_scores):
            assert base["tries_results"][i]["score"] == expected
            assert "tries_results" not in base["tries_results"][i]
            assert "code_score_median" not in base["tries_results"][i]
            assert "code_score_best" not in base["tries_results"][i]

        median_score = float(statistics.median(per_try_scores))
        assert base["score"] == int(median_score)
        assert base["code_score_median"] == median_score
        assert base["code_score_best"] == float(max(per_try_scores))
        assert "score_median" not in base
        assert "score_best" not in base
        assert base["success"] == (base["score"] >= 50)
        assert base["functional_pass"] == base["success"]

        reparsed = json.loads(json.dumps(base))
        for i, expected in enumerate(per_try_scores):
            assert reparsed["tries_results"][i]["score"] == expected

    def test_reported_success_matches_median(self, bm):
        test = {"id": "test_fail", "type": "code"}
        all_test_results = self._scored_tries(bm, test, [(40, 0.5), (30, 0.5), (50, 0.5)])
        base = LLMModelBenchmark._aggregate_tries(all_test_results, "code")
        assert base["score"] == int(base["code_score_median"])
        assert base["success"] == (base["score"] >= 50)

    def test_no_circular_reference(self, bm):
        test = {"id": "test_nocirc", "type": "code"}
        all_test_results = self._scored_tries(bm, test, [(100, 1.0), (60, 0.5)])
        per_try_scores = [r["score"] for r in all_test_results]
        base = LLMModelBenchmark._aggregate_tries(all_test_results, "code")
        reparsed = json.loads(json.dumps(base))
        assert len(reparsed["tries_results"]) == 2
        assert reparsed["tries_results"][0]["score"] == per_try_scores[0]
        assert reparsed["tries_results"][1]["score"] == per_try_scores[1]
        assert reparsed["tries_results"][0]["score"] != reparsed["score"] or per_try_scores[0] == reparsed["score"]

    def test_rubric_effect_in_per_try_scores(self, bm):
        test = {"id": "test_rubric", "type": "code"}
        all_test_results = self._scored_tries(bm, test, [(100, 1.0), (100, 0.0)])
        assert all_test_results[0]["score"] > all_test_results[1]["score"]
        per_try_scores = [r["score"] for r in all_test_results]
        base = LLMModelBenchmark._aggregate_tries(all_test_results, "code")
        assert base["tries_results"][0]["score"] == per_try_scores[0]
        assert base["tries_results"][1]["score"] == per_try_scores[1]
        assert base["score"] == int(float(statistics.median(per_try_scores)))
        json.dumps(base)

    def test_crash_or_timeout_stays_failure_in_aggregate(self, bm):
        test = {"id": "test_crash", "type": "code"}
        all_test_results = self._scored_tries(bm, test, [(100, 1.0), (100, 1.0), (100, 1.0)])
        # Median/score would pass, but a crashed/timed-out try must fail the aggregate.
        all_test_results[1]["timed_out"] = True
        base = LLMModelBenchmark._aggregate_tries(all_test_results, "code")
        assert base["score"] >= 50
        assert base["success"] is False
        assert base["functional_pass"] is False

        all_test_results2 = self._scored_tries(bm, test, [(100, 1.0), (100, 1.0)])
        all_test_results2[0]["gameplay_crash"] = True
        base2 = LLMModelBenchmark._aggregate_tries(all_test_results2, "code")
        assert base2["score"] >= 50
        assert base2["success"] is False
        assert base2["functional_pass"] is False

    def test_long_output_kept_once_not_per_try(self, bm):
        test = {"id": "test_long", "type": "code"}
        all_test_results = self._scored_tries(bm, test, [(100, 1.0), (80, 0.5), (60, 0.0)])
        long_out = "LONG_OUTPUT_MARKER_" + ("X" * 2000)
        for r in all_test_results:
            r["response"] = long_out
        base = LLMModelBenchmark._aggregate_tries(all_test_results, "code")
        serialized = json.dumps(base)
        # Long output is kept once, not once per try.
        assert serialized.count("LONG_OUTPUT_MARKER_") == 1
