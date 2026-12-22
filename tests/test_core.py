import json
import tempfile
import unittest
from pathlib import Path

from agent_trace_eval import Gate, compare, evaluate, groundedness, load_traces, tool_scores
from agent_trace_eval.cli import main


def trace(**overrides):
    base = {
        "id": "t1",
        "success": True,
        "steps": [
            {"tool": "search", "valid": True, "latency_ms": 100, "cost_usd": 0.01, "error": None},
            {"tool": "refund", "valid": True, "latency_ms": 200, "cost_usd": 0.02, "error": None},
        ],
        "expected_tools": ["search", "refund"],
        "answer": "Refund issued for the duplicate charge.",
        "evidence": ["Refund issued for duplicate charge."],
    }
    base.update(overrides)
    return base


class GroundednessTests(unittest.TestCase):
    def test_fully_grounded(self):
        self.assertEqual(groundedness("refund issued", ["refund issued today"]), 1.0)

    def test_ungrounded_answer_scores_low(self):
        self.assertLess(groundedness("premium forever free", ["refund issued"]), 0.5)

    def test_empty_answer_is_grounded(self):
        self.assertEqual(groundedness("", ["anything"]), 1.0)

    def test_no_evidence_scores_zero(self):
        self.assertEqual(groundedness("refund issued", []), 0.0)

    def test_stopwords_ignored(self):
        self.assertEqual(groundedness("the refund is issued", ["refund issued"]), 1.0)


class ToolScoreTests(unittest.TestCase):
    def test_exact_match(self):
        self.assertEqual(tool_scores(["a", "b"], ["b", "a"]), (1.0, 1.0))

    def test_extra_tool_hurts_precision(self):
        precision, recall = tool_scores(["a", "b", "c"], ["a", "b"])
        self.assertAlmostEqual(precision, 2 / 3)
        self.assertEqual(recall, 1.0)

    def test_missing_tool_hurts_recall(self):
        precision, recall = tool_scores(["a"], ["a", "b"])
        self.assertEqual(precision, 1.0)
        self.assertEqual(recall, 0.5)

    def test_duplicates_counted_as_multiset(self):
        precision, recall = tool_scores(["a", "a"], ["a"])
        self.assertEqual(precision, 0.5)
        self.assertEqual(recall, 1.0)

    def test_both_empty(self):
        self.assertEqual(tool_scores([], []), (1.0, 1.0))


class EvaluateTests(unittest.TestCase):
    def test_perfect_run(self):
        report = evaluate([trace(), trace(id="t2")])
        self.assertEqual(report.success_rate, 1.0)
        self.assertEqual(report.invalid_tool_call_rate, 0.0)
        self.assertEqual(report.tool_precision, 1.0)
        self.assertEqual(report.latency_p95_ms, 300)
        self.assertAlmostEqual(report.avg_cost_usd, 0.03)

    def test_invalid_and_error_steps(self):
        bad = trace(steps=[{"tool": "x", "valid": False, "latency_ms": 10,
                            "cost_usd": 0, "error": "bad tool"}])
        report = evaluate([trace(), bad])
        self.assertAlmostEqual(report.invalid_tool_call_rate, 1 / 3)
        self.assertAlmostEqual(report.error_step_rate, 1 / 3)

    def test_low_groundedness_ids_flagged(self):
        report = evaluate([trace(), trace(id="bad", answer="premium forever free")])
        self.assertEqual(report.low_groundedness_ids, ["bad"])

    def test_empty_traces_rejected(self):
        with self.assertRaises(ValueError):
            evaluate([])

    def test_missing_fields_tolerated(self):
        report = evaluate([{"id": "bare"}])
        self.assertEqual(report.success_rate, 0.0)
        self.assertEqual(report.avg_steps, 0.0)


class CompareTests(unittest.TestCase):
    def test_identical_runs_pass(self):
        result = compare(evaluate([trace()]), evaluate([trace()]))
        self.assertTrue(result["passed"])
        self.assertEqual(result["failures"], [])

    def test_success_drop_fails_gate(self):
        candidate = [trace(success=False), trace(id="t2", success=False)]
        result = compare(evaluate([trace(), trace(id="t2")]), evaluate(candidate))
        self.assertFalse(result["passed"])
        self.assertTrue(any("success_rate" in f for f in result["failures"]))

    def test_latency_regression_fails_gate(self):
        slow = trace(steps=[{"tool": "search", "valid": True, "latency_ms": 900,
                             "cost_usd": 0.01, "error": None}])
        result = compare(evaluate([trace()]), evaluate([slow]))
        self.assertFalse(result["passed"])
        self.assertTrue(any("latency_p95" in f for f in result["failures"]))

    def test_custom_gate_can_allow_drop(self):
        candidate = evaluate([trace(success=False)])
        result = compare(evaluate([trace()]), candidate, Gate(max_success_drop=1.0))
        self.assertTrue(result["passed"])


class LoadAndCliTests(unittest.TestCase):
    def _write(self, lines):
        handle = tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False)
        handle.write("\n".join(lines))
        handle.close()
        return handle.name

    def test_load_traces_skips_blank_lines(self):
        path = self._write([json.dumps(trace()), "", json.dumps(trace(id="t2"))])
        self.assertEqual(len(load_traces(path)), 2)

    def test_load_traces_reports_bad_line(self):
        path = self._write([json.dumps(trace()), "not json"])
        with self.assertRaisesRegex(ValueError, ":2:"):
            load_traces(path)

    def test_cli_eval_exit_zero(self):
        path = self._write([json.dumps(trace())])
        self.assertEqual(main(["eval", path]), 0)

    def test_cli_compare_gate_failure_exit_one(self):
        baseline = self._write([json.dumps(trace())])
        candidate = self._write([json.dumps(trace(success=False))])
        self.assertEqual(main(["compare", baseline, candidate]), 1)

    def test_cli_bad_input_exit_two(self):
        self.assertEqual(main(["eval", "/nonexistent/traces.jsonl"]), 2)

    def test_example_files_gate_as_documented(self):
        examples = Path(__file__).resolve().parent.parent / "examples"
        baseline = evaluate(load_traces(examples / "baseline.jsonl"))
        candidate = evaluate(load_traces(examples / "candidate.jsonl"))
        regressed = evaluate(load_traces(examples / "regressed.jsonl"))
        self.assertTrue(compare(baseline, candidate)["passed"])
        self.assertFalse(compare(baseline, regressed)["passed"])


if __name__ == "__main__":
    unittest.main()
