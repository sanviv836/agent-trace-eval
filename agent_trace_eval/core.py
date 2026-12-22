"""Step-level evaluation of agent traces and regression gating.

A trace is one agent run::

    {"id": "t1", "success": true,
     "steps": [{"tool": "search", "valid": true, "latency_ms": 120,
                "cost_usd": 0.002, "error": null}],
     "expected_tools": ["search"],
     "answer": "The refund was issued.",
     "evidence": ["Refund issued on 2026-12-01."]}

All metrics are deterministic and computed from the trace file itself.
Groundedness is a lexical-overlap heuristic, not an LLM judge: it is a
cheap tripwire that queues suspicious answers for human review, which is
stated plainly in the README.
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

_STOPWORDS = frozenset(
    "a an the and or of to in on for with is are was were be been it its "
    "this that as at by from".split()
)
_WORD = re.compile(r"[a-z0-9]+")


def content_words(text: str) -> set[str]:
    return {w for w in _WORD.findall(text.lower()) if w not in _STOPWORDS}


def groundedness(answer: str, evidence: list[str]) -> float:
    """Fraction of answer content words that appear in the evidence.

    Returns 1.0 for an empty answer (nothing ungrounded was claimed) and
    0.0 when there is an answer but no evidence to ground it in.
    """
    words = content_words(answer or "")
    if not words:
        return 1.0
    if not evidence:
        return 0.0
    supported: set[str] = set()
    for chunk in evidence:
        supported |= content_words(chunk)
    return len(words & supported) / len(words)


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = math.ceil(pct / 100 * len(ordered))
    return ordered[max(0, min(rank, len(ordered)) - 1)]


def tool_scores(actual: list[str], expected: list[str]) -> tuple[float, float]:
    """Multiset precision/recall of tools called vs tools expected."""
    if not actual and not expected:
        return 1.0, 1.0
    if not actual or not expected:
        return 0.0, 0.0
    overlap = sum((Counter(actual) & Counter(expected)).values())
    return overlap / len(actual), overlap / len(expected)


@dataclass
class Report:
    traces: int = 0
    success_rate: float = 0.0
    invalid_tool_call_rate: float = 0.0
    error_step_rate: float = 0.0
    tool_precision: float = 0.0
    tool_recall: float = 0.0
    avg_steps: float = 0.0
    latency_p50_ms: float = 0.0
    latency_p95_ms: float = 0.0
    avg_cost_usd: float = 0.0
    total_cost_usd: float = 0.0
    groundedness: float = 0.0
    low_groundedness_ids: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "traces": self.traces,
            "success_rate": round(self.success_rate, 4),
            "invalid_tool_call_rate": round(self.invalid_tool_call_rate, 4),
            "error_step_rate": round(self.error_step_rate, 4),
            "tool_precision": round(self.tool_precision, 4),
            "tool_recall": round(self.tool_recall, 4),
            "avg_steps": round(self.avg_steps, 2),
            "latency_p50_ms": round(self.latency_p50_ms, 1),
            "latency_p95_ms": round(self.latency_p95_ms, 1),
            "avg_cost_usd": round(self.avg_cost_usd, 6),
            "total_cost_usd": round(self.total_cost_usd, 6),
            "groundedness": round(self.groundedness, 4),
            "low_groundedness_ids": list(self.low_groundedness_ids),
        }


def evaluate(traces: list[dict], groundedness_floor: float = 0.5) -> Report:
    if not traces:
        raise ValueError("no traces to evaluate")
    steps_total = invalid = errors = 0
    precisions, recalls, latencies, groundings = [], [], [], []
    low: list[str] = []
    total_cost = 0.0
    for trace in traces:
        steps = trace.get("steps") or []
        steps_total += len(steps)
        invalid += sum(1 for s in steps if s.get("valid") is False)
        errors += sum(1 for s in steps if s.get("error"))
        latencies.append(sum(float(s.get("latency_ms") or 0) for s in steps))
        total_cost += sum(float(s.get("cost_usd") or 0) for s in steps)
        precision, recall = tool_scores(
            [s.get("tool", "") for s in steps], list(trace.get("expected_tools") or [])
        )
        precisions.append(precision)
        recalls.append(recall)
        score = groundedness(trace.get("answer") or "", list(trace.get("evidence") or []))
        groundings.append(score)
        if score < groundedness_floor:
            low.append(str(trace.get("id", "?")))
    n = len(traces)
    return Report(
        traces=n,
        success_rate=sum(1 for t in traces if t.get("success")) / n,
        invalid_tool_call_rate=invalid / steps_total if steps_total else 0.0,
        error_step_rate=errors / steps_total if steps_total else 0.0,
        tool_precision=sum(precisions) / n,
        tool_recall=sum(recalls) / n,
        avg_steps=steps_total / n,
        latency_p50_ms=_percentile(latencies, 50),
        latency_p95_ms=_percentile(latencies, 95),
        avg_cost_usd=total_cost / n,
        total_cost_usd=total_cost,
        groundedness=sum(groundings) / n,
        low_groundedness_ids=low,
    )


@dataclass
class Gate:
    """Regression limits for a candidate run vs a baseline run."""

    max_success_drop: float = 0.02
    max_invalid_increase: float = 0.01
    max_groundedness_drop: float = 0.02
    max_p95_increase_pct: float = 10.0
    max_cost_increase_pct: float = 10.0


def _pct_increase(baseline: float, candidate: float) -> float:
    if baseline == 0:
        return 0.0 if candidate == 0 else math.inf
    return (candidate - baseline) / baseline * 100


def compare(baseline: Report, candidate: Report, gate: Gate | None = None) -> dict:
    gate = gate or Gate()
    failures: list[str] = []
    if baseline.success_rate - candidate.success_rate > gate.max_success_drop:
        failures.append(
            f"success_rate dropped {baseline.success_rate:.3f} -> "
            f"{candidate.success_rate:.3f} (allowed drop {gate.max_success_drop})"
        )
    if candidate.invalid_tool_call_rate - baseline.invalid_tool_call_rate > gate.max_invalid_increase:
        failures.append(
            f"invalid_tool_call_rate rose {baseline.invalid_tool_call_rate:.3f} -> "
            f"{candidate.invalid_tool_call_rate:.3f} (allowed rise {gate.max_invalid_increase})"
        )
    if baseline.groundedness - candidate.groundedness > gate.max_groundedness_drop:
        failures.append(
            f"groundedness dropped {baseline.groundedness:.3f} -> "
            f"{candidate.groundedness:.3f} (allowed drop {gate.max_groundedness_drop})"
        )
    p95_pct = _pct_increase(baseline.latency_p95_ms, candidate.latency_p95_ms)
    if p95_pct > gate.max_p95_increase_pct:
        failures.append(
            f"latency_p95_ms rose {p95_pct:.1f}% (allowed {gate.max_p95_increase_pct}%)"
        )
    cost_pct = _pct_increase(baseline.avg_cost_usd, candidate.avg_cost_usd)
    if cost_pct > gate.max_cost_increase_pct:
        failures.append(
            f"avg_cost_usd rose {cost_pct:.1f}% (allowed {gate.max_cost_increase_pct}%)"
        )
    return {
        "passed": not failures,
        "failures": failures,
        "baseline": baseline.as_dict(),
        "candidate": candidate.as_dict(),
    }


def load_traces(path: str | Path) -> list[dict]:
    traces = []
    for lineno, line in enumerate(Path(path).read_text().splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            traces.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{lineno}: invalid JSON: {exc}") from exc
    if not traces:
        raise ValueError(f"{path}: no traces found")
    return traces
