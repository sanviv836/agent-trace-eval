"""CLI: `python -m agent_trace_eval eval traces.jsonl`
        `python -m agent_trace_eval compare baseline.jsonl candidate.jsonl`

Exit codes: 0 = ok / gate passed, 1 = gate failed, 2 = bad input.
That makes `compare` usable directly as a CI release gate.
"""
from __future__ import annotations

import argparse
import json
import sys

from .core import Gate, compare, evaluate, load_traces


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="agent-trace-eval")
    sub = parser.add_subparsers(dest="command", required=True)

    p_eval = sub.add_parser("eval", help="evaluate one trace file")
    p_eval.add_argument("traces")

    p_cmp = sub.add_parser("compare", help="gate a candidate run against a baseline")
    p_cmp.add_argument("baseline")
    p_cmp.add_argument("candidate")
    p_cmp.add_argument("--max-success-drop", type=float, default=Gate.max_success_drop)
    p_cmp.add_argument("--max-invalid-increase", type=float, default=Gate.max_invalid_increase)
    p_cmp.add_argument("--max-groundedness-drop", type=float, default=Gate.max_groundedness_drop)
    p_cmp.add_argument("--max-p95-increase-pct", type=float, default=Gate.max_p95_increase_pct)
    p_cmp.add_argument("--max-cost-increase-pct", type=float, default=Gate.max_cost_increase_pct)

    args = parser.parse_args(argv)
    try:
        if args.command == "eval":
            print(json.dumps(evaluate(load_traces(args.traces)).as_dict(), indent=2))
            return 0
        gate = Gate(
            max_success_drop=args.max_success_drop,
            max_invalid_increase=args.max_invalid_increase,
            max_groundedness_drop=args.max_groundedness_drop,
            max_p95_increase_pct=args.max_p95_increase_pct,
            max_cost_increase_pct=args.max_cost_increase_pct,
        )
        result = compare(
            evaluate(load_traces(args.baseline)),
            evaluate(load_traces(args.candidate)),
            gate,
        )
        print(json.dumps(result, indent=2))
        return 0 if result["passed"] else 1
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
