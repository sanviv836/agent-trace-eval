# agent-trace-eval

Step-level evaluation of AI agent traces, with a regression gate you can
run in CI before a prompt, model, or tool change ships.

Personal project by Sanvitha Reddy. It distils the evaluation pattern I use
in production agent work — measure success, invalid tool calls,
groundedness, latency, and cost on every change, and block the release
when any of them regress — into a small, dependency-free tool.

## What it measures

From a JSONL file of agent traces (one run per line):

- **success rate** — share of traces marked successful
- **invalid tool call rate** and **error step rate** — step-level, so one
  bad call in a long trace still counts
- **tool precision / recall** — tools actually called vs `expected_tools`
  (multiset, so duplicate calls count)
- **latency p50 / p95** per trace and **average / total cost**
- **groundedness** — fraction of answer content words supported by the
  trace's evidence, plus the IDs of traces below a floor for human review

## Regression gate

```bash
python -m agent_trace_eval compare examples/baseline.jsonl examples/candidate.jsonl
echo $?   # 0 = gate passed, 1 = regression, 2 = bad input
```

The gate fails when, versus the baseline run, success rate drops more
than 2 points, invalid tool calls rise more than 1 point, groundedness
drops more than 2 points, or p95 latency / average cost rise more than
10%. Every limit is a CLI flag, e.g. `--max-p95-increase-pct 25`.

`examples/regressed.jsonl` shows a run that fails all five checks.

## Trace format

```json
{"id": "t1", "success": true,
 "steps": [{"tool": "search", "valid": true, "latency_ms": 120,
            "cost_usd": 0.002, "error": null}],
 "expected_tools": ["search"],
 "answer": "The refund was issued.",
 "evidence": ["Refund issued on 2026-12-01."]}
```

## Run it

```bash
python -m agent_trace_eval eval examples/baseline.jsonl
python -m unittest discover -s tests   # 25 tests, stdlib only
```

## Honest limits

- Groundedness is a lexical-overlap heuristic, **not** an LLM judge. It
  penalises correct paraphrases and cannot detect subtle factual errors.
  Its job is a cheap tripwire that queues suspicious traces for human
  review before release, not a quality verdict.
- `success` and `expected_tools` come from your own labelling; the tool
  measures against them, it does not create ground truth.
- Latency and cost are whatever your tracing recorded; nothing here
  benchmarks a model or provider.
- Example traces are synthetic and small (10 per file), for demonstrating
  the gate, not for drawing conclusions about any real system.

## Related projects

- [mcp-agent-gateway](https://github.com/sanviv836/mcp-agent-gateway) —
  MCP tool routing, guardrails, evaluation harness, human approvals
- [rag-citation-guard](https://github.com/sanviv836/rag-citation-guard) —
  citation-grounded RAG with abstention and PHI redaction
- [llm-router-budget](https://github.com/sanviv836/llm-router-budget) —
  cost/latency-aware model routing with budget caps
