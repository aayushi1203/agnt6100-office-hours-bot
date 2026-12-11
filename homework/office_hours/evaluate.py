"""Score the Office Hours Bot on golden.json: routing, answers, cost and latency.

    python evaluate.py                       # every question
    python evaluate.py --only s3 m1          # a few, while debugging (cheaper!)
    python evaluate.py --tag baseline        # label the run; the summary goes to runs.jsonl

Routing is checked against each question's expected `route` ("concepts+syllabus" for a question
that needs both). Answers are judged by a model against `expected`; escalations pass if the run
PAUSED (nothing sent) with the right recipient.

Every model call the BOT makes is metered (tokens, $, seconds, which node). The judge's calls are
not part of the bot's cost, but they are added to your spending ledger (spend.json), and the
script refuses to start once the ledger reaches HOMEWORK_BUDGET_USD (default $4).

This compiles the graph directly (not through `agentship serve`) so it can read the routes from
the graph's state. The send tool is wrapped exactly as AgentShip wraps it, so escalations pause
here too and nothing is ever written to outbox.jsonl.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from agentship_langgraph.tools import to_langchain_tool  # noqa: E402
from langchain_core.messages import HumanMessage  # noqa: E402
from langgraph.checkpoint.memory import InMemorySaver  # noqa: E402

import kb  # noqa: E402
from graph import CHEAP, build_office_hours_graph, make_model, make_models, text_of  # noqa: E402
from meter import BUDGET_USD, Meter, percentile, record_spend, spent  # noqa: E402
from tools.settings import MODEL  # noqa: E402

#: The judge always runs on the cheap model, whatever FAST_MODEL you are experimenting with.
JUDGE_MODEL = CHEAP.get(MODEL.split("/")[0], MODEL)
JUDGE = """You are grading a course chatbot.
QUESTION: {question}
EXPECTED: {expected}
ANSWER: {answer}
Does ANSWER state the facts in EXPECTED, without contradicting them? Extra correct detail is fine.
If EXPECTED says the bot should not find the information, ANSWER passes only if it says so instead
of inventing an answer. Reply with PASS or FAIL, then one short sentence of reasoning."""


async def run_one(app, judge, item: dict) -> tuple[dict, float]:
    meter, judge_meter = Meter(), Meter()
    cfg = {"configurable": {"thread_id": f"eval-{item['id']}-{time.time()}"},
           "recursion_limit": 40, "callbacks": [meter]}
    start = time.perf_counter()
    state = await app.ainvoke({"messages": [HumanMessage(content=item["question"])]}, cfg)
    seconds = round(time.perf_counter() - start, 2)
    route = "+".join(state.get("routes") or ["-"])
    expected_route = "+".join(sorted(item["route"].split("+")))
    row = {"id": item["id"], "question": item["question"], "expected_route": expected_route,
           "route": route, "route_ok": route == expected_route, "seconds": seconds,
           "calls": len(meter.calls), "input_tokens": meter.total("input_tokens"),
           "output_tokens": meter.total("output_tokens"), "usd": meter.total("usd"),
           "by_node": meter.calls}

    if expected_route == "escalate":
        pause = state.get("__interrupt__")
        args = pause[0].value.get("args", {}) if pause else {}
        row |= {"answer": f"PAUSED for approval: email to {args.get('to')}" if pause else "did not pause",
                "answer_ok": bool(pause) and args.get("to") == item["expected_to"]}
    else:
        answer = text_of(state["messages"][-1])
        verdict = text_of(await judge.ainvoke(
            [HumanMessage(content=JUDGE.format(question=item["question"], expected=item["expected"],
                                               answer=answer))],
            {"callbacks": [judge_meter]})).strip()
        row |= {"answer": answer, "answer_ok": verdict.upper().startswith("PASS"), "judge": verdict}
    return row, meter.total("usd") + judge_meter.total("usd")


def summarize(rows: list[dict]) -> dict:
    correct = sum(r["answer_ok"] for r in rows)
    usd = sum(r["usd"] for r in rows)
    return {"n": len(rows), "routing": sum(r["route_ok"] for r in rows) / len(rows),
            "answers": correct / len(rows), "usd": usd, "usd_per_question": usd / len(rows),
            "usd_per_correct": usd / correct if correct else None,
            "p50_s": percentile([r["seconds"] for r in rows], 50),
            "p95_s": percentile([r["seconds"] for r in rows], 95),
            "calls_per_question": sum(r["calls"] for r in rows) / len(rows),
            "input_tokens_per_question": sum(r["input_tokens"] for r in rows) / len(rows)}


async def main(only: list[str], tag: str) -> None:
    if spent() >= BUDGET_USD:
        sys.exit(f"spend.json says you've spent ${spent():.2f}, at your ${BUDGET_USD:.2f} budget. "
                 f"Stopping. Raise HOMEWORK_BUDGET_USD only if you mean to.")
    golden = json.loads((HERE / "golden.json").read_text())
    if only:
        golden = [g for g in golden if g["id"] in only]
    main_model = make_model(MODEL)
    judge = make_model(JUDGE_MODEL)
    tools = [to_langchain_tool(kb.send_ta_email, confirm_writes=True)]  # as AgentShip wraps it
    app = build_office_hours_graph(main_model, tools, make_models(main_model)).compile(
        checkpointer=InMemorySaver())

    rows, run_usd = [], 0.0
    for item in golden:
        row, usd = await run_one(app, judge, item)
        rows.append(row)
        run_usd += usd
        mark = lambda ok: "✅" if ok else "❌"  # noqa: E731
        print(f"{row['id']:>3}  route {mark(row['route_ok'])} {row['route']:<17} "
              f"answer {mark(row['answer_ok'])}  {row['seconds']:>5.1f}s  {row['calls']:>2} calls  "
              f"${row['usd']:.4f}  {row['question'][:44]}")

    by_route: dict[str, list[dict]] = {}
    for r in rows:
        by_route.setdefault(r["expected_route"], []).append(r)
    print("\n| route             | n  | routing | answers | $ / question | p95 latency |"
          "\n|-------------------|----|---------|---------|--------------|-------------|")
    for name, group in [*by_route.items(), ("ALL", rows)]:
        s = summarize(group)
        print(f"| {name:<17} | {s['n']:<2} | {s['routing']:>6.0%}  | {s['answers']:>6.0%}  "
              f"| ${s['usd_per_question']:>11.5f} | {s['p95_s']:>10.1f}s |")

    nodes: dict[str, dict] = {}
    for r in rows:
        for c in r["by_node"]:
            n = nodes.setdefault(c["node"], {"calls": 0, "input_tokens": 0, "usd": 0.0, "model": c["model"]})
            n["calls"] += 1
            n["input_tokens"] += c["input_tokens"]
            n["usd"] += c["usd"]
    print("\n| node         | model                         | calls | input tokens | $       |"
          "\n|--------------|-------------------------------|-------|--------------|---------|")
    for name, n in sorted(nodes.items(), key=lambda kv: -kv[1]["usd"]):
        print(f"| {name:<12} | {n['model'][:29]:<29} | {n['calls']:>5} | {n['input_tokens']:>12} "
              f"| {n['usd']:.4f} |")

    s = summarize(rows)
    per_correct = f"${s['usd_per_correct']:.5f}" if s["usd_per_correct"] is not None else "n/a"
    print(f"\nanswers {s['answers']:.0%} · $ per correct answer {per_correct} · "
          f"p95 latency {s['p95_s']:.1f}s · {s['calls_per_question']:.1f} model calls per question")
    total = record_spend(run_usd)
    print(f"this run cost ${run_usd:.4f} (judge included) · total so far ${total:.2f} "
          f"of your ${BUDGET_USD:.2f} budget")

    (HERE / "results.json").write_text(json.dumps(rows, indent=2))
    with (HERE / "runs.jsonl").open("a") as f:
        f.write(json.dumps({"tag": tag, "time": time.strftime("%Y-%m-%d %H:%M"), "model": MODEL,
                            "only": only} | s) + "\n")
    print("per-question details in results.json; this run's summary appended to runs.jsonl")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="*", default=[], help="question ids to run, e.g. s3 m1")
    parser.add_argument("--tag", default="", help="a label for this run in runs.jsonl, e.g. baseline")
    args = parser.parse_args()
    asyncio.run(main(args.only, args.tag))
