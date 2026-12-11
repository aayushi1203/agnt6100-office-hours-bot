"""Measure what a run costs: every model call's tokens, dollars and seconds, per node.

    meter = Meter()
    await app.ainvoke(inputs, {"callbacks": [meter], ...})
    meter.calls   # [{"node": "grade", "model": "gemini/...", "input_tokens": 812, ...}, ...]

LangChain calls the meter at the start and end of every chat-model call in the graph, including
the subgraph and the concepts agent, and LangGraph tells it which node made the call.

It also keeps a spending ledger (spend.json) so evaluate.py stops before you pass your budget.
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

import litellm
from langchain_core.callbacks import BaseCallbackHandler

HERE = Path(__file__).resolve().parent
LEDGER = HERE / "spend.json"
#: evaluate.py refuses to start once spend.json says you've spent this much. The homework needs
#: well under $5 in total; this leaves room for the runs you do by hand.
BUDGET_USD = float(os.environ.get("HOMEWORK_BUDGET_USD", "4.00"))


def price(model: str, input_tokens: int, output_tokens: int) -> float:
    """US dollars for one call, from LiteLLM's price table (0 for local or unknown models)."""
    try:
        inp, out = litellm.cost_per_token(model=model, prompt_tokens=input_tokens,
                                          completion_tokens=output_tokens)
        return inp + out
    except Exception:  # not in the price table, e.g. a local Ollama model: free
        return 0.0


class Meter(BaseCallbackHandler):
    """Records one row per chat-model call."""

    def __init__(self) -> None:
        self.calls: list[dict] = []
        self._open: dict = {}

    def on_chat_model_start(self, serialized, messages, *, run_id, metadata=None, **kwargs) -> None:
        metadata = metadata or {}
        self._open[run_id] = {"node": metadata.get("langgraph_node", "?"),
                              "model": metadata.get("ls_model_name", "?"),
                              "start": time.perf_counter()}

    def on_llm_end(self, response, *, run_id, **kwargs) -> None:
        call = self._open.pop(run_id, None)
        if call is None:
            return
        usage = getattr(response.generations[0][0], "message", None)
        usage = getattr(usage, "usage_metadata", None) or {}
        inp, out = usage.get("input_tokens", 0), usage.get("output_tokens", 0)
        self.calls.append({"node": call["node"], "model": call["model"],
                           "input_tokens": inp, "output_tokens": out,
                           "usd": price(call["model"], inp, out),
                           "seconds": round(time.perf_counter() - call["start"], 2)})

    def total(self, key: str) -> float:
        return sum(c[key] for c in self.calls)


def percentile(values: list[float], pct: float) -> float:
    """Nearest-rank percentile: p95 of 20 runs is the 19th fastest."""
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[max(0, math.ceil(pct / 100 * len(ordered)) - 1)]


# ------------------------------------------------------------------ the spending ledger

def spent() -> float:
    return json.loads(LEDGER.read_text())["usd"] if LEDGER.exists() else 0.0


def record_spend(usd: float) -> float:
    total = spent() + usd
    LEDGER.write_text(json.dumps({"usd": round(total, 6)}))
    return total
