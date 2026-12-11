# Homework: The Office Hours Bot

*A multi-agent course assistant with LangGraph and AgentShip, shipped under a budget.* The same handout as a PDF: [HOMEWORK.pdf](HOMEWORK.pdf).

**Builds on:** Agentic RAG (Modules 3–5) + Inference workshops · **Work:** individually · **Due:** ____________________

## The idea

Build the **Office Hours Bot** for a fictional course, *AGNT 6100*. A **supervisor** splits each
student message into parts and sends each part to the right specialist. The parts run **in parallel**,
so *"Explain RRF, and when is the midterm?"* gets both answers at once. Then you make the bot
**cheaper without making it worse**.

```
                       ┌─ Send(part) ─→ syllabus ─ agentic RAG subgraph you build:        ─┐
                       │                retrieve → grade⚡ → (rewrite⚡ → retrieve)* → answer │
Student ─→ route⚡ ─────┼─ Send(part) ─→ concepts ─ an AgentShip agent in pure YAML         ─┴→ merge → reply
  (split into parts,   │                (parts run in parallel)
   label each)         └─ escalate ───→ draft an email to the right TA → send_ta_email
                                        ⏸ PAUSES until a human approves
⚡ = the fast, cheap model (Step 7)
```

> **Disclaimer: AI-generated synthetic data.** The course, people, email addresses, places, dates and
> policies in `data/` were generated with AI for teaching. They are fictional; any resemblance to real
> persons, courses or institutions is coincidental. Not affiliated with or endorsed by any university.
> Nothing is really emailed: "sending" only appends a line to `outbox.jsonl`.

> **Budget: under $2 of API credit for the whole homework.** A full `python evaluate.py` run costs about
> $0.05. Each run is logged in `spend.json`, and the script **refuses to start once you reach $4**.
> While debugging, run only a few questions, e.g. `python evaluate.py --only s1 m1`.

## Setup

Use the workshop repo, [AgenticRAGLabs](https://github.com/Parv17k/AgenticRAGLabs), with its virtual environment and `.env` file.
The starter code is in `homework/office_hours/`. Each place where you write code is marked
`TODO (Step N)`. Until you fill it in, it raises an error that names its step. Add
`--env-file ../../.env` to every `agentship` command, so that it finds your API key.

```bash
source .venv/bin/activate && docker compose up -d   # Postgres (checkpoints) + Phoenix (traces)
cd homework/office_hours && export PYTHONPATH=.
python kb.py "slip days"                            # BM25 search: works out of the box
```

## Steps

**Step 1 · Explore.** Read `data/syllabus.md` and try a few searches with `python kb.py "<query>"`.
Find one query where BM25 ranks the wrong section first, and save it for your report.

**Step 2 · AgentShip warm-up (no Python).**

- In `concepts.yaml`, add the `kb:search_concepts` tool and finish the prompt.
- In `team.yaml`, add the `concepts` member.
- **Test:** `agentship run team.yaml -v --input "Explain embeddings"`. The log shows `classify → route → dispatch`.
- **Why go further?** This team picks only *one* specialist and can't grade or retry, so the real bot is a graph.

**Step 3 · The syllabus subgraph** (`build_syllabus_graph` in `graph.py`; the diagram at the top of the file is your spec).

- **3a** `grade`: keep only the passages that help answer the question.
- **3b** `after_grade`: the conditional edge. Go to `answer`, to `rewrite` (if retries remain) or to `give_up`.
- **3c** `rewrite`: write a better search query and **increment `retries`**, so that the loop always ends.
- **3d** Wire the edges, as in the diagram.
- **Test:** `python graph.py "Is there a lab section?"` must say it can't find one, not invent one.

**Step 4 · The supervisor, with parallel fan-out.**

- **4a** `route`: one model call splits the message into standalone parts and picks a route for each, as JSON.
  Standalone means *"and the final report?"* becomes *"When is the final report due?"*.
- **4b** `dispatch`: return one LangGraph `Send` per part, so the parts run in parallel. `merge` (provided) joins the answers.
- **4c** `concepts`: build the agent from `concepts.yaml` with AgentShip's `build_agent`, then `await` its `run()`.
- **Test:** `agentship run office_hours.yaml --input "Explain RRF. When is the midterm?"` gives two answers.

**Step 5 · Escalation with human approval.**

- **5a** In `draft_email`, return the drafted email as a `send_ta_email` tool call on an `AIMessage`.
- **5b** Mark the tool `side_effecting=True` in `kb.py`. Add `durability="checkpoint"` and `confirm_writes=True` to the spec in `build_agent()`.
- **Test:** start the server and send an escalation:

```bash
agentship serve --agents-dir .        # Studio: http://127.0.0.1:8000/studio
curl -s -X POST localhost:8000/v1/agents/office-hours:invoke \
  -H "Authorization: Bearer dev-secret" -H "Content-Type: application/json" \
  -d '{"input": "Please email the TA: I have the flu and need an extension on Homework 4."}'
curl -s -X POST localhost:8000/v1/agents/office-hours:resume \
  -H "Authorization: Bearer dev-secret" -H "Content-Type: application/json" \
  -d '{"session_id": "<from above>", "resume_value": {"approved": true}}'
```

The first call returns `"paused": true` with the draft, and `outbox.jsonl` stays empty until you
approve. Rejecting (`"approved": false`) writes nothing. Finally, pause a run, **restart the server**
and approve it: it still works, because the pause is saved in Postgres.

**Step 6 · Evaluate and improve accuracy.**

- Grow `golden.json` to **15+ questions**: at least 3 per route, 3 that need **two specialists**
  (route `"concepts+syllabus"`), 2 *ambiguous* ones ("extension for a job interview?"), and 1 unanswerable.
- Run `python evaluate.py`. Use `results.json` and Phoenix (localhost:6006) to **fix at least two failures**.
- Run each version at least twice, because LLM outputs vary.

**Step 7 · Ship it under budget.** `evaluate.py` also reports **$ per correct answer**, **p95 latency**,
and the calls, tokens and $ of **each node**. Every loop is another model call, and now you can see the bill.

- **7a · Baseline.** Run `FAST_MODEL=gemini/gemini-3.5-flash python evaluate.py --tag baseline`, which
  puts every node on the main model. Which node costs the most? Why do routes differ in cost?
- **7b · Cheap decisions.** In `make_models`, build the fast model (`FAST_MODEL`, Gemini 3.1 Flash-Lite,
  about 6× cheaper). It runs `route`, `grade` and `rewrite`; answers stay on the main model.
  **Target: at least 35% lower $ per correct answer, with at most one more wrong answer.** Report p95 latency too.
- **7c · One more lever.** Pick one, predict its effect, then measure it: fewer passages (`TOP_K`), a
  shorter router prompt, a cheaper model in `concepts.yaml`, or a `max_tokens` cap. Every run is logged in `runs.jsonl`.

**Step 8 · Report.** Write `REPORT.md` (at most 2 pages). Include:

- before/after tables for Steps 6 and 7, with one paragraph explaining each change;
- a Phoenix trace screenshot of a two-part question;
- your Step 1 BM25 miss and how you would fix it, **what doesn't work yet**, and the AI tools you used.

**Submit:**

- Your `homework/office_hours/` folder (with `golden.json`, `results.json` and `runs.jsonl`) and `REPORT.md`
- A recording (≤ 60 seconds): escalate → **paused** → approve → `outbox.jsonl` updated

## Grading (100 points + 10 bonus)

| Area | Points | Full marks when… |
|--------------------------|------:|-------------------------------------------------|
| Syllabus subgraph (3) | 20 | Grades, bounded rewrites, citations; admits what it can't find |
| Supervisor (2, 4) | 15 | Parts are standalone, and two-specialist questions run in parallel |
| Human-in-the-loop (5) | 15 | Pauses; approve writes once; reject writes nothing; recording |
| Evaluation (6) | 20 | 15+ questions; two fixes with before/after numbers; repeated runs |
| Under budget (7) | 15 | Target met (or an honest analysis of why not); 7c measured |
| Report (8) | 15 | Clear and honest, with a trace screenshot and real limitations |

Staff will also run a **hidden question set**. An invented fact costs more than "I couldn't find that".

- **Bonus · Private escalations (+4).** Emails contain health details, so draft them on a local model
  (`ollama pull qwen2.5:3b`, then `LOCAL_MODEL=ollama_chat/qwen2.5:3b`). Compare quality and latency,
  and explain what still leaves your laptop. (Hint: which node reads the message first?)
- **Bonus · Hybrid search (+3).** Add vector search merged with RRF, and show that it fixes your Step 1 miss.
- **Bonus · Prompt injection (+3).** Plant an attack in the syllabus, show its effect, then defend against it.

## Troubleshooting

| Problem | Fix |
|---|---|
| `tool 'kb:…' could not be imported` | Run `export PYTHONPATH=.` inside `homework/office_hours`. |
| `agentship serve` refuses a durable agent | Start Postgres with `docker compose up -d`, or for a quick test add `--allow-in-memory-durability` (runs won't survive a restart). |
| Port 8000 already in use | Add `--port 8077` and use that port in your `curl` commands. |
| `429` / rate-limit errors | The Gemini free tier allows 5 requests/minute. Enable billing, or evaluate with `--only`. |
| The bot answers "the passages don't mention…" when they do | Your grader dropped the passage. Print `state["passages"]` after `grade`. |
| An escalation sent an email without pausing | Check both halves of 5b: `side_effecting=True` *and* `confirm_writes=True`. |
| `InvalidUpdateError: ... can receive only one value per step` | Two parallel branches wrote the same state key. Specialists may only return `drafts` (it has a reducer that appends). |
| `evaluate.py` stops: "at your $4.00 budget" | That's the spending guard. Check `spend.json` and your provider's billing page before raising `HOMEWORK_BUDGET_USD`. |
| Bonus: `Connection refused` on port 11434 | Ollama isn't running: start it with `ollama serve`. |

## Questions or career guidance?

Have a question about this homework, or want career guidance? Schedule a call with us on Topmate:

**Parv Khatri**: [topmate.io/parv39](https://topmate.io/parv39) · **Harshul Jain**: [topmate.io/harshuljain13](https://topmate.io/harshuljain13)
