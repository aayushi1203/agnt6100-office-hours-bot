# Office Hours Bot: report

Status key: **implemented** = code written; **tested** = ran with real models; **measured** = numbers in runs.jsonl.
Everything below marked TODO needs real runs. Fill it from results.json and runs.jsonl, don't estimate.

## Step 1: a BM25 miss
Query: `python kb.py "is there a curve"`. BM25 ranks **Prerequisites** first and **Grading breakdown** only third,
though the answer ("Grades are not curved") is in Grading breakdown. Two causes: "there" matches "There is no
prerequisite in NLP", and my stemmer only strips a plural "s", so "curve" never matches "curved".
Fix: hybrid search (vector + BM25 merged with RRF), or a better stemmer. A grader plus query rewrite also helps,
which is why the syllabus branch has one.

## Step 6: accuracy (before / after)
Golden set: 18 questions (8 syllabus, 4 concepts, 3 concepts+syllabus, 3 escalate; 2 ambiguous, 1 unanswerable).
| run | routing | answers | notes |
|---|---|---|---|
| first run (x2) | TODO | TODO | TODO |
| after fix 1: TODO | TODO | TODO | TODO |
| after fix 2: TODO | TODO | TODO | TODO |

Fix 1 (TODO: what failed in results.json/Phoenix, what you changed, why it worked).
Fix 2 (TODO).

## Step 7: cost
| run | $ per correct | wrong answers | p95 latency | most expensive node |
|---|---|---|---|---|
| 7a baseline (all main model) | TODO | TODO | TODO | TODO |
| 7b cheap route/grade/rewrite | TODO | TODO | TODO | TODO |
| 7c lever: TODO (prediction: TODO) | TODO | TODO | TODO | TODO |

7a/7b/7c paragraphs: TODO (target is >= 35% lower $ per correct answer with at most one more wrong answer;
if you miss it, say why using the per-node table).

## Phoenix trace
TODO: screenshot of a two-part question (e.g. "Explain RRF. When is the midterm?").

## What doesn't work yet
TODO: be specific (failing questions, flaky routes, anything not tested).

## AI tools used
TODO: list them (e.g. Claude for the starter-code TODOs, the golden set and this skeleton; you reviewed and ran everything).
