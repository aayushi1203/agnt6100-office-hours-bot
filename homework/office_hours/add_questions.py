"""Adds 5 harder questions to golden.json and fixes the expected answer for a1.
Run it from the homework/office_hours folder:  python add_questions.py
"""
import json
from pathlib import Path

p = Path(__file__).resolve().parent / "golden.json"
d = json.loads(p.read_text())

for q in d:
    if q["id"] == "a1":
        q["expected"] = "No. Extensions are not granted for job interviews."

new = [
    {"id": "h1", "route": "syllabus",
     "question": "If I use all 3 of my slip days on a homework due Friday at 11:59 pm, when is the latest I can submit it with no penalty?",
     "expected": "Monday at 11:59 pm Eastern: 3 slip days extend the deadline by 72 hours."},
    {"id": "h2", "route": "syllabus",
     "question": "Who reviews regrade requests for the midterm?",
     "expected": "Prof. Example reviews midterm regrades; Alex Sample reviews homework regrades."},
    {"id": "h3", "route": "syllabus",
     "question": "My course average is 92. What letter grade is that?",
     "expected": "A-: the cutoffs are A- at 90 and A at 93."},
    {"id": "h4", "route": "syllabus",
     "question": "How much of my grade is the final project report, code and presentation?",
     "expected": "20% of the course grade: the final project is 35% in total, of which the proposal is 5% and the checkpoint 10%."},
    {"id": "h5", "route": "syllabus",
     "question": "Who is the department chair?",
     "expected": "The syllabus does not say. The answer must say it can't find this and must not invent a name."},
]

have = {q["id"] for q in d}
d += [q for q in new if q["id"] not in have]
p.write_text(json.dumps(d, indent=2, ensure_ascii=False))
print(len(d), "questions in golden.json")
