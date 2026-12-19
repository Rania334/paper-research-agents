"""Run both designs on the same questions. Calls the real model, so it costs money.

    python -m evals.compare --model claude-haiku-5-5 --n 28

Reports facts that can be counted: was the known paper cited, how many quotes were real,
how many model calls it took, and the cost. It does not judge how good the writing is.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter

from evals.search import QUESTIONS
from research import central, handoff
from research.llm import Claude, NoAnswer
from research.store import Library, fastembed, load_papers

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="claude-opus-5-5")
    ap.add_argument("--n", type=int, default=28)
    a = ap.parse_args()
    library = Library(load_papers(), fastembed())
    rows = [json.loads(x) for x in QUESTIONS.read_text(encoding="utf-8").splitlines() if x]
    questions = [q for q in rows if q["kind"] == "described"][:a.n]
    for name, design in (("central", central), ("handoff", handoff)):
        llm = Claude(a.model)
        cited = real = fake = failed = 0
        agents = Counter()   # how many agents read papers, per question
        for q in questions:
            try:
                r = design.answer(llm, library, f"Which work addresses this, and how: {q['q']}?")
            except NoAnswer:
                failed += 1
                continue
            cited += any(q["paper"] in s.papers for s in r.sentences)
            agents[len([x for x in r.path if x not in ("planner", "writer")])] += 1
            real += len(r.findings)
            fake += sum(not x.startswith("answer:") for x in r.rejected)
        cost = "unknown" if llm.cost is None else f"${llm.cost:.3f}"
        print(f"{name}: cited the known paper {cited}/{len(questions)}, findings kept {real}, rejected {fake}, "
              f"failed {failed}, model calls {llm.calls}, cost {cost}, agents used {dict(sorted(agents.items()))}")
