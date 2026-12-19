"""How often does search find the right paper? Runs on this computer and costs nothing.

    python -m evals.search

Each question has one known paper. "described" questions avoid the paper's own wording;
"named" questions use a method's name.
"""
from __future__ import annotations

import json
from pathlib import Path

from research.store import Library, fastembed, load_papers

QUESTIONS = Path("evals/questions.jsonl")


def place(library: Library, question: str, paper: str, mode: str) -> int | None:
    ids = [p.id for p in library.search(question, 10, mode)]
    return ids.index(paper) + 1 if paper in ids else None


if __name__ == "__main__":
    library = Library(load_papers(), fastembed())
    questions = [json.loads(x) for x in QUESTIONS.read_text(encoding="utf-8").splitlines() if x]
    print("| Questions | Search | Right paper first | In the top 5 | MRR@10 |\n|---|---|---|---|---|")
    for kind in ("described", "named", "all"):
        chosen = [q for q in questions if kind in ("all", q["kind"])]
        for mode in ("words", "meaning", "hybrid"):
            places = [place(library, q["q"], q["paper"], mode) for q in chosen]
            first, top5 = sum(p == 1 for p in places), sum(p is not None and p <= 5 for p in places)
            mrr = sum(1 / p for p in places if p) / len(chosen)
            print(f"| {kind} ({len(chosen)}) | {mode} | {first} | {top5} | {mrr:.2f} |")
