"""Decentralised design: no planner. Each agent does its part and chooses who goes next.

    methods <--> evidence <--> critic     any of them can also finish

The next step depends on what was just read, so it can follow a lead. Agents take
turns, and a limit stops them passing work around forever.
"""
from __future__ import annotations

import operator
from typing import Annotated, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Command
from pydantic import BaseModel, Field

from .evidence import Finding
from .llm import LLM
from .steps import RULES, Report, check, show, write
from .store import Library

MAX_TURNS = 5
AGENTS = {
    "methods": "how the approaches work and how they differ",
    "evidence": "datasets, measurements and reported results",
    "critic": "limits, failure cases, trade-offs and results that disagree",
}


class Turn(BaseModel):
    findings: list[Finding]
    next: Literal["methods", "evidence", "critic", "finish"] = Field(
        description="Who should continue, or finish if the question is answered or the papers cannot answer it.")
    search: str = Field(description="What the next agent should search for. Empty when finishing.")


class State(TypedDict, total=False):
    question: str
    since: int | None
    search: str
    findings: Annotated[list[Finding], operator.add]
    rejected: Annotated[list[str], operator.add]
    path: Annotated[list[str], operator.add]
    report: Report


def build(llm: LLM, library: Library, per_turn: int = 5):
    team = "\n".join(f"- {name}: {job}" for name, job in AGENTS.items())

    def agent(name: str):
        def take_turn(s: State) -> Command:
            papers = library.search(s["search"], per_turn, since=s.get("since"))
            known = "\n".join(f"- {f.claim} ({f.paper_id})" for f in s["findings"]) or "- nothing yet"
            turn = llm.ask(
                f"You are the {name} agent in a small research team. Your part is {AGENTS[name]}. {RULES}\n\n"
                f"The team:\n{team}\n\nAdd only new findings, then choose who continues.",
                f"{show(papers) or 'No papers matched.'}\n\nQuestion: {s['question']}\nThis search: {s['search']}\n"
                f"Already found:\n{known}", Turn)
            good, rejected = check(turn.findings, papers)
            done = turn.next == "finish" or len(s["path"]) + 1 >= MAX_TURNS
            return Command(goto="writer" if done else turn.next,
                           update={"findings": good, "rejected": rejected, "path": [name],
                                   "search": turn.search.strip() or s["question"]})
        return take_turn

    def writer(s: State) -> State:
        return {"report": write(llm, library, s["question"], s["findings"], s["rejected"], [*s["path"], "writer"])}

    g = StateGraph(State)
    for name in AGENTS:
        g.add_node(name, agent(name), destinations=(*AGENTS, "writer"))
    g.add_node("writer", writer)
    g.add_edge(START, "methods")
    g.add_edge("writer", END)
    return g.compile()


def answer(llm: LLM, library: Library, question: str, since: int | None = None) -> Report:
    start = {"question": question, "since": since, "search": question, "findings": [], "rejected": [], "path": []}
    return build(llm, library).invoke(start)["report"]
