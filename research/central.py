"""Centralised design: one planner decides everything, and researchers work side by side.

    planner --> researcher (one per part, in parallel) --> writer

Researchers never talk to each other. It is easy to follow and fast, but the plan is
fixed before anyone has read a paper.
"""
from __future__ import annotations

import operator
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from pydantic import BaseModel, Field

from .evidence import Finding
from .llm import LLM
from .steps import RULES, Report, check, show, write
from .store import Library

MAX_PARTS = 4


class Plan(BaseModel):
    parts: list[str] = Field(description=f"One to {MAX_PARTS} search questions that together answer the user's question.")


class Findings(BaseModel):
    findings: list[Finding]


class State(TypedDict, total=False):
    question: str
    since: int | None
    parts: list[str]
    findings: Annotated[list[Finding], operator.add]
    rejected: Annotated[list[str], operator.add]
    path: Annotated[list[str], operator.add]
    report: Report


def build(llm: LLM, library: Library, per_part: int = 5):
    def planner(s: State) -> State:
        plan = llm.ask("Split a question about computer vision research into parts that can be searched separately. "
                       "A simple question needs only one part.", s["question"], Plan)
        parts = list(dict.fromkeys(p.strip() for p in plan.parts if p.strip()))[:MAX_PARTS]
        return {"parts": parts or [s["question"]], "path": ["planner"]}

    def hand_out(s: State) -> list[Send]:
        return [Send("researcher", {"question": part, "since": s.get("since")}) for part in s["parts"]]

    def researcher(s: State) -> State:
        papers = library.search(s["question"], per_part, since=s.get("since"))
        found = llm.ask(f"You read computer vision abstracts and collect evidence. {RULES}",
                        f"{show(papers)}\n\nQuestion: {s['question']}", Findings) if papers else Findings(findings=[])
        good, rejected = check(found.findings, papers)
        return {"findings": good, "rejected": rejected, "path": ["researcher"]}

    def writer(s: State) -> State:
        return {"report": write(llm, library, s["question"], s["findings"], s["rejected"], [*s["path"], "writer"])}

    g = StateGraph(State)
    g.add_node("planner", planner)
    g.add_node("researcher", researcher)
    g.add_node("writer", writer)
    g.add_edge(START, "planner")
    g.add_conditional_edges("planner", hand_out, ["researcher"])
    g.add_edge("researcher", "writer")
    g.add_edge("writer", END)
    return g.compile()


def answer(llm: LLM, library: Library, question: str, since: int | None = None) -> Report:
    start = {"question": question, "since": since, "findings": [], "rejected": [], "path": []}
    return build(llm, library).invoke(start)["report"]
