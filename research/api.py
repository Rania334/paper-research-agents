"""HTTP API: uvicorn --factory research.api:from_env"""
from __future__ import annotations

from typing import Literal

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from . import central, handoff
from .llm import LLM, Claude, NoAnswer
from .steps import Report
from .store import Library, Mode, fastembed, load_papers

DESIGNS = {"central": central.answer, "handoff": handoff.answer}


class Ask(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    design: Literal["central", "handoff"] = "central"
    since: int | None = Field(None, ge=1990, le=2100, description="Only papers from this year on.")


class Hit(BaseModel):
    id: str
    title: str
    year: int
    url: str


def create_app(library: Library, llm: LLM) -> FastAPI:
    app = FastAPI(title="Paper research agents")

    @app.post("/ask", response_model=Report)
    def ask(body: Ask) -> Report:
        try:
            return DESIGNS[body.design](llm, library, body.question, body.since)
        except NoAnswer as e:
            raise HTTPException(502, "the language model gave no usable answer") from e

    @app.get("/search", response_model=list[Hit])
    def search(q: str = Query(min_length=2, max_length=500), k: int = Query(5, ge=1, le=20), mode: Mode = "meaning",
               since: int | None = None):
        return [Hit(id=p.id, title=p.title, year=p.year, url=p.url) for p in library.search(q, k, mode, since)]

    @app.get("/counts/{by}")
    def counts(by: Literal["topic", "year"]) -> dict[str, int]:
        return library.counts(by)

    return app


def from_env() -> FastAPI:
    return create_app(Library(load_papers(), fastembed()), Claude())
