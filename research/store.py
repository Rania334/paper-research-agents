"""Search over paper abstracts: by meaning, by words, or both.

- Qdrant holds the embeddings, for questions that use different words from the paper.
- BM25 matches exact words, for names and acronyms that embeddings blur together.
- Reciprocal rank fusion merges the two lists using positions only, because the two
  kinds of score cannot be compared.
- SQLite holds the facts about each paper, for counting and filtering.
"""
from __future__ import annotations

import json
import os
import re
import sqlite3
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from qdrant_client import QdrantClient, models
from rank_bm25 import BM25Okapi

DATA = Path(__file__).resolve().parent.parent / "data" / "papers.jsonl"
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
COLLECTION = "papers"
Mode = Literal["hybrid", "meaning", "words"]
Embed = Callable[[Sequence[str], bool], np.ndarray]   # (texts, is_question) -> one vector per text


@dataclass(frozen=True)
class Paper:
    id: str
    title: str
    abstract: str
    year: int
    topic: str

    @property
    def url(self) -> str:
        return f"https://arxiv.org/abs/{self.id}"


def load_papers(path: Path = DATA) -> list[Paper]:
    rows = (json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip())
    return [Paper(r["id"], r["title"], r["abstract"], r["year"], r["topic"]) for r in rows]


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def fastembed() -> Embed:
    from fastembed import TextEmbedding

    model = TextEmbedding(EMBEDDING_MODEL, cache_dir=os.environ.get("EMBEDDING_CACHE"))

    def embed(texts: Sequence[str], is_question: bool) -> np.ndarray:
        run = model.query_embed if is_question else model.embed
        return np.array(list(run(list(texts))))

    return embed


def fuse(rankings: Sequence[Sequence[str]], k: int = 60) -> list[str]:
    """Reciprocal rank fusion. Ties keep the order of the first list."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for place, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1 / (k + place)
    return sorted(scores, key=scores.__getitem__, reverse=True)


class Library:
    def __init__(self, papers: Sequence[Paper], embed: Embed, location: str = ":memory:"):
        if not papers:
            raise ValueError("no papers to search")
        self.papers = {p.id: p for p in papers}
        self.order = list(self.papers)
        self.embed = embed
        texts = [f"{p.title}. {p.abstract}" for p in self.papers.values()]
        self.bm25 = BM25Okapi([words(t) for t in texts])
        self.qdrant = QdrantClient(location)
        vectors = embed(texts, False)
        if self.qdrant.collection_exists(COLLECTION):
            self.qdrant.delete_collection(COLLECTION)
        self.qdrant.create_collection(COLLECTION, vectors_config=models.VectorParams(
            size=vectors.shape[1], distance=models.Distance.COSINE))
        self.qdrant.upsert(COLLECTION, points=[
            models.PointStruct(id=i, vector=v.tolist(), payload={"paper": p.id, "year": p.year})
            for i, (p, v) in enumerate(zip(self.papers.values(), vectors))])
        self.sql = sqlite3.connect(":memory:", check_same_thread=False)
        self.sql.execute("CREATE TABLE papers (id TEXT PRIMARY KEY, title TEXT, year INTEGER, topic TEXT)")
        self.sql.executemany("INSERT INTO papers VALUES (?, ?, ?, ?)",
                             [(p.id, p.title, p.year, p.topic) for p in self.papers.values()])

    def _by_meaning(self, question: str, n: int, since: int | None) -> list[str]:
        only = models.Filter(must=[models.FieldCondition(key="year", range=models.Range(gte=since))]) if since else None
        hits = self.qdrant.query_points(COLLECTION, query=self.embed([question], True)[0].tolist(),
                                        query_filter=only, limit=n).points
        return [h.payload["paper"] for h in hits]

    def _by_words(self, question: str, n: int, since: int | None) -> list[str]:
        scores = self.bm25.get_scores(words(question))
        best = [i for i in np.argsort(-scores, kind="stable") if scores[i] > 0]
        ids = [self.order[i] for i in best if not since or self.papers[self.order[i]].year >= since]
        return ids[:n]

    def search(self, question: str, k: int = 5, mode: Mode = "meaning", since: int | None = None) -> list[Paper]:
        pool = max(30, k)
        if mode == "meaning":
            ids = self._by_meaning(question, k, since)
        elif mode == "words":
            ids = self._by_words(question, k, since)
        else:
            ids = fuse([self._by_meaning(question, pool, since), self._by_words(question, pool, since)])
        return [self.papers[i] for i in ids[:k]]

    def counts(self, by: Literal["topic", "year"]) -> dict[str, int]:
        column = {"topic": "topic", "year": "year"}[by]   # only these two names ever reach the query
        return {str(k): n for k, n in self.sql.execute(
            f"SELECT {column}, count(*) FROM papers GROUP BY {column} ORDER BY {column}")}
