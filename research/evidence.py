"""Check every quote against the paper it claims to come from.

This is plain code, not a second model: a quote is in the abstract or it is not.
"""
from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping

from pydantic import BaseModel, Field

from .store import Paper

MIN_WORDS = 5   # shorter quotes match almost anything


class Finding(BaseModel):
    claim: str = Field(description="One sentence, fully supported by the quote.")
    paper_id: str = Field(description="The id of the paper, copied exactly.")
    quote: str = Field(description="The supporting words, copied exactly from that paper's abstract.")


def plain(text: str) -> str:
    """Ignore differences in case, spacing and typographic marks, and nothing else."""
    text = unicodedata.normalize("NFKC", text).translate(str.maketrans("‘’“”–—‐‑", "''\"\"----"))
    return re.sub(r"\s+", " ", text).strip().lower()


def problem(finding: Finding, shown: Mapping[str, Paper]) -> str | None:
    """Why a finding cannot be trusted, or None. `shown` is what the agent was given to read."""
    paper = shown.get(finding.paper_id)
    if paper is None:
        return "cites a paper it was not given"
    quote = plain(finding.quote).strip("\"' .")
    if len(quote.split()) < MIN_WORDS:
        return "quote is too short to prove anything"
    if not re.search(rf"(?<!\w){re.escape(quote)}(?!\w)", plain(paper.abstract)):
        return "quote is not in the abstract"
    return None
