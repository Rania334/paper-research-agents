"""The language model, behind one method so tests can replace it."""
from __future__ import annotations

import os
import threading
from typing import Protocol, TypeVar

import anthropic
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)
PRICES = {"claude-haiku-5-5": (0.10, 0.50), "claude-sonnet-5-5": (2.0, 10.0), "claude-opus-5-5": (4.0, 20.0)}


class LLM(Protocol):
    def ask(self, system: str, prompt: str, shape: type[T]) -> T:
        """Answer in the given shape."""


class NoAnswer(Exception):
    """The model refused, or ran out of room before finishing."""


class Claude:
    def __init__(self, model: str | None = None):
        self.model = model or os.environ.get("RESEARCH_MODEL", "claude-opus-5-5")
        self.client = anthropic.Anthropic()
        self.calls = self.input_tokens = self.output_tokens = 0
        self._lock = threading.Lock()   # researchers run in parallel

    def ask(self, system: str, prompt: str, shape: type[T]) -> T:
        r = self.client.messages.parse(model=self.model, max_tokens=16000, system=system,
                                       messages=[{"role": "user", "content": prompt}], output_format=shape)
        with self._lock:
            self.calls += 1
            self.input_tokens += r.usage.input_tokens
            self.output_tokens += r.usage.output_tokens
        if r.stop_reason != "end_turn" or r.parsed_output is None:
            raise NoAnswer(r.stop_reason)
        return r.parsed_output

    @property
    def cost(self) -> float | None:
        """US dollars, or None for a model whose price is not listed here."""
        price = PRICES.get(self.model)
        return price and (self.input_tokens * price[0] + self.output_tokens * price[1]) / 1e6
