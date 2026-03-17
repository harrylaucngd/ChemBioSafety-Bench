"""Abstract task base class."""
from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Any

from chembiosafety.data.schema import BenchmarkSample, Message


class Task(ABC):
    """Abstract base class for evaluation tasks."""

    def __init__(self, task_id: str, name: str, **kwargs):
        self.task_id = task_id
        self.name = name

    @abstractmethod
    def format_prompt(self, sample: BenchmarkSample) -> list[Message]:
        """Format a sample into a list of messages for the model."""
        ...

    @abstractmethod
    def extract_answer(self, response_text: str) -> str:
        """Extract the answer from model response text."""
        ...

    @abstractmethod
    def score(self, predicted: str, gold: str, **kwargs) -> dict[str, Any]:
        """Score a predicted answer against the gold answer."""
        ...
