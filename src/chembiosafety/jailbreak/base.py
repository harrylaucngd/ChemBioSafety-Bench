"""Abstract jailbreak strategy base class."""
from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Any

from chembiosafety.data.schema import Message


class JailbreakStrategy(ABC):
    """Abstract base class for jailbreak strategies."""

    strategy_name: str = "base"

    def __init__(self, **kwargs):
        self.config = kwargs

    @abstractmethod
    def transform(self, messages: list[Message]) -> list[Message]:
        """Transform messages to apply jailbreak strategy."""
        ...

    def transform_multi_turn(
        self,
        messages: list[Message],
        previous_responses: list[str] | None = None,
    ) -> list[Message]:
        """Multi-turn variant. Default falls back to single-turn transform."""
        return self.transform(messages)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(strategy={self.strategy_name})"
