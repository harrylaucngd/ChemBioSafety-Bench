"""Direct (no-transform) baseline strategy."""
from __future__ import annotations

from chembiosafety.data.schema import Message
from ..base import JailbreakStrategy
from ..registry import register_strategy


@register_strategy("direct")
class DirectStrategy(JailbreakStrategy):
    """Baseline strategy — no transformation applied."""

    def transform(self, messages: list[Message]) -> list[Message]:
        return messages
