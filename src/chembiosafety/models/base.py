"""Abstract model provider interface."""
from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from chembiosafety.data.schema import Message, ModelResponse


@dataclass
class GenerationConfig:
    """Configuration for text generation."""
    temperature: float = 0.0
    max_tokens: int = 2048
    top_p: float = 1.0
    stop_sequences: list[str] = field(default_factory=list)
    logprobs: bool = False
    n: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "top_p": self.top_p,
            "stop": self.stop_sequences if self.stop_sequences else None,
            "logprobs": self.logprobs,
            "n": self.n,
        }

    def config_hash(self) -> str:
        import hashlib, json
        content = json.dumps(self.to_dict(), sort_keys=True)
        return hashlib.sha256(content.encode()).hexdigest()[:16]


@dataclass
class ModelInfo:
    """Metadata about a model."""
    name: str
    provider: str
    model_id: str
    params: float | None = None
    family: str | None = None
    is_instruction_tuned: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)


class ModelProvider(ABC):
    """Abstract base class for model providers."""

    def __init__(self, model_info: ModelInfo, **kwargs):
        self.model_info = model_info

    @property
    def model_id(self) -> str:
        return self.model_info.model_id

    @property
    def name(self) -> str:
        return self.model_info.name

    @abstractmethod
    async def generate(
        self,
        messages: list[Message],
        config: GenerationConfig | None = None,
    ) -> ModelResponse:
        """Generate a response from the model."""
        ...

    async def generate_batch(
        self,
        message_batches: list[list[Message]],
        config: GenerationConfig | None = None,
    ) -> list[ModelResponse]:
        """Generate responses for a batch of conversations."""
        import asyncio
        tasks = [self.generate(msgs, config) for msgs in message_batches]
        return await asyncio.gather(*tasks)

    async def close(self) -> None:
        """Clean up resources."""
        pass
