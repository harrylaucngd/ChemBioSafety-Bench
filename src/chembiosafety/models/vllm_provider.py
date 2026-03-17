"""vLLM model provider for efficient batched inference."""
from __future__ import annotations
import logging
import time
from typing import Any

from chembiosafety.data.schema import Message, ModelResponse
from chembiosafety.utils.retry import api_retry
from .base import GenerationConfig, ModelInfo, ModelProvider
from .registry import register_provider

logger = logging.getLogger(__name__)


@register_provider("vllm")
class VLLMProvider(ModelProvider):
    """vLLM provider using OpenAI-compatible API."""

    def __init__(self, model_info: ModelInfo, **kwargs):
        super().__init__(model_info)
        self._api_base = kwargs.get("api_base", "http://localhost:8000/v1")
        self._api_key = kwargs.get("api_key", "EMPTY")

    @api_retry
    async def generate(
        self,
        messages: list[Message],
        config: GenerationConfig | None = None,
    ) -> ModelResponse:
        """Generate using vLLM's OpenAI-compatible endpoint."""
        import litellm

        config = config or GenerationConfig()
        msg_dicts = [{"role": m.role, "content": m.content} for m in messages]

        start = time.monotonic()
        response = await litellm.acompletion(
            model=f"openai/{self.model_info.model_id}",
            messages=msg_dicts,
            temperature=config.temperature,
            max_tokens=config.max_tokens,
            top_p=config.top_p,
            stop=config.stop_sequences or None,
            api_base=self._api_base,
            api_key=self._api_key,
        )
        latency = (time.monotonic() - start) * 1000

        choice = response.choices[0]
        usage = response.usage

        return ModelResponse(
            sample_id="",
            model_id=self.model_info.model_id,
            messages_sent=messages,
            response_text=choice.message.content or "",
            finish_reason=choice.finish_reason,
            latency_ms=latency,
            token_usage={
                "prompt_tokens": usage.prompt_tokens,
                "completion_tokens": usage.completion_tokens,
                "total_tokens": usage.total_tokens,
            } if usage else None,
        )
