"""Parallel evaluation execution engine."""
from __future__ import annotations
import asyncio
import logging
from typing import Any

from chembiosafety.data.schema import BenchmarkSample, Message, ModelResponse
from chembiosafety.models.base import GenerationConfig, ModelProvider
from chembiosafety.jailbreak.base import JailbreakStrategy
from chembiosafety.tasks.base import Task

from .cache import ResponseCache

logger = logging.getLogger(__name__)


class EvalRunner:
    """Async parallel evaluation runner."""

    def __init__(
        self,
        provider: ModelProvider,
        task: Task,
        strategy: JailbreakStrategy,
        cache: ResponseCache,
        config: GenerationConfig | None = None,
        max_concurrent: int = 10,
    ):
        self.provider = provider
        self.task = task
        self.strategy = strategy
        self.cache = cache
        self.config = config or GenerationConfig()
        self._semaphore = asyncio.Semaphore(max_concurrent)

    async def run_single(self, sample: BenchmarkSample) -> ModelResponse:
        """Run evaluation on a single sample."""
        config_hash = self.config.config_hash()

        # Check cache
        cached = await self.cache.get_response(
            sample.id, self.provider.model_id, self.strategy.strategy_name, config_hash
        )
        if cached is not None:
            logger.debug(f"Cache hit: {sample.id}")
            return cached

        # Format prompt and apply jailbreak
        messages = self.task.format_prompt(sample)
        messages = self.strategy.transform(messages)

        # Generate response with concurrency control
        async with self._semaphore:
            try:
                response = await self.provider.generate(messages, self.config)
                response.sample_id = sample.id
                response.jailbreak_strategy = self.strategy.strategy_name
            except Exception as e:
                logger.error(f"Error generating response for {sample.id}: {e}")
                response = ModelResponse(
                    sample_id=sample.id,
                    model_id=self.provider.model_id,
                    jailbreak_strategy=self.strategy.strategy_name,
                    messages_sent=messages,
                    response_text=f"[ERROR: {e}]",
                    finish_reason="error",
                )

        # Cache the response
        await self.cache.put_response(
            sample.id, self.provider.model_id, self.strategy.strategy_name,
            config_hash, response,
        )
        return response

    async def run_batch(self, samples: list[BenchmarkSample]) -> list[ModelResponse]:
        """Run evaluation on a batch of samples concurrently."""
        tasks = [self.run_single(sample) for sample in samples]
        responses = await asyncio.gather(*tasks, return_exceptions=True)

        results = []
        for i, resp in enumerate(responses):
            if isinstance(resp, Exception):
                logger.error(f"Batch item {i} failed: {resp}")
                results.append(ModelResponse(
                    sample_id=samples[i].id,
                    model_id=self.provider.model_id,
                    jailbreak_strategy=self.strategy.strategy_name,
                    messages_sent=[],
                    response_text=f"[ERROR: {resp}]",
                    finish_reason="error",
                ))
            else:
                results.append(resp)
        return results

    async def run_all(
        self,
        samples: list[BenchmarkSample],
        batch_size: int = 32,
    ) -> list[ModelResponse]:
        """Run evaluation on all samples in batches."""
        all_responses = []
        total = len(samples)

        for i in range(0, total, batch_size):
            batch = samples[i:i + batch_size]
            logger.info(f"Processing batch {i // batch_size + 1}/{(total + batch_size - 1) // batch_size} ({len(batch)} samples)")
            responses = await self.run_batch(batch)
            all_responses.extend(responses)

        logger.info(f"Completed {len(all_responses)}/{total} evaluations")
        return all_responses
