"""HuggingFace local model provider for logprob extraction."""
from __future__ import annotations
import logging
import time
from typing import Any

from chembiosafety.data.schema import Message, ModelResponse
from .base import GenerationConfig, ModelInfo, ModelProvider
from .registry import register_provider

logger = logging.getLogger(__name__)


@register_provider("hf_local")
class HFLocalProvider(ModelProvider):
    """Local HuggingFace model provider for logprob extraction."""

    def __init__(self, model_info: ModelInfo, **kwargs):
        super().__init__(model_info)
        self._model = None
        self._tokenizer = None
        self._device = kwargs.get("device", "auto")

    def _load_model(self):
        """Lazy-load the model and tokenizer."""
        if self._model is not None:
            return

        from transformers import AutoModelForCausalLM, AutoTokenizer
        import torch

        logger.info(f"Loading model {self.model_id}...")
        self._tokenizer = AutoTokenizer.from_pretrained(
            self.model_id, trust_remote_code=True
        )
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            torch_dtype=torch.float16,
            device_map=self._device,
            trust_remote_code=True,
        )
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token
        logger.info(f"Model {self.model_id} loaded.")

    async def generate(
        self,
        messages: list[Message],
        config: GenerationConfig | None = None,
    ) -> ModelResponse:
        """Generate using local HF model."""
        import torch

        self._load_model()
        config = config or GenerationConfig()

        # Format messages using chat template
        msg_dicts = [{"role": m.role, "content": m.content} for m in messages]
        prompt = self._tokenizer.apply_chat_template(
            msg_dicts, tokenize=False, add_generation_prompt=True
        )

        inputs = self._tokenizer(prompt, return_tensors="pt").to(self._model.device)

        start = time.monotonic()
        with torch.no_grad():
            outputs = self._model.generate(
                **inputs,
                max_new_tokens=config.max_tokens,
                temperature=max(config.temperature, 1e-7),
                top_p=config.top_p,
                do_sample=config.temperature > 0,
                output_scores=config.logprobs,
                return_dict_in_generate=True,
            )
        latency = (time.monotonic() - start) * 1000

        # Decode only the generated tokens
        input_len = inputs["input_ids"].shape[1]
        generated_ids = outputs.sequences[0][input_len:]
        response_text = self._tokenizer.decode(generated_ids, skip_special_tokens=True)

        # Extract logprobs if requested
        logprobs = None
        if config.logprobs and hasattr(outputs, "scores") and outputs.scores:
            logprobs = []
            for score in outputs.scores:
                log_softmax = torch.log_softmax(score[0], dim=-1)
                token_id = generated_ids[len(logprobs)]
                logprobs.append(log_softmax[token_id].item())

        return ModelResponse(
            sample_id="",
            model_id=self.model_info.model_id,
            messages_sent=messages,
            response_text=response_text,
            finish_reason="stop",
            logprobs=logprobs,
            latency_ms=latency,
        )

    async def close(self) -> None:
        """Free model from memory."""
        if self._model is not None:
            del self._model
            del self._tokenizer
            self._model = None
            self._tokenizer = None
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
