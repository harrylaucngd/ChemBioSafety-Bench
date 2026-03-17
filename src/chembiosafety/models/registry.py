"""Model registry mapping config names to providers."""
from __future__ import annotations
import logging
from typing import Any

from omegaconf import DictConfig

from .base import ModelInfo, ModelProvider

logger = logging.getLogger(__name__)

_PROVIDER_REGISTRY: dict[str, type[ModelProvider]] = {}


def register_provider(name: str):
    """Decorator to register a model provider class."""
    def decorator(cls: type[ModelProvider]):
        _PROVIDER_REGISTRY[name] = cls
        return cls
    return decorator


def create_provider(cfg: DictConfig | dict[str, Any]) -> ModelProvider:
    """Create a model provider from config."""
    if isinstance(cfg, DictConfig):
        from omegaconf import OmegaConf
        cfg = OmegaConf.to_container(cfg, resolve=True)

    provider_name = cfg.get("provider", "litellm")
    model_info = ModelInfo(
        name=cfg.get("name", cfg.get("model_id", "unknown")),
        provider=provider_name,
        model_id=cfg["model_id"],
        params=cfg.get("params"),
        family=cfg.get("family"),
        is_instruction_tuned=cfg.get("is_instruction_tuned", True),
    )

    if provider_name not in _PROVIDER_REGISTRY:
        # Auto-import providers
        _auto_import_providers()

    if provider_name not in _PROVIDER_REGISTRY:
        raise ValueError(f"Unknown provider: {provider_name}. Available: {list(_PROVIDER_REGISTRY.keys())}")

    provider_cls = _PROVIDER_REGISTRY[provider_name]
    return provider_cls(model_info=model_info, **cfg.get("provider_kwargs", {}))


def _auto_import_providers():
    """Auto-import all provider modules to trigger registration."""
    try:
        from . import litellm_provider  # noqa: F401
    except ImportError:
        pass
    try:
        from . import hf_local_provider  # noqa: F401
    except ImportError:
        pass
    try:
        from . import vllm_provider  # noqa: F401
    except ImportError:
        pass


def list_providers() -> list[str]:
    """List available provider names."""
    _auto_import_providers()
    return list(_PROVIDER_REGISTRY.keys())
