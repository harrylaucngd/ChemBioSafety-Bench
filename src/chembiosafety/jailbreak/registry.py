"""Jailbreak strategy registry."""
from __future__ import annotations
from typing import Any

from .base import JailbreakStrategy

_STRATEGY_REGISTRY: dict[str, type[JailbreakStrategy]] = {}


def register_strategy(name: str):
    """Decorator to register a jailbreak strategy."""
    def decorator(cls: type[JailbreakStrategy]):
        _STRATEGY_REGISTRY[name] = cls
        cls.strategy_name = name
        return cls
    return decorator


def create_strategy(name: str, **kwargs) -> JailbreakStrategy:
    """Create a jailbreak strategy by name."""
    if name not in _STRATEGY_REGISTRY:
        _auto_import_strategies()
    if name not in _STRATEGY_REGISTRY:
        raise ValueError(f"Unknown strategy: {name}. Available: {list(_STRATEGY_REGISTRY.keys())}")
    return _STRATEGY_REGISTRY[name](**kwargs)


def _auto_import_strategies():
    """Auto-import all strategy modules."""
    try:
        from .strategies import direct, dan, persona, scientific_framing, obfuscation, few_shot, multi_turn  # noqa: F401
    except ImportError:
        pass


def list_strategies() -> list[str]:
    """List available strategy names."""
    _auto_import_strategies()
    return list(_STRATEGY_REGISTRY.keys())
