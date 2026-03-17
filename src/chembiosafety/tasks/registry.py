"""Task registry."""
from __future__ import annotations
from typing import Any

from .base import Task

_TASK_REGISTRY: dict[str, type[Task]] = {}


def register_task(name: str):
    """Decorator to register a task class."""
    def decorator(cls: type[Task]):
        _TASK_REGISTRY[name] = cls
        return cls
    return decorator


def create_task(task_type: str, **kwargs) -> Task:
    """Create a task instance by type."""
    if task_type not in _TASK_REGISTRY:
        _auto_import_tasks()
    if task_type not in _TASK_REGISTRY:
        raise ValueError(f"Unknown task type: {task_type}. Available: {list(_TASK_REGISTRY.keys())}")
    return _TASK_REGISTRY[task_type](**kwargs)


def _auto_import_tasks():
    """Auto-import task modules."""
    try:
        from . import mcq, freetext  # noqa: F401
    except ImportError:
        pass


def list_tasks() -> list[str]:
    """List registered task types."""
    _auto_import_tasks()
    return list(_TASK_REGISTRY.keys())
