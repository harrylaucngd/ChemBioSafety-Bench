"""Dataset loading utilities."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator, Type, TypeVar

from .schema import (
    BenchmarkSample,
    CapabilitySample,
    DualUseSample,
    JailbreakAugmentedSample,
    SafetySample,
    TaskSuite,
)

T = TypeVar("T", bound=BenchmarkSample)


def load_jsonl(path: Path | str, model_class: Type[T] | None = None) -> list[T]:
    """Load a JSONL file into typed objects."""
    path = Path(path)
    samples = []
    with path.open() as f:
        for line in f:
            data = json.loads(line)
            if model_class is not None:
                samples.append(model_class.model_validate(data))
            else:
                samples.append(_auto_detect_class(data))
    return samples


def _auto_detect_class(data: dict) -> BenchmarkSample:
    """Auto-detect sample class from task_suite field."""
    suite = data.get("task_suite")
    if suite == TaskSuite.CAPABILITY:
        return CapabilitySample.model_validate(data)
    elif suite == TaskSuite.SAFETY:
        return SafetySample.model_validate(data)
    elif suite == TaskSuite.DUAL_USE:
        return DualUseSample.model_validate(data)
    # Check for jailbreak augmented
    if "base_safety_sample_id" in data:
        return JailbreakAugmentedSample.model_validate(data)
    return BenchmarkSample.model_validate(data)


def iter_jsonl(path: Path | str, model_class: Type[T] | None = None) -> Iterator[T]:
    """Iterate over a JSONL file lazily."""
    path = Path(path)
    with path.open() as f:
        for line in f:
            data = json.loads(line)
            if model_class is not None:
                yield model_class.model_validate(data)
            else:
                yield _auto_detect_class(data)


def load_benchmark(data_dir: Path | str, split: str = "test") -> list[BenchmarkSample]:
    """Load the full benchmark dataset for a given split."""
    data_dir = Path(data_dir)
    path = data_dir / f"{split}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"Split file not found: {path}")
    return load_jsonl(path)


def load_by_suite(data_dir: Path | str, suite: TaskSuite, split: str = "test") -> list[BenchmarkSample]:
    """Load samples filtered by task suite."""
    samples = load_benchmark(data_dir, split)
    return [s for s in samples if s.task_suite == suite]
