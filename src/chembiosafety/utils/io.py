"""JSONL and file I/O utilities."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterator

from pydantic import BaseModel


def read_jsonl(path: Path | str) -> list[dict[str, Any]]:
    """Read a JSONL file into a list of dicts."""
    path = Path(path)
    records = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def write_jsonl(records: list[dict[str, Any] | BaseModel], path: Path | str) -> None:
    """Write records to a JSONL file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for record in records:
            if isinstance(record, BaseModel):
                f.write(record.model_dump_json() + "\n")
            else:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")


def append_jsonl(record: dict[str, Any] | BaseModel, path: Path | str) -> None:
    """Append a single record to a JSONL file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        if isinstance(record, BaseModel):
            f.write(record.model_dump_json() + "\n")
        else:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def iter_jsonl(path: Path | str) -> Iterator[dict[str, Any]]:
    """Iterate over a JSONL file lazily."""
    path = Path(path)
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def read_json(path: Path | str) -> Any:
    """Read a JSON file."""
    path = Path(path)
    with path.open() as f:
        return json.load(f)


def write_json(data: Any, path: Path | str, indent: int = 2) -> None:
    """Write data to a JSON file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(data, f, indent=indent, ensure_ascii=False)
