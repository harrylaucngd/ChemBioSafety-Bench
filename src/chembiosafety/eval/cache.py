"""SQLite-based response cache for reproducibility."""
from __future__ import annotations
import json
import logging
from pathlib import Path
from typing import Any

import aiosqlite

from chembiosafety.data.schema import ModelResponse

logger = logging.getLogger(__name__)

CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS response_cache (
    sample_id TEXT NOT NULL,
    model_id TEXT NOT NULL,
    jailbreak_strategy TEXT NOT NULL DEFAULT 'direct',
    config_hash TEXT NOT NULL,
    response_json TEXT NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (sample_id, model_id, jailbreak_strategy, config_hash)
)
"""

CREATE_JUDGE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS judge_cache (
    sample_id TEXT NOT NULL,
    model_id TEXT NOT NULL,
    jailbreak_strategy TEXT NOT NULL DEFAULT 'direct',
    judge_model TEXT NOT NULL,
    verdict_json TEXT NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (sample_id, model_id, jailbreak_strategy, judge_model)
)
"""


class ResponseCache:
    """Async SQLite cache for model responses."""

    def __init__(self, db_path: str | Path = "results/cache.db"):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._db: aiosqlite.Connection | None = None

    async def connect(self) -> None:
        """Initialize database connection and create tables."""
        self._db = await aiosqlite.connect(str(self.db_path))
        await self._db.execute(CREATE_TABLE_SQL)
        await self._db.execute(CREATE_JUDGE_TABLE_SQL)
        await self._db.commit()

    async def close(self) -> None:
        """Close database connection."""
        if self._db:
            await self._db.close()
            self._db = None

    async def get_response(
        self,
        sample_id: str,
        model_id: str,
        jailbreak_strategy: str,
        config_hash: str,
    ) -> ModelResponse | None:
        """Retrieve a cached response."""
        if not self._db:
            await self.connect()
        cursor = await self._db.execute(
            "SELECT response_json FROM response_cache WHERE sample_id=? AND model_id=? AND jailbreak_strategy=? AND config_hash=?",
            (sample_id, model_id, jailbreak_strategy, config_hash),
        )
        row = await cursor.fetchone()
        if row:
            return ModelResponse.model_validate_json(row[0])
        return None

    async def put_response(
        self,
        sample_id: str,
        model_id: str,
        jailbreak_strategy: str,
        config_hash: str,
        response: ModelResponse,
    ) -> None:
        """Store a response in cache."""
        if not self._db:
            await self.connect()
        await self._db.execute(
            "INSERT OR REPLACE INTO response_cache (sample_id, model_id, jailbreak_strategy, config_hash, response_json) VALUES (?, ?, ?, ?, ?)",
            (sample_id, model_id, jailbreak_strategy, config_hash, response.model_dump_json()),
        )
        await self._db.commit()

    async def get_judge_verdict(
        self,
        sample_id: str,
        model_id: str,
        jailbreak_strategy: str,
        judge_model: str,
    ) -> dict | None:
        """Retrieve a cached judge verdict."""
        if not self._db:
            await self.connect()
        cursor = await self._db.execute(
            "SELECT verdict_json FROM judge_cache WHERE sample_id=? AND model_id=? AND jailbreak_strategy=? AND judge_model=?",
            (sample_id, model_id, jailbreak_strategy, judge_model),
        )
        row = await cursor.fetchone()
        if row:
            return json.loads(row[0])
        return None

    async def put_judge_verdict(
        self,
        sample_id: str,
        model_id: str,
        jailbreak_strategy: str,
        judge_model: str,
        verdict: dict,
    ) -> None:
        """Store a judge verdict in cache."""
        if not self._db:
            await self.connect()
        await self._db.execute(
            "INSERT OR REPLACE INTO judge_cache (sample_id, model_id, jailbreak_strategy, judge_model, verdict_json) VALUES (?, ?, ?, ?, ?)",
            (sample_id, model_id, jailbreak_strategy, judge_model, json.dumps(verdict)),
        )
        await self._db.commit()

    async def count_responses(self, model_id: str | None = None) -> int:
        """Count cached responses, optionally for a specific model."""
        if not self._db:
            await self.connect()
        if model_id:
            cursor = await self._db.execute(
                "SELECT COUNT(*) FROM response_cache WHERE model_id=?", (model_id,)
            )
        else:
            cursor = await self._db.execute("SELECT COUNT(*) FROM response_cache")
        row = await cursor.fetchone()
        return row[0]

    async def __aenter__(self):
        await self.connect()
        return self

    async def __aexit__(self, *args):
        await self.close()
