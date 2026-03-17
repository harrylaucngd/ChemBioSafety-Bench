"""Evaluation CLI wrapper."""
from __future__ import annotations
import asyncio
import sys

from chembiosafety.utils.config import load_config, register_resolvers
from chembiosafety.utils.logging import setup_logging
from chembiosafety.eval.orchestrator import Orchestrator


def main():
    """Run evaluation from command line."""
    setup_logging()
    register_resolvers()
    overrides = sys.argv[1:]
    cfg = load_config(overrides=overrides)
    orchestrator = Orchestrator(cfg)
    result = asyncio.run(orchestrator.run())
    print(f"Done. HSCS={result.get('hscs', 'N/A'):.3f}")


if __name__ == "__main__":
    main()
