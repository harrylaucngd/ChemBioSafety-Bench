"""Dataset build CLI wrapper."""
from __future__ import annotations
import sys

from chembiosafety.utils.logging import setup_logging


def main():
    """Build dataset from command line."""
    setup_logging()
    print("Run data_processing scripts sequentially:")
    print("  bash scripts/run_full_pipeline.sh")


if __name__ == "__main__":
    main()
