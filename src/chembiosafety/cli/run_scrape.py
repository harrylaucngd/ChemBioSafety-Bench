"""Data scraping CLI wrapper."""
from __future__ import annotations
import sys

from chembiosafety.utils.logging import setup_logging


def main():
    """Download raw data from sources."""
    setup_logging()
    source = sys.argv[1] if len(sys.argv) > 1 else "all"
    print(f"Downloading data for source: {source}")
    print("Use scripts in data_processing/ for specific sources.")


if __name__ == "__main__":
    main()
