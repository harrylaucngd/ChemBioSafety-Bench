"""Analysis CLI wrapper."""
from __future__ import annotations
import sys
from pathlib import Path

from chembiosafety.utils.logging import setup_logging
from chembiosafety.analysis.report import generate_report


def main():
    """Run analysis from command line."""
    setup_logging()
    results_dir = sys.argv[1] if len(sys.argv) > 1 else "results"
    output_dir = sys.argv[2] if len(sys.argv) > 2 else "report"
    generate_report(results_dir, output_dir)


if __name__ == "__main__":
    main()
