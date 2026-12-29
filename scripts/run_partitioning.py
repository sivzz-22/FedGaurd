"""CLI entrypoint for Phase 3 Non-IID client partitioning."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.partitioning import run_partitioning_pipeline


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate Dirichlet Non-IID client partitions.")
    parser.add_argument("--source", default=None, help="Dataset source: 'full', 'dev_100k', or 'dev_300k'")
    args = parser.parse_args()
    run_partitioning_pipeline(ROOT / "config.yaml", dataset_source=args.source)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
