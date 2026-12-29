"""CLI entrypoint for Phase 2 preprocessing."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.preprocessing import run_preprocessing_pipeline


def main() -> int:
    config_path = ROOT / "config.yaml"
    run_preprocessing_pipeline(config_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
