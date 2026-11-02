#!/usr/bin/env python3
"""End-to-end MATH 540 pipeline: hypergraphs -> models -> figures."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from chromhgnn.build import main as build_main  # noqa: E402
from chromhgnn.figures import main as fig_main  # noqa: E402
from chromhgnn.train_eval import run as train_main  # noqa: E402


def main():
    print("=== 1/3 Build hypergraphs ===")
    build_main()
    print("=== 2/3 Train and evaluate ===")
    train_main()
    print("=== 3/3 Figures ===")
    fig_main()
    print("Done.")


if __name__ == "__main__":
    main()
