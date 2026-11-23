#!/usr/bin/env python3
"""Evaluate one or more JSONL run files and print accuracy, cost, and error summaries."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from look_closer.eval import load_results_jsonl, summarize_results


def main() -> None:
    parser = argparse.ArgumentParser(description="Score Look Closer JSONL result logs.")
    parser.add_argument("--results", nargs="+", required=True, help="Path(s) to JSONL logs")
    args = parser.parse_args()

    for raw_path in args.results:
        records = load_results_jsonl(raw_path)
        summary = summarize_results(records)
        print(f"=== {raw_path} ===")
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
