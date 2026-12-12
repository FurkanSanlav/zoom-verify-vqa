#!/usr/bin/env python3
"""Evaluate one or more JSONL run files and print accuracy, cost, and error summaries."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from look_closer.eval import (
    load_results_jsonl,
    summarize_results,
    pareto_frontier,
)
from look_closer.config import load_config
from look_closer.data import load_dataset_split


def plot_results(summaries, gt_only=False):
    import matplotlib.pyplot as plt

    frontier = pareto_frontier([
        r for r in summaries
        if not r["name"].startswith("oracle_crop")
    ])

    fig, ax = plt.subplots(figsize=(10, 6))

    for run in summaries:
        x = run["mean_input_tokens"]
        y = run["accuracy"] * 100

        ax.scatter(x, y)
        ax.annotate(
            run["name"], (x, y),
            xytext=(5, 5),
            textcoords="offset points",
        )

    ax.plot(
        [r["mean_input_tokens"] for r in frontier],
        [r["accuracy"] * 100 for r in frontier],
        linestyle="--",
        label="Pareto frontier",
    )

    ax.set_xlabel("Mean input tokens")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title(
        "Accuracy–Cost Trade-off (GT subset)"
        if gt_only
        else "Accuracy–Cost Trade-off"
    )
    ax.grid(alpha=0.2)
    ax.legend()

    path = Path(
        "outputs/pareto_gt.png"
        if gt_only
        else "outputs/pareto.png"
    )
    path.parent.mkdir(parents=True, exist_ok=True)

    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)

    print(f"Saved plot: {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", nargs="+", required=True)
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--split", choices=["dev", "test"], default="test")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--gt-only", action="store_true")
    args = parser.parse_args()

    if args.gt_only and not args.plot:
        parser.error("--gt-only requires --plot")

    summaries = []
    if args.plot:
        cfg = load_config(args.config)

        samples = load_dataset_split(
            data_dir=cfg.data.data_dir,
            split=args.split,
            datasets=cfg.data.datasets,
            limit=args.limit,
        )

        expected = {
            (s.dataset, s.split, s.sample_id)
            for s in samples
        }

        if not expected or len(expected) != len(samples):
            raise ValueError("Empty manifest or duplicate samples")

        full_expected = expected.copy()

        if args.gt_only:
            expected = {
                (s.dataset, s.split, s.sample_id)
                for s in samples
                if s.gt_bboxes or s.gt_bbox is not None
            }

            if not expected:
                raise ValueError("No annotated samples")
    for raw_path in args.results:
        records = load_results_jsonl(raw_path)
        if args.plot:
            keys = [
                (r["dataset"], r["split"], r["sample_id"])
                for r in records
            ]

            actual = set(keys)

            if len(keys) != len(actual):
                raise ValueError(f"Duplicate samples in {raw_path}")

            if args.gt_only:
                if actual - full_expected:
                    raise ValueError(f"Unexpected samples in {raw_path}")

                records = [
                    r for r, key in zip(records, keys)
                    if key in expected
                ]

                actual = actual & expected
            if actual != expected:
                raise ValueError(
                    f"Incomplete or mismatched run: {raw_path}. "
                    f"Missing: {len(expected - actual)}, "
                    f"Unexpected: {len(actual - expected)}"
                )
        summary = summarize_results(records)

        print(f"=== {raw_path} ===")
        print(json.dumps(summary, indent=2))

        if records:
            summary["name"] = Path(raw_path).stem
            summaries.append(summary)

    if args.plot and summaries:
        plot_results(summaries, gt_only=args.gt_only)


if __name__ == "__main__":
    main()
