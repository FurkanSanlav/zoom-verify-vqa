#!/usr/bin/env python3
"""Run the budget-aware visual search agent (supports K sweep & ablation flags)."""

import argparse
import json
import sys
from pathlib import Path

# Let the script import look_closer when run directly, without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from look_closer.agent import VisualSearchAgent
from look_closer.cache import DiskResponseCache
from look_closer.config import load_config
from look_closer.data import load_dataset_split
from look_closer.detector import build_detector
from look_closer.vlm_client import OpenAICompatibleVLMClient, SpendCapExceededError


def main():
    parser = argparse.ArgumentParser(description="Run Look Closer agent on a benchmark split.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--split", choices=["dev", "test"], default="test")
    parser.add_argument("--step-budget", type=int, default=None, help="Override step budget K")
    parser.add_argument("--no-detector", action="store_true", help="Ablation: disable detector")
    parser.add_argument(
        "--no-confidence-stop",
        action="store_true",
        help="Ablation: disable confidence threshold stop",
    )
    parser.add_argument(
        "--no-zoom-requirement",
        action="store_true",
        help="Ablation: allow answering before any zoom",
    )
    parser.add_argument(
        "--confidence-source",
        choices=["verbal", "logprob"],
        default=None,
        help="Confidence used by the stopping rule (default: from config)",
    )
    parser.add_argument(
        "--no-locate-first",
        action="store_true",
        help="Ablation: step 1 offers all actions instead of asking where the target is",
    )
    parser.add_argument(
        "--no-detector-locate",
        action="store_true",
        help="Ablation: place the first zoom by the model's cell only",
    )
    parser.add_argument(
        "--no-relook",
        action="store_true",
        help="Ablation: after a rejected answer the model chooses the next view",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.step_budget is not None:
        cfg.agent.step_budget = args.step_budget
    if args.no_detector:
        cfg.agent.use_detector_verifier = False
    if args.no_confidence_stop:
        cfg.agent.use_confidence_stop = False
    if args.no_zoom_requirement:
        cfg.agent.require_zoom_before_answer = False
    if args.confidence_source is not None:
        cfg.agent.confidence_source = args.confidence_source
    if args.no_locate_first:
        cfg.agent.locate_first = False
    if args.no_detector_locate:
        cfg.agent.detector_locate = False
    if args.no_relook:
        cfg.agent.relook_after_reject = False

    # The arm name says which settings produced a results file, e.g. agent_k4_nodet.
    arm_parts = [f"agent_k{cfg.agent.step_budget}"]
    if not cfg.agent.use_detector_verifier:
        arm_parts.append("nodet")
    if not cfg.agent.use_confidence_stop:
        arm_parts.append("noconf")
    if not cfg.agent.require_zoom_before_answer:
        arm_parts.append("nozoomreq")
    if cfg.agent.confidence_source == "verbal":
        arm_parts.append("verbalconf")
    if not cfg.agent.locate_first:
        arm_parts.append("nolocate")
    if not cfg.agent.detector_locate:
        arm_parts.append("nodetloc")
    if not cfg.agent.relook_after_reject:
        arm_parts.append("norelook")
    arm_name = "_".join(arm_parts)

    samples = load_dataset_split(
        data_dir=cfg.data.data_dir,
        split=args.split,
        datasets=cfg.data.datasets,
        limit=args.limit,
    )
    cache = DiskResponseCache(cfg.paths.cache_dir)
    vlm = OpenAICompatibleVLMClient(cfg.vlm, cache=cache)
    detector = None
    if cfg.agent.use_detector_verifier:
        detector = build_detector(cfg.detector)
    agent = VisualSearchAgent(cfg=cfg, vlm=vlm, detector=detector)

    if args.output:
        out_path = Path(args.output)
    else:
        out_path = Path(cfg.paths.output_dir) / f"{arm_name}_{args.split}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    failed = []
    with out_path.open("w", encoding="utf-8") as f:
        for sample in samples:
            try:
                result = agent.run(sample, arm=arm_name)
            except SpendCapExceededError:
                # Out of budget: every later question would fail too, so stop the run.
                raise
            except Exception as error:  # noqa: BLE001 (safety net: one bad question must not stop a 3-hour run)
                # Skip this question but keep the run going; the count is printed at the end.
                failed.append(sample.sample_id)
                print(f"FAILED {sample.sample_id}: {error}")
                continue
            f.write(json.dumps(result.to_dict(), ensure_ascii=False) + "\n")
            # Write each line to disk right away, so a stopped run keeps its results.
            f.flush()

    saved = len(samples) - len(failed)
    print(f"Saved {saved} results for {arm_name} to {out_path}")
    if failed:
        print(f"Failed questions: {len(failed)} ({', '.join(failed)})")


if __name__ == "__main__":
    main()
