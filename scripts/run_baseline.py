#!/usr/bin/env python3
"""Run single-pass baseline or fixed-tiling (2x2 quadrants) control and log to JSONL."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from look_closer import image_ops
from look_closer.agent import format_options, parse_action, window_around
from look_closer.cache import DiskResponseCache
from look_closer.config import load_config
from look_closer.data import load_dataset_split
from look_closer.types import BBox, RunResult, Sample
from look_closer.vlm_client import OpenAICompatibleVLMClient


def _build_baseline_prompt(sample: Sample, mode: str) -> str:
    if mode == "fixed_tiling":
        intro = (
            "You are given an overview image followed by 4 quadrant crops (top-left, top-right, "
            "bottom-left, bottom-right) of the same high-resolution image."
        )
    elif mode == "oracle_crop":
        intro = (
            "You are given a whole-image overview "
            "followed by a crop of the same image."
        )
    else:
        intro = "Answer the multiple-choice question about this image."
    return (
        f"{intro}\n\n"
        f"Question: {sample.question}\n"
        f"Options:\n{format_options(sample.options)}\n\n"
        'Respond with ONLY JSON: {"action":"answer","option":"A","confidence":0.8,"reason":"..."}'
    )


def run_sample(
    sample: Sample,
    client: OpenAICompatibleVLMClient,
    mode: str,
    overview_max_side: int,
    crop_max_side: int,
    jpeg_quality: int,
) -> RunResult:
    t0 = time.perf_counter()
    full_img = image_ops.open_image_rgb(sample.image_path)

    if mode == "single_pass":
        resized = image_ops.resize_max_side(full_img, crop_max_side)
        uris = [image_ops.encode_image_jpeg_b64(resized, jpeg_quality)]
        visited = [BBox.full().to_list()]
    elif mode == "fixed_tiling":
        overview = image_ops.resize_max_side(full_img, overview_max_side)
        quads = image_ops.quadrant_bboxes(overlap=0.05)
        uris = [image_ops.encode_image_jpeg_b64(overview, jpeg_quality)]
        for q in quads:
            crop = image_ops.crop_region(full_img, q, max_side=crop_max_side)
            uris.append(image_ops.encode_image_jpeg_b64(crop, jpeg_quality))
        visited = [BBox.full().to_list()] + [q.to_list() for q in quads]

    elif mode == "oracle_crop":
        boxes = sample.gt_bboxes or (
            [sample.gt_bbox] if sample.gt_bbox else []
        )

        if not boxes:
            raise ValueError(f"No GT boxes: {sample.sample_id}")

        union = BBox(
            min(b.x1 for b in boxes),
            min(b.y1 for b in boxes),
            max(b.x2 for b in boxes),
            max(b.y2 for b in boxes),
        )

        region = window_around(union, size=0.05)

        overview = image_ops.resize_max_side(full_img, overview_max_side)
        crop = image_ops.crop_region(full_img, region, max_side=crop_max_side)

        uris = [
            image_ops.encode_image_jpeg_b64(im, jpeg_quality)
            for im in (overview, crop)
        ]

        visited = [BBox.full().to_list(), region.to_list(),]
    else:
        raise ValueError(f"Unsupported baseline mode: {mode}")

    prompt = _build_baseline_prompt(sample, mode)
    resp = client.generate(prompt, uris)
    valid_opts = {k.upper() for k in sample.options}

    try:
        parsed = parse_action(resp.text, valid_opts)

        if parsed.action != "answer":
            raise ValueError("Expected an answer action")

        pred = (parsed.option or "").upper()
        conf = parsed.confidence
        stop_reason = "single_call_ok"

    except (ValueError, TypeError):
        pred = ""
        conf = 0.0
        stop_reason = "invalid_response"

    gt = sample.answer.strip().upper()
    return RunResult(
        sample_id=sample.sample_id,
        dataset=sample.dataset,
        split=sample.split,
        category=sample.category,
        arm=mode,
        prediction=pred,
        ground_truth=gt,
        correct=(pred in valid_opts and pred == gt),
        confidence=conf,
        stop_reason=stop_reason,
        vlm_calls=1,
        input_tokens=resp.input_tokens,
        output_tokens=resp.output_tokens,
        wall_time_s=time.perf_counter() - t0,
        cost_usd=resp.cost_usd,
        visited_regions=visited,
        gt_bbox=sample.gt_bbox.to_list() if sample.gt_bbox else None,
        gt_bboxes=[b.to_list() for b in sample.gt_bboxes],
        steps=[],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run single-pass or fixed-tiling baseline.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--mode", choices=["single_pass", "fixed_tiling", "oracle_crop"], default="single_pass")
    parser.add_argument("--split", choices=["dev", "test"], default="test")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    samples = load_dataset_split(
        data_dir=cfg.data.data_dir,
        split=args.split,
        datasets=cfg.data.datasets,
        limit=args.limit,
    )
    if args.mode == "oracle_crop":
        samples = [
            s for s in samples
            if s.gt_bboxes or s.gt_bbox is not None
        ]

        if not samples:
            raise ValueError("No annotated samples for oracle crop")
    cache = DiskResponseCache(cfg.paths.cache_dir)
    client = OpenAICompatibleVLMClient(cfg.vlm, cache=cache)

    out_path = (
        Path(args.output)
        if args.output
        else Path(cfg.paths.output_dir) / f"{args.mode}_{args.split}.jsonl"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with out_path.open("w", encoding="utf-8") as fh:
        for sample in samples:
            res = run_sample(
                sample=sample,
                client=client,
                mode=args.mode,
                overview_max_side=cfg.image.overview_max_side,
                crop_max_side=cfg.image.crop_max_side,
                jpeg_quality=cfg.image.jpeg_quality,
            )
            fh.write(json.dumps(res.to_dict(), ensure_ascii=False) + "\n")
            fh.flush()

    print(f"Saved {len(samples)} {args.mode} results to {out_path}")


if __name__ == "__main__":
    main()
