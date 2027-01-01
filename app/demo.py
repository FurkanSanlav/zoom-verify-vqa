#!/usr/bin/env python3
"""Interactive Gradio demo for budget-aware agentic visual search.

Runs locally by default. Public sharing requires DEMO_PASSWORD.
Rate limiting is not implemented.
"""

from __future__ import annotations

import os
import argparse
import json
import sys
import tempfile
from pathlib import Path
from copy import deepcopy

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from look_closer.agent import VisualSearchAgent
from look_closer.cache import DiskResponseCache
from look_closer.config import load_config
from look_closer.detector import build_detector
from look_closer.types import Sample, BBox
from look_closer.image_ops import sub_bbox_to_global, crop_region
from look_closer.vlm_client import OpenAICompatibleVLMClient

ALLOWED_IMAGE_FORMATS = {"JPEG", "PNG", "WEBP"}


def draw_zoom_path(image, regions, steps):
    from PIL import ImageDraw

    result = image.copy()
    draw = ImageDraw.Draw(result)

    colors = ["red", "orange", "cyan", "magenta"]

    for i, region in enumerate(regions[1:], start=1):
        box = BBox.from_list(region)
        pixels = box.to_pixels(*result.size)
        color = colors[(i - 1) % len(colors)]

        draw.rectangle(pixels, outline=color, width=5)
        draw.text(
            (pixels[0] + 5, pixels[1] + 5),
            f"Zoom {i}",
            fill=color
        )

    previous_region = BBox.full()

    for step in steps:
        region = BBox.from_list(step["region"])

        if step["action"] in ("zoom", "detect"):
            source = previous_region if step["action"] == "zoom" else region

            for detection in step["detections"]:
                local_box = BBox.from_list(detection["bbox"])
                global_box = sub_bbox_to_global(source, local_box)
                pixels = global_box.to_pixels(*result.size)

                draw.rectangle(pixels, outline="lime", width=4)
                draw.text(
                    (pixels[0], pixels[1]),
                    f"{detection['label']} {detection['score']:.2f}",
                    fill="lime",
                )

        previous_region = region

    return result


def build_demo(config_path: str):
    try:
        import gradio as gr
        from PIL import Image
    except ImportError as exc:
        raise ImportError(
            "gradio and pillow are required to launch the demo. Install via: "
            "uv sync --all-extras"
        ) from exc

    cfg = load_config(config_path)
    cache = DiskResponseCache(cfg.paths.cache_dir)
    vlm = OpenAICompatibleVLMClient(cfg.vlm, cache=cache)
    detector = build_detector(cfg.detector)

    import random

    root = Path(__file__).resolve().parents[1]
    data_dir = root / cfg.data.data_dir

    candidates = [
        data_dir / "manifest.jsonl",
        data_dir / "full" / "manifest.jsonl",
        data_dir / "smoke" / "manifest.jsonl",
    ]

    manifest = next(
        (p for p in candidates if p.is_file()),
        candidates[0]
    )

    rows = {}

    if manifest.is_file():
        with manifest.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    rows[r["sample_id"]] = r

    featured = {
        "hr8k_81": "Train Number",
        "hr4k_528": "Bank Sign",
        "vstar_0": "Glove Material",
        "hr4k_84": "Counting Dogs",
        "hr4k_496": "Suitcase",
    }

    ids = sorted(rows, key=lambda x: x not in featured)

    choices = [
        (f"{sid} | {rows[sid]['question']}", sid)
        for sid in ids
    ]

    def load_example(sid):
        r = rows.get(sid)

        image = None
        fields = [""] * 5

        if r:
            path = root / r["image_path"]

            if not path.is_file():
                path = manifest.parent / r["image_path"]

            with Image.open(path) as im:
                image = im.convert("RGB")

            fields = [
                r["question"],
                *[r["options"].get(k, "") for k in "ABCD"]
            ]

        return (
            gr.Image(
                value=image,
                type="pil",
                interactive=True
            ),
            *[
                gr.Textbox(value=x, interactive=not r)
                for x in fields
            ],
            "", "{}", None, []
        )

    def run_query(
        sid : str,
        image: Image.Image | None,
        question: str,
        opt_a: str,
        opt_b: str,
        opt_c: str,
        opt_d: str,
        step_budget: int,
        search_mode: str,
    ):
        if image is None or not question.strip():
            return "Please upload an image and enter a question.", "{}", None, []
        if image.format and image.format.upper() not in ALLOWED_IMAGE_FORMATS:
            return f"Unsupported image format: {image.format}", "{}", None, []

        run_cfg = deepcopy(cfg)
        run_cfg.agent.step_budget = max(1, min(8, int(step_budget)))

        run_cfg.agent.detector_locate = search_mode == "detector_guided"
        run_cfg.agent.use_detector_verifier = search_mode != "pure_vlm"

        agent = VisualSearchAgent(
            cfg=run_cfg,
            vlm=vlm,
            detector=detector if search_mode != "pure_vlm" else None,
        )

        options = {
            k: v.strip()
            for k, v in [("A", opt_a), ("B", opt_b), ("C", opt_c), ("D", opt_d)]
            if v.strip()
        }

        if len(options) < 2:
            return "Please enter at least two answer options.", "{}", None, []

        # On Windows, writing to the same file while a `NamedTemporaryFile` is open can cause issues.
        with tempfile.TemporaryDirectory() as tmp:
            image_path = Path(tmp) / "image.jpg"
            image.convert("RGB").save(image_path, format="JPEG", quality=92)

            sample = Sample(
                sample_id="demo_live",
                dataset="demo",
                split="demo",
                image_path=str(image_path),
                question=question.strip(),
                options=options,
                answer="",
            )

            result = agent.run(
                sample,
                arm=f"demo_k{run_cfg.agent.step_budget}_{search_mode}",
            )

            confidence_text = (
                f"{result.confidence:.2%}"
                if result.confidence is not None
                else "N/A"
            )

            summary = (
                f"Strategy: {search_mode}\n"
                f"Prediction: {result.prediction} — "
                f"{options.get(result.prediction, '')}\n"
                f"Confidence: {confidence_text}\n"
                f"Stop reason: {result.stop_reason}\n"
                f"VLM calls: {result.vlm_calls}\n"
                f"Input tokens: {result.input_tokens:,}\n"
                f"Output tokens: {result.output_tokens:,}\n"
                f"Wall time: {result.wall_time_s:.2f} s"
            )

            if sid in rows:
                r = rows[sid]
                key = r["answer"]

                summary += (
                    f"\nGround truth: {key} — {r['options'][key]}"
                    f"\nResult: {'✅ Correct' if result.prediction == key else '❌ Incorrect'}"
                )

            gallery = [
                (
                    crop_region(
                        image,
                        BBox.from_list(region),
                        max_side=run_cfg.image.crop_max_side,
                    ),
                    f"Zoom {i}",
                )
                for i, region in enumerate(
                    result.visited_regions[1:], start=1
                )
            ]

            return (
                summary,
                json.dumps(result.steps, indent=2),
                draw_zoom_path(image, result.visited_regions, result.steps),
                gallery,
            )

    with gr.Blocks(title="Look Closer") as demo:
        gr.Markdown("# Look Closer: Budget-Aware Agentic Visual Search")

        example = gr.State("custom")
        quick = {}

        with gr.Row(equal_height=False):
            picker = gr.Dropdown(
                choices=choices,
                value=None,
                label="Search benchmark",
                show_label=False,
                container=False,
                filterable=True,
                scale=6,
                min_width=320,
            )

            for sid, title in zip(
                featured,
                [
                    "🚂 Train",
                    "🏦 Bank",
                    "🧤 Glove",
                    "🐕 Dogs",
                    "🧳 Suitcase",
                ]
            ):
                if sid in rows:
                    quick[sid] = gr.Button(
                        title,
                        size="sm",
                        scale=0,
                        min_width=95,
                    )

            random_btn = gr.Button(
                "🎲 Random",
                size="sm",
                scale=0,
                min_width=105,
                interactive=bool(ids),
            )

        with gr.Row():
            img_in = gr.Image(
                type="pil",
                label="High-Resolution Image",
            )

            with gr.Column():
                q_in = gr.Textbox(label="Question")

                with gr.Row():
                    opt_a = gr.Textbox(label="Option A")
                    opt_b = gr.Textbox(label="Option B")

                with gr.Row():
                    opt_c = gr.Textbox(label="Option C")
                    opt_d = gr.Textbox(label="Option D")

                mode_in = gr.Radio(
                    choices=[
                        ("Detector-guided", "detector_guided"),
                        ("VLM-guided + verifier", "vlm_guided"),
                        ("Pure VLM", "pure_vlm"),
                    ],

                    # default method
                    value="detector_guided",

                    label="Search Strategy",
                )

                k_slider = gr.Slider(
                    1, 8, value=4, step=1,
                    label="Step Budget (K)",
                )

                run_btn = gr.Button(
                    "Run Agent",
                    variant="primary",
                )

        with gr.Row():
            out_image = gr.Image(
                label="Agent Zoom Path",
            )

            with gr.Column():
                out_summary = gr.Textbox(
                    label="Result Summary",
                    lines=9,
                    interactive=False,
                )

                out_gallery = gr.Gallery(
                    label="Visited Zoom Regions",
                    columns=1,
                    rows=1,
                    height=500,
                    object_fit="contain",
                )

        with gr.Accordion("Detailed JSON Trace", open=False):
            out_trace = gr.Code(language="json")

        fields = [
            img_in, q_in,
            opt_a, opt_b, opt_c, opt_d
        ]

        results = [
            out_summary,
            out_trace,
            out_image,
            out_gallery,
        ]

        outputs = [example, picker] + fields + results

        def select(sid, current):
            if not sid or sid == current:
                return [gr.skip() for _ in outputs]

            return sid, sid, *load_example(sid)

        def shortcut(sid):
            return lambda current: select(sid, current)

        for sid, btn in quick.items():
            btn.click(
                fn=shortcut(sid),
                inputs=example,
                outputs=outputs,
            )

        picker.input(
            fn=select,
            inputs=[picker, example],
            outputs=outputs,
        )

        def pick_random(current):
            pool = [sid for sid in ids if sid != current]

            return select(
                random.choice(pool) if pool else None,
                current,
            )

        random_btn.click(
            fn=pick_random,
            inputs=example,
            outputs=outputs,
        )

        def custom_image():
            return (
                "custom",
                None,
                *[
                    gr.Textbox(value="", interactive=True)
                    for _ in range(5)
                ],
                "", "{}", None, []
            )

        img_in.input(
            fn=custom_image,
            inputs=None,
            outputs=[example, picker] + fields[1:] + results,
        )

        run_btn.click(
            fn=run_query,
            inputs=[
                example,
                img_in, q_in,
                opt_a, opt_b, opt_c, opt_d,
                k_slider, mode_in,
            ],
            outputs=results,
        )

    return demo


def main():
    parser = argparse.ArgumentParser(
        description="Launch Look Closer Gradio demo."
    )
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()

    password = os.getenv("DEMO_PASSWORD")

    if args.share and not password:
        parser.error("Set DEMO_PASSWORD before using --share.")

    demo = build_demo(args.config)
    demo.launch(
        server_name="127.0.0.1",
        server_port=args.port,
        share=args.share,
        auth=("demo", password) if args.share else None,
    )


if __name__ == "__main__":
    main()
