#!/usr/bin/env python3
"""Local Gradio demo skeleton for visualizing the live zoom path and detector boxes.

Track B (Efe) owns interactive UI polish in Week 6.
Security notes:
- Listens strictly on 127.0.0.1 (never 0.0.0.0).
- Validates uploaded image format via Pillow before processing.
- TODO(security): Authentication/rate-limiting omitted because this demo runs locally
  only for classroom presentation (127.0.0.1, no multi-user exposure).
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from look_closer.agent import VisualSearchAgent
from look_closer.cache import DiskResponseCache
from look_closer.config import load_config
from look_closer.detector import build_detector
from look_closer.types import Sample
from look_closer.vlm_client import OpenAICompatibleVLMClient

ALLOWED_IMAGE_FORMATS = {"JPEG", "PNG", "WEBP"}


def build_demo(config_path: str):
    try:
        import gradio as gr
        from PIL import Image
    except ImportError as exc:
        raise ImportError(
            "gradio and pillow are required to launch the demo. Install via: "
            ".venv/bin/pip install -r requirements.txt"
        ) from exc

    cfg = load_config(config_path)
    cache = DiskResponseCache(cfg.paths.cache_dir)
    vlm = OpenAICompatibleVLMClient(cfg.vlm, cache=cache)
    detector = build_detector(cfg.detector)
    agent = VisualSearchAgent(cfg=cfg, vlm=vlm, detector=detector)

    def run_query(
        image: Image.Image | None,
        question: str,
        opt_a: str,
        opt_b: str,
        opt_c: str,
        opt_d: str,
        step_budget: int,
    ):
        if image is None or not question.strip():
            return "Please upload an image and enter a question.", "{}"
        if image.format and image.format.upper() not in ALLOWED_IMAGE_FORMATS:
            return f"Unsupported image format: {image.format}", "{}"

        cfg.agent.step_budget = max(1, min(8, int(step_budget)))
        options = {
            k: v.strip()
            for k, v in [("A", opt_a), ("B", opt_b), ("C", opt_c), ("D", opt_d)]
            if v.strip()
        }
        if not options:
            options = {"A": "Yes", "B": "No"}

        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=True) as tmp:
            image.convert("RGB").save(tmp.name, format="JPEG", quality=92)
            sample = Sample(
                sample_id="demo_live",
                dataset="demo",
                split="demo",
                image_path=tmp.name,
                question=question.strip(),
                options=options,
                answer="",
            )
            result = agent.run(sample, arm=f"demo_k{cfg.agent.step_budget}")

        summary = (
            f"Prediction: {result.prediction} (conf={result.confidence}) | "
            f"Stop: {result.stop_reason} | Calls: {result.vlm_calls} | "
            f"Tokens: {result.input_tokens} in / {result.output_tokens} out"
        )
        return summary, json.dumps(result.steps, indent=2)

    with gr.Blocks(title="Look Closer — Agentic Visual Search") as demo:
        gr.Markdown("# Look Closer: Budget-Aware Agentic Visual Search")
        with gr.Row():
            img_in = gr.Image(type="pil", label="High-Resolution Image")
            with gr.Column():
                q_in = gr.Textbox(label="Question")
                opt_a = gr.Textbox(label="Option A")
                opt_b = gr.Textbox(label="Option B")
                opt_c = gr.Textbox(label="Option C")
                opt_d = gr.Textbox(label="Option D")
                k_slider = gr.Slider(1, 8, value=4, step=1, label="Step Budget (K)")
                run_btn = gr.Button("Run Agent")
        out_summary = gr.Textbox(label="Result Summary")
        out_trace = gr.Code(label="Step-by-Step Zoom & Detector Trace", language="json")
        run_btn.click(
            run_query,
            inputs=[img_in, q_in, opt_a, opt_b, opt_c, opt_d, k_slider],
            outputs=[out_summary, out_trace],
        )
    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch Look Closer Gradio demo locally.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    demo = build_demo(args.config)
    demo.launch(server_name="127.0.0.1", server_port=args.port, share=False)


if __name__ == "__main__":
    main()
