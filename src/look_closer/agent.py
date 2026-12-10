"""Core budget-aware agentic visual search loop.

Track A (Furkan) owns the agent loop, action parser, budget-aware prompting, and state updates.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from typing import Any

from look_closer import image_ops
from look_closer.confidence import option_probability
from look_closer.config import ProjectConfig
from look_closer.detector import BaseDetector
from look_closer.types import (
    Action,
    AgentState,
    BBox,
    EvidenceCrop,
    RunResult,
    Sample,
    StepTrace,
    VLMResponse,
)
from look_closer.verifier import EvidenceVerifier
from look_closer.vlm_client import BaseVLMClient

_DECODER = json.JSONDecoder()


def format_options(options: dict[str, str]) -> str:
    return "\n".join(f"  {k}: {v}" for k, v in sorted(options.items()))


def build_step_prompt(
    state: AgentState, grid_size: int = 3, answer_block: str | None = None
) -> str:
    """Construct a concise, budget-aware prompt for one Perceive->Reason->Act step.

    `answer_block`, when set, removes `answer` from the allowed actions and says why.
    """
    memory_block = (
        "\n".join(f"- {m}" for m in state.memory[-6:]) if state.memory else "- (none yet)"
    )
    confirmed = (
        ", ".join(sorted(k for k, v in state.detected_phrases.items() if v))
        or "(none yet)"
    )
    if answer_block:
        answer_line = f"- answer is NOT allowed this step: {answer_block}\n"
    else:
        answer_line = (
            '- {"action":"answer","option":"A","confidence":0.85,'
            '"target_entities":["<object named in the question>"],"reason":"..."}\n'
            "  target_entities: short names of the objects the question is about "
            '(e.g. ["scarf"] or ["cup","laptop"]); a detector checks them in the views you visited.\n'
        )
    return (
        "You are a budget-aware visual search agent answering a multiple-choice question "
        "about a high-resolution image.\n"
        "Image 1: downscaled overview of the whole image; the red box marks your current view.\n"
        f"Image 2: your current view, as sharp as the size limit allows, with a {grid_size}x{grid_size} grid "
        f"(rows A-{chr(ord('A') + grid_size - 1)} top to bottom, cols 1-{grid_size} left to right).\n"
        "Zoom cells and zoom bboxes refer to Image 2 (the current view), not Image 1.\n"
        "Large views are downscaled, so small objects, text and colours are unreliable until "
        "you zoom in. Zoom in on the region that contains the target before answering.\n\n"
        f"Question: {state.sample.question}\n"
        f"Options:\n{format_options(state.sample.options)}\n\n"
        f"Current view in whole-image coordinates [x1,y1,x2,y2]: {state.current_region.to_list()}\n"
        f"Steps remaining (including this step): {state.steps_remaining} / {state.step_budget}\n"
        f"Detector-confirmed entities so far: {confirmed}\n"
        f"Recent memory:\n{memory_block}\n\n"
        "Respond with ONLY one JSON object choosing one action:\n"
        '- {"action":"zoom","cell":"B2","reason":"..."}\n'
        '- {"action":"zoom","bbox":[x1,y1,x2,y2],"reason":"..."}  (normalized within Image 2)\n'
        '- {"action":"back","reason":"..."}\n'
        '- {"action":"detect","phrase":"target object","reason":"..."}\n'
        f"{answer_line}"
        "Be budget-aware: if steps_remaining == 1, you must output an answer."
    )


def build_forced_answer_prompt(state: AgentState) -> str:
    memory_block = (
        "\n".join(f"- {m}" for m in state.memory[-8:]) if state.memory else "- (none)"
    )
    return (
        "Your step budget is exhausted. Based on all gathered evidence, choose the best "
        "multiple-choice option now.\n\n"
        f"Question: {state.sample.question}\n"
        f"Options:\n{format_options(state.sample.options)}\n\n"
        f"Evidence memory:\n{memory_block}\n\n"
        'Respond with ONLY JSON: {"action":"answer","option":"A","confidence":0.5,"reason":"..."}'
    )


def _first_action_object(text: str) -> dict[str, Any]:
    """Return the first JSON object in `text` that has an 'action' key."""
    for m in re.finditer(r"\{", text):
        try:
            obj, _ = _DECODER.raw_decode(text, m.start())
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and "action" in obj:
            return obj
    raise ValueError(f"No JSON action object found in VLM output: {text[:160]!r}")


def parse_action(raw_text: str, valid_options: set[str]) -> Action:
    """Safely parse the VLM's JSON action output with clean validation."""
    data = _first_action_object(raw_text.strip())

    act = str(data["action"]).strip().lower()
    reason = str(data.get("reason", "")).strip()

    if act == "zoom":
        cell = data.get("cell")
        bbox_raw = data.get("bbox")
        bbox = BBox.from_list(bbox_raw) if bbox_raw is not None else None
        if cell is None and bbox is None:
            raise ValueError("zoom action requires 'cell' or 'bbox'")
        return Action(
            action="zoom",
            cell=str(cell).strip().upper() if cell is not None else None,
            bbox=bbox,
            reason=reason,
        )
    if act == "back":
        return Action(action="back", reason=reason)
    if act == "detect":
        phrase = str(data.get("phrase", "")).strip()
        if not phrase:
            raise ValueError("detect action requires non-empty 'phrase'")
        return Action(action="detect", phrase=phrase, reason=reason)
    if act == "answer":
        opt = str(data.get("option", "")).strip().upper()
        if valid_options and opt not in valid_options:
            raise ValueError(f"Invalid option '{opt}'. Expected one of {sorted(valid_options)}")
        conf_raw = data.get("confidence", 0.5)
        conf = max(0.0, min(1.0, float(conf_raw)))
        entities_raw = data.get("target_entities") or []
        entities = [str(e).strip() for e in entities_raw if str(e).strip()]
        return Action(
            action="answer",
            option=opt,
            confidence=conf,
            target_entities=entities,
            reason=reason,
        )
    raise ValueError(f"Unknown action '{act}'")


class VisualSearchAgent:
    """Implements Perceive -> Reason/Plan -> Act -> Check/Revise over high-res images."""

    def __init__(
        self,
        cfg: ProjectConfig,
        vlm: BaseVLMClient,
        detector: BaseDetector | None = None,
        verifier: EvidenceVerifier | None = None,
        render_views: Callable[[Sample, BBox], tuple[list[str], Any]] | None = None,
    ) -> None:
        self.cfg = cfg
        self.vlm = vlm
        self.detector = detector
        self.verifier = verifier or EvidenceVerifier(
            cfg.agent, detector_threshold=cfg.detector.score_threshold
        )
        self._render_views = render_views or self._default_render_views
        self._view_cache: tuple[str, Any, Any] | None = None

    def _default_render_views(self, sample: Sample, region: BBox) -> tuple[list[str], Any]:
        """Return [overview with current-region box, gridded crop] URIs and the clean crop."""
        img_cfg = self.cfg.image
        if self._view_cache is None or self._view_cache[0] != sample.image_path:
            full_img = image_ops.open_image_rgb(sample.image_path)
            overview = image_ops.resize_max_side(full_img, img_cfg.overview_max_side)
            self._view_cache = (sample.image_path, full_img, overview)
        _, full_img, overview = self._view_cache
        overview_marked = image_ops.draw_region_box(overview, region)
        crop = image_ops.crop_region(full_img, region, max_side=img_cfg.crop_max_side)
        crop_grid = image_ops.draw_grid_overlay(crop, img_cfg.grid_size)
        uris = [
            image_ops.encode_image_jpeg_b64(overview_marked, img_cfg.jpeg_quality),
            image_ops.encode_image_jpeg_b64(crop_grid, img_cfg.jpeg_quality),
        ]
        return uris, crop

    def _record_evidence(self, state: AgentState, crop_img: Any, note: str) -> EvidenceCrop:
        ev = EvidenceCrop(
            step=state.step,
            region=state.current_region,
            note=note,
            crop_image=crop_img,
        )
        state.evidence_crops.append(ev)
        # Keep only the most recent `max_pinned_crops` images in memory to bound RAM.
        limit = max(1, self.cfg.agent.max_pinned_crops)
        if len(state.evidence_crops) > limit:
            for old in state.evidence_crops[:-limit]:
                old.crop_image = None
        return ev

    def _answer_block(
        self, state: AgentState, has_zoomed: bool, last_answer_rejected: bool
    ) -> str | None:
        """Why `answer` is disallowed this step, or None. The last step always allows it."""
        if state.steps_remaining <= 1:
            return None
        if last_answer_rejected:
            return "your previous answer was rejected; zoom, back or detect first"
        if self.cfg.agent.require_zoom_before_answer and not has_zoomed:
            return "you have not zoomed yet; zoom in on the target region first"
        return None

    def _confidences(
        self, action: Action, resp: VLMResponse, valid_opts: set[str]
    ) -> tuple[float | None, float | None, float | None]:
        """Return (used, verbal, logprob); falls back to verbal when logprobs are unavailable."""
        verbal = action.confidence
        logprob = option_probability(resp.token_logprobs, action.option or "", valid_opts)
        if self.cfg.agent.confidence_source == "logprob" and logprob is not None:
            return logprob, verbal, logprob
        return verbal, verbal, logprob

    def run(self, sample: Sample, arm: str | None = None) -> RunResult:
        t0 = time.perf_counter()
        state = AgentState(sample=sample, step_budget=self.cfg.agent.step_budget)
        valid_opts = {k.upper() for k in sample.options}
        arm_name = arm or f"agent_k{self.cfg.agent.step_budget}"

        vlm_calls = 0
        total_in_tok = 0
        total_out_tok = 0
        total_cost = 0.0
        best_option: str | None = None
        best_conf: float | None = None
        best_verbal: float | None = None
        best_logprob: float | None = None
        stop_reason = "budget_exhausted"
        has_zoomed = False
        last_answer_rejected = False

        while state.steps_remaining > 0:
            state.step += 1
            uris, crop_img = self._render_views(sample, state.current_region)
            if not state.evidence_crops or state.evidence_crops[-1].region != state.current_region:
                self._record_evidence(state, crop_img, note=f"step {state.step} view")

            answer_block = self._answer_block(state, has_zoomed, last_answer_rejected)
            prompt = build_step_prompt(state, self.cfg.image.grid_size, answer_block)
            action: Action | None = None
            local_box: BBox | None = None
            err: ValueError | None = None
            for attempt in range(1 + self.cfg.agent.parse_retries):
                if attempt:
                    prompt = (
                        build_step_prompt(state, self.cfg.image.grid_size, answer_block)
                        + f"\n\nYour previous reply was invalid ({err}). "
                        "Reply with ONLY one valid JSON action object."
                    )
                resp = self.vlm.generate(prompt, uris)
                vlm_calls += 1
                total_in_tok += resp.input_tokens
                total_out_tok += resp.output_tokens
                total_cost += resp.cost_usd
                try:
                    action = parse_action(resp.text, valid_opts)
                    if action.action == "answer" and answer_block:
                        raise ValueError(f"answer not allowed this step: {answer_block}")
                    if action.action == "zoom":
                        local_box = (
                            image_ops.cell_to_bbox(
                                action.cell,
                                grid_size=self.cfg.image.grid_size,
                                overlap=self.cfg.image.cell_overlap,
                            )
                            if action.cell is not None
                            else action.bbox
                        )
                    err = None
                    break
                except ValueError as exc:
                    action, err = None, exc

            if action is None:
                assert err is not None
                state.memory.append(f"Step {state.step}: invalid JSON ({err}); retry cleanly.")
                state.traces.append(
                    StepTrace(
                        step=state.step,
                        region=state.current_region.to_list(),
                        action="parse_error",
                        args={"error": str(err)},
                        reason=resp.text[:160],
                        input_tokens=resp.input_tokens,
                        output_tokens=resp.output_tokens,
                        latency_s=resp.latency_s,
                        cached=resp.cached,
                    )
                )
                continue

            step_dets: list[dict[str, Any]] = []
            verifier_note = ""
            last_answer_rejected = action.action == "answer"

            if action.action == "zoom":
                assert local_box is not None
                has_zoomed = True
                next_region = image_ops.sub_bbox_to_global(state.current_region, local_box)
                state.region_stack.append(next_region)
                state.visited_regions.append(next_region)
                state.memory.append(
                    f"Step {state.step}: zoomed to {action.cell or local_box.to_list()} "
                    f"({action.reason})"
                )

            elif action.action == "back":
                if len(state.region_stack) > 1:
                    state.region_stack.pop()
                state.memory.append(f"Step {state.step}: backed out ({action.reason})")

            elif action.action == "detect":
                phrase = action.phrase or ""
                dets = (
                    self.detector.detect(
                        crop_img, phrase, score_threshold=self.cfg.detector.score_threshold
                    )
                    if self.detector is not None
                    else []
                )
                key = phrase.strip().lower()
                state.detected_phrases.setdefault(key, []).extend(dets)
                state.evidence_crops[-1].detections.extend(dets)
                step_dets = [d.to_dict() for d in dets]
                summary = (
                    f"found {len(dets)} box(es), top={dets[0].score:.2f}"
                    if dets
                    else "no detections"
                )
                state.memory.append(f"Step {state.step}: detect('{phrase}') -> {summary}")

            elif action.action == "answer":
                best_option = action.option
                best_conf, best_verbal, best_logprob = self._confidences(action, resp, valid_opts)
                decision = self.verifier.should_stop(
                    state=state,
                    confidence=best_conf,
                    target_entities=action.target_entities,
                    detector=self.detector,
                )
                verifier_note = decision.reason
                step_dets = [d.to_dict() for d in decision.auto_detections]
                state.traces.append(
                    StepTrace(
                        step=state.step,
                        region=state.current_region.to_list(),
                        action="answer",
                        args={
                            "option": action.option,
                            "confidence": best_conf,
                            "confidence_verbal": best_verbal,
                            "confidence_logprob": best_logprob,
                            "target_entities": action.target_entities,
                        },
                        reason=action.reason,
                        detections=step_dets,
                        verifier_note=verifier_note,
                        input_tokens=resp.input_tokens,
                        output_tokens=resp.output_tokens,
                        latency_s=resp.latency_s,
                        cached=resp.cached,
                    )
                )
                if decision.should_stop:
                    stop_reason = decision.reason
                    break
                state.memory.append(
                    f"Step {state.step}: answer '{action.option}' rejected ({decision.reason}); "
                    "zoom closer or detect the target before answering again."
                )
                continue

            state.traces.append(
                StepTrace(
                    step=state.step,
                    region=state.current_region.to_list(),
                    action=action.action,
                    args={
                        "cell": action.cell,
                        "bbox": action.bbox.to_list() if action.bbox else None,
                        "phrase": action.phrase,
                    },
                    reason=action.reason,
                    detections=step_dets,
                    verifier_note=verifier_note,
                    input_tokens=resp.input_tokens,
                    output_tokens=resp.output_tokens,
                    latency_s=resp.latency_s,
                    cached=resp.cached,
                )
            )

        # Hard-stop fallback if no accepted answer was produced within budget K.
        if best_option is None:
            uris, _ = self._render_views(sample, state.current_region)
            resp = self.vlm.generate(build_forced_answer_prompt(state), uris)
            vlm_calls += 1
            total_in_tok += resp.input_tokens
            total_out_tok += resp.output_tokens
            total_cost += resp.cost_usd
            try:
                forced = parse_action(resp.text, valid_opts)
                best_option = forced.option or min(valid_opts)
                best_conf, best_verbal, best_logprob = self._confidences(forced, resp, valid_opts)
            except ValueError:
                best_option = min(valid_opts) if valid_opts else ""
                best_conf = 0.0
            stop_reason = "forced_at_budget"

        wall_time = time.perf_counter() - t0
        gt = sample.answer.strip().upper()
        pred = (best_option or "").strip().upper()

        return RunResult(
            sample_id=sample.sample_id,
            dataset=sample.dataset,
            split=sample.split,
            category=sample.category,
            arm=arm_name,
            prediction=pred,
            ground_truth=gt,
            correct=(pred == gt),
            confidence=best_conf,
            stop_reason=stop_reason,
            vlm_calls=vlm_calls,
            input_tokens=total_in_tok,
            output_tokens=total_out_tok,
            wall_time_s=wall_time,
            cost_usd=total_cost,
            visited_regions=[r.to_list() for r in state.visited_regions],
            gt_bbox=sample.gt_bbox.to_list() if sample.gt_bbox else None,
            steps=[vars(t) for t in state.traces],
            confidence_verbal=best_verbal,
            confidence_logprob=best_logprob,
            gt_bboxes=[b.to_list() for b in sample.gt_bboxes],
        )
