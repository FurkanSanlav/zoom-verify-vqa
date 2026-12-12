"""Core budget-aware agentic visual search loop.

Track A (Furkan) owns the agent loop, action parser, budget-aware prompting, and state updates.
"""

import json
import time
from dataclasses import asdict, dataclass

from look_closer import image_ops
from look_closer.confidence import option_probability
from look_closer.types import (
    Action,
    AgentState,
    BBox,
    EvidenceCrop,
    RunResult,
    StepTrace,
    VLMResponse,
)
from look_closer.verifier import EvidenceVerifier

# Smallest zoom box, as a fraction of the current view's width and height.
MIN_ZOOM_SIZE = 0.05


def format_options(options):
    lines = []
    for letter, text in sorted(options.items()):
        lines.append(f"  {letter}: {text}")
    return "\n".join(lines)


def build_step_prompt(state, grid_size=3, answer_block=None):
    """Construct a concise, budget-aware prompt for one Perceive->Reason->Act step.

    `answer_block`, when set, removes `answer` from the allowed actions and says why.
    """
    if state.memory:
        memory_lines = []
        for note in state.memory[-6:]:
            memory_lines.append(f"- {note}")
        memory_block = "\n".join(memory_lines)
    else:
        memory_block = "- (none yet)"

    # Phrases the detector actually found something for.
    confirmed_names = []
    for phrase, detections in state.detected_phrases.items():
        if detections:
            confirmed_names.append(phrase)
    if confirmed_names:
        confirmed = ", ".join(sorted(confirmed_names))
    else:
        confirmed = "(none yet)"

    # Letter of the last grid row, e.g. "C" for a 3x3 grid.
    last_row = chr(ord("A") + grid_size - 1)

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
        f"(rows A-{last_row} top to bottom, cols 1-{grid_size} left to right).\n"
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


def build_locate_prompt(state, grid_size=3):
    """First-step prompt: only ask which grid cell holds the target, so the agent always zooms once."""
    last_row = chr(ord("A") + grid_size - 1)
    return (
        "You are searching a high-resolution image for the object a multiple-choice question is about.\n"
        "Image 1: downscaled overview of the whole image.\n"
        f"Image 2: the whole image with a {grid_size}x{grid_size} grid "
        f"(rows A-{last_row} top to bottom, cols 1-{grid_size} left to right).\n"
        "The image is downscaled, so the object may be too small to see clearly. "
        "Do not answer the question yet: choose the cell where the object most likely is, "
        "and you will see that cell at full resolution next. "
        'Also name the object from the question in 1-4 words in "target"; a detector will search for it.\n\n'
        f"Question: {state.sample.question}\n"
        f"Options:\n{format_options(state.sample.options)}\n\n"
        'Respond with ONLY JSON: {"action":"zoom","cell":"<cell>","target":"<object named in the question>","reason":"..."}'
    )


def build_forced_answer_prompt(state):
    if state.memory:
        memory_lines = []
        for note in state.memory[-8:]:
            memory_lines.append(f"- {note}")
        memory_block = "\n".join(memory_lines)
    else:
        memory_block = "- (none)"
    return (
        "Your step budget is exhausted. Based on all gathered evidence, choose the best "
        "multiple-choice option now.\n\n"
        f"Question: {state.sample.question}\n"
        f"Options:\n{format_options(state.sample.options)}\n\n"
        f"Evidence memory:\n{memory_block}\n\n"
        'Respond with ONLY JSON: {"action":"answer","option":"A","confidence":0.5,"reason":"..."}'
    )


def _first_action_object(text):
    """Return the first JSON object in `text` that has an 'action' key."""
    # The model sometimes writes text or several objects around its JSON,
    # so try to read a JSON object starting at every "{" until one has an "action".
    decoder = json.JSONDecoder()
    for start in range(len(text)):
        if text[start] != "{":
            continue
        try:
            # raw_decode reads one JSON value starting at `start` and ignores what follows.
            obj, _ = decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and "action" in obj:
            return obj
    raise ValueError(f"No JSON action object found in VLM output: {text[:160]!r}")


def parse_action(raw_text, valid_options):
    """Safely parse the VLM's JSON action output with clean validation."""
    data = _first_action_object(raw_text.strip())
    act = str(data["action"]).strip().lower()
    reason = str(data.get("reason", "")).strip()

    if act == "zoom":
        cell = data.get("cell")
        bbox = None
        if data.get("bbox") is not None:
            bbox = BBox.from_list(data["bbox"])
        if cell is None and bbox is None:
            raise ValueError("zoom action requires 'cell' or 'bbox'")
        if cell is not None:
            cell = str(cell).strip().upper()
        target = str(data.get("target") or "").strip()
        return Action(action="zoom", cell=cell, bbox=bbox, target=target, reason=reason)

    if act == "back":
        return Action(action="back", reason=reason)

    if act == "detect":
        phrase = str(data.get("phrase", "")).strip()
        if not phrase:
            raise ValueError("detect action requires non-empty 'phrase'")
        return Action(action="detect", phrase=phrase, reason=reason)

    if act == "answer":
        option = str(data.get("option", "")).strip().upper()
        if valid_options and option not in valid_options:
            raise ValueError(f"Invalid option '{option}'. Expected one of {sorted(valid_options)}")

        # Keep the confidence inside [0, 1] even if the model writes e.g. 1.2.
        confidence = float(data.get("confidence", 0.5))
        confidence = max(0.0, min(1.0, confidence))

        entities = []
        for entity in data.get("target_entities") or []:
            name = str(entity).strip()
            if name:
                entities.append(name)

        return Action(
            action="answer",
            option=option,
            confidence=confidence,
            target_entities=entities,
            reason=reason,
        )

    raise ValueError(f"Unknown action '{act}'")


@dataclass
class Usage:
    """VLM calls, tokens and cost summed over one question."""

    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0

    def add(self, response):
        self.calls += 1
        self.input_tokens += response.input_tokens
        self.output_tokens += response.output_tokens
        self.cost_usd += response.cost_usd


@dataclass
class FinalAnswer:
    """An answer the agent gave, with both confidence signals kept for analysis."""

    option: str
    confidence: float | None  # the value the stopping rule used
    verbal: float | None = None  # stated by the model in its JSON
    logprob: float | None = None  # probability of the option letter


def parse_step_reply(text, option_letters, answer_block, image_cfg):
    """Parse one step reply into (action, zoom box in current-view coords).

    Raises ValueError when the reply is not usable this step, so the caller can retry.
    """
    # Check the block before the option letter: a blocked answer often has no letter,
    # and "Invalid option" would tell the model to add one instead of to zoom.
    if answer_block:
        data = _first_action_object(text.strip())
        if str(data["action"]).strip().lower() == "answer":
            raise ValueError(f"answer not allowed this step: {answer_block}")

    action = parse_action(text, option_letters)

    if action.action != "zoom":
        return action, None

    if action.cell is None:
        # The model sometimes writes pixel coordinates; clamped to [0, 1] they collapse into a
        # sliver or a point, which the VLM server rejects, so ask again instead.
        width = action.bbox.x2 - action.bbox.x1
        height = action.bbox.y2 - action.bbox.y1
        if width < MIN_ZOOM_SIZE or height < MIN_ZOOM_SIZE:
            raise ValueError(
                f"zoom bbox {action.bbox.to_list()} is too small; give [x1,y1,x2,y2] as fractions "
                f"of Image 2 between 0 and 1, at least {MIN_ZOOM_SIZE} wide and tall"
            )
        return action, action.bbox

    # Converting here means a cell outside the grid (e.g. "D4") is retried like bad JSON.
    zoom_box = image_ops.cell_to_bbox(
        action.cell, grid_size=image_cfg.grid_size, overlap=image_cfg.cell_overlap
    )
    return action, zoom_box


def add_trace(state, action, args, reason, response, detections=None, verifier_note=""):
    """Log one step (for the JSONL output, error analysis and the demo)."""
    if detections is None:
        detections = []

    trace = StepTrace(
        step=state.step,
        region=state.current_region.to_list(),
        action=action,
        args=args,
        reason=reason,
        detections=detections,
        verifier_note=verifier_note,
        input_tokens=response.input_tokens,
        output_tokens=response.output_tokens,
        latency_s=response.latency_s,
        cached=response.cached,
    )
    state.traces.append(trace)


def apply_zoom(state, action, zoom_box):
    """Move the view into `zoom_box` (given relative to the current view)."""
    new_region = image_ops.sub_bbox_to_global(state.current_region, zoom_box)
    state.region_stack.append(new_region)
    state.visited_regions.append(new_region)

    if action.cell is not None:
        target = action.cell
    else:
        target = zoom_box.to_list()
    state.memory.append(f"Step {state.step}: zoomed to {target} ({action.reason})")


def window_around(box, size):
    """A window at least `size` wide and tall, centred on `box` and kept inside the image."""
    # Leave a little room around big boxes so the object is not cut at the edge.
    width = min(1.0, max(size, (box.x2 - box.x1) * 1.3))
    height = min(1.0, max(size, (box.y2 - box.y1) * 1.3))
    center_x = (box.x1 + box.x2) / 2
    center_y = (box.y1 + box.y2) / 2
    # Shift the window back inside the image instead of cutting it at the border.
    left = min(max(0.0, center_x - width / 2), 1.0 - width)
    top = min(max(0.0, center_y - height / 2), 1.0 - height)
    return BBox(left, top, left + width, top + height)


def apply_back(state, action):
    """Return to the previous view; the full image is never popped."""
    if len(state.region_stack) > 1:
        state.region_stack.pop()
    state.memory.append(f"Step {state.step}: backed out ({action.reason})")


def build_result(state, answer, stop_reason, usage, arm, elapsed):
    """Pack one question's outcome into the JSONL record."""
    sample = state.sample
    prediction = answer.option.upper()
    correct_answer = sample.answer.upper()

    visited = []
    for region in state.visited_regions:
        visited.append(region.to_list())

    target_box = None
    if sample.gt_bbox is not None:
        target_box = sample.gt_bbox.to_list()

    target_boxes = []
    for box in sample.gt_bboxes:
        target_boxes.append(box.to_list())

    steps = []
    for trace in state.traces:
        steps.append(asdict(trace))

    return RunResult(
        sample_id=sample.sample_id,
        dataset=sample.dataset,
        split=sample.split,
        category=sample.category,
        arm=arm,
        prediction=prediction,
        ground_truth=correct_answer,
        correct=(prediction == correct_answer),
        confidence=answer.confidence,
        stop_reason=stop_reason,
        vlm_calls=usage.calls,
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        wall_time_s=elapsed,
        cost_usd=usage.cost_usd,
        visited_regions=visited,
        gt_bbox=target_box,
        gt_bboxes=target_boxes,
        steps=steps,
        confidence_verbal=answer.verbal,
        confidence_logprob=answer.logprob,
    )


class VisualSearchAgent:
    """Implements Perceive -> Reason/Plan -> Act -> Check/Revise over high-res images."""

    def __init__(self, cfg, vlm, detector=None, verifier=None, render_views=None):
        self.cfg = cfg
        self.vlm = vlm
        self.detector = detector

        if verifier is None:
            verifier = EvidenceVerifier(cfg.agent, detector_threshold=cfg.detector.score_threshold)
        self.verifier = verifier

        # Tests pass a fake render_views so they don't need real image files.
        if render_views is None:
            render_views = self._default_render_views
        self._render_views = render_views

        # The current question's image, kept open between its steps.
        self._image_path = None
        self._full_image = None
        self._overview = None

    def _default_render_views(self, sample, region):
        """Return [overview with current-region box, gridded crop] URIs and the clean crop."""
        image_cfg = self.cfg.image

        # Open the image only once per question, not on every step.
        if self._image_path != sample.image_path:
            self._full_image = image_ops.open_image_rgb(sample.image_path)
            self._overview = image_ops.resize_max_side(self._full_image, image_cfg.overview_max_side)
            self._image_path = sample.image_path

        overview = image_ops.draw_region_box(self._overview, region)
        crop = image_ops.crop_region(self._full_image, region, max_side=image_cfg.crop_max_side)
        crop_with_grid = image_ops.draw_grid_overlay(crop, image_cfg.grid_size)

        images = [
            image_ops.encode_image_jpeg_b64(overview, image_cfg.jpeg_quality),
            image_ops.encode_image_jpeg_b64(crop_with_grid, image_cfg.jpeg_quality),
        ]
        return images, crop

    def _record_evidence(self, state, crop, note):
        """Save the current view as evidence; only the newest few keep their pixels."""
        evidence = EvidenceCrop(step=state.step, region=state.current_region, note=note, crop_image=crop)
        state.evidence_crops.append(evidence)

        # Keep only the most recent `max_pinned_crops` images in memory to bound RAM.
        limit = max(1, self.cfg.agent.max_pinned_crops)
        if len(state.evidence_crops) > limit:
            for old in state.evidence_crops[:-limit]:
                old.crop_image = None

    def _answer_block(self, state, has_zoomed, last_answer_rejected):
        """Why `answer` is disallowed this step, or None. The last step always allows it."""
        if state.steps_remaining <= 1:
            return None
        if last_answer_rejected:
            return "your previous answer was rejected; zoom, back or detect first"
        if self.cfg.agent.require_zoom_before_answer and not has_zoomed:
            return "you have not zoomed yet; zoom in on the target region first"
        return None

    def _ask_for_action(self, state, images, answer_block, usage, locate=False):
        """Ask the VLM for one action; on an invalid reply, retry with the error appended.

        With `locate`, ask only where the target is; the reply must be a zoom.
        """
        # Option keys are already upper-case letters, e.g. {"A", "B", "C", "D"}.
        option_letters = set(state.sample.options)
        if locate:
            first_prompt = build_locate_prompt(state, self.cfg.image.grid_size)
        else:
            first_prompt = build_step_prompt(state, self.cfg.image.grid_size, answer_block)
        prompt = first_prompt
        tries = 1 + self.cfg.agent.parse_retries

        for _ in range(tries):
            response = self.vlm.generate(prompt, images)
            usage.add(response)
            try:
                action, zoom_box = parse_step_reply(
                    response.text, option_letters, answer_block, self.cfg.image
                )
                if locate and action.action != "zoom":
                    raise ValueError("this step only chooses where to look; reply with a zoom action")
                return response, action, zoom_box
            except (ValueError, TypeError) as error:
                last_error = error
                # Tell the model what was wrong and ask again.
                prompt = (
                    first_prompt
                    + f"\n\nYour previous reply was invalid ({error}). "
                    + "Reply with ONLY one valid JSON action object."
                )

        # Every try failed, so this step is used up without an action.
        state.memory.append(f"Step {state.step}: invalid JSON ({last_error}); retry cleanly.")
        add_trace(state, "parse_error", {"error": str(last_error)}, response.text[:160], response)
        return response, None, None

    def _apply_detect(self, state, action, crop):
        """Run the detector on the current view and remember what it found."""
        phrase = action.phrase
        detections = []
        if self.detector is not None:
            detections = self.detector.detect(
                crop, phrase, score_threshold=self.cfg.detector.score_threshold
            )

        # Per phrase for the prompt, and on the current view for the verifier.
        key = phrase.strip().lower()
        if key not in state.detected_phrases:
            state.detected_phrases[key] = []
        state.detected_phrases[key].extend(detections)
        state.evidence_crops[-1].detections.extend(detections)

        if detections:
            summary = f"found {len(detections)} box(es), top={detections[0].score:.2f}"
        else:
            summary = "no detections"
        state.memory.append(f"Step {state.step}: detect('{phrase}') -> {summary}")
        return detections

    def _cell_size(self):
        """Width of one grid cell with its overlap, as a fraction of the image."""
        image_cfg = self.cfg.image
        return (1.0 / image_cfg.grid_size) * (1.0 + 2.0 * image_cfg.cell_overlap)

    def _place_first_zoom(self, action, zoom_box, crop):
        """Option D: move the first zoom onto the detector's best match for the named target.

        Keeps the model's cell when the option is off, there is no detector, no target was
        named, or nothing is found. Returns the zoom box and the detections to log.
        """
        if not self.cfg.agent.detector_locate or self.detector is None or not action.target:
            return zoom_box, []
        detections = self.detector.detect(
            crop, action.target, score_threshold=self.cfg.agent.detector_locate_min_score
        )
        if not detections:
            return zoom_box, []
        # Same size as one grid cell with its overlap, so only the position changes.
        return window_around(detections[0].bbox, self._cell_size()), [detections[0]]

    def _relook(self, state, target_entities):
        """After a rejected answer, move the view onto the objects the answer was about.

        The detector searches the whole image for each named object; the new view is a window
        around all the best boxes, so a question about two objects shows both. Returns False
        and keeps the view when the option is off, nothing is found, or nothing would change.
        """
        if not self.cfg.agent.relook_after_reject or self.detector is None or not target_entities:
            return False
        _, full_crop = self._render_views(state.sample, BBox.full())

        boxes = []
        for entity in target_entities:
            detections = self.detector.detect(
                full_crop, entity, score_threshold=self.cfg.agent.detector_locate_min_score
            )
            if detections:
                boxes.append(detections[0].bbox)
        if not boxes:
            return False

        # One box that covers every object found.
        left, top, right, bottom = 1.0, 1.0, 0.0, 0.0
        for box in boxes:
            left = min(left, box.x1)
            top = min(top, box.y1)
            right = max(right, box.x2)
            bottom = max(bottom, box.y2)
        window = window_around(BBox(left, top, right, bottom), self._cell_size())

        # Looking at the same place again would not help.
        if window.iou(state.current_region) > 0.9:
            return False

        state.region_stack.append(window)
        state.visited_regions.append(window)
        names = ", ".join(target_entities)
        state.memory.append(f"Step {state.step}: answer rejected; the detector moved the view onto {names}")

        # No VLM call was made here, so the log entry carries no tokens.
        found = []
        for box in boxes:
            found.append(box.to_list())
        add_trace(
            state,
            "relook",
            {"bbox": window.to_list(), "entities": target_entities, "boxes": found},
            "answer rejected; the detector moved the view onto the named objects",
            VLMResponse(text=""),
        )
        return True

    def _make_answer(self, state, action, response):
        """Turn an answer action into a FinalAnswer, choosing which confidence to use."""
        option_letters = set(state.sample.options)
        verbal = action.confidence
        logprob = option_probability(response.token_logprobs, action.option, option_letters)

        # Use the log-prob confidence only when the config asks for it and it exists.
        used = verbal
        if self.cfg.agent.confidence_source == "logprob" and logprob is not None:
            used = logprob

        return FinalAnswer(option=action.option, confidence=used, verbal=verbal, logprob=logprob)

    def _check_answer(self, state, action, response):
        """Let the verifier accept or reject an answer; log it either way."""
        answer = self._make_answer(state, action, response)
        decision = self.verifier.should_stop(
            state=state,
            confidence=answer.confidence,
            target_entities=action.target_entities,
            detector=self.detector,
        )

        args = {
            "option": action.option,
            "confidence": answer.confidence,
            "confidence_verbal": answer.verbal,
            "confidence_logprob": answer.logprob,
            "target_entities": action.target_entities,
        }
        found = []
        for detection in decision.auto_detections:
            found.append(detection.to_dict())
        add_trace(state, "answer", args, action.reason, response, found, decision.reason)

        if not decision.should_stop:
            state.memory.append(
                f"Step {state.step}: answer '{action.option}' rejected ({decision.reason}); "
                "zoom closer or detect the target before answering again."
            )
        return answer, decision

    def _force_answer(self, state, usage):
        """Budget used up without an answer: ask once more for an answer only."""
        images, _ = self._render_views(state.sample, state.current_region)
        prompt = build_forced_answer_prompt(state)
        response = self.vlm.generate(prompt, images)
        usage.add(response)

        option_letters = set(state.sample.options)
        try:
            action = parse_action(response.text, option_letters)
        except (ValueError, TypeError):
            # Unreadable reply: pick the first option (usually "A") with zero confidence.
            first_option = min(option_letters)
            return FinalAnswer(option=first_option, confidence=0.0)

        if action.action != "answer":
            # Valid JSON but not an answer (e.g. another zoom): take the first option.
            return FinalAnswer(option=min(option_letters), confidence=None)

        return self._make_answer(state, action, response)

    def run(self, sample, arm=None):
        """Answer one question within the step budget and return its result record."""
        start_time = time.perf_counter()
        state = AgentState(sample=sample, step_budget=self.cfg.agent.step_budget)
        usage = Usage()
        answer = None
        stop_reason = "budget_exhausted"
        has_zoomed = False
        last_answer_rejected = False

        while state.step < state.step_budget:
            state.step += 1
            images, crop = self._render_views(sample, state.current_region)
            # Save the view as evidence unless we are still looking at the same region.
            if not state.evidence_crops or state.evidence_crops[-1].region != state.current_region:
                self._record_evidence(state, crop, note=f"step {state.step} view")

            answer_block = self._answer_block(state, has_zoomed, last_answer_rejected)
            # Step 1 only asks where the target is (Zoom-Refine style); with K=1 it must answer instead.
            locate = self.cfg.agent.locate_first and state.step == 1 and state.step_budget > 1
            response, action, zoom_box = self._ask_for_action(
                state, images, answer_block, usage, locate
            )
            if action is None:
                continue

            # An accepted answer ends the loop, so on the next step an answer means a rejected one.
            last_answer_rejected = action.action == "answer"

            if action.action == "answer":
                answer, decision = self._check_answer(state, action, response)
                if decision.should_stop:
                    stop_reason = decision.reason
                    break
                # Rejected: show a new view, so the next answer is not about the same pixels.
                if state.step < state.step_budget:
                    moved = self._relook(state, action.target_entities)
                    if moved:
                        last_answer_rejected = False
                continue

            detections = []
            model_cell = action.cell
            if action.action == "zoom":
                has_zoomed = True
                if locate:
                    zoom_box, detections = self._place_first_zoom(action, zoom_box, crop)
                    if detections:
                        # Log the detector's window, not the model's cell (kept in the trace as model_cell).
                        action = Action(
                            action="zoom", bbox=zoom_box, target=action.target, reason=action.reason
                        )
                apply_zoom(state, action, zoom_box)
            elif action.action == "back":
                apply_back(state, action)
            else:
                detections = self._apply_detect(state, action, crop)

            bbox = None
            if action.bbox is not None:
                bbox = action.bbox.to_list()
            args = {
                "cell": action.cell,
                "bbox": bbox,
                "phrase": action.phrase,
                "target": action.target,
                "model_cell": model_cell,
            }
            found = []
            for detection in detections:
                found.append(detection.to_dict())
            add_trace(state, action.action, args, action.reason, response, found)

        if answer is None:
            answer = self._force_answer(state, usage)
            stop_reason = "forced_at_budget"

        if arm is None:
            arm = "agent_k" + str(self.cfg.agent.step_budget)
        elapsed = time.perf_counter() - start_time
        return build_result(state, answer, stop_reason, usage, arm, elapsed)
