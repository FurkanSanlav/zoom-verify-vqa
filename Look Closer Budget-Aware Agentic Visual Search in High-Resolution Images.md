# Look Closer: Budget-Aware Agentic Visual Search in High-Resolution Images

AID 401 · Agentic Systems for Computer Vision · Week 1 proposal · Nov 23, 2026 · Team of 2: @furkan, Efe

## 1. Problem

VLMs shrink high-resolution images to a fixed input size, so small objects, fine text, and subtle attributes disappear before the model ever reasons about them. A single-pass VLM cannot recover lost detail. A person scans the scene, zooms where the target is likely to be, backs out if it is absent, and stops once confident. We build a budget-aware visual search agent that **chooses where to look next based on what it has seen**, verifies findings with a separate open-vocabulary detector, and stops when gathered evidence is sufficient or the step budget runs out.

## 2. Data

- **V\* Bench:** 191 high-resolution natural images (avg. ~2246×1582), multiple-choice attribute and spatial-relation questions, with ground-truth target bounding boxes.
- **HR-Bench 4K / 8K:** 200 images per resolution at 4K and 8K, multiple-choice fine-grained single-instance (FSP) and cross-instance (FCP) perception questions (exact question counts verified in Week 1; targeting ~1,000 total questions across all three sets, using all 191 V\* Bench questions plus stratified 4K/8K splits if needed).
- **Dev / test split:** Reserve a small stratified **dev split (50–100 questions)** to tune prompts, confidence threshold τ, and detector thresholds; keep all remaining questions strictly untouched as the held-out **test set** to prevent leakage.
- **Licence and privacy:** Public academic Hugging Face benchmarks used under their stated research licences; no private or user-collected data is used.

## 3. System design

**Perceive → Reason/plan → Act → Check/revise**, implemented as a clean Python package with explicit state (image, question, visited regions, **pinned evidence crops**, detector confirmations, and **`steps_remaining`**).

At each step, the VLM receives the downscaled full image with a labelled 3×3 grid (512 px overview), the current native-resolution crop (capped at 1024 px), short text memory, and **`steps_remaining`**, returning one structured JSON action:

- `zoom(cell or bbox)`: crop the original image at native resolution with **15% cell overlap/padding** to prevent slicing targets on grid boundaries (recursive).
- `back()`: return to the parent view while preserving pinned evidence crops for multi-object and spatial reasoning.
- `detect(phrase)`: local open-vocabulary detector (`OWLv2` / `Grounding DINO`) locates candidate target objects in the current crop for search guidance and verification.
- `answer(option, confidence)`

**Verification-based stopping rule.** Stop when `answer` is proposed with confidence ≥ τ **and** the detector has confirmed the referenced target entity/entities across the **accumulated evidence crops** (not only the single current crop, so spatial and cross-instance questions work cleanly). If `answer` is called before `detect`, verification runs automatically on the evidence crops. Hard stop at budget K, forcing a final answer from all gathered evidence.

**Model and backend portability.** One mid-tier open-weight VLM (**`Qwen2.5-VL-7B`** or **`Qwen3-VL-8B`**) for all arms, accessed through a single OpenAI-compatible client configured in YAML. Images are always resized locally in Python to the same pixel cap before calling the VLM so single-pass and agent arms are strictly fair.

## 4. Baseline and evaluation

- **Baseline:** Same VLM, single pass, full image locally downscaled to the same 1024 px cap.
- **Primary metric:** Multiple-choice accuracy on the held-out V\* Bench, HR-Bench 4K, and HR-Bench 8K test splits.
- **Cost metrics:** VLM calls, image tokens, wall-clock time per question, and an **accuracy-vs-cost Pareto curve**.
- **Ablations** (on the full test set or a stratified ~400-question subset): (1) **fixed-tiling control** (call/token-matched 2×2 quadrants without search decisions) to show gains come from choosing, not more pixels; (2) agent without the detector verifier; (3) agent without confidence-based early stopping; (4) step-budget sweep K = 1, 2, 4, 8 with `steps_remaining` in state.
- **Error analysis:** Classify failures into **search** (target region never visited), **perception** (visited but misread), **stopping** (answered too early/late), and **verifier/tool** (detector miss or false positive), using ground-truth boxes on V\* Bench and a manual audit of 50–100 sampled failures on HR-Bench.

## 5. Compute, budget, and reproducibility

- **\$0–\$10 hybrid compute plan:** Heavy batch runs on **Kaggle `T4 x2`** (2×16 GB VRAM, `fp16` via `vLLM`; ~60 free GPU hrs/week across 2 accounts) and local detector/UI development on a **local GPU**. An OpenAI-compatible hosted API for the same Qwen-VL model (hard-capped at \$5–\$10 total) serves as a 2-line config fallback for fast prototyping and the Week 6 live demo.
- **Reproducibility:** Every VLM response is cached on disk by `(image_hash, prompt_hash)` and checkpointed across Kaggle sessions. Temperature 0, fixed seeds, YAML configs, per-question JSONL logs, and a code-enforced spend cap.

## 6. Team roles and timeline

- **@furkan:** Agent loop (`zoom` with overlap, `back`, pinned evidence state, budget-aware prompting), OpenAI-compatible VLM client (`vLLM`/API), disk cache, YAML/JSONL logging, repo packaging & README.
- **Efe:** Detector tool (`OWLv2`/`Grounding DINO`) & accumulated-evidence verifier, dataset loaders + dev/test split, baseline/fixed-tiling/ablation scripts, error analysis, and live Gradio demo.
- **Shared:** Error audit, 6–8 page report, presentation, and individual contribution statements.

| Week | Milestone |
| --- | --- |
| 1 | Team setup & 1-page proposal; datasets downloaded + dev/test split; VLM client & local detector working on 10 dev examples |
| 2 | Single-pass baseline on all three sets; disk response cache, JSONL logging, and Kaggle runner script |
| 3 | Agent loop (`zoom` with overlap, `back`, `answer`, `steps_remaining`); JSON schema parsing and retries |
| 4 | Detector integration, accumulated-evidence stopping rule, step budget K, dev-set threshold tuning |
| 5 | Fixed-tiling control, ablations, K-curve Pareto plots, and 4-category error analysis on held-out test set |
| 6 | Deliverables: clean code repo with README, 6–8 page report, live Gradio demo (zoom path + detector boxes), presentation, and individual contribution statements |

## 7. Risks and mitigations

- **Bad coordinates or boundary slicing:** Use a 3×3 grid with 15% overlap by default; bounding boxes are optional and clamped.
- **Overconfident self-reports:** Gate stopping on detector confirmation across evidence crops (and optionally use option `logprobs` when running locally on `vLLM`).
- **Multi-object / spatial / text questions failing verification:** Check accumulated evidence crops rather than only the current crop, with clean forced-answer fallback at step K.
- **Quota, timeout, or live-demo failures:** Checkpoint JSONL caches across 12-hour Kaggle runs; keep a \$5–\$10 API fallback in `config.yaml` and pre-cached demo cases in Gradio.
- **Strong base model leaving little gap:** Use a mid-tier 7B/8B VLM with identical local pre-downscaling for both arms, and differentiate clearly from GUI-localization zoom projects via natural-image VQA, backtracking, detector verification, and cost–accuracy analysis.
