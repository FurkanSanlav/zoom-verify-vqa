# Team Interfaces & Workflow Guide (Furkan & Efe)

This document pins the two contracts between **Track A (Furkan)** and **Track B (Efe)** so both tracks can be built and tested in parallel from Week 1 without merge conflicts.

## 1. Shared Data Contracts (`src/look_closer/types.py`)

### Dataset Sample (`Efe -> Furkan`)
`load_dataset_split(...)` returns a `list[Sample]`:
- `sample_id: str` — unique ID (e.g. `vstar_0001`, `hr4k_0123`)
- `dataset: str` — `"vstar_bench" | "hr_bench_4k" | "hr_bench_8k"`
- `split: str` — `"dev" | "test"` (stratified; never tune prompts/τ on `"test"`)
- `image_path: str` — local path to the original native-resolution image
- `question: str` — question text
- `options: dict[str, str]` — e.g. `{"A": "red", "B": "blue", "C": "green", "D": "yellow"}`
- `answer: str` — ground-truth option key (`"A"`, `"B"`, `"C"`, or `"D"`)
- `category: str` — e.g. `"attribute"`, `"spatial"`, `"FSP"`, `"FCP"`
- `gt_bbox: BBox | None` — normalized `[x1, y1, x2, y2]` in `[0, 1]` when available (V\* Bench), else `None`

### Detector Interface (`Efe -> Furkan`)
Every detector implements `BaseDetector.detect(image, phrase, score_threshold) -> list[Detection]`:
- `image`: PIL `Image` of the **current crop**
- `phrase`: target text query (e.g., `"red cup"`)
- Returns `list[Detection]`, each with:
  - `label: str`
  - `score: float` in `[0, 1]`
  - `bbox: BBox` normalized `[x1, y1, x2, y2]` **relative to the input crop**

### Verifier Interface (`Efe -> Furkan`)
`EvidenceVerifier.should_stop(state, proposed_option, confidence, detector)` returns `(should_stop: bool, reason: str)`:
- Checks confidence ≥ `confidence_threshold` (if enabled)
- Checks detector confirmation across **accumulated evidence crops** in `state.evidence_crops` (not only the latest crop), running `detector.detect(...)` automatically if `answer()` was proposed before `detect()`.

## 2. Running Batch Sweeps on Kaggle (`T4 x2`, $0)

1. Enable **Accelerator: GPU T4 x2** and **Internet: On** on a phone-verified Kaggle account (~30 hrs/week each → ~60 hrs/week total).
2. Clone this repo and install dependencies directly from `pyproject.toml` (Kaggle already provides CUDA `torch`, so `pip` won't reinstall it if it satisfies `>=2.2.0`):
   ```bash
   pip install -e ".[vision]"
   pip install vllm
   ```
3. Launch `vLLM` locally inside the Kaggle session in **`float16`** (T4 does not support native `bfloat16`):
   ```bash
   python -m vllm.entrypoints.openai.api_server \
     --model Qwen/Qwen2.5-VL-7B-Instruct \
     --dtype float16 \
     --tensor-parallel-size 2 \
     --host 127.0.0.1 \
     --port 8000 \
     --max-model-len 8192
   ```
4. Run `scripts/run_baseline.py` or `scripts/run_agent.py` against `configs/default.yaml`.
5. Save `cache/` and `outputs/*.jsonl` as a Kaggle Dataset version (or commit output) before the 12-hour session limit so progress is never lost.

## 3. Switching to Hosted API Fallback

No code changes are needed—simply set `VLM_API_KEY` in `.env` and pass `--config configs/api_fallback.yaml`.
