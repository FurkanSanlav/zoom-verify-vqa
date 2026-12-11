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

### Step Budget K vs. Cost (`Furkan <-> Efe`)
- **K (`agent.step_budget`) is the decision budget:** the number of steps the agent may take. Each step ends
  in one action (`zoom` / `back` / `detect` / `answer`). The step-1 locate question (`locate_first`) counts
  as a step, and so does a step lost to an invalid reply (`parse_error`). This is what the K sweep varies (K = 1, 2, 4, 8).
- **Cost is what a run actually spends**, logged per question in the results JSONL: `vlm_calls`,
  `input_tokens`, `output_tokens` (and `cost_usd` for hosted APIs). It includes retries of invalid replies and
  the forced answer when the budget runs out, so it can exceed K: at most `K × (1 + parse_retries) + 1` calls
  (9 for K = 4 with the default `parse_retries: 1`).
- **Accuracy-vs-cost plots use tokens** (`mean_input_tokens`), not K, so every extra call is counted.

## 2. Running Batch Sweeps on Kaggle (`T4 x2`, $0)

`scripts/kaggle_run.sh` does everything in one call: installs vLLM + the project, prepares the full
manifest if missing, starts vLLM (`fp16`, tensor-parallel over both T4s, up to 5 images per prompt),
runs the requested stages, scores each output, and packs `cache/`, `outputs/` and `logs/` into
`/kaggle/working/look_closer_artifacts.tar.gz` after **every** run, so a 12-hour timeout loses at most one run.

**One-time setup:** notebook settings → *Accelerator: GPU T4 x2*, *Internet: On*; Add-ons → Secrets →
add `GITHUB_TOKEN` (a fine-grained token with read access to this repo only).

**Notebook cell** (the repo is cloned outside `/kaggle/working` so the token and data are not saved in the output):

```python
from kaggle_secrets import UserSecretsClient
import os, subprocess
tok = UserSecretsClient().get_secret("GITHUB_TOKEN")
subprocess.run(["git", "clone", "-q", "-b", "main",
                f"https://x-access-token:{tok}@github.com/FurkanSanlav/zoom-verify-vqa.git", "/tmp/zvv"], check=True)
subprocess.run(["git", "-C", "/tmp/zvv", "remote", "set-url", "origin",
                "https://github.com/FurkanSanlav/zoom-verify-vqa.git"], check=True)
```

```bash
!STAGES=smoke SPLIT=dev bash /tmp/zvv/scripts/kaggle_run.sh
```

| Variable | Default | Meaning |
| --- | --- | --- |
| `STAGES` | `smoke` | any of `smoke baseline agent ablations`, or `all` |
| `SPLIT` | `dev` | `dev` for tuning, `test` only for final numbers |
| `LIMIT` | all (smoke: 10) | max samples per run |
| `KS` | `1 2 4 8` | step budgets for the `agent` stage |
| `GPU_UTIL` | `0.80` | vLLM memory share; the rest is left for OWLv2 |
| `VLLM_SPEC` | auto | `vllm` if the driver supports CUDA 13, else `vllm==0.32.0` |
| `VLLM_EXTRA` | empty | extra `vllm serve` args, e.g. `--attention-backend ...` |
| `RESTORE_FROM` | auto | earlier `look_closer_artifacts.tar.gz`; found automatically under `/kaggle/input` |
| `SKIP_INSTALL` | `0` | `1` when re-running in the same session |

**Resuming:** *Save Version* the notebook, then add its output as an input to the next session. The script
restores the VLM response cache from it, so finished runs replay from cache at no GPU cost.
vLLM's own log is in `logs/vllm.log` inside the tarball.

## 3. Switching to Hosted API Fallback

No code changes are needed—simply set `VLM_API_KEY` in `.env` and pass `--config configs/api_fallback.yaml`.
