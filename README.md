# Look Closer: Budget-Aware Agentic Visual Search in High-Resolution Images

AID 401 · Agentic Systems for Computer Vision · Team of 2: **Furkan** & **Efe**

A budget-aware visual search agent that actively chooses where to zoom in high-resolution images (V\* Bench, HR-Bench 4K/8K), verifies findings with a local open-vocabulary detector (`OWLv2` / `Grounding DINO`), and stops once accumulated evidence is sufficient or the step budget $K$ runs out.

See the full Week 1 proposal in [`Look Closer Budget-Aware Agentic Visual Search in High-Resolution Images.md`](Look%20Closer%20Budget-Aware%20Agentic%20Visual%20Search%20in%20High-Resolution%20Images.md) and module contracts in [`docs/INTERFACES.md`](docs/INTERFACES.md).

## Repository Layout

```text
├── configs/
│   ├── default.yaml           # Kaggle T4 x2 (vLLM) + local detector
│   └── api_fallback.yaml      # Hosted OpenAI-compatible API ($5-$10 cap)
├── docs/
│   └── INTERFACES.md          # Data & detector contracts + Kaggle workflow
├── src/look_closer/
│   ├── types.py               # Shared dataclasses (Sample, BBox, Action, AgentState, RunResult)
│   ├── config.py              # YAML loader + env-var secret resolution
│   ├── cache.py               # SHA-256 disk cache for deterministic reruns
│   ├── image_ops.py           # Local pre-downscaling, 3x3 grid overlay, 15% overlap cropping
│   ├── vlm_client.py          # OpenAI-compatible VLM client + spend cap
│   ├── agent.py               # [Furkan] Perceive -> Reason -> Act -> Check/Revise loop
│   ├── detector.py            # [Efe] OWLv2 / Grounding DINO wrapper (+ StubDetector)
│   ├── verifier.py            # [Efe] Accumulated-evidence stopping rule
│   ├── data.py                # [Efe] V* Bench & HR-Bench loaders + dev/test split
│   └── eval.py                # [Efe] Accuracy, cost/Pareto metrics, 4-category error analysis
├── scripts/
│   ├── run_baseline.py        # Single-pass & 2x2 fixed-tiling controls -> JSONL
│   ├── run_agent.py           # Agent runner (K sweep & ablations) -> JSONL
│   └── evaluate.py            # Score JSONL logs & print tables
├── app/
│   └── demo.py                # [Efe] Gradio live zoom-path visualizer (localhost)
└── tests/                     # Unit tests (runnable offline with stdlib unittest or pytest)
```

## Quick Start (Local Development with `uv`)

```bash
uv sync --all-extras
cp .env.example .env
# Edit .env with your VLM_API_KEY (or keep EMPTY for local/Kaggle vLLM)
```

*(For core-only install without PyTorch/Gradio yet, run `uv sync --extra dev`.)*

### Kaggle Setup (`T4 x2`, $0)

```bash
pip install -e ".[vision]"
pip install vllm
```

See [`docs/INTERFACES.md`](docs/INTERFACES.md) for the full `vLLM` `fp16` launch command and session checkpointing steps.

Run the offline unit tests (requires no GPU or API key):

```bash
uv run pytest
# or without uv/pytest:
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

## Running Experiments

```bash
# 1. Single-pass baseline (same 1024 px local downscale cap as agent)
uv run python scripts/run_baseline.py --config configs/default.yaml --mode single_pass --split test

# 2. Fixed-tiling control (2x2 quadrants, no search decisions)
uv run python scripts/run_baseline.py --config configs/default.yaml --mode fixed_tiling --split test

# 3. Budget-aware agent (override K or ablations via CLI flags)
uv run python scripts/run_agent.py --config configs/default.yaml --split test --step-budget 4

# 4. Evaluate JSONL results
uv run python scripts/evaluate.py --results outputs/agent_k4.jsonl
```

To switch from Kaggle `vLLM` to the hosted API fallback, pass `--config configs/api_fallback.yaml`.

## Reproducing the Report (Notebook)

[`notebooks/look_closer.ipynb`](notebooks/look_closer.ipynb) runs top to bottom on Kaggle (GPU T4 x2, internet on): it installs this repository, downloads the benchmarks, runs the baselines, the agent and the ablations on the same test questions, and computes all tables, figures and the API cost estimate. Set `MODE` in its first code cell:

- `replay` (default): runs the real code on all 1,377 test questions with VLM replies from our saved response cache (release `final`), and checks the results against the published ones.
- `live_sample`: starts vLLM and runs every method live on a stratified sample of 100 test questions.
- `live_full`: live on the full test set; resumes across Kaggle sessions from the saved artifacts.

## Team Ownership

- **Furkan (Track A):** `agent.py`, `vlm_client.py`, `cache.py`, `image_ops.py`, `config.py`, Kaggle runner setup, repo & README.
- **Efe (Track B):** `detector.py`, `verifier.py`, `data.py`, `eval.py`, `scripts/run_baseline.py`, `scripts/evaluate.py`, `app/demo.py`.
- **Shared:** Manual error audit on HR-Bench, 6–8 page report, Week 6 presentation, and individual contribution statements.
