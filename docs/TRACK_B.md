# Track B — Detector, Verification & Demo

This update builds on the agent and confidence mechanisms merged in PR #4.

## Changes

| File | Changes |
| --- | --- |
| `app/demo.py` | Interactive search strategy selection, zoom path and detector overlays, crop gallery, answer/cost summary and JSON trace. |
| `scripts/inspect_detector.py` | Inspect OWLv2 predictions for an individual sample or crop; visualize GT and predicted boxes, confidence and IoU. |
| `scripts/evaluate_detector.py` | Compare OWLv2 at 512 px, 1024 px and original input resolution; report mean IoU and hit rate (IoU >= 0.5), export CSV. |
| `scripts/run_baseline.py` | Add `oracle_crop`: overview plus a crop enclosing the GT boxes, for annotated samples only. |
| `scripts/evaluate.py` | Validate matching sample sets before plotting, generate accuracy–token Pareto plots, and support `--gt-only`. Oracle is plotted but excluded from the frontier. |
| `src/look_closer/eval.py` | Classify search, perception, stopping and verifier failures using GT coverage and intermediate answer traces. Ambiguous cases require manual audit. |
| `src/look_closer/verifier.py` | Require nonempty target entities and enforce the detector score threshold on both stored and new evidence. Reject when the required detector is unavailable. |
| `scripts/kaggle_run.sh` | Add the `diagnostics` stage for the oracle crop baseline. |

## Usage

Run from the repository root with the project environment active.

```bash
uv pip install -e ".[vision,demo]"
python app/demo.py --config configs/default.yaml
```

The demo supports detector-guided localization with verification, VLM-guided localization with verification, and pure VLM (no detector). Live inference requires a configured, running VLM endpoint. Public sharing (`--share`) requires `DEMO_PASSWORD`.

```bash
python scripts/inspect_detector.py --manifest data/manifest.jsonl --sample-id vstar_2 --target "dove poster" --output outputs/inspection.png
python scripts/evaluate_detector.py --manifest data/manifest.jsonl --targets targets.json --output outputs/detector_eval.csv
```

Use your actual manifest path. `targets.json` maps sample IDs to target phrases (one phrase per GT box, in annotation order), e.g. `{"vstar_2": ["dove poster"]}`. Optional `--crop x1 y1 x2 y2` in the inspection script uses normalized coordinates.

```bash
python scripts/run_baseline.py --mode oracle_crop --split dev
python scripts/evaluate.py --results outputs/single_pass_dev.jsonl outputs/agent_k4_dev.jsonl --split dev --plot
python scripts/evaluate.py --results outputs/single_pass_dev.jsonl outputs/oracle_crop_dev.jsonl --split dev --plot --gt-only
```

Use the same configuration and sample set for all compared runs. Add `--config` or `--limit` as needed. On Kaggle/Linux, run `STAGES="diagnostics" SPLIT=dev bash scripts/kaggle_run.sh` for the oracle baseline. Use the existing ablations stage for detector ablations.

## Validation / limitations

Evaluation and verifier tests were updated. The demo UI has been opened locally; live inference in the final UI is not yet validated. The 15-question pilot is diagnostic only: verifier changes between runs and caching limit comparisons. A controlled larger benchmark on the shared dev split is pending. Raw results, plots and model weights remain outside Git.
