import argparse
import csv
import json
import sys
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from look_closer.data import load_jsonl_manifest
from look_closer.detector import OWLv2Detector
from look_closer.image_ops import open_image_rgb, resize_max_side


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--targets", required=True)
    parser.add_argument("--threshold", type=float, default=0.05)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    samples = {
        s.sample_id: s
        for s in load_jsonl_manifest(args.manifest)
    }

    targets = json.loads(Path(args.targets).read_text(encoding="utf-8"))

    detector = OWLv2Detector(device=args.device)
    resolutions = [512, 1024, "original"]
    results = []

    for sample_id, phrases in targets.items():
        sample = samples[sample_id]
        image = open_image_rgb(sample.image_path)

        boxes = sample.gt_bboxes or (
            [sample.gt_bbox] if sample.gt_bbox else []
        )

        if isinstance(phrases, str):
            phrases = [phrases]

        if not boxes or len(phrases) != len(boxes):
            raise ValueError(f"Target annotation mismatch: {sample_id}")

        for resolution in resolutions:
            view = (
                image if resolution == "original"
                else resize_max_side(image, resolution)
            )

            for index, (phrase, gt) in enumerate(zip(phrases, boxes)):
                detections = detector.detect(
                    view, phrase, score_threshold=args.threshold
                )

                best = max(
                    detections, key=lambda d: d.score, default=None
                )

                iou = best.bbox.iou(gt) if best else 0.0
                score = best.score if best else 0.0

                results.append({
                    "sample_id": sample_id,
                    "target_index": index,
                    "target": phrase,
                    "resolution": resolution,
                    "detected": best is not None,
                    "score": score,
                    "iou": iou,
                })

                print(
                    f"{sample_id} | {resolution} | "
                    f"{phrase} | Score: {score:.4f} | IoU: {iou:.4f}"
                )

    if not results:
        raise ValueError("No targets evaluated")

    print("\nSummary")

    for resolution in resolutions:
        ious = [
            r["iou"] for r in results
            if r["resolution"] == resolution
        ]

        print(
            f"{resolution}: "
            f"Mean IoU={mean(ious):.4f}, "
            f"Hit rate={mean(i >= 0.5 for i in ious):.2%}"
        )

    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)

    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
