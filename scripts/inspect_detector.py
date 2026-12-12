import argparse
import sys
from pathlib import Path
from PIL import ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from look_closer.data import load_jsonl_manifest
from look_closer.detector import OWLv2Detector
from look_closer.image_ops import open_image_rgb, sub_bbox_to_global
from look_closer.types import BBox


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--sample-id", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--crop", nargs=4, type=float)
    parser.add_argument("--threshold", type=float, default=0.05)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    samples = load_jsonl_manifest(args.manifest)
    sample = next(s for s in samples if s.sample_id == args.sample_id)

    image = open_image_rgb(sample.image_path)

    region = BBox.from_list(args.crop) if args.crop else BBox.full()
    x1, y1, x2, y2 = region.to_pixels(*image.size)
    crop = image.crop((x1, y1, x2, y2))

    detector = OWLv2Detector(device=args.device)
    detections = detector.detect(
        crop, args.target, score_threshold=args.threshold
    )

    draw = ImageDraw.Draw(crop)

    targets = sample.gt_bboxes or (
        [sample.gt_bbox] if sample.gt_bbox else []
    )

    # Convert ground truth boxes to crop pixel coordinates.
    for gt in targets:
        if region.intersection_over_target(gt) == 0:
            continue

        gx1, gy1, gx2, gy2 = gt.to_pixels(*image.size)

        draw.rectangle(
            (gx1-x1, gy1-y1, gx2-x1, gy2-y1),
            outline="lime", width=3
        )

    if detections:
        best = max(detections, key=lambda d: d.score)

        draw.rectangle(
            best.bbox.to_pixels(*crop.size),
            outline="red", width=3
        )

        global_box = sub_bbox_to_global(region, best.bbox)

        print("Score:", best.score)

        for i, gt in enumerate(targets):
            print(f"Target {i + 1} IoU: {global_box.iou(gt):.4f}")
    else:
        print("No detection")

    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    crop.save(path)

    print(f"Saved: {path}")


if __name__ == "__main__":
    main()