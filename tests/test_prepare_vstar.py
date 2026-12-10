import io
import json

import pytest
from PIL import Image

from look_closer.data import load_jsonl_manifest, save_jsonl_manifest
from look_closer.eval import classify_error
from scripts import prepare_data


@pytest.mark.parametrize("raw_boxes, expected", [
    ([], []),
    ([[100, 50, 200, 100]], [[0.1, 0.1, 0.3, 0.3]]),
    (
        [[100, 50, 200, 100], [700, 300, 100, 100]],
        [[0.1, 0.1, 0.3, 0.3], [0.7, 0.6, 0.8, 0.8]]
    ),
])
def test_vstar_bbox_roundtrip(tmp_path, monkeypatch, raw_boxes, expected):
    """Preserve separate target boxes through preparation and manifest storage."""

    row = {
        "image": "direct_attributes/example.jpg",
        "question_id": "0",
        "text": "What colour?\n(A) red\n(B) blue",
        "label": "A",
        "category": "direct_attributes",
    }

    image = io.BytesIO()
    Image.new("RGB", (1000, 500)).save(image, format="JPEG")

    # Supply annotation data locally instead of downloading it.
    def fake_urlopen(url, timeout):
        assert url.endswith("direct_attributes/example.json")
        return io.BytesIO(json.dumps({"bbox": raw_boxes}).encode())

    monkeypatch.setattr(prepare_data, "urlopen", fake_urlopen)
    monkeypatch.setattr(prepare_data, "OUTPUT", tmp_path)

    sample = prepare_data.vstar_sample(row, image.getvalue())

    assert [b.to_list() for b in sample.gt_bboxes] == expected
    assert sample.gt_bbox == (
        sample.gt_bboxes[0] if len(expected) == 1 else None
    )

    path = tmp_path / "manifest.jsonl"
    save_jsonl_manifest([sample], path)
    assert load_jsonl_manifest(path) == [sample]


@pytest.mark.parametrize("crops, expected", [
    ([], "stopping"),
    ([[0.0, 0.0, 0.4, 0.4]], "search"),
    (
        [[0.0, 0.0, 0.4, 0.4], [0.6, 0.5, 0.9, 0.9]],
        "perception"
    ),
])
def test_multi_target_error_classification(crops, expected):
    """Require coverage of every target, even across separate crops."""

    record = {
        "correct": False,
        "gt_bbox": None,
        "gt_bboxes": [
            [0.1, 0.1, 0.3, 0.3],
            [0.7, 0.6, 0.8, 0.8]
        ],
        "visited_regions": [[0.0, 0.0, 1.0, 1.0]] + crops,
        "stop_reason": "verified_confidence_and_detector",
        "steps": [],
    }

    assert classify_error(record) == expected
    