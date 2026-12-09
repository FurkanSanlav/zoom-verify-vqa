import importlib.util
import io
from pathlib import Path

import pytest
from PIL import Image

_spec = importlib.util.spec_from_file_location(
    "prepare_data", Path(__file__).parents[1] / "scripts" / "prepare_data.py"
)
prepare_data = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(prepare_data)


def _jpeg(width, height):
    buf = io.BytesIO()
    Image.new("RGB", (width, height)).save(buf, format="JPEG")
    return buf.getvalue()


def test_single_box_normalized():
    box = prepare_data.vstar_gt_bbox({"bbox": [[100, 50, 200, 100]]}, _jpeg(1000, 500))
    assert box.to_list() == pytest.approx([0.1, 0.1, 0.3, 0.3])


def test_multiple_boxes_union():
    ann = {"bbox": [[100, 100, 100, 100], [700, 300, 100, 100]]}
    box = prepare_data.vstar_gt_bbox(ann, _jpeg(1000, 1000))
    assert box.to_list() == pytest.approx([0.1, 0.1, 0.8, 0.4])


def test_missing_boxes():
    assert prepare_data.vstar_gt_bbox({"bbox": []}, _jpeg(10, 10)) is None


def test_sample_carries_gt_bbox(tmp_path, monkeypatch):
    monkeypatch.setattr(prepare_data, "OUTPUT", tmp_path)
    row = {
        "text": "What colour?\n(A) red\n(B) blue",
        "label": "A",
        "question_id": "7",
        "category": "direct_attributes",
    }
    sample = prepare_data.vstar_sample(row, _jpeg(200, 100), {"bbox": [[20, 10, 40, 20]]})
    assert sample.gt_bbox.to_list() == pytest.approx([0.1, 0.1, 0.3, 0.3])
