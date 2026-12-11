"""Unit tests for grid cell mapping, 15% overlap padding, clamping, and resizing math."""

import pytest

from look_closer.image_ops import (
    cell_to_bbox,
    compute_resized_size,
    quadrant_bboxes,
    sub_bbox_to_global,
)
from look_closer.types import BBox


def test_resize_caps_longest_side_preserving_aspect():
    """The longest side is capped and the aspect ratio is kept; small images are unchanged."""
    assert compute_resized_size(4000, 2000, 1024) == (1024, 512)
    assert compute_resized_size(800, 600, 1024) == (800, 600)
    assert compute_resized_size(1500, 3000, 512) == (256, 512)


def test_center_cell_has_overlap_padding():
    """B2 reaches 15% of a cell width past each of its grid lines."""
    b2 = cell_to_bbox("B2", grid_size=3, overlap=0.15)
    cell_size = 1.0 / 3.0
    pad = cell_size * 0.15
    assert b2.x1 == pytest.approx(cell_size - pad, abs=1e-4)
    assert b2.x2 == pytest.approx(2 * cell_size + pad, abs=1e-4)
    assert b2.y1 == pytest.approx(cell_size - pad, abs=1e-4)
    assert b2.y2 == pytest.approx(2 * cell_size + pad, abs=1e-4)


def test_corner_cell_clamps_to_image_bounds():
    """Padding on corner cells stops at the image border."""
    a1 = cell_to_bbox("A1", grid_size=3, overlap=0.15)
    assert a1.x1 == 0.0
    assert a1.y1 == 0.0
    assert a1.x2 > 1.0 / 3.0

    c3 = cell_to_bbox("C3", grid_size=3, overlap=0.15)
    assert c3.x2 == 1.0
    assert c3.y2 == 1.0


def test_recursive_sub_bbox_maps_to_global():
    """The top-left quarter of the bottom-right quarter is mapped back to image coordinates."""
    parent = BBox(0.5, 0.5, 1.0, 1.0)
    child = BBox(0.0, 0.0, 0.5, 0.5)
    assert sub_bbox_to_global(parent, child) == BBox(0.5, 0.5, 0.75, 0.75)


def test_quadrant_bboxes_returns_four_boxes():
    """Fixed tiling gives four quadrants, each a bit larger than a quarter because of overlap."""
    quadrants = quadrant_bboxes(overlap=0.05)
    assert len(quadrants) == 4
    for quadrant in quadrants:
        assert quadrant.area() > 0.25


def test_invalid_cell_raises():
    """A cell outside the 3x3 grid is an error."""
    with pytest.raises(ValueError):
        cell_to_bbox("D4", grid_size=3)
