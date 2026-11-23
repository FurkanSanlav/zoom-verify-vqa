"""Unit tests for grid cell mapping, 15% overlap padding, clamping, and resizing math."""

from __future__ import annotations

import unittest

from look_closer.image_ops import (
    cell_to_bbox,
    compute_resized_size,
    quadrant_bboxes,
    sub_bbox_to_global,
)
from look_closer.types import BBox


class TestImageOps(unittest.TestCase):
    def test_resize_caps_longest_side_preserving_aspect(self) -> None:
        self.assertEqual(compute_resized_size(4000, 2000, 1024), (1024, 512))
        self.assertEqual(compute_resized_size(800, 600, 1024), (800, 600))
        self.assertEqual(compute_resized_size(1500, 3000, 512), (256, 512))

    def test_center_cell_has_overlap_padding(self) -> None:
        b2 = cell_to_bbox("B2", grid_size=3, overlap=0.15)
        step = 1.0 / 3.0
        pad = step * 0.15
        self.assertAlmostEqual(b2.x1, step - pad, places=4)
        self.assertAlmostEqual(b2.x2, 2 * step + pad, places=4)
        self.assertAlmostEqual(b2.y1, step - pad, places=4)
        self.assertAlmostEqual(b2.y2, 2 * step + pad, places=4)

    def test_corner_cell_clamps_to_image_bounds(self) -> None:
        a1 = cell_to_bbox("A1", grid_size=3, overlap=0.15)
        self.assertEqual(a1.x1, 0.0)
        self.assertEqual(a1.y1, 0.0)
        self.assertGreater(a1.x2, 1.0 / 3.0)

        c3 = cell_to_bbox("C3", grid_size=3, overlap=0.15)
        self.assertEqual(c3.x2, 1.0)
        self.assertEqual(c3.y2, 1.0)

    def test_recursive_sub_bbox_maps_to_global(self) -> None:
        parent = BBox(0.5, 0.5, 1.0, 1.0)
        child = BBox(0.0, 0.0, 0.5, 0.5)
        global_box = sub_bbox_to_global(parent, child)
        self.assertEqual(global_box, BBox(0.5, 0.5, 0.75, 0.75))

    def test_quadrant_bboxes_returns_four_boxes(self) -> None:
        quads = quadrant_bboxes(overlap=0.05)
        self.assertEqual(len(quads), 4)
        for q in quads:
            self.assertGreater(q.area(), 0.25)

    def test_invalid_cell_raises(self) -> None:
        with self.assertRaises(ValueError):
            cell_to_bbox("D4", grid_size=3)


if __name__ == "__main__":
    unittest.main()
