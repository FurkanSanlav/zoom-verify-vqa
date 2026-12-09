"""Image pre-downscaling, labelled 3x3 grid overlay, and overlapping native cropping."""

from __future__ import annotations

import base64
import io
import re
from typing import Any

from look_closer.types import BBox

_CELL_PATTERN = re.compile(r"^\s*([A-Za-z])(\d+)\s*$")


def compute_resized_size(width: int, height: int, max_side: int) -> tuple[int, int]:
    """Compute aspect-preserving dimensions capped at `max_side` on the longest edge."""
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image dimensions: {width}x{height}")
    longest = max(width, height)
    if longest <= max_side:
        return width, height
    scale = max_side / float(longest)
    return max(1, int(round(width * scale))), max(1, int(round(height * scale)))


def cell_to_bbox(cell: str, grid_size: int = 3, overlap: float = 0.15) -> BBox:
    """Convert a grid cell label (e.g. 'A1'..'C3') to a normalized BBox with overlap padding.

    Rows are letters (A=top .. C=bottom), columns are 1-indexed (1=left .. 3=right).
    Adding `overlap` (fraction of cell width/height on each side) prevents slicing objects
    straddling grid lines.
    """
    match = _CELL_PATTERN.match(cell)
    if not match:
        raise ValueError(f"Invalid grid cell '{cell}'. Expected format like 'A1'..'C3'.")
    row_letter, col_str = match.group(1).upper(), match.group(2)
    row = ord(row_letter) - ord("A")
    col = int(col_str) - 1
    if not (0 <= row < grid_size and 0 <= col < grid_size):
        raise ValueError(f"Grid cell '{cell}' out of bounds for {grid_size}x{grid_size} grid.")

    step = 1.0 / grid_size
    pad = step * max(0.0, overlap)
    x1 = col * step - pad
    y1 = row * step - pad
    x2 = (col + 1) * step + pad
    y2 = (row + 1) * step + pad
    return BBox(x1, y1, x2, y2).clamp()


def sub_bbox_to_global(parent: BBox, local_sub: BBox) -> BBox:
    """Map a normalized sub-region inside `parent` back to global image coordinates."""
    pw = parent.x2 - parent.x1
    ph = parent.y2 - parent.y1
    c = local_sub.clamp()
    return BBox(
        x1=parent.x1 + c.x1 * pw,
        y1=parent.y1 + c.y1 * ph,
        x2=parent.x1 + c.x2 * pw,
        y2=parent.y1 + c.y2 * ph,
    ).clamp()


def quadrant_bboxes(overlap: float = 0.05) -> list[BBox]:
    """Return 2x2 fixed-tiling quadrant boxes for the non-agentic control baseline."""
    return [
        cell_to_bbox("A1", grid_size=2, overlap=overlap),
        cell_to_bbox("A2", grid_size=2, overlap=overlap),
        cell_to_bbox("B1", grid_size=2, overlap=overlap),
        cell_to_bbox("B2", grid_size=2, overlap=overlap),
    ]


def _require_pil():
    try:
        from PIL import Image, ImageDraw
    except ImportError as exc:
        raise ImportError(
            "Pillow is required for image operations. Install dependencies via: "
            "uv sync --all-extras"
        ) from exc
    return Image, ImageDraw


def open_image_rgb(path: str) -> Any:
    """Open an image safely and convert to RGB."""
    Image, _ = _require_pil()
    with Image.open(path) as img:
        return img.convert("RGB")


def resize_max_side(image: Any, max_side: int) -> Any:
    """Downscale a PIL Image locally so its longest side is at most `max_side`."""
    Image, _ = _require_pil()
    new_w, new_h = compute_resized_size(image.width, image.height, max_side)
    if (new_w, new_h) == (image.width, image.height):
        return image.copy()
    return image.resize((new_w, new_h), Image.Resampling.LANCZOS)


def crop_region(image: Any, region: BBox, max_side: int | None = None) -> Any:
    """Crop `region` from the native-resolution image, then optionally cap its size."""
    box_px = region.to_pixels(image.width, image.height)
    cropped = image.crop(box_px)
    if max_side is not None:
        return resize_max_side(cropped, max_side)
    return cropped


def draw_grid_overlay(image: Any, grid_size: int = 3) -> Any:
    """Draw a clean labelled grid (A1..C3) onto a copy of `image`."""
    _, ImageDraw = _require_pil()
    canvas = image.copy()
    draw = ImageDraw.Draw(canvas)
    w, h = canvas.size

    for i in range(1, grid_size):
        x = int(round(w * i / grid_size))
        y = int(round(h * i / grid_size))
        draw.line([(x, 0), (x, h)], fill=(255, 255, 0), width=2)
        draw.line([(0, y), (w, y)], fill=(255, 255, 0), width=2)

    from PIL import ImageFont

    font = ImageFont.load_default(size=max(12, min(w, h) // 28))
    pad = max(2, font.size // 6)
    for r in range(grid_size):
        for c in range(grid_size):
            label = f"{chr(ord('A') + r)}{c + 1}"
            lx = int(round(w * c / grid_size)) + 2 * pad
            ly = int(round(h * r / grid_size)) + 2 * pad
            bx1, by1, bx2, by2 = draw.textbbox((lx, ly), label, font=font)
            draw.rectangle([bx1 - pad, by1 - pad, bx2 + pad, by2 + pad], fill=(0, 0, 0))
            draw.text((lx, ly), label, fill=(255, 255, 0), font=font)

    return canvas


def draw_region_box(image: Any, region: BBox, width: int = 3) -> Any:
    """Outline the normalized `region` in red on a copy of `image`."""
    _, ImageDraw = _require_pil()
    canvas = image.copy()
    x1, y1, x2, y2 = region.to_pixels(canvas.width, canvas.height)
    ImageDraw.Draw(canvas).rectangle(
        [x1, y1, max(x1, x2 - 1), max(y1, y2 - 1)], outline=(255, 0, 0), width=width
    )
    return canvas


def encode_image_jpeg_b64(image: Any, quality: int = 90) -> str:
    """Encode a PIL Image as a JPEG data URI for OpenAI-compatible vision APIs."""
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=quality)
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"
