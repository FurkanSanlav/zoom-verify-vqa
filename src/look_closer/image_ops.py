"""Image pre-downscaling, labelled 3x3 grid overlay, and overlapping native cropping."""

import base64
import io
import re

from PIL import Image, ImageDraw, ImageFont

from look_closer.types import BBox

# A grid cell such as "B2": one row letter followed by a column number.
CELL_PATTERN = re.compile(r"^\s*([A-Za-z])(\d+)\s*$")


def compute_resized_size(width, height, max_side):
    """Compute aspect-preserving dimensions capped at `max_side` on the longest edge."""
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image dimensions: {width}x{height}")
    longest = max(width, height)
    if longest <= max_side:
        return width, height
    scale = max_side / longest
    new_width = max(1, round(width * scale))
    new_height = max(1, round(height * scale))
    return new_width, new_height


def cell_to_bbox(cell, grid_size=3, overlap=0.15):
    """Convert a grid cell label (e.g. 'A1'..'C3') to a normalized BBox with overlap padding.

    Rows are letters (A=top .. C=bottom), columns are 1-indexed (1=left .. 3=right).
    Adding `overlap` (fraction of cell width/height on each side) prevents slicing objects
    straddling grid lines.
    """
    match = CELL_PATTERN.match(cell)
    if not match:
        raise ValueError(f"Invalid grid cell '{cell}'. Expected format like 'A1'..'C3'.")
    row = ord(match.group(1).upper()) - ord("A")
    col = int(match.group(2)) - 1
    if row < 0 or row >= grid_size or col < 0 or col >= grid_size:
        raise ValueError(f"Grid cell '{cell}' out of bounds for {grid_size}x{grid_size} grid.")

    cell_size = 1.0 / grid_size
    pad = cell_size * max(0.0, overlap)
    x1 = col * cell_size - pad
    y1 = row * cell_size - pad
    x2 = (col + 1) * cell_size + pad
    y2 = (row + 1) * cell_size + pad
    return BBox(x1, y1, x2, y2).clamp()


def sub_bbox_to_global(parent, local_sub):
    """Map a normalized sub-region inside `parent` back to global image coordinates."""
    parent_width = parent.x2 - parent.x1
    parent_height = parent.y2 - parent.y1
    sub = local_sub.clamp()
    return BBox(
        parent.x1 + sub.x1 * parent_width,
        parent.y1 + sub.y1 * parent_height,
        parent.x1 + sub.x2 * parent_width,
        parent.y1 + sub.y2 * parent_height,
    ).clamp()


def quadrant_bboxes(overlap=0.05):
    """Return 2x2 fixed-tiling quadrant boxes for the non-agentic control baseline."""
    return [
        cell_to_bbox("A1", grid_size=2, overlap=overlap),
        cell_to_bbox("A2", grid_size=2, overlap=overlap),
        cell_to_bbox("B1", grid_size=2, overlap=overlap),
        cell_to_bbox("B2", grid_size=2, overlap=overlap),
    ]


def open_image_rgb(path):
    """Open an image safely and convert to RGB."""
    with Image.open(path) as image:
        return image.convert("RGB")


def resize_max_side(image, max_side):
    """Downscale a PIL Image locally so its longest side is at most `max_side`."""
    new_width, new_height = compute_resized_size(image.width, image.height, max_side)
    if new_width == image.width and new_height == image.height:
        return image.copy()
    return image.resize((new_width, new_height), Image.Resampling.LANCZOS)


def crop_region(image, region, max_side=None):
    """Crop `region` from the native-resolution image, then optionally cap its size."""
    cropped = image.crop(region.to_pixels(image.width, image.height))
    if max_side is not None:
        return resize_max_side(cropped, max_side)
    return cropped


def draw_grid_overlay(image, grid_size=3):
    """Draw a clean labelled grid (A1..C3) onto a copy of `image`."""
    canvas = image.copy()
    draw = ImageDraw.Draw(canvas)
    width, height = canvas.size
    yellow = (255, 255, 0)

    # Inner grid lines only; the image border is the outer edge.
    for i in range(1, grid_size):
        x = round(width * i / grid_size)
        y = round(height * i / grid_size)
        draw.line([(x, 0), (x, height)], fill=yellow, width=2)
        draw.line([(0, y), (width, y)], fill=yellow, width=2)

    # Label size grows with the image so it stays readable after downscaling.
    font = ImageFont.load_default(size=max(12, min(width, height) // 28))
    pad = max(2, font.size // 6)
    for row in range(grid_size):
        for col in range(grid_size):
            label = chr(ord("A") + row) + str(col + 1)
            label_x = round(width * col / grid_size) + 2 * pad
            label_y = round(height * row / grid_size) + 2 * pad
            # Black box behind the text so it is readable on any background.
            left, top, right, bottom = draw.textbbox((label_x, label_y), label, font=font)
            draw.rectangle([left - pad, top - pad, right + pad, bottom + pad], fill=(0, 0, 0))
            draw.text((label_x, label_y), label, fill=yellow, font=font)

    return canvas


def draw_region_box(image, region, width=3):
    """Outline the normalized `region` in red on a copy of `image`."""
    canvas = image.copy()
    x1, y1, x2, y2 = region.to_pixels(canvas.width, canvas.height)
    # PIL includes the last pixel, so pull the right/bottom edge in by one.
    right = max(x1, x2 - 1)
    bottom = max(y1, y2 - 1)
    ImageDraw.Draw(canvas).rectangle([x1, y1, right, bottom], outline=(255, 0, 0), width=width)
    return canvas


def encode_image_jpeg_b64(image, quality=90):
    """Encode a PIL Image as a JPEG data URI for OpenAI-compatible vision APIs."""
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=quality)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"
