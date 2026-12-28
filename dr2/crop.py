"""Crop and mask functions from Haroon Ayaz, explainable-dr-grading (MIT), 1784278."""

from __future__ import annotations

import numpy as np
from PIL import Image

BBox = tuple[int, int, int, int]  # (left, top, right, bottom), PIL convention

BEN_GRAHAM_GAIN = 4.0  # weight of the image minus its blur (Ben Graham 2015 method)
BEN_GRAHAM_OFFSET = 128.0  # grey level added so that flat regions map to mid-grey
LAPLACIAN_CENTRE_WEIGHT = 4.0  # 3x3 Laplacian kernel [[0,1,0],[1,-4,1],[0,1,0]]


def fundus_bbox(
    img: Image.Image,
    threshold: int,
    margin_frac: float,
    min_area_frac: float,
) -> tuple[BBox, bool]:
    """Find the bounding box of the fundus, ignoring the black border.

    A pixel belongs to the fundus when its greyscale value is strictly above
    `threshold`. The tight box is padded by `margin_frac` of its longer side and
    clipped to the image. If no pixel exceeds the threshold, or the tight box covers
    less than `min_area_frac` of the image, the full image is returned with
    crop_failed=True.
    """
    grey = np.asarray(img.convert("L"))
    height, width = grey.shape
    full_box: BBox = (0, 0, width, height)

    mask = grey > threshold
    if not mask.any():
        return full_box, True

    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    top, bottom = int(rows[0]), int(rows[-1]) + 1
    left, right = int(cols[0]), int(cols[-1]) + 1

    tight_area = (right - left) * (bottom - top)
    if tight_area < min_area_frac * width * height:
        return full_box, True

    margin = round(margin_frac * max(right - left, bottom - top))
    box: BBox = (
        max(0, left - margin),
        max(0, top - margin),
        min(width, right + margin),
        min(height, bottom + margin),
    )
    return box, False


def border_level(img: Image.Image, corner_frac: float = 0.02) -> tuple[int, int]:
    """Return (level, spread) of the background read from the four image corners.

    Each corner patch is a square of side max(4, corner_frac * shorter side). Level
    is the median of the four patch medians (greyscale); spread is the largest minus
    the smallest patch median. Corners lie outside the fundus disc in fundus
    photographs, so they measure the camera background even when the disc touches
    the image edges (DECISIONS.md D13).
    """
    grey = np.asarray(img.convert("L"))
    height, width = grey.shape
    side = max(4, int(corner_frac * min(height, width)))
    patches = (
        grey[:side, :side],
        grey[:side, width - side :],
        grey[height - side :, :side],
        grey[height - side :, width - side :],
    )
    medians = [int(np.median(patch)) for patch in patches]
    return int(np.median(medians)), max(medians) - min(medians)


def blacken_background(
    img: Image.Image,
    bg_detect_min: int,
    bg_tolerance: int,
    bg_corner_spread: int,
) -> tuple[Image.Image, bool]:
    """Set a uniform non-black camera background (dark grey or white) to black.

    Applied only when the four corners agree (spread at most `bg_corner_spread`) on a
    level of at least `bg_detect_min`. A pixel is background when its greyscale value
    is within `bg_tolerance` of that level AND it can be reached in a straight line
    (left, right, up or down) from the image edge through such pixels. For a convex
    fundus disc this is its exterior, so findings inside the disc are never changed.

    Returns (image, changed). The input object is returned unchanged when no
    uniform background is detected.
    """
    level, spread = border_level(img)
    if level < bg_detect_min or spread > bg_corner_spread:
        return img, False
    rgb = img.convert("RGB")
    grey = np.asarray(rgb.convert("L")).astype(np.int16)
    near = np.abs(grey - level) <= bg_tolerance
    reach = (
        np.logical_and.accumulate(near, axis=1)
        | np.logical_and.accumulate(near[:, ::-1], axis=1)[:, ::-1]
        | np.logical_and.accumulate(near, axis=0)
        | np.logical_and.accumulate(near[::-1, :], axis=0)[::-1, :]
    )
    pixels = np.asarray(rgb).copy()
    pixels[reach] = 0
    return Image.fromarray(pixels), True


def crop_fundus(
    img: Image.Image,
    threshold: int,
    margin_frac: float,
    min_area_frac: float,
    bg_detect_min: int | None = None,
    bg_tolerance: int | None = None,
    bg_corner_spread: int | None = None,
) -> tuple[Image.Image, BBox, bool]:
    """Crop the black border from a fundus image.

    When the three bg_* settings are given, a uniform grey or white camera
    background is first set to black with `blacken_background`, so the same
    `threshold` works for every camera. If the crop on the blackened image fails,
    the original image is used instead (safety net). Returns (cropped image, box
    used, crop_failed). See `fundus_bbox`.
    """
    if None not in (bg_detect_min, bg_tolerance, bg_corner_spread):
        cleaned, changed = blacken_background(
            img, bg_detect_min, bg_tolerance, bg_corner_spread
        )
        if changed:
            box, crop_failed = fundus_bbox(
                cleaned, threshold, margin_frac, min_area_frac
            )
            if not crop_failed:
                return cleaned.crop(box), box, False
    box, crop_failed = fundus_bbox(img, threshold, margin_frac, min_area_frac)
    return img.crop(box), box, crop_failed


def pad_to_square(img: Image.Image) -> Image.Image:
    """Pad an image with black to a square canvas, centring the original."""
    width, height = img.size
    side = max(width, height)
    canvas = Image.new(img.mode, (side, side))  # new canvases default to black
    canvas.paste(img, ((side - width) // 2, (side - height) // 2))
    return canvas


def apply_circle_mask(img: Image.Image) -> Image.Image:
    """Set every pixel outside the circle inscribed in a square image to black.

    The crop box carries a small margin around the fundus, so the inscribed circle
    is slightly larger than the disc and removes only the corners, where camera
    backgrounds, halos and labels differ between devices (DECISIONS.md D13).
    """
    width, height = img.size
    if width != height:
        raise ValueError(f"apply_circle_mask needs a square image, got {img.size}")
    centre = (width - 1) / 2.0
    yy, xx = np.mgrid[:height, :width]
    outside = (yy - centre) ** 2 + (xx - centre) ** 2 > (width / 2.0) ** 2
    pixels = np.asarray(img.convert("RGB")).copy()
    pixels[outside] = 0
    return Image.fromarray(pixels)
