"""
stills.py — single images as sources: an encoded photo (JPEG, PNG, TIFF, BMP) or one RAW
file (DNG and the other camera RAW formats image-lab reads).

Used by the two-state comparison (oxidised against reduced, one photo each) and to draw
regions on a photo. Encoded values are returned in [0, 1] (codes / 255, or / 65535 for
16-bit TIFF); RAW values are linear, black-subtracted, 1 = sensor saturation, taken
straight from the Bayer mosaic as for RAW video.

Inputs:  image paths; ROIs as (x, y, w, h) in pixels of the image as a viewer shows it.
Outputs: display images; per-ROI channel means, whole and per sub-block.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from reflectlab import images, transfer, video

ENCODED_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"})
RAW_SUFFIXES = images.RAW_EXT
# Each ROI is cut into BLOCKS × BLOCKS sub-blocks; their scatter measures how uniform
# the region is, which is the only uncertainty a single photo can give.
BLOCKS = 4


def is_still(path: str | Path) -> bool:
    """True for a single image file (encoded or RAW), not a folder or a zip."""
    p = Path(path)
    return p.is_file() and p.suffix.lower() in ENCODED_SUFFIXES | RAW_SUFFIXES


def is_raw(path: str | Path) -> bool:
    """True for a single camera RAW file."""
    return Path(path).suffix.lower() in RAW_SUFFIXES


def size(path: str | Path) -> tuple[int, int]:
    """(width, height) of the image as a viewer shows it."""
    return images.probe_dims(Path(path))


def display(path: str | Path) -> tuple[np.ndarray, float]:
    """(uint8 RGB image for display, full-resolution pixels per image pixel).

    RAW files are shown at half resolution with a grey-world balance and the sRGB curve,
    for display only.
    """
    p = Path(path)
    if is_raw(p):
        import rawpy

        with rawpy.imread(str(p)) as raw:
            lin = video.raw_to_half_rgb(raw)
        lin = lin / np.maximum(np.percentile(lin, 99.5, axis=(0, 1)), 1e-6)
        return (255 * transfer.srgb_encode(np.clip(lin, 0, 1))).astype(np.uint8), 2.0
    rgb, depth = images.read_rgb(p)
    if depth == 16:
        rgb = (rgb / 257).astype(np.uint8)
    return rgb, 1.0


def _blocks(roi, n: int = BLOCKS):
    """The n × n sub-rectangles of an (x, y, w, h) ROI (each at least 1 px)."""
    x, y, w, h = roi
    xs = np.linspace(x, x + w, n + 1).astype(int)
    ys = np.linspace(y, y + h, n + 1).astype(int)
    return [
        (int(xs[i]), int(ys[j]), max(1, int(xs[i + 1] - xs[i])), max(1, int(ys[j + 1] - ys[j])))
        for j in range(n)
        for i in range(n)
    ]


def roi_samples(path: str | Path, rois: dict[str, tuple]) -> list[dict]:
    """BLOCKS² rows, one per sub-block position, each holding every ROI's channel means.

    Row i takes sub-block i of every ROI, so the rows are spatial samples of the same
    photo: their mean is the ROI mean, their spread its non-uniformity.
    """
    p = Path(path)
    split = {k: _blocks(tuple(int(v) for v in r)) for k, r in rois.items()}
    n = BLOCKS * BLOCKS
    rows = [{"t_s": 0.0} for _ in range(n)]
    if is_raw(p):
        import rawpy

        with rawpy.imread(str(p)) as raw:
            for i in range(n):
                rows[i].update(video._raw_crop_stats(raw, {k: b[i] for k, b in split.items()}))
        return rows
    rgb, depth = images.read_rgb(p)
    full = 65535.0 if depth == 16 else 255.0
    W, H = rgb.shape[1], rgb.shape[0]
    for k, blocks in split.items():
        for i, (x, y, w, h) in enumerate(blocks):
            images.check_roi((x, y, w, h), (W, H), p.name)
            c = rgb[y : y + h, x : x + w].reshape(-1, 3).astype(np.float64)
            m = c.mean(axis=0) / full
            rows[i].update(
                {
                    f"{k}_R": m[0],
                    f"{k}_G": m[1],
                    f"{k}_B": m[2],
                    f"{k}_sat": float(np.mean((c >= full).any(axis=1))),
                }
            )
    return rows
