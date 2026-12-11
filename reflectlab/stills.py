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
    """Non-overlapping sub-rectangles of an (x, y, w, h) ROI, at most n × n.

    A side shorter than n pixels is cut into as many blocks as it has pixels, so every
    pixel belongs to exactly one block and no block is repeated (audit #23).
    """
    x, y, w, h = roi
    nx, ny = max(1, min(n, w)), max(1, min(n, h))
    xs = np.linspace(x, x + w, nx + 1).astype(int)
    ys = np.linspace(y, y + h, ny + 1).astype(int)
    return [
        (int(xs[i]), int(ys[j]), int(xs[i + 1] - xs[i]), int(ys[j + 1] - ys[j]))
        for j in range(ny)
        for i in range(nx)
    ]


def roi_samples(path: str | Path, rois: dict[str, tuple], whole=(), hist=()) -> list[dict]:
    """Up to BLOCKS² rows of spatial samples, each holding every ROI's channel means.

    Row i takes sub-block i of every ROI: the rows are spatial samples of one photo,
    their spread the region's non-uniformity. Each sample carries its pixel count in
    '<name>_npx', so the region's mean is the area-weighted mean of its blocks (audit
    #23); a region with fewer blocks than another has NaN in the rows it lacks. Regions
    named in `whole` (calibration tiles) give their whole-region mean in every row.
    8-bit encoded regions named in `hist` also carry their code histogram (audit #6).
    """
    p = Path(path)

    def parts(k, r):
        if isinstance(r, video.Masked):
            # A masked region: the blocks of its box, each keeping the mask's pixels.
            x0, y0 = r.rect[:2]
            blocks = [r.rect] if k in whole else _blocks(r.rect)
            out = []
            for bx, by, bw, bh in blocks:
                sub = r.mask[by - y0 : by - y0 + bh, bx - x0 : bx - x0 + bw]
                if sub.any():
                    out.append(video.Masked((bx, by, bw, bh), sub))
            return out
        r = tuple(int(v) for v in r)
        return [r] if k in whole else _blocks(r)

    split = {k: parts(k, r) for k, r in rois.items()}
    n = max(len(b) for b in split.values())
    rows = [{"t_s": 0.0} for _ in range(n)]

    def put(i, k, block, stats):
        npx = int(block.mask.sum()) if isinstance(block, video.Masked) else block[2] * block[3]
        for j in range(n) if k in whole else [i]:
            rows[j].update(stats)
            rows[j][f"{k}_npx"] = npx

    if is_raw(p):
        import rawpy

        with rawpy.imread(str(p)) as raw:
            for k, blocks in split.items():
                for i, b in enumerate(blocks):
                    put(i, k, b, video._raw_crop_stats(raw, {k: b}))
        return rows
    rgb, depth = images.read_rgb(p)
    full = 65535.0 if depth == 16 else 255.0
    W, H = rgb.shape[1], rgb.shape[0]
    for k, blocks in split.items():
        for i, b in enumerate(blocks):
            x, y, w, h = b.rect if isinstance(b, video.Masked) else b
            images.check_roi((x, y, w, h), (W, H), p.name)
            crop = rgb[y : y + h, x : x + w]
            px = crop[b.mask] if isinstance(b, video.Masked) else crop.reshape(-1, 3)
            c = px.astype(np.float64)
            m = c.mean(axis=0) / full
            st = {
                f"{k}_R": m[0],
                f"{k}_G": m[1],
                f"{k}_B": m[2],
                f"{k}_sat": float(np.mean((c >= full).any(axis=1))),
            }
            if k in hist and depth == 8:
                st[f"{k}{video.HIST}"] = video.code_histogram(px)
            put(i, k, b, st)
    return rows
