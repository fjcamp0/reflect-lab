# Copyright 2024 F. Javier del Campo
# Licensed under the Apache License, Version 2.0

"""
images.py — unified image reading and ROI coordinate handling.

Canonical user-facing coordinate space: VIEWER coordinates — the image as
rendered by any viewer (postprocessed, orientation-corrected), origin
top-left, x right, y down. Users never need to know what Bayer space is.

For RAW files the library converts viewer ROIs to sensor (Bayer) coordinates
internally, using LibRaw's flip value (see orient() for the full convention):
    0 = as stored, 3 = 180°, 5 = 90° CCW, 6 = 90° CW, and the mirrored 1, 2, 4, 7.

The viewer image of a RAW file is the sensor's whole 2 × 2 Bayer cells, oriented:
an odd last sensor row or column (an incomplete cell) is not part of it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

RAW_EXT = frozenset(
    {
        ".arw",
        ".cr2",
        ".cr3",
        ".nef",
        ".orf",
        ".raf",
        ".rw2",
        ".dng",
        ".pef",
        ".srw",
        ".x3f",
        ".arq",
    }
)

STD_EXT = frozenset({".png", ".jpg", ".jpeg", ".tiff", ".tif", ".bmp"})

ROI = tuple[int, int, int, int]  # (x, y, w, h)


def is_raw(path: Path) -> bool:
    """True if the file extension is a camera RAW format (see RAW_EXT)."""
    return path.suffix.lower() in RAW_EXT


def list_images(folder: Path) -> list[Path]:
    """All supported images in a folder, sorted. RAW takes priority: if any
    RAW files are present, standard-format files are ignored (they are
    usually previews of the same shots)."""
    files = sorted(f for f in folder.iterdir() if f.is_file())
    raws = [f for f in files if f.suffix.lower() in RAW_EXT]
    if raws:
        return raws
    return [f for f in files if f.suffix.lower() in STD_EXT]


def srgb_to_linear(v: np.ndarray) -> np.ndarray:
    """IEC 61966-2-1 piecewise sRGB transfer function. Input/output in [0, 1]."""
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def bayer_channel_names(color_desc: str) -> dict[int, str]:
    """Map Bayer plane indices 0-3 to channel names from libraw's color_desc.

    The two greens are disambiguated as G1/G2 in scan order so the duplicate
    'G' in patterns like RGGB does not collide.
    """
    names: dict[int, str] = {0: "R", 1: "G1", 2: "B", 3: "G2"}
    if len(color_desc) >= 4:
        seen_g = 0
        for i, ch in enumerate(color_desc[:4]):
            if ch == "G":
                names[i] = f"G{seen_g + 1}"
                seen_g += 1
            else:
                names[i] = ch
    return names


# ─── Coordinate conversion: viewer ↔ sensor (Bayer) ──────────────────────────

FLIP_VALUES = tuple(range(8))


def _check_flip(flip: int) -> int:
    flip = int(flip)
    if flip not in FLIP_VALUES:
        raise ValueError(f"unsupported LibRaw flip value {flip}; expected 0-7")
    return flip


def orient(a: np.ndarray, flip: int) -> np.ndarray:
    """A sensor-oriented H × W (× C) array as a viewer shows it, for a LibRaw flip value.

    LibRaw (as dcraw before it) stores the orientation as a bit mask, applied in this
    order by its output stage (dcraw flip_index; https://www.libraw.ru/node/279):

        bit 4: transpose (output row r, column c reads sensor row c, column r);
        bit 2: then mirror the sensor rows (top ↔ bottom);
        bit 1: then mirror the sensor columns (left ↔ right).

    So 0 = as stored, 1 = mirrored left-right, 2 = mirrored top-bottom, 3 = 180°,
    4 = transposed, 5 = 90° CCW, 6 = 90° CW, 7 = transposed about the other diagonal.
    """
    flip = _check_flip(flip)
    if flip & 2:
        a = a[::-1]
    if flip & 1:
        a = a[:, ::-1]
    if flip & 4:
        a = a.swapaxes(0, 1)
    return a


def viewer_shape(bayer_shape: tuple[int, int], flip: int) -> tuple[int, int]:
    """(rows, cols) of the viewer image of a sensor of (rows, cols) = bayer_shape.

    The shape passed is used as it is: give cell_area(shape) for the RAW viewer image.
    """
    H_s, W_s = bayer_shape
    return (W_s, H_s) if _check_flip(flip) & 4 else (H_s, W_s)


def cell_area(bayer_shape: tuple[int, int]) -> tuple[int, int]:
    """The sensor shape cut to whole 2 × 2 Bayer cells (an odd last row/column dropped)."""
    return (int(bayer_shape[0]) // 2) * 2, (int(bayer_shape[1]) // 2) * 2


def viewer_roi_to_bayer(roi: ROI, flip: int, bayer_shape: tuple[int, int]) -> ROI:
    """Convert an (x, y, w, h) ROI from viewer coordinates to sensor
    (raw_image_visible) coordinates, for any LibRaw flip value (see orient()).

    bayer_shape is the (rows, cols) of the sensor array the viewer image is made from.
    The result covers exactly the sensor pixels the viewer shows inside the ROI.
    """
    flip = _check_flip(flip)
    H_s, W_s = bayer_shape
    x, y, w, h = roi
    # Viewer rows [y, y + h) and columns [x, x + w), before the mirrors.
    if flip & 4:  # viewer rows are sensor columns
        r0, nr, c0, nc = x, w, y, h
    else:
        r0, nr, c0, nc = y, h, x, w
    if flip & 2:
        r0 = H_s - r0 - nr
    if flip & 1:
        c0 = W_s - c0 - nc
    return (c0, r0, nc, nr)


def bayer_roi_to_viewer(roi: ROI, flip: int, bayer_shape: tuple[int, int]) -> ROI:
    """Inverse of viewer_roi_to_bayer."""
    flip = _check_flip(flip)
    H_s, W_s = bayer_shape
    c0, r0, nc, nr = roi
    if flip & 2:
        r0 = H_s - r0 - nr
    if flip & 1:
        c0 = W_s - c0 - nc
    if flip & 4:
        return (r0, c0, nr, nc)
    return (c0, r0, nc, nr)


def raw_levels(raw) -> tuple[np.ndarray, np.ndarray]:
    """(black, white) levels of the four Bayer colour indices of a rawpy object.

    White: camera_white_level_per_channel when rawpy gives four positive values (LibRaw
    reports zeros when the file has none), else the global white_level for all four.
    Raises ValueError when white − black is not positive for a colour present.
    """
    black = np.asarray(raw.black_level_per_channel, dtype=np.float64)
    if black.size < 4:
        black = np.resize(black if black.size else np.zeros(1), 4)
    white = np.full(4, float(raw.white_level))
    per = getattr(raw, "camera_white_level_per_channel", None)
    if per is not None:
        per = np.asarray(per, dtype=np.float64).ravel()
        if per.size >= 4 and np.all(np.isfinite(per[:4])) and np.all(per[:4] > 0):
            white = per[:4].copy()
    used = np.unique(np.asarray(raw.raw_colors_visible[:2, :2]))
    bad = [int(i) for i in used if not white[int(i)] - black[int(i)] > 0]
    if bad:
        raise ValueError(
            f"RAW white level not above the black level for colour index {bad}: "
            f"white {white.tolist()}, black {black.tolist()}"
        )
    return black[:4], white


def resolve_roi_to_bayer(roi: dict | ROI, flip: int, bayer_shape: tuple[int, int]) -> ROI:
    """Resolve a ROI to sensor coordinates.

    Accepts a plain (x, y, w, h) tuple (assumed viewer space) or a rois.yaml
    dict with optional 'space': 'viewer' (default) | 'bayer'.
    """
    if isinstance(roi, dict):
        coords = (int(roi["x"]), int(roi["y"]), int(roi["w"]), int(roi["h"]))
        space = roi.get("space", "viewer")
    else:
        coords = tuple(int(v) for v in roi)  # type: ignore[assignment]
        space = "viewer"
    if space == "bayer":
        return coords
    return viewer_roi_to_bayer(coords, flip, bayer_shape)


# ─── RAW reading ──────────────────────────────────────────────────────────────


def probe_raw(path: Path) -> dict:
    """Return {bayer_shape, flip, viewer_size, color_desc} without full decode.

    viewer_size is (w, h) of the oriented whole-cell area (see the module docstring)."""
    import rawpy

    with rawpy.imread(str(path)) as raw:
        shape = raw.raw_image_visible.shape
        flip = int(raw.sizes.flip)
        color_desc = raw.color_desc.decode("ascii") if raw.color_desc else "RGGB"
    rows, cols = viewer_shape(cell_area(shape), flip)
    viewer = (cols, rows)  # (w, h)
    return {"bayer_shape": shape, "flip": flip, "viewer_size": viewer, "color_desc": color_desc}


# A pixel within this fraction of the full range of the white (or black) level
# counts as clipped. JPEG ringing puts clipped pixels at 253-254 rather than 255.
CLIP_MARGIN = 0.005
# Fraction of clipped ROI pixels above which a channel mean is reported as compromised.
CLIP_WARN_FRACTION = 0.001


def check_roi(roi: ROI, size: tuple[int, int], name: str) -> None:
    """Raise ValueError unless the (x, y, w, h) ROI lies inside an image of (w, h) = size."""
    if len(roi) != 4 or not all(np.isfinite(float(v)) and float(v) == int(v) for v in roi):
        raise ValueError(f"{name}: ROI {tuple(roi)} must be four whole numbers (x, y, w, h).")
    x, y, w, h = (int(v) for v in roi)
    W, H = size
    if w <= 0 or h <= 0 or x < 0 or y < 0 or x + w > W or y + h > H:
        raise ValueError(
            f"{name}: ROI x={x}, y={y}, w={w}, h={h} does not fit inside the image "
            f"({W} × {H} px). Every image must contain the whole ROI."
        )


def _stats(vals: np.ndarray, clipped_hi: np.ndarray, clipped_lo: np.ndarray) -> dict[str, float]:
    """Descriptors of one channel inside the ROI."""
    return {
        "mean": float(np.mean(vals)),
        "sd": float(np.std(vals, ddof=1)) if vals.size > 1 else float("nan"),
        "median": float(np.median(vals)),
        "n_px": int(vals.size),
        "frac_saturated": float(np.mean(clipped_hi)),
        "frac_dark": float(np.mean(clipped_lo)),
    }


def read_raw_stats(
    path: Path, roi_viewer: ROI | None = None, clip_black: bool = True
) -> dict[str, dict[str, float]]:
    """Per-Bayer-channel descriptors (R, G1, G2, B), black-subtracted, linear ADU.

    roi_viewer is in viewer coordinates; converted internally. frac_saturated
    counts pixels at the white level BEFORE the clip that hides them; frac_dark
    counts pixels at or below the black level.

    clip_black=True (the reference behaviour) sets pixels below the black level
    to 0 before averaging, which biases dark means upwards, since read noise
    is symmetric about the black level. False averages first: negative
    black-subtracted values stay in the mean.
    """
    import rawpy

    with rawpy.imread(str(path)) as raw:
        bayer = raw.raw_image_visible.copy()
        colors = raw.raw_colors_visible
        flip = int(raw.sizes.flip)
        black_levels, white_levels = raw_levels(raw)
        color_desc = raw.color_desc.decode("ascii") if raw.color_desc else "RGGB"

    ch_names = bayer_channel_names(color_desc)

    area = cell_area(bayer.shape)
    bayer, colors = bayer[: area[0], : area[1]], colors[: area[0], : area[1]]
    if roi_viewer is not None:
        rows, cols = viewer_shape(area, flip)
        check_roi(roi_viewer, (cols, rows), path.name)
        rx, ry, rw, rh = viewer_roi_to_bayer(roi_viewer, flip, area)
        b = bayer[ry : ry + rh, rx : rx + rw]
        c = colors[ry : ry + rh, rx : rx + rw]
    else:
        b, c = bayer, colors

    out: dict[str, dict[str, float]] = {}
    for ch_idx in range(4):
        mask = c == ch_idx
        if not np.any(mask):
            continue
        raw_vals = b[mask].astype(np.float64)
        bl, wl = float(black_levels[ch_idx]), float(white_levels[ch_idx])
        wl_eff = wl - bl
        vals = np.clip(raw_vals - bl, 0 if clip_black else None, wl_eff)
        out[ch_names.get(ch_idx, f"CH{ch_idx}")] = _stats(
            vals,
            raw_vals >= wl - CLIP_MARGIN * wl_eff,
            raw_vals <= bl,
        )
    return out


def read_raw_means(path: Path, roi_viewer: ROI | None = None) -> dict[str, float]:
    """Per-Bayer-channel means (R, G1, G2, B), black-subtracted, linear ADU.
    roi_viewer is in viewer coordinates; converted internally."""
    return {ch: s["mean"] for ch, s in read_raw_stats(path, roi_viewer).items()}


# ─── Standard (sRGB) reading ──────────────────────────────────────────────────


class UnsupportedImage(ValueError):
    """An image the colorimetry cannot use as it is, with the reason in plain words."""


def _pil_bit_depth(im) -> int:
    """Bits per sample of an RGB/RGBA Pillow image, read from its decoder raw mode.

    Pillow reports 16-bit RGB files as mode 'RGB' and silently keeps 8 bits;
    only the tile's raw mode ('RGB;16B', 'RGB;16L'...) shows the real depth.
    """
    for tile in im.tile or []:
        args = tile.args if hasattr(tile, "args") else tile[3]
        rawmode = args if isinstance(args, str) else (args[0] if args else "")
        if isinstance(rawmode, str) and ";16" in rawmode:
            return 16
    return 8


# EXIF Orientation tag (0x0112) values 5-8 swap width and height.
_EXIF_ORIENTATION = 0x0112


def _orientation(im) -> int:
    """EXIF orientation of an open Pillow image, 1 (as stored) when absent or invalid."""
    try:
        o = int(im.getexif().get(_EXIF_ORIENTATION, 1))
    except Exception:  # noqa: BLE001 — a corrupt EXIF block must not stop the read
        return 1
    return o if 1 <= o <= 8 else 1


def apply_orientation(arr: np.ndarray, orientation: int) -> np.ndarray:
    """Rotate/mirror an H × W (× C) array as a viewer does for this EXIF orientation.

    Same result as PIL.ImageOps.exif_transpose, but on numpy arrays, so the
    16-bit TIFF path (read with tifffile) is oriented identically.
    """
    if orientation == 2:
        return arr[:, ::-1]
    if orientation == 3:
        return arr[::-1, ::-1]
    if orientation == 4:
        return arr[::-1]
    if orientation == 5:
        return arr.swapaxes(0, 1)
    if orientation == 6:
        return np.rot90(arr, -1)
    if orientation == 7:
        return arr[::-1, ::-1].swapaxes(0, 1)
    if orientation == 8:
        return np.rot90(arr, 1)
    return arr


def read_rgb(path: Path) -> tuple[np.ndarray, int]:
    """(H × W × 3 array as stored, bit depth) for a JPEG/PNG/TIFF/BMP colour image.

    8-bit files come back as uint8, 16-bit TIFF as uint16 (read with tifffile,
    because Pillow truncates them to 8 bits). The EXIF orientation is applied,
    so the array is the image as a viewer shows it: ROI coordinates, previews
    and measurements all refer to that one orientation. Anything that cannot be
    read without losing or inventing colour information raises UnsupportedImage.
    """
    from PIL import Image

    name = path.name
    with Image.open(str(path)) as im:
        mode, fmt = im.mode, (im.format or path.suffix.lstrip(".")).upper()
        if mode in ("1", "L", "LA", "I", "F") or mode.startswith("I;16"):
            raise UnsupportedImage(
                f"{name}: greyscale image ({mode}); colorimetry needs separate R, G and B channels."
            )
        if mode == "P":
            raise UnsupportedImage(
                f"{name}: indexed-colour (palette) image; its colours are quantised. "
                "Save it as RGB."
            )
        if mode not in ("RGB", "RGBA"):
            raise UnsupportedImage(f"{name}: colour mode {mode} is not supported; use RGB.")
        depth = _pil_bit_depth(im)
        orientation = _orientation(im)
        if depth == 8:
            arr8 = apply_orientation(np.array(im.convert("RGB")), orientation)
            return np.ascontiguousarray(arr8), 8
    if fmt != "TIFF":
        raise UnsupportedImage(
            f"{name}: 16-bit {fmt} cannot be read without truncating it to 8 bits. "
            "Export it as 16-bit TIFF."
        )
    import tifffile

    try:
        arr = tifffile.imread(str(path))
    except ValueError as exc:  # e.g. LZW without the optional imagecodecs package
        raise UnsupportedImage(
            f"{name}: {exc}. Install imagecodecs (pip install imagecodecs) or save the TIFF "
            "uncompressed or with deflate (ZIP) compression."
        ) from exc
    if arr.ndim != 3 or arr.shape[-1] not in (3, 4) or arr.dtype != np.uint16:
        raise UnsupportedImage(
            f"{name}: unexpected TIFF layout {arr.shape} {arr.dtype}; expected 16-bit RGB."
        )
    return np.ascontiguousarray(apply_orientation(arr[..., :3], orientation)), 16


def read_srgb_linear(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(linear [0, 1] float image, clipped-high mask, clipped-low mask) of an sRGB file.

    8-bit files follow the original pipeline arithmetic exactly (float32),
    so results stay identical to it; 16-bit files are normalised by 65535.
    """
    codes, depth = read_rgb(path)
    full = float(np.iinfo(codes.dtype).max)
    if depth == 8:
        arr = np.asarray(codes, dtype=np.float32) / 255.0
    else:
        arr = codes.astype(np.float64) / full
    margin = CLIP_MARGIN * full
    return srgb_to_linear(arr), codes >= full - margin, codes <= margin


def read_srgb_stats(path: Path, roi_viewer: ROI | None = None) -> dict[str, dict[str, float]]:
    """Per-channel {R, G, B} descriptors of the linearised image, values in [0, 1].
    ROI in image pixel coordinates."""
    arr, hi, lo = read_srgb_linear(path)
    if roi_viewer is not None:
        check_roi(roi_viewer, (arr.shape[1], arr.shape[0]), path.name)
        x, y, w, h = roi_viewer
        arr, hi, lo = (a[y : y + h, x : x + w] for a in (arr, hi, lo))
    return {ch: _stats(arr[:, :, i], hi[:, :, i], lo[:, :, i]) for i, ch in enumerate("RGB")}


def read_srgb_means(path: Path, roi_viewer: ROI | None = None) -> dict[str, float]:
    """Per-channel {R, G, B} linearised means from an 8- or 16-bit sRGB image.
    Values in [0, 1] linear range. ROI in image pixel coordinates."""
    return {ch: s["mean"] for ch, s in read_srgb_stats(path, roi_viewer).items()}


# ─── Unified interface ────────────────────────────────────────────────────────


def read_channel_stats(
    path: Path, roi_viewer: ROI | None = None, clip_black: bool = True
) -> dict[str, dict[str, float]]:
    """Format-dispatching per-channel descriptors: mean, sd, median, n_px,
    frac_saturated, frac_dark. Units as read_channel_means. clip_black only
    affects RAW (sRGB codes cannot go below 0)."""
    if is_raw(path):
        return read_raw_stats(path, roi_viewer, clip_black)
    return read_srgb_stats(path, roi_viewer)


def read_channel_means(path: Path, roi_viewer: ROI | None = None) -> dict[str, float]:
    """Format-dispatching channel means. RAW → black-subtracted Bayer ADU
    (R, G1, G2, B); sRGB → linearised [0, 1] (R, G, B). ROI is always in
    viewer coordinates."""
    return {ch: s["mean"] for ch, s in read_channel_stats(path, roi_viewer).items()}


def describe_format(path: Path) -> str:
    """Format and depth as one comparable label: 'RAW', 'JPEG 8-bit', 'TIFF 16-bit'...

    Reads headers only. Raises UnsupportedImage for files read_rgb would reject.
    """
    if is_raw(path):
        return "RAW"
    from PIL import Image

    with Image.open(str(path)) as im:
        fmt = (im.format or path.suffix.lstrip(".")).upper()
        mode = im.mode
        depth = _pil_bit_depth(im) if mode in ("RGB", "RGBA") else None
    if depth is None or (depth == 16 and fmt != "TIFF"):
        read_rgb(path)  # raises with the specific reason
    return f"{fmt} {depth}-bit"


def probe_dims(path: Path) -> tuple[int, int]:
    """(width, height) of the image as the user sees it (viewer space)."""
    if is_raw(path):
        return probe_raw(path)["viewer_size"]
    from PIL import Image

    with Image.open(str(path)) as im:
        w, h = im.size
        return (h, w) if _orientation(im) >= 5 else (w, h)
