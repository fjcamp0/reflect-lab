"""
video.py — frame sources and per-frame ROI statistics, streamed.

Two kinds of source, one interface (iterate → (time_s, frame)):

- EncodedVideo: MP4/MOV/AVI through OpenCV. Frames are 8-bit encoded RGB, as the
  app wrote them. Nothing is decoded to linear here: that is transfer.py's job, and
  it depends on what was fitted.
- RawSequence: a DNG sequence (folder or zip), as MotionCam and similar apps record
  "RAW video". Each frame becomes a linear half-resolution RGB image straight from
  the Bayer mosaic — R, mean of the two G, B, black-subtracted, no demosaicing, no
  white balance, no colour matrix — oriented as a viewer shows it (any of LibRaw's
  eight flip values, images.orient). Half resolution keeps every value a sensor
  measurement and lets the frame be compared pixel for pixel with the encoded video
  after a 2 × 2 binning.

RAW regions follow one convention on every path: the viewer image is the sensor's
whole 2 × 2 cells, oriented; a viewer ROI [x, x + w) × [y, y + h) is mapped to the
sensor exactly and then takes every cell it touches (its end points rounded outwards
to cell boundaries). Saturation is decided per Bayer site, against that site's own
white level, before the two greens are merged.

Nothing keeps frames in memory: statistics are computed as frames go by. (The 2025
Tecnalia code stored a float copy of every frame, about 8 GB for a 1000-frame 1080p
video.)

Inputs:  paths; ROIs as (x, y, w, h) in viewer pixels of the full-resolution frame,
         or boolean masks of the frame's shape.
Outputs: frames; pandas DataFrames of statistics.
"""

from __future__ import annotations

import io
import os
import re
import warnings
import zipfile
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from reflectlab import images

ROI = tuple[int, int, int, int]


@dataclass(eq=False)
class Masked:
    """A region given by a boolean mask inside its bounding box, both in full-resolution
    viewer pixels: only the pixels of the mask count. Read on the fast path: the box is
    cropped and the mask applied inside it."""

    rect: ROI
    mask: np.ndarray  # (h, w) bool, the box's size

    def __post_init__(self):
        x, y, w, h = self.rect
        self.mask = np.asarray(self.mask, dtype=bool)
        if self.mask.shape != (h, w):
            raise ValueError(f"mask {self.mask.shape} does not match its box {w} × {h}")
        if not self.mask.any():
            raise ValueError("the mask selects no pixel")

    def full(self, shape: tuple[int, int]) -> np.ndarray:
        """The mask in a full frame of `shape` (rows, columns)."""
        x, y, w, h = self.rect
        out = np.zeros(shape, dtype=bool)
        out[y : y + h, x : x + w] = self.mask
        return out


def mask_to_spec(mask: np.ndarray, how: str = "") -> dict:
    """A full-frame mask as {'bbox': [x, y, w, h], 'rle': [...], 'how': ...}, for YAML.

    The run lengths alternate False, True, … over the bounding box in row order.
    """
    ys, xs = np.nonzero(mask)
    if not ys.size:
        raise ValueError("empty mask")
    x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    flat = np.asarray(mask[y0:y1, x0:x1], dtype=bool).ravel()
    change = np.flatnonzero(np.diff(flat.astype(np.int8))) + 1
    runs = np.diff(np.concatenate([[0], change, [flat.size]])).tolist()
    if flat[0]:
        runs = [0] + runs
    return {"bbox": [x0, y0, x1 - x0, y1 - y0], "rle": [int(r) for r in runs], "how": how}


def mask_from_spec(spec: dict) -> Masked:
    """The Masked region of a mask_to_spec dict."""
    x, y, w, h = (int(v) for v in spec["bbox"])
    vals = np.zeros(w * h, dtype=bool)
    pos, on = 0, False
    for r in spec["rle"]:
        vals[pos : pos + int(r)] = on
        pos += int(r)
        on = not on
    if pos != w * h:
        raise ValueError(f"mask run lengths cover {pos} pixels, its box {w * h}")
    return Masked((x, y, w, h), vals.reshape(h, w))


# ─── Encoded video ────────────────────────────────────────────────────────────


@dataclass
class EncodedVideo:
    """An encoded video file read frame by frame."""

    path: Path
    stride: int = 1  # keep one frame in `stride`

    def info(self) -> dict:
        """Frame count, fps and size, from the container."""
        import cv2

        cap = cv2.VideoCapture(str(self.path))
        if not cap.isOpened():
            raise OSError(f"cannot open {self.path}")
        out = {
            "frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            "fps": float(cap.get(cv2.CAP_PROP_FPS)),
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        }
        cap.release()
        return out

    def __len__(self) -> int:
        """Frames kept after the stride, from the container's frame count."""
        n = self.info()["frames"]
        return (n + self.stride - 1) // self.stride

    def frame(self, k: int) -> np.ndarray:
        """Frame k as RGB uint8 (seeks; for previews, not for runs)."""
        import cv2

        cap = cv2.VideoCapture(str(self.path))
        cap.set(cv2.CAP_PROP_POS_FRAMES, k)
        ok, bgr = cap.read()
        cap.release()
        if not ok:
            raise OSError(f"{Path(self.path).name}: frame {k} cannot be read")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def __iter__(self) -> Iterator[tuple[float, np.ndarray]]:
        """(time in s, RGB uint8 frame); time = frame index / container fps.

        The container timestamps are not used: in MotionCam HEVC files they repeat
        and skip (25 duplicates in 1301 frames of video 019), while the frame index
        matched the RAW sequence to ±13 ms over 30 s.
        """
        import cv2

        cap = cv2.VideoCapture(str(self.path))
        fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
        k = 0
        try:
            while True:
                ok = cap.grab()
                if not ok:
                    break
                if k % self.stride == 0:
                    t = k / fps
                    ok, bgr = cap.retrieve()
                    if not ok:
                        break
                    yield t, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                k += 1
        finally:
            cap.release()


# ─── RAW sequence ─────────────────────────────────────────────────────────────


# A Bayer site at this fraction of its (white − black) range counts as saturated.
RAW_SAT = 0.999


def _rotate_to_viewer(a: np.ndarray, flip: int) -> np.ndarray:
    """Orient a sensor-oriented array as LibRaw's flip value says a viewer shows it."""
    return images.orient(a, flip)


def _raw_sites(raw):
    """(linear value of every site, channel 0/1/2 of every site) on the whole-cell area.

    Black-subtracted and divided by (white − black) of the site's own colour index, so
    1.0 is that site's saturation (images.raw_levels).
    """
    bayer = raw.raw_image_visible
    h, w = images.cell_area(bayer.shape)
    colors = raw.raw_colors_visible[:h, :w]
    black, white = images.raw_levels(raw)
    black, white = black.astype(np.float32), white.astype(np.float32)
    lin = (bayer[:h, :w].astype(np.float32) - black[colors]) / (white[colors] - black[colors])
    return lin, _channel_of(raw)[colors]


def _channel_of(raw) -> np.ndarray:
    """Channel (0 R, 1 G, 2 B) of each of the four Bayer colour indices."""
    desc = raw.color_desc.decode("ascii") if raw.color_desc else "RGBG"
    return np.array([{"R": 0, "G": 1, "B": 2}[desc[i]] for i in range(4)])


def _cell_max(a: np.ndarray) -> np.ndarray:
    """Maximum of every 2 × 2 cell of an even-sized array."""
    h2, w2 = a.shape[0] // 2, a.shape[1] // 2
    return a.reshape(h2, 2, w2, 2).max(axis=(1, 3))


def raw_to_half_rgb(raw, saturation: bool = False):
    """Linear half-resolution RGB (float, sensor units / white level) from a rawpy object.

    Each 2 × 2 Bayer cell gives one pixel: its R, the mean of its two G, its B,
    black-subtracted and divided by (white − black), so 1.0 is sensor saturation.
    With saturation=True, also returns a boolean image of the cells with any site at
    RAW_SAT or above (checked per site, before the greens are merged).
    """
    lin, ch = _raw_sites(raw)
    h, w = lin.shape
    out = np.zeros((h // 2, w // 2, 3), dtype=np.float32)
    count = np.zeros((h // 2, w // 2, 3), dtype=np.float32)
    for dy in (0, 1):
        for dx in (0, 1):
            # The colour of a Bayer position is the same in every 2 × 2 cell.
            c = int(ch[dy, dx])
            out[:, :, c] += lin[dy::2, dx::2]
            count[:, :, c] += 1
    out /= np.maximum(count, 1)
    flip = int(raw.sizes.flip)
    rgb = np.ascontiguousarray(images.orient(out, flip))
    if not saturation:
        return rgb
    sat = np.ascontiguousarray(images.orient(_cell_max(lin) >= RAW_SAT, flip))
    return rgb, sat


def raw_cells(raw, roi: ROI, name: str = "ROI") -> tuple[int, int, int, int]:
    """Sensor bounds (y0, y1, x0, x1) of the whole cells a viewer ROI touches.

    Raises ValueError, naming the region, unless the ROI lies inside the viewer image.
    """
    area = images.cell_area(raw.raw_image_visible.shape)
    flip = int(raw.sizes.flip)
    rows, cols = images.viewer_shape(area, flip)
    images.check_roi(tuple(roi), (cols, rows), f"region '{name}'")
    bx, by, bw, bh = images.viewer_roi_to_bayer(tuple(int(v) for v in roi), flip, area)
    return (by // 2) * 2, -(-(by + bh) // 2) * 2, (bx // 2) * 2, -(-(bx + bw) // 2) * 2


_FRAME_NO = re.compile(r"frame-(\d+)\.dng$", re.IGNORECASE)


@dataclass
class RawSequence:
    """A sequence of DNG frames in a folder or a zip, at a nominal frame rate."""

    path: Path
    fps: float = 30.0
    stride: int = 1

    def _names(self) -> list[str]:
        """Frame file names, sorted by the frame number in the name."""
        p = Path(self.path)
        if p.suffix.lower() == ".zip":
            with zipfile.ZipFile(p) as z:
                names = [n for n in z.namelist() if n.lower().endswith(".dng")]
        else:
            names = [f.name for f in p.iterdir() if f.suffix.lower() == ".dng"]

        if names and all(_FRAME_NO.search(n) for n in names):
            return sorted(names, key=lambda n: int(_FRAME_NO.search(n).group(1)))
        return sorted(names)

    def frame_numbers(self) -> list[int]:
        """Frame numbers from 'frame-NNN.dng' names (MotionCam), else 0, 1, 2... by name."""
        names = self._names()
        if names and all(_FRAME_NO.search(n) for n in names):
            return [int(_FRAME_NO.search(n).group(1)) for n in names]
        return list(range(len(names)))

    def _bytes(self, name: str):
        """A frame's file as something rawpy.imread accepts (path or in-memory bytes)."""
        p = Path(self.path)
        if p.suffix.lower() == ".zip":
            with zipfile.ZipFile(p) as z:
                return io.BytesIO(z.read(name))
        return str(p / name)

    def read(self, name: str) -> np.ndarray:
        """One frame as half-resolution linear RGB."""
        import rawpy

        p = Path(self.path)
        if p.suffix.lower() == ".zip":
            with zipfile.ZipFile(p) as z:
                data = z.read(name)
            with rawpy.imread(io.BytesIO(data)) as raw:
                return raw_to_half_rgb(raw)
        with rawpy.imread(str(p / name)) as raw:
            return raw_to_half_rgb(raw)

    def __iter__(self) -> Iterator[tuple[float, np.ndarray]]:
        """(time in s from the frame number and fps, half-resolution linear RGB)."""
        for t, rgb, _ in self.frames():
            yield t, rgb

    def frames(self) -> Iterator[tuple[float, np.ndarray, np.ndarray]]:
        """(time in s, half-resolution linear RGB, saturated-cell mask) of every frame kept."""
        import rawpy

        names = self._names()
        numbers = self.frame_numbers()
        p = Path(self.path)
        z = zipfile.ZipFile(p) if p.suffix.lower() == ".zip" else None
        try:
            for n, k in list(zip(names, numbers, strict=True))[:: self.stride]:
                src = io.BytesIO(z.read(n)) if z else str(p / n)
                with rawpy.imread(src) as raw:
                    rgb, sat = raw_to_half_rgb(raw, saturation=True)
                yield k / self.fps, rgb, sat
        finally:
            if z:
                z.close()

    def __len__(self) -> int:
        """Number of frames kept after the stride."""
        return len(self._names()[:: self.stride])


# ─── Statistics ───────────────────────────────────────────────────────────────


def bin2(a: np.ndarray) -> np.ndarray:
    """2 × 2 mean binning of an H × W (× C) array, to match a half-resolution RAW frame."""
    h, w = (a.shape[0] // 2) * 2, (a.shape[1] // 2) * 2
    a = a[:h, :w].astype(np.float32)
    return 0.25 * (a[0::2, 0::2] + a[1::2, 0::2] + a[0::2, 1::2] + a[1::2, 1::2])


def roi_mask(shape: tuple[int, int], roi: ROI, scale: float = 1.0) -> np.ndarray:
    """Boolean mask of an (x, y, w, h) ROI given in full-resolution viewer pixels.

    At scale 0.5 (half-resolution RAW) the mask takes every cell the ROI touches: its
    end points are rounded outwards, as raw_cells does on the sensor.
    """
    x, y, w, h = roi
    x0, y0 = int(np.floor(x * scale)), int(np.floor(y * scale))
    x1, y1 = int(np.ceil((x + w) * scale)), int(np.ceil((y + h) * scale))
    m = np.zeros(shape, dtype=bool)
    m[y0:y1, x0:x1] = True
    return m


def frame_stats(
    frame: np.ndarray, masks: dict[str, np.ndarray], sat: float, saturated=None, hist=()
) -> dict:
    """Mean of each channel inside each mask, and the fraction of saturated pixels.

    Every pixel of the mask counts, dark ones included: the 2025 code averaged only
    non-zero pixels, which drops genuinely black pixels of the electrode. `saturated`
    (a boolean image) replaces the `sat` threshold when given: RAW frames pass the
    per-site saturation of their cells, which the merged greens would hide.
    """
    out = {}
    for name, m in masks.items():
        px = frame[m]
        for k, ch in enumerate("RGB"):
            out[f"{name}_{ch}"] = float(px[:, k].mean())
        hit = saturated[m] if saturated is not None else np.any(px >= sat, axis=1)
        out[f"{name}_sat"] = float(np.mean(hit))
        if name in hist and frame.dtype == np.uint8:
            out[f"{name}{HIST}"] = code_histogram(px)
    return out


def _check_mask(mask: np.ndarray, shape: tuple[int, int], name: str) -> None:
    """Raise ValueError unless a boolean ROI mask has the frame's shape and selects pixels."""
    if mask.shape != tuple(shape):
        raise ValueError(
            f"region '{name}': mask of shape {mask.shape} does not match the frame "
            f"({shape[1]} × {shape[0]} px)"
        )
    if not np.any(mask):
        raise ValueError(f"region '{name}': the mask selects no pixel")


def _extract_masks(source, rois, max_frames=None, progress=None, hist=()):
    """Slow path for arbitrary boolean masks: whole frames, one at a time."""
    raw = isinstance(source, RawSequence)
    sat = RAW_SAT if raw else 254.5
    frames = source.frames() if raw else ((t, f, None) for t, f in source)
    masks = None
    rows = []
    for k, (t, frame, saturated) in enumerate(frames):
        if masks is None:
            scale = 0.5 if raw else 1.0
            full = (round(frame.shape[0] / scale), round(frame.shape[1] / scale))
            masks = {}
            for name, r in rois.items():
                if isinstance(r, np.ndarray):
                    _check_mask(r, full, name)
                    # RAW: every cell the mask touches, as for rectangles.
                    masks[name] = bin2(r.astype(np.float32)) > 0 if raw else r.astype(bool)
                else:
                    images.check_roi(tuple(r), (full[1], full[0]), f"region '{name}'")
                    masks[name] = roi_mask(frame.shape[:2], tuple(int(v) for v in r), scale)
        rows.append({"t_s": t, **frame_stats(frame, masks, sat, saturated, hist)})
        if progress is not None:
            progress(k)
        if max_frames and k + 1 >= max_frames:
            break
    return pd.DataFrame(rows)


# ─── Fast extraction: rectangles only, cropped, in parallel ──────────────────
#
# Profiled on a 1088 × 1920 HEVC video and 1080 × 1920 DNG frames (Dec 2026): decoding
# took 30 ms/frame (HEVC) and 77 ms/frame (DNG unpacking) on one core, and the old path
# added 20 ms (video) and 86 ms (RAW) converting whole frames that the ROIs barely use.
# Here only the ROI crops are touched (RAW straight from the Bayer mosaic), and frames are
# shared among processes: DNG frames are independent; a video is cut into segments, each
# opened at its first frame (OpenCV's seek was checked frame-exact on these HEVC files).


def default_workers() -> int:
    """Processes for frame reading: all cores but two, at most 12."""
    return max(1, min((os.cpu_count() or 2) - 2, 12))


HIST = "_hist"  # column suffix: (3, 256) code histogram of a region, R, G, B


def code_histogram(rgb_px: np.ndarray) -> np.ndarray:
    """(3, 256) counts of each 8-bit code in each channel of (n, 3) RGB pixels.

    Kept for the regions whose mean must be taken in linear light (audit #6): an
    encoded code is decoded first and averaged after, which the histogram allows once
    the curve is known, without keeping the pixels.
    """
    px = np.asarray(rgb_px).reshape(-1, 3)
    dtype = np.uint16 if px.shape[0] < 65536 else np.uint32
    return np.stack([np.bincount(px[:, j], minlength=256) for j in range(3)]).astype(dtype)


def _encoded_crop_stats(bgr: np.ndarray, rois: dict, hist=()) -> dict:
    """Channel means (codes 0-255) and saturated fraction of each ROI of a BGR frame;
    for the regions named in `hist`, also their code histogram (see code_histogram).
    A Masked region counts only the pixels of its mask."""
    out = {}
    for name, r in rois.items():
        x, y, w, h = r.rect if isinstance(r, Masked) else r
        if x < 0 or y < 0 or w <= 0 or h <= 0 or x + w > bgr.shape[1] or y + h > bgr.shape[0]:
            images.check_roi((x, y, w, h), (bgr.shape[1], bgr.shape[0]), f"region '{name}'")
        crop = bgr[y : y + h, x : x + w]
        c = crop[r.mask] if isinstance(r, Masked) else crop.reshape(-1, 3)
        m = c.mean(axis=0)
        out[f"{name}_R"], out[f"{name}_G"], out[f"{name}_B"] = float(m[2]), float(m[1]), float(m[0])
        out[f"{name}_sat"] = float(np.mean((c >= 255).any(axis=1)))
        if name in hist:
            out[f"{name}{HIST}"] = code_histogram(c[:, ::-1])
    return out


def _raw_crop_stats(raw, rois: dict[str, ROI]) -> dict:
    """Linear R, G, B means of each ROI straight from the Bayer mosaic.

    Same numbers as averaging raw_to_half_rgb over the ROI: each viewer ROI is mapped to
    the sensor cells it touches (raw_cells), black-subtracted and divided by each site's
    (white − black); G is the mean of both green sites. The saturated fraction counts
    cells with any site at RAW_SAT of its own full scale.
    """
    bayer = raw.raw_image_visible
    colors = raw.raw_colors_visible
    black, white = (v.astype(np.float32) for v in images.raw_levels(raw))
    letter = _channel_of(raw)
    out = {}
    half = None
    for name, roi in rois.items():
        if isinstance(roi, Masked):
            # A mask needs the oriented half-resolution image: every cell it touches.
            if half is None:
                half = raw_to_half_rgb(raw, saturation=True)
            rgb, sat = half
            full = roi.full((2 * rgb.shape[0], 2 * rgb.shape[1]))
            m = bin2(full.astype(np.float32)) > 0
            px = rgb[m]
            for k, c in enumerate("RGB"):
                out[f"{name}_{c}"] = float(px[:, k].mean())
            out[f"{name}_sat"] = float(np.mean(sat[m]))
            continue
        y0, y1, x0, x1 = raw_cells(raw, roi, name)
        cidx = colors[y0:y1, x0:x1]
        lin = (bayer[y0:y1, x0:x1].astype(np.float32) - black[cidx]) / (white[cidx] - black[cidx])
        ch = letter[cidx]
        for k, c in enumerate("RGB"):
            out[f"{name}_{c}"] = float(lin[ch == k].mean())
        out[f"{name}_sat"] = float(np.mean(_cell_max(lin) >= RAW_SAT))
    return out


def _raw_task(path: str, names: list[str], numbers: list[int], fps: float, rois) -> list[dict]:
    """Worker: statistics of a batch of DNG frames (folder or zip)."""
    import rawpy

    p = Path(path)
    z = zipfile.ZipFile(p) if p.suffix.lower() == ".zip" else None
    rows = []
    try:
        for n, k in zip(names, numbers, strict=True):
            src = io.BytesIO(z.read(n)) if z else str(p / n)
            with rawpy.imread(src) as raw:
                rows.append({"t_s": k / fps, **_raw_crop_stats(raw, rois)})
    finally:
        if z:
            z.close()
    return rows


def _video_task(path: str, start: int, stop: int | None, rois, hist=()) -> list[dict]:
    """Worker: statistics of every video frame from `start` (as OpenCV seeks to it) to
    `stop` (None = to the end). Rows carry the nominal frame index in '_k'; the caller
    corrects it, because OpenCV's seek can land a frame off (see extract)."""
    import cv2

    cv2.setNumThreads(1)
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
    if start:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    rows, k = [], start
    try:
        while stop is None or k < stop:
            ok, bgr = cap.read()
            if not ok:
                break
            rows.append({"_k": k, **_encoded_crop_stats(bgr, rois, hist)})
            k += 1
    finally:
        cap.release()
    return rows


# Frames each video segment reads before its own start, to find where the seek landed.
SEEK_OVERLAP = 20
# Shortest video segment given to one process: each segment first decodes back to a keyframe.
MIN_SEGMENT = 300
# Jobs with this many frames or fewer are read in this process.
SEQUENTIAL_BELOW = 120
SEEK_SEARCH = 4
# Below this mean |difference| two overlaps count as identical (codes 0-255).
SEEK_EXACT = 1e-6
# The best shift must beat every other by this factor, or the alignment is ambiguous.
SEEK_MARGIN = 2.0


class SeekAmbiguous(RuntimeError):
    """A segment's overlap does not establish where its seek landed."""


def _seek_shift(prev: dict, head: list[dict], cols: list[str]) -> int:
    """The shift that aligns a segment's overlap rows `head` with the previous rows.

    Only an unambiguous match is accepted: the best shift's mean difference must be
    below every other shift's by SEEK_MARGIN (or exactly zero when it is the only shift
    with enough overlap). Identical overlaps (a static scene, constant statistics) match
    every shift equally and raise SeekAmbiguous instead of picking one. Shifts are
    tried from zero outwards, so an exact tie never moves frames.
    """
    errs = {}
    for sh in sorted(range(-SEEK_SEARCH, SEEK_SEARCH + 1), key=lambda v: (abs(v), v)):
        d = [
            np.abs(np.array([r[c] for c in cols]) - prev[r["_k"] + sh]).mean()
            for r in head
            if r["_k"] + sh in prev
        ]
        if len(d) >= SEEK_OVERLAP // 2:
            errs[sh] = float(np.mean(d))
    if not errs:
        raise SeekAmbiguous("the overlap with the previous segment is too short")
    best = min(errs, key=lambda v: errs[v])  # first minimum: zero wins exact ties
    others = [e for v, e in errs.items() if v != best]
    if not np.isfinite(errs[best]):
        raise SeekAmbiguous("the overlap statistics are not finite")
    if others:
        if min(others) <= SEEK_MARGIN * errs[best] + SEEK_EXACT:
            raise SeekAmbiguous(
                f"shift {best:+d} matches with mean difference {errs[best]:.3g}, another "
                f"shift with {min(others):.3g}"
            )
    elif errs[best] > SEEK_EXACT:
        raise SeekAmbiguous("a single candidate shift that does not match exactly")
    return best


def _stitch(segments: list[tuple[int, list[dict]]]) -> list[dict]:
    """Join video segments, correcting each one's frame indices on its overlap.

    OpenCV seeks by timestamp: in a MotionCam HEVC file with repeated timestamps it
    landed one frame late from frame 650 on (Dec 2026, video 019), in another file it was
    exact. Each segment after the first starts SEEK_OVERLAP frames early; those frames
    are matched against the previous segment (already corrected, the first one starts at
    0 and needs no seek) over shifts of ±SEEK_SEARCH, and the shift is applied only when
    the match is unambiguous (_seek_shift). Otherwise SeekAmbiguous is raised, and
    extract reads the video again in one continuous pass.
    """
    segments = sorted(segments, key=lambda s: s[0])
    out = list(segments[0][1])
    for start, rows in segments[1:]:
        if not rows:
            continue
        cols = [c for c in rows[0] if c != "_k" and not c.endswith(("_sat", HIST))]
        prev = {r["_k"]: np.array([r[c] for c in cols]) for r in out[-3 * SEEK_OVERLAP :]}
        head = [r for r in rows if r["_k"] < start]
        best = _seek_shift(prev, head, cols)
        last = out[-1]["_k"] if out else -1
        for r in rows:
            k = r["_k"] + best
            if k > last:
                out.append({**r, "_k": k})
    return out


def _check_rects(source, rects: dict[str, ROI]) -> None:
    """Raise ValueError, naming the region, for a ROI outside the source's viewer image."""
    if isinstance(source, RawSequence):
        import rawpy

        names = source._names()
        if not names:
            raise ValueError(f"{Path(source.path).name}: no DNG frames")
        with rawpy.imread(source._bytes(names[0])) as raw:
            for name, r in rects.items():
                raw_cells(raw, r, name)
        return
    info = source.info()
    for name, r in rects.items():
        images.check_roi(r, (info["width"], info["height"]), f"region '{name}'")


def extract(
    source,
    rois: dict[str, ROI | np.ndarray],
    max_frames: int | None = None,
    progress=None,
    workers: int | None = None,
    hist=(),
):
    """Per-frame statistics of every ROI as a DataFrame (one row per frame kept).

    rois: name → (x, y, w, h) in full-resolution viewer pixels (fast, parallel path), or
    boolean masks of the full-resolution frame (slow path). Encoded video gives codes
    0-255; RAW gives linear values with 1 = sensor saturation. progress(k) is called as
    work completes, with k the number of frames done minus one. workers = 1 runs
    everything in this process. Encoded video also gives, for the regions named in
    `hist`, a '<name>_hist' column of code histograms (code_histogram); RAW is linear
    and needs none.
    """
    hist = frozenset(hist) if not isinstance(source, RawSequence) else frozenset()
    if any(isinstance(r, np.ndarray) for r in rois.values()):
        return _extract_masks(source, rois, max_frames, progress, hist)
    for name, r in rois.items():
        if isinstance(r, Masked):
            continue
        if len(r) != 4 or not all(np.isfinite(float(v)) and float(v) == int(v) for v in r):
            raise ValueError(f"region '{name}': ROI {tuple(r)} must be four whole numbers")
    rects = {k: (r if isinstance(r, Masked) else tuple(int(v) for v in r)) for k, r in rois.items()}
    _check_rects(source, {k: (r.rect if isinstance(r, Masked) else r) for k, r in rects.items()})
    workers = workers or default_workers()
    path = str(source.path)
    if isinstance(source, RawSequence):
        pairs = list(zip(source._names(), source.frame_numbers(), strict=True))[:: source.stride]
        if max_frames:
            pairs = pairs[:max_frames]
        size = max(8, min(48, len(pairs) // (4 * workers) or 8))
        tasks = [
            (_raw_task, (path, [n for n, _ in c], [k for _, k in c], source.fps, rects), len(c))
            for c in (pairs[i : i + size] for i in range(0, len(pairs), size))
        ]
    else:
        stride = source.stride
        n = source.info()["frames"]
        stop = min(n, max_frames * stride) if max_frames else n
        # Segments of at least 300 frames: each one first decodes back to a keyframe.
        n_seg = max(1, min(4 * workers, stop // MIN_SEGMENT))
        edges = np.linspace(0, stop, n_seg + 1).astype(int)
        tasks = []
        for i in range(n_seg):
            a, b = int(edges[i]), int(edges[i + 1])
            # The container's frame count can be short: the last segment reads to the end.
            last = None if (i == n_seg - 1 and not max_frames) else b
            begin = max(0, a - SEEK_OVERLAP) if i else 0
            # Every frame is read (decoding dominates); the stride is applied afterwards.
            tasks.append(
                (_video_task, (path, begin, last, rects, hist), len(range(a, b, stride)), a)
            )
    total = sum(t[2] for t in tasks)
    results, done = [], 0

    def run_here():
        nonlocal done
        for task in tasks:
            results.append((task[3] if len(task) > 3 else 0, task[0](*task[1])))
            done += task[2]
            if progress is not None:
                progress(done - 1)

    # Starting processes costs about a second each on Windows: not worth it for a few frames.
    if workers == 1 or len(tasks) == 1 or total <= SEQUENTIAL_BELOW:
        run_here()
    else:
        from concurrent.futures import ProcessPoolExecutor, as_completed
        from concurrent.futures.process import BrokenProcessPool

        try:
            with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as pool:
                futs = {pool.submit(t[0], *t[1]): t for t in tasks}
                for f in as_completed(futs):
                    t = futs[f]
                    results.append((t[3] if len(t) > 3 else 0, f.result()))
                    done += t[2]
                    if progress is not None:
                        progress(done - 1)
        except (BrokenProcessPool, OSError) as exc:
            # Worker processes cannot start in some contexts (Windows, code run from stdin
            # or an interactive session without a main module): read in this process.
            warnings.warn(
                f"parallel frame reading unavailable ({exc!r}); reading sequentially",
                RuntimeWarning,
                stacklevel=2,
            )
            results.clear()
            done = 0
            run_here()
    if isinstance(source, RawSequence):
        rows = [r for _, rs in results for r in rs]
    else:
        fps = source.info()["fps"] or 30.0
        try:
            stitched = _stitch(results)
        except SeekAmbiguous as exc:
            # Where a seek landed cannot be told from the frames: decode from the start.
            warnings.warn(
                f"video segments could not be aligned ({exc}); reading the video in one pass",
                RuntimeWarning,
                stacklevel=2,
            )
            stitched = _video_task(path, 0, stop if max_frames else None, rects, hist)
        rows = [
            {"t_s": r["_k"] / fps, **{k: v for k, v in r.items() if k != "_k"}}
            for r in stitched
            if r["_k"] % source.stride == 0
        ]
    df = pd.DataFrame(rows).sort_values("t_s").reset_index(drop=True)
    if max_frames:
        df = df.iloc[:max_frames]
    return df
