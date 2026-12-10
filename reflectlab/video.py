"""
video.py — frame sources and per-frame ROI statistics, streamed.

Two kinds of source, one interface (iterate → (time_s, frame)):

- EncodedVideo: MP4/MOV/AVI through OpenCV. Frames are 8-bit encoded RGB, as the
  app wrote them. Nothing is decoded to linear here: that is transfer.py's job, and
  it depends on what was fitted.
- RawSequence: a DNG sequence (folder or zip), as MotionCam and similar apps record
  "RAW video". Each frame becomes a linear half-resolution RGB image straight from
  the Bayer mosaic — R, mean of the two G, B, black-subtracted, no demosaicing, no
  white balance, no colour matrix — rotated to the orientation a viewer shows. Half
  resolution keeps every value a sensor measurement and lets the frame be compared
  pixel for pixel with the encoded video after a 2 × 2 binning.

Nothing keeps frames in memory: statistics are computed as frames go by. (The 2025
Tecnalia code stored a float copy of every frame, about 8 GB for a 1000-frame 1080p
video.)

Inputs:  paths; ROIs as (x, y, w, h) in viewer pixels of the full-resolution frame,
         or boolean masks of the frame's shape.
Outputs: frames; pandas DataFrames of statistics.
"""

from __future__ import annotations

import io
import re
import zipfile
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROI = tuple[int, int, int, int]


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


def _rotate_to_viewer(a: np.ndarray, flip: int) -> np.ndarray:
    """Rotate a sensor-oriented array as LibRaw's flip value says a viewer shows it."""
    if flip == 3:
        return a[::-1, ::-1]
    if flip == 5:  # 90° CCW
        return np.rot90(a, 1)
    if flip == 6:  # 90° CW
        return np.rot90(a, -1)
    return a


def raw_to_half_rgb(raw) -> np.ndarray:
    """Linear half-resolution RGB (float, sensor units / white level) from a rawpy object.

    Each 2 × 2 Bayer cell gives one pixel: its R, the mean of its two G, its B,
    black-subtracted and divided by (white − black), so 1.0 is sensor saturation.
    """
    bayer = raw.raw_image_visible.astype(np.float32)
    colors = raw.raw_colors_visible
    desc = raw.color_desc.decode("ascii") if raw.color_desc else "RGBG"
    black = np.asarray(raw.black_level_per_channel, dtype=np.float32)
    white = float(raw.white_level)
    h, w = (bayer.shape[0] // 2) * 2, (bayer.shape[1] // 2) * 2
    bayer, colors = bayer[:h, :w], colors[:h, :w]
    lin = (bayer - black[colors]) / (white - black[colors])
    out = np.zeros((h // 2, w // 2, 3), dtype=np.float32)
    count = np.zeros((h // 2, w // 2, 3), dtype=np.float32)
    for dy in (0, 1):
        for dx in (0, 1):
            # The colour of a Bayer position is the same in every 2 × 2 cell.
            ch = {"R": 0, "G": 1, "B": 2}[desc[int(colors[dy, dx])]]
            out[:, :, ch] += lin[dy::2, dx::2]
            count[:, :, ch] += 1
    out /= np.maximum(count, 1)
    return np.ascontiguousarray(_rotate_to_viewer(out, int(raw.sizes.flip)))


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
        import rawpy

        names = self._names()
        numbers = self.frame_numbers()
        p = Path(self.path)
        z = zipfile.ZipFile(p) if p.suffix.lower() == ".zip" else None
        try:
            for n, k in list(zip(names, numbers, strict=True))[:: self.stride]:
                src = io.BytesIO(z.read(n)) if z else str(p / n)
                with rawpy.imread(src) as raw:
                    yield k / self.fps, raw_to_half_rgb(raw)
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
    """Boolean mask of an (x, y, w, h) ROI given in full-resolution viewer pixels."""
    x, y, w, h = (int(round(v * scale)) for v in roi)
    m = np.zeros(shape, dtype=bool)
    m[y : y + h, x : x + w] = True
    return m


def frame_stats(frame: np.ndarray, masks: dict[str, np.ndarray], sat: float) -> dict:
    """Mean of each channel inside each mask, and the fraction of saturated pixels.

    Every pixel of the mask counts, dark ones included: the 2025 code averaged only
    non-zero pixels, which drops genuinely black pixels of the electrode.
    """
    out = {}
    for name, m in masks.items():
        px = frame[m]
        for k, ch in enumerate("RGB"):
            out[f"{name}_{ch}"] = float(px[:, k].mean())
        out[f"{name}_sat"] = float(np.mean(np.any(px >= sat, axis=1)))
    return out


def extract(
    source,
    rois: dict[str, ROI | np.ndarray],
    max_frames: int | None = None,
    progress=None,
):
    """Per-frame statistics of every ROI as a DataFrame (one row per frame kept).

    rois: name → (x, y, w, h) in full-resolution viewer pixels, or a boolean mask of
    the full-resolution frame. RawSequence frames are half resolution; ROIs and masks
    are scaled to them. progress(k) is called after each frame, if given.
    """
    raw = isinstance(source, RawSequence)
    sat = 0.999 if raw else 254.5
    masks = None
    rows = []
    for k, (t, frame) in enumerate(source):
        if masks is None:
            scale = 0.5 if raw else 1.0
            masks = {}
            for name, r in rois.items():
                if isinstance(r, np.ndarray):
                    masks[name] = bin2(r.astype(np.float32)) > 0.5 if raw else r.astype(bool)
                else:
                    masks[name] = roi_mask(frame.shape[:2], r, scale)
        rows.append({"t_s": t, **frame_stats(frame, masks, sat)})
        if progress is not None:
            progress(k)
        if max_frames and k + 1 >= max_frames:
            break
    return pd.DataFrame(rows)
