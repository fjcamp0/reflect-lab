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
import os
import re
import warnings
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


def _extract_masks(source, rois, max_frames=None, progress=None):
    """Slow path for arbitrary boolean masks: whole frames, one at a time."""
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


def _encoded_crop_stats(bgr: np.ndarray, rois: dict[str, ROI]) -> dict:
    """Channel means (codes 0-255) and saturated fraction of each ROI of a BGR frame."""
    out = {}
    for name, (x, y, w, h) in rois.items():
        c = bgr[y : y + h, x : x + w]
        m = c.reshape(-1, 3).mean(axis=0)
        out[f"{name}_R"], out[f"{name}_G"], out[f"{name}_B"] = float(m[2]), float(m[1]), float(m[0])
        out[f"{name}_sat"] = float(np.mean((c >= 255).any(axis=2)))
    return out


def _raw_crop_stats(raw, rois: dict[str, ROI]) -> dict:
    """Linear R, G, B means of each ROI straight from the Bayer mosaic.

    Same numbers as averaging raw_to_half_rgb over the ROI: each viewer ROI is mapped to
    sensor coordinates (images.viewer_roi_to_bayer), snapped to whole 2 × 2 cells, black-
    subtracted and divided by (white − black); G is the mean of both green sites. The
    saturated fraction counts cells with any site at 99.9 % of full scale.
    """
    from reflectlab import images

    bayer = raw.raw_image_visible
    colors = raw.raw_colors_visible
    desc = raw.color_desc.decode("ascii") if raw.color_desc else "RGBG"
    black = np.asarray(raw.black_level_per_channel, dtype=np.float32)
    white = float(raw.white_level)
    flip = int(raw.sizes.flip)
    H, W = bayer.shape
    letter = np.array([{"R": 0, "G": 1, "B": 2}[desc[i]] for i in range(4)])
    out = {}
    for name, roi in rois.items():
        bx, by, bw, bh = images.viewer_roi_to_bayer(tuple(roi), flip, (H, W))
        x0, y0 = max(0, (bx // 2) * 2), max(0, (by // 2) * 2)
        x1, y1 = min(W, ((bx + bw + 1) // 2) * 2), min(H, ((by + bh + 1) // 2) * 2)
        b = bayer[y0:y1, x0:x1].astype(np.float32)
        cidx = colors[y0:y1, x0:x1]
        lin = (b - black[cidx]) / (white - black[cidx])
        ch = letter[cidx]
        for k, c in enumerate("RGB"):
            out[f"{name}_{c}"] = float(lin[ch == k].mean())
        h2, w2 = lin.shape[0] // 2, lin.shape[1] // 2
        cells = lin[: 2 * h2, : 2 * w2].reshape(h2, 2, w2, 2).max(axis=(1, 3))
        out[f"{name}_sat"] = float(np.mean(cells >= 0.999))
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


def _video_task(path: str, start: int, stop: int | None, rois) -> list[dict]:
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
            rows.append({"_k": k, **_encoded_crop_stats(bgr, rois)})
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


def _stitch(segments: list[tuple[int, list[dict]]]) -> list[dict]:
    """Join video segments, correcting each one's frame indices on its overlap.

    OpenCV seeks by timestamp: in a MotionCam HEVC file with repeated timestamps it
    landed one frame late from frame 650 on (Dec 2026, video 019), in another file it was
    exact. Each segment after the first starts SEEK_OVERLAP frames early; those frames
    are matched against the previous segment (already corrected, the first one starts at
    0 and needs no seek) over shifts of ±SEEK_SEARCH, and the best shift is applied.
    """
    segments = sorted(segments, key=lambda s: s[0])
    out = list(segments[0][1])
    for start, rows in segments[1:]:
        if not rows:
            continue
        cols = [c for c in rows[0] if c != "_k" and not c.endswith("_sat")]
        prev = {r["_k"]: np.array([r[c] for c in cols]) for r in out[-3 * SEEK_OVERLAP :]}
        head = [r for r in rows if r["_k"] < start]
        best, best_err = 0, np.inf
        for sh in range(-SEEK_SEARCH, SEEK_SEARCH + 1):
            d = [
                np.abs(np.array([r[c] for c in cols]) - prev[r["_k"] + sh]).mean()
                for r in head
                if r["_k"] + sh in prev
            ]
            if len(d) >= SEEK_OVERLAP // 2 and np.mean(d) < best_err:
                best, best_err = sh, float(np.mean(d))
        last = out[-1]["_k"] if out else -1
        for r in rows:
            k = r["_k"] + best
            if k > last:
                out.append({**r, "_k": k})
    return out


def extract(
    source,
    rois: dict[str, ROI | np.ndarray],
    max_frames: int | None = None,
    progress=None,
    workers: int | None = None,
):
    """Per-frame statistics of every ROI as a DataFrame (one row per frame kept).

    rois: name → (x, y, w, h) in full-resolution viewer pixels (fast, parallel path), or
    boolean masks of the full-resolution frame (slow path). Encoded video gives codes
    0-255; RAW gives linear values with 1 = sensor saturation. progress(k) is called as
    work completes, with k the number of frames done minus one. workers = 1 runs
    everything in this process.
    """
    if any(isinstance(r, np.ndarray) for r in rois.values()):
        return _extract_masks(source, rois, max_frames, progress)
    rects = {k: tuple(int(v) for v in r) for k, r in rois.items()}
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
            tasks.append((_video_task, (path, begin, last, rects), len(range(a, b, stride)), a))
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
        rows = [
            {"t_s": r["_k"] / fps, **{k: v for k, v in r.items() if k != "_k"}}
            for r in _stitch(results)
            if r["_k"] % source.stride == 0
        ]
    df = pd.DataFrame(rows).sort_values("t_s").reset_index(drop=True)
    if max_frames:
        df = df.iloc[:max_frames]
    return df
