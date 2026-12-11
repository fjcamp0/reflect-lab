"""
maps.py — per-pixel maps between two states of the electrode, and the electrode mask
suggested from them.

dod_map: ΔOD = log10(R_A / R_B) at every pixel, per channel (R, G, B) and in Y, between two
plateaus (bleached A, coloured B), each averaged over several frames. Every pixel is
decoded before anything is averaged (audit #6): an encoded code goes through the curve of
its own state, then frames and pixels are averaged in linear reflectance. Resolution: RAW
at half resolution (one value per 2 × 2 Bayer cell), encoded video and photos binned 2 × 2
after decoding, so the two kinds give maps of the same size.

suggest_mask: Otsu threshold on a ΔOD map, then the largest connected region, holes
filled, a light opening and closing. A suggestion: the app shows it and the user accepts,
adjusts or ignores it.

Selection bias. A mask built from the response and then used to measure that response
favours pixels whose noise went the right way, and inflates CR and speeds. Two remedies:
'geometry' keeps the filled outline of the suggestion and every pixel inside it, whatever
it did; 'first cycle' builds the mask on the first cycle and measures the later ones only
(the caller drops the first cycle's steps). See bias_controlled_mask.

Masks are stored in a configuration as run-length codes of their bounding box
(mask_to_spec / mask_from_spec), so a YAML file carries them.

Inputs:  a Config and two pipeline.State; ΔOD maps.
Outputs: DodMap; boolean masks at map and full resolution.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import ndimage

from reflectlab import colour, images, pipeline, stills, video

CHANNELS = ("R", "G", "B", "Y")


@dataclass
class DodMap:
    """ΔOD between two states at every map pixel."""

    dod: np.ndarray  # (h, w, 4): R, G, B, Y
    R_a: np.ndarray  # (h, w, 3) reflectance of state A, reference units
    R_b: np.ndarray  # (h, w, 3) state B
    scale: float  # full-resolution viewer pixels per map pixel
    labels: tuple[str, str]
    frames: dict = field(default_factory=dict)  # label → frames or photo averaged
    warnings: list[str] = field(default_factory=list)

    def channel(self, c: str) -> np.ndarray:
        """The ΔOD map of one channel ('R', 'G', 'B' or 'Y')."""
        return self.dod[..., CHANNELS.index(c)]


# ─── Frames of one state, decoded ─────────────────────────────────────────────


def _encoded_frames(cfg: pipeline.Config, state: pipeline.State, n_avg: int):
    """RGB uint8 frames of a frame state, in the order state_samples reads them."""
    import cv2

    cap = cv2.VideoCapture(str(cfg.source))
    lo = max(0, state.frame - n_avg)
    cap.set(cv2.CAP_PROP_POS_FRAMES, lo)
    try:
        for _ in range(lo, state.frame + n_avg + 1):
            ok, bgr = cap.read()
            if not ok:
                break
            yield cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    finally:
        cap.release()


def _decode_encoded(rgb: np.ndarray, fit, full: float) -> np.ndarray:
    """Decode an encoded image pixel by pixel (a table for 8-bit), then bin it 2 × 2."""
    if rgb.dtype == np.uint8:
        lut = fit.decode(np.repeat((np.arange(256) / 255.0)[:, None], 3, axis=1))
        lin = np.stack([lut[rgb[..., j], j] for j in range(3)], axis=-1)
    else:
        lin = fit.decode(rgb.reshape(-1, 3) / full).reshape(rgb.shape)
    return video.bin2(lin.astype(np.float32))


def _state_images(cfg: pipeline.Config, state: pipeline.State, cal, n_avg: int):
    """Mean reflectance image of one state: each frame decoded, gain-corrected, averaged."""
    acc, n, used = None, 0, []
    if state.path:
        p = Path(state.path)
        if stills.is_raw(p):
            import rawpy

            with rawpy.imread(str(p)) as raw:
                imgs = [cal.fit.decode(video.raw_to_half_rgb(raw))]
        else:
            rgb, depth = images.read_rgb(p)
            imgs = [_decode_encoded(rgb, cal.fit, 65535.0 if depth == 16 else 255.0)]
        used = [p.name]
    else:
        src = pipeline.open_source(cfg)
        if isinstance(src, video.RawSequence):
            names = src._names()
            lo, hi = max(0, state.frame - n_avg), min(len(names), state.frame + n_avg + 1)
            imgs = (cal.fit.decode(src.read(names[i])) for i in range(lo, hi))
            used = list(range(lo, hi))
        else:
            imgs = (_decode_encoded(f, cal.fit, 255.0) for f in _encoded_frames(cfg, state, n_avg))
            lo = max(0, state.frame - n_avg)
    for k, D in enumerate(imgs):
        g, o = cal.gains[min(k, len(cal.gains) - 1)], cal.offsets[min(k, len(cal.gains) - 1)]
        R = (np.asarray(D, np.float64) - o) / g
        acc = R if acc is None else acc + R
        n += 1
    if not n:
        raise ValueError(f"{state.label}: no frame could be read for the map")
    if not state.path and not used:
        used = list(range(lo, lo + n))
    return acc / n, used


def dod_map(cfg: pipeline.Config, a: pipeline.State, b: pipeline.State, n_avg: int = 5) -> DodMap:
    """Per-pixel ΔOD = log10(R_A / R_B) between two states, per channel and in Y.

    Each state is calibrated on its own tiles, as in pipeline.two_states, and its frames
    are decoded pixel by pixel with that state's curve and gains before they are
    averaged. Pixels darker than 1e-4 in either state are left out (NaN).
    """
    out, frames, warns = {}, {}, []
    for st in (a, b):
        samples, cal, _ = pipeline.state_calibration(cfg, st, n_avg)
        out[st.label], frames[st.label] = _state_images(cfg, st, cal, n_avg)
        warns += cal.fit.warnings
    Ra, Rb = out[a.label], out[b.label]
    if Ra.shape != Rb.shape:
        raise ValueError(
            f"the two states give images of different sizes: {Ra.shape} and {Rb.shape}"
        )
    floor = 1e-4
    with np.errstate(divide="ignore", invalid="ignore"):
        rgb = np.log10(Ra / Rb)
        Y = np.log10(colour.luminance(Ra) / colour.luminance(Rb))
    dod = np.concatenate([rgb, Y[..., None]], axis=-1)
    bad = (Ra.min(axis=-1) < floor) | (Rb.min(axis=-1) < floor)
    dod[bad] = np.nan
    return DodMap(dod.astype(np.float32), Ra.astype(np.float32), Rb.astype(np.float32), 2.0,
                  (a.label, b.label), frames, warns)  # fmt: skip


# ─── Suggested mask ───────────────────────────────────────────────────────────


def otsu_threshold(values: np.ndarray, bins: int = 256) -> float:
    """Otsu's threshold of finite values: the cut that maximises between-class variance."""
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if v.size < 2 or np.ptp(v) == 0:
        raise ValueError("the map has no contrast to threshold")
    hist, edges = np.histogram(v, bins=bins)
    centres = 0.5 * (edges[:-1] + edges[1:])
    w0 = np.cumsum(hist)
    w1 = w0[-1] - w0
    m0 = np.cumsum(hist * centres)
    mu0 = m0 / np.maximum(w0, 1)
    mu1 = (m0[-1] - m0) / np.maximum(w1, 1)
    between = w0 * w1 * (mu0 - mu1) ** 2
    return float(edges[int(np.argmax(between[:-1])) + 1])


def _largest(mask: np.ndarray) -> np.ndarray:
    lab, n = ndimage.label(mask)
    if n == 0:
        return mask
    sizes = ndimage.sum(mask, lab, range(1, n + 1))
    return lab == (int(np.argmax(sizes)) + 1)


def suggest_mask(dod: np.ndarray, within: np.ndarray | None = None, open_px: int = 1) -> dict:
    """Electrode mask suggested from a ΔOD map (map resolution).

    Otsu threshold on the map (inside `within`, if given: e.g. the electrode's rectangle
    grown by a margin), then the largest connected region, holes filled, an opening and a
    closing of `open_px` pixels. The sign is taken from the map: if most of it changed
    negatively the threshold keeps the low side.

    Returns {'mask', 'threshold', 'sign', 'pixel_wise'}: 'pixel_wise' is the thresholded
    map before cleaning, kept to show what pixel-wise selection would take.
    """
    d = np.asarray(dod, float).copy()
    if within is not None:
        d[~within] = np.nan
    sign = 1.0 if np.nanmedian(np.abs(d)) == 0 or np.nansum(d) >= 0 else -1.0
    d = sign * d
    thr = otsu_threshold(d)
    sel = np.nan_to_num(d, nan=-np.inf) > thr
    st = ndimage.generate_binary_structure(2, 1)
    m = _largest(sel)
    m = ndimage.binary_fill_holes(m)
    if open_px:
        m = ndimage.binary_opening(m, st, iterations=open_px)
        m = ndimage.binary_closing(m, st, iterations=open_px)
        m = ndimage.binary_fill_holes(_largest(m))
    return {"mask": m, "threshold": sign * thr, "sign": sign, "pixel_wise": sel}


BIAS_STRATEGIES = ("geometry", "first cycle", "none")


def bias_controlled_mask(suggestion: dict, strategy: str = "geometry") -> np.ndarray:
    """The mask to measure with, under a selection-bias strategy.

    'geometry': the filled outline of the suggestion, made convex, so every pixel inside the
    electrode's outline counts, whatever its own response. 'first cycle' and 'none' return
    the cleaned suggestion: with 'first cycle' the caller must build it from the first
    cycle and measure the later cycles only (see later_steps).
    """
    if strategy not in BIAS_STRATEGIES:
        raise ValueError(f"strategy must be one of {BIAS_STRATEGIES}")
    m = suggestion["mask"]
    if strategy == "geometry":
        return convex_fill(m)
    return m


def convex_fill(mask: np.ndarray) -> np.ndarray:
    """The convex hull of a mask, filled: its outline, blind to what happens inside."""
    from scipy.spatial import ConvexHull, Delaunay

    ys, xs = np.nonzero(mask)
    if ys.size < 3:
        return mask.copy()
    pts = np.column_stack([xs, ys]).astype(float)
    # Pixel corners, so a one-pixel-wide shape still has an area.
    pts = np.concatenate([pts + d for d in ((-0.5, -0.5), (0.5, -0.5), (-0.5, 0.5), (0.5, 0.5))])
    hull = Delaunay(pts[ConvexHull(pts).vertices])
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    gy, gx = np.mgrid[y0:y1, x0:x1]
    inside = hull.find_simplex(np.column_stack([gx.ravel(), gy.ravel()])) >= 0
    out = np.zeros_like(mask, dtype=bool)
    out[y0:y1, x0:x1] = inside.reshape(gy.shape)
    return out | mask


def later_steps(steps, first_cycle_end_s: float):
    """The steps that start after the first cycle: for a mask built on the first cycle."""
    return steps[steps.t_switch_s > first_cycle_end_s] if "t_switch_s" in steps else steps


def to_full_resolution(mask: np.ndarray, scale: float, shape: tuple[int, int]) -> np.ndarray:
    """A map-resolution mask at full viewer resolution (nearest neighbour)."""
    k = int(round(scale))
    big = np.kron(mask.astype(np.uint8), np.ones((k, k), np.uint8)).astype(bool)
    out = np.zeros(shape, dtype=bool)
    h, w = min(shape[0], big.shape[0]), min(shape[1], big.shape[1])
    out[:h, :w] = big[:h, :w]
    return out


# ─── Masks in a configuration ─────────────────────────────────────────────────

mask_to_spec = video.mask_to_spec
mask_from_spec = video.mask_from_spec
