"""Regression tests for the Codex audit of version 1.0, group A2 (frame reading).

Findings #2, #16, #17, #18 and #19 of the audit report. Every RAW case uses a fake
rawpy object built in memory, so no DNG file is needed.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from reflectlab import images, transfer, video

# ─── A fake rawpy object ──────────────────────────────────────────────────────


class FakeRaw:
    """The part of rawpy.RawPy that reflect-lab reads: an RGGB mosaic."""

    def __init__(self, bayer, flip=0, black=0, white=1000, white_per_channel=None):
        self.raw_image_visible = np.asarray(bayer, dtype=np.uint16)
        H, W = self.raw_image_visible.shape
        cidx = np.empty((H, W), dtype=np.uint8)
        cidx[0::2, 0::2], cidx[0::2, 1::2] = 0, 1  # R, G
        cidx[1::2, 0::2], cidx[1::2, 1::2] = 3, 2  # G2, B
        self.raw_colors_visible = cidx
        self.color_desc = b"RGBG"
        self.black_level_per_channel = [black] * 4
        self.white_level = white
        self.camera_white_level_per_channel = white_per_channel
        self.sizes = SimpleNamespace(flip=flip, height=H, width=W)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _gradient(H, W):
    """A sensor whose every site holds a distinct value (row-major index + 10)."""
    return (np.arange(H * W).reshape(H, W) + 10).astype(np.uint16)


def _patch_rawpy(monkeypatch, frames: dict[str, FakeRaw]):
    """Make rawpy.imread return the fake frame whose name ends the path."""
    import rawpy

    def imread(src):
        return frames[Path(str(src)).name]

    monkeypatch.setattr(rawpy, "imread", imread)


class FakeSequence(video.RawSequence):
    """A RawSequence of fake frames, named frame-0.dng, frame-1.dng..."""

    def __init__(self, n):
        super().__init__(Path("fake_raw_dir"), fps=10.0)
        self._n = n

    def _names(self):
        return [f"frame-{k}.dng" for k in range(self._n)]


def _both_paths(monkeypatch, raw: FakeRaw, rois: dict) -> tuple[dict, dict]:
    """(fast cropped-path row, mask-path row) of one fake frame."""
    _patch_rawpy(monkeypatch, {"frame-0.dng": raw})
    seq = FakeSequence(1)
    fast = video.extract(seq, rois, workers=1).iloc[0].to_dict()
    # An unrelated boolean mask sends every ROI through the slow (mask) path.
    H, W = raw.raw_image_visible.shape
    H, W = (H // 2) * 2, (W // 2) * 2
    shape = (W, H) if raw.sizes.flip & 4 else (H, W)
    unrelated = np.zeros(shape, dtype=bool)
    unrelated[:2, :2] = True
    slow = video.extract(seq, {**rois, "other": unrelated}, workers=1).iloc[0].to_dict()
    return fast, slow


# ─── #2 · stitching ───────────────────────────────────────────────────────────


def _segments(n=600, starts=(0, 300), event=320, late=0):
    """Rows of video segments over a constant scene with one step at `event`.

    Each segment after the first starts SEEK_OVERLAP frames early; `late` frames is how
    far its seek overshoots (its labels then run `late` behind the true frames).
    """
    value = np.where(np.arange(n + 10) >= event, 1.0, 0.0)
    segs = []
    for i, a in enumerate(starts):
        b = starts[i + 1] if i + 1 < len(starts) else n
        begin = max(0, a - video.SEEK_OVERLAP) if i else 0
        off = late if i else 0
        rows = [{"_k": k, "WE_R": value[k + off], "WE_sat": 0.0} for k in range(begin, b - off)]
        segs.append((a, rows))
    return segs


def test_02_identical_overlap_does_not_shift_frames():
    """#2: a constant overlap gave shift −4: 600 frames became 596, frame 320 became 316."""
    try:
        out = video._stitch(_segments())
    except video.SeekAmbiguous:
        return  # refusing to guess is also correct: extract falls back to one pass
    ks = [r["_k"] for r in out]
    assert ks == list(range(600))
    assert [r["_k"] for r in out if r["WE_R"] == 1.0][0] == 320


def test_02_identical_overlap_is_reported_ambiguous():
    with pytest.raises(video.SeekAmbiguous):
        video._stitch(_segments())


def test_02_genuine_late_seek_is_still_corrected():
    """A varying overlap that landed one frame late is still realigned."""
    rng = np.random.default_rng(0)
    vals = rng.random(610)
    segs = []
    for i, (a, b) in enumerate([(0, 300), (300, 600)]):
        begin = a - video.SEEK_OVERLAP if i else 0
        off = 1 if i else 0
        rows = [{"_k": k, "WE_R": vals[k + off], "WE_sat": 0.0} for k in range(begin, b)]
        segs.append((a, rows))
    out = video._stitch(segs)
    assert [r["_k"] for r in out] == list(range(601))
    assert np.allclose([r["WE_R"] for r in out], vals[:601])


class _FakeVideo(video.EncodedVideo):
    def __init__(self, n):
        super().__init__(Path("fake.mp4"))
        self._n = n

    def info(self):
        return {"frames": self._n, "fps": 10.0, "width": 64, "height": 48}


def test_02_ambiguous_overlap_falls_back_to_one_pass(monkeypatch):
    """extract reads the video in one pass when the segments cannot be aligned, so the
    stride keeps the right frames and the event stays at frame 320."""
    n, event = 600, 320

    def fake_task(path, start, stop, rois, hist=()):
        # Every seek lands four frames late: what the old code assumed without evidence.
        late = 4 if start else 0
        stop = n if stop is None else stop
        return [
            {"_k": k, "WE_R": float(k + late >= event), "WE_G": 0.0, "WE_B": 0.0, "WE_sat": 0.0}
            for k in range(start, stop - late)
        ]

    monkeypatch.setattr(video, "_video_task", fake_task)
    monkeypatch.setattr(video, "MIN_SEGMENT", 100)
    src = _FakeVideo(n)
    src.stride = 2
    with pytest.warns(RuntimeWarning, match="one pass"):
        df = video.extract(src, {"WE": (0, 0, 4, 4)}, workers=1)
    assert len(df) == n // 2
    first = df.index[df["WE_R"] == 1.0][0]
    assert np.isclose(df["t_s"][first], event / 10.0)


class _FramesVideo(_FakeVideo):
    def __iter__(self):
        for k in range(self._n):
            yield k / 10.0, np.zeros((48, 64, 3), np.uint8)


# ─── #16 · one Bayer-cell convention in both RAW paths ────────────────────────

ODD_ROIS = [(3, 3, 3, 3), (1, 2, 1, 1), (5, 1, 4, 3), (0, 0, 1, 7)]


@pytest.mark.parametrize("flip", range(8))
@pytest.mark.parametrize("shape", [(12, 16), (13, 17)])
def test_16_fast_and_mask_paths_agree(monkeypatch, flip, shape):
    """#16: ROI (3, 3, 3, 3) gave R 0.33333 on one path and 0.20000 on the other."""
    raw = FakeRaw(_gradient(*shape), flip=flip, white=2000)
    rois = {f"r{i}": r for i, r in enumerate(ODD_ROIS)}
    fast, slow = _both_paths(monkeypatch, raw, rois)
    for name in rois:
        for c in "RGB":
            assert fast[f"{name}_{c}"] == pytest.approx(slow[f"{name}_{c}"], rel=1e-6), (name, c)


def test_16_reproduced_case_flip0():
    """The exact reproduction: endpoint-based cells (1, 1)-(2, 2) on a gradient."""
    raw = FakeRaw(_gradient(12, 16), white=2000)
    st = video._raw_crop_stats(raw, {"a": (3, 3, 3, 3)})
    # Viewer x 3..5 and y 3..5 touch cells 1-2 in both directions: R sites at rows 2, 4,
    # columns 2, 4 of the sensor.
    expect = np.mean([_gradient(12, 16)[r, c] for r in (2, 4) for c in (2, 4)]) / 2000
    assert st["a_R"] == pytest.approx(expect)


# ─── #17 · all eight LibRaw flip values ──────────────────────────────────────


def _viewer_reference(a: np.ndarray, flip: int) -> np.ndarray:
    """dcraw/LibRaw flip_index written out pixel by pixel: output (r, c) reads sensor
    (c, r) if bit 4, then row mirrored if bit 2, column mirrored if bit 1."""
    H, W = a.shape[:2]
    oh, ow = (W, H) if flip & 4 else (H, W)
    out = np.empty((oh, ow) + a.shape[2:], dtype=a.dtype)
    for r in range(oh):
        for c in range(ow):
            R, C = (c, r) if flip & 4 else (r, c)
            if flip & 2:
                R = H - 1 - R
            if flip & 1:
                C = W - 1 - C
            out[r, c] = a[R, C]
    return out


@pytest.mark.parametrize("flip", range(8))
def test_17_preview_follows_libraw_orientation(flip):
    """#17: flips 1, 2, 4 and 7 left the array unchanged."""
    raw = FakeRaw(_gradient(12, 16), flip=flip, white=2000)
    half = video.raw_to_half_rgb(FakeRaw(_gradient(12, 16), flip=0, white=2000))
    assert np.array_equal(video.raw_to_half_rgb(raw), _viewer_reference(half, flip))


@pytest.mark.parametrize("flip", range(8))
@pytest.mark.parametrize("shape", [(12, 16), (13, 17)])
def test_17_viewer_dimensions(monkeypatch, flip, shape):
    """Viewer size from probe_raw matches the preview (2 px per preview pixel)."""
    import rawpy

    raw = FakeRaw(_gradient(*shape), flip=flip)
    monkeypatch.setattr(rawpy, "imread", lambda src: raw)
    w, h = images.probe_raw(Path("x.dng"))["viewer_size"]
    half = video.raw_to_half_rgb(raw)
    assert (w, h) == (2 * half.shape[1], 2 * half.shape[0])


@pytest.mark.parametrize("flip", range(8))
@pytest.mark.parametrize("roi", [(1, 3, 1, 1), (3, 1, 5, 3), (0, 0, 2, 2), (5, 7, 3, 1)])
def test_17_roi_maps_to_the_sensor_pixels_shown(flip, roi):
    """A viewer ROI maps to exactly the sensor pixels a viewer shows there, and back."""
    shape = (12, 16)
    idx = np.arange(shape[0] * shape[1]).reshape(shape)
    viewer = _viewer_reference(idx, flip)
    x, y, w, h = roi
    bx, by, bw, bh = images.viewer_roi_to_bayer(roi, flip, shape)
    assert set(viewer[y : y + h, x : x + w].ravel()) == set(idx[by : by + bh, bx : bx + bw].ravel())
    assert images.bayer_roi_to_viewer((bx, by, bw, bh), flip, shape) == roi


@pytest.mark.parametrize("flip", range(8))
@pytest.mark.parametrize("shape", [(12, 16), (13, 17)])
def test_17_roi_drawn_on_preview_reads_that_cell(monkeypatch, flip, shape):
    """A ROI drawn on any preview pixel (full-res coordinates, odd ones included) reads
    the sensor cell shown at that pixel, on both extraction paths."""
    raw = FakeRaw(_gradient(*shape), flip=flip, white=5000)
    half = video.raw_to_half_rgb(raw)
    rois = {}
    for i, j in [(0, 0), (1, 2), (half.shape[0] - 1, half.shape[1] - 1), (2, 1)]:
        rois[f"p{i}_{j}_even"] = (2 * j, 2 * i, 2, 2)
        rois[f"p{i}_{j}_odd"] = (2 * j + 1, 2 * i + 1, 1, 1)
    fast, slow = _both_paths(monkeypatch, raw, rois)
    for name in rois:
        i, j = (int(v) for v in name[1:].split("_")[:2])
        for k, c in enumerate("RGB"):
            assert fast[f"{name}_{c}"] == pytest.approx(half[i, j, k], rel=1e-6)
            assert slow[f"{name}_{c}"] == pytest.approx(half[i, j, k], rel=1e-6)


def test_17_unknown_flip_is_rejected():
    with pytest.raises(ValueError, match="flip"):
        images.viewer_roi_to_bayer((0, 0, 2, 2), 9, (12, 16))


# ─── #18 · RAW saturation ─────────────────────────────────────────────────────


def test_18_per_channel_white_level(monkeypatch):
    """#18: red saturated at 80 with a global white of 100 read R = 0.8, sat = 0."""
    bayer = np.full((8, 8), 50, dtype=np.uint16)
    bayer[0::2, 0::2] = 80  # every red site at its own saturation
    raw = FakeRaw(bayer, white=100, white_per_channel=[80, 100, 100, 100])
    fast, slow = _both_paths(monkeypatch, raw, {"a": (0, 0, 8, 8)})
    for row in (fast, slow):
        assert row["a_R"] == pytest.approx(1.0)
        assert row["a_G"] == pytest.approx(0.5)
        assert row["a_sat"] == pytest.approx(1.0)


def test_18_invalid_per_channel_white_falls_back_to_global():
    bayer = np.full((4, 4), 50, dtype=np.uint16)
    raw = FakeRaw(bayer, white=100, white_per_channel=[0, 0, 0, 0])
    assert video._raw_crop_stats(raw, {"a": (0, 0, 4, 4)})["a_R"] == pytest.approx(0.5)


def test_18_clipped_green_site_is_seen_before_merging(monkeypatch):
    """#18: one clipped green site in four cells: 25 % on the fast path, 0 % on the mask path."""
    bayer = np.full((4, 4), 40, dtype=np.uint16)
    bayer[0, 1] = 100  # G1 of cell (0, 0) clipped; its G2 is not
    raw = FakeRaw(bayer, white=100)
    fast, slow = _both_paths(monkeypatch, raw, {"a": (0, 0, 4, 4)})
    assert fast["a_sat"] == pytest.approx(0.25)
    assert slow["a_sat"] == pytest.approx(0.25)


def test_18_white_not_above_black_is_rejected():
    raw = FakeRaw(np.full((4, 4), 50), black=100, white=100)
    with pytest.raises(ValueError, match="white level"):
        video._raw_crop_stats(raw, {"a": (0, 0, 4, 4)})


# ─── #19 · ROI and calibration validation ────────────────────────────────────

BAD_ROIS = [(-3, 0, 2, 2), (0, -1, 2, 2), (62, 0, 4, 4), (0, 46, 4, 4), (0, 0, 0, 4), (0, 0, 4, -1)]


@pytest.mark.parametrize("roi", BAD_ROIS)
def test_19_invalid_rectangle_rejected_encoded(roi):
    """#19: ROI (−3, 0, 2, 2) returned valid-looking statistics from the opposite edge."""
    with pytest.raises(ValueError, match="WE"):
        video.extract(_FakeVideo(10), {"WE": roi}, workers=1)


@pytest.mark.parametrize("roi", BAD_ROIS)
def test_19_invalid_rectangle_rejected_encoded_mask_path(roi):
    with pytest.raises(ValueError, match="WE"):
        video.extract(_FramesVideo(2), {"WE": roi, "m": np.ones((48, 64), bool)}, workers=1)


@pytest.mark.parametrize("roi", [(-3, 0, 2, 2), (14, 0, 4, 4), (0, 0, 0, 2), (0, 15, 2, 2)])
@pytest.mark.parametrize("masks", [False, True])
def test_19_invalid_rectangle_rejected_raw(monkeypatch, roi, masks):
    raw = FakeRaw(_gradient(12, 16), flip=6)  # viewer 12 wide, 16 high
    _patch_rawpy(monkeypatch, {"frame-0.dng": raw})
    rois = {"WE": roi}
    if masks:
        rois["m"] = np.ones((16, 12), bool)
    with pytest.raises(ValueError, match="WE"):
        video.extract(FakeSequence(1), rois, workers=1)


@pytest.mark.parametrize(
    "encoded, reference",
    [
        ([0.1, np.nan, 0.5, 0.9], [0.05, 0.2, 0.4, 0.9]),
        ([0.1, 0.3, 0.5, 0.9], [0.05, np.inf, 0.4, 0.9]),
        ([], []),
        ([0.1, 0.3, 0.5], [0.0, 0.0, 0.0]),
    ],
)
def test_19_calibration_inputs_must_be_finite_and_informative(encoded, reference):
    with pytest.raises(ValueError):
        transfer.fit_standard(encoded, reference, "srgb")
