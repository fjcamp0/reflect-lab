"""Per-pixel ΔOD map, suggested mask and selection-bias control."""

import cv2
import numpy as np
import pytest

from reflectlab import checker, maps, pipeline, transfer

from .test_pipeline import PATCHES, WE, electrode_reflectance, synthetic_video  # noqa: F401

R_BLEACHED = 0.50


def _cfg(video, **kw):
    return pipeline.Config(
        source=str(video),
        rois={**{k: list(v) for k, v in PATCHES.items()}, "WE": list(WE)},
        patches=list(PATCHES),
        electrodes=["WE"],
        **kw,
    )


def test_dod_map_recovers_the_electrode(synthetic_video):  # noqa: F811
    cfg = _cfg(synthetic_video, fps=10.0)
    m = maps.dod_map(cfg, pipeline.State("A", frame=50), pipeline.State("B", frame=110), n_avg=2)
    assert m.scale == 2.0
    x, y, w, h = (v // 2 for v in WE)
    inner = m.channel("G")[y + 2 : y + h - 2, x + 2 : x + w - 2]
    want = np.log10(R_BLEACHED / float(electrode_reflectance(np.array(11.0))))
    assert np.nanmedian(inner) == pytest.approx(want, rel=0.03)
    assert np.nanstd(inner) < 0.01  # uniform electrode, uniform map
    outside = m.channel("Y")[5:15, 140:155]  # grey background: no change
    assert abs(np.nanmedian(outside)) < 0.01
    assert m.dod.shape[-1] == 4


def test_suggested_mask_covers_the_electrode(synthetic_video):  # noqa: F811
    cfg = _cfg(synthetic_video, fps=10.0)
    m = maps.dod_map(cfg, pipeline.State("A", frame=50), pipeline.State("B", frame=110), n_avg=2)
    s = maps.suggest_mask(m.channel("Y"))
    x, y, w, h = (v // 2 for v in WE)
    truth = np.zeros(s["mask"].shape, bool)
    truth[y : y + h, x : x + w] = True
    iou = (s["mask"] & truth).sum() / (s["mask"] | truth).sum()
    assert iou > 0.95


def test_mask_spec_round_trip():
    rng = np.random.default_rng(0)
    m = np.zeros((50, 60), bool)
    m[10:30, 5:40] = rng.random((20, 35)) > 0.3
    spec = maps.mask_to_spec(m, "test")
    r = maps.mask_from_spec(spec)
    (x, y, w, h), crop = r.rect, r.mask
    back = np.zeros_like(m)
    back[y : y + h, x : x + w] = crop
    assert np.array_equal(back, m)
    cfg = pipeline.Config(masks={"WE": spec})
    assert pipeline.Config.from_yaml(cfg.to_yaml()).masks == {"WE": spec}


# ─── Selection bias ───────────────────────────────────────────────────────────

BW, BH, FPS2 = 200, 120, 10.0
EL = (100, 40, 64, 64)  # electrode, full-resolution pixels
TILES = {"white": (10, 10, 24, 24), "medium_stone_grey": (40, 10, 24, 24),
         "dark_stone_grey": (10, 50, 24, 24), "black": (40, 50, 24, 24)}  # fmt: skip


@pytest.fixture(scope="module")
def patchy_video(tmp_path_factory):
    """Two colouring cycles of an electrode whose 4 × 4 px patches colour unevenly.

    Bleached 0.5 everywhere; coloured 0.5 − A, A drawn per patch: 0.15–0.35, or 0–0.02
    for a third of the inner patches (dead spots).
    The electrode as a whole has a known mean coloured reflectance; a mask that keeps
    only the strongly colouring patches reports a larger CR than the electrode's.
    """
    path = tmp_path_factory.mktemp("vid") / "patchy.avi"
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"FFV1"), FPS2, (BW, BH))
    if not vw.isOpened():
        pytest.skip("FFV1 encoder not available")
    rng = np.random.default_rng(7)
    # A third of the inner patches are dead (defects); the rim colours everywhere.
    a = rng.uniform(0.15, 0.35, (16, 16))
    dead = rng.random((16, 16)) < 1 / 3
    dead[[0, -1], :] = dead[:, [0, -1]] = False
    a[dead] = rng.uniform(0.0, 0.02, dead.sum())
    amp = np.kron(a, np.ones((4, 4)))
    refs = checker.measured_lego_2x2().rgb
    for k in range(80):
        img = np.full((BH, BW, 3), 0.3)
        for i, (x, y, w, h) in enumerate(TILES.values()):
            img[y : y + h, x : x + w] = refs[i]
        coloured = (k // 20) % 2 == 1
        x, y, w, h = EL
        img[y : y + h, x : x + w] = (R_BLEACHED - amp * coloured)[..., None]
        codes = np.round(255 * transfer.rec709_encode(np.clip(0.8 * img, 0, 1))).astype(np.uint8)
        vw.write(cv2.cvtColor(codes, cv2.COLOR_RGB2BGR))
    vw.release()
    return path, R_BLEACHED / (R_BLEACHED - amp.mean())


def _cr_with(cfg, frames=(50, 70)):
    res = pipeline.two_states(
        cfg, pipeline.State("A", frame=frames[0]), pipeline.State("B", frame=frames[1]), n_avg=3
    )
    return res["differences"].set_index(["quantity", "channel"]).loc[("CR", "Y"), "value"]


def test_bias_control_removes_selection_bias(patchy_video):
    path, cr_true = patchy_video
    base = pipeline.Config(
        source=str(path),
        rois={**{k: list(v) for k, v in TILES.items()}, "WE": [90, 30, 84, 84]},  # loose box
        patches=list(TILES),
        electrodes=["WE"],
    )
    # The map and the suggestion come from the first cycle (frames 10 and 30).
    m = maps.dod_map(base, pipeline.State("A", frame=10), pipeline.State("B", frame=30), n_avg=3)
    s = maps.suggest_mask(m.channel("Y"))
    full = (BH, BW)

    def measured(mask):
        spec = maps.mask_to_spec(maps.to_full_resolution(mask, m.scale, full))
        return _cr_with(pipeline.Config(**{**base.__dict__, "masks": {"WE": spec}}))

    cr_pixel = measured(s["pixel_wise"])
    cr_none = measured(maps.bias_controlled_mask(s, "none"))
    cr_geometry = measured(maps.bias_controlled_mask(s, "geometry"))
    print(f"CR true {cr_true:.4f}, pixel-wise {cr_pixel:.4f}, cleaned {cr_none:.4f}, ", end="")
    print(f"geometry {cr_geometry:.4f}")
    assert cr_none > 1.05 * cr_true  # cleaning alone keeps the selection
    assert cr_pixel > 1.05 * cr_true  # pixel-wise selection inflates CR
    assert cr_geometry == pytest.approx(cr_true, rel=0.01)


def test_masked_fast_path_matches_slow_path(synthetic_video):  # noqa: F811
    """A Masked region on the fast path gives what the whole-frame mask path gives."""
    from reflectlab import video

    rng = np.random.default_rng(3)
    x, y, w, h = WE
    crop = rng.random((h, w)) > 0.4
    m = video.Masked((x, y, w, h), crop)
    src = video.EncodedVideo(synthetic_video)
    fast = video.extract(src, {"WE": m}, max_frames=30, workers=1)
    slow = video.extract(src, {"WE": m.full((240, 320))}, max_frames=30)
    for c in ("WE_R", "WE_G", "WE_B", "WE_sat"):
        assert np.allclose(fast[c], slow[c], atol=1e-9), c


def test_first_cycle_strategy_measures_later_cycles_only(synthetic_video):  # noqa: F811
    from reflectlab import video

    cfg = _cfg(synthetic_video, fps=10.0)
    x, y, w, h = WE
    full = np.zeros((240, 320), bool)
    full[y : y + h, x : x + w] = True
    cfg.masks = {"WE": video.mask_to_spec(full, "test")}
    cfg.mask_bias_control, cfg.first_cycle_end_s = "first cycle", 12.0
    stats = pipeline.extract_stats(cfg)
    cal = pipeline.calibrate(stats, cfg)
    steps = pipeline.step_merit(pipeline.reflectance(stats, cal, cfg), cfg, None, 0.0)
    assert len(steps) and (steps.t_switch_s >= 12.0).all()
