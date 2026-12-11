"""End-to-end test of the pipeline on a synthetic video of known reflectance."""

import cv2
import numpy as np
import pytest

from reflectlab import checker, pipeline, transfer

W, H, FPS, N = 320, 240, 10.0, 260
PATCHES = {  # name → (x, y, w, h)
    "white": (10, 10, 40, 40),
    "medium_stone_grey": (60, 10, 40, 40),
    "dark_stone_grey": (110, 10, 40, 40),
    "black": (160, 10, 40, 40),
}
WE = (100, 120, 80, 80)
# Check tiles: an honest copy of the medium grey, and a dark grey drawn 25 % brighter in
# linear light, as an app's local tone mapping would render it next to a dark electrode.
CHECKS = {
    "check:medium_stone_grey": ((230, 10, 40, 40), 1, 1.00),
    "check:dark_stone_grey": ((230, 120, 40, 40), 2, 1.25),
}
R_BLEACHED, R_COLOURED = 0.50, 0.20  # electrode reflectance, all channels
TAU = 0.8  # s


def electrode_reflectance(t):
    """Square-wave switching every 6 s, first-order approach with time constant TAU."""
    half = 6.0
    k = np.floor(t / half).astype(int)
    ts = k * half
    colouring = k % 2 == 1
    start = np.where(colouring, R_BLEACHED, R_COLOURED)
    end = np.where(colouring, R_COLOURED, R_BLEACHED)
    r = end + (start - end) * np.exp(-(t - ts) / TAU)
    return np.where(k == 0, R_BLEACHED, r)


@pytest.fixture(scope="module")
def synthetic_video(tmp_path_factory):
    path = tmp_path_factory.mktemp("vid") / "synthetic.avi"
    fourcc = cv2.VideoWriter_fourcc(*"FFV1")  # lossless, so codes are exact
    vw = cv2.VideoWriter(str(path), fourcc, FPS, (W, H))
    if not vw.isOpened():
        pytest.skip("FFV1 encoder not available in this OpenCV build")
    refs = checker.measured_lego_2x2().rgb
    gains = np.array([0.80, 0.85, 0.75])
    for k in range(N):
        t = k / FPS
        drift = 1 + 0.05 * np.sin(2 * np.pi * t / 7)  # lamp drift, ±5 %
        img = np.full((H, W, 3), 0.3)
        for i, (x, y, w, h) in enumerate(PATCHES.values()):
            img[y : y + h, x : x + w] = refs[i]
        for (x, y, w, h), i, boost in CHECKS.values():
            img[y : y + h, x : x + w] = refs[i] * boost
        x, y, w, h = WE
        img[y : y + h, x : x + w] = electrode_reflectance(np.array(t))
        lin = np.clip(img * gains * drift, 0, 1)
        codes = np.round(255 * transfer.rec709_encode(lin)).astype(np.uint8)
        vw.write(cv2.cvtColor(codes, cv2.COLOR_RGB2BGR))
    vw.release()
    return path


def test_pipeline_recovers_reflectance_and_merit(synthetic_video):
    cfg = pipeline.Config(
        source=str(synthetic_video),
        fps=FPS,
        rois={**{k: list(v) for k, v in PATCHES.items()}, "WE": list(WE)},
        patches=list(PATCHES),
        electrodes=["WE"],
        reference_set="LEGO 2×2, measured (sphere, 2025)",
        model="auto",
        offset=True,
    )
    stats = pipeline.extract_stats(cfg)
    assert len(stats) == N
    cal = pipeline.calibrate(stats, cfg)
    assert cal.fit.model in ("rec709", "rec709-type", "srgb-type", "power")
    refl = pipeline.reflectance(stats, cal, cfg)
    truth = electrode_reflectance(refl.t_s.to_numpy())
    for c in "RGB":
        err = np.abs(refl[f"WE_R{c}"] - truth)
        assert np.percentile(err, 95) < 0.01, f"channel {c}: 95th-percentile error {err.max()}"
    steps = pipeline.step_merit(refl, cfg, None, 0.0)
    col = steps[(steps.channel == "G") & (steps.process == "colouring")]
    assert np.allclose(col.CR, R_BLEACHED / R_COLOURED, rtol=0.05)
    assert np.allclose(col.tau_s, TAU, rtol=0.15)


def test_config_round_trip():
    cfg = pipeline.Config(source="x.mp4", rois={"WE": [1, 2, 3, 4]}, patches=["white"])
    back = pipeline.Config.from_yaml(cfg.to_yaml())
    assert back == cfg


def test_check_tiles_flag_position_dependent_response(synthetic_video):
    for model in ("interpolation", "auto"):
        cfg = pipeline.Config(
            source=str(synthetic_video),
            fps=FPS,
            rois={
                **{k: list(v) for k, v in PATCHES.items()},
                **{k: list(v[0]) for k, v in CHECKS.items()},
                "WE": list(WE),
            },
            patches=list(PATCHES),
            electrodes=["WE"],
            model=model,
        )
        assert pipeline.electrode_regions(cfg, list(PATCHES)) == ["WE"]
        stats = pipeline.extract_stats(cfg, max_frames=20)
        cal = pipeline.calibrate(stats, cfg)
        ch = pipeline.check_tiles(stats, cal, cfg)
        honest = ch[ch["check region"] == "check:medium_stone_grey"]
        boosted = ch[ch["check region"] == "check:dark_stone_grey"]
        assert (honest.deviation_pct.abs() < 1.5).all(), (model, honest)
        assert not honest.flag.any()
        assert np.allclose(boosted.deviation_pct, 25, atol=3), (model, boosted)
        assert boosted.flag.all()


def test_parallel_extraction_matches_sequential(synthetic_video, monkeypatch):
    from reflectlab import video

    monkeypatch.setattr(video, "MIN_SEGMENT", 40)  # several segments, so stitching runs
    monkeypatch.setattr(video, "SEQUENTIAL_BELOW", 10)  # and really in parallel
    rois = {**PATCHES, "WE": WE}
    for stride in (1, 4):
        src = video.EncodedVideo(synthetic_video, stride=stride)
        seq = video.extract(src, rois, workers=1)
        par = video.extract(src, rois, workers=3)
        assert len(par) == len(seq) == len(range(0, N, stride))
        assert np.allclose(par.drop(columns="t_s"), seq.drop(columns="t_s"))
        assert np.allclose(par.t_s, seq.t_s)


def test_user_defined_tiles(synthetic_video):
    refs = checker.measured_lego_2x2()
    names = ["paper", "grey_A", "grey_B", "carbon"]
    tiles = [
        {"name": n, "Y": float(y), **dict(zip("RGB", map(float, rgb), strict=True))}
        for n, y, rgb in zip(names, refs.Y, refs.rgb, strict=True)
    ]
    cfg = pipeline.Config(
        source=str(synthetic_video),
        fps=FPS,
        rois={**{n: list(r) for n, r in zip(names, PATCHES.values(), strict=True)}, "WE": list(WE)},
        patches=names,
        electrodes=["WE"],
        tiles=tiles,
    )
    back = pipeline.Config.from_yaml(cfg.to_yaml())
    assert back.tiles == tiles
    assert pipeline.reference_checker(back).names == names
    stats = pipeline.extract_stats(back, max_frames=20)
    refl = pipeline.reflectance(stats, pipeline.calibrate(stats, back), back)
    assert abs(refl.WE_RG.iloc[0] - R_BLEACHED) < 0.01
    bad = [*tiles[:2], {"name": "grey_A", "Y": 2.0}]
    errs = pipeline.validate_tiles(bad)
    assert any("unique" in e for e in errs) and any("between 0 and 1.5" in e for e in errs)


def test_two_states_from_frames_and_photos(synthetic_video, tmp_path):
    cfg = pipeline.Config(
        source=str(synthetic_video),
        fps=FPS,
        rois={**{k: list(v) for k, v in PATCHES.items()}, "WE": list(WE)},
        patches=list(PATCHES),
        electrodes=["WE"],
    )
    # Frame 50 (t = 5 s): bleached plateau; frame 110 (t = 11 s): coloured, ~0.2006.
    res = pipeline.two_states(
        cfg, pipeline.State("bleached", frame=50), pipeline.State("coloured", frame=110), n_avg=2
    )
    d = res["differences"].set_index(["quantity", "channel"])
    expected = R_BLEACHED / float(electrode_reflectance(np.array(11.0)))
    assert d.loc[("CR", "G"), "value"] == pytest.approx(expected, rel=0.03)
    assert d.loc[("ΔE*ab", "Lab"), "value"] > 10
    # The same two states as photos (PNG frames written from the video).
    from reflectlab import video

    v = video.EncodedVideo(synthetic_video)
    paths = []
    for k in (50, 110):
        f = tmp_path / f"frame{k}.png"
        cv2.imwrite(str(f), cv2.cvtColor(v.frame(k), cv2.COLOR_RGB2BGR))
        paths.append(str(f))
    res2 = pipeline.two_states(
        cfg, pipeline.State("bleached", path=paths[0]), pipeline.State("coloured", path=paths[1])
    )
    d2 = res2["differences"].set_index(["quantity", "channel"])
    assert d2.loc[("CR", "G"), "value"] == pytest.approx(d.loc[("CR", "G"), "value"], rel=0.01)
    assert pipeline.source_kind(paths[0]) == "image"
