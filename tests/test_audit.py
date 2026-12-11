"""Regression tests for the Codex audit of version 1.0 (commit 5bff71b), one per case.

Each test names its finding (#n) in the audit report and reproduces the case it found.
"""

import numpy as np
import pandas as pd
import pytest

from reflectlab import echem, pipeline, transfer
from reflectlab.vendor import palmsens

# ─── A1 · electrochemistry input ──────────────────────────────────────────────


def test_01_header_units_win_and_convert_to_si(tmp_path):
    """#1: 'Time (ms);Potential (mV);Current (mA)' read as s, V and µA."""
    p = tmp_path / "ca.txt"
    p.write_text("Time (ms);Potential (mV);Current (mA)\n0;100;1\n500;100;1\n1000;-200;-1\n")
    e = echem.read(p, "µA")  # the app's default unit is only a fallback
    assert np.allclose(e.t, [0, 0.5, 1.0])
    assert np.allclose(e.E, [0.1, 0.1, -0.2])
    assert np.allclose(e.I, [1e-3, 1e-3, -1e-3])
    assert e.meta["current_unit_source"] == "header"


def test_01_forced_unit_overrides_header(tmp_path):
    p = tmp_path / "ca.txt"
    p.write_text("Time (s);Current (mA)\n0;1\n1;1\n")
    e = echem.read(p, "µA", force_unit=True)
    assert np.allclose(e.I, 1e-6)
    assert e.meta["current_unit_source"] == "forced"


def test_01_unsupported_unit_is_rejected(tmp_path):
    p = tmp_path / "ca.txt"
    p.write_text("Time (fortnights);Current (A)\n0;1\n1;1\n")
    with pytest.raises(ValueError, match="time unit"):
        echem.read(p)


def _stacked(rows: list[str]) -> str:
    head = '"Workspace";"w"\n"Primary axis"\n"EcCurve_ch1_1"\n"x";"y"\n'
    return head + "\n".join(rows) + "\n"


def test_03_semicolon_decimal_comma_with_dot_thousands(tmp_path):
    """#3: '1.234,56' in a decimal-comma file was read as 1.23456."""
    p = tmp_path / "a.csv"
    p.write_text(_stacked(['"0,0";"1.234,56"', '"10,0";"2,5"', '"20,0";"-3,0"']))
    e = echem.from_spelec(p)
    assert np.allclose(e.I / 1e-6, [1234.56, 2.5, -3.0])


def test_03_comma_layout_quoted_thousands_do_not_truncate(tmp_path):
    """#3: a quoted "1,234.56" ended the curve silently."""
    p = tmp_path / "b.csv"
    lines = [
        "Workspace,,Secondary axis,",
        ",,Spectra vs Time,",
        "EcCurve_ch1_1,,,",
        "x,y,x,y",
        "0,1.0,0,0.5",
        '10,"1,234.56",10,0.6',
        "20,3.0,20,0.7",
    ]
    p.write_text("\n".join(lines) + "\n")
    e = echem.from_spelec(p)
    assert e.I.size == 3
    assert np.isclose(e.I[1] / 1e-6, 1234.56)


def test_03_malformed_number_is_reported(tmp_path):
    p = tmp_path / "c.csv"
    p.write_text(_stacked(['"0,0";"1,0"', '"10,0";"1,2,3"', '"20,0";"2,0"']))
    with pytest.raises(ValueError, match="malformed"):
        echem.from_spelec(p)


def test_04_potential_steps_are_not_called_cv(tmp_path):
    """#4: a stepped-potential CA with ΔE > 50 mV was classified as CV."""
    t = np.arange(0, 40, 0.1)
    E = np.where((t // 10) % 2 == 0, 0.5, -0.5)
    I = np.where(np.diff(E, prepend=E[0]) != 0, 1e-3, 1e-5)
    p = tmp_path / "steps.txt"
    p.write_text(
        "Time (s);Potential (V);Current (A)\n"
        + "\n".join(f"{a:.2f};{b:.3f};{c:.3e}" for a, b, c in zip(t, E, I, strict=True))
    )
    assert echem.read(p).technique == "CA"


def test_04_triangular_sweep_is_cv(tmp_path):
    t = np.arange(0, 40, 0.05)
    E = 0.5 - np.abs(((t / 10) % 2) - 1)  # 0.1 V/s triangle between -0.5 and 0.5 V
    p = tmp_path / "cv.txt"
    p.write_text(
        "Time (s);Potential (V);Current (A)\n"
        + "\n".join(f"{a:.3f};{b:.4f};{1e-6 * b:.3e}" for a, b in zip(t, E, strict=True))
    )
    assert echem.read(p).technique == "CV"
    assert echem.read(p, technique="CA").technique == "CA"  # an explicit choice wins


def _pssession(tmp_path, n_scans=2):
    """A minimal two-scan CV session, in PSTrace's JSON layout."""
    t = [0.0, 1.0, 2.0]
    values = [
        {
            "arraytype": 0,
            "description": "time",
            "unit": {"type": "Time"},
            "datavalues": [{"v": v} for v in t],
        }
    ]
    for k in range(1, n_scans + 1):
        values.append(
            {
                "arraytype": 1,
                "description": f"scan{k}",
                "unit": {"type": "Volt"},
                "datavalues": [{"v": v} for v in (0.0, 0.5, 0.0)],
            }
        )
        values.append(
            {
                "arraytype": 2,
                "description": f"scan{k}",
                "unit": {"type": "Ampere"},
                "datavalues": [{"v": k * v} for v in (1.0, 2.0, 3.0)],
            }
        )
    session = {
        "coreversion": "5",
        "measurements": [
            {
                "title": "Cyclic Voltammetry [1]",
                "method": "#\nTECHNIQUE=5\nSCAN_RATE=0.5\n",
                "dataset": {"values": values},
            }
        ],
    }
    return session


def test_24_pssession_joins_all_scans(tmp_path, monkeypatch):
    """#24: only the first scan of a two-scan session was kept."""
    session = _pssession(tmp_path)
    monkeypatch.setattr(palmsens, "_decode", lambda raw: session)
    p = tmp_path / "s.pssession"
    p.write_bytes(b"x")
    e = echem.read(p)
    assert e.I.size == 6
    assert np.all(np.diff(e.t) > 0)  # one continuous clock
    assert e.meta["scans"] == [1, 2]
    one = echem.read(p, scans=[2])
    assert np.allclose(one.I, [2, 4, 6])
    assert one.meta["scans"] == [2]


def test_26_upload_temp_file_is_deleted(tmp_path, monkeypatch):
    """#26: every upload left a temporary file behind."""
    import tempfile

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    data = b"Time (s);Current (A)\n0;1\n1;1\n2;1\n"
    pipeline.load_echem(pipeline.Config(), data, "x.txt")
    assert not list(tmp_path.iterdir())
    with pytest.raises(ValueError):
        pipeline.load_echem(pipeline.Config(), b"nothing numeric", "y.txt")
    assert not list(tmp_path.iterdir())


# ─── A3 · decoding and calibration ────────────────────────────────────────────

GREYS = np.array([1.0, 0.438, 0.104, 0.02])


def _noisy_tiles(seed, gamma=2.333, sd=0.004):
    rng = np.random.default_rng(seed)
    gains = np.array([0.7, 0.8, 0.6])
    L = (GREYS[:, None] + 0.01) * gains
    V = transfer.encode_family(L, gamma, transfer.FAMILIES["srgb-type"])
    return np.clip(V + rng.normal(0, sd, V.shape), 0, 1)


@pytest.mark.parametrize("offset", [False, True])
def test_11_returned_gains_minimise_the_stated_objective(offset):
    """#11: another gain at the same γ gave a lower SSE than the returned one."""
    from scipy import optimize

    V = _noisy_tiles(3)
    fit = transfer.fit_family(V, GREYS, "srgb-type", offset=offset)
    L = transfer.decode_family(V, fit.gamma, fit.a)
    sse_fit = float(np.sum(fit.residuals**2))
    for j in range(3):

        def sse(p, j=j):
            g, o = p[0], (p[1] if offset else 0.0)
            return float(np.sum(((L[:, j] - o) / g - GREYS) ** 2))

        x0 = [fit.gains[j], fit.offsets[j]] if offset else [fit.gains[j]]
        best = optimize.minimize(
            sse, x0, method="Nelder-Mead", options={"xatol": 1e-10, "fatol": 1e-14}
        )
        assert sse(x0) <= best.fun + 1e-12
    # The profile is the same objective: its minimum is the fit's SSE.
    assert np.isclose(min(fit.profile[1].min(), sse_fit), sse_fit, rtol=1e-6)


@pytest.mark.parametrize("seed", range(6))
def test_12_gamma_interval_exists_and_holds_the_optimum(seed):
    """#12: small noise gave no interval, or a zero-width one excluding the optimum."""
    fit = transfer.fit_family(_noisy_tiles(seed, sd=2e-5), GREYS, "srgb-type", offset=True)
    assert fit.gamma_ci95 is not None
    lo, hi = fit.gamma_ci95
    assert lo < fit.gamma < hi


def test_20_saturated_tile_warns():
    """#20: a clipped calibration tile was used without a warning."""
    w = pipeline.tile_saturation_warnings({"white": 0.4, "black": 0.0}, limit=0.01)
    assert w and "white" in w[0]
    assert not pipeline.tile_saturation_warnings({"white": 0.0})


def test_20_calibrate_reports_clipped_tile():
    names = ["white", "medium_stone_grey", "dark_stone_grey", "black"]
    cfg = pipeline.Config(source="x.mp4", patches=names, model="interpolation")
    refs = pipeline.reference_checker(cfg).reference(True)
    codes = transfer.srgb_encode(0.8 * refs[: len(names)])
    row = {f"{n}_{c}": codes[i, j] for i, n in enumerate(names) for j, c in enumerate("RGB")}
    row.update({f"{n}_sat": 0.0 for n in names})
    row["white_sat"] = 0.3
    import pandas as pd

    cal = pipeline.calibrate(pd.DataFrame([row] * 5), cfg)
    assert any("tile white" in w for w in cal.fit.warnings)


def _cal_bt1886(n):
    fit = transfer.fit_standard(
        np.array([[0.1] * 3, [0.5] * 3, [0.9] * 3]), np.array([0.1, 0.5, 0.9]), "bt1886"
    )
    fit.gains, fit.offsets = np.ones(3), np.zeros(3)
    return pipeline.Calibration(
        fit, [fit], np.ones((n, 3)), np.zeros((n, 3)), np.eye(3), [], "video"
    )


def test_06_heterogeneous_electrode_decoded_before_averaging():
    """#6: equal areas at codes 0 and 255 under BT.1886 gave 0.1895 instead of 0.5."""
    from reflectlab import video

    bgr = np.zeros((10, 20, 3), np.uint8)
    bgr[:, 10:] = 255
    st = video._encoded_crop_stats(bgr, {"WE": (0, 0, 20, 10)}, hist={"WE"})
    row = {k: (v if k.endswith(("_sat", "_hist")) else v / 255) for k, v in st.items()}
    stats = pd.DataFrame([{"t_s": 0.0, **row}])
    cfg = pipeline.Config(source="x.mp4", electrodes=["WE"])
    R = pipeline.reflectance(stats, _cal_bt1886(1), cfg)
    assert np.allclose(R[["WE_RR", "WE_RG", "WE_RB"]].to_numpy(), 0.5, atol=1e-9)


def test_06_extract_stats_carries_histograms_and_decodes(tmp_path):
    """The whole path: a textured electrode in an encoded video reads its mean linear light."""
    import cv2

    path = tmp_path / "tex.avi"
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"FFV1"), 10.0, (40, 20))
    if not vw.isOpened():
        pytest.skip("FFV1 encoder not available")
    img = np.zeros((20, 40, 3), np.uint8)
    img[:, ::2] = 200  # stripes 0 / 200
    for _ in range(3):
        vw.write(img)
    vw.release()
    cfg = pipeline.Config(source=str(path), rois={"WE": [0, 0, 40, 20]}, electrodes=["WE"])
    stats = pipeline.extract_stats(cfg)
    R = pipeline.reflectance(stats, _cal_bt1886(len(stats)), cfg)
    want = 0.5 * transfer.decode_standard(np.array([200 / 255]), "bt1886")[0]
    assert np.allclose(R["WE_RG"], want, rtol=1e-9)


# ─── A5 · two states ──────────────────────────────────────────────────────────

TILE_NAMES = ["white", "medium_stone_grey", "dark_stone_grey", "black"]
TILE_BOXES = [(10, 10, 30, 30), (50, 10, 30, 30), (90, 10, 30, 30), (130, 10, 30, 30)]
WE_BOX = (60, 60, 40, 40)


def _photo(path, exposure, r_we, encode=transfer.srgb_encode):
    """16-bit TIFF of the LEGO tiles and an electrode, through a known camera curve."""
    import tifffile

    cfg = pipeline.Config(patches=TILE_NAMES)
    ch = pipeline.reference_checker(cfg)
    refs = ch.reference(True)[[ch.names.index(n) for n in TILE_NAMES]]
    img = np.full((120, 170, 3), 0.3)
    for (x, y, w, h), r in zip(TILE_BOXES, refs, strict=True):
        img[y : y + h, x : x + w] = r
    x, y, w, h = WE_BOX
    img[y : y + h, x : x + w] = r_we
    codes = np.round(65535 * encode(np.clip(exposure * img, 0, 1))).astype(np.uint16)
    tifffile.imwrite(str(path), codes, photometric="rgb")
    return str(path)


def _two_photo_cfg(source=""):
    return pipeline.Config(
        source=source,
        rois={
            **{n: list(b) for n, b in zip(TILE_NAMES, TILE_BOXES, strict=True)},
            "WE": list(WE_BOX),
        },
        patches=TILE_NAMES,
        electrodes=["WE"],
    )


def _cr(res, ch="G"):
    return res["differences"].set_index(["quantity", "channel"]).loc[("CR", ch), "value"]


def test_13_states_at_different_exposures(tmp_path):
    """#13: exposures 0.9 and 0.05, true CR 2.5; the shared interpolated curve gave 2.66."""
    a = _photo(tmp_path / "a.tif", 0.9, 0.5)
    b = _photo(tmp_path / "b.tif", 0.05, 0.2)
    res = pipeline.two_states(
        _two_photo_cfg(a), pipeline.State("A", path=a), pipeline.State("B", path=b)
    )
    assert _cr(res) == pytest.approx(2.5, rel=0.01)


def test_14_decoder_follows_each_state_not_the_main_source(tmp_path):
    """#14: a RAW main source forced linear calibration of two encoded photos."""
    a = _photo(tmp_path / "a.tif", 0.8, 0.5)
    b = _photo(tmp_path / "b.tif", 0.8, 0.2)
    raw_dir = tmp_path / "raw_frames"
    raw_dir.mkdir()
    cfg = _two_photo_cfg(str(raw_dir))
    cfg.model = "srgb"
    assert pipeline.source_kind(raw_dir) == "raw"
    res = pipeline.two_states(cfg, pipeline.State("A", path=a), pipeline.State("B", path=b))
    assert _cr(res) == pytest.approx(2.5, rel=0.01)


def test_15_monte_carlo_keeps_rgb_correlation():
    """#15: perfectly correlated RGB scatter: measured SD of Y 0.0331, propagated 0.0244."""
    rng = np.random.default_rng(1)
    k = rng.normal(0, 0.03, 200)
    A = np.column_stack([0.5 + k, 0.5 + k, 0.5 + k])
    d = pipeline.draw_state(A, np.ones(len(A)), 20000, np.random.default_rng(0))
    from reflectlab import colour

    measured = colour.luminance(A).std(ddof=1)
    assert colour.luminance(d).std() == pytest.approx(measured, rel=0.03)


def test_23_sub_blocks_are_area_weighted(tmp_path):
    """#23: a 5 × 4 ROI with only its last column white had mean 0.125, not 0.2."""
    from PIL import Image

    from reflectlab import stills

    img = np.zeros((10, 10, 3), np.uint8)
    img[2:6, 6] = 255  # last column of the ROI (x 2..6, y 2..5)
    p = tmp_path / "p.png"
    Image.fromarray(img).save(p)
    rows = pd.DataFrame(stills.roi_samples(p, {"WE": (2, 2, 5, 4)}))
    w = rows["WE_npx"].to_numpy()
    assert np.isclose(np.sum(w * rows["WE_R"]) / w.sum(), 0.2)
    assert w.sum() == 20


def test_23_small_roi_gives_no_duplicated_blocks(tmp_path):
    from PIL import Image

    from reflectlab import stills

    p = tmp_path / "p.png"
    Image.fromarray(np.zeros((10, 10, 3), np.uint8)).save(p)
    rows = pd.DataFrame(stills.roi_samples(p, {"WE": (2, 2, 2, 3)}))
    blocks = rows["WE_npx"].dropna()
    assert blocks.sum() == 6  # every pixel once, none twice
    assert pipeline.effective_n(blocks.to_numpy()) <= 6
