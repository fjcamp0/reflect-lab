"""Synthetic tests: every calculation checked against data of known answer."""

import numpy as np
import pytest

from reflectlab import checker, colour, echem, merit, transfer

GREYS = np.array([1.0, 0.438, 0.104, 0.001])  # measured LEGO luminance, relative to white


# ─── transfer ────────────────────────────────────────────────────────────────


def test_standards_round_trip():
    v = np.linspace(0, 1, 1001)
    assert np.allclose(transfer.srgb_encode(transfer.srgb_decode(v)), v, atol=1e-9)
    # BT.709's two segments do not meet exactly at 0.081/0.018: a 2e-4 gap in the standard.
    assert np.allclose(transfer.rec709_encode(transfer.rec709_decode(v)), v, atol=5e-4)


@pytest.mark.parametrize("family", list(transfer.FAMILIES))
@pytest.mark.parametrize("gamma", [1.5, 2.2, 2.4, 3.5])
def test_family_monotonic_and_invertible(family, gamma):
    a = transfer.FAMILIES[family]
    v = np.linspace(0, 1, 4001)
    lin = transfer.decode_family(v, gamma, a)
    assert np.all(np.diff(lin) > 0)
    assert np.allclose(transfer.encode_family(lin, gamma, a), v, atol=1e-9)


def test_rec709_type_matches_rec709_exactly():
    v = np.linspace(0, 1, 1001)
    fam = transfer.decode_family(v, 1 / 0.45, transfer.A_REC709)
    assert np.allclose(fam, transfer.rec709_decode(v), atol=1e-4)


def test_fixed_srgb_breakpoint_was_not_monotonic():
    """The 2025 code kept sRGB's 0.04045 breakpoint with another exponent."""

    def old(h, g):
        return np.where(h < 0.04045, h / 12.92, ((h + 0.055) / 1.055) ** g)

    assert old(10 / 255, 4.0) > old(11 / 255, 4.0)


@pytest.mark.parametrize(
    "encode, family, true_gamma",
    [
        (transfer.srgb_encode, "srgb-type", 2.4),
        (transfer.rec709_encode, "rec709-type", 1 / 0.45),
    ],
)
def test_fit_recovers_gamma_with_gains_and_flare(encode, family, true_gamma):
    gains = np.array([0.7, 0.8, 0.6])  # white balance / exposure per channel
    flare = 0.02
    L = (GREYS[:, None] + flare) * gains[None, :]
    V = np.round(encode(L) * 255) / 255
    fit = transfer.fit_family(V, GREYS, family, offset=True)
    assert abs(fit.gamma - true_gamma) < 0.03
    # The interval must exist (audit: the test let a missing one pass) and hold the optimum.
    assert fit.gamma_ci95 is not None
    assert fit.gamma_ci95[0] < fit.gamma < fit.gamma_ci95[1]
    assert fit.gamma_ci95[0] - 0.02 <= true_gamma <= fit.gamma_ci95[1] + 0.02
    assert np.allclose(fit.gains, gains, rtol=0.03)


def test_wrong_references_bias_gamma():
    nominal = checker.nominal_lego().Y
    V = transfer.srgb_encode(0.8 * GREYS)
    good = transfer.fit_family(V, GREYS, "srgb-type")
    bad = transfer.fit_family(V, nominal / nominal[0], "srgb-type")
    assert abs(good.gamma - 2.4) < 0.02
    assert bad.rmse > 10 * good.rmse


def test_compare_models_ranks_truth_first():
    V = np.repeat(transfer.rec709_encode(0.9 * GREYS)[:, None], 3, axis=1)
    best = transfer.compare_models(V, GREYS)[0]
    assert best.model in ("rec709", "rec709-type")


# ─── colour ──────────────────────────────────────────────────────────────────


def test_tristimulus_of_perfect_diffuser_is_one():
    wl = np.arange(360, 831, 5.0)
    cmf = __import__("pandas").DataFrame(
        {
            "wl": wl,
            "x": np.exp(-0.5 * ((wl - 600) / 40) ** 2),
            "y": np.exp(-0.5 * ((wl - 555) / 45) ** 2),
            "z": np.exp(-0.5 * ((wl - 450) / 30) ** 2),
        }
    )
    ill = __import__("pandas").DataFrame({"wl": wl, "S": np.ones_like(wl)})
    X, Y, Z = colour.tristimulus(wl, np.ones_like(wl), cmf, ill)
    assert Y == pytest.approx(1.0)
    assert colour.tristimulus(wl, 0.3 * np.ones_like(wl), cmf, ill)[1] == pytest.approx(0.3)


def test_nominal_lego_table1():
    """Table 1 of the paper: Y = 0.860, 0.363, 0.129, 0.006."""
    assert np.allclose(checker.nominal_lego().Y, [0.860, 0.363, 0.129, 0.006], atol=1e-3)


# ─── merit ───────────────────────────────────────────────────────────────────


def _square_wave(tau_c=0.6, tau_b=1.0, period=20.0, n=4, dt=0.1):
    """Ideal first-order electrochromic response to alternating potential steps."""
    t = np.arange(0, n * period, dt)
    R = np.empty_like(t)
    I = np.empty_like(t)
    hi, lo = 100.0, 40.0
    r = hi
    for k, tk in enumerate(t):
        cycle = int(tk // (period / 2))
        ts = cycle * period / 2
        colouring = cycle % 2 == 0
        start = hi if colouring else lo
        end = lo if colouring else hi
        tau = tau_c if colouring else tau_b
        r = end + (start - end) * np.exp(-(tk - ts) / tau)
        R[k] = r
        sign = -1 if colouring else 1
        I[k] = sign * 1e-3 * np.exp(-(tk - ts) / tau) + 1e-7 * np.sin(k)
    return t, R, I, period / 2


def test_switch_detection_and_first_order_response():
    t, R, I, half = _square_wave()
    sw = merit.detect_switches(t, I)
    assert np.allclose(sw[:3], [half - 0.05, 2 * half - 0.05, 3 * half - 0.05], atol=0.06)
    steps = merit.step_response(t, R, np.r_[0.0, sw], t, I, area_cm2=0.1)
    col = steps[steps.process == "colouring"]
    ble = steps[steps.process == "bleaching"]
    assert np.allclose(col.tau_s, 0.6, rtol=0.05)
    assert np.allclose(ble.tau_s, 1.0, rtol=0.05)
    # t95 of a first-order response is τ ln 20 ≈ 3τ.
    assert np.allclose(col.t95_s, 0.6 * np.log(20), rtol=0.08)
    assert np.allclose(col.CR, 2.5, rtol=0.01)
    # Charge and η on the true switch times (0, 10, 20, … s, on samples). Current
    # 1 mA e^(−t/τ): Q = 1 mC · τ (1 − e^(−10/τ)), Q95 = 0.95 mC · τ; area 0.1 cm².
    # At t95, R = 43 colouring (100 → 40) and 97 bleaching (40 → 100), so
    # η = log10(100/43) / (9.5 mC cm⁻² · τc) and log10(97/40) / (9.5 mC cm⁻² · τb).
    steps = merit.step_response(t, R, np.arange(0, 80, half), t, I, area_cm2=0.1)
    col = steps[steps.process == "colouring"]
    ble = steps[steps.process == "bleaching"]
    assert np.allclose(col.Q_C, -1e-3 * 0.6 * (1 - np.exp(-half / 0.6)), rtol=0.01)
    assert np.allclose(ble.Q_C, 1e-3 * 1.0 * (1 - np.exp(-half / 1.0)), rtol=0.01)
    assert np.allclose(col.Q95_C, -0.95e-3 * 0.6, rtol=0.01)
    assert np.allclose(col.eta_cm2_C, np.log10(100 / 43) / (9.5e-3 * 0.6), rtol=0.015)
    assert np.allclose(ble.eta_cm2_C, np.log10(97 / 40) / (9.5e-3 * 1.0), rtol=0.015)


def test_spelec_side_by_side_and_stacked(tmp_path):
    a = tmp_path / "a.csv"
    a.write_text(
        "Workspace,,Secondary,axis,,,,\nPrimary,axis,Spectra,vs,Time,at,800,nm\n"
        "EcCurve_ch1_1,,x,y,,,,\nx,y,0,50,,,,\n0,-1,0.2,49,,,,\n0.1,-2,0.4,48,,,,\n"
        + "".join(f"{0.1 * k:.1f},{-k},,,,,,\n" for k in range(2, 60))
    )
    e = echem.from_spelec(a)
    assert e.technique == "CA" and e.t.size == 60 and e.I[1] == pytest.approx(-2e-6)
    assert list(e.optical.values())[0][1].tolist() == [50, 49, 48]

    b = tmp_path / "b.csv"
    b.write_text(
        '"Workspace";\n"Primary axis";\n"EcCurve_ch1_1";"";\n"x";"y";\n'
        + "".join(f'"{0.1 * k:.1f}";"{"1,227.5" if k == 3 else k}";\n' for k in range(60))
        + '"Secondary axis";\n"Spectra vs Time at 800.0 nm";"";\n"x";"y";\n"0";"101.9";\n'
    )
    e = echem.from_spelec(b)
    assert e.t.size == 60 and e.I[3] == pytest.approx(1227.5e-6)
    assert list(e.optical)[0].startswith("Spectra vs Time")


def test_summary_statistics_and_colour_difference():
    from reflectlab import colorimetry

    d = merit.describe([1.0, 2.0, 3.0])
    assert d["n"] == 3 and d["mean"] == pytest.approx(2.0) and d["sd"] == pytest.approx(1.0)
    # t(0.975, 2) = 4.303
    assert d["ci95_high"] - d["mean"] == pytest.approx(4.303 * 1 / np.sqrt(3), rel=1e-3)
    # Sharma, Wu & Dalal (2005), Table 1, pair 1.
    assert colorimetry.delta_e2000((50, 2.6772, -79.7751), (50, 0, -82.7485)) == pytest.approx(
        2.0425, abs=1e-4
    )
    assert np.allclose(colorimetry.linear_rgb_to_lab([1, 1, 1]), [100, 0, 0], atol=1e-3)


def test_interpolation_follows_a_non_power_curve():
    """An S-shaped tone curve on top of Rec. 709: no gamma family fits, interpolation does."""
    refs = np.array([0.92, 0.70, 0.40, 0.17, 0.044])

    def camera(x):
        v = transfer.rec709_encode(0.6 * x + 0.02)
        return 0.5 + 0.5 * np.tanh(2.2 * (v - 0.5)) / np.tanh(1.1)

    V = np.repeat(camera(refs)[:, None], 3, axis=1)
    fit = transfer.fit_interpolation(V, refs)
    x = np.linspace(0.05, 0.9, 30)
    err = np.abs(fit.decode(np.repeat(camera(x)[:, None], 3, axis=1))[:, 1] - x)
    best = min(transfer.compare_models(V, refs, offset=True), key=lambda f: f.rmse)
    assert err.max() < 0.005
    assert best.rmse > 2 * err.max()
    assert fit.rmse < 0.03  # leave-one-out, pessimistic at the end tiles


def test_interpolation_rejects_unordered_tiles():
    with pytest.raises(ValueError, match="do not increase"):
        transfer.fit_interpolation([0.9, 0.5, 0.6], [0.9, 0.4, 0.2])
