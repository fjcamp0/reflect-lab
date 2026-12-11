"""Regression tests for the Codex audit of version 1.0, group A4 (figures of merit).

Each test names its finding (#n) in the audit report and reproduces the case it found,
on synthetic data whose answer is known analytically.
"""

import numpy as np
import pytest

from reflectlab import merit, pipeline
from tests.test_pipeline import PATCHES, WE, synthetic_video  # noqa: F401

# ─── #9 · colouration efficiency ──────────────────────────────────────────────


def _step(r0, r_end, tau, I_fun, dur=20.0, dt=0.01):
    """One potential step at t = 0: first-order reflectance and a given current."""
    t = np.arange(0, dur + dt / 2, dt)
    R = r_end + (r0 - r_end) * np.exp(-t / tau)
    return t, R, I_fun(t)


@pytest.mark.parametrize(("r0", "r_end"), [(1.0, 0.1), (0.1, 1.0)])
def test_09_eta_uses_optical_density_reached_at_t95(r0, r_end):
    """#9: Rb = 1, Rc = 0.1: at t95 R = 0.145 (colouring) or 0.955 (bleaching).

    ΔOD at t95 is log10(1/0.145) = 0.8386 colouring and log10(0.955/0.1) = 0.98 bleaching,
    not 0.95 × ΔOD_full = 0.95. A constant current of 1 mA over 0.1 cm² gives Q95 = t95 mC.
    """
    tau, area = 1.0, 0.1
    t, R, I = _step(r0, r_end, tau, lambda t: np.full_like(t, -1e-3 if r_end < r0 else 1e-3))
    st = merit.step_response(t, R, [0.0], t, I, area_cm2=area, end_time=t[-1])
    row = st.iloc[0]
    t95 = tau * np.log(20)
    assert row.t95_s == pytest.approx(t95, rel=1e-3)
    r95 = r0 + 0.95 * (r_end - r0)
    expected = abs(np.log10(r0 / r95)) / (1e-3 * t95 / area)
    assert row.eta_cm2_C == pytest.approx(expected, rel=2e-3)
    assert row.dOD95 == pytest.approx(abs(np.log10(r0 / r95)), rel=1e-3)


# ─── #10 · charge to exact step boundaries ────────────────────────────────────


def test_10_charge_integrates_to_exact_boundaries():
    """#10: 1 A sampled every second, step from 0.5 s to 9.5 s: Q = 9 C, not 8 C."""
    t_ec = np.arange(0.0, 11.0)
    I = np.ones_like(t_ec)
    t_opt = np.linspace(0, 10, 201)
    R = np.where(t_opt < 0.5, 1.0, 0.5 + 0.5 * np.exp(-(t_opt - 0.5) / 0.5))
    st = merit.step_response(t_opt, R, [0.5], t_ec, I, end_time=9.5)
    assert st.iloc[0].Q_C == pytest.approx(9.0, rel=1e-12)


def test_10_q95_integrates_the_partial_interval():
    """#10: I = t sampled each second; t95 = 2.5 s, so Q95 = 2.5²/2 = 3.125 C.

    Interpolating the cumulative charge between 2 s (2 C) and 3 s (4.5 C) gives 3.25 C.
    """
    tau = 2.5 / np.log(20)
    t_opt = np.arange(0, 20.0001, 0.001)
    R = 0.5 + 0.5 * np.exp(-t_opt / tau)
    t_ec = np.arange(0.0, 21.0)
    st = merit.step_response(t_opt, R, [0.0], t_ec, t_ec.copy(), end_time=20.0)
    assert st.iloc[0].t95_s == pytest.approx(2.5, abs=1e-3)
    assert st.iloc[0].Q95_C == pytest.approx(3.125, abs=3e-3)


def test_10_insufficient_electrical_coverage_is_rejected():
    """#10: a current record that stops half-way through the step gives no charge."""
    t_opt = np.linspace(0, 10, 201)
    R = 0.5 + 0.5 * np.exp(-t_opt / 0.5)
    t_ec = np.arange(0.0, 5.0, 0.1)
    st = merit.step_response(t_opt, R, [0.0], t_ec, np.ones_like(t_ec), area_cm2=1.0)
    row = st.iloc[0]
    assert np.isnan(row.Q_C) and np.isnan(row.Q95_C) and np.isnan(row.eta_cm2_C)
    assert "cover" in row.Q_note


# ─── #21 · step detection ─────────────────────────────────────────────────────


def _reversal(i_after):
    t = np.arange(0, 10, 0.1)
    rng = np.random.default_rng(1)
    I = np.where(t < 5.0, 1.0, i_after) + 1e-4 * rng.standard_normal(t.size)
    return t, I


@pytest.mark.parametrize("i_after", [-1.0, -0.5])
def test_21_current_reversal_is_a_step(i_after):
    """#21: +1 → −1 (same magnitude) and +1 → −0.5 (smaller) are both steps."""
    t, I = _reversal(i_after)
    sw = merit.detect_switches(t, I)
    assert sw == pytest.approx([4.95], abs=1e-9)


def test_21_potential_steps_used_when_available():
    """#21: with the potential, its jumps are the steps, whatever the current does."""
    t = np.arange(0, 30, 0.1)
    E = np.where((t // 10) % 2 == 0, 0.3, -0.5)
    I = 1e-6 * np.ones_like(t)  # no spike at all
    sw = merit.detect_switches(t, I, E)
    assert sw == pytest.approx([9.95, 19.95], abs=1e-9)


# ─── #22 · τ of a flat signal ─────────────────────────────────────────────────


@pytest.mark.parametrize("noise", [0.0, 1e-3])
def test_22_flat_signal_has_no_tau(noise):
    """#22: a constant signal over 5 s gave τ = 1.0 s; it must be NaN and stay out."""
    t = np.arange(0, 5.0001, 0.05)
    y = 0.5 + noise * np.random.default_rng(0).standard_normal(t.size)
    st = merit.step_response(t, y, [0.0])
    assert np.isnan(st.iloc[0].tau_s)
    assert np.isnan(st.iloc[0].t95_s)
    st["channel"] = "Y"
    summ = merit.summary_table(st)
    assert summ.empty or not (summ.quantity == "τ (first order)").any()


def test_22_unidentifiable_tau_is_rejected():
    """#22: a signal running away from its start has no first-order τ.

    The unconstrained fit returned τ ≈ 8 × 10⁴ s for this 5 s step, with R² = 0.85.
    """
    t = np.arange(0, 5.0001, 0.05)
    y = 1.0 - 0.01 * np.exp(t / 0.3)
    st = merit.step_response(t, y, [0.0])
    assert np.isnan(st.iloc[0].tau_s)
    assert st.iloc[0].tau_note


# ─── #25 · WCAG contrast ──────────────────────────────────────────────────────


def test_25_wcag_only_on_luminance_and_channel_ratios_renamed():
    """#25: R, G and B steps carry no WCAG value; the offset ratio is directional."""
    t, R, _ = _step(0.8, 0.2, 0.5, np.zeros_like)
    rgb = merit.step_response(t, R, [0.0])
    assert "CR_wcag" not in rgb or rgb.CR_wcag.isna().all()
    assert rgb.iloc[0].CR_offset_dir == pytest.approx(0.85 / 0.25, rel=1e-3)
    y = merit.step_response(t, R, [0.0], luminance=True)
    assert y.iloc[0].CR_wcag == pytest.approx(0.85 / 0.25, rel=1e-3)
    assert merit.wcag_contrast(0.2, 0.8) == merit.wcag_contrast(0.8, 0.2) > 1


def test_25_two_state_wcag_orders_lighter_over_darker(synthetic_video):  # noqa: F811
    """#25: with the coloured state given as A, the WCAG ratio was below 1."""
    cfg = pipeline.Config(
        source=str(synthetic_video),
        fps=10.0,
        rois={**{k: list(v) for k, v in PATCHES.items()}, "WE": list(WE)},
        patches=list(PATCHES),
        electrodes=["WE"],
    )
    res = pipeline.two_states(
        cfg,
        pipeline.State("coloured", frame=110),
        pipeline.State("bleached", frame=50),
        n_avg=2,
        draws=500,
    )
    d = res["differences"]
    w = d[d.quantity.str.contains("WCAG")]
    assert len(w) == 1 and w.iloc[0].value > 1 and w.iloc[0].ci95_low >= 1
