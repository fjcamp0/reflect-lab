"""
merit.py — figures of merit of an electrochromic electrode from coupled optical and
electrochemical records.

Definitions (as in Velasco et al., Electrochim. Acta 2025, and Mortimer, Annu. Rev.
Mater. Res. 2011, 41, 241):

    contrast ratio      CR = R_bleached / R_coloured                       (eq. 1)
    WCAG contrast       CR_Y = (Y_light + 0.05) / (Y_dark + 0.05)          (eq. 3)
                        luminance only, lighter over darker, so CR_Y ≥ 1
    offset ratio        (R_bleached + 0.05) / (R_coloured + 0.05) for any channel:
                        the same arithmetic, but directional and not WCAG
    optical density     ΔOD = log10(R_bleached / R_coloured)
    response time       t_x: time after the potential step at which x % of the
                        optical change has happened (t90, t95)
    first-order τ       R(t) = R_∞ + (R_0 − R_∞) exp(−(t − t_s)/τ), τ > 0
    charge              Q = ∫ I dt over the step, per unit area
    colouration eff.    η = ΔOD95 / (Q95 / A)   (cm² C⁻¹), where ΔOD95 is the optical
                        density change between the reflectance at the switch and the
                        reflectance actually reached at t95, and Q95 the charge passed
                        up to t95 (Velasco et al., eq. 2: η = ΔA / Q, "the charge
                        involved in a 90% or 95% change"). For colouring and bleaching.

In reflection the light crosses the film twice, so ΔOD from reflectance is twice the
single-pass absorbance change: η values from reflectance are not directly comparable
with transmission η unless halved. This module reports the reflectance value and says so.

Potential steps are found in the potential when the record has it, else in the
current (each step reverses its sign and gives a spike), or given explicitly.

Inputs:  time arrays (s), optical signal (any linear unit), current (A).
Outputs: pandas DataFrames, one row per step.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import optimize


def contrast_ratio(r_bleached, r_coloured):
    """Eq. 1: ratio of the bleached to the coloured reflectance."""
    return np.asarray(r_bleached, float) / np.asarray(r_coloured, float)


def delta_od(r_bleached, r_coloured):
    """Change in optical density between bleached and coloured states (reflectance)."""
    return np.log10(contrast_ratio(r_bleached, r_coloured))


def _merge_close(times, min_gap_s: float) -> np.ndarray:
    """Keep the first of every group of times closer than `min_gap_s` to the last kept."""
    keep = []
    for s in times:
        if not keep or s - keep[-1] >= min_gap_s:
            keep.append(float(s))
    return np.array(keep)


def detect_switches(
    t,
    I,
    E=None,
    jump_factor: float = 20.0,
    min_gap_s: float | None = None,
    min_step_V: float = 0.01,
):
    """Times of potential steps, from the potential if given, else from the current.

    Potential: a step is a jump |ΔE| larger than both `jump_factor` times the median
    |ΔE| and `min_step_V`. The current is not looked at.

    Current only: a sample counts when |ΔI| exceeds `jump_factor` times the median |ΔI|
    and either |I| grows (the onset of a spike, not its decay) or the current reverses
    its sign (+1 → −1, or to a smaller current of the other sign, where |I| does not
    grow). No test on the sign before the step otherwise: once the tail has decayed
    into the noise its sign is random. Thresholds on |I| itself failed on the WO3
    data: short pulses never let the current decay, and small steps fall below a
    fraction of the largest spike.

    Either way the switch time is placed half-way between the two samples on either
    side of the jump, and samples closer than `min_gap_s` to an accepted one belong
    to the same step.
    """
    t, I = np.asarray(t, float), np.asarray(I, float)
    if min_gap_s is None:
        min_gap_s = 5 * float(np.median(np.diff(t)))
    if E is not None:
        E = np.asarray(E, float)
        ok = np.isfinite(E)
        if E.shape == t.shape and ok.sum() > 1 and np.ptp(E[ok]) >= min_step_V:
            tt, EE = t[ok], E[ok]
            dE = np.abs(np.diff(EE))
            k = np.flatnonzero(dE > max(jump_factor * np.median(dE), min_step_V)) + 1
            return _merge_close(0.5 * (tt[k - 1] + tt[k]), min_gap_s)
    d = np.abs(np.diff(I))
    big = jump_factor * np.median(d)
    onset = np.abs(I[1:]) > np.abs(I[:-1])
    reversal = I[1:] * I[:-1] < 0
    k = np.flatnonzero((d > big) & (onset | reversal)) + 1
    return _merge_close(0.5 * (t[k - 1] + t[k]), min_gap_s)


def detect_switches_optical(
    t, signal, smooth_pts: int = 5, rel_threshold: float = 0.25, min_gap_s: float = 2.0
):
    """Step times from the optical trace alone, for videos without an electrochemical file.

    The signal is smoothed, its derivative taken, and every run where |dy/dt| exceeds
    `rel_threshold` of its largest value is one step. The step time is the start of
    the run, moved back to where the derivative first rose above 5 % of the run's peak,
    so that it marks the onset of the change rather than its fastest point. Use the
    potentiostat's switch times instead whenever they are available.
    """
    t, y = np.asarray(t, float), np.asarray(signal, float)
    if smooth_pts > 1:
        y = np.convolve(y, np.ones(smooth_pts) / smooth_pts, mode="same")
    d = np.abs(np.gradient(y, t))
    d[:smooth_pts] = d[-smooth_pts:] = 0  # edge effects of the moving average
    on = d > rel_threshold * d.max()
    starts = np.flatnonzero(on[1:] & ~on[:-1]) + 1
    times = []
    for s in starts:
        e = s
        while e < d.size and on[e]:
            e += 1
        peak = d[s:e].max()
        k = s
        while k > 0 and d[k - 1] > 0.05 * peak:
            k -= 1
        if not times or t[k] - times[-1] >= min_gap_s:
            times.append(float(t[k]))
    return np.array(times)


def _first_order(t, r_inf, r0, tau, ts):
    """First-order approach to r_inf from r0, starting at ts."""
    return r_inf + (r0 - r_inf) * np.exp(-np.clip(t - ts, 0, None) / tau)


def _time_to(t, y, y0, y_end, frac):
    """First time at which y has covered `frac` of the change y0 → y_end (interpolated)."""
    prog = (y - y0) / (y_end - y0)
    k = np.flatnonzero(prog >= frac)
    if k.size == 0:
        return np.nan
    j = int(k[0])
    if j == 0:
        return float(t[0])
    # Linear interpolation between the samples that bracket the crossing.
    p0, p1 = prog[j - 1], prog[j]
    return float(t[j - 1] + (frac - p0) / (p1 - p0) * (t[j] - t[j - 1]))


def _coverage_problem(t, t0: float, t1: float) -> str:
    """Why the current record t cannot give the charge from t0 to t1 ('' if it can).

    The record must have a sample within two sampling intervals of each end (a switch
    detected in a one-sample gap of the record lies 1.5 intervals from the next sample)
    and no gap longer than five sampling intervals in between.
    """
    if t.size < 2:
        return "current record has fewer than two samples"
    dt = float(np.median(np.diff(t))) * (1 + 1e-9)
    if not np.any((t > t0) & (t < t1)):
        return "no current sample inside the interval"
    within = t[(t >= t0) & (t <= t1)]
    if within[0] - t0 > 2 * dt:
        return f"current record does not cover the start ({t0:.4g} s)"
    if t1 - within[-1] > 2 * dt:
        return f"current record does not cover the end ({t1:.4g} s)"
    if within.size > 1 and np.max(np.diff(within)) > 5 * dt:
        return "current record has a gap longer than five sampling intervals"
    return ""


def charge_between(t, I, t0: float, t1: float, end: str = "hold") -> tuple[float, str]:
    """(∫ I dt from t0 to t1, reason it is NaN or '').

    Integrated by trapezoids over the samples strictly inside (t0, t1) plus a value
    inserted at each end. Boundary convention: a switch is a discontinuity of the
    current, and a sample taken exactly at a switch belongs to the step that starts
    there. So the current at the start t0 is the sample at t0 if there is one, else
    the first sample inside the interval, held back to t0; with end="hold" (t1 is the
    next switch) the current at t1 is the last sample before t1, held forward. Linear
    interpolation across the jump would mix in the other step's current. With
    end="interp" (t1 inside a step, such as t95, where the current is continuous) the
    current at t1 is interpolated linearly between the samples on either side.
    """
    t, I = np.asarray(t, float), np.asarray(I, float)
    why = _coverage_problem(t, t0, t1)
    if why:
        return np.nan, why
    m = (t > t0) & (t < t1)
    ti, Ii = t[m], I[m]
    at0 = np.flatnonzero(t == t0)
    i0 = I[at0[0]] if at0.size else Ii[0]
    i1 = float(np.interp(t1, t, I)) if end == "interp" else Ii[-1]
    tt, ii = np.r_[t0, ti, t1], np.r_[i0, Ii, i1]
    return float(np.sum(0.5 * (ii[1:] + ii[:-1]) * np.diff(tt))), ""


def _noise_sd(y) -> float:
    """Sample-to-sample noise of a trace: robust SD of its first differences / √2."""
    d = np.diff(np.asarray(y, float))
    if d.size < 2:
        return 0.0
    return float(1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2))


def wcag_contrast(y1, y2):
    """Eq. 3 (WCAG) of two luminances on a 0–1 scale, lighter over darker, so ≥ 1.

    The 0.05 stands for flare. Only for luminance Y: on a single R, G or B channel the
    same arithmetic is not WCAG contrast.
    """
    y1, y2 = np.asarray(y1, float), np.asarray(y2, float)
    return (np.maximum(y1, y2) + 0.05) / (np.minimum(y1, y2) + 0.05)


def step_response(
    t_opt,
    signal,
    switches,
    t_ec=None,
    I=None,
    area_cm2: float | None = None,
    plateau_fraction: float = 0.1,
    end_time: float | None = None,
    luminance: bool = False,
    min_snr: float = 5.0,
) -> pd.DataFrame:
    """Per-step optical and electrical figures of merit.

    t_opt, signal: optical trace (reflectance, R channel, Y...), linear units.
    switches: step times (s), on the same clock as t_opt.
    t_ec, I: current record (A), on the same clock, for the charge.
    area_cm2: electrode area, for charge density and colouration efficiency.
    plateau_fraction: final fraction of each step averaged as its end value.
    luminance: the signal is luminance Y on a 0–1 scale, so the WCAG contrast
        (eq. 3) applies to it; for R, G or B it does not.
    min_snr: a step whose optical change is not larger than `min_snr` times the
        sample-to-sample noise has no response time, τ or η (NaN, with `tau_note`).

    Charge: Q_C over the whole step and Q95_C up to t95, by `charge_between` (the
    current at a switch is held from the first sample inside the step). If the
    current record does not cover the interval, they are NaN and `Q_note` says why.
    """
    t_opt, sig = np.asarray(t_opt, float), np.asarray(signal, float)
    sw = np.asarray(switches, float)
    last = end_time if end_time is not None else float(t_opt[-1])
    bounds = list(zip(sw, [*sw[1:], last], strict=True))
    has_ec = t_ec is not None and I is not None
    if has_ec:
        te_arr, I_arr = np.asarray(t_ec, float), np.asarray(I, float)
    rows = []
    for n, (ts, te) in enumerate(bounds):
        m = (t_opt >= ts) & (t_opt <= te)
        if m.sum() < 5:
            continue
        tt, yy = t_opt[m], sig[m]
        y0 = float(np.interp(ts, t_opt, sig))
        n_end = max(int(plateau_fraction * yy.size), 2)
        y_end = float(np.mean(yy[-n_end:]))
        change = y_end - y0
        # A change lost in the noise has no time scale: τ, t_x and η are undefined.
        resolved = bool(change != 0 and abs(change) > min_snr * _noise_sd(yy))
        colouring = change < 0
        row = {
            "step": n + 1,
            "t_switch_s": ts,
            "duration_s": te - ts,
            "process": "colouring" if colouring else "bleaching",
            "signal_start": y0,
            "signal_end": y_end,
            "change_resolved": resolved,
        }
        for x in (50, 90, 95):
            row[f"t{x}_s"] = _time_to(tt, yy, y0, y_end, x / 100) - ts if resolved else np.nan
        # The 95 % point is unreliable when the plateau has not been reached: flag it.
        row["plateau_reached"] = bool(np.isfinite(row["t95_s"]) and row["t95_s"] < 0.8 * (te - ts))
        row["tau_s"], row["tau_fit_r2"], row["tau_note"] = _fit_tau(tt, yy, ts, te, y0, y_end, row)
        # ΔOD between the switch and the reflectance actually reached at t95, oriented
        # bleached over coloured for both processes.
        t95 = ts + row["t95_s"]
        row["dOD95"] = np.nan
        if np.isfinite(t95):
            r95 = float(np.interp(t95, tt, yy))
            rb, rc = (y0, r95) if colouring else (r95, y0)
            if rb > 0 and rc > 0:
                row["dOD95"] = float(np.log10(rb / rc))
        if has_ec:
            row["Q_C"], row["Q_note"] = charge_between(te_arr, I_arr, ts, te, end="hold")
            row["Q95_C"] = np.nan
            if np.isfinite(t95) and np.isfinite(row["Q_C"]):
                row["Q95_C"], _ = charge_between(te_arr, I_arr, ts, t95, end="interp")
            if area_cm2:
                row["q_C_cm2"] = row["Q_C"] / area_cm2
                q95 = abs(row["Q95_C"]) / area_cm2
                row["eta_cm2_C"] = row["dOD95"] / q95 if q95 > 0 else np.nan
        rows.append(row)
    df = pd.DataFrame(rows)
    return _pair_steps(df, luminance)


def _fit_tau(tt, yy, ts, te, y0, y_end, row) -> tuple[float, float, str]:
    """(τ, R², note) of a first-order fit to one step; NaN and a reason when undefined.

    τ is constrained positive, and rejected when longer than the step: then less than
    63 % of the change happens inside it and τ is an extrapolation.
    """
    if not row["change_resolved"]:
        return np.nan, np.nan, "change not resolved from the noise"
    dur = te - ts
    tau_min = 1e-6 * dur
    tau0 = max(row["t50_s"], 1e-3) / np.log(2) if np.isfinite(row["t50_s"]) else 0.2 * dur
    try:
        p, _ = optimize.curve_fit(
            lambda x, r_inf, r0, tau: _first_order(x, r_inf, r0, tau, ts),
            tt,
            yy,
            p0=(y_end, y0, max(tau0, 2 * tau_min)),
            bounds=([-np.inf, -np.inf, tau_min], [np.inf, np.inf, np.inf]),
            max_nfev=5000,
        )
    except (RuntimeError, ValueError):
        return np.nan, np.nan, "fit failed"
    tau = float(p[2])
    if not np.isfinite(tau) or tau <= 1.01 * tau_min:
        return np.nan, np.nan, "fit failed (τ at its lower bound)"
    if tau > dur:
        return np.nan, np.nan, "τ longer than the step"
    fit = _first_order(tt, *p, ts)
    r2 = float(1 - np.sum((yy - fit) ** 2) / np.sum((yy - np.mean(yy)) ** 2))
    return tau, r2, ""


def _pair_steps(df: pd.DataFrame, luminance: bool = False) -> pd.DataFrame:
    """Add CR, ΔOD and the offset ratios to each colouring step.

    The bleached level is the step's start and the coloured one its end. CR_offset_dir
    is (R_bleached + 0.05) / (R_coloured + 0.05) for any channel, directional; CR_wcag
    is the WCAG contrast (eq. 3), filled only when the signal is luminance.
    """
    if df.empty:
        return df
    for c in ("CR", "dOD", "CR_offset_dir", "CR_wcag"):
        df[c] = np.nan
    for k in df.index:
        if df.at[k, "process"] != "colouring":
            continue
        rb, rc = df.at[k, "signal_start"], df.at[k, "signal_end"]
        if rb > 0 and rc > 0:
            df.at[k, "CR"] = rb / rc
            df.at[k, "dOD"] = np.log10(rb / rc)
            df.at[k, "CR_offset_dir"] = (rb + 0.05) / (rc + 0.05)
            if luminance:
                df.at[k, "CR_wcag"] = float(wcag_contrast(rb, rc))
    return df


def summarise(steps: pd.DataFrame) -> pd.DataFrame:
    """Mean ± SD of the figures of merit, by process (colouring / bleaching).

    NaN values (unresolved changes, failed fits, uncovered charge) are left out.
    """
    cols = [
        c
        for c in ("CR", "dOD", "dOD95", "t90_s", "t95_s", "tau_s", "eta_cm2_C", "Q_C")
        if c in steps
    ]
    g = steps.groupby("process")[cols]
    out = g.mean().add_suffix("_mean").join(g.std().add_suffix("_sd"))
    out["n_steps"] = steps.groupby("process").size()
    return out


def optical_derivative(t, signal, smooth_pts: int = 5):
    """d(ΔOD)/dt of an optical trace, the optical analogue of current.

    ΔOD(t) = −log10(R(t)/R(0)). For a CV, plotting this against potential next to the
    current gives the derivative voltabsorptogram: where they coincide, the charge
    passed is colouring the film; where the current has no optical counterpart it is
    capacitive or goes to processes without colour change.
    """
    t, s = np.asarray(t, float), np.asarray(signal, float)
    od = -np.log10(s / s[0])
    if smooth_pts > 1:
        kern = np.ones(smooth_pts) / smooth_pts
        od = np.convolve(od, kern, mode="same")
    return np.gradient(od, t)


# ─── Summary with uncertainties ───────────────────────────────────────────────

# Quantity → (column in the step table, unit, processes it applies to).
SUMMARY_QUANTITIES = {
    "CR": ("CR", "", ("colouring",)),
    "CR (WCAG, eq. 3)": ("CR_wcag", "", ("colouring",)),
    "CR offset, (Rb + 0.05)/(Rc + 0.05)": ("CR_offset_dir", "", ("colouring",)),
    "ΔOD": ("dOD", "", ("colouring",)),
    "ΔOD at t95": ("dOD95", "", ("colouring", "bleaching")),
    "t90": ("t90_s", "s", ("colouring", "bleaching")),
    "t95": ("t95_s", "s", ("colouring", "bleaching")),
    "τ (first order)": ("tau_s", "s", ("colouring", "bleaching")),
    "Q": ("Q_C", "C", ("colouring", "bleaching")),
    "η": ("eta_cm2_C", "cm² C⁻¹", ("colouring", "bleaching")),
}


def describe(values) -> dict:
    """n, mean, SD, SEM and the 95 % confidence interval of the mean (Student's t).

    With the 2–6 repeated steps of a typical experiment the t quantile matters:
    t(0.975, 1) = 12.7, t(0.975, 3) = 3.18, so the interval is much wider than ±2 SEM.
    """
    from scipy import stats as _st

    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    n = v.size
    out = {
        "n": n,
        "mean": np.nan,
        "sd": np.nan,
        "sem": np.nan,
        "ci95_low": np.nan,
        "ci95_high": np.nan,
    }
    if n == 0:
        return out
    out["mean"] = float(v.mean())
    if n > 1:
        sd = float(v.std(ddof=1))
        sem = sd / np.sqrt(n)
        h = float(_st.t.ppf(0.975, n - 1)) * sem
        out.update(sd=sd, sem=sem, ci95_low=out["mean"] - h, ci95_high=out["mean"] + h)
    return out


def summary_table(steps: pd.DataFrame, colour: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per figure of merit, channel and process, with its uncertainty.

    The uncertainty is the step-to-step scatter (repeatability of the experiment);
    it does not include calibration error, which is common to every step and shifts
    them all together.
    """
    rows = []
    group_keys = ["electrode"] if "electrode" in steps else []
    for keys, g in steps.groupby(group_keys) if group_keys else [((), steps)]:
        el = keys[0] if isinstance(keys, tuple) and keys else keys
        for qname, (col, unit, procs) in SUMMARY_QUANTITIES.items():
            if col not in g:
                continue
            for ch in g["channel"].unique() if "channel" in g else [""]:
                for pr in procs:
                    sub = (
                        g[(g["channel"] == ch) & (g["process"] == pr)]
                        if "channel" in g
                        else g[g["process"] == pr]
                    )
                    d = describe(sub[col])
                    if d["n"]:
                        rows.append(
                            {
                                "electrode": el,
                                "quantity": qname,
                                "channel": ch,
                                "process": pr,
                                "unit": unit,
                                **d,
                            }
                        )
        if colour is not None and not colour.empty:
            c = colour[colour["electrode"] == el] if "electrode" in colour else colour
            for qname, col in (("ΔE*ab", "dE76"), ("ΔE00", "dE00")):
                d = describe(c[col])
                if d["n"]:
                    rows.append(
                        {
                            "electrode": el,
                            "quantity": qname,
                            "channel": "Lab",
                            "process": "bleached ↔ coloured",
                            "unit": "",
                            **d,
                        }
                    )
            for state in ("bleached", "coloured"):
                for comp in ("L", "a", "b"):
                    d = describe(c[f"{comp}_{state}"])
                    if d["n"]:
                        rows.append(
                            {
                                "electrode": el,
                                "quantity": f"{comp}*",
                                "channel": "Lab",
                                "process": state,
                                "unit": "",
                                **d,
                            }
                        )
    return pd.DataFrame(rows)


def fmt_pm(m: float, s: float) -> str:
    """'mean ± SD' with the decimals set by two significant digits of the SD."""
    if not np.isfinite(m):
        return ""
    if not np.isfinite(s) or s == 0:
        return f"{m:.3g}"
    dec = max(0, 1 - int(np.floor(np.log10(abs(s)))))
    return f"{m:.{dec}f} ± {s:.{dec}f}"


def format_summary(summary: pd.DataFrame) -> pd.DataFrame:
    """The summary as text: 'mean ± SD' with a sensible number of digits, n, and the CI."""

    fmt = fmt_pm

    out = summary[["electrode", "quantity", "channel", "process", "unit", "n"]].copy()
    out["mean ± SD"] = [fmt(m, s) for m, s in zip(summary["mean"], summary["sd"], strict=True)]
    # A confidence interval from two steps uses t(0.975, 1) = 12.7 and says almost
    # nothing; it is shown from three steps on.
    out["95 % CI"] = [
        "—"
        if n < 3 or not np.isfinite(lo)
        else f"{fmt(lo, s).split(' ±')[0]} – {fmt(hi, s).split(' ±')[0]}"
        for n, lo, hi, s in zip(
            summary["n"], summary["ci95_low"], summary["ci95_high"], summary["sd"], strict=True
        )
    ]
    return out
