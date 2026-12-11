"""
merit.py — figures of merit of an electrochromic electrode from coupled optical and
electrochemical records.

Definitions (as in Velasco et al., Electrochim. Acta 2025, and Mortimer, Annu. Rev.
Mater. Res. 2011, 41, 241):

    contrast ratio      CR = R_bleached / R_coloured                       (eq. 1)
    WCAG contrast       CR_Y = (Y_light + 0.05) / (Y_dark + 0.05)          (eq. 3)
    optical density     ΔOD = log10(R_bleached / R_coloured)
    response time       t_x: time after the potential step at which x % of the
                        optical change has happened (t90, t95)
    first-order τ       R(t) = R_∞ + (R_0 − R_∞) exp(−(t − t_s)/τ)
    charge              Q = ∫ I dt over the step, per unit area
    colouration eff.    η = ΔOD / (Q / A)   (cm² C⁻¹), at the same conversion

In reflection the light crosses the film twice, so ΔOD from reflectance is twice the
single-pass absorbance change: η values from reflectance are not directly comparable
with transmission η unless halved. This module reports the reflectance value and says so.

Potential steps are found in the current (each step reverses its sign and gives a
spike) or given explicitly as switch times.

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


def detect_switches(t, I, jump_factor: float = 20.0, min_gap_s: float | None = None):
    """Times of potential steps: the onsets of abrupt current spikes.

    A step changes the current between two samples by far more than anything else in
    the record does, so a sample counts when |ΔI| exceeds `jump_factor` times the median
    |ΔI| and |I| grows (the onset of a spike, not its decay). Samples closer than
    `min_gap_s` to an accepted one belong to the same spike. No sign test: once the
    tail has decayed into the noise, its sign before the step is random. Thresholds on
    |I| itself failed on the WO3 data: short pulses never let the current decay, and
    small steps fall below a fraction of the largest spike. The switch time is placed
    half-way between the two samples on either side of the jump.
    """
    t, I = np.asarray(t, float), np.asarray(I, float)
    d = np.abs(np.diff(I))
    big = jump_factor * np.median(d)
    k = np.flatnonzero((d > big) & (np.abs(I[1:]) > np.abs(I[:-1]))) + 1
    times = 0.5 * (t[k - 1] + t[k])
    if min_gap_s is None:
        min_gap_s = 5 * float(np.median(np.diff(t)))
    keep = []
    for s in times:
        if not keep or s - keep[-1] >= min_gap_s:
            keep.append(float(s))
    return np.array(keep)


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


def step_response(
    t_opt,
    signal,
    switches,
    t_ec=None,
    I=None,
    area_cm2: float | None = None,
    plateau_fraction: float = 0.1,
    end_time: float | None = None,
) -> pd.DataFrame:
    """Per-step optical and electrical figures of merit.

    t_opt, signal: optical trace (reflectance, R channel, Y...), linear units.
    switches: step times (s), on the same clock as t_opt.
    t_ec, I: current record (A), on the same clock, for the charge.
    area_cm2: electrode area, for charge density and colouration efficiency.
    plateau_fraction: final fraction of each step averaged as its end value.
    """
    t_opt, sig = np.asarray(t_opt, float), np.asarray(signal, float)
    sw = np.asarray(switches, float)
    last = end_time if end_time is not None else float(t_opt[-1])
    bounds = list(zip(sw, [*sw[1:], last], strict=True))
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
        row = {
            "step": n + 1,
            "t_switch_s": ts,
            "duration_s": te - ts,
            "process": "colouring" if change < 0 else "bleaching",
            "signal_start": y0,
            "signal_end": y_end,
            "t50_s": _time_to(tt, yy, y0, y_end, 0.50) - ts,
            "t90_s": _time_to(tt, yy, y0, y_end, 0.90) - ts,
            "t95_s": _time_to(tt, yy, y0, y_end, 0.95) - ts,
        }
        # The 95 % point is unreliable when the plateau has not been reached: flag it.
        row["plateau_reached"] = bool(np.isfinite(row["t95_s"]) and row["t95_s"] < 0.8 * (te - ts))
        try:
            p, _ = optimize.curve_fit(
                lambda x, r_inf, r0, tau, ts=ts: _first_order(x, r_inf, r0, tau, ts),
                tt,
                yy,
                p0=(
                    y_end,
                    y0,
                    max(row["t50_s"], 1e-3) / np.log(2)
                    if np.isfinite(row["t50_s"])
                    else 0.2 * (te - ts),
                ),
                maxfev=5000,
            )
            fit = _first_order(tt, *p, ts)
            row["tau_s"] = float(p[2])
            row["tau_fit_r2"] = float(1 - np.sum((yy - fit) ** 2) / np.sum((yy - np.mean(yy)) ** 2))
        except (RuntimeError, ValueError):
            row["tau_s"], row["tau_fit_r2"] = np.nan, np.nan
        if t_ec is not None and I is not None:
            te_arr, I_arr = np.asarray(t_ec, float), np.asarray(I, float)
            me = (te_arr >= ts) & (te_arr <= te)
            if me.sum() >= 2:
                q = np.concatenate(
                    [[0.0], np.cumsum(0.5 * (I_arr[me][1:] + I_arr[me][:-1]) * np.diff(te_arr[me]))]
                )
                row["Q_C"] = float(q[-1])
                t95 = row["t95_s"] + ts
                if np.isfinite(t95):
                    row["Q95_C"] = float(np.interp(t95, te_arr[me], q))
                if area_cm2:
                    row["q_C_cm2"] = row["Q_C"] / area_cm2
        rows.append(row)
    df = pd.DataFrame(rows)
    return _pair_steps(df, area_cm2)


def _pair_steps(df: pd.DataFrame, area_cm2: float | None) -> pd.DataFrame:
    """Add CR, ΔOD and η to each colouring step, using the bleached level before it."""
    if df.empty:
        return df
    df["CR"] = np.nan
    df["dOD"] = np.nan
    df["CR_wcag"] = np.nan
    for k in df.index:
        if df.at[k, "process"] != "colouring":
            continue
        rb, rc = df.at[k, "signal_start"], df.at[k, "signal_end"]
        if rb > 0 and rc > 0:
            df.at[k, "CR"] = rb / rc
            df.at[k, "dOD"] = np.log10(rb / rc)
            # Eq. 3 (WCAG), meaningful for Y on a 0-1 scale: the 0.05 stands for flare.
            df.at[k, "CR_wcag"] = (rb + 0.05) / (rc + 0.05)
            if area_cm2 and "Q95_C" in df and np.isfinite(df.at[k, "Q95_C"]):
                # 95 % of the optical change over the charge passed to reach it.
                df.at[k, "eta_cm2_C"] = 0.95 * df.at[k, "dOD"] / abs(df.at[k, "Q95_C"] / area_cm2)
    return df


def summarise(steps: pd.DataFrame) -> pd.DataFrame:
    """Mean ± SD of the figures of merit, by process (colouring / bleaching)."""
    cols = [c for c in ("CR", "dOD", "t90_s", "t95_s", "tau_s", "eta_cm2_C", "Q_C") if c in steps]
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
    "ΔOD": ("dOD", "", ("colouring",)),
    "t90": ("t90_s", "s", ("colouring", "bleaching")),
    "t95": ("t95_s", "s", ("colouring", "bleaching")),
    "τ (first order)": ("tau_s", "s", ("colouring", "bleaching")),
    "Q": ("Q_C", "C", ("colouring", "bleaching")),
    "η": ("eta_cm2_C", "cm² C⁻¹", ("colouring",)),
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
