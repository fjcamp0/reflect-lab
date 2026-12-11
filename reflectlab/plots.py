"""
plots.py — the figures of a run, as matplotlib Figures (shown by the app, saved as PNG).

Channel colours are physical (R red, G green, B blue, Y black); the BCMaterials dark
blue marks the electrochemical trace and orange the step times.

Inputs:  pipeline results.
Outputs: matplotlib Figure objects; fig_png() turns one into PNG bytes.
"""

from __future__ import annotations

import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

CH = {"R": "#C0392B", "G": "#27AE60", "B": "#2E86C1", "Y": "#2E2E2E"}
BLUE, ORANGE, GREY = "#0D52A0", "#FABA63", "#747373"


def fig_png(fig) -> bytes:
    """PNG bytes of a figure (150 dpi), and close it."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


def calibration(cal):
    """Decoded patch values against references, per channel, with the fitted line."""
    fig, axs = plt.subplots(1, 2, figsize=(8, 3.4))
    f = cal.fit
    for j, c in enumerate("RGB"):
        ref = cal.refs[:, j]
        axs[0].plot(ref, f.residuals[:, j] * 100, "o-", color=CH[c], ms=4, label=c)
        x = np.linspace(0, max(1.0, ref.max()), 50)
        axs[1].plot(x, f.gains[j] * x + f.offsets[j], color=CH[c], lw=0.8)
        axs[1].plot(
            ref, (f.residuals[:, j] + ref) * f.gains[j] + f.offsets[j], "o", color=CH[c], ms=4
        )
    axs[0].axhline(0, color=GREY, lw=0.6)
    axs[0].set_xlabel("reference reflectance")
    axs[0].set_ylabel(
        "leave-one-out error / % reflectance"
        if f.curves is not None
        else "residual / % reflectance"
    )
    axs[0].legend(fontsize=7)
    axs[1].set_xlabel("reference reflectance")
    axs[1].set_ylabel("decoded patch value")
    if f.curves is not None:
        # Draw the interpolated curves themselves rather than a straight line.
        axs[1].cla()
        for j, c in enumerate("RGB"):
            cv = f.curves[j]
            v = np.exp(np.linspace(np.log(cv.lo) - 0.2, np.log(cv.hi) + 0.05, 200))
            axs[1].plot(v, cv(v), color=CH[c], lw=0.9)
            axs[1].plot(np.exp(cv.x), np.exp(cv.y), "o", color=CH[c], ms=4)
        axs[1].set_xlabel("encoded value (code / 255)")
        axs[1].set_ylabel("reference reflectance")
    title = f"{f.model}" + (f", γ = {f.gamma:.2f}" if f.a is not None else "")
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    return fig


def profile(cal):
    """Sum of squares against γ for the fitted family (the meaningful version of 'r vs γ')."""
    f = cal.fit
    fig, ax = plt.subplots(figsize=(4.2, 3))
    if f.profile is None:
        ax.text(0.5, 0.5, "fixed curve: no γ profile", ha="center", transform=ax.transAxes)
        return fig
    g, sse = f.profile
    ax.semilogy(g, sse, color=BLUE)
    if f.gamma_ci95:
        ax.axvspan(*f.gamma_ci95, color=ORANGE, alpha=0.3, label="95 % interval")
        ax.legend(fontsize=7)
    ax.set_xlabel("γ")
    ax.set_ylabel("sum of squared residuals")
    fig.tight_layout()
    return fig


def traces(refl, electrodes, e=None, offset=0.0, steps=None):
    """Reflectance per channel against time, with the current underneath."""
    n = 2 if e is not None and e.t is not None else 1
    fig, axs = plt.subplots(n, 1, figsize=(8, 3.2 * n), sharex=True, squeeze=False)
    ax = axs[0, 0]
    for el in electrodes:
        for c in "RGB":
            ax.plot(
                refl.t_s,
                refl[f"{el}_R{c}"],
                color=CH[c],
                lw=0.9,
                label=f"{el} {c}" if len(electrodes) > 1 else c,
            )
        ax.plot(
            refl.t_s,
            refl[f"{el}_Y"],
            color=CH["Y"],
            lw=0.9,
            ls="--",
            label=f"{el} Y" if len(electrodes) > 1 else "Y",
        )
    ax.set_ylabel("reflectance")
    ax.legend(fontsize=7, ncol=4)
    if steps is not None:
        for s in steps:
            for a in axs[:, 0]:
                a.axvline(s, color=ORANGE, lw=0.6)
    if n == 2:
        axs[1, 0].plot(e.t - offset, e.I * 1e3, color=BLUE, lw=0.8)
        axs[1, 0].set_ylabel("I / mA")
    axs[-1, 0].set_xlabel("t / s (optical clock)")
    fig.tight_layout()
    return fig


def cv(cvt, electrodes):
    """CV: current and d(OD)/dt against potential (derivative voltabsorptogram)."""
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.6))
    axs[0].plot(cvt.E_V, cvt.I_A * 1e3, color=BLUE, lw=0.9)
    axs[0].set_xlabel("E / V")
    axs[0].set_ylabel("I / mA")
    for el in electrodes:
        for c in ("RR", "RG", "RB"):
            axs[1].plot(cvt.E_V, cvt[f"{el}_dOD_dt_{c}"], color=CH[c[1]], lw=0.8, label=c[1])
    axs[1].set_xlabel("E / V")
    axs[1].set_ylabel("d(ΔOD)/dt / s⁻¹")
    axs[1].legend(fontsize=7)
    fig.tight_layout()
    return fig


def dod_map(m, channel: str = "Y", mask=None, crop=None, title: str | None = None):
    """A ΔOD map with its colour bar; an optional mask drawn as an outline.

    Diverging colours centred on ΔOD = 0 (no change white), symmetric limits at the 99.5th
    percentile of |ΔOD|, so a darkening and a lightening of the same size look alike.
    `crop` = (x, y, w, h) in map pixels restricts the view.
    """
    d = m.channel(channel)
    if crop is not None:
        x, y, w, h = crop
        d = d[y : y + h, x : x + w]
        mask = mask[y : y + h, x : x + w] if mask is not None else None
    lim = float(np.nanpercentile(np.abs(d), 99.5)) or 1.0
    h, w = d.shape
    fig, ax = plt.subplots(figsize=(4.2, 4.2 * h / w + 0.4) if w >= h else (3.4, 3.4 * h / w))
    im = ax.imshow(d, cmap="RdBu_r", vmin=-lim, vmax=lim, interpolation="nearest")
    if mask is not None and mask.any():
        ax.contour(mask.astype(float), levels=[0.5], colors="black", linewidths=0.8)
    cb = fig.colorbar(im, ax=ax, shrink=0.85)
    cb.set_label(f"ΔOD, {channel}")
    a, b = m.labels
    ax.set_title(title or f"{a} → {b}", fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])
    fig.tight_layout()
    return fig
