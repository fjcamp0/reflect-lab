"""
transfer.py — camera transfer functions: decode encoded pixel values to linear light,
and fit the one a camera applied from a grey checker of known reflectance.

Vocabulary. A camera or an app writes *encoded* values V in [0, 1] (8-bit codes / 255).
Decoding gives *linear* values L, proportional to the light that reached the sensor.
Standards define the pair exactly:

    sRGB (IEC 61966-2-1)    L = V / 12.92                 V ≤ 0.04045
                            L = ((V + 0.055) / 1.055)^2.4  otherwise
    Rec. 709 (ITU-R BT.709) L = V / 4.5                    V < 0.081
                            L = ((V + 0.099) / 1.099)^(1/0.45)
    BT.1886 display         L = V^2.4
    pure power              L = V^γ

A phone app that "applies gamma" may follow none of them exactly, so the exponent is
fitted. The fitted family keeps the shape of a standard (its offset `a`) and frees γ:

    L = ((V + a) / (1 + a))^γ      for V ≥ V_b,   V_b = a / (γ − 1)
    L = V / φ                      below,         φ = V_b / L(V_b)

The breakpoint V_b is where the straight line through the origin touches the power
segment, so the curve and its slope are continuous and it is monotonic for every γ > 1.
(Keeping the sRGB breakpoint 0.04045 while changing γ, as the 2025 Tecnalia code did,
breaks that: at γ = 4, code 10 decodes brighter than code 11.) With a = 0.055 and
γ = 2.4 this gives V_b = 0.0393, against sRGB's 0.04045; with a = 0.099 and γ = 1/0.45,
V_b = 0.081, Rec. 709 exactly.

The fit. Grey patches of known reflectance ρ_i (or luminance factor Y_i) are measured
in each channel j. The model is

    decode(V_ij; γ) = g_j · ρ_i  (+ o_j)

with one gain per channel, g_j, for exposure, illumination and white balance, and an
optional offset o_j for flare. For a given γ the gains are linear least squares, so γ
is found by minimising the profiled sum of squares. Pooling the three channels of four
greys gives 12 points for 4 parameters: the original method fitted one luminance per
patch, 4 points, and chose γ by Pearson r, which does not measure agreement with the
references at all (any γ that keeps the points on *a* line scores well).

Inputs:  arrays of encoded values in [0, 1].
Outputs: linear arrays; TransferFit records.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import optimize, stats

# Offsets `a` of the two standard shapes, used by the fitted families.
A_SRGB = 0.055
A_REC709 = 0.099

FAMILIES = {"power": 0.0, "srgb-type": A_SRGB, "rec709-type": A_REC709}
STANDARDS = ("linear", "srgb", "rec709", "bt1886")


# ─── Exact standards ──────────────────────────────────────────────────────────


def srgb_decode(v):
    """IEC 61966-2-1 sRGB: encoded [0, 1] → linear [0, 1]."""
    v = np.asarray(v, dtype=float)
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def srgb_encode(lin):
    """Inverse of srgb_decode."""
    lin = np.clip(np.asarray(lin, dtype=float), 0, None)
    return np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * lin ** (1 / 2.4) - 0.055)


def rec709_decode(v):
    """Inverse of the ITU-R BT.709 OETF: encoded [0, 1] → scene-linear [0, 1]."""
    v = np.asarray(v, dtype=float)
    return np.where(v < 0.081, v / 4.5, ((v + 0.099) / 1.099) ** (1 / 0.45))


def rec709_encode(lin):
    """ITU-R BT.709 OETF."""
    lin = np.clip(np.asarray(lin, dtype=float), 0, None)
    return np.where(lin < 0.018, 4.5 * lin, 1.099 * lin**0.45 - 0.099)


def decode_standard(v, name: str):
    """Decode with a named standard: 'linear', 'srgb', 'rec709' or 'bt1886'."""
    if name == "linear":
        return np.asarray(v, dtype=float)
    if name == "srgb":
        return srgb_decode(v)
    if name == "rec709":
        return rec709_decode(v)
    if name == "bt1886":
        return np.clip(np.asarray(v, dtype=float), 0, None) ** 2.4
    raise ValueError(f"unknown standard '{name}'; use one of {STANDARDS}")


# ─── The fitted family ────────────────────────────────────────────────────────


def _breakpoint(gamma: float, a: float) -> tuple[float, float]:
    """(V_b, φ) of the C¹ piecewise curve; V_b = 0 for a pure power law."""
    if a == 0:
        return 0.0, 1.0
    if gamma <= 1:
        raise ValueError(f"γ must exceed 1 for a curve with a linear toe (got {gamma})")
    vb = a / (gamma - 1)
    lb = ((vb + a) / (1 + a)) ** gamma
    return vb, vb / lb


def decode_family(v, gamma: float, a: float):
    """Decode with exponent γ and offset a (see module docstring). Monotonic for γ > 1."""
    v = np.clip(np.asarray(v, dtype=float), 0, None)
    if a == 0:
        return v**gamma
    vb, phi = _breakpoint(gamma, a)
    return np.where(v < vb, v / phi, ((v + a) / (1 + a)) ** gamma)


def encode_family(lin, gamma: float, a: float):
    """Inverse of decode_family."""
    lin = np.clip(np.asarray(lin, dtype=float), 0, None)
    if a == 0:
        return lin ** (1 / gamma)
    vb, phi = _breakpoint(gamma, a)
    lb = vb / phi
    return np.where(lin < lb, lin * phi, (1 + a) * lin ** (1 / gamma) - a)


# ─── Fitting ──────────────────────────────────────────────────────────────────


@dataclass
class TransferFit:
    """Result of fitting a transfer function to a grey checker."""

    model: str  # "power", "srgb-type", "rec709-type", or a fixed standard
    gamma: float  # exponent (NaN for 'linear'; 2.4 for srgb/bt1886; 1/0.45 for rec709)
    a: float | None  # family offset; None for an exact standard
    gains: np.ndarray  # one per channel
    offsets: np.ndarray  # one per channel (zeros unless fitted)
    rmse: float  # RMS residual, in reflectance units (same units as the references)
    n_points: int
    n_params: int
    gamma_ci95: tuple[float, float] | None  # profile-likelihood interval; None if not fitted
    residuals: np.ndarray  # (n_patch, n_channel), reflectance units
    profile: tuple[np.ndarray, np.ndarray] | None = None  # (γ grid, SSE) for plotting
    warnings: list[str] = field(default_factory=list)
    curves: list | None = None  # per-channel TileCurve, for model 'interpolation'

    def decode(self, v):
        """Decode encoded values with this fit's curve (gains not applied).

        For 'interpolation' the curve maps codes straight to reference units, so the
        gains are 1 and the offsets 0, and v must have one column per channel.
        """
        if self.curves is not None:
            v = np.asarray(v, dtype=float)
            return np.stack([c(v[..., j]) for j, c in enumerate(self.curves)], axis=-1)
        if self.a is None:
            return decode_standard(v, self.model)
        return decode_family(v, self.gamma, self.a)

    @property
    def aicc(self) -> float:
        """Small-sample Akaike criterion, to compare models fitted to the same points."""
        n, k = self.n_points, self.n_params
        sse = float(np.sum(self.residuals**2))
        if n - k - 1 <= 0 or sse <= 0:
            return float("nan")
        return n * np.log(sse / n) + 2 * k + 2 * k * (k + 1) / (n - k - 1)


def _as_2d(encoded, reference):
    """Encoded (n_patch, n_ch) and references broadcast to the same shape."""
    V = np.asarray(encoded, dtype=float)
    if V.ndim == 1:
        V = V[:, None]
    ref = np.asarray(reference, dtype=float)
    if ref.ndim == 1:
        ref = np.repeat(ref[:, None], V.shape[1], axis=1)
    if ref.shape != V.shape:
        raise ValueError(f"references {ref.shape} do not match measurements {V.shape}")
    if V.shape[0] < 2:
        raise ValueError(f"{V.shape[0]} calibration patch(es): at least two are needed")
    bad = ~np.isfinite(V) | ~np.isfinite(ref)
    if np.any(bad):
        rows = sorted({int(i) for i in np.argwhere(bad)[:, 0]})
        raise ValueError(f"calibration patch(es) {rows} are not finite (NaN or infinite)")
    for name, a in (("references", ref), ("measured values", V)):
        flat = [j for j in range(a.shape[1]) if np.ptp(a[:, j]) <= 0]
        if flat:
            raise ValueError(
                f"calibration {name} are the same for every patch in channel(s) {flat}: "
                "the curve cannot be determined"
            )
    if np.any((V < 0) | (V > 1)):
        raise ValueError("encoded values must be normalised to [0, 1]")
    return V, ref


def _gains(L: np.ndarray, ref: np.ndarray, offset: bool):
    """Per-channel gain (and offset) of L ≈ g·ref (+ o); returns g, o, SSE.

    One objective throughout (audit #11): the residual in reference units,
    r = (L − o)/g − ref, the quantity model comparison and the γ interval use. With
    a = 1/g and b = −o/g it is linear, r = a·L + b − ref, so the gains that minimise it
    come exactly from a least-squares regression of ref on L, and the SSE returned here
    is the profile of that objective over the gains at the given curve.
    """
    n_ch = L.shape[1]
    g, o = np.empty(n_ch), np.zeros(n_ch)
    sse = 0.0
    for j in range(n_ch):
        x, y = ref[:, j], L[:, j]
        if offset:
            A = np.column_stack([y, np.ones_like(y)])
            (a, b), *_ = np.linalg.lstsq(A, x, rcond=None)
        else:
            a, b = float(y @ x / (y @ y)), 0.0
        with np.errstate(divide="ignore", invalid="ignore"):
            g[j] = 1.0 / a
            o[j] = -b / a if offset else 0.0
        r = a * y + b - x
        sse += float(r @ r)
    return g, o, sse


def _finish(model, gamma, a, V, ref, L, offset, n_fit, profile=None, ci=None) -> TransferFit:
    """Assemble a TransferFit once the curve is fixed."""
    g, o, _ = _gains(L, ref, offset)
    res = (L - o) / g - ref
    n = V.size
    k = n_fit + V.shape[1] * (2 if offset else 1)
    warn = []
    if n - k <= 0:
        warn.append(f"{n} points for {k} parameters: the fit has no degrees of freedom left")
    elif n - k < 3:
        warn.append(f"only {n - k} degree(s) of freedom: treat the γ interval with caution")
    if np.any(g <= 0):
        warn.append("a channel gain is not positive: check the patch order")
    return TransferFit(
        model=model,
        gamma=gamma,
        a=a,
        gains=g,
        offsets=o,
        rmse=float(np.sqrt(np.mean(res**2))),
        n_points=n,
        n_params=k,
        gamma_ci95=ci,
        residuals=res,
        profile=profile,
        warnings=warn,
    )


def fit_standard(encoded, reference, name: str, offset: bool = False) -> TransferFit:
    """Fit only the gains, with the curve fixed to a named standard."""
    V, ref = _as_2d(encoded, reference)
    L = decode_standard(V, name)
    gamma = {"linear": 1.0, "srgb": 2.4, "rec709": 1 / 0.45, "bt1886": 2.4}[name]
    return _finish(name, gamma, None, V, ref, L, offset, n_fit=0)


def fit_family(
    encoded,
    reference,
    family: str = "srgb-type",
    offset: bool = False,
    gamma_range: tuple[float, float] = (1.05, 4.0),
) -> TransferFit:
    """Fit γ (and the gains) of one family to grey patches.

    encoded: (n_patch,) or (n_patch, n_channel) values in [0, 1].
    reference: (n_patch,) reflectance or luminance factor of each patch, or one per
        patch and channel.
    """
    if family not in FAMILIES:
        raise ValueError(f"unknown family '{family}'; use one of {list(FAMILIES)}")
    a = FAMILIES[family]
    V, ref = _as_2d(encoded, reference)

    def sse(gamma):
        return _gains(decode_family(V, gamma, a), ref, offset)[2]

    lo, hi = gamma_range
    grid = np.linspace(lo, hi, 300)
    prof = np.array([sse(gm) for gm in grid])
    k0 = int(np.argmin(prof))
    # Refine inside the bracket around the grid minimum.
    b_lo, b_hi = grid[max(k0 - 1, 0)], grid[min(k0 + 1, grid.size - 1)]
    res = optimize.minimize_scalar(
        sse, bounds=(b_lo, b_hi), method="bounded", options={"xatol": 1e-8}
    )
    gamma = float(res.x)
    sse_min = float(res.fun)

    n = V.size
    k = 1 + V.shape[1] * (2 if offset else 1)
    ci, at_edge = None, False
    if n - k > 0 and sse_min > 0:
        # Profile-likelihood interval for one parameter: SSE ≤ SSE_min (1 + F/(n−k)).
        # Its ends are found by root finding around the refined optimum (audit #12):
        # the grid only brackets them, and an end beyond the search range is the range
        # limit, flagged below.
        limit = sse_min * (1 + stats.f.ppf(0.95, 1, n - k) / (n - k))
        ends = []
        for side in (-1, 1):
            pts = grid[grid < gamma][::-1] if side < 0 else grid[grid > gamma]
            inner, end = gamma, None
            for gm in pts:
                if sse(gm) > limit:
                    end = optimize.brentq(lambda x: sse(x) - limit, *sorted((inner, gm)), xtol=1e-9)
                    break
                inner = gm
            if end is None:
                end, at_edge = (lo if side < 0 else hi), True
            ends.append(float(end))
        ci = (ends[0], ends[1])
    fit = _finish(family, gamma, a, V, ref, decode_family(V, gamma, a), offset, 1, (grid, prof), ci)
    if ci and at_edge:
        fit.warnings.append("the γ interval reaches the search range: γ is poorly determined")
    if abs(gamma - lo) < 1e-3 or abs(gamma - hi) < 1e-3:
        fit.warnings.append(f"γ = {gamma:.3f} sits at the edge of the search range {gamma_range}")
    return fit


def compare_models(encoded, reference, offset: bool = False) -> list[TransferFit]:
    """Fit every family and every fixed standard; sorted by RMS residual."""
    fits = [fit_family(encoded, reference, f, offset) for f in FAMILIES]
    fits += [fit_standard(encoded, reference, s, offset) for s in STANDARDS]
    return sorted(fits, key=lambda f: f.rmse)


# ─── Tile interpolation ───────────────────────────────────────────────────────


class TileCurve:
    """Monotone curve through the tiles of one channel: code → reference value.

    PCHIP (shape-preserving cubic) interpolation in log–log space, where a power law is a
    straight line: between two tiles the curve behaves like a local power law, whatever
    the camera did globally (lifted blacks, rolled-off highlights). Beyond the darkest
    and brightest tiles it continues as the power law of the end segment, which is the
    least committal guess; values there carry more uncertainty and are flagged by the
    caller.
    """

    def __init__(self, codes, refs):
        from scipy.interpolate import PchipInterpolator

        c = np.asarray(codes, dtype=float)
        r = np.asarray(refs, dtype=float)
        order = np.argsort(c)
        c, r = c[order], r[order]
        if np.any(np.diff(c) <= 0):
            raise ValueError("two tiles give the same code: they cannot both be used")
        if np.any(np.diff(r) <= 0):
            raise ValueError(
                "tile references do not increase with the code: check the tile order, "
                "or a tile is saturated or in a reflection"
            )
        if np.any(c <= 0) or np.any(r <= 0):
            raise ValueError("codes and references must be positive for log–log interpolation")
        self.x, self.y = np.log(c), np.log(r)
        self.lo, self.hi = c[0], c[-1]
        self._f = PchipInterpolator(self.x, self.y, extrapolate=False)
        self.s_lo = (self.y[1] - self.y[0]) / (self.x[1] - self.x[0])
        self.s_hi = (self.y[-1] - self.y[-2]) / (self.x[-1] - self.x[-2])

    def __call__(self, v):
        """Reference value of encoded value(s) v."""
        v = np.clip(np.asarray(v, dtype=float), 1e-6, None)
        x = np.log(v)
        out = self._f(x)
        below, above = x < self.x[0], x > self.x[-1]
        out = np.where(below, self.y[0] + self.s_lo * (x - self.x[0]), out)
        out = np.where(above, self.y[-1] + self.s_hi * (x - self.x[-1]), out)
        return np.exp(out)


def fit_interpolation(encoded, reference) -> TransferFit:
    """Curve through every tile of every channel, with its leave-one-out error.

    The curve reproduces the tiles exactly, so its residuals say nothing. Its error is
    estimated by leaving each tile out in turn, interpolating from the others, and
    predicting the tile left out (end tiles are then extrapolated, so the estimate is
    pessimistic at the ends, which is where real errors are largest too).
    """
    V, ref = _as_2d(encoded, reference)
    n, nch = V.shape
    curves = [TileCurve(V[:, j], ref[:, j]) for j in range(nch)]
    loo = np.full((n, nch), np.nan)
    if n >= 3:
        for i in range(n):
            keep = np.arange(n) != i
            for j in range(nch):
                try:
                    loo[i, j] = TileCurve(V[keep, j], ref[keep, j])(V[i, j]) - ref[i, j]
                except ValueError:
                    pass
    warn = []
    if n < 4:
        warn.append(f"{n} tiles: the curve between them is a guess; four or more are advised")
    fit = TransferFit(
        model="interpolation",
        gamma=float("nan"),
        a=None,
        gains=np.ones(nch),
        offsets=np.zeros(nch),
        rmse=float(np.sqrt(np.nanmean(loo**2))) if np.isfinite(loo).any() else float("nan"),
        n_points=n * nch,
        n_params=n * nch,
        gamma_ci95=None,
        residuals=np.nan_to_num(loo),
        warnings=warn,
        curves=curves,
    )
    return fit
