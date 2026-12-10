"""
colour.py — luminance from linear RGB, and tristimulus values from spectra.

Two routes to the luminance factor Y of a surface:

1. From a camera: linear sRGB/Rec. 709 values (same primaries) weighted
   Y = 0.2126 R + 0.7152 G + 0.0722 B (IEC 61966-2-1).
2. From a reflectance spectrum ρ(λ), an illuminant S(λ) and the CIE 1931 2°
   colour-matching functions x̄ ȳ z̄:
   Y = Σ ρ S ȳ Δλ / Σ S ȳ Δλ   (CIE 15:2018, perfect diffuser → Y = 1).

Route 2 is what a LEGO checker reference should be: the reflectance of the actual
pieces, under the actual light. Route 1 applied to the codes of a colour guide gives
what a screen would show, which is a different thing.

Inputs:  numpy arrays; spectra as (wavelength_nm, value) pairs on any grid.
Outputs: floats or arrays.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# IEC 61966-2-1 luminance weights of linear sRGB / Rec. 709 primaries.
Y_WEIGHTS = np.array([0.2126, 0.7152, 0.0722])

# CIE standard grid for colorimetric sums (CIE 15:2018 recommends 5 nm or finer).
GRID_NM = np.arange(380.0, 781.0, 1.0)


def luminance(rgb_linear) -> np.ndarray:
    """Relative luminance Y of linear sRGB values (last axis R, G, B)."""
    return np.asarray(rgb_linear, dtype=float) @ Y_WEIGHTS


def wcag_luminance_contrast(y1, y2) -> np.ndarray:
    """WCAG 2 contrast ratio (L_lighter + 0.05) / (L_darker + 0.05), Y in [0, 1]."""
    y1, y2 = np.asarray(y1, float), np.asarray(y2, float)
    return (np.maximum(y1, y2) + 0.05) / (np.minimum(y1, y2) + 0.05)


def resample(wl, values, grid=GRID_NM, fill: float = 0.0) -> np.ndarray:
    """Linear interpolation of a spectrum onto `grid`; outside its range, `fill`."""
    wl, values = np.asarray(wl, float), np.asarray(values, float)
    order = np.argsort(wl)
    return np.interp(grid, wl[order], values[order], left=fill, right=fill)


def read_cmf(path: Path) -> pd.DataFrame:
    """CIE colour-matching functions from a CSV with columns wavelength, x̄, ȳ, z̄.

    The header line is optional and its names are ignored; the first four numeric
    columns are taken in that order.
    """
    df = pd.read_csv(path, header=None, comment="#")
    df = df.apply(pd.to_numeric, errors="coerce").dropna()
    df = df.iloc[:, :4]
    df.columns = ["wl", "x", "y", "z"]
    return df.reset_index(drop=True)


def read_illuminant(path: Path) -> pd.DataFrame:
    """Illuminant spectral power from a CSV with columns wavelength, power."""
    df = pd.read_csv(path, header=None, comment="#")
    df = df.apply(pd.to_numeric, errors="coerce").dropna().iloc[:, :2]
    df.columns = ["wl", "S"]
    return df.reset_index(drop=True)


def tristimulus(
    reflectance_wl,
    reflectance,
    cmf: pd.DataFrame,
    illuminant: pd.DataFrame,
    grid=GRID_NM,
) -> np.ndarray:
    """(X, Y, Z) of a reflecting surface, normalised so a perfect diffuser has Y = 1.

    reflectance is a fraction (0-1), not per cent. Wavelengths outside the measured
    reflectance range are excluded from both sums rather than set to zero, so a
    spectrometer that stops at 400 nm does not make the surface look darker.
    """
    rho = resample(reflectance_wl, reflectance, grid, fill=np.nan)
    S = resample(illuminant["wl"], illuminant["S"], grid)
    xb = resample(cmf["wl"], cmf["x"], grid)
    yb = resample(cmf["wl"], cmf["y"], grid)
    zb = resample(cmf["wl"], cmf["z"], grid)
    ok = np.isfinite(rho)
    k = 1.0 / np.sum(S[ok] * yb[ok])
    return k * np.array([np.sum(rho[ok] * S[ok] * c[ok]) for c in (xb, yb, zb)])


def band_mean(reflectance_wl, reflectance, lo_nm: float, hi_nm: float) -> float:
    """Mean reflectance over a wavelength band, e.g. a camera channel's main range."""
    wl, r = np.asarray(reflectance_wl, float), np.asarray(reflectance, float)
    m = (wl >= lo_nm) & (wl <= hi_nm)
    return float(np.mean(r[m]))


def read_jasco_xlsx(path: Path) -> tuple[np.ndarray, np.ndarray, dict]:
    """(wavelength nm, value, header) from a JASCO spectrum exported to Excel.

    JASCO writes JCAMP-like header rows (TITLE, YUNITS, DATE...) above two numeric
    columns. Reflectance comes in per cent and is returned as a fraction; other units
    (Kubelka-Munk, absorbance) are returned as written, with header['YUNITS'] saying so.
    """
    import openpyxl

    ws = openpyxl.load_workbook(path, read_only=True, data_only=True).worksheets[0]
    header, data = {}, []
    for r in ws.iter_rows(values_only=True):
        if isinstance(r[0], (int, float)) and len(r) > 1 and isinstance(r[1], (int, float)):
            data.append((float(r[0]), float(r[1])))
        elif isinstance(r[0], str) and len(r) > 1:
            header[r[0].strip()] = r[1]
    d = np.array(data)
    order = np.argsort(d[:, 0])
    wl, y = d[order, 0], d[order, 1]
    if str(header.get("YUNITS", "")).upper() == "REFLECTANCE":
        y = y / 100.0
    return wl, y, header
