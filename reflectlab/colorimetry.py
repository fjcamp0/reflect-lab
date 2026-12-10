# Copyright 2024 F. Javier del Campo
# Licensed under the Apache License, Version 2.0

"""
colorimetry.py — CIE XYZ, CIELAB and colour differences (ΔE*ab, ΔE00).

Copied from doctor-mirabilis raw-image-analysis/core/colorimetry.py (same author);
only the functions reflect-lab uses. CIEDE2000 follows Sharma, Wu & Dalal, Color Res.
Appl. 30 (2005) 21, and is checked against their published test pairs in the tests.

Caveat for camera data: Lab from camera channels treated as linear sRGB (D65) is
device-dependent. It tracks colour *changes* of one electrode well; it is not the
absolute colorimetry a spectrophotometer gives.

Inputs:  linear RGB or XYZ arrays, last axis of length 3.
Outputs: Lab arrays and colour differences.
"""

from __future__ import annotations

import numpy as np

# sRGB (D65) linear RGB → XYZ matrix, IEC 61966-2-1
_M_RGB2XYZ = np.array(
    [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ]
)
# D65 reference white (ASTM E308-01), Y = 1.
WHITE_D65 = np.array([0.95047, 1.00000, 1.08883])


def linear_rgb_to_xyz(rgb: np.ndarray) -> np.ndarray:
    """Linear sRGB [0,1] → CIE XYZ. rgb shape (..., 3)."""
    return rgb @ _M_RGB2XYZ.T


def xyz_to_lab(xyz: np.ndarray, white: np.ndarray = WHITE_D65) -> np.ndarray:
    """CIE XYZ → L*a*b* (CIE 1976). xyz shape (..., 3)."""
    t = np.asarray(xyz, dtype=np.float64) / white
    eps = 216 / 24389
    kappa = 24389 / 27
    f = np.where(t > eps, np.cbrt(t), (kappa * t + 16) / 116)
    L = 116 * f[..., 1] - 16
    a = 500 * (f[..., 0] - f[..., 1])
    b = 200 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1)


def delta_e76(lab1: np.ndarray, lab2: np.ndarray) -> float:
    """CIE76 colour difference (Euclidean in Lab)."""
    return float(np.linalg.norm(np.asarray(lab1) - np.asarray(lab2)))


def delta_e2000(
    lab1: np.ndarray, lab2: np.ndarray, kL: float = 1.0, kC: float = 1.0, kH: float = 1.0
) -> float:
    """CIEDE2000 colour difference (Sharma, Wu & Dalal 2005)."""
    L1, a1, b1 = (float(v) for v in lab1)
    L2, a2, b2 = (float(v) for v in lab2)

    C1 = np.hypot(a1, b1)
    C2 = np.hypot(a2, b2)
    C_bar = (C1 + C2) / 2.0
    G = 0.5 * (1 - np.sqrt(C_bar**7 / (C_bar**7 + 25.0**7)))

    a1p, a2p = (1 + G) * a1, (1 + G) * a2
    C1p, C2p = np.hypot(a1p, b1), np.hypot(a2p, b2)

    def _hp(ap, b):
        if ap == 0 and b == 0:
            return 0.0
        return np.degrees(np.arctan2(b, ap)) % 360.0

    h1p, h2p = _hp(a1p, b1), _hp(a2p, b2)

    dLp = L2 - L1
    dCp = C2p - C1p

    if C1p * C2p == 0:
        dhp = 0.0
    else:
        diff = h2p - h1p
        if abs(diff) <= 180:
            dhp = diff
        elif diff > 180:
            dhp = diff - 360
        else:
            dhp = diff + 360
    dHp = 2 * np.sqrt(C1p * C2p) * np.sin(np.radians(dhp) / 2.0)

    Lp_bar = (L1 + L2) / 2.0
    Cp_bar = (C1p + C2p) / 2.0

    if C1p * C2p == 0:
        hp_bar = h1p + h2p
    elif abs(h1p - h2p) <= 180:
        hp_bar = (h1p + h2p) / 2.0
    elif h1p + h2p < 360:
        hp_bar = (h1p + h2p + 360) / 2.0
    else:
        hp_bar = (h1p + h2p - 360) / 2.0

    T = (
        1
        - 0.17 * np.cos(np.radians(hp_bar - 30))
        + 0.24 * np.cos(np.radians(2 * hp_bar))
        + 0.32 * np.cos(np.radians(3 * hp_bar + 6))
        - 0.20 * np.cos(np.radians(4 * hp_bar - 63))
    )

    d_theta = 30 * np.exp(-(((hp_bar - 275) / 25) ** 2))
    RC = 2 * np.sqrt(Cp_bar**7 / (Cp_bar**7 + 25.0**7))
    SL = 1 + (0.015 * (Lp_bar - 50) ** 2) / np.sqrt(20 + (Lp_bar - 50) ** 2)
    SC = 1 + 0.045 * Cp_bar
    SH = 1 + 0.015 * Cp_bar * T
    RT = -np.sin(np.radians(2 * d_theta)) * RC

    return float(
        np.sqrt(
            (dLp / (kL * SL)) ** 2
            + (dCp / (kC * SC)) ** 2
            + (dHp / (kH * SH)) ** 2
            + RT * (dCp / (kC * SC)) * (dHp / (kH * SH))
        )
    )


def linear_rgb_to_lab(rgb) -> np.ndarray:
    """Linear sRGB (D65, white = 1) → CIELAB. rgb shape (..., 3)."""
    return xyz_to_lab(linear_rgb_to_xyz(np.asarray(rgb, dtype=np.float64)))
