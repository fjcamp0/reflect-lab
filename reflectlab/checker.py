"""
checker.py — the LEGO luminance checker: reference values for its grey tiles.

Velasco et al. (Electrochim. Acta, 2025) built a four-step grey scale from LEGO tiles
(white 302401, medium stone grey 4211399, dark stone grey 4210719, black 302426) and
took each tile's reference luminance from the sRGB codes of Bartneck's *Unofficial
LEGO Colour Guide* (5th ed., 2022). Those codes are what a screen should display for
the colour; they are not a measurement of the plastic. This module keeps them as the
"nominal" reference and adds the measured alternative: the luminance factor computed
from the tiles' own reflectance spectra (colour.tristimulus).

Inputs:  none for the nominal table; spectra for the measured one.
Outputs: Checker records, ordered from white to black.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from reflectlab import colour, transfer

# Bartneck (2022) sRGB codes, as Table 1 of the paper; order white → black.
LEGO_GREYS_SRGB = {
    "white": (244, 238, 228),
    "medium_stone_grey": (160, 163, 164),
    "dark_stone_grey": (98, 101, 102),
    "black": (18, 18, 21),
}

# LEGO element numbers of the 1 × 1 / 2 × 2 tiles used in the paper.
LEGO_ELEMENTS = {
    "white": "302401",
    "medium_stone_grey": "4211399",
    "dark_stone_grey": "4210719",
    "black": "302426",
}


@dataclass
class Checker:
    """Reference values of a grey checker, one row per patch, white first."""

    names: list[str]
    Y: np.ndarray  # luminance factor, 0-1 (perfect diffuser = 1)
    rgb: np.ndarray | None  # linear per-channel reference (n, 3), when known
    source: str  # where the numbers come from, for the manifest

    def __post_init__(self):
        self.Y = np.asarray(self.Y, dtype=float)
        if self.rgb is not None:
            self.rgb = np.asarray(self.rgb, dtype=float)

    def reference(self, per_channel: bool) -> np.ndarray:
        """(n,) luminance references, or (n, 3) per-channel ones when available."""
        if per_channel and self.rgb is not None:
            return self.rgb
        return self.Y


def nominal_lego() -> Checker:
    """The paper's references: Bartneck sRGB codes decoded with the sRGB standard."""
    codes = np.array(list(LEGO_GREYS_SRGB.values()), dtype=float) / 255.0
    lin = transfer.srgb_decode(codes)
    return Checker(
        names=list(LEGO_GREYS_SRGB),
        Y=colour.luminance(lin),
        rgb=lin,
        source="Bartneck, Unofficial LEGO Colour Guide (2022), sRGB codes, sRGB-decoded",
    )


def measured_checker(names, spectra, cmf, illuminant, source: str) -> Checker:
    """References from reflectance spectra: Y under `illuminant`, CIE 1931 2°.

    spectra: list of (wavelength_nm, reflectance 0-1) pairs, same order as names.
    The per-channel reference is left empty: it needs the camera's sensitivities
    (see forward.py), not the CIE observer.
    """
    Y = np.array([colour.tristimulus(wl, r, cmf, illuminant)[1] for wl, r in spectra])
    return Checker(names=list(names), Y=Y, rgb=None, source=source)


# Integrating-sphere diffuse reflectance of the 2 × 2 tiles (JASCO, SCAB UPV/EHU,
# 24 June 2025; specular component included), computed in reflect-lab_runs/03:
# Y under D65 / CIE 1931 2°, and band means 600-700, 500-600, 400-500 nm as rough
# stand-ins for the camera's R, G and B (a camera's real channels overlap more).
JASCO_2X2_Y = (0.9205, 0.4007, 0.1687, 0.0444)
JASCO_2X2_RGB_BANDS = (
    (0.937, 0.921, 0.840),
    (0.375, 0.403, 0.428),
    (0.158, 0.170, 0.187),
    (0.044, 0.044, 0.047),
)


def measured_lego_2x2() -> Checker:
    """The four 2 × 2 grey tiles as measured with an integrating sphere (absolute)."""
    return Checker(
        names=list(LEGO_GREYS_SRGB),
        Y=np.array(JASCO_2X2_Y),
        rgb=np.array(JASCO_2X2_RGB_BANDS),
        source=(
            "JASCO integrating sphere, 2x2 tiles, SCAB UPV/EHU 2025-06-24, specular included; "
            "Y for D65/CIE 1931 2deg; RGB = band means 600-700/500-600/400-500 nm"
        ),
    )


REFERENCE_SETS = {
    "LEGO 2×2, measured (sphere, 2025)": measured_lego_2x2,
    "LEGO, Bartneck colour guide (paper's Table 1)": nominal_lego,
}
