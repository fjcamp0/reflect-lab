"""
echem.py — electrochemical and spectroelectrochemical data in one shape.

Readers:
- SPELEC / DropView CSV exports (Metrohm-DropSens). DropView writes a "workspace":
  a primary axis (the electrochemical curve, EcCurve_*) and a secondary axis (an
  optical trace such as "Spectra vs Time at 800 nm" or "der_Spectra vs EC at 800 nm").
  Two layouts are seen in the WO3 data set: comma-separated with the two axes side by
  side, and semicolon-separated, quoted, with the axes stacked. Both are read here.
  The same layout holds a set of spectra ("x" = wavelength), as in the LEGO files.
- PalmSens .pssession and generic text exports, through the readers copied from
  echem-lab (reflectlab/vendor).

Units. Time in s, potential in V, current in A everywhere after reading. DropView
does not write units in its CSV: the current unit must be given; µA is the default
because that is DropView's display unit for these screen-printed electrodes, and
EChem.meta records that it was assumed.

Inputs:  file paths.
Outputs: SpelecCurve lists; EChem records.
"""

from __future__ import annotations

import csv
import io
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from reflectlab.vendor import palmsens, potentiostat

CURRENT_UNITS = {"A": 1.0, "mA": 1e-3, "µA": 1e-6, "uA": 1e-6, "nA": 1e-9}


@dataclass
class SpelecCurve:
    """One x-y curve of a DropView workspace export."""

    name: str  # "EcCurve_ch1_1", "Spectra vs Time at 800 nm", "2x2_tile_white"...
    axis: str  # "primary" or "secondary"
    x: np.ndarray
    y: np.ndarray


@dataclass
class EChem:
    """An electrochemical record: time, potential and current, SI units.

    Either t or E may be missing (a DropView CV export gives current against
    potential only). `optical` holds any optical trace recorded with it, keyed by
    name, as (x, y) arrays in the instrument's own units.
    """

    t: np.ndarray | None
    E: np.ndarray | None
    I: np.ndarray
    technique: str  # "CA" (potential steps), "CV", or "unknown"
    meta: dict = field(default_factory=dict)
    optical: dict[str, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)

    def table(self) -> pd.DataFrame:
        """The record as a DataFrame with the columns that exist."""
        cols = {}
        if self.t is not None:
            cols["t_s"] = self.t
        if self.E is not None:
            cols["E_V"] = self.E
        cols["I_A"] = self.I
        return pd.DataFrame(cols)


# ─── DropView CSV ─────────────────────────────────────────────────────────────

_NUM = re.compile(r"^[+-]?(\d+([.,]\d*)?|[.,]\d+)([eE][+-]?\d+)?$")


def _rows(path: Path) -> tuple[list[list[str]], str]:
    """All rows of the CSV, unquoted, and the delimiter used."""
    raw = Path(path).read_bytes()
    text = potentiostat.decode_text(raw)
    first = text.splitlines()[0] if text else ""
    delim = ";" if ";" in first else ","
    rows = [[c.strip() for c in r] for r in csv.reader(io.StringIO(text), delimiter=delim)]
    if delim == ",":
        return rows, ","
    # Semicolon files: DropView writes '.' decimals with ',' thousands ("1,227.17") in
    # some exports, and ',' decimals in others. One '.' in a number settles it.
    dot = any("." in c for r in rows[:200] for c in r if c[:1].isdigit() or c[:1] == "-")
    return rows, ";." if dot else ";,"


def _num(s: str, delim: str) -> float | None:
    """A cell as float, or None; `delim` carries the decimal mark for ';' files."""
    s = s.strip()
    if delim == ";.":
        s = s.replace(",", "")  # thousands separator
    elif delim == ";,":
        s = s.replace(".", "").replace(",", ".")
    return float(s) if _NUM.match(s) else None


def _block(rows, start: int, col: int, delim: str) -> tuple[np.ndarray, np.ndarray]:
    """Numeric x-y pairs in columns col, col+1 from row `start` until they stop."""
    xs, ys = [], []
    for r in rows[start:]:
        if len(r) <= col + 1:
            break
        x, y = _num(r[col], delim), _num(r[col + 1], delim)
        if x is None or y is None:
            break
        xs.append(x)
        ys.append(y)
    return np.array(xs), np.array(ys)


def read_spelec_csv(path: Path) -> list[SpelecCurve]:
    """Every curve of a DropView workspace CSV, in either layout."""
    rows, delim = _rows(path)
    if not rows:
        raise ValueError(f"{Path(path).name}: empty file")
    flat = [" ".join(c for c in r if c) for r in rows[:3]]
    if delim == "," and "Secondary" in flat[0] and "Workspace" in flat[0]:
        return _read_side_by_side(rows, delim)
    return _read_stacked(rows, delim)


def _read_side_by_side(rows, delim) -> list[SpelecCurve]:
    """Comma layout: primary in columns 0-1, secondary in 2-3, headers offset by a row."""
    curves = []
    primary_name = rows[2][0] or "primary"
    secondary_name = " ".join(c for c in rows[1][2:] if c) or "secondary"
    for col, name, axis in ((0, primary_name, "primary"), (2, secondary_name, "secondary")):
        head = next(
            (i for i, r in enumerate(rows) if len(r) > col + 1 and r[col : col + 2] == ["x", "y"]),
            None,
        )
        if head is None:
            continue
        x, y = _block(rows, head + 1, col, delim)
        if x.size:
            curves.append(SpelecCurve(name, axis, x, y))
    return curves


def _read_stacked(rows, delim) -> list[SpelecCurve]:
    """Quoted layout: "Primary axis" / "Secondary axis" sections, curves in column pairs."""
    curves = []
    axis = "primary"
    i = 0
    while i < len(rows):
        r = rows[i]
        label = " ".join(c for c in r if c).lower()
        if label.startswith("primary axis"):
            axis = "primary"
        elif label.startswith("secondary axis"):
            axis = "secondary"
        elif len(r) >= 2 and r[0] == "x" and r[1] == "y":
            names = rows[i - 1] if i > 0 else []
            for col in range(0, len(r) - 1, 2):
                if r[col] != "x":
                    continue
                name = names[col] if col < len(names) and names[col] else f"{axis}_{col // 2}"
                x, y = _block(rows, i + 1, col, delim)
                if x.size:
                    curves.append(SpelecCurve(name, axis, x, y))
        i += 1
    return curves


def _looks_like_time(x: np.ndarray) -> bool:
    """True when x never decreases and spans more than a potential window could (> 4).

    A CV turns back at its vertices; a time axis only grows. DropView drops the odd
    sample, so the step size is not required to be constant. The span test separates a
    time axis from a one-way sweep, which no DropView export in this data set contains.
    """
    d = np.diff(x)
    return bool(d.size and np.all(d > 0) and (x[-1] - x[0]) > 4)


def from_spelec(path: Path, current_unit: str = "µA") -> EChem:
    """EChem from a DropView CSV: the EcCurve plus the optical trace(s) recorded with it."""
    curves = read_spelec_csv(path)
    ec = next((c for c in curves if c.name.lower().startswith("eccurve")), None)
    if ec is None:
        raise ValueError(f"{Path(path).name}: no EcCurve in this export")
    scale = CURRENT_UNITS[current_unit]
    optical = {c.name: (c.x, c.y) for c in curves if c is not ec}
    meta = {
        "source": Path(path).name,
        "reader": "SPELEC/DropView CSV",
        "current_unit_in_file": current_unit,
        "current_unit_assumed": True,
    }
    if _looks_like_time(ec.x):
        return EChem(t=ec.x, E=None, I=ec.y * scale, technique="CA", meta=meta, optical=optical)
    return EChem(t=None, E=ec.x, I=ec.y * scale, technique="CV", meta=meta, optical=optical)


def with_time_from_scan_rate(e: EChem, scan_rate_V_s: float) -> EChem:
    """A CV without a time column (DropView export) with t rebuilt from the scan rate.

    t accumulates |ΔE| / v from the first point, which holds for a linear sweep at
    constant rate. Records the assumption in meta.
    """
    if e.E is None:
        raise ValueError("no potential column to rebuild time from")
    dt = np.abs(np.diff(e.E)) / scan_rate_V_s
    t = np.concatenate([[0.0], np.cumsum(dt)])
    meta = {**e.meta, "time_rebuilt_from_scan_rate_V_s": scan_rate_V_s}
    return EChem(t=t, E=e.E, I=e.I, technique=e.technique, meta=meta, optical=e.optical)


# ─── PalmSens and generic exports ─────────────────────────────────────────────


def from_pssession(path: Path, index: int = 0) -> EChem:
    """EChem from measurement `index` of a PSTrace session (all scans joined)."""
    curves = palmsens.read_session(Path(path).read_bytes())
    c = curves[index]
    tab = c.table
    t = tab["Time (s)"].to_numpy() if "Time (s)" in tab else None
    E = tab["Potential (V)"].to_numpy() if "Potential (V)" in tab else None
    tech = {"CA": "CA", "CV": "CV"}.get(c.technique, "unknown")
    meta = {"source": Path(path).name, "reader": "PSTrace session", **c.meta}
    return EChem(t=t, E=E, I=tab["Current (A)"].to_numpy(), technique=tech, meta=meta)


def from_text(path: Path, current_unit: str | None = None) -> EChem:
    """EChem from a generic potentiostat text export (columns found by name)."""
    raw = Path(path).read_bytes()
    df = potentiostat.read_numeric_table(raw)
    cols = list(df.columns)
    kt = potentiostat.find_column(cols, "time")
    kE = potentiostat.find_column(cols, "potential")
    kI = potentiostat.find_column(cols, "current")
    if kI is None:
        raise ValueError(f"{Path(path).name}: no current column among {cols}")
    unit = current_unit or potentiostat.detect_current_unit(cols[kI]) or "A"
    t = df.iloc[:, kt].to_numpy() if kt is not None else None
    E = df.iloc[:, kE].to_numpy() if kE is not None else None
    tech = "CV" if E is not None and np.ptp(E) > 0.05 else "CA"
    meta = {"source": Path(path).name, "reader": "text export", "current_unit_in_file": unit}
    I = df.iloc[:, kI].to_numpy() * CURRENT_UNITS[unit]
    return EChem(t=t, E=E, I=I, technique=tech, meta=meta)


def read(path: Path, current_unit: str | None = None) -> EChem:
    """Dispatch on the file: .pssession, DropView CSV, or a generic text export."""
    path = Path(path)
    if path.suffix.lower() == ".pssession":
        return from_pssession(path)
    head = path.read_bytes()[:200].decode("utf-8", errors="ignore")
    if "Workspace" in head:
        return from_spelec(path, current_unit or "µA")
    return from_text(path, current_unit)
