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

# Anything made only of the characters a number is written with: a cell that matches this
# but does not parse is a malformed number, not the end of a block.
_NUMERIC_CHARS = re.compile(r"^([+-]?)([\d.,]*\d[\d.,]*)(?:[eE]([+-]?\d+))?$")


def _rows(path: Path) -> tuple[list[list[str]], str]:
    """All rows of the CSV, unquoted, and the number convention: ',' or ';.' or ';,'.

    Comma-delimited files use '.' decimals (a quoted cell may carry ',' thousands).
    Semicolon files come both ways: '.' decimals with ',' thousands ("1,227.17") and ','
    decimals with '.' thousands ("1.234,56"). The convention is inferred from complete
    tokens (see `_decimal_mark`); a file that contradicts itself is rejected.
    """
    raw = Path(path).read_bytes()
    text = potentiostat.decode_text(raw)
    first = text.splitlines()[0] if text else ""
    delim = ";" if ";" in first else ","
    rows = [[c.strip() for c in r] for r in csv.reader(io.StringIO(text), delimiter=delim)]
    if delim == ",":
        return rows, ","
    return rows, ";" + _decimal_mark([c for r in rows for c in r], Path(path).name)


def _decimal_mark(cells: list[str], name: str) -> str:
    """'.' or ',' as the decimal mark of a semicolon file, from evidence in its cells.

    Evidence: a token with both marks (the rightmost is the decimal); a mark that occurs
    twice in one token (it is the thousands mark); a single mark not followed by exactly
    three digits (it is the decimal). "1,234" alone says nothing.
    """
    votes = {".": 0, ",": 0}
    for c in cells:
        m = _NUMERIC_CHARS.match(c)
        if not m:
            continue
        mant = m.group(2)
        dots, commas = mant.count("."), mant.count(",")
        if dots and commas:
            votes["." if mant.rfind(".") > mant.rfind(",") else ","] += 1
        elif dots > 1 or commas > 1:
            # A repeated mark is the thousands mark, if its groups are well formed.
            groups = mant.split("." if dots else ",")
            if 1 <= len(groups[0]) <= 3 and all(len(g) == 3 for g in groups[1:]):
                votes["," if dots else "."] += 1
        elif dots == 1 or commas == 1:
            mark = "." if dots else ","
            if len(mant) - mant.find(mark) - 1 != 3:
                votes[mark] += 1
    if votes["."] and votes[","]:
        raise ValueError(
            f"{name}: numbers written with both '.' and ',' as decimal mark "
            f"({votes['.']} and {votes[',']} cells); export again with one convention"
        )
    return "," if votes[","] else "."  # '.' also when there is no evidence at all


def _num(s: str, delim: str) -> float | None:
    """A cell as float; None when it is not a number at all (text, empty).

    `delim` carries the number convention (see `_rows`). A cell written with number
    characters that does not parse in that convention raises ValueError: a malformed
    number must not end a curve silently.
    """
    m = _NUMERIC_CHARS.match(s.strip())
    if not m:
        return None
    sign, mant, exp = m.groups()
    dec, thou = (",", ".") if delim == ";," else (".", ",")
    whole, has_dec, frac = mant.partition(dec)
    groups = whole.split(thou)
    if len(groups) > 1 and not (1 <= len(groups[0]) <= 3 and all(len(g) == 3 for g in groups[1:])):
        raise ValueError(f"malformed number '{s}'")
    if (
        thou in frac
        or dec in frac
        or not all(g.isdigit() for g in groups if g)
        or (frac and not frac.isdigit())
    ):
        raise ValueError(f"malformed number '{s}'")
    digits = "".join(groups)
    if not digits and not frac:
        raise ValueError(f"malformed number '{s}'")
    return float(f"{sign}{digits or '0'}.{frac or '0'}" + (f"e{exp}" if exp else ""))


def _block(rows, start: int, col: int, delim: str) -> tuple[np.ndarray, np.ndarray]:
    """Numeric x-y pairs in columns col, col+1 from row `start` until they stop.

    A block ends at a short row, an empty pair or a text cell (the next header). A
    malformed number raises ValueError with its row instead of ending the curve.
    """
    xs, ys = [], []
    for k, r in enumerate(rows[start:], start=start + 1):
        if len(r) <= col + 1:
            break
        try:
            x, y = _num(r[col], delim), _num(r[col + 1], delim)
        except ValueError as exc:
            raise ValueError(f"row {k}: {exc}") from None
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


# ─── Technique ────────────────────────────────────────────────────────────────

TECHNIQUES = ("auto", "CA", "CV")


def classify_technique(t: np.ndarray | None, E: np.ndarray | None) -> str:
    """'CA' (potential steps), 'CV' (linear sweeps) or 'unknown', from the record's shape.

    The potential range alone says nothing (audit #4): a step record spans as wide a
    window as a CV. A step record holds E constant between a few jumps; a sweep changes
    E by about the same amount at every sample. Without a potential column the record
    cannot be classified from its shape.
    """
    if E is None or E.size < 5:
        return "unknown"
    dE = np.abs(np.diff(E))
    span = np.ptp(E)
    if span <= 0:
        return "CA"  # one potential held: chronoamperometry
    moving = dE > 1e-3 * span
    if moving.mean() < 0.1:
        return "CA"
    if moving.mean() > 0.8:
        step = np.median(dE[moving])
        if np.mean(np.abs(dE[moving] - step) < 0.5 * step) > 0.8:
            return "CV"
    return "unknown"


def _technique(found: str, t, E, choice: str | None) -> tuple[str, str]:
    """(technique, where it came from): an explicit choice, the file's metadata, or shape."""
    if choice and choice != "auto":
        if choice not in TECHNIQUES:
            raise ValueError(f"technique must be one of {TECHNIQUES}, not {choice!r}")
        return choice, "user"
    if found in ("CA", "CV"):
        return found, "file"
    shape = classify_technique(t, E)
    return shape, "shape" if shape != "unknown" else "none"


# ─── PalmSens and generic exports ─────────────────────────────────────────────


def pssession_scans(path: Path) -> list[tuple[int, list[int], str]]:
    """(measurement index, scan numbers, title) of every measurement in a session."""
    return [(k, [c.meta.get("scan", 1) for c in cs], cs[0].meta.get("measurement", ""))
            for k, cs in enumerate(_measurements(path))]  # fmt: skip


def _measurements(path: Path) -> list[list]:
    """The session's curves grouped by measurement (a multi-scan CV gives one per scan)."""
    groups: list[list] = []
    for c in palmsens.read_session(Path(path).read_bytes()):
        prev = groups[-1][-1] if groups else None
        same = (
            prev is not None
            and prev.meta.get("measurement") == c.meta.get("measurement")
            and "scan" in c.meta
            and c.meta["scan"] > prev.meta.get("scan", 0)
        )
        if same:
            groups[-1].append(c)
        else:
            groups.append([c])
    return groups


def from_pssession(
    path: Path, index: int = 0, scans: list[int] | None = None, technique: str | None = None
) -> EChem:
    """EChem from measurement `index` of a PSTrace session, its scans joined.

    `scans` selects scan numbers (None: all of them, audit #24). PSTrace restarts the
    time at 0 for every scan; the joined record runs on one clock, each scan starting one
    sampling interval after the previous one ended. The selection goes into meta.
    """
    groups = _measurements(path)
    if not 0 <= index < len(groups):
        raise ValueError(f"{Path(path).name}: measurement {index} not in 0..{len(groups) - 1}")
    curves = groups[index]
    have = [c.meta.get("scan", 1) for c in curves]
    want = have if scans is None else list(scans)
    missing = sorted(set(want) - set(have))
    if missing:
        raise ValueError(f"{Path(path).name}: scans {missing} not in this measurement {have}")
    chosen = [c for c in curves if c.meta.get("scan", 1) in want]
    ts, Es, Is = [], [], []
    clock = 0.0
    for c in chosen:
        tab = c.table
        if "Time (s)" in tab:
            t = tab["Time (s)"].to_numpy(float)
            dt = float(np.median(np.diff(t))) if t.size > 1 else 0.0
            ts.append(t - t[0] + clock)
            clock = ts[-1][-1] + dt
        if "Potential (V)" in tab:
            Es.append(tab["Potential (V)"].to_numpy(float))
        Is.append(tab["Current (A)"].to_numpy(float))
    t = np.concatenate(ts) if len(ts) == len(chosen) else None
    E = np.concatenate(Es) if len(Es) == len(chosen) else None
    found = {"CA": "CA", "CV": "CV"}.get(chosen[0].technique, "unknown")
    tech, how = _technique(found, t, E, technique)
    meta = {k: v for k, v in chosen[0].meta.items() if k != "scan"}
    meta.update(source=Path(path).name, reader="PSTrace session", measurement_index=index,
                scans=[c.meta.get("scan", 1) for c in chosen], technique_from=how)  # fmt: skip
    if any(c.meta.get("incomplete") for c in chosen):
        meta["incomplete"] = True
    return EChem(t=t, E=E, I=np.concatenate(Is), technique=tech, meta=meta)


# Units at the end of a column name: "Time (ms)", "t/s", "E [mV]", "Potential/V".
_UNIT_AT_END = re.compile(r"[\s/(\[_]([A-Za-zµμ]+)\s*[)\]]?\s*$")
TIME_UNITS = {"s": 1.0, "ms": 1e-3, "us": 1e-6, "µs": 1e-6, "min": 60.0, "h": 3600.0}
POTENTIAL_UNITS = {"V": 1.0, "mV": 1e-3}


def _unit(column: str, units: dict[str, float], quantity: str, name: str) -> str | None:
    """The unit declared at the end of a column name; None when it declares none.

    A declared unit that is not in `units` is rejected rather than read as SI.
    """
    m = _UNIT_AT_END.search(str(column).strip())
    if not m:
        return None
    u = m.group(1).replace("μ", "µ")
    if u.lower() == quantity.lower() or u.lower() in ("time", "potential", "current"):
        return None  # "Time", "Ewe/Potential": a name, not a unit
    if u not in units:
        raise ValueError(f"{name}: unsupported {quantity} unit '{u}' in column '{column}'")
    return u


def from_text(
    path: Path,
    current_unit: str | None = None,
    force_unit: bool = False,
    technique: str | None = None,
) -> EChem:
    """EChem from a generic potentiostat text export (columns found by name).

    Units declared in the column headers win (audit #1): time and potential are
    converted to s and V, current to A. `current_unit` is the fallback for a current
    column that declares none, or the unit to use regardless when `force_unit` is set.
    Undeclared time and potential are taken as s and V, and meta says so.
    """
    name = Path(path).name
    raw = Path(path).read_bytes()
    df = potentiostat.read_numeric_table(raw)
    cols = list(df.columns)
    kt = potentiostat.find_column(cols, "time")
    kE = potentiostat.find_column(cols, "potential")
    kI = potentiostat.find_column(cols, "current")
    if kI is None:
        raise ValueError(f"{name}: no current column among {cols}")
    meta: dict = {"source": name, "reader": "text export"}
    declared = potentiostat.detect_current_unit(cols[kI])
    if force_unit and current_unit:
        unit, meta["current_unit_source"] = current_unit, "forced"
    elif declared:
        unit, meta["current_unit_source"] = declared, "header"
    else:
        unit, meta["current_unit_source"] = (current_unit or "A"), "assumed"
    meta["current_unit_in_file"] = unit
    meta["current_unit_assumed"] = meta["current_unit_source"] == "assumed"
    t = E = None
    if kt is not None:
        u = _unit(cols[kt], TIME_UNITS, "time", name)
        meta["time_unit_in_file"] = u or "s (assumed)"
        t = df.iloc[:, kt].to_numpy() * TIME_UNITS[u or "s"]
    if kE is not None:
        u = _unit(cols[kE], POTENTIAL_UNITS, "potential", name)
        meta["potential_unit_in_file"] = u or "V (assumed)"
        E = df.iloc[:, kE].to_numpy() * POTENTIAL_UNITS[u or "V"]
    tech, meta["technique_from"] = _technique("unknown", t, E, technique)
    I = df.iloc[:, kI].to_numpy() * CURRENT_UNITS[unit]
    return EChem(t=t, E=E, I=I, technique=tech, meta=meta)


def read(
    path: Path,
    current_unit: str | None = None,
    force_unit: bool = False,
    technique: str | None = None,
    measurement: int = 0,
    scans: list[int] | None = None,
) -> EChem:
    """Dispatch on the file: .pssession, DropView CSV, or a generic text export.

    `current_unit` is a fallback for files that do not state it (DropView never does),
    unless `force_unit`. `technique` ('auto', 'CA', 'CV') overrides the detection.
    `measurement` and `scans` select within a PSTrace session.
    """
    path = Path(path)
    if path.suffix.lower() == ".pssession":
        return from_pssession(path, measurement, scans, technique)
    head = path.read_bytes()[:200].decode("utf-8", errors="ignore")
    if "Workspace" in head:
        e = from_spelec(path, current_unit or "µA")
        if technique and technique != "auto":
            e.technique, e.meta["technique_from"] = _technique(e.technique, e.t, e.E, technique)
        return e
    return from_text(path, current_unit, force_unit, technique)
