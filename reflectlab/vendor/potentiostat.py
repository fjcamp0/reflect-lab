"""
io.py — read experimental curves from text exports of any potentiostat.

Potentiostat exports differ in header length, delimiter and decimal mark, but
almost all end in a block of numeric columns. This reader skips everything before
that block, keeps the header line just above it as column names when there is one,
and leaves the choice of columns to the user. Vendor formats that are not text tables
have their own reader: PalmSens .pssession in `palmsens.py`.

Inputs:  bytes or text of a .txt / .csv / .dat export.
Outputs: pandas DataFrame of float columns.
"""

from __future__ import annotations

import io
import re

import numpy as np
import pandas as pd

_DELIMS = ["\t", ";", ",", " "]
_NUM = re.compile(r"^[+-]?(\d+([.,]\d*)?|[.,]\d+)([eE][+-]?\d+)?$")


def _split(line: str, delim: str) -> list[str]:
    """Split a line on a delimiter, collapsing runs of spaces."""
    parts = line.split() if delim == " " else line.split(delim)
    return [p.strip() for p in parts if p.strip() != ""]


def _is_numeric_row(fields: list[str]) -> bool:
    """True when every field parses as a number (comma or dot decimal)."""
    return len(fields) >= 2 and all(_NUM.match(f) for f in fields)


def _detect(lines: list[str]) -> tuple[str, int]:
    """Pick the delimiter and first data line that give the longest numeric block."""
    best = ("\t", -1, 0)  # delimiter, start line, block length
    for delim in _DELIMS:
        start, run, width = None, 0, None
        for i, line in enumerate(lines):
            fields = _split(line, delim)
            if _is_numeric_row(fields) and (width is None or len(fields) == width):
                if start is None:
                    start, width = i, len(fields)
                run += 1
            elif start is not None:
                break
        # A comma delimiter also matches comma-decimal numbers split in two;
        # prefer the delimiter that gives the longest run, then the earliest one.
        if start is not None and run > best[2]:
            best = (delim, start, run)
    if best[1] < 0:
        raise ValueError("no block of numeric columns found in the file")
    return best[0], best[1]


def decode_text(data: bytes | str) -> str:
    """Decode an export as UTF-8 (BOM or not), UTF-16 with BOM, or else Windows-1252."""
    if isinstance(data, str):
        return data
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16")
    try:
        # utf-8-sig drops the BOM Excel and Notepad put in front of the header.
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        # Software on Windows (CHI, EC-Lab, Nova, Notepad "ANSI") writes µ as byte 0xB5;
        # read as UTF-8 it became U+FFFD and the current unit was lost.
        return data.decode("cp1252", errors="replace")


def read_numeric_table(data: bytes | str) -> pd.DataFrame:
    """Parse the numeric block of a text export into a float DataFrame."""
    text = decode_text(data)
    lines = text.splitlines()
    delim, start = _detect(lines)
    width = len(_split(lines[start], delim))

    names = [f"col{i + 1}" for i in range(width)]
    if start > 0:
        header = _split(lines[start - 1], delim)
        if len(header) == width and not _is_numeric_row(header):
            names = _dedupe(header)

    rows = []
    for line in lines[start:]:
        fields = _split(line, delim)
        if not _is_numeric_row(fields) or len(fields) != width:
            break
        # Comma decimals only when the delimiter is not itself a comma.
        rows.append([float(f.replace(",", ".")) if delim != "," else float(f) for f in fields])
    return pd.DataFrame(np.array(rows, dtype=float), columns=names)


def _dedupe(names: list[str]) -> list[str]:
    """Make header names unique so pandas does not drop columns."""
    seen: dict[str, int] = {}
    out = []
    for n in names:
        seen[n] = seen.get(n, 0) + 1
        out.append(n if seen[n] == 1 else f"{n}_{seen[n]}")
    return out


# "Scan Rate (V/s) = 0.05" (CHI), "Scan rate: 50 mV/s", "scanrate=0.1" ...
_HEADER_RATE = re.compile(
    r"scan\s*rate[^0-9\n]*?(?:\((m?V/s)\))?[^0-9\n]*?([0-9]*[.,]?[0-9]+(?:[eE][+-]?\d+)?)"
    r"\s*(m?V/s)?",
    re.IGNORECASE,
)
# "cv_50mVs.txt", "100 mV-s", "0.1Vs" in file names.
_NAME_RATE = re.compile(r"([0-9]*[.,]?[0-9]+)\s*(m?V)[\s_/-]?s(?![a-z])", re.IGNORECASE)


def _to_v_s(value: str, unit: str | None) -> float:
    """Number plus 'V/s' or 'mV/s' (default V/s) to V/s."""
    v = float(value.replace(",", "."))
    return v / 1000 if unit and unit.lower().startswith("mv") else v


def detect_scan_rate(
    data: bytes | str, name: str = "", time_s=None, potential=None
) -> tuple[float | None, str]:
    """Best guess of the scan rate (V/s) and where it came from, or (None, reason)."""
    text = decode_text(data)
    head = "\n".join(text.splitlines()[:60])  # metadata lives above the data block
    m = _HEADER_RATE.search(head)
    if m:
        return _to_v_s(m.group(2), m.group(1) or m.group(3)), "file header"
    if time_s is not None and potential is not None and len(time_s) > 2:
        rate = np.median(np.abs(np.diff(potential)) / np.maximum(np.diff(time_s), 1e-12))
        if np.isfinite(rate) and rate > 0:
            return float(rate), "time column"
    m = _NAME_RATE.search(name)
    if m:
        return _to_v_s(m.group(1), m.group(2) + "/s"), "file name"
    return None, "not found"


# Unit at the end of a column name: "Current/µA", "I (mA)", "i [nA]", "Current/A".
_UNIT_IN_NAME = re.compile(r"(?:^|[\s/(\[_])(nA|µA|μA|uA|mA|A)\s*[)\]]?\s*$")


def detect_current_unit(column_name: str) -> str | None:
    """Current unit written in a column header, as 'A', 'mA', 'µA' or 'nA', else None."""
    m = _UNIT_IN_NAME.search(str(column_name).strip())
    if not m:
        return None
    unit = m.group(1)
    return "µA" if unit in ("uA", "μA") else unit


_NAME_PH = re.compile(r"pH[\s_=-]?(\d{1,2}(?:[.,p]\d+)?)", re.IGNORECASE)


def detect_pH(name: str) -> float | None:
    """pH written in a file name ('DA_pH7.4.txt', 'pH_5', 'pH7p4'), else None."""
    m = _NAME_PH.search(name)
    if not m:
        return None
    v = float(m.group(1).replace(",", ".").replace("p", "."))
    return v if 0 <= v <= 14 else None


# Column names by quantity, as exports write them: "Potential/V", "E (V)",
# "WE(1).Potential (V)" (NOVA), "Ewe/V" (EC-Lab), "Current/µA", "I (mA)",
# "WE(1).Current (A)", "Time (s)", "time/s".
COLUMN_PATTERNS = {
    "potential": re.compile(r"potential|^e\b|\be\s*[/(]|^ewe", re.IGNORECASE),
    "current": re.compile(r"current|^i\b|\bi\s*[/(]|<i>", re.IGNORECASE),
    "time": re.compile(r"^time|\btime\b", re.IGNORECASE),
}


def find_column(columns, quantity: str) -> int | None:
    """Index of the first column named like `quantity` ('potential', 'current', 'time')."""
    rx = COLUMN_PATTERNS[quantity]
    return next((k for k, c in enumerate(columns) if rx.search(str(c))), None)


def sweep_limits(potential) -> tuple[float, float]:
    """Start potential and the switching potential farthest from it."""
    E = np.asarray(potential, float)
    return float(E[0]), float(E[np.argmax(np.abs(E - E[0]))])


# How far past E_start the potential must go after the first vertex to count as a second
# vertex: a few staircase steps and the noise of a recorded potential (PalmSens3 1 mV
# steps are 1.075 mV; NOVA records the measured potential, ±0.5 mV), well below any
# deliberate second vertex (85 mV is the smallest seen, in PSTrace TTF sessions).
SECOND_VERTEX_TOL_V = 0.005


def sweep_vertices(potential) -> tuple[float, float, float | None]:
    """(E_start, first vertex, second vertex or None) of a recorded CV.

    The first vertex is the extreme in the direction the potential first moves; the
    second is the extreme the other way, kept only when it lies beyond E_start by more
    than SECOND_VERTEX_TOL_V (a three-segment scan: E_start between the vertices).
    """
    E = np.asarray(potential, float)
    E = E[np.isfinite(E)]
    e0 = float(E[0])
    moved = np.flatnonzero(np.abs(E - e0) > SECOND_VERTEX_TOL_V)
    if moved.size == 0:
        return e0, float(E[np.argmax(np.abs(E - e0))]), None
    sign = 1.0 if E[moved[0]] > e0 else -1.0
    # First cycle only: each vertex is where its sweep first turns back by more than the
    # tolerance, so a later, wider cycle cannot replace it (Codex audit 2026-12-01).
    k1 = _first_turn(E, 0, sign)
    if k1 is None:  # never turns back: an LSV, or a CV cut short at its vertex
        return e0, float(E[np.argmax(sign * E)]), None
    k2 = _first_turn(E, k1, -sign)
    k2 = int(np.argmin(sign * E[k1:])) + k1 if k2 is None else k2
    v2 = float(E[k2])
    return e0, float(E[k1]), v2 if sign * (e0 - v2) > SECOND_VERTEX_TOL_V else None


def _first_turn(E: np.ndarray, k0: int, sign: float) -> int | None:
    """Index of the extreme where a sweep in direction `sign` from k0 first turns back."""
    best = k0
    for k in range(k0, E.size):
        if sign * (E[k] - E[best]) > 0:
            best = k
        elif sign * (E[best] - E[k]) > SECOND_VERTEX_TOL_V:
            return best
    return None


def _segments(E: np.ndarray) -> list[np.ndarray]:
    """Index arrays of the monotonic sweeps of a CV/LSV, split at each turning point."""
    d = np.sign(np.diff(E))
    for k in range(1, len(d)):  # flat steps (repeated potentials) take the previous sign
        if d[k] == 0:
            d[k] = d[k - 1]
    turns = np.flatnonzero(d[1:] * d[:-1] < 0) + 1
    bounds = [0, *turns.tolist(), len(E) - 1]
    return [np.arange(a, b + 1) for a, b in zip(bounds[:-1], bounds[1:])]


def subtract_blank(E, i, E_blank, i_blank) -> np.ndarray:
    """Current minus a blank CV of the same programme, matched sweep by sweep on potential.

    The blank (supporting electrolyte alone, same electrode and scan rate) carries the
    double layer and any background process, such as residual O₂ reduction, so the
    difference is the Faradaic current of the analyte. Each monotonic sweep of the data is
    paired with the same-numbered sweep of the blank and the blank is interpolated onto the
    data's potentials: the two need not share points, only the programme.
    """
    E, i = np.asarray(E, float), np.asarray(i, float)
    Eb, ib = np.asarray(E_blank, float), np.asarray(i_blank, float)
    seg, segb = _segments(E), _segments(Eb)
    if len(seg) != len(segb):
        raise ValueError(
            f"blank has {len(segb)} sweep(s) and the data {len(seg)}: record it with the "
            "same programme"
        )
    out = np.empty_like(i)
    for k, (s, sb) in enumerate(zip(seg, segb)):
        lo, hi = Eb[sb].min(), Eb[sb].max()
        tol = 1e-3 + 1e-3 * (hi - lo)  # V: last-point jitter of a real export
        if E[s].min() < lo - tol or E[s].max() > hi + tol:
            raise ValueError(
                f"sweep {k + 1}: the blank covers {lo:.3f} to {hi:.3f} V, the data "
                f"{E[s].min():.3f} to {E[s].max():.3f} V"
            )
        # A turning point closes one sweep and opens the next. It belongs to the sweep it
        # closes, in the data and in the blank alike, so a direction-dependent current
        # (charging, a lagging background) is never mixed across the vertex.
        own, ownb = (s, sb) if k == 0 else (s[1:], sb[1:])
        x, y = Eb[ownb], ib[ownb]
        if x[-1] < x[0]:
            x, y = x[::-1], y[::-1]
        out[own] = i[own] - np.interp(E[own], x, y)
    return out


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Serialise a DataFrame as UTF-8 CSV for download."""
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8")
