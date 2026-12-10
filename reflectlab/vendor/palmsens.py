"""
palmsens.py — read PalmSens PSTrace session files (.pssession).

A .pssession is a PSTrace session: JSON text in UTF-16 (with BOM), followed by a stray
byte-order mark that is not part of the JSON. The layout below was read from 117 real
sessions written by PSTrace 5.9, 5.10 and 5.12 (CV, CA, OCP), not from documentation:

- Key case differs by version: 5.12 writes "Measurements", 5.9/5.10 "measurements".
  Every key is lower-cased on reading.
- A session holds measurements[]; each has a title ("Cyclic Voltammetry [1]"), the
  method as PSTrace's KEY=value text, device serial, a .NET timestamp, and
  dataset.values[]: one array per quantity, each point a dict {"v": value, ...}.
- An array's quantity is its arraytype (0 time, 1 potential, 2 current, 3 charge) and
  its unit is the last part of unit.type ("PalmSens.Units.MicroAmpere").
- A multi-scan CV stores one potential/current/charge array per scan, all described as
  "scan<k>", and a single time array that restarts at 0 each scan. One-scan CVs and CAs
  describe their arrays as "potential", "current".
- Method keys used here: TECHNIQUE (5 = CV, 7 = CA, 10 = OCP, as seen in those files),
  SCAN_RATE (V/s), E_BEGIN, E_VTX1, E_VTX2, N_SCANS (CV); E, T_INTERVAL, T_RUN (CA).

Inputs:  the bytes of a .pssession file.
Outputs: one Curve per measurement and scan: a table with "Time (s)", "Potential (V)",
         "Current (A)" (and "Charge (C)" when present), in SI units, plus the method
         values and instrument metadata that provenance records.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta

import pandas as pd

# PSTrace TECHNIQUE codes seen in real sessions. Others are read and labelled by title.
TECHNIQUES = {"5": "CV", "7": "CA", "10": "OCP"}
# arraytype → column name, SI.
QUANTITIES = {0: "Time (s)", 1: "Potential (V)", 2: "Current (A)", 3: "Charge (C)"}
# Unit type names: an SI prefix and a base ("MicroAmpere", "Volt", "MilliVolt", "Time").
_PREFIX = {"Pico": 1e-12, "Nano": 1e-9, "Micro": 1e-6, "Milli": 1e-3, "": 1.0, "Kilo": 1e3}
_UNIT = re.compile(r"^(Pico|Nano|Micro|Milli|Kilo)?(Ampere|Volt|Coulomb|Time|Second)$")
# .NET ticks (100 ns since 0001-01-01) of the measurement's utctimestamp.
_DOTNET_EPOCH = datetime(1, 1, 1, tzinfo=UTC)


@dataclass
class Curve:
    """One measurement (one scan of it, for a multi-scan CV) of a session."""

    label: str  # "Cyclic Voltammetry [1] · scan 3"
    technique: str  # "CV", "CA", "OCP" or the measurement title
    table: pd.DataFrame
    meta: dict = field(default_factory=dict)  # method values, device, PSTrace version

    @property
    def scan_rate_V_s(self) -> float | None:
        """Scan rate from the PSTrace method, when the technique has one."""
        return self.meta.get("scan_rate_V_s")


def _lower(obj):
    """Lower-case every key: PSTrace 5.9 and 5.12 differ only in key case."""
    if isinstance(obj, dict):
        return {str(k).lower(): _lower(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_lower(x) for x in obj]
    return obj


def _decode(raw: bytes) -> dict:
    """Session JSON from the file bytes (UTF-16 with BOM; UTF-8 accepted too)."""
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        text = raw.decode("utf-16")
    else:
        text = raw.decode("utf-8-sig")
    text = text.lstrip("﻿ \r\n\t")
    try:
        # raw_decode stops at the end of the JSON object: the trailing BOM is ignored.
        obj, _ = json.JSONDecoder().raw_decode(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"not a PSTrace session (JSON unreadable: {exc.msg})") from None
    obj = _lower(obj)
    if not isinstance(obj, dict) or "measurements" not in obj:
        raise ValueError("not a PSTrace session (no measurements)")
    return obj


# No LSV session has been seen, so its TECHNIQUE code is unknown: the default title
# PSTrace gives a measurement names it instead. Anything else keeps its title.
_TITLES = {"cyclic voltammetry": "CV", "linear sweep voltammetry": "LSV",
           "chronoamperometry": "CA", "open circuit potentiometry": "OCP"}  # fmt: skip


def _by_title(title: str) -> str:
    """Technique from PSTrace's default measurement title ("Linear Sweep Voltammetry [2]")."""
    return _TITLES.get(re.sub(r"\s*\[\d+\]$", "", title).strip().lower(), title)


def parse_method(text: str) -> dict[str, str]:
    """PSTrace method text (KEY=value lines, # comments) as a dict of strings."""
    out = {}
    for line in str(text).replace("\r", "").split("\n"):
        if line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        out[key.strip()] = value.strip()
    return out


def _float(method: dict, key: str) -> float | None:
    """A numeric method value, or None when absent or not a number."""
    try:
        return float(method[key])
    except (KeyError, ValueError):
        return None


def _factor(unit_type: str) -> float:
    """SI factor of a PalmSens unit type name; ValueError for one not seen before."""
    name = unit_type.rsplit(".", 1)[-1]
    m = _UNIT.match(name)
    if not m:
        raise ValueError(f"unknown PalmSens unit '{name}'")
    return _PREFIX[m.group(1) or ""]


def _values(array: dict) -> list[float]:
    """Point values of one data array, scaled to SI."""
    factor = _factor(array["unit"]["type"])
    return [float(p["v"]) * factor for p in array.get("datavalues", [])]


def _timestamp(m: dict) -> str | None:
    """Measurement start in UTC (ISO 8601) from .NET ticks, when present."""
    ticks = m.get("utctimestamp")
    if not isinstance(ticks, int) or ticks <= 0:
        return None
    when = _DOTNET_EPOCH + timedelta(microseconds=ticks // 10)
    return when.isoformat(timespec="seconds")


def _method_meta(method: dict, technique: str) -> dict:
    """The method values echem-lab uses, in SI and named plainly."""
    meta = {"pstrace_technique": method.get("TECHNIQUE"), "method_id": method.get("METHOD_ID")}
    if technique == "CV":
        meta.update(
            scan_rate_V_s=_float(method, "SCAN_RATE"),
            E_begin_V=_float(method, "E_BEGIN"),
            E_vertex1_V=_float(method, "E_VTX1"),
            E_vertex2_V=_float(method, "E_VTX2"),
            E_step_V=_float(method, "E_STEP"),
            n_scans=_float(method, "N_SCANS"),
        )
    elif technique == "CA":
        meta.update(
            E_V=_float(method, "E"),
            t_interval_s=_float(method, "T_INTERVAL"),
            t_run_s=_float(method, "T_RUN"),
        )
    return {k: v for k, v in meta.items() if v is not None}


def read_session(raw: bytes) -> list[Curve]:
    """Every measurement of a .pssession as Curves; a multi-scan CV gives one per scan."""
    session = _decode(raw)
    version = session.get("coreversion")
    curves = []
    for m in session["measurements"]:
        title = str(m.get("title", "measurement"))
        method = parse_method(m.get("method", ""))
        technique = TECHNIQUES.get(method.get("TECHNIQUE", "")) or _by_title(title)
        base = {
            "measurement": title,
            "pstrace_version": version,
            "device_serial": m.get("deviceserial"),
            "started_utc": _timestamp(m),
            **_method_meta(method, technique),
        }
        arrays = (m.get("dataset") or {}).get("values") or []
        time = next((a for a in arrays if a.get("arraytype") == 0), None)
        # Group the other arrays by scan: "scan3" → 3; a single scan has no number.
        groups: dict[int, dict[str, list[float]]] = {}
        for a in arrays:
            kind = QUANTITIES.get(a.get("arraytype"))
            if kind is None or a is time:
                continue  # extra channels (BiPot, aux) are not read yet
            desc = str(a.get("description", ""))
            scan = int(desc[4:]) if re.fullmatch(r"scan\d+", desc) else 1
            groups.setdefault(scan, {})[kind] = _values(a)
        t = _values(time) if time is not None else None
        for scan in sorted(groups):
            cols = groups[scan]
            n = {len(v) for v in cols.values()}
            if len(n) != 1:
                raise ValueError(f"{title}, scan {scan}: arrays of different lengths {sorted(n)}")
            (points,) = n
            incomplete = False
            if t is not None:
                # One time array serves every scan and restarts at 0 each time. A run
                # stopped mid-scan leaves that scan shorter (seen: 24 of 596 points): it
                # takes the first times, and is marked incomplete.
                if points > len(t):
                    raise ValueError(f"{title}, scan {scan}: {points} points but {len(t)} times")
                incomplete = points < len(t)
                cols = {QUANTITIES[0]: t[:points], **cols}
            table = pd.DataFrame(cols)
            label = title if len(groups) == 1 else f"{title} · scan {scan}"
            if incomplete:
                label += " (stopped)"
            meta = {**base, "scan": scan} if len(groups) > 1 else dict(base)
            if incomplete:
                meta["incomplete"] = True
            curves.append(Curve(label, technique, table, meta))
    if not curves:
        raise ValueError("the session holds no data")
    return curves
