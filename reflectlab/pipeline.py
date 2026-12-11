"""
pipeline.py — one reflectance spectroelectrochemistry run, from configuration to results,
with no user interface. app.py drives it; scripts and tests can too.

Flow
1. open_source(cfg)          video (MP4/MOV) or RAW sequence (DNG folder or zip)
2. extract_stats(cfg)        per-frame mean R, G, B in every ROI (patches and electrodes)
3. calibrate(stats, cfg)     transfer curve fitted ONCE on the first frames, then the
                             per-channel gains (and offsets) refitted on EVERY frame with
                             the curve fixed: illumination drift is corrected, the curve
                             is not allowed to wander from frame to frame.
4. reflectance(...)          electrode reflectance per channel, in the units of the
                             checker references (absolute if the references are)
5. couple(...)               electrochemical record, clock alignment, figures of merit
6. bundle(...)               zip with CSVs, figures, config.yaml and manifest.yaml

RAW sources are linear: the curve is fixed to 'linear' and only gains and offsets
(flare) are fitted.

Inputs:  Config; files on the local disk.
Outputs: pandas DataFrames, TransferFit, matplotlib figures, zip bytes.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import io
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from reflectlab import checker, colorimetry, colour, echem, merit, stills, transfer, video

RAW_SUFFIXES = {".zip", ".dng"}
VIDEO_SUFFIXES = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}
SCHEMA = 1


@dataclass
class Config:
    """Everything a run needs; saved as config.yaml and reloadable."""

    source: str = ""
    fps: float | None = None  # RAW sequences: frame rate (default 30); videos: override
    stride: int = 1
    rois: dict[str, list[int]] = field(default_factory=dict)  # name → [x, y, w, h]
    patches: list[str] = field(default_factory=list)  # checker patch names present
    electrodes: list[str] = field(default_factory=list)  # ROI names to measure
    reference_set: str = next(iter(checker.REFERENCE_SETS))
    custom_Y: list[float] | None = None  # overrides the set's Y when given (older configs)
    # User-defined tiles, overriding the reference set: [{name, Y, R, G, B}, ...];
    # R, G, B are optional (all three or none).
    tiles: list[dict] | None = None
    per_channel_refs: bool = True
    # Tile interpolation by default: on encoded video it gave the most accurate contrast
    # ratio of the checker methods (validated against RAW, reflect-lab_runs/07).
    model: str = "interpolation"  # 'auto', 'interpolation', a family, or a standard
    offset: bool = True
    gains_per_frame: bool = True
    calib_frames: int = 15
    echem_path: str | None = None
    current_unit: str = "µA"  # fallback when the file does not state its current unit
    current_unit_force: bool = False  # use current_unit even when the file states another
    technique: str = "auto"  # 'auto' (file metadata, else the record's shape), 'CA', 'CV'
    pssession_measurement: int = 0  # PSTrace session: which measurement
    pssession_scans: list[int] | None = None  # and which of its scans (None: all, joined)
    area_cm2: float | None = None
    scan_rate_V_s: float | None = None  # for CV exports without a time column
    clock: str = "auto"  # 'auto' (match step times) or 'manual'
    clock_offset_s: float = 0.0  # t_echem = t_optical + offset
    # Regions measured through a mask instead of their rectangle: name → the mask's
    # bounding box and run lengths (video.mask_to_spec), and how it was made.
    masks: dict[str, dict] = field(default_factory=dict)
    # How the masks were protected from selection bias: 'geometry', 'first cycle', 'none'.
    mask_bias_control: str = "geometry"
    first_cycle_end_s: float | None = None  # 'first cycle': steps before this are left out

    def to_yaml(self) -> str:
        """YAML text of the configuration; short lists ([x, y, w, h]) on one line."""

        class _Dumper(yaml.SafeDumper):
            pass

        def _list(dumper, data):
            flow = all(not isinstance(v, (list, dict)) for v in data)
            return dumper.represent_sequence("tag:yaml.org,2002:seq", data, flow_style=flow)

        _Dumper.add_representer(list, _list)
        return yaml.dump(
            {"schema": SCHEMA, **asdict(self)},
            Dumper=_Dumper,
            sort_keys=False,
            allow_unicode=True,
            width=100,
        )

    @classmethod
    def from_yaml(cls, text: str) -> Config:
        """Configuration from YAML text; unknown keys are ignored."""
        d = yaml.safe_load(text) or {}
        d.pop("schema", None)
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**known)


# ─── Sources ──────────────────────────────────────────────────────────────────


def source_kind(path: str | Path) -> str:
    """'raw' (DNG folder or zip), 'video' (encoded video), 'raw_image' (one RAW file) or
    'image' (one encoded photo: JPEG, PNG, TIFF, BMP)."""
    p = Path(path)
    if stills.is_still(p):
        return "raw_image" if stills.is_raw(p) else "image"
    if p.is_dir() or p.suffix.lower() in RAW_SUFFIXES:
        return "raw"
    if p.suffix.lower() in VIDEO_SUFFIXES:
        return "video"
    raise ValueError(
        f"{p.name}: not a video ({', '.join(sorted(VIDEO_SUFFIXES))}), a DNG folder or zip, "
        f"nor an image ({', '.join(sorted(stills.ENCODED_SUFFIXES | stills.RAW_SUFFIXES))})"
    )


def is_linear(cfg: Config) -> bool:
    """True when the source is RAW (sequence or single file): no transfer curve to undo."""
    return source_kind(cfg.source) in ("raw", "raw_image")


def is_still_source(cfg: Config) -> bool:
    """True when the source is a single image."""
    return source_kind(cfg.source) in ("image", "raw_image")


def open_source(cfg: Config):
    """The frame source of a configuration."""
    if source_kind(cfg.source) == "raw":
        return video.RawSequence(Path(cfg.source), fps=cfg.fps or 30.0, stride=cfg.stride)
    return video.EncodedVideo(Path(cfg.source), stride=cfg.stride)


def source_info(cfg: Config) -> dict:
    """Frames, fps and size of the source, as far as they can be known cheaply."""
    if is_still_source(cfg):
        w, h = stills.size(cfg.source)
        return {"kind": source_kind(cfg.source), "frames": 1, "fps": 0.0, "width": w, "height": h}
    src = open_source(cfg)
    if isinstance(src, video.RawSequence):
        names = src._names()
        first = src.read(names[0])
        return {
            "kind": "raw",
            "frames": len(names),
            "fps": src.fps,
            "width": 2 * first.shape[1],
            "height": 2 * first.shape[0],
        }
    return {"kind": "video", **src.info()}


def preview(cfg: Config, k: int = 0) -> tuple[np.ndarray, float]:
    """(displayable uint8 RGB image of frame k, full-resolution pixels per image pixel).

    RAW frames are shown with a grey-world balance and the sRGB curve, for display
    only; measurements never use this image.
    """
    if is_still_source(cfg):
        return stills.display(cfg.source)
    src = open_source(cfg)
    if isinstance(src, video.RawSequence):
        lin = src.read(src._names()[k])
        lin = lin / np.maximum(np.percentile(lin, 99.5, axis=(0, 1)), 1e-6)
        img = transfer.srgb_encode(np.clip(lin, 0, 1))
        return (255 * img).astype(np.uint8), 2.0
    return src.frame(k), 1.0


# ─── Extraction and calibration ───────────────────────────────────────────────


def extraction_rois(cfg: Config) -> dict:
    """Regions to read: (x, y, w, h) rectangles, or video.Masked where a mask is set."""
    out = {}
    for k, r in cfg.rois.items():
        out[k] = video.mask_from_spec(cfg.masks[k]) if k in cfg.masks else tuple(int(v) for v in r)
    return out


def extract_stats(cfg: Config, progress=None, max_frames: int | None = None) -> pd.DataFrame:
    """Per-frame channel means of every ROI; values in [0, 1] (codes / 255 for video)."""
    if not cfg.rois:
        raise ValueError("no ROIs defined")
    if is_still_source(cfg):
        rows = stills.roi_samples(cfg.source, extraction_rois(cfg))
        return pd.DataFrame(rows).mean(numeric_only=True).to_frame().T
    src = open_source(cfg)
    rois = extraction_rois(cfg)
    # Electrodes keep code histograms, to be decoded before they are averaged (audit #6).
    df = video.extract(src, rois, max_frames=max_frames, progress=progress, hist=cfg.electrodes)
    if isinstance(src, video.EncodedVideo):
        mean_cols = [c for c in df if c[-2:] in ("_R", "_G", "_B")]
        df[mean_cols] = df[mean_cols] / 255.0
        if cfg.fps:
            df["t_s"] = np.arange(len(df)) * cfg.stride / cfg.fps
    return df


CUSTOM_SET = "My own tiles"


def validate_tiles(tiles: list[dict]) -> list[str]:
    """Problems with user-defined tiles, in plain words (empty list = fine)."""
    errs = []
    names = [str(t.get("name", "")).strip() for t in tiles]
    if len(tiles) < 3:
        errs.append("define at least three tiles (four or more is better)")
    if any(not n for n in names):
        errs.append("every tile needs a name")
    if len(set(names)) != len(names):
        errs.append("tile names must be unique")
    if any(n.startswith(CHECK_PREFIX) for n in names):
        errs.append(f"tile names cannot start with '{CHECK_PREFIX}'")
    for t in tiles:
        y = t.get("Y")
        if y is None or not np.isfinite(float(y)) or not 0 < float(y) <= 1.5:
            errs.append(f"{t.get('name') or 'a tile'}: Y must be a reflectance between 0 and 1.5")
        rgb = [t.get(c) for c in "RGB"]
        given = [v for v in rgb if v is not None and np.isfinite(float(v))]
        if given and (len(given) != 3 or any(not 0 < float(v) <= 1.5 for v in given)):
            errs.append(f"{t.get('name') or 'a tile'}: give R, G and B all three (0-1.5), or none")
    return errs


def reference_checker(cfg: Config) -> checker.Checker:
    """The checker of the configuration: user tiles, or a set with custom Y applied."""
    if cfg.tiles:
        errs = validate_tiles(cfg.tiles)
        if errs:
            raise ValueError("; ".join(errs))
        names = [str(t["name"]).strip() for t in cfg.tiles]
        Y = np.array([float(t["Y"]) for t in cfg.tiles])
        has_rgb = all(
            all(t.get(c) is not None and np.isfinite(float(t[c])) for c in "RGB") for t in cfg.tiles
        )
        rgb = np.array([[float(t[c]) for c in "RGB"] for t in cfg.tiles]) if has_rgb else None
        return checker.Checker(names, Y, rgb, "tiles defined by the user")
    ch = checker.REFERENCE_SETS[cfg.reference_set]()
    if cfg.custom_Y:
        ch = checker.Checker(ch.names, np.array(cfg.custom_Y), None, "values typed by the user")
    return ch


def _patch_matrix(stats: pd.DataFrame, names: list[str], rows=slice(None)) -> np.ndarray:
    """(n_frames, n_patch, 3) channel means of the named patches."""
    cols = [[f"{n}_{c}" for c in "RGB"] for n in names]
    return np.stack([stats.iloc[rows][c].to_numpy() for c in cols], axis=1)


@dataclass
class Calibration:
    """Transfer curve and per-frame gains/offsets."""

    fit: transfer.TransferFit
    candidates: list[transfer.TransferFit]  # all models tried (auto), best first
    gains: np.ndarray  # (n_frames, 3)
    offsets: np.ndarray  # (n_frames, 3)
    refs: np.ndarray  # (n_patch, 3) references used
    patches: list[str]
    kind: str  # 'raw' or 'video'


def calibrate(stats: pd.DataFrame, cfg: Config) -> Calibration:
    """Fit the transfer curve on the first frames, then the gains on every frame."""
    if len(cfg.patches) < 3:
        raise ValueError("at least three checker patches are needed to fit a curve")
    ch = reference_checker(cfg)
    idx = [ch.names.index(p) for p in cfg.patches]
    ref_all = ch.reference(cfg.per_channel_refs)
    refs = ref_all[idx] if ref_all.ndim == 2 else np.repeat(ref_all[idx][:, None], 3, axis=1)
    P = _patch_matrix(stats, cfg.patches)
    V0 = P[: max(1, cfg.calib_frames)].mean(axis=0)
    kind = source_kind(cfg.source)

    if kind in ("raw", "raw_image"):
        candidates = [transfer.fit_standard(V0, refs, "linear", cfg.offset)]
    elif cfg.model == "auto":
        candidates = transfer.compare_models(V0, refs, cfg.offset)
        finite = [f for f in candidates if np.isfinite(f.aicc)]
        candidates = sorted(finite, key=lambda f: f.aicc) + [
            f for f in candidates if not np.isfinite(f.aicc)
        ]
    elif cfg.model == "interpolation":
        candidates = [transfer.fit_interpolation(V0, refs)]
    elif cfg.model in transfer.FAMILIES:
        candidates = [transfer.fit_family(V0, refs, cfg.model, cfg.offset)]
    else:
        candidates = [transfer.fit_standard(V0, refs, cfg.model, cfg.offset)]
    fit = candidates[0]

    n = len(stats)
    # The interpolated curve already passes through the tiles (offset included); per
    # frame it only needs a gain, which is what a change of lamp does to linear light.
    frame_offset = cfg.offset and fit.curves is None
    if cfg.gains_per_frame:
        g, o = np.empty((n, 3)), np.empty((n, 3))
        for k in range(n):
            L = fit.decode(P[k])
            g[k], o[k], _ = transfer._gains(L, refs, frame_offset)
    else:
        g, o = np.tile(fit.gains, (n, 1)), np.tile(fit.offsets, (n, 1))
    # A clipped tile can stay in order with the others and still bend the curve: warn
    # (audit #20), with the share of frames where it is clipped.
    for p in cfg.patches:
        col = f"{p}_sat"
        if col in stats:
            frac = stats[col].to_numpy(float)
            fit.warnings += tile_saturation_warnings(
                {p: float(np.nanmax(frac[: max(1, cfg.calib_frames)]))},
                frames=float(np.mean(frac > TILE_SAT_LIMIT)),
            )
    return Calibration(fit, candidates, g, o, refs, list(cfg.patches), kind)


# Share of a tile's pixels allowed to be saturated before the tile is not trusted.
TILE_SAT_LIMIT = 0.001


def tile_saturation_warnings(
    sat: dict[str, float], limit: float = TILE_SAT_LIMIT, frames: float | None = None
) -> list[str]:
    """Warnings for calibration tiles whose saturated share of pixels exceeds `limit`."""
    out = []
    for name, f in sat.items():
        if np.isfinite(f) and f > limit:
            where = f"; clipped in {100 * frames:.0f} % of the frames" if frames else ""
            out.append(
                f"tile {name}: {100 * f:.1f} % of its pixels saturated in the calibration "
                f"frames{where}. A clipped tile is not a reliable anchor: lower the "
                "exposure, or leave the tile out"
            )
    return out


CHECK_PREFIX = "check:"
# Deviation of a check tile above which the scene is flagged as position-dependent.
CHECK_LIMIT_PCT = 3.0


def check_regions(cfg: Config) -> dict[str, str]:
    """Check-tile regions → the checker tile each one repeats ('check:white' → 'white')."""
    return {n: n[len(CHECK_PREFIX) :] for n in cfg.rois if n.startswith(CHECK_PREFIX)}


def electrode_regions(cfg: Config, tile_names: list[str]) -> list[str]:
    """Regions that are neither checker tiles nor check tiles."""
    return [n for n in cfg.rois if n not in tile_names and not n.startswith(CHECK_PREFIX)]


def check_tiles(stats: pd.DataFrame, cal: Calibration, cfg: Config) -> pd.DataFrame:
    """Decode every check tile with the fitted curve and compare it with its reference.

    A check tile is a second copy of one of the checker tiles placed elsewhere in the
    frame, ideally next to the electrode. Decoded with the curve fitted on the checker,
    it should return its own reference. If it does not, the camera's response depends on
    position: local tone mapping (the app brightens regions with dark surroundings), or
    uneven illumination. Either way the electrode's absolute reflectance is uncertain by
    about that much. Ratios (CR) and response times are much less affected.
    """
    rows = []
    ch = reference_checker(cfg)
    ref_all = ch.reference(cfg.per_channel_refs)
    for region, tile in check_regions(cfg).items():
        if tile not in ch.names:
            continue
        i = ch.names.index(tile)
        ref = ref_all[i] if ref_all.ndim == 2 else np.repeat(ref_all[i], 3)
        V = stats[[f"{region}_{c}" for c in "RGB"]].to_numpy()
        R = (cal.fit.decode(V) - cal.offsets) / cal.gains
        Vt = stats[[f"{tile}_{c}" for c in "RGB"]].to_numpy() if tile in cfg.rois else None
        for j, c in enumerate("RGB"):
            meas = float(np.mean(R[:, j]))
            row = {
                "check region": region,
                "tile": tile,
                "channel": c,
                "reference": float(ref[j]),
                "decoded": meas,
                "deviation_pct": 100 * (meas / ref[j] - 1),
            }
            if Vt is not None:
                # Same tile, two places: how different the recorded values are.
                row["value_here"] = float(np.mean(V[:, j]))
                row["value_at_checker"] = float(np.mean(Vt[:, j]))
            rows.append(row)
    out = pd.DataFrame(rows)
    if not out.empty:
        out["flag"] = np.abs(out["deviation_pct"]) > CHECK_LIMIT_PCT
    return out


def decoded_mean(stats: pd.DataFrame, name: str, fit: transfer.TransferFit) -> np.ndarray:
    """(n, 3) mean decoded value of a region: decoded pixel by pixel, then averaged.

    The curve is not linear, so decoding a mean code is not the mean of the decoded
    pixels (audit #6: equal areas at codes 0 and 255 decode to 0.19, not 0.5, under
    BT.1886). Encoded sources carry a code histogram per region and frame; each code is
    decoded once and the histogram weights the result. Linear sources (RAW) and older
    statistics without histograms fall back to decoding the mean, which is exact for
    linear data.
    """
    col = f"{name}{video.HIST}"
    V = stats[[f"{name}_{c}" for c in "RGB"]].to_numpy(float)
    ok = np.isfinite(V).all(axis=1)
    out = np.full(V.shape, np.nan)
    out[ok] = fit.decode(V[ok])
    if col not in stats:
        return out
    has = np.array([isinstance(h, np.ndarray) for h in stats[col]])
    if has.any():
        H = np.stack(stats[col].to_numpy()[has]).astype(float)  # (n, 3, 256)
        lut = fit.decode(np.repeat((np.arange(256) / 255.0)[:, None], 3, axis=1))  # (256, 3)
        out[has] = np.einsum("ncb,bc->nc", H, lut) / H.sum(axis=2)
    return out


def reflectance(stats: pd.DataFrame, cal: Calibration, cfg: Config) -> pd.DataFrame:
    """Electrode reflectance per channel, in reference units, plus Y.

    R_c(t) = (decode(V_c(t)) − o_c(t)) / g_c(t). With per-channel references Y is the
    sRGB-weighted sum of the three channels, a luminance-like figure; with luminance
    references every channel is already on the Y scale.
    """
    out = pd.DataFrame({"t_s": stats.t_s})
    for e in cfg.electrodes:
        V = stats[[f"{e}_{c}" for c in "RGB"]].to_numpy()
        R = (decoded_mean(stats, e, cal.fit) - cal.offsets) / cal.gains
        for j, c in enumerate("RGB"):
            out[f"{e}_R{c}"] = R[:, j]
            out[f"{e}_enc{c}"] = V[:, j]  # as recorded, for comparison
        out[f"{e}_Y"] = colour.luminance(R)
        out[f"{e}_sat"] = stats[f"{e}_sat"]
    return out


# ─── Electrochemistry ─────────────────────────────────────────────────────────


def load_echem(cfg: Config, data: bytes | None = None, name: str | None = None) -> echem.EChem:
    """Read the electrochemical file (from disk, or from uploaded bytes).

    The readers take paths: uploaded bytes go to a temporary file, closed before it is
    read (Windows will not open a file twice) and deleted afterwards, whether or not the
    file could be read (audit #26).
    """
    if data is None:
        return _read_echem(cfg, Path(cfg.echem_path))
    import os
    import tempfile

    fd, tmp = tempfile.mkstemp(suffix=Path(name or "upload.csv").suffix)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        e = _read_echem(cfg, Path(tmp))
    finally:
        Path(tmp).unlink(missing_ok=True)
    if name:
        e.meta["source"] = name
    return e


def _read_echem(cfg: Config, path: Path) -> echem.EChem:
    e = echem.read(
        path,
        cfg.current_unit,
        force_unit=cfg.current_unit_force,
        technique=cfg.technique,
        measurement=cfg.pssession_measurement,
        scans=cfg.pssession_scans,
    )
    if e.t is None and cfg.scan_rate_V_s:
        e = echem.with_time_from_scan_rate(e, cfg.scan_rate_V_s)
    return e


def align_clock(t_opt, signal, e: echem.EChem) -> tuple[float, np.ndarray, np.ndarray]:
    """(offset, optical steps, echem steps) with t_echem = t_optical + offset.

    Steps are found in both records; the offset is the median difference between
    each optical step and the echem step nearest to it after a first alignment on
    the first steps. Needs a potential-step record.
    """
    if e.t is None:
        raise ValueError("the electrochemical record has no time axis")
    sw_e = merit.detect_switches(e.t, e.I, e.E)
    sw_o = merit.detect_switches_optical(t_opt, signal)
    if not len(sw_e) or not len(sw_o):
        raise ValueError("no steps found in one of the records; set the offset by hand")
    best = None
    # Try aligning each of the first optical steps on each of the first echem steps.
    for i in range(min(3, len(sw_o))):
        for j in range(min(3, len(sw_e))):
            off = sw_e[j] - sw_o[i]
            d = np.array([np.min(np.abs(sw_e - (s + off))) for s in sw_o])
            score = np.median(d)
            if best is None or score < best[0]:
                best = (score, off)
    off = best[1]
    pairs = [(s, sw_e[np.argmin(np.abs(sw_e - (s + off)))]) for s in sw_o]
    off = float(np.median([b - a for a, b in pairs]))
    return off, sw_o, sw_e


def step_merit(
    refl: pd.DataFrame, cfg: Config, e: echem.EChem | None, offset: float, switches_opt=None
) -> pd.DataFrame:
    """Figures of merit of every electrode and channel (R, G, B, Y) per step."""
    rows = []
    t = refl.t_s.to_numpy()
    for el in cfg.electrodes:
        base = refl[f"{el}_RR"].to_numpy()
        if e is not None and e.t is not None:
            sw = merit.detect_switches(e.t, e.I, e.E) - offset  # on the optical clock
            sw = sw[(sw > t[0]) & (sw < t[-1])]
            t_ec, I = e.t - offset, e.I
        else:
            sw = (
                switches_opt if switches_opt is not None else merit.detect_switches_optical(t, base)
            )
            t_ec, I = None, None
        for c in ("RR", "RG", "RB", "Y"):
            st = merit.step_response(
                t, refl[f"{el}_{c}"], sw, t_ec, I, cfg.area_cm2, luminance=c == "Y"
            )
            st.insert(0, "channel", c.replace("R", "", 1) if c != "Y" else "Y")
            st.insert(0, "electrode", el)
            if (
                el in cfg.masks
                and cfg.mask_bias_control == "first cycle"
                and cfg.first_cycle_end_s is not None
            ):
                # The mask was built on the first cycle: measure the later ones only.
                st = st[st.t_switch_s >= cfg.first_cycle_end_s]
            rows.append(st)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def colour_change(steps: pd.DataFrame) -> pd.DataFrame:
    """CIELAB of the bleached and coloured plateaus of every step, and ΔE*ab, ΔE00.

    Each step's R, G, B start and end values (reflectance, white = 1) are taken as
    linear sRGB under D65. For a colouring step the start is the bleached state and
    the end the coloured one; for a bleaching step the other way round.
    """
    rows = []
    rgb = steps[steps.channel.isin(list("RGB"))]
    for (el, n), g in rgb.groupby(["electrode", "step"]):
        if set(g.channel) != set("RGB"):
            continue
        g = g.set_index("channel").loc[list("RGB")]
        start = g.signal_start.to_numpy(float)
        end = g.signal_end.to_numpy(float)
        colouring = g.process.iloc[1] == "colouring"  # decided on G, the luminance channel
        bleached, coloured = (start, end) if colouring else (end, start)
        lab_b = colorimetry.linear_rgb_to_lab(np.clip(bleached, 0, None))
        lab_c = colorimetry.linear_rgb_to_lab(np.clip(coloured, 0, None))
        rows.append(
            {
                "electrode": el,
                "step": int(n),
                "process": g.process.iloc[1],
                **{f"{k}_bleached": v for k, v in zip("Lab", lab_b, strict=True)},
                **{f"{k}_coloured": v for k, v in zip("Lab", lab_c, strict=True)},
                "dE76": colorimetry.delta_e76(lab_b, lab_c),
                "dE00": colorimetry.delta_e2000(lab_b, lab_c),
            }
        )
    return pd.DataFrame(rows)


def summarise(steps: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(colour-change table, summary of every figure of merit with its uncertainty)."""
    col = colour_change(steps) if not steps.empty else pd.DataFrame()
    return col, merit.summary_table(steps, col)


def cv_table(refl: pd.DataFrame, cfg: Config, e: echem.EChem, offset: float) -> pd.DataFrame:
    """Optical channels against potential for a CV: E and I interpolated at frame times."""
    if e.t is None or e.E is None:
        raise ValueError("a CV needs time and potential; give the scan rate if time is missing")
    t = refl.t_s.to_numpy() + offset
    m = (t >= e.t[0]) & (t <= e.t[-1])
    out = refl.loc[m].copy()
    out["t_echem_s"] = t[m]
    out["E_V"] = np.interp(t[m], e.t, e.E)
    out["I_A"] = np.interp(t[m], e.t, e.I)
    for el in cfg.electrodes:
        for c in ("RR", "RG", "RB", "Y"):
            out[f"{el}_dOD_dt_{c}"] = merit.optical_derivative(out.t_s, out[f"{el}_{c}"])
    return out


# ─── Results bundle ───────────────────────────────────────────────────────────


def file_fingerprint(path: Path, chunk: int = 8 << 20) -> dict:
    """Size and SHA-256 of the file, or of its first and last 8 MiB when it is large.

    Videos of several GB would take minutes to hash in full; the partial hash still
    tells one recording from another, and says that it is partial.
    """
    p = Path(path)
    if p.is_dir():
        files = sorted(f for f in p.iterdir() if f.is_file())
        h = hashlib.sha256()
        for f in files:
            h.update(f.name.encode())
            h.update(str(f.stat().st_size).encode())
        return {"path": str(p), "files": len(files), "sha256_of_names_and_sizes": h.hexdigest()}
    size = p.stat().st_size
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        if size <= 2 * chunk:
            h.update(fh.read())
            kind = "sha256"
        else:
            h.update(fh.read(chunk))
            fh.seek(-chunk, 2)
            h.update(fh.read(chunk))
            kind = "sha256_first_and_last_8MiB"
    return {"path": str(p), "bytes": size, kind: h.hexdigest()}


def manifest(
    cfg: Config,
    cal: Calibration | None,
    e: echem.EChem | None,
    offset: float | None,
    checks: pd.DataFrame | None = None,
) -> dict:
    """What was run, on what, with what result: enough to repeat it."""
    from reflectlab import __version__

    m = {
        "reflect_lab_version": __version__,
        "created_utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "source": file_fingerprint(Path(cfg.source)),
        "references": reference_checker(cfg).source,
        "source_kind": source_kind(cfg.source),
    }
    if checks is not None and not checks.empty:
        m["check_tiles"] = [
            {
                "region": r["check region"],
                "tile": r["tile"],
                "channel": r["channel"],
                "deviation_pct": round(float(r["deviation_pct"]), 2),
            }
            for r in checks.to_dict("records")
        ]
    if cal is not None:
        f = cal.fit
        m["transfer"] = {
            "model": f.model,
            "gamma": round(float(f.gamma), 4),
            "gamma_ci95": [round(float(v), 4) for v in f.gamma_ci95] if f.gamma_ci95 else None,
            "offset_fitted": cfg.offset,
            "rmse_reference_units": round(float(f.rmse), 5),
            "fitted_on_frames": cfg.calib_frames,
            "gains_per_frame": cfg.gains_per_frame,
            "warnings": f.warnings,
        }
    if e is not None:
        m["echem"] = {k: v for k, v in e.meta.items() if isinstance(v, (str, int, float, bool))}
        if cfg.echem_path:
            m["echem"]["file"] = file_fingerprint(Path(cfg.echem_path))
        m["clock_offset_s"] = offset
    return m


def bundle(
    cfg: Config, tables: dict[str, pd.DataFrame], figures: dict[str, bytes], man: dict
) -> bytes:
    """Zip of results: CSV tables, PNG figures, config.yaml, manifest.yaml."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, df in tables.items():
            # Code histograms (audit #6) do not fit a CSV: they go to one .npz per table,
            # an array of shape (frames, 3, 256) per region.
            hcols = [c for c in df if str(c).endswith(video.HIST)]
            z.writestr(f"{name}.csv", df.drop(columns=hcols).to_csv(index=False))
            if hcols:
                arrays = {c[: -len(video.HIST)]: np.stack(df[c].to_numpy()) for c in hcols}
                npz = io.BytesIO()
                np.savez_compressed(npz, **arrays)
                z.writestr(f"{name}_code_histograms.npz", npz.getvalue())
        for name, png in figures.items():
            z.writestr(f"{name}.png", png)
        z.writestr("config.yaml", cfg.to_yaml())
        z.writestr("manifest.yaml", yaml.safe_dump(man, sort_keys=False, allow_unicode=True))
    return buf.getvalue()


# ─── Two states: oxidised against reduced, from two frames or two photos ──────


@dataclass
class State:
    """One state of the electrode: a frame of the recording, or a photo."""

    label: str
    frame: int | None = None  # index in the recording (averaged with ± n_avg neighbours)
    path: str | None = None  # a photo instead of a frame


def state_spec(cfg: Config, state: State, n_avg: int) -> dict:
    """Everything needed to repeat the reading of one state (audit #27).

    A frame state records its frame, the averaging window and the recording's
    fingerprint; a photo state records the photo's own path and fingerprint, not the
    main recording's.
    """
    spec: dict = {"label": state.label}
    if state.path:
        spec.update(kind="photo", path=str(state.path), file=file_fingerprint(Path(state.path)))
    else:
        spec.update(
            kind="frame",
            frame=int(state.frame),
            window=[max(0, int(state.frame) - n_avg), int(state.frame) + n_avg],
            n_avg=int(n_avg),
            source=cfg.source,
            file=file_fingerprint(Path(cfg.source)),
        )
    return spec


def state_samples(cfg: Config, state: State, n_avg: int = 3) -> pd.DataFrame:
    """Samples of one state: neighbouring frames, or the sub-blocks of a photo.

    Values in [0, 1] as extract_stats gives them. Frames: k − n_avg … k + n_avg (clipped
    to the recording). Photo: stills.BLOCKS² spatial sub-blocks of every ROI.
    """
    rois = extraction_rois(cfg)
    if state.path:
        tiles = [k for k in rois if k not in cfg.electrodes]
        df = pd.DataFrame(stills.roi_samples(state.path, rois, whole=tiles, hist=cfg.electrodes))
        df["sample"] = "sub-block"
        return df
    if state.frame is None:
        raise ValueError(f"{state.label}: give a frame or a photo")
    src = open_source(cfg)
    if isinstance(src, video.RawSequence):
        import rawpy

        names = src._names()
        lo, hi = max(0, state.frame - n_avg), min(len(names), state.frame + n_avg + 1)
        rows = []
        for i in range(lo, hi):
            data = src._bytes(names[i])
            with rawpy.imread(data) as raw:
                rows.append({"t_s": i / src.fps, **video._raw_crop_stats(raw, rois)})
    else:
        import cv2

        cap = cv2.VideoCapture(str(src.path))
        fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
        lo = max(0, state.frame - n_avg)
        cap.set(cv2.CAP_PROP_POS_FRAMES, lo)
        rows = []
        for i in range(lo, state.frame + n_avg + 1):
            ok, bgr = cap.read()
            if not ok:
                break
            st = video._encoded_crop_stats(bgr, rois, hist=cfg.electrodes)
            rows.append(
                {
                    "t_s": i / fps,
                    **{
                        k: (v if k.endswith(("_sat", video.HIST)) else v / 255.0)
                        for k, v in st.items()
                    },
                }
            )
        cap.release()
    if not rows:
        raise ValueError(f"{state.label}: frame {state.frame} could not be read")
    df = pd.DataFrame(rows)
    df["sample"] = "frame"
    return df


def effective_n(w) -> float:
    """Kish's effective sample size of weights w: (Σw)² / Σw²."""
    w = np.asarray(w, float)
    return float(w.sum() ** 2 / np.sum(w**2)) if w.size and np.sum(w**2) > 0 else 0.0


def weighted_mean_cov(X: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Weighted mean and covariance (reliability weights) of samples X (n, 3)."""
    w = np.asarray(w, float)
    m = w @ X / w.sum()
    v1, v2 = w.sum(), np.sum(w**2)
    if len(X) < 2 or v1 * v1 - v2 <= 0:
        return m, np.zeros((X.shape[1], X.shape[1]))
    D = X - m
    return m, (D * w[:, None]).T @ D / (v1 - v2 / v1)


def draw_state(X: np.ndarray, w: np.ndarray, draws: int, rng) -> np.ndarray:
    """Monte Carlo draws of one state's RGB reflectance, (draws, 3).

    Whole RGB vectors are drawn from a normal with the samples' weighted mean and their
    full covariance (audit #15): drawing R, G and B independently threw away the
    correlation of frame-to-frame or spot-to-spot fluctuations, which are mostly
    achromatic, and so misstated Y and invented chromatic scatter.
    """
    m, C = weighted_mean_cov(X, w)
    d = rng.multivariate_normal(m, C, size=draws, method="eigh")
    return np.clip(d, 1e-6, None)


def state_kind(cfg: Config, state: State) -> str:
    """'raw' or 'encoded': how one state's values must be decoded (audit #14)."""
    if state.path:
        return "raw" if stills.is_raw(state.path) else "encoded"
    return "raw" if source_kind(cfg.source) in ("raw", "raw_image") else "encoded"


def state_calibration(cfg: Config, state: State, n_avg: int = 3):
    """(samples, calibration, config) of one state, calibrated on its own tiles.

    The configuration is the run's, with the state's own source (so its decoder follows
    it, audit #14), its samples as calibration frames and a gain per sample.
    """
    s = state_samples(cfg, state, n_avg)
    cs = Config(
        **{
            **asdict(cfg),
            "source": state.path or cfg.source,
            "calib_frames": len(s),
            "gains_per_frame": True,
        }
    )
    return s, calibrate(s, cs), cs


def _tile_range_warnings(stats: pd.DataFrame, cfg: Config, label: str) -> list[str]:
    """Electrodes whose codes fall outside the tiles' range in a state: extrapolated."""
    out = []
    P = _patch_matrix(stats, cfg.patches)  # (n, patch, 3)
    lo, hi = np.nanmin(P, axis=(0, 1)), np.nanmax(P, axis=(0, 1))
    for el in cfg.electrodes:
        V = stats[[f"{el}_{c}" for c in "RGB"]].to_numpy(float)
        for j, c in enumerate("RGB"):
            v = V[:, j][np.isfinite(V[:, j])]
            if v.size and (v.min() < lo[j] or v.max() > hi[j]):
                out.append(
                    f"{label}, {el}, channel {c}: the electrode lies outside the tiles' range "
                    f"({v.min():.3f}–{v.max():.3f} against {lo[j]:.3f}–{hi[j]:.3f}); its "
                    "reflectance is extrapolated"
                )
    return out


def two_states(
    cfg: Config, a: State, b: State, n_avg: int = 3, draws: int = 4000, seed: int = 0
) -> dict:
    """Compare two states of each electrode: reflectance, CR, ΔOD, CIELAB and ΔE.

    A is taken as the bleached (oxidised, for WO3) state and B as the coloured one, so
    CR = R_A / R_B.

    Calibration (audit #13, #14): each state is calibrated on its own tiles, with the
    decoder its own source calls for (RAW linear, encoded through the chosen curve), so
    two photos at different exposures, or a RAW and a JPEG, each get the curve that
    holds for them. If a state's own tiles cannot be fitted, both states share one curve
    fitted on all their tiles, with a gain per sample (the exposure of each state); that
    needs both states to be of the same kind. Electrodes outside a state's tile range
    are flagged as extrapolated.

    Uncertainties come from the scatter of each state's samples (frame-to-frame noise,
    or the non-uniformity of the region in a photo, area-weighted), propagated by Monte
    Carlo with `draws` draws of whole RGB vectors per state (their covariance kept):
    they describe one frame or one spot, not the error of the mean, and do not include
    the calibration error. n_samples is the effective number of samples.
    """
    samples: dict[str, pd.DataFrame] = {}
    kinds = {a.label: state_kind(cfg, a), b.label: state_kind(cfg, b)}
    warns: list[str] = []
    cals, refls, checks = {}, [], []
    mode = "each state on its own tiles"
    try:
        for st in (a, b):
            s, cal_s, cs = state_calibration(cfg, st, n_avg)
            samples[st.label] = s
            cals[st.label] = cal_s
            r = reflectance(s, cal_s, cs)
            r["state"] = st.label
            refls.append(r)
            if check_regions(cfg):
                ch = check_tiles(s, cal_s, cs)
                ch.insert(0, "state", st.label)
                checks.append(ch)
            warns += _tile_range_warnings(s, cfg, st.label)
    except ValueError as exc:
        if kinds[a.label] != kinds[b.label]:
            raise ValueError(
                f"a state could not be calibrated on its own tiles ({exc}), and one RAW and "
                "one encoded state cannot share a curve"
            ) from exc
        mode = "one curve for both states, a gain per sample"
        for st in (a, b):
            if st.label not in samples:
                samples[st.label] = state_samples(cfg, st, n_avg)
        sa, sb = samples[a.label], samples[b.label]
        sa["state"], sb["state"] = a.label, b.label
        warns = [f"own-tile calibration failed ({exc}): {mode}"]
        stats = pd.concat([sa, sb], ignore_index=True)
        c2 = Config(
            **{
                **asdict(cfg),
                "source": a.path or cfg.source,
                "calib_frames": len(stats),
                "gains_per_frame": True,
            }
        )
        cal = calibrate(stats, c2)
        cals = {a.label: cal, b.label: cal}
        r = reflectance(stats, cal, c2)
        r["state"] = stats["state"].to_numpy()
        refls = [r]
        checks = [check_tiles(stats, cal, c2)] if check_regions(cfg) else []
        for st, s in ((a, sa), (b, sb)):
            warns += _tile_range_warnings(s, cfg, st.label)
    refl = pd.concat(refls, ignore_index=True)
    weights = pd.concat([samples[a.label], samples[b.label]], ignore_index=True)
    rng = np.random.default_rng(seed)
    state_rows, diff_rows = [], []
    for el in cfg.electrodes:
        cols = [f"{el}_R{c}" for c in "RGB"]
        wcol = f"{el}_npx"
        w_all = weights[wcol].to_numpy(float) if wcol in weights else np.ones(len(weights))
        sel = {}
        for lab in (a.label, b.label):
            m = (refl.state == lab).to_numpy()
            X, w = refl.loc[m, cols].to_numpy(float), w_all[m]
            ok = np.isfinite(X).all(axis=1) & np.isfinite(w) & (w > 0)
            sel[lab] = (X[ok], w[ok])
        (A, wA), (B, wB) = sel[a.label], sel[b.label]
        (mA, cA), (mB, cB) = weighted_mean_cov(A, wA), weighted_mean_cov(B, wB)
        sA, sB = np.sqrt(np.diag(cA)), np.sqrt(np.diag(cB))
        dA, dB = draw_state(A, wA, draws, rng), draw_state(B, wB, draws, rng)
        for lab, m, sd, d, n in (
            (a.label, mA, sA, dA, effective_n(wA)),
            (b.label, mB, sB, dB, effective_n(wB)),
        ):
            Y = colour.luminance(d)
            lab_d = colorimetry.linear_rgb_to_lab(d)
            vals = {
                **{c: (m[j], sd[j]) for j, c in enumerate("RGB")},
                "Y": (float(colour.luminance(m)), float(Y.std())),
                **{
                    f"{c}*": (float(colorimetry.linear_rgb_to_lab(m)[j]), float(lab_d[:, j].std()))
                    for j, c in enumerate("Lab")
                },
            }
            for q, (v, e) in vals.items():
                state_rows.append(
                    {
                        "electrode": el,
                        "state": lab,
                        "quantity": q,
                        "value": float(v),
                        "sd": float(e),
                        "n_samples": n,
                    }
                )
        YA, YB = colour.luminance(dA), colour.luminance(dB)
        labA, labB = colorimetry.linear_rgb_to_lab(dA), colorimetry.linear_rgb_to_lab(dB)
        nomA, nomB = colorimetry.linear_rgb_to_lab(mA), colorimetry.linear_rgb_to_lab(mB)
        de00 = np.array([colorimetry.delta_e2000(x, y) for x, y in zip(labA, labB, strict=True)])
        derived = {
            **{("CR", c): (mA[j] / mB[j], dA[:, j] / dB[:, j]) for j, c in enumerate("RGB")},
            ("CR", "Y"): (colour.luminance(mA) / colour.luminance(mB), YA / YB),
            # WCAG: lighter over darker, whichever state that is.
            ("CR (WCAG, eq. 3)", "Y"): (
                float(merit.wcag_contrast(colour.luminance(mA), colour.luminance(mB))),
                merit.wcag_contrast(YA, YB),
            ),
            **{
                ("ΔOD", c): (np.log10(mA[j] / mB[j]), np.log10(dA[:, j] / dB[:, j]))
                for j, c in enumerate("RGB")
            },
            ("ΔOD", "Y"): (
                np.log10(colour.luminance(mA) / colour.luminance(mB)),
                np.log10(YA / YB),
            ),
            **{
                (f"Δ{c}*", "Lab"): (nomB[j] - nomA[j], labB[:, j] - labA[:, j])
                for j, c in enumerate("Lab")
            },
            ("ΔE*ab", "Lab"): (
                float(np.linalg.norm(nomB - nomA)),
                np.linalg.norm(labB - labA, axis=1),
            ),
            ("ΔE00", "Lab"): (colorimetry.delta_e2000(nomA, nomB), de00),
        }
        for (q, ch), (v, d) in derived.items():
            diff_rows.append(
                {
                    "electrode": el,
                    "quantity": q,
                    "channel": ch,
                    "value": float(v),
                    "sd": float(np.std(d)),
                    "ci95_low": float(np.percentile(d, 2.5)),
                    "ci95_high": float(np.percentile(d, 97.5)),
                }
            )
    return {
        "states": pd.DataFrame(state_rows),
        "differences": pd.DataFrame(diff_rows),
        "samples": refl,
        "calibration": cals[a.label],
        "calibrations": cals,
        "calibration_mode": mode,
        "kinds": kinds,
        "warnings": warns,
        "checks": pd.concat(checks, ignore_index=True) if checks else None,
    }
