"""
app.py — reflect-lab: reflectance spectroelectrochemistry from video, with a LEGO
luminance checker and the electrochemical record of the same experiment.

Run with `uv run streamlit run app.py` (or the start.* launchers). Everything runs on
this computer; videos are opened from their path, not uploaded.

Tabs follow the work: 1 Source → 2 Regions → 3 Checker → 4 Electrochemistry → 5 Analysis.
All the calculation lives in reflectlab.pipeline; this file only collects choices and
shows results.
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw
from streamlit_image_coordinates import streamlit_image_coordinates

from reflectlab import __version__, checker, echem, maps, merit, pipeline, plots, transfer

HERE = Path(__file__).parent
st.set_page_config(
    page_title="reflect-lab", page_icon=str(HERE / "assets/bcmaterials_symbol.png"), layout="wide"
)
ss = st.session_state

# ─── State ────────────────────────────────────────────────────────────────────

DEFAULTS = {
    "cfg": pipeline.Config(),
    "stats": None,  # per-frame ROI statistics of the last extraction
    "stats_key": None,  # what those statistics were computed from
    "cal": None,
    "refl": None,
    "echem": None,
    "echem_name": None,
    "offset": 0.0,
    "steps": None,
    "drag_t": None,
    "preview_k": 0,
}
for k, v in DEFAULTS.items():
    ss.setdefault(k, v)
cfg: pipeline.Config = ss.cfg

ROI_COLOURS = {  # outline colour per region kind
    "white": (13, 82, 160),
    "medium_stone_grey": (13, 82, 160),
    "dark_stone_grey": (13, 82, 160),
    "black": (13, 82, 160),
}
ELECTRODE_COLOUR = (250, 140, 30)
CHECK_COLOUR = (0, 156, 222)


def stats_key() -> tuple:
    """What the cached statistics depend on: source, stride, fps and ROIs."""
    return (
        cfg.source,
        cfg.stride,
        cfg.fps,
        tuple(sorted((k, tuple(v)) for k, v in cfg.rois.items())),
    )


def invalidate():
    """Drop results that no longer match the configuration."""
    ss.cal = ss.refl = ss.steps = None
    ss.preview_cal = ss.preview_checks = None
    ss.two = ss.dmap = None


# Settings that only concern the electrochemical record: changing them must not throw
# away optical results (calibration preview, two-state comparison).
ECHEM_FIELDS = {
    "echem_path", "current_unit", "current_unit_force", "technique", "pssession_measurement",
    "pssession_scans", "area_cm2", "scan_rate_V_s", "clock", "clock_offset_s",
}  # fmt: skip


def snapshot(optical_only: bool = False) -> str:
    """The configuration as YAML text: the key a result is stored under (audit #7).

    A result is shown and exported only while the configuration still equals the one it
    was computed from, whichever widget or file changed it.
    """
    c = cfg
    if optical_only:
        c = pipeline.Config(**{k: v for k, v in asdict(cfg).items() if k not in ECHEM_FIELDS})
    return c.to_yaml()


def fresh(key: str, current: str):
    """ss[key] if it was computed under `current`, else None (and it is dropped)."""
    if ss.get(key) is not None and ss.get(f"{key}_snapshot") != current:
        ss[key] = None
    return ss.get(key)


@st.cache_data(show_spinner=False, max_entries=8)
def cached_preview(source: str, fps, k: int):
    """Preview image of frame k and its scale (cached per source and frame)."""
    c = pipeline.Config(source=source, fps=fps)
    return pipeline.preview(c, k)


@st.cache_data(show_spinner=False, max_entries=4)
def cached_info(source: str, fps):
    """Source information (cached)."""
    return pipeline.source_info(pipeline.Config(source=source, fps=fps))


def draw_rois(img: np.ndarray, scale: float, highlight: str | None) -> Image.Image:
    """Preview with every ROI outlined and labelled; the selected one drawn thicker."""
    out = Image.fromarray(img).convert("RGB")
    d = ImageDraw.Draw(out)
    lw = max(2, round(max(out.size) / 350))
    for name, (x, y, w, h) in cfg.rois.items():
        col = (
            CHECK_COLOUR
            if name.startswith(pipeline.CHECK_PREFIX)
            else ROI_COLOURS.get(name, ELECTRODE_COLOUR)
        )
        box = [x / scale, y / scale, (x + w) / scale, (y + h) / scale]
        d.rectangle(box, outline=col, width=lw * (2 if name == highlight else 1))
        d.text((box[0] + 3, box[1] + 2), name, fill=col)
    return out


def display_width(img: np.ndarray) -> int | str:
    """Portrait previews at a fixed width so they do not fill several screens."""
    return 420 if img.shape[0] > img.shape[1] else "stretch"


def show_checks(checks: pd.DataFrame | None) -> None:
    """Table and verdict of the check tiles."""
    if checks is None or checks.empty:
        return
    st.markdown("**Check tiles** · decoded value against the tile's own reference")
    cols = [
        c
        for c in (
            "check region",
            "tile",
            "channel",
            "reference",
            "decoded",
            "deviation_pct",
            "value_here",
            "value_at_checker",
        )
        if c in checks
    ]
    st.dataframe(checks[cols].round(4), hide_index=True)
    worst = checks.loc[checks.deviation_pct.abs().idxmax()]
    if checks.flag.any():
        st.warning(
            f"{worst['check region']} reads {worst.deviation_pct:+.1f} % off its reference "
            f"({worst.channel} channel). The camera's response depends on where a tile is: "
            "absolute reflectances, and the CIELAB values built on them, are uncertain by "
            "about this much. Contrast ratios and response times are far less affected."
        )
    else:
        st.success(
            f"Check tiles within ±{pipeline.CHECK_LIMIT_PCT:.0f} % of their references "
            f"(worst {worst.deviation_pct:+.1f} %): no sign of a position-dependent response."
        )


# ─── Sidebar ──────────────────────────────────────────────────────────────────

with st.sidebar:
    # Both logos at one optical height, as in image-lab; BCMaterials in its short version.
    lg = st.columns([1.25, 1], vertical_alignment="center")
    lg[0].image(str(HERE / "assets/bcmaterials_logo_short.png"), width="stretch")
    lg[1].image(str(HERE / "assets/med_group_logo.png"), width="stretch")
    st.markdown(
        f"**reflect-lab** {__version__}  \nReflectance spectroelectrochemistry "
        "from video, with a LEGO luminance checker."
    )
    st.divider()
    st.markdown("**Configuration**")
    st.download_button(
        "Save configuration (YAML)",
        cfg.to_yaml(),
        "reflectlab_config.yaml",
        on_click="ignore",
        width="stretch",
    )
    up = st.file_uploader("Load a configuration", type=["yaml", "yml"], key="cfg_up")
    if up is not None and ss.get("cfg_loaded") != up.file_id:
        ss.cfg = pipeline.Config.from_yaml(up.getvalue().decode("utf-8"))
        ss.cfg_loaded = up.file_id
        invalidate()
        st.rerun()
    if st.button("Start over", width="stretch"):
        for k in list(ss.keys()):
            del ss[k]
        st.rerun()

tabs = st.tabs(
    [
        "1 · Source",
        "2 · Regions",
        "3 · Checker",
        "4 · Electrochemistry",
        "5 · Analysis",
        "6 · Two states",
        "Manual",
    ]
)

# ─── 1 · Source ───────────────────────────────────────────────────────────────

with tabs[0]:
    st.markdown(
        "Give the **full path** of the recording on this computer: an encoded video "
        "(MP4, MOV, AVI, MKV, M4V), the RAW frames of a RAW video as a folder or zip of DNG "
        "files, or a single photo (JPEG, PNG, TIFF, BMP, DNG or another camera RAW) for the "
        "two-state comparison. Valid formats and their limits: see the Manual tab."
    )
    path = st.text_input("Recording", cfg.source, placeholder=r"C:\...\experiment.mp4")
    path = path.strip().strip('"')
    if path != cfg.source:
        cfg.source = path
        # A frame rate given for one source does not carry to another (audit #8): a RAW
        # sequence's rate would otherwise rescale the clock of an MP4 chosen after it.
        cfg.fps = None
        invalidate()
    info = None
    if cfg.source:
        p = Path(cfg.source)
        if not p.exists():
            st.error("That path does not exist on this computer.")
        else:
            try:
                kind = pipeline.source_kind(p)
                c1, c2 = st.columns(2)
                still = kind in ("image", "raw_image")
                if kind == "raw":
                    fps = c1.number_input(
                        "Frame rate of the RAW sequence (frames/s)",
                        0.1,
                        240.0,
                        float(cfg.fps or 30.0),
                        help="DNG frames carry no time stamp; time = frame number / this rate.",
                    )
                    if fps != cfg.fps:
                        cfg.fps = fps
                        invalidate()
                stride = (
                    cfg.stride
                    if still
                    else c2.number_input(
                        "Use one frame in",
                        1,
                        100,
                        int(cfg.stride),
                        help="1 = every frame. Reading is fast (all cores); a larger value mainly "
                        "makes the tables shorter.",
                    )
                )
                if stride != cfg.stride:
                    cfg.stride = int(stride)
                    invalidate()
                with st.spinner("Reading the recording…"):
                    info = cached_info(cfg.source, cfg.fps)
                label = {
                    "raw": "RAW sequence (linear)",
                    "video": "Encoded video",
                    "image": "Photo (encoded)",
                    "raw_image": "Photo (RAW, linear)",
                }[kind]
                if still:
                    st.success(f"{label} · {info['width']} × {info['height']} px")
                    st.info(
                        "A single photo: draw the regions in tab 2, then compare it with a "
                        "second photo in tab 6 (Two states)."
                    )
                else:
                    st.success(
                        f"{label} · {info['frames']} frames · {info['fps']:.3f} frames/s · "
                        f"{info['width']} × {info['height']} px"
                    )
                    if kind == "video":
                        if cfg.fps:
                            st.warning(
                                f"The analysis runs on {cfg.fps:g} frames/s, set in the "
                                f"configuration, not on the file's {info['fps']:.3f}."
                            )
                            if st.button("Use the file's frame rate"):
                                cfg.fps = None
                                invalidate()
                                st.rerun()
                        else:
                            st.caption(f"Analysis clock: the file's {info['fps']:.3f} frames/s.")
                if kind in ("video", "image"):
                    st.info(
                        "Encoded video: the app writes a transfer curve (gamma) into every "
                        "frame. The checker in tab 3 is used to undo it. If the app could "
                        "record RAW, prefer the RAW frames."
                    )
            except (ValueError, OSError) as exc:
                st.error(str(exc))

# ─── 2 · Regions ──────────────────────────────────────────────────────────────

with tabs[1]:
    if not cfg.source or not Path(cfg.source).exists():
        st.info("Choose a recording in tab 1 first.")
    else:
        info = cached_info(cfg.source, cfg.fps)
        try:
            ref_names = pipeline.reference_checker(cfg).names
        except ValueError:
            ref_names = checker.REFERENCE_SETS[cfg.reference_set]().names
        st.caption("Tile names come from tab 3 (Checker), where you can define your own tiles.")
        left, right = st.columns([1, 2])
        with left:
            if info["frames"] > 1:
                ss.preview_k = st.slider(
                    "Frame shown",
                    0,
                    info["frames"] - 1,
                    min(int(ss.preview_k), info["frames"] - 1),
                    help="Draw on a frame where every region is clearly visible.",
                )
            else:
                ss.preview_k = 0
            electrodes = pipeline.electrode_regions(cfg, ref_names)
            checks = list(pipeline.check_regions(cfg))
            options = ref_names + electrodes + checks + ["＋ new electrode region", "＋ check tile"]
            target = st.radio(
                "Region to draw", options, key="target", format_func=lambda n: n.replace("_", " ")
            )
            if target == "＋ new electrode region":
                new = st.text_input("Name of the new region", "WE")
                target = new.strip() or "WE"
            elif target == "＋ check tile":
                tile = st.selectbox(
                    "Which checker tile is repeated?",
                    ref_names,
                    index=1 if len(ref_names) > 1 else 0,
                    format_func=lambda n: n.replace("_", " "),
                )
                target = pipeline.CHECK_PREFIX + tile
                st.caption(
                    "A check tile is a second, identical tile placed elsewhere, ideally next "
                    "to the electrode, in the same surroundings. The app decodes it with the "
                    "curve fitted on the checker; if it does not come back at its own value, "
                    "the camera's response depends on position (local tone mapping or uneven "
                    "light), and absolute reflectances are uncertain by that much."
                )
            st.caption(
                "Drag a rectangle on the image. The checker tiles go from white to "
                "black; draw well inside each tile, away from its edges and from "
                "reflections."
            )
        with right:
            img, scale = cached_preview(cfg.source, cfg.fps, int(ss.preview_k))
            shown = draw_rois(img, scale, target)
            val = streamlit_image_coordinates(
                shown, key="roi_drag", click_and_drag=True, width=display_width(img)
            )
            if val and val.get("unix_time") != ss.drag_t and val.get("x1") != val.get("x2"):
                ss.drag_t = val["unix_time"]
                k = scale * img.shape[1] / val["width"]  # displayed px → full-resolution px
                x0, x1 = sorted((val["x1"], val["x2"]))
                y0, y1 = sorted((val["y1"], val["y2"]))
                # Keep the rectangle inside the image: extraction rejects any ROI that
                # does not fit, and rounding at an edge could overshoot by a pixel.
                full_w, full_h = round(scale * img.shape[1]), round(scale * img.shape[0])
                x, y = min(round(x0 * k), full_w - 2), min(round(y0 * k), full_h - 2)
                cfg.rois[target] = [
                    max(0, x),
                    max(0, y),
                    min(max(2, round((x1 - x0) * k)), full_w - max(0, x)),
                    min(max(2, round((y1 - y0) * k)), full_h - max(0, y)),
                ]
                invalidate()
                st.rerun()

        if cfg.rois:
            st.markdown("**Regions** (full-resolution pixels; edit the numbers or tick to delete)")
            table = pd.DataFrame(
                [
                    {"region": n, "x": r[0], "y": r[1], "w": r[2], "h": r[3], "delete": False}
                    for n, r in cfg.rois.items()
                ]
            )
            edited = st.data_editor(table, hide_index=True, disabled=["region"], key="roi_table")
            new_rois = {
                r.region: [int(r.x), int(r.y), int(r.w), int(r.h)]
                for r in edited.itertuples()
                if not r.delete
            }
            if new_rois != cfg.rois:
                cfg.rois = new_rois
                invalidate()
                st.rerun()
        cfg.patches = [n for n in ref_names if n in cfg.rois]
        cfg.electrodes = pipeline.electrode_regions(cfg, ref_names)
        if cfg.rois and len(cfg.patches) < 3:
            st.warning("Draw at least three checker tiles (four is better) to fit the curve.")
        if cfg.rois and not cfg.electrodes:
            st.warning("Add at least one electrode region.")

# ─── 3 · Checker ──────────────────────────────────────────────────────────────

with tabs[2]:
    c1, c2 = st.columns(2)
    with c1:
        sets = [*checker.REFERENCE_SETS, pipeline.CUSTOM_SET]
        current = pipeline.CUSTOM_SET if cfg.tiles else cfg.reference_set
        rs = st.selectbox("Reference values of the tiles", sets, index=sets.index(current))
        if rs == pipeline.CUSTOM_SET:
            if not cfg.tiles:  # start from the set shown before, so there is something to edit
                base = checker.REFERENCE_SETS[cfg.reference_set]()
                cfg.tiles = [
                    {
                        "name": n,
                        "Y": float(y),
                        **(
                            {c: float(v) for c, v in zip("RGB", base.rgb[i], strict=True)}
                            if base.rgb is not None
                            else {"R": None, "G": None, "B": None}
                        ),
                    }
                    for i, (n, y) in enumerate(zip(base.names, base.Y, strict=True))
                ]
                invalidate()
            st.caption(
                "Name each tile and give its reflectance (0-1; Y, and optionally R, G, B per "
                "channel). Add or delete rows freely. Measured values (integrating sphere, "
                "spectrophotometer) are best; any grey patch of known reflectance will do."
            )
            edited = st.data_editor(
                pd.DataFrame(cfg.tiles, columns=["name", "Y", "R", "G", "B"]),
                num_rows="dynamic",
                hide_index=True,
                key="tiles_editor",
                column_config={
                    c: st.column_config.NumberColumn(c, format="%.4f", min_value=0.0, max_value=1.5)
                    for c in ("Y", "R", "G", "B")
                },
            )
            rows = [
                {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in r.items()}
                for r in edited.to_dict("records")
                if str(r.get("name") or "").strip()
            ]
            if rows != cfg.tiles:
                cfg.tiles = rows
                invalidate()
            for err in pipeline.validate_tiles(cfg.tiles):
                st.error(err)
            if st.button("Reset to the measured LEGO tiles"):
                cfg.tiles, cfg.reference_set = None, next(iter(checker.REFERENCE_SETS))
                invalidate()
                st.rerun()
        else:
            if rs != cfg.reference_set or cfg.tiles:
                cfg.reference_set, cfg.custom_Y, cfg.tiles = rs, None, None
                invalidate()
            ch = checker.REFERENCE_SETS[cfg.reference_set]()
            st.caption(ch.source)
            ref_tab = pd.DataFrame({"tile": ch.names, "Y": ch.Y})
            if ch.rgb is not None:
                ref_tab[["R", "G", "B"]] = ch.rgb
            st.dataframe(ref_tab.round(4), hide_index=True)
        per = st.checkbox(
            "Use a reference per channel (R, G, B) when the set has one",
            cfg.per_channel_refs,
            help="The LEGO greys are not perfectly neutral; "
            "per-channel references take that into account.",
        )
        if per != cfg.per_channel_refs:
            cfg.per_channel_refs = per
            invalidate()
    with c2:
        try:
            raw = bool(cfg.source) and Path(cfg.source).exists() and pipeline.is_linear(cfg)
        except ValueError:
            raw = False
        if raw:
            st.info(
                "RAW frames are linear: no curve is fitted, only a gain per channel "
                "(and an offset for flare)."
            )
        else:
            models = ["auto", "interpolation"] + list(transfer.FAMILIES) + list(transfer.STANDARDS)
            labels = {
                "auto": "Automatic: fit them all, keep the best (AICc)",
                "interpolation": "Tile interpolation: through every tile, no equation",
                "power": "Power law, γ fitted",
                "srgb-type": "sRGB shape, γ fitted",
                "rec709-type": "Rec. 709 shape, γ fitted",
                "linear": "Linear (no curve)",
                "srgb": "sRGB standard (fixed)",
                "rec709": "Rec. 709 standard (fixed)",
                "bt1886": "BT.1886, γ = 2.4 (fixed)",
            }
            st.warning(
                "**Encoded video.** Contrast ratios and response times are reliable to a few "
                "per cent; absolute reflectance and CIELAB (ΔE) are not. In a MotionCam MP4 "
                "validated against its own RAW frames, the app's local tone mapping made the "
                "electrode read about 30 % brighter than the checker predicted, and the blue "
                "channel showed kinetics the sensor never saw. Add a check tile next to the "
                "electrode (tab 2) to measure this in your set-up, and use RAW for absolute values."
            )
            m = st.selectbox(
                "Transfer curve", models, index=models.index(cfg.model), format_func=labels.get
            )
            if m != cfg.model:
                cfg.model = m
                invalidate()
        off = st.checkbox(
            "Fit an offset (flare, gloss of the tiles)",
            cfg.offset,
            help="Recommended. The black tile's apparent reflectance depends on "
            "how its gloss is lit; an offset absorbs it.",
        )
        gpf = st.checkbox(
            "Refit the gains on every frame (corrects lamp drift)", cfg.gains_per_frame
        )
        nf = st.number_input("Frames averaged to fit the curve", 1, 500, int(cfg.calib_frames))
        if (off, gpf, nf) != (cfg.offset, cfg.gains_per_frame, cfg.calib_frames):
            cfg.offset, cfg.gains_per_frame, cfg.calib_frames = off, gpf, int(nf)
            invalidate()

    ready = bool(cfg.source) and len(cfg.patches) >= 3
    if st.button("Fit on the first frames", type="primary", disabled=not ready):
        keep = list(cfg.patches) + list(pipeline.check_regions(cfg))
        sub = pipeline.Config(
            **{**cfg.__dict__, "rois": {k: cfg.rois[k] for k in keep}, "electrodes": []}
        )
        with st.spinner("Reading the first frames…"):
            st_first = pipeline.extract_stats(sub, max_frames=cfg.calib_frames)
            ss.preview_cal = pipeline.calibrate(st_first, sub)
            ss.preview_checks = pipeline.check_tiles(st_first, ss.preview_cal, sub)
            ss.preview_cal_snapshot = snapshot(optical_only=True)
    cal = fresh("preview_cal", snapshot(optical_only=True))
    if cal is None:
        ss.preview_checks = None
    if cal is not None:
        rows = [
            {
                "model": f.model,
                "γ": f.gamma if f.a is not None else None,
                "γ 95 % interval": (
                    f"{f.gamma_ci95[0]:.2f}–{f.gamma_ci95[1]:.2f}" if f.gamma_ci95 else ""
                ),
                "RMS error (% reflectance)": 100 * f.rmse,
                "AICc": f.aicc,
            }
            for f in cal.candidates
        ]
        st.markdown(
            f"**Chosen: {cal.fit.model}**"
            + (f", γ = {cal.fit.gamma:.2f}" if cal.fit.a is not None else "")
        )
        st.dataframe(pd.DataFrame(rows).round(3), hide_index=True)
        if cal.fit.curves is not None:
            st.caption(
                "Tile interpolation passes through every tile, so its error is estimated by "
                "leaving each tile out and predicting it from the others (leave-one-out). "
                "Reflectances darker than the black tile or brighter than the white one are "
                "extrapolated and less certain."
            )
        for w in cal.fit.warnings:
            st.warning(w)
        show_checks(ss.get("preview_checks"))
        a, b = st.columns([2, 1])
        a.pyplot(plots.calibration(cal))
        b.pyplot(plots.profile(cal))

# ─── 4 · Electrochemistry ─────────────────────────────────────────────────────

with tabs[3]:
    st.markdown(
        "Optional. The electrochemical record of the same experiment: a PalmSens "
        "`.pssession`, a SPELEC/DropView CSV, or the text export of any potentiostat."
    )
    c1, c2, c3 = st.columns(3)
    unit = c1.selectbox(
        "Current unit in the file (if it does not say)",
        ["µA", "mA", "A", "nA"],
        index=["µA", "mA", "A", "nA"].index(cfg.current_unit),
    )
    area = c2.number_input(
        "Electrode area / cm² (0 = unknown)", 0.0, 100.0, float(cfg.area_cm2 or 0.0), format="%.4f"
    )
    rate = c3.number_input(
        "Scan rate / V s⁻¹ (only for CVs without a time column)",
        0.0,
        10.0,
        float(cfg.scan_rate_V_s or 0.0),
        format="%.4f",
    )
    cfg.current_unit, cfg.area_cm2 = unit, (area or None)
    cfg.scan_rate_V_s = rate or None
    d1, d2 = st.columns(2)
    cfg.current_unit_force = d1.checkbox(
        "Use this current unit even if the file states another",
        value=cfg.current_unit_force,
        help="Units written in the column headers win by default; time and potential "
        "are converted to s and V.",
    )
    cfg.technique = d2.selectbox(
        "Technique",
        list(echem.TECHNIQUES),
        index=list(echem.TECHNIQUES).index(cfg.technique),
        help="auto: the file's own metadata, else the shape of the potential "
        "(held between steps: CA; swept at a steady rate: CV).",
    )
    upe = st.file_uploader(
        "Electrochemical file",
        type=["pssession", "csv", "txt", "dat"],
        key=f"echem_up_{ss.get('echem_up_n', 0)}",
    )
    if upe is not None and upe.name.lower().endswith(".pssession"):
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td) / "s.pssession"
            tmp.write_bytes(upe.getvalue())
            try:
                meas = echem.pssession_scans(tmp)
            except ValueError:
                meas = []
        if meas:
            m1, m2 = st.columns(2)
            labels = [
                f"{k}: {title} ({len(sc)} scan{'s' * (len(sc) > 1)})" for k, sc, title in meas
            ]
            k = m1.selectbox(
                "Measurement in the session",
                range(len(meas)),
                index=min(cfg.pssession_measurement, len(meas) - 1),
                format_func=lambda i: labels[i],
            )
            have = meas[k][1]
            chosen = m2.multiselect(
                "Scans (joined on one clock)",
                have,
                default=[s for s in (cfg.pssession_scans or have) if s in have] or have,
            )
            cfg.pssession_measurement = k
            cfg.pssession_scans = None if sorted(chosen) == sorted(have) else sorted(chosen)
    # Parse again whenever the file's content or any reading setting changes (audit #5),
    # not only when the name does; a path from the configuration is loaded too.
    reading = (
        cfg.current_unit, cfg.current_unit_force, cfg.technique, cfg.scan_rate_V_s,
        cfg.pssession_measurement, tuple(cfg.pssession_scans or ()),
    )  # fmt: skip
    if upe is not None:
        import hashlib

        key = ("upload", hashlib.sha256(upe.getvalue()).hexdigest(), *reading)
        source_name = upe.name
        cfg.echem_path = None  # the upload replaces a path from the configuration
    elif cfg.echem_path:
        p_e = Path(cfg.echem_path)
        stamp = (p_e.stat().st_mtime_ns, p_e.stat().st_size) if p_e.exists() else None
        key = ("path", str(p_e), stamp, *reading)
        source_name = p_e.name
    else:
        key = None
    if key != ss.get("echem_key"):
        ss.echem = ss.echem_name = None
        ss.steps = None
        ss.echem_key = key
        if key is not None:
            try:
                if upe is not None:
                    ss.echem = pipeline.load_echem(cfg, upe.getvalue(), upe.name)
                else:
                    ss.echem = pipeline.load_echem(cfg)
                ss.echem_name = source_name
            except (ValueError, KeyError, OSError) as exc:
                st.error(f"Could not read {source_name}: {exc}")
    e = ss.echem
    if e is not None:
        st.success(
            f"{ss.echem_name}: {e.technique}, {e.I.size} points"
            + (
                ", time rebuilt from the scan rate"
                if "time_rebuilt_from_scan_rate_V_s" in e.meta
                else ""
            )
        )
        if e.meta.get("current_unit_assumed"):
            st.caption(f"The file does not state the current unit; {unit} assumed.")
        elif e.meta.get("current_unit_source") == "forced":
            st.caption(f"Current read as {unit}, as forced above.")
        units = [
            f"{q} in {e.meta[k]}"
            for q, k in (("time", "time_unit_in_file"), ("potential", "potential_unit_in_file"))
            if k in e.meta
        ]
        if units:
            st.caption("Read with " + ", ".join(units) + "; converted to s and V.")
        if e.technique == "unknown":
            st.warning(
                "The technique could not be told from the file: choose CA or CV above "
                "and load the file again."
            )
        if "scans" in e.meta:
            st.caption(f"PSTrace scans used: {e.meta['scans']}.")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7, 2.6))
        if e.t is not None:
            ax.plot(e.t, e.I * 1e3, color=plots.BLUE, lw=0.8)
            ax.set_xlabel("t / s")
            if e.technique == "CA":
                sw = merit.detect_switches(e.t, e.I, e.E)
                for s in sw:
                    ax.axvline(s, color=plots.ORANGE, lw=0.6)
                st.caption(
                    f"{len(sw)} potential steps found in the "
                    + ("potential." if e.E is not None else "current.")
                )
        else:
            ax.plot(e.E, e.I * 1e3, color=plots.BLUE, lw=0.8)
            ax.set_xlabel("E / V")
            st.warning(
                "This CV has no time column: give the scan rate above and load the "
                "file again to align it with the video."
            )
        ax.set_ylabel("I / mA")
        fig.tight_layout()
        st.pyplot(fig)
        if upe is None and cfg.echem_path:
            st.caption(f"Loaded from the configuration: {cfg.echem_path}")
        if st.button("Remove the electrochemical file"):
            ss.echem = ss.echem_name = None
            cfg.echem_path = None
            ss.echem_key = None
            ss.echem_up_n = ss.get("echem_up_n", 0) + 1  # empties the uploader
            st.rerun()

# ─── 5 · Analysis ─────────────────────────────────────────────────────────────

with tabs[4]:
    problems = []
    try:
        if cfg.source and Path(cfg.source).exists() and pipeline.is_still_source(cfg):
            problems.append("a single photo has no time course: use tab 6 (Two states)")
    except ValueError:
        pass
    if not cfg.source:
        problems.append("no recording (tab 1)")
    if len(cfg.patches) < 3:
        problems.append("fewer than three checker tiles (tab 2)")
    if not cfg.electrodes:
        problems.append("no electrode region (tab 2)")
    if problems:
        st.info("Before running: " + "; ".join(problems) + ".")
    run = st.button("Run the analysis", type="primary", disabled=bool(problems))
    if run:
        if ss.stats is None or ss.stats_key != stats_key():
            n = len(pipeline.open_source(cfg))
            bar = st.progress(0.0, text="Reading frames…")

            def tick(k, n=n, bar=bar):
                # Called once per block of frames, from the worker processes' results.
                bar.progress(min(1.0, (k + 1) / n), text=f"Reading frames… {k + 1}/{n}")

            import time
            import warnings

            t0 = time.perf_counter()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", RuntimeWarning)
                ss.stats = pipeline.extract_stats(cfg, progress=tick)
            ss.stats_key = stats_key()
            bar.empty()
            fell_back = any("sequentially" in str(w.message) for w in caught)
            ss.read_note = f"{len(ss.stats)} frames read in {time.perf_counter() - t0:.0f} s" + (
                " (one process: parallel reading was not available)" if fell_back else ""
            )
        ss.cal = pipeline.calibrate(ss.stats, cfg)
        ss.refl = pipeline.reflectance(ss.stats, ss.cal, cfg)
        ss.refl_snapshot = snapshot(optical_only=True)
        ss.steps = None

    if fresh("refl", snapshot(optical_only=True)) is None:
        ss.cal = ss.steps = None
    if ss.refl is not None:
        refl, cal, e = ss.refl, ss.cal, ss.echem
        f = cal.fit
        if ss.get("read_note"):
            st.caption(ss.read_note)
        for el, spec in cfg.masks.items():
            st.info(
                f"{el} is measured through a mask ({spec.get('how', '')}), not its rectangle. "
                f"Selection-bias control: {cfg.mask_bias_control}"
                + (
                    f"; steps before {cfg.first_cycle_end_s:g} s are left out."
                    if cfg.mask_bias_control == "first cycle" and cfg.first_cycle_end_s
                    else "."
                )
            )
        st.markdown(
            f"**Curve: {f.model}**"
            + (f", γ = {f.gamma:.2f}" if f.a is not None else "")
            + f" · RMS error on the tiles {100 * f.rmse:.2f} % reflectance"
        )
        for w in f.warnings:
            st.warning(w)
        video_src = not pipeline.is_linear(cfg)
        checks = pipeline.check_tiles(ss.stats, cal, cfg) if pipeline.check_regions(cfg) else None
        show_checks(checks)
        if video_src and checks is None:
            st.info(
                "No check tile in this recording. On encoded video the camera may respond "
                "differently at the electrode than at the checker (local tone mapping); a "
                "second copy of a tile next to the electrode measures it."
            )
        for el in cfg.electrodes:
            sat = refl[f"{el}_sat"].max()
            if sat > 0.001:
                st.warning(
                    f"{el}: up to {100 * sat:.1f} % of its pixels are saturated in some "
                    "frames. Those frames under-report the reflectance."
                )

        # Clock between video and potentiostat.
        steps_opt = None
        if e is not None and e.t is not None:
            c1, c2 = st.columns([1, 2])
            mode = c1.radio(
                "Clock alignment",
                ["automatic (step times)", "by hand"],
                index=0 if cfg.clock == "auto" else 1,
            )
            cfg.clock = "auto" if mode.startswith("auto") else "manual"
            if cfg.clock == "auto" and e.technique == "CA":
                try:
                    off, steps_opt, _ = pipeline.align_clock(
                        refl.t_s, refl[f"{cfg.electrodes[0]}_RR"], e
                    )
                    cfg.clock_offset_s = off
                    c2.success(f"t_potentiostat = t_video + {off:.3f} s")
                except ValueError as exc:
                    c2.error(str(exc))
            else:
                cfg.clock_offset_s = c2.number_input(
                    "t_potentiostat − t_video / s",
                    -1e5,
                    1e5,
                    float(cfg.clock_offset_s),
                    step=0.05,
                    format="%.3f",
                )
        ss.offset = cfg.clock_offset_s if e is not None else 0.0

        st.pyplot(plots.traces(refl, cfg.electrodes, e, ss.offset))

        figures, tables = {}, {"reflectance": refl, "frame_stats": ss.stats}
        steps = summ = colour_tab = None
        if e is not None and e.technique == "CV" and e.t is not None:
            cvt = pipeline.cv_table(refl, cfg, e, ss.offset)
            tables["cv"] = cvt
            fig = plots.cv(cvt, cfg.electrodes)
            st.pyplot(fig)
            figures["cv"] = plots.fig_png(fig)
        else:
            steps = pipeline.step_merit(refl, cfg, e, ss.offset, steps_opt)
            if not steps.empty:
                colour_tab, summ = pipeline.summarise(steps)
                tables.update(steps=steps, summary=summ, colour_change=colour_tab)
                with st.expander("Every step"):
                    st.dataframe(steps.round(4), hide_index=True)
                if not colour_tab.empty:
                    with st.expander("Colour of each step (CIELAB, ΔE*ab, ΔE00)"):
                        st.dataframe(colour_tab.round(2), hide_index=True)

        figures["traces"] = plots.fig_png(plots.traces(refl, cfg.electrodes, e, ss.offset))
        figures["calibration"] = plots.fig_png(plots.calibration(cal))
        figures["gamma_profile"] = plots.fig_png(plots.profile(cal))
        if checks is not None and not checks.empty:
            tables["check_tiles"] = checks
        man = pipeline.manifest(cfg, cal, e, ss.offset if e is not None else None, checks)
        st.download_button(
            "Download results (zip: CSV, figures, configuration, manifest)",
            pipeline.bundle(cfg, tables, figures, man),
            "reflectlab_results.zip",
            on_click="ignore",
            type="primary",
        )

        # The summary closes the tab: it is what a reader of the results looks for.
        if summ is not None and not summ.empty:
            st.divider()
            st.subheader("Summary of the figures of merit")
            st.markdown(
                "Mean ± SD over the repeated steps, and the 95 % confidence interval of the mean."
            )
            nice = merit.format_summary(summ)
            show = st.multiselect(
                "Channels shown",
                ["R", "G", "B", "Y", "Lab"],
                ["Y", "Lab"],
                help="Y is the luminance-like combination of the three channels; Lab "
                "rows hold the CIELAB coordinates and the colour differences.",
            )
            st.dataframe(nice[nice.channel.isin(show)], hide_index=True)
            if video_src:
                bad = checks is not None and not checks.empty and checks.flag.any()
                st.warning(
                    "Encoded video: CR, ΔOD and response times are the robust numbers here. "
                    "Absolute reflectances, L*a*b* and ΔE depend on the camera app's processing"
                    + (
                        f"; the check tiles show {checks.deviation_pct.abs().max():.0f} % "
                        "position-dependent error in this recording."
                        if bad
                        else ", which this recording cannot verify without a check tile."
                        if checks is None
                        else "; the check tiles found no position-dependent error."
                    )
                    + " Treat the B channel with caution: the app's colour matrix mixes it."
                )
            st.caption(
                "The error is the step-to-step scatter (repeatability). It does not "
                "include the checker calibration error, which shifts every step alike. "
                "Confidence intervals need at least three steps. CIELAB treats the three "
                "reflectances as linear sRGB under D65: good for colour changes of one "
                "electrode, not absolute colorimetry."
                + (
                    " η from reflectance: the light crosses the film twice, so it is not "
                    "directly comparable with η measured in transmission."
                    if steps is not None and "eta_cm2_C" in steps
                    else ""
                )
            )

# ─── 6 · Two states ───────────────────────────────────────────────────────────

with tabs[5]:
    st.markdown(
        "Compare **two states** of the electrode, for example oxidised (bleached) against "
        "reduced (coloured): two frames of the recording, or two photos. Gives the reflectance "
        "of each state and the differences: CR, ΔOD, L\\*a\\*b\\*, ΔE\\*ab and ΔE00."
    )
    ok_src = bool(cfg.source) and Path(cfg.source).exists()
    try:
        still_src = ok_src and pipeline.is_still_source(cfg)
    except ValueError:
        ok_src, still_src = False, False
    missing = []
    if not ok_src:
        missing.append("a recording or a photo (tab 1)")
    if len(cfg.patches) < 3:
        missing.append("at least three checker tiles (tab 2)")
    if not cfg.electrodes:
        missing.append("an electrode region (tab 2)")
    if missing:
        st.info("Needed first: " + "; ".join(missing) + ".")
    else:
        modes = ["Two photos"] if still_src else ["Two frames of this recording", "Two photos"]
        mode = st.radio("Compare", modes, horizontal=True)
        c1, c2 = st.columns(2)
        la = c1.text_input("Label of state A (taken as bleached)", "bleached (oxidised)")
        lb = c2.text_input("Label of state B (taken as coloured)", "coloured (reduced)")
        if la.strip() == lb.strip():
            st.error("The two states need different labels.")
        if mode.startswith("Two frames"):
            info = cached_info(cfg.source, cfg.fps)
            last = max(info["frames"] - 1, 1)
            fa = c1.number_input("Frame of state A", 0, last, 0)
            fb = c2.number_input("Frame of state B", 0, last, last // 2)
            n_avg = st.number_input(
                "Average each state over ± frames",
                0,
                50,
                5,
                help="Neighbouring frames give the frame-to-frame noise, used as the "
                "uncertainty. Keep both windows inside a plateau.",
            )
            if info["fps"]:
                st.caption(f"A at {fa / info['fps']:.2f} s, B at {fb / info['fps']:.2f} s.")
            for col, k in ((c1, fa), (c2, fb)):
                img, scale = cached_preview(cfg.source, cfg.fps, int(k))
                col.image(draw_rois(img, scale, None), width=260)
            sa = pipeline.State(la.strip(), frame=int(fa))
            sb = pipeline.State(lb.strip(), frame=int(fb))
        else:
            pa = (
                c1.text_input("Photo of state A", cfg.source if still_src else "")
                .strip()
                .strip('"')
            )
            pb = c2.text_input("Photo of state B", "").strip().strip('"')
            n_avg = 0
            st.caption(
                "The regions drawn in tab 2 are used on both photos: frame the two shots the "
                "same way (a stand helps). The uncertainty of each state is the non-uniformity "
                f"of the region over {pipeline.stills.BLOCKS}² sub-blocks."
            )
            for col, pth in ((c1, pa), (c2, pb)):
                if pth and Path(pth).exists() and pipeline.stills.is_still(pth):
                    img, scale = pipeline.stills.display(pth)
                    col.image(draw_rois(img, scale, None), width=260)
                elif pth:
                    col.error("Not an image file on this computer.")
            sa = pipeline.State(la.strip(), path=pa or None)
            sb = pipeline.State(lb.strip(), path=pb or None)
        if st.button("Compare the two states", type="primary", disabled=la.strip() == lb.strip()):
            try:
                with st.spinner("Reading both states…"):
                    ss.two = pipeline.two_states(cfg, sa, sb, n_avg=int(n_avg))
                ss.two_labels = (sa.label, sb.label)
                ss.two_snapshot = snapshot(optical_only=True) + repr((sa, sb, int(n_avg)))
                ss.two_cfg = cfg.to_yaml()  # what the export must carry
                ss.two_spec = {
                    "A": pipeline.state_spec(cfg, sa, int(n_avg)),
                    "B": pipeline.state_spec(cfg, sb, int(n_avg)),
                    "monte_carlo": {"draws": 4000, "seed": 0},
                }
            except (ValueError, OSError) as exc:
                st.error(str(exc))
                ss.two = None

    two = None
    if not missing:
        # Shown only while the configuration and both states are those it was computed
        # from (audit #7).
        two = fresh("two", snapshot(optical_only=True) + repr((sa, sb, int(n_avg))))
    if two is not None:
        f = two["calibration"].fit
        kinds = ", ".join(f"{k}: {v}" for k, v in two["kinds"].items())
        st.caption(f"Curve: {f.model}; calibration: {two['calibration_mode']} ({kinds}).")
        for w in two["warnings"]:
            st.warning(w)
        show_checks(two["checks"])
        stt = two["states"].copy()
        stt["value ± SD"] = [merit.fmt_pm(v, e) for v, e in zip(stt.value, stt.sd, strict=True)]
        st.markdown("**Each state**")
        st.dataframe(
            stt.pivot_table(
                index=["electrode", "quantity"],
                columns="state",
                values="value ± SD",
                aggfunc="first",
                sort=False,
            ).reset_index(),
            hide_index=True,
        )
        dif = two["differences"].copy()
        dif["value ± SD"] = [merit.fmt_pm(v, e) for v, e in zip(dif.value, dif.sd, strict=True)]
        dif["95 % interval"] = [
            f"{merit.fmt_pm(lo, e).split(' ±')[0]} – {merit.fmt_pm(hi, e).split(' ±')[0]}"
            for lo, hi, e in zip(dif.ci95_low, dif.ci95_high, dif.sd, strict=True)
        ]
        st.markdown(
            f"**Differences** · A = {ss.two_labels[0]}, B = {ss.two_labels[1]}; "
            "CR = R_A / R_B, Δ = B − A"
        )
        st.dataframe(
            dif[["electrode", "quantity", "channel", "value ± SD", "95 % interval"]],
            hide_index=True,
        )
        st.caption(
            "Uncertainties propagate the scatter of each state's samples by Monte Carlo: they "
            "describe one frame or one spot, not the error of the mean, and leave out the "
            "calibration error common to both states. CIELAB treats the reflectances as linear "
            "sRGB under D65."
        )
        if not pipeline.is_linear(cfg):
            st.warning(
                "Encoded video or photo: CR in G and Y is the robust number. In video 019 the "
                "MP4 gave ΔE*ab 51 % higher than its own RAW frames (35 against 23), and CR in "
                "R 14 % higher; the B channel was wrong. Use RAW for colour differences."
            )
        used = pipeline.Config.from_yaml(ss.two_cfg)  # the snapshot of the computation
        man = pipeline.manifest(used, two["calibration"], None, None, two["checks"])
        man["two_states"] = ss.two_spec
        tables = {
            "states": two["states"],
            "differences": two["differences"],
            "samples": two["samples"],
        }
        if two["checks"] is not None:
            tables["check_tiles"] = two["checks"]
        st.download_button(
            "Download the comparison (zip)",
            pipeline.bundle(
                used,
                tables,
                {
                    f"calibration_{k}".replace(" ", "_"): plots.fig_png(plots.calibration(c))
                    for k, c in two["calibrations"].items()
                },
                man,
            ),
            "reflectlab_two_states.zip",
            on_click="ignore",
        )

    # ── Per-pixel ΔOD map and suggested mask ──────────────────────────────────
    if not missing:
        st.divider()
        st.subheader("Per-pixel ΔOD map")
        st.markdown(
            "ΔOD = log₁₀(R_A / R_B) at every pixel, each state averaged as above. Every "
            "pixel is decoded with its own state's curve before anything is averaged. "
            "RAW at half resolution, video and photos binned 2 × 2. It shows where and how "
            "evenly the electrode colours, and suggests a mask for it."
        )
        map_key = snapshot(optical_only=True) + repr((sa, sb, int(n_avg)))
        if st.button("Compute the ΔOD map"):
            try:
                with st.spinner("Decoding both states pixel by pixel…"):
                    ss.dmap = maps.dod_map(cfg, sa, sb, int(n_avg))
                ss.dmap_snapshot = map_key
            except (ValueError, OSError) as exc:
                st.error(str(exc))
                ss.dmap = None
        dm = fresh("dmap", map_key)
        if dm is not None:
            c1, c2, c3 = st.columns(3)
            ch = c1.selectbox("Channel", list(maps.CHANNELS), index=3)
            el = c2.selectbox("Electrode", cfg.electrodes)
            grow = c3.slider(
                "Search window around the electrode's rectangle (× its size)",
                0.0,
                3.0,
                1.0,
                0.25,
                help="The suggestion is looked for inside the rectangle drawn in tab 2, grown "
                "by this much on every side. Grow it until the whole electrode fits.",
            )
            x, y, w, h = (v / dm.scale for v in cfg.rois[el])
            win = np.zeros(dm.dod.shape[:2], bool)
            gx, gy = grow * w, grow * h
            win[int(max(0, y - gy)) : int(y + h + gy), int(max(0, x - gx)) : int(x + w + gx)] = True
            try:
                sug = maps.suggest_mask(dm.channel(ch), within=win)
            except ValueError as exc:
                sug = None
                st.warning(f"No mask can be suggested: {exc}")
            strategy = st.radio(
                "Protect the figures of merit from selection bias",
                ["geometry", "first cycle", "none"],
                horizontal=True,
                help="A mask built from the response and then used to measure that response "
                "inflates CR and speeds. geometry: every pixel inside the electrode's outline "
                "counts, whatever it did. first cycle: the mask comes from the first cycle "
                "(choose A and B in it) and only later steps are measured. none: the "
                "suggestion as it is.",
            )
            mk = maps.bias_controlled_mask(sug, strategy) if sug is not None else None
            ys, xs = np.nonzero(win)
            crop = (xs.min(), ys.min(), xs.max() - xs.min() + 1, ys.max() - ys.min() + 1)
            a1, a2 = st.columns([3, 2])
            fig = plots.dod_map(dm, ch, mask=mk, crop=crop)
            png = plots.fig_png(fig)
            a1.image(png, width="stretch")
            for note in dict.fromkeys(dm.warnings):
                a2.caption(note)
            if sug is not None:
                d = dm.channel(ch)[mk]
                a2.markdown(
                    f"**Suggested mask** ({strategy}): {int(mk.sum())} map pixels; "
                    f"ΔOD {ch} inside it: median {np.nanmedian(d):.3f}, "
                    f"5–95 % {np.nanpercentile(d, 5):.3f}–{np.nanpercentile(d, 95):.3f}, "
                    f"CV {100 * np.nanstd(d) / abs(np.nanmean(d)):.1f} %. "
                    f"Otsu threshold {sug['threshold']:.3f}."
                )
                end = None
                if strategy == "first cycle":
                    end = a2.number_input(
                        "First cycle ends at / s (steps from then on are measured)",
                        0.0,
                        1e5,
                        float(cfg.first_cycle_end_s or 0.0),
                    )
                if a2.button(f"Use this mask for {el}", type="primary"):
                    info = cached_info(cfg.source, cfg.fps)
                    full = maps.to_full_resolution(mk, dm.scale, (info["height"], info["width"]))
                    cfg.masks = {
                        **cfg.masks,
                        el: maps.mask_to_spec(
                            full, f"ΔOD {ch} map, {dm.labels[0]} → {dm.labels[1]}, {strategy}"
                        ),
                    }
                    cfg.mask_bias_control = strategy
                    cfg.first_cycle_end_s = end
                    invalidate()
                    st.rerun()
            if el in cfg.masks:
                a2.success(f"{el} is measured through a mask: {cfg.masks[el].get('how', '')}.")
                if a2.button(f"Back to the rectangle for {el}"):
                    cfg.masks = {k: v for k, v in cfg.masks.items() if k != el}
                    invalidate()
                    st.rerun()
            import io
            import zipfile

            import tifffile

            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
                for c in maps.CHANNELS:
                    z.writestr(f"dOD_{c}.png", plots.fig_png(plots.dod_map(dm, c, mask=mk)))
                arr = io.BytesIO()
                np.save(arr, dm.dod)
                z.writestr("dOD_RGBY.npy", arr.getvalue())
                tif = io.BytesIO()
                tifffile.imwrite(tif, np.moveaxis(dm.dod, -1, 0), photometric="minisblack")
                z.writestr("dOD_RGBY.tif", tif.getvalue())
                if mk is not None:
                    mbuf = io.BytesIO()
                    np.save(mbuf, mk)
                    z.writestr("suggested_mask.npy", mbuf.getvalue())
                z.writestr(
                    "README.txt",
                    "dOD_RGBY.npy / .tif: float32 maps, channels R, G, B, Y (last axis in .npy, "
                    f"first in .tif); one map pixel = {dm.scale:g} × {dm.scale:g} full-resolution "
                    f"pixels. dOD = log10(R_A / R_B), A = {dm.labels[0]} (frames "
                    f"{dm.frames.get(dm.labels[0])}), B = {dm.labels[1]} (frames "
                    f"{dm.frames.get(dm.labels[1])}). NaN where either state is below 1e-4.\n",
                )
            st.download_button(
                "Download the ΔOD map (PNG, .npy, .tif)",
                buf.getvalue(),
                "reflectlab_dOD_map.zip",
                on_click="ignore",
            )

# ─── Manual ───────────────────────────────────────────────────────────────────

with tabs[6]:
    st.markdown((HERE / "MANUAL.md").read_text(encoding="utf-8"))
