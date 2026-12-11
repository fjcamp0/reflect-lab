"""The app renders and runs a whole analysis, driven through Streamlit's AppTest."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from reflectlab import pipeline

from .test_pipeline import PATCHES, WE, synthetic_video  # noqa: F401 (fixture)

APP = str(Path(__file__).parents[1] / "app.py")


def test_app_renders_empty():
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert len(at.tabs) == 7
    assert any("reflect-lab manual" in m.value for m in at.markdown)


def test_app_runs_analysis(synthetic_video):  # noqa: F811
    at = AppTest.from_file(APP, default_timeout=120)
    at.session_state["cfg"] = pipeline.Config(
        source=str(synthetic_video),
        fps=10.0,
        rois={**{k: list(v) for k, v in PATCHES.items()}, "WE": list(WE)},
        patches=list(PATCHES),
        electrodes=["WE"],
    )
    at.run()
    assert not at.exception
    run = next(b for b in at.button if b.label == "Run the analysis")
    run.click().run()
    assert not at.exception, at.exception
    assert at.session_state["refl"] is not None
    assert any(h.value == "Summary of the figures of merit" for h in at.subheader)
    if not any(d.label.startswith("Download results") for d in at.get("download_button")):
        pytest.fail("no results download offered")


def test_app_two_states(synthetic_video):  # noqa: F811
    at = AppTest.from_file(APP, default_timeout=120)
    at.session_state["cfg"] = pipeline.Config(
        source=str(synthetic_video),
        fps=10.0,
        rois={**{k: list(v) for k, v in PATCHES.items()}, "WE": list(WE)},
        patches=list(PATCHES),
        electrodes=["WE"],
    )
    at.run()
    assert not at.exception
    tab = at.tabs[5]
    tab.number_input[0].set_value(50)
    tab.number_input[1].set_value(110)
    at.run()
    next(b for b in at.button if b.label == "Compare the two states").click().run()
    assert not at.exception, at.exception
    assert at.session_state["two"] is not None
    assert any(m.value.startswith("**Differences**") for m in at.markdown)


# ─── Audit A6 · app state ─────────────────────────────────────────────────────


def _cfg(video, **kw):
    return pipeline.Config(
        source=str(video),
        fps=10.0,
        rois={**{k: list(v) for k, v in PATCHES.items()}, "WE": list(WE)},
        patches=list(PATCHES),
        electrodes=["WE"],
        **kw,
    )


def test_05_echem_reparsed_when_unit_changes_and_path_loaded(tmp_path):
    """#5: the configured echem_path was never loaded; a new unit left the old record."""
    f = tmp_path / "ca.txt"
    f.write_text("Time (s);Current\n0;1\n1;1\n2;1\n")
    at = AppTest.from_file(APP, default_timeout=60)
    at.session_state["cfg"] = pipeline.Config(echem_path=str(f))
    at.run()
    assert not at.exception, at.exception
    assert abs(at.session_state["echem"].I[0] - 1e-6) < 1e-12
    unit = next(s for s in at.tabs[3].selectbox if s.label.startswith("Current unit"))
    unit.set_value("mA").run()
    assert abs(at.session_state["echem"].I[0] - 1e-3) < 1e-12


def test_07_two_state_result_dropped_when_inputs_change(synthetic_video):  # noqa: F811
    """#7: an old comparison stayed visible, and exportable, after the inputs changed."""
    at = AppTest.from_file(APP, default_timeout=120)
    at.session_state["cfg"] = _cfg(synthetic_video)
    at.run()
    tab = at.tabs[5]
    tab.number_input[0].set_value(50)
    tab.number_input[1].set_value(110)
    at.run()
    next(b for b in at.button if b.label == "Compare the two states").click().run()
    assert at.session_state["two"] is not None
    at.tabs[5].number_input[0].set_value(40).run()  # another frame for state A
    assert at.session_state["two"] is None
    assert not any(m.value.startswith("**Differences**") for m in at.markdown)
    next(b for b in at.button if b.label == "Compare the two states").click().run()
    assert at.session_state["two"] is not None
    at.session_state["cfg"].rois["WE"] = [WE[0] + 4, WE[1], WE[2] - 8, WE[3]]
    at.run()
    assert at.session_state["two"] is None


def test_07_calibration_preview_dropped_when_config_changes(synthetic_video):  # noqa: F811
    at = AppTest.from_file(APP, default_timeout=120)
    at.session_state["cfg"] = _cfg(synthetic_video)
    at.run()
    next(b for b in at.button if b.label == "Fit on the first frames").click().run()
    assert at.session_state["preview_cal"] is not None
    at.session_state["cfg"].offset = not at.session_state["cfg"].offset
    at.run()
    assert at.session_state["preview_cal"] is None


def test_08_frame_rate_does_not_leak_into_a_new_source(synthetic_video):  # noqa: F811
    """#8: a RAW sequence's frame rate stayed in force for an MP4 chosen after it."""
    at = AppTest.from_file(APP, default_timeout=60)
    at.session_state["cfg"] = pipeline.Config(source="C:/somewhere/raw_frames", fps=30.0)
    at.run()
    at.tabs[0].text_input[0].set_value(str(synthetic_video)).run()
    assert not at.exception, at.exception
    assert at.session_state["cfg"].fps is None


def test_dod_map_and_mask_in_the_app(synthetic_video):  # noqa: F811
    at = AppTest.from_file(APP, default_timeout=180)
    at.session_state["cfg"] = _cfg(synthetic_video)
    at.run()
    tab = at.tabs[5]
    tab.number_input[0].set_value(50)
    tab.number_input[1].set_value(110)
    at.run()
    next(b for b in at.button if b.label == "Compute the ΔOD map").click().run()
    assert not at.exception, at.exception
    assert at.session_state["dmap"] is not None
    assert any(b.label.startswith("Download the ΔOD map") for b in at.get("download_button"))
    next(b for b in at.button if b.label == "Use this mask for WE").click().run()
    assert not at.exception, at.exception
    cfg = at.session_state["cfg"]
    assert "WE" in cfg.masks and cfg.mask_bias_control == "geometry"
    run = next(b for b in at.button if b.label == "Run the analysis")
    run.click().run()
    assert not at.exception, at.exception
    assert any("measured through a mask" in i.value for i in at.info)
