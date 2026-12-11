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
