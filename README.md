# reflect-lab

Reflectance spectroelectrochemistry from camera video. You film an electrode while a
potentiostat switches it, with a small grey checker (four LEGO tiles) in the frame.
reflect-lab undoes the transfer curve the camera app wrote into the video, turns the
electrode's pixels into reflectance per channel, aligns them with the potentiostat
record, and gives the figures of merit of every potential step: contrast ratio, ΔOD,
t90, t95, first-order τ, charge and colouration efficiency. For cyclic voltammetry it
gives the optical signal and its derivative against potential.

It follows the method of Velasco et al., *Electrochim. Acta* (2025), which introduced the
LEGO luminance checker, with three changes: the curve is fitted by least squares on all
tiles and channels (not by Pearson r), the tile references can be measured reflectances
instead of colour-guide codes, and the curve is fitted once while the gains follow the
lamp frame by frame.

## Install and run

You need [uv](https://docs.astral.sh/uv/). Double-click the launcher for your system
(`start.bat`, `start.command`, `start.sh`), or from a terminal:

```bash
uv run streamlit run app.py
```

The app opens in the browser and runs on this computer only. Recordings are opened from
their path: they are often several gigabytes and are never copied.

## Workflow

1. **Source.** The path of an encoded video (MP4, MOV) or of a RAW video's frames (a
   folder or zip of DNG files, as MotionCam Pro writes them).
2. **Regions.** Drag a rectangle on each checker tile (white, medium stone grey, dark
   stone grey, black) and on the electrode. Several electrode regions are allowed.
3. **Checker.** Reference values (measured 2 × 2 tiles, or the colour-guide values of the
   paper), transfer curve (automatic choice by AICc, a fitted family, or a fixed
   standard), offset for flare and gloss. *Fit on the first frames* shows the fit, its
   residuals and the γ profile before the whole video is read.
4. **Electrochemistry** (optional). PalmSens `.pssession`, SPELEC/DropView CSV, or the text
   export of any potentiostat. Current unit, electrode area, and the scan rate for CVs
   exported without a time column.
5. **Analysis.** Reads every frame, fits, aligns the two clocks on the potential steps (or
   by hand), and shows the traces and the figures of merit. *Download results* gives a zip
   with the CSV tables, the figures, `config.yaml` and `manifest.yaml` (inputs fingerprinted,
   model and parameters used).

*Save configuration* in the sidebar keeps the regions and choices for the next recording
made with the same set-up.

## Things the app cannot undo

Encoded video also carries white balance and a colour matrix that mixes the camera's
channels. In a MotionCam Pro HEVC video of a WO₃ electrode, the blue channel rose for a
second when the electrode started to colour, a transient that the RAW frames of the same
recording do not show. Prefer RAW; treat channel-by-channel kinetics from encoded video
with caution. In RAW, the app only fits a gain and an offset per channel.

## Scripts

`reflectlab.pipeline` runs the same analysis without the interface:

```python
from reflectlab import pipeline

cfg = pipeline.Config.from_yaml(open("reflectlab_config.yaml").read())
stats = pipeline.extract_stats(cfg)
cal = pipeline.calibrate(stats, cfg)
refl = pipeline.reflectance(stats, cal, cfg)
```

## Tests

```bash
uv sync --extra test
uv run pytest -q
```

## Credits and licence

`reflectlab/images.py` comes from image-lab, which derives from raw-image-analysis
(doctor-mirabilis); the potentiostat and PSTrace readers in `reflectlab/vendor` come from
echem-lab. Code under the Apache License 2.0. The logos in `assets/` are trademarks of
their owners and are not covered by the licence; the fonts in `static/fonts` are under
the SIL Open Font License.
