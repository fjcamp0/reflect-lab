# reflect-lab

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25124562.svg)](https://doi.org/10.5281/zenodo.25124562)

Reflectance spectroelectrochemistry from camera video. You film an electrode while a
potentiostat switches it, with a small grey checker (four LEGO tiles) in the frame.
reflect-lab undoes the transfer curve the camera app wrote into the video, turns the
electrode's pixels into reflectance per channel, aligns them with the potentiostat
record, and gives the figures of merit of every potential step: contrast ratio, ΔOD,
t90, t95, first-order τ, charge and colouration efficiency. For cyclic voltammetry it
gives the optical signal and its derivative against potential.

It follows the method of Velasco *et al.* (2025), which introduced the LEGO luminance
checker, with these changes: the curve is fitted by least squares on all tiles and channels
or interpolated through them, the tile references can be measured reflectances, the curve is
fitted once while the gains follow the lamp frame by frame, a check tile measures
position-dependent response, and the optical record is coupled to the potentiostat's.

## The article and the original code

> J. Velasco, P. Galán, R. K. R. Gajjala, E. Fernández, J. Trimaille, J.-Y. Hihn, B. Lakard,
> A. Álvarez-Gila, A. Picón, F. J. del Campo, *Image-based analysis of electrochromic
> materials: Gamma correction with a LEGO luminance checker*, **Electrochimica Acta 525
> (2025) 146062**. https://doi.org/10.1016/j.electacta.2025.146062

The code released with the article, by Tecnalia Research & Innovation, is
[pgalantec/electrochromic_characterization](https://github.com/pgalantec/electrochromic_characterization)
(MIT License). reflect-lab is new code, written with that implementation in view: it is
based on it as well as on the article, and its licence notice is in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
Please cite the article when you use either. `CITATION.cff` holds both references (GitHub's
*Cite this repository* button).

## How to cite

<sub>reflect-lab is based on the method of Velasco *et al.*, *Electrochim. Acta* 525 (2025)
146062 (https://doi.org/10.1016/j.electacta.2025.146062), and on its original code by
Tecnalia, [pgalantec/electrochromic_characterization](https://github.com/pgalantec/electrochromic_characterization).
Please cite the article as well.</sub>

```bibtex
@software{delcampo_reflectlab_2026,
  author    = {del Campo, Francisco Javier},
  title     = {reflect-lab: reflectance spectroelectrochemistry from camera video},
  year      = {2026},
  version   = {1.0.1},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25124563},
  url       = {https://github.com/fjcamp0/reflect-lab},
  license   = {Apache-2.0},
  note      = {Based on Velasco et al., Electrochim. Acta 525 (2025) 146062,
               doi:10.1016/j.electacta.2025.146062}
}
```

The software is archived on Zenodo: https://doi.org/10.5281/zenodo.25124562 (all versions; this DOI always resolves to the latest). Version 1.0.1 is https://doi.org/10.5281/zenodo.25124563.

## Install and run

**Download** the repository (green *Code* button → *Download ZIP*, or a release), unzip it,
and double-click the launcher for your system:

| System  | Launcher         | First run |
|---------|------------------|-----------|
| Windows | `start.bat`      | Asks to install [uv](https://docs.astral.sh/uv/) if missing, then installs Python and the exact dependency versions of `uv.lock` (a few minutes). |
| macOS   | `start.command`  | Same. A launcher from a downloaded zip is blocked the first time: right-click it, choose **Open**, confirm. |
| Linux   | `start.sh`       | Same (`./start.sh` from a terminal, or double-click if your file manager runs scripts). |

Later starts take a few seconds. The app opens in the browser at `http://localhost:8501`
and runs on this computer only; closing the terminal window stops it. From a terminal the
same thing is:

```bash
uv run streamlit run app.py
```

Recordings are opened from their path: they are often several gigabytes and are never
copied. The full user guide is the **Manual** tab of the app (`MANUAL.md`).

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
6. **Two states.** Two frames or two photos (bleached and coloured): reflectance, CR, ΔOD,
   CIELAB and ΔE of each state with uncertainties, and a **per-pixel ΔOD map** that shows
   where and how evenly the electrode colours. From the map the app suggests an electrode
   mask, protected from selection bias (its filled outline, or built on the first cycle and
   used on the later ones), which you can accept or ignore.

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

## Use of AI

reflect-lab was designed by F. Javier del Campo and written with Claude Code (Anthropic).
[`AI_USE.md`](AI_USE.md) says who did what, how the code and the method were checked, and
what that means for users.

## Credits and licence

`reflectlab/images.py` comes from [image-lab](https://github.com/fjcamp0/image-lab); the
potentiostat and PSTrace readers in `reflectlab/vendor` and the CIELAB code come from the
author's echem-lab and raw-image-analysis tools. reflect-lab is based on Tecnalia's
electrochromic_characterization (MIT License); its notice is in
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md). Code under the Apache License 2.0. The logos in `assets/` are trademarks of
their owners and are not covered by the licence; the fonts in `static/fonts` are under
the SIL Open Font License.

## Funding

<p><img src="assets/funding/MICIU_AEI.png" alt="Logos of the Ministerio de Ciencia, Innovación y Universidades and of the Agencia Estatal de Investigación" width="420"><br>
<sub>Grants RED2022-134120-T and PID2020-113154RB-C22 funded by MICIU/AEI/10.13039/501100011033.</sub></p>

<p><img src="assets/funding/MICIU_Cofinanciado_AEI.png" alt="Logos of the Ministerio de Ciencia, Innovación y Universidades, Cofinanciado por la Unión Europea, and of the Agencia Estatal de Investigación" width="420"><br>
<sub>Grant PID2023-148218OB-C21 funded by MICIU/AEI/10.13039/501100011033 and by ERDF/EU.</sub></p>

The work behind reflect-lab and its article was also partially funded by the Basque Government
through the Elkartek project SMARTEYE (KK-2023/00021).
