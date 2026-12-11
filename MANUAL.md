# reflect-lab manual

## What the app does

reflect-lab measures the **reflectance of an electrode** from a video or from photos, and
from it the figures of merit of an electrochromic material: contrast ratio, change in
optical density, response times, charge and colouration efficiency, and the colour change
in CIELAB.

A camera does not record reflectance. An encoded video or a JPEG carries a transfer curve
("gamma"), white balance, a colour matrix and often local contrast adjustments. To undo the
curve, the frame must contain a **checker**: a few grey tiles of known reflectance (four
LEGO tiles by default). The app fits the curve on the tiles, frame by frame follows changes
of the lamp, and decodes the electrode. RAW frames are already linear and need only a gain
(and an offset for flare) per channel.

With the potentiostat record of the same experiment, the app aligns the two clocks and adds
charge and colouration efficiency to the optical figures.

Everything runs on this computer. Recordings are opened from their path and are never copied.

## What you need

- **A recording**: a video (MP4…), the frames of a RAW video (DNG), or two photos.
- **A checker in the frame**: at least three grey tiles, four or more is better, from white to
  black, lit like the electrode and next to it. Measured reflectances are best; the measured
  2 × 2 LEGO tiles are built in.
- **Optionally, a check tile**: a second copy of one of the tiles placed elsewhere, ideally next
  to the electrode. It measures whether the camera responds differently at different places.
- **Optionally, the electrochemical file** of the same experiment.

## Valid formats

| Kind | Formats | Notes |
|---|---|---|
| Encoded video | `.mp4`, `.mov`, `.avi`, `.mkv`, `.m4v` | Decoded by the FFmpeg inside OpenCV: H.264, H.265/HEVC, VP9, MJPEG and most others. Time = frame index ÷ frame rate written in the file (the time stamps of some phone videos repeat and skip, so they are not used). |
| RAW video | a **folder** or a **.zip** of `.dng` frames | As MotionCam Pro writes them. Frames named `frame-NNNNNN.dng` are timed by their number; other names are taken in name order. The frame rate is typed in tab 1 (DNG files carry no time). |
| Photo, encoded | `.jpg`, `.jpeg`, `.png`, `.tif`, `.tiff`, `.bmp` | RGB, 8-bit; TIFF also 16-bit. Not accepted: greyscale or palette images, 16-bit PNG (save as 16-bit TIFF). The EXIF orientation is applied. |
| Photo, RAW | `.dng`, `.cr2`, `.cr3`, `.nef`, `.arw`, `.orf`, `.raf`, `.rw2`, `.pef`, `.srw`, `.x3f`, `.arq` | Read as linear sensor data from the Bayer mosaic. |
| Electrochemistry | PalmSens `.pssession`; SPELEC / DropView `.csv`; any text export (`.txt`, `.csv`, `.dat`) | Text exports need named columns: *time*, *potential* or *E*, *current* or *I*. Units declared in the header win (`Time (ms)`, `E/mV`, `Current/µA`…) and are converted to s, V and A; an unrecognised unit is rejected. A missing unit is assumed (s, V, and the current unit of tab 4), and the app says so. DropView writes none, so give the current unit in tab 4 (µA by default). A `.pssession` with several scans is read with all of them joined on one clock unless you choose some. |

A single photo can be the source in tab 1: the regions are drawn on it and it is compared
with a second photo in tab 6.

## Workflow

### 1 · Source
The full path of the recording, video, DNG folder or zip, or photo. For a RAW sequence give
its frame rate. *Use one frame in* keeps one frame in N; reading uses all processor cores, so
this mainly shortens the tables.

### 2 · Regions
Drag a rectangle on the image for each tile and for the electrode. The names offered for the
tiles come from tab 3. Draw well inside each tile, away from edges, bubbles and reflections.
Several electrode regions are allowed (*＋ new electrode region*). *＋ check tile* draws a
second copy of a tile; it shows in light blue. The table below the image holds the exact
coordinates (pixels of the full-resolution frame); edit them, or tick *delete*.

### 3 · Checker
- **Reference values.** The measured 2 × 2 LEGO tiles (integrating sphere, 2025), the
  colour-guide values used in the 2025 paper, or **My own tiles**: an editable table where
  each tile gets a name, a reflectance Y (0–1) and, optionally, R, G and B. Rows can be added
  and deleted; the LEGO values are preloaded.
- **Transfer curve** (encoded video and photos only):
  - *Tile interpolation* (default): a smooth monotone curve through every tile, with no
    equation assumed. Best contrast ratios in the validation against RAW. Its error is the
    leave-one-out error: each tile predicted from the others.
  - *Power law / sRGB shape / Rec. 709 shape, γ fitted*: a gamma family, least squares on all
    tiles and channels.
  - *sRGB, Rec. 709, BT.1886, linear*: fixed standards, only gains fitted.
  - *Automatic*: all families and standards, the best by AICc.
- **Offset**: absorbs flare and the gloss of the tiles. Recommended.
- **Refit the gains on every frame**: follows lamp drift with the curve fixed.
- **Fit on the first frames** shows the fit, the residuals or leave-one-out errors, the γ
  profile and the check tiles before the whole recording is read.

### 4 · Electrochemistry
Load the file of the same experiment. Give the current unit if the file does not (tick
*Use this current unit even if the file states another* only to overrule a wrong header),
the electrode area (for charge density and colouration efficiency) and, for a CV exported
without time, the scan rate. The technique comes from the file's metadata when it has
any, otherwise from the shape of the potential: held between a few jumps is a potential-step
record (CA), swept at a steady rate is a CV. The potential range alone does not decide it.
If neither applies, choose CA or CV yourself. For a PalmSens session, choose the
measurement and its scans; PSTrace restarts the time at each scan, and the scans chosen
are joined on one clock. Potential steps are found in the potential when the file has it,
otherwise in the current: the onset of a spike or an abrupt reversal of its sign.

### 5 · Analysis
*Run the analysis* reads every frame, fits, decodes and computes. Then:
- **Clock alignment** between video and potentiostat: automatic (matching the potential
  steps in both records) or by hand (t_potentiostat = t_video + offset).
- **Traces** of reflectance per channel, and the current.
- For a **CV**: current and d(ΔOD)/dt against potential.
- For **potential steps**: every step in a table, the colour of each step, and at the end the
  **summary of the figures of merit** with their uncertainties.
- **Download results**: a zip with everything (see *Outputs*).

### 6 · Two states
Compares two states, for example oxidised (A, bleached) and reduced (B, coloured):
- **Two frames of the recording**, each averaged with ± n neighbouring frames, or
- **Two photos**, with the regions of tab 2 applied to both (frame them the same way).

Gives the reflectance of each state (R, G, B, Y, L\*, a\*, b\*) and the differences: CR per
channel and in Y, CR by WCAG (in Y, lighter over darker), ΔOD, ΔL\*, Δa\*, Δb\*, ΔE\*ab and ΔE00, each with its
uncertainty and 95 % interval. Each state is calibrated on its own tiles, with the decoding
its own source needs (a RAW photo linear, a JPEG or a video frame through the curve), so two
photos at different exposures, or a RAW and a JPEG, remain comparable. If one state's tiles
cannot be fitted, both share one curve with a gain per sample, and the app says so. An
electrode darker than the darkest tile or brighter than the brightest in either state is
flagged: its reflectance there is extrapolated, and less certain. In a photo the sub-blocks
are weighted by their area, and `n_samples` is their effective number.

**Per-pixel ΔOD map.** Below the comparison, *Compute the ΔOD map* gives ΔOD = log₁₀(R_A / R_B)
at every pixel, per channel and in Y, with the same two states and averaging. Each pixel is
decoded with its own state's curve and gains before frames or pixels are averaged: RAW at half
resolution (one value per Bayer cell), video and photos decoded and then binned 2 × 2. The map
shows where and how evenly the electrode colours: edges, rings, spots that do not switch. Its
colours are centred on ΔOD = 0 (white: no change). *Download the ΔOD map* gives a PNG per
channel, the maps as `.npy` and `.tif` (float32, channels R, G, B, Y) and a README with the
frames used.

**Suggested electrode mask.** From the map the app suggests a mask for the electrode: an Otsu
threshold inside the electrode's rectangle grown by a margin you choose (grow it until the whole
electrode fits), the largest connected region, a light opening and closing. It is only a
suggestion, drawn as an outline on the map: *Use this mask* makes the electrode be measured
through it (in tab 5 and here), *Back to the rectangle* undoes it. A mask built from the
response and then used to measure that response favours the pixels whose noise went the right
way, and inflates CR and speeds. Choose how to avoid it:

- **geometry** (default): the outline of the suggestion, closed by three map pixels and filled,
  so every pixel inside the electrode counts, whatever it did. In a synthetic test where a third
  of the electrode's spots did not switch, pixel-wise selection reported CR 21 % too high, the
  cleaned suggestion 13 %, the geometry mask 0.9 %.
- **first cycle**: make the map from two frames of the first cycle; the analysis then measures
  only the steps from the time you give on.
- **none**: the suggestion as it is. Biased; for comparison only.

Tab 5 says which electrodes are measured through a mask and how.

## Figures of merit

| Quantity | Definition |
|---|---|
| CR | R_bleached / R_coloured (eq. 1 of Velasco et al. 2025) |
| CR (WCAG, eq. 3) | (Y_light + 0.05) / (Y_dark + 0.05), luminance only, lighter over darker, so ≥ 1 |
| CR offset | (R_bleached + 0.05) / (R_coloured + 0.05) per channel (R, G, B, Y): the same arithmetic, directional, and not WCAG contrast |
| ΔOD | log₁₀(R_bleached / R_coloured) |
| t90, t95 | time after the potential step at which 90 % or 95 % of the optical change has happened |
| τ | time constant of a first-order fit, R(t) = R∞ + (R₀ − R∞) e^(−(t − t_s)/τ), with τ > 0. Not given (empty, `tau_note` says why) when the change is not five times the sample-to-sample noise, the fit fails, or τ is longer than the step; t50–t95 are not given for such a change either. Empty values are left out of the summary. |
| Q | ∫ I dt over the step, to its exact ends. A switch is a jump of the current: the current at a switch is that of the first sample after it (held back to the switch), and at the next switch that of the last sample before it. Empty, with `Q_note`, if the current record does not reach within two sampling intervals of both ends or has a gap of more than five. |
| η | ΔOD95 / (Q95/A), for colouring and bleaching steps: ΔOD95 = log₁₀(R_bleached / R_coloured) between the reflectance at the switch and the reflectance reached at t95, Q95 the charge passed up to t95 (eq. 2 of Velasco et al. 2025, η = ΔA/Q, with the charge of a 95 % change). In reflection the light crosses the film twice: not directly comparable with η in transmission. |
| L\*a\*b\*, ΔE\*ab, ΔE00 | CIELAB of the reflectances taken as linear sRGB under D65; CIE76 and CIEDE2000 differences |

**Uncertainties.** In the analysis: mean ± SD over the repeated steps, and the 95 % confidence
interval of the mean by Student's t, shown from three steps on. In two states: the scatter of
each state's samples propagated by Monte Carlo, drawing whole R, G, B vectors with their
covariance, so correlated (achromatic) fluctuations stay correlated. Neither includes the calibration error, which
shifts all values alike.

## The check tile

A check tile repeats one of the tiles elsewhere, ideally next to the electrode and in the same
surroundings. Decoded with the curve fitted on the checker, it should give back its own
reference. If it is off by more than 3 %, the camera's response depends on position, through
local tone mapping (phone apps brighten regions with dark surroundings) or uneven light.
Absolute reflectances and CIELAB are then uncertain by about that much. Contrast ratios and
response times are far less affected, because the bias multiplies both states alike.

## The configuration file (YAML)

*Save configuration* (sidebar) writes everything chosen in the tabs; *Load a configuration*
restores it. Only the fields that differ from the defaults are needed when writing one by
hand. An example, for a MotionCam MP4 with a strip of printed greys as tiles:

```yaml
schema: 1
source: C:\data\WO3\019-test_27mm-240527_120231.mp4   # video, DNG folder or zip, or photo
fps: null              # RAW sequences: frames per second (default 30); videos: override
stride: 1              # keep one frame in N
rois:                  # name: [x, y, width, height], pixels of the full-resolution frame
  white_square: [340, 1495, 55, 55]
  halftone_2: [420, 1458, 60, 16]
  halftone_4: [590, 1458, 60, 16]
  black_square: [425, 1495, 55, 55]
  check:halftone_2: [490, 1140, 100, 18]   # check tile: "check:" + the tile it repeats
  WE: [485, 929, 130, 130]                 # any other name is an electrode region
patches: [white_square, halftone_2, halftone_4, black_square]   # tiles used for the fit
electrodes: [WE]
reference_set: LEGO 2×2, measured (sphere, 2025)   # or: LEGO, Bartneck colour guide (paper's Table 1)
custom_Y: null         # older files: Y values overriding the set, in tile order
tiles:                 # your own tiles (override reference_set); R, G, B optional
- {name: white_square, Y: 1.0, R: 1.0, G: 1.0, B: 1.0}
- {name: halftone_2, Y: 0.4805, R: 0.4696, G: 0.482, B: 0.485}
- {name: halftone_4, Y: 0.0829, R: 0.0845, G: 0.0823, B: 0.0844}
- {name: black_square, Y: 0.0551, R: 0.0535, G: 0.0551, B: 0.0606}
per_channel_refs: true # use R, G, B references when the tiles have them
model: interpolation   # interpolation | auto | power | srgb-type | rec709-type | srgb | rec709 | bt1886 | linear
offset: true           # fit an offset (flare, gloss)
gains_per_frame: true  # refit the gains on every frame (lamp drift)
calib_frames: 15       # frames averaged to fit the curve
echem_path: null       # electrochemical file (or load it in tab 4)
current_unit: µA       # A | mA | µA | nA, when the file does not say
current_unit_force: false  # true: use current_unit even if the file states another
technique: auto        # auto | CA | CV
pssession_measurement: 0   # PSTrace session: which measurement
pssession_scans: null  # and which scans, e.g. [2, 3]; null = all, joined
area_cm2: 0.126        # electrode area, for charge density and η
scan_rate_V_s: null    # CVs exported without a time column
clock: auto            # auto | manual
clock_offset_s: 0.0    # t_potentiostat = t_video + offset (manual)
masks: {}              # electrodes measured through a mask: name → {bbox, rle, how}
mask_bias_control: geometry   # geometry | first cycle | none
first_cycle_end_s: null       # first cycle: steps before this time are left out
```

Region names are free, except that tile regions must match the tile names of the reference
set or of `tiles`, and check tiles start with `check:`. Paths may be written with `\` or `/`.

## Outputs

The results zip holds:

| File | Contents |
|---|---|
| `reflectance.csv` | per frame: reflectance per channel (`WE_RR`, `WE_RG`, `WE_RB`), Y, recorded values (`WE_encR`…), saturated fraction |
| `frame_stats.csv` | per frame: mean recorded value of every region |
| `steps.csv`, `summary.csv`, `colour_change.csv` | figures of merit per step, their summary with uncertainties, CIELAB per step |
| `cv.csv` | for a CV: optical channels, E, I and d(ΔOD)/dt at the frame times |
| `check_tiles.csv` | decoded value and deviation of each check tile |
| `traces.png`, `calibration.png`, `gamma_profile.png`, `cv.png` | figures |
| `config.yaml` | the configuration, to repeat the run |
| `manifest.yaml` | inputs fingerprinted (SHA-256; first and last 8 MiB for large videos), curve and parameters used, check-tile deviations, clock offset |

The two-state zip holds `states.csv`, `differences.csv`, `samples.csv`, one calibration figure
per state, `config.yaml` (the configuration the comparison was computed with) and
`manifest.yaml`, which records both states in full: frame and averaging window, or photo path,
each with its file fingerprint, and the Monte Carlo draws and seed.

## Good practice and limits

- **Prefer RAW.** In a MotionCam Pro recording analysed in both forms, the MP4 read the
  electrode about 30 % brighter than its checker predicted (local tone mapping), gave
  ΔE\*ab 51 % higher than the RAW, and its blue channel showed a transient the sensor never
  saw (the colour matrix mixes the channels). Contrast ratios in G and Y and the response
  times were right.
- **Lock the camera**: exposure, white balance, focus and ISO fixed. Turn off HDR, scene
  modes, "AI" enhancement and any beauty or detail filter.
- **Light** the electrode and the tiles the same way, avoid reflections on the electrode and on
  the tiles (their gloss matters most for the black one), and shield from room light.
- **Do not saturate**: the app reports the fraction of saturated pixels in each region;
  saturated frames under-report the reflectance.
- **Tiles** should span the reflectance range of the electrode; values darker than the black
  tile or brighter than the white one are extrapolated.
- A **check tile** next to the electrode costs nothing and measures how far the absolute values
  can be trusted.

## Credits and how to cite

The LEGO luminance checker was introduced in:

J. Velasco, P. Galán, R. K. R. Gajjala, E. Fernández, J. Trimaille, J.-Y. Hihn, B. Lakard,
A. Álvarez-Gila, A. Picón, F. J. del Campo, *Image-based analysis of electrochromic materials:
Gamma correction with a LEGO luminance checker*, Electrochimica Acta 525 (2025) 146062,
https://doi.org/10.1016/j.electacta.2025.146062

Its original code, by Tecnalia Research & Innovation, is
https://github.com/pgalantec/electrochromic_characterization (MIT License). reflect-lab is
based on both, written anew with that code in view (its licence notice is in
`THIRD_PARTY_NOTICES.md`), and extends the method: least-squares and interpolated curves, measured tile
references, per-frame gains, check tiles, coupling to electrochemistry, two-state comparison.
Please cite the article when you use it.

Image reading comes from image-lab and raw-image-analysis, the potentiostat readers from
echem-lab; CIEDE2000 follows Sharma, Wu and Dalal, Color Res. Appl. 30 (2005) 21. Code under
the Apache License 2.0; logos are trademarks of their owners.
