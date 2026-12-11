# Use of AI in reflect-lab

reflect-lab was designed by **F. Javier del Campo** (BCMaterials) and written with
**Claude Code**, Anthropic's AI coding assistant (model Claude Opus 5.5), in December 2026.
This note says who did what, how the result was checked, and what that means for you as a
user.

## Who did what

**F. Javier del Campo** conceived the tool and set its scope: a reflectance
spectroelectrochemistry app, built on image-lab, centred on the LEGO luminance checker and
able to take electrochemical records from potential-step and cyclic-voltammetry experiments.
He decided what the app should report and how: the summary of figures of merit with their
uncertainties, CIELAB colour differences, user-defined tiles, the two-state comparison of
oxidised and reduced frames or photos, the per-pixel ΔOD map with a suggested electrode
mask protected from selection bias, the user manual, an independent audit of the code, and
public release. He chose which
of the assistant's proposals to adopt, and directed the work through its results.

**Claude Code** wrote the code, the tests, the README and the manual, and the analysis
scripts used to validate the method. It also proposed several of the technical choices,
each adopted after discussion with the author: least-squares fitting of the transfer curve
on all tiles and channels instead of maximising Pearson's r; the monotone tile-interpolation
curve; check tiles to detect position-dependent camera response; per-frame gains with a
fixed curve; Monte Carlo propagation of uncertainties; parallel frame reading.

**The data and the method are not the assistant's.** The LEGO luminance checker and the
experiments behind it come from Velasco *et al.*, *Electrochimica Acta* 525 (2025) 146062
(https://doi.org/10.1016/j.electacta.2025.146062). The recordings, spectra and integrating-
sphere measurements used for validation were made by the authors of that work and their
colleagues. Tecnalia's original code
(https://github.com/pgalantec/electrochromic_characterization) was read and reviewed during
the work, also by the assistant. No file was copied, but code written with another
implementation in view is derived from it: reflect-lab is based on Tecnalia's code as well
as on the article, and cites both. Parts of reflect-lab come from the author's own earlier
tools (image-lab, echem-lab, raw-image-analysis).

## How the result was checked

- **Automated tests** (208 in version 1.0) check every calculation against inputs of known answer:
  synthetic videos with known reflectance, lamp drift and response times; transfer curves of
  known shape; the published CIEDE2000 test pairs of Sharma, Wu and Dalal (2005); and the app
  itself, driven end to end through Streamlit's test harness.
- **Independent audit.** Before release, the code was audited read-only by a second AI
  system, OpenAI's Codex, which reported 27 defects (units of electrochemical files, frame
  alignment, RAW orientations, averaging before decoding, charge integration, stale results
  in the app, and others). All were fixed, each with a regression test written to fail
  before the fix; where a fix changed a definition, the choice is recorded in
  [`DECISIONS.md`](DECISIONS.md), and the numbers it moved were reported to the author.
- **Validation on real data.** The method was checked against RAW frames of the same
  recording (MotionCam Pro, WO₃ electrode): RAW is linear, so it gives the right answer for
  the encoded video. This is where the limits stated in the manual come from (local tone
  mapping of about 30 %, ΔE inflated by about 50 % in encoded video, an unreliable blue
  channel). These numbers come from one phone and one app; other set-ups will differ.
- **Literature.** Every reference was checked against the author's Zotero library and
  Crossref; none was written from the assistant's memory.
- **Human review.** The author reviewed the results of every validation step and the
  behaviour of the app. The source code has been reviewed through its tests and results,
  not line by line.

## What this means for you

- reflect-lab is research software, released under the Apache License 2.0 **without
  warranty**. It has not been peer-reviewed as software.
- Check its numbers on your own set-up before you rely on them: a RAW recording of the same
  scene, or a check tile next to the electrode, will tell you how far an encoded video can
  be trusted.
- The responsibility for results obtained with it, and for how they are reported, lies with
  whoever uses it. If you publish such results, cite the article above, and describe the
  settings you used (`config.yaml` and `manifest.yaml` in the results zip record them).
- Errors and doubts: please open an issue at https://github.com/fjcamp0/reflect-lab/issues.
