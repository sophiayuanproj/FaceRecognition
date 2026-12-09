# Power-aware face identification on the Arduino Nicla Vision

P04 final paper source for UCLA ECE M202A / CS M213A, revised December 5, 2026. It accompanies the final web report. The course has not specified a final-paper page limit or mandatory paper template; its final web report and reproducibility package are due December 11. Check the current course announcement for submission details.

For the evidence behind the submitted paper, see the [power replay and scoring guide](https://github.com/sophiayuanproj/FaceRecognition/blob/main/evidence/power-methods.md) and [recognition methods](https://github.com/sophiayuanproj/FaceRecognition/blob/main/evidence/recognition-methods.md). The [outdoor provenance note](https://github.com/sophiayuanproj/FaceRecognition/blob/main/evidence/outdoor/README.md) records the team’s clarification about the unfamiliar portraits.

## Open in Overleaf

The existing team project is [P04 on Overleaf](https://www.overleaf.com/project/6af8b6e054408ef325e5a19d). Update its source from this package rather than creating another project. Use **main.tex** as the main document and **pdfLaTeX** as the compiler. The document uses standard LaTeX packages including PGFPlots, and embedded host-study PDF figures, and a BibTeX bibliography. Local compilation also works with `latexmk -pdf main.tex` or `tectonic main.tex`.

## Project files

- **main.tex** and **references.bib** contain the manuscript and references.
- **figures/** contains the five embedded result plots and an optional inference-work plot retained with its source data.
- **data/** contains the result tables behind the power, latency and historical training plots. The [final camera records](https://github.com/sophiayuanproj/FaceRecognition/tree/main/evidence/final-camera) contain the newer same-crop recognition and video measurements.
- **analysis/** contains figure-generation code, the numeric/provenance checker, and the scene-gate trigger and workload-order audit. Its readme gives reproduction commands.

[Public code and setup](https://github.com/sophiayuanproj/FaceRecognition) · [Final camera software and models](https://github.com/sophiayuanproj/FaceRecognition/blob/main/evidence/archives.md#final-camera) · [Historical training and raw power evidence](https://github.com/sophiayuanproj/FaceRecognition/blob/main/evidence/archives.md#historical-research-assets) · [Dataset provenance](https://github.com/sophiayuanproj/FaceRecognition/blob/main/DATA.md)

From the repository root, run `python3 tools/check_final_camera.py` to verify the two physical camera profiles and reproduce the standard and mirrored camera outcome tables and the video workloads. The [final training and evaluation guide](https://github.com/sophiayuanproj/FaceRecognition/blob/main/research/final-campaign/README.md) links the source programs and names each dataset's role.

The primary result concerns fixed versus scene-gated scheduling on R19 with a native Haar detector and known-person acceptance disabled. The final application adds a five-person registered portrait recognizer, a mirrored-crop setting and a compact-first option. The host recognition and compression studies are separate. USB-powered capture without an open serial host has been verified. The team also operated the Nicla from a power bank. The manuscript presents the earlier outdoor printed-portrait check, public-gallery computer replay, and final camera-to-screen tests as three separate evaluations.

Reader-facing summaries omit the physical campaign count; complete sample accounting, acceptance decisions, and raw analysis remain in the linked ledger and unchanged data/analysis files. The primary plots are embedded as native PGFPlots in main.tex so the existing Overleaf project needs no binary image upload.
