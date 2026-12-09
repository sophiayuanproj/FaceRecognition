# P04 · Power-aware face identification on Arduino Nicla Vision

Omri Steinberg-Tatman and Sophia Yuan · UCLA Embedded Systems · Fall 2026

This wearable camera checks for faces when the scene changes. The Nicla runs detection and five-person identification on the board. The local dashboard shows the camera frame, face crop and decision.

[Project website](https://sophiayuanproj.github.io/FaceRecognition/) · [Paper](docs/downloads/P04_Final_Report.pdf) · [Slides](docs/downloads/P04_Final_Presentation.pdf) · [Recorded demo](https://sophiayuanproj.github.io/FaceRecognition/demo.html) · [Team contributions](https://sophiayuanproj.github.io/FaceRecognition/report.html#contributions)

## Quick start

Use Python 3.12 and a USB data cable. The team board is already provisioned. For a factory board or recovery, follow the [camera setup guide](registered_setup/README.md#a-different-or-factory-nicla). Without hardware, [check the saved results](#check-the-results-without-a-board).

```sh
git clone https://github.com/sophiayuanproj/FaceRecognition.git
cd FaceRecognition
```

Run setup once from the repository root, then use the launcher for each session.

**macOS**

```sh
sh SETUP_MAC.command
sh FaceRecognition/bin/nicla-control-center --open-browser
```

**Windows PowerShell** with 64-bit Python 3.12 and the Python Launcher

```powershell
.\FaceRecognition\tools\windows_v5\Setup-NiclaControlCenter.cmd
.\FaceRecognition\tools\windows_v5\Start-NiclaControlCenter.cmd
```

For the Windows FNIRSI meter, use `.\SETUP_WINDOWS.cmd` for setup. [Power bench instructions](work/project-research-v5/bench/live-pipeline-20261110/conditions/power/WINDOWS_VIDEO_POWER_BENCH.md)

Close other serial clients, connect the Nicla and open the localhost URL printed by the launcher. In **Body camera**, select **Connect / claim control**, then **Start processing**. For five-person identification, open **Registered ID**, select **Registered ID**, **Mirrored ID**, or **Adaptive ID**, and click **Start camera**. Stop the camera before switching USB sessions. [Operator guide](FaceRecognition/control_center/README.md)

## Check the results without a board

From the repository root, run `python3 tools/check_final_camera.py` (Windows: `py -3.12 tools\check_final_camera.py`). The standard-library check verifies both model bundles and recounts 790 saved camera exposures. On the primary standard-crop test, the board correctly named 70/100 enrolled portraits and falsely named 4/300 unfamiliar portraits. [Full camera results](evidence/final-camera/RESULTS.md)

In the separate R19 power study, mean USB input power fell from 680.29 mW with fixed checks to 630.75 mW with scene gating, a 7.28% reduction on the same 29-second replay. [Raw meter replay](evidence/README.md)

## Check a result

| Question | Evidence | How to reproduce it |
|---|---|---|
| What did the physical camera see during the power test? | [Watch the 29-second clip](https://raw.githubusercontent.com/sophiayuanproj/FaceRecognition/main/work/project-research-v5/bench/live-pipeline-20261110/conditions/power/power-bodycam-v1.webm) · [Labeled intervals and boxes](work/project-research-v5/bench/live-pipeline-20261110/conditions/power/VIDEO_MANIFEST.json) | [Rebuild the clip from five source photographs](evidence/optical-clip/README.md) |
| How were power and detection delay calculated? | [Raw meter and camera records (ZIP)](https://github.com/sophiayuanproj/FaceRecognition/releases/download/research-assets-2026-11-22/Nicla_R19_Mac_Return_Belkin_10_Pairs_Final.zip) · [Per-episode scoring table](paper/data/qualified-episodes.csv) | [Replay the accepted runs and inspect the exclusions](evidence/power-methods.md) |
| Which faces did the board correctly name? | [Per-presentation board decisions](evidence/final-camera/paired-camera-decisions.csv) · [Standard and mirrored decisions](evidence/final-camera/mirrored-camera-decisions.csv) | [Scoring rules, datasets and reproduction commands](evidence/recognition-methods.md) |
| Where do the outdoor percentages come from? | [outdoor.csv](evidence/outdoor/outdoor.csv) | [Team-reported rates](evidence/outdoor/README.md) |

## Development and reproduction

- [Training](TRAINING.md) and [dataset restoration](DATA.md) cover model fitting, frozen splits and source data.
- [Current camera installation](registered_setup/README.md) covers the five-person model. [R19 deployment](DEPLOYMENT.md) reproduces the earlier metered configuration.
- [Paper and source](paper/README.md) links to the figures, analysis and release archives.

For a new run, record the model, firmware, decision threshold, camera setup and denominator in a fresh output directory. Keep frame captures and board backups in a private directory outside version control.

## Verify the checkout

After setup, run the portable checks for the firmware, host and dashboard. The JavaScript tests require Node.js 18 or newer.

```sh
# macOS
FaceRecognition/.venv-nicla/bin/python -B tools/check_repository.py
```

```powershell
# Windows
.\FaceRecognition\.venv-nicla-windows\Scripts\python.exe -B tools\check_repository.py
```
