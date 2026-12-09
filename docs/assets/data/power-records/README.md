# Source records for the metered R19 comparison

The three JSON files are unchanged members of the [original R19 power archive](https://github.com/sophiayuanproj/FaceRecognition/releases/download/research-assets-2026-11-22/Nicla_R19_Mac_Return_Belkin_10_Pairs_Final.zip), SHA-256 `66f9d14dd4b75b87d79d974cd28dc17492c5f3625db6edbc3255911e347e2356`.

| File | Original archive member | SHA-256 |
|---|---|---|
| [campaign-status.json](campaign-status.json) | `resume/campaign/status.json` | `fcbc9e47b4e3afe9a512252ac633c87724e46aa502be3cc8e930614455322ce3` |
| [frozen-acceptance.json](frozen-acceptance.json) | `resume/primary-R19-B01-A08/frozen-acceptance.json` | `c74586fbe0d22408effe514e3e750845dda467b258e3cd0e7e7186ddcba499aa` |
| [maximum-shift-geometry.json](maximum-shift-geometry.json) | `resume/primary-R19-B09-A04/geometry-after.json` | `cc9ad4b5a7eacf3024972fed30d987107dc972c718b57035cd8f344bda1df892` |

The [optical-check table](qualified-optical-checks.csv) gives one row for every included start in the [attempt ledger](../../../../paper/data/final-block-ledger.csv). The two drift values are the maximum over all recorded corner distances for each before/after measurement. The two linkage values come directly from `arms[].functional.linked_preview_fraction` in each qualification record. The last three columns identify the source files within the archive.

The [per-workload energy table](energy-by-workload.csv) lists the ten measured `observed_j` entries for each arm from [the original 40 windows](../../../../paper/data/qualified-arms.csv). Its mean is the arithmetic mean of the ten entries in that row. The [clip interval table](clip-intervals.csv) reads the eight [original manifest intervals](../../../../work/project-research-v5/bench/live-pipeline-20261110/conditions/power/VIDEO_MANIFEST.json). For each interval, subtract the inclusive start from the exclusive end to obtain its frame count or duration.
