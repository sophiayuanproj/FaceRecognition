# R19 power and capture results · November 12, 2026

The R19 bench compared fixed and scene-gated processing on a Nicla Vision. The board ran the small identity model with known-person acceptance disabled.

## Power and detection

| Workload | Mean input power | Face episodes matched | Median episode start to first match |
| --- | ---: | ---: | ---: |
| Capture only | 608.72 mW | — | — |
| Detector only | 670.17 mW | — | — |
| Fixed small-model pipeline | 680.29 mW | 30/40 | 0.65 s |
| Scene-gated small-model pipeline | 630.75 mW | 30/40 | 1.38 s |

Across ten independently power-cycled starts with seeds 62001–62007, 62009, 62010, and 62012, scene gating saved **49.54 mW (7.28%)** on the same 29-second workload. The paired 95% t interval was **46.97–52.12 mW saved**, and all ten differences favored scene gating. Both modes use the same configured capture interval and small model. Scene gating skips detector and downstream work while the scene is quiet and periodically checks again. Detector calls fell from 498 to 160, identity runs from 158 to 56, and quiet detections from four to one. Both modes matched the same three face segments in every block and missed the far-outdoor segment in every block. All 214 identity inferences completed, with acceptance of known people disabled. The latency median covers matched episodes only.

The ten starts used distinct board boot IDs and meter runs. Fixed inference ran first in five accepted blocks. The raw replay reproduced all 40 windows within `4.0e-9 W` of the saved power estimates. The ledger accounts for 28 rejected attempts, including geometry, serial, and out-of-range meter readings. Powered USB resets are separate diagnostics. The interval describes repeatability on this setup with one meter, one board, and one repeated clip. There was no independent meter calibration or battery runtime measurement. Multiplying the mean power difference by a fixed 29-second window gives a normalized saving of about 1.44 J.

The [paired-power plot](r19-paired-power.svg), [paired points](r19-paired-power.csv), and [independent raw replay](RAW_POWER_REPLAY.json) report the recorded comparisons. The [power reproduction guide](../../../evidence/power-methods.md) links to the frozen criteria, accepted and excluded attempts, raw meter packets, and replay code.

## Capture and recognition checks

The [R19 capture test](SIGHTINGS_QA_R19.md) saved ten separated screen-portrait encounters with matching boot IDs, frame IDs and JPEG hashes. A 40-second hold and eleven blank intervals produced no extra photos. The separate [model](../../project-finish-v4/handoffs/D/RESULT.md) and [compression](../../project-finish-v4/handoffs/E/RESULT.md) reports give the desktop recognition results and their limits.
