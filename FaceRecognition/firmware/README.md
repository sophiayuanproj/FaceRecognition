# Nicla firmware

The application targets Arduino Nicla Vision with OpenMV 5.0.1. It captures frames, finds face regions with Haar, crops the face, executes the compact INT8 identity model, and emits frame-linked decisions and timing. New Haar deployments enable known-person matches. The measured R19 profile suppressed known-person accepts. Saved encounters support manual organization in the local dashboard.

For the final five-person application, use the [camera setup guide](../../registered_setup/README.md). The [R19 deployment guide](../../DEPLOYMENT.md) covers this runtime and the measured release. It specifies the Haar, compact-runtime, and offline-capture options. The base `runtime_config.json` retains the earlier FOMO defaults. The deploy tool specializes them for the selected profile. Measured-release files and fingerprints are under [bench](../../bench/).

| File | Role |
| --- | --- |
| `main.py` | Camera and inference loop, model selection, policy execution and control commands |
| `boot.py` | Versioned release loader installed as the board's startup program |
| `runtime_config.json` | Base camera, detector, identity and policy contracts |
| `identity_contracts.py` | Crop geometry, input/output contracts, calibration and acceptance guards |
| `runtime_support.py` | Runtime resource and model-loading support |
| `telemetry.py` | Bounded frame-linked telemetry and payload transport |
| `offline_sightings.py` | Bounded on-board encounter photo storage |
| `battery_usb_boot.py` | Persistent USB startup hook for offline capture |
| `mpy/` | Precompiled runtime and source/hash manifest for the pinned MicroPython ABI |

Keep the source, compiled modules, models, configuration and manifests together when updating firmware. The deployer verifies the local inputs and the installed bytes before activating a versioned release. A changed model needs matching tensor and calibration contracts.

## Compact releases and the optional battery USB hook

`tools/deploy_nicla_runtime.py --compact` leaves the recovery source copies on
the host and installs verified `.mpy` modules, the release loader and the two
manifests. It checks local source and bytecode hashes, the target ABI and FAT
allocation before activating. Keep the deployment receipt and its startup
and pointer backups. The previous release and any shared model root stay on
the board. A compact release requires the newer loader in `/flash/main.py`.

For a battery build, add `--include-offline-sightings` when invoking
`tools/build_nicla_mpy.py` and `--enable-battery-sightings` when invoking the
deployer. That opt-in reserves flash for 24 JPEG records, including FAT
allocation and headers, and installs the separately tracked
`firmware/battery_usb_boot.py` as `/flash/boot.py`. The hook requests CDC-only
USB with ID `2341:045F`, so a host cannot mount flash in that mode while the
runtime writes offline photos.
Connect the dashboard by serial to retrieve photos. Verify the target's
actual USB mode and serial discovery after reboot before arming offline
recording.

The deployment receipt records whether `/flash/boot.py` existed and its
SHA-256. The deployer preserves an existing comment-only file in the local
backup directory and under the reported `original_board_backup` path. A
custom executable boot script stops battery installation. The deployer uses
pyserial to follow the same Nicla USB serial number when the composite port
disappears. It verifies the new port's hook, backup and CDC-only mode before
activating the release. The receipt records the starting port and `port_used`
for the dashboard connection. Ambiguous or unverifiable USB readback leaves
the previous release pointer active and preserves the release and backups.

To undo the USB
hook, disarm offline recording and close the dashboard connection. Read back
`/flash/boot.py` over the explicit serial port and verify that it matches the
receipt's `battery_usb_boot.sha256`. Rename the hook to an unused backup name.
If the receipt records an original file, restore that exact backup as
`/flash/boot.py` and verify its SHA-256 before resetting. If the original was
absent, leave `/flash/boot.py` absent. This operation changes USB mode only.
Use the previous release pointer and loader backups for a firmware rollback.

## Primary references

- [Nicla Vision OpenMV reference](https://docs.openmv.io/v5.0.1/openmvcam/quickref/arduino-nicla-vision.html)
- [OpenMV 5.0.1 reset and boot sequence](https://docs.openmv.io/v5.0.1/reference/reset_boot.html)
- [OpenMV 5.0.1 MicroPython remote control](https://docs.openmv.io/v5.0.1/reference/mpremote.html)
- [Pinned camera API implementation](https://github.com/openmv/openmv/blob/v5.0.1/modules/py_csi_ng.c)
- [Pinned IMU API and configuration](https://github.com/openmv/openmv/blob/v5.0.1/modules/py_imu.c)
- [Official stock FOMO example](https://github.com/openmv/openmv/blob/v5.0.1/scripts/examples/03-Machine-Learning/00-TensorFlow/tf_object_detection.py)
- [Nicla ROMFS contents](https://github.com/openmv/openmv/blob/v5.0.1/boards/ARDUINO_NICLA_VISION/romfs_config.json)
- [Pinned Nicla memory configuration](https://github.com/openmv/openmv/blob/v5.0.1/boards/ARDUINO_NICLA_VISION/board_config.h)
- [Official Python host tool](https://github.com/openmv/openmv-python)

## October diagnostic probes

Run `bin/nicla help` from the inner `FaceRecognition/` directory for the historical commands. Close any other serial client and select the board's actual port. A raw probe interrupts the active device program. The continuous probes accept a positive `MAX_FRAMES` in the script to bound the run.

| Command | Output |
| --- | --- |
| `bin/nicla info PORT` | Board identity, GC and optional UMA statistics, clocks and ROMFS assets. The pinned image has one 4 MiB ROMFS partition. |
| `bin/nicla camera PORT` | QVGA grayscale brightness, capture time and IMU readings. Acceleration is in mg and rotation in millidegrees per second. The IMU sample follows capture. |
| `bin/nicla detect PORT` | Stock RGB FOMO face centers from a 240 × 240 window. Each event includes the full count and up to eight detections. |
| `bin/nicla embedding-smoke PORT` | Model load, crop and inference timing plus arena and Python heap measurements over 100 forced center crops. |
| `bin/nicla edge-probe PORT` and `bin/nicla compression-matrix PORT` | Short-lived flash probes followed by cleanup and reset. See the [compression and edge-case results](../../work/model-training/reports/compression-edge-case-report-20261022.md). |

Probe records use JSON with `schema_version: 1`. Counters can wrap. Durations ending in `_us` use microseconds and include preprocessing and FOMO postprocessing where applicable. The starter classifier reports milliseconds and includes model-loading overhead in its default sequential mode. `snapshot(time=2000)` discards settling frames. The snapshot and inference run sequentially with one framebuffer.

For memory analysis, `model.ram` measures the tensor arena and GC reports total free space. The stock firmware has 369 KiB of GC regions, a largest initial region of 276 KiB and a separate 476 KiB UMA pool. Camera buffers reserve two bytes per pixel even for grayscale frames. Reducing the sampling cadence drops frames in the GC2145 driver. The [power study](../../evidence/power-methods.md) measured board input power separately.

### Prototype recognition and enrollment

The [starter classifier](recognize.py) expects two Edge Impulse INT8 OpenMV exports with grayscale 96 × 96 inputs. The proposed detector was a MobileNetV2 FOMO model (width 0.1) trained on boxed faces. The MobileNetV1 classifier design (width 0.1) used four identity labels and an other class on cropped faces. Its [configuration](recognition_config.py) gives the ROM model names and crop rules. After installing compatible exports, `bin/nicla upload-config PORT` copies the settings and `bin/nicla recognize PORT` runs the script.

The later [embedding prototype](recognize_embedding.py) uses stock FOMO and `/flash/identity_embedding_int8.tflite`. Copy the model and its validation calibration to flash, then use `bin/nicla upload-embedding-config PORT`. To enroll one consenting person, run `bin/nicla enroll PORT PSEUDONYM --samples 5 --attempts 30`. The prototype saves an averaged, normalized 64-value vector. Replacing an existing ID requires `--replace`. Run `bin/nicla recognize-embedding PORT` to compare one valid, unclipped crop against the enrolled templates. An empty gallery returns `no_enrollment`. The threshold was calibrated on validation pairs and has limited support for live camera decisions.

The prototype's standalone LED shows green for a match, red for unknown, amber for uncertainty or multiple faces, and blue for no face or enrollment. Its `deploy-standalone` and `restore-startup` commands use the October startup layout and `/flash/main.py.stock`. R19 recovery uses the versioned release pointer and deployment receipt. The separate [controlled adapter](recognize_controlled.py) also requires `policy_config.json` and matching models, templates and calibration.

For board/host parity, [board_eval_embeddings.py](board_eval_embeddings.py) reads pseudonymous 96 × 96 PGM crops staged in `/flash/board_eval/`. Delete the crops and manifest after the comparison. The result describes numerical agreement on those samples.
