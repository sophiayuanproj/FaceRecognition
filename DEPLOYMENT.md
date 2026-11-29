# Nicla device setup and identification

For a working board, start the dashboard and verify the current release. Use [bench/RELEASE_HASHES.json](bench/RELEASE_HASHES.json) and the [install receipt](bench/INSTALL_RECEIPT.json). The R19 firmware fingerprint begins `438ec766` and the config fingerprint begins `ad664dec`. They identify the board software used for the paired power comparison. A different board may have an earlier release installed.

The repository includes the verified staged release, boot files, model assets, MicroPython sources and compiled modules. The measured board installation reused model assets under `/flash/releases/haar-box-r3-20261110`. A separate board may lack that directory. A self-contained deployment uses the included model files and creates its own model paths, so its resulting config and firmware fingerprints can differ from the measured board. Record the new receipt and do a USB smoke test before using it for the demo.

Run `sh SETUP_MAC.command` on Mac or `SETUP_WINDOWS.cmd` on Windows from the repository root. Both install `mpremote==1.29.0` in the app's local environment. Windows setup uses online installation when the optional wheel folder is absent. The deploy tool also discovers the Windows environment without activation.

For a needed install or recovery, use a compatible OpenMV Nicla with a readable `/flash/main.py`. Stop and close the dashboard and any serial clients. Discover the current device port with `python -m serial.tools.list_ports` using the environment's Python. On Mac that executable is `FaceRecognition/.venv-nicla/bin/python`. On Windows it is `FaceRecognition\.venv-nicla-windows\Scripts\python.exe`. Use the same executable to run `FaceRecognition/tools/deploy_nicla_runtime.py --help` and the installation command.

For a self-contained installation with known-person identification enabled, run the command for your operating system from the repository root. Replace `ACTUAL_PORT` with the current Nicla port, such as `/dev/cu.usbmodem…` on macOS or `COM3` on Windows.

**macOS**

```sh
FaceRecognition/.venv-nicla/bin/python FaceRecognition/tools/deploy_nicla_runtime.py \
  --port ACTUAL_PORT --detector-backend gray_haar_box --haar-distance-roi \
  --haar-local-contrast --haar-walking-zoom --haar-responsive --haar-close-face \
  --haar-fast-live --compact --enable-battery-sightings --keep-watchdog-fed
```

**Windows PowerShell**

```powershell
.\FaceRecognition\.venv-nicla-windows\Scripts\python.exe .\FaceRecognition\tools\deploy_nicla_runtime.py --port ACTUAL_PORT --detector-backend gray_haar_box --haar-distance-roi --haar-local-contrast --haar-walking-zoom --haar-responsive --haar-close-face --haar-fast-live --compact --enable-battery-sightings --keep-watchdog-fed
```

The deployer gives this configuration its own release ID, verifies the model files and configuration by hash, and preserves rollback. The install receipt should report `known_acceptance_enabled: true`. Avoid Finder or Explorer copies to the board's flash.

After activation, reconnect to the dashboard. Use an enrolled sample with a verified source ID and a separate non-enrolled face. Confirm that the board reports the decision and its linked image. Enable photo saving, verify the saved label source, and clear the view between encounters. Record actual outcomes before treating a specimen as a dependable live demo.

For reproducing the measured R19 benchmark, set `--disable-known-identity-acceptance` and follow the camera, workload and policy settings in [the power reproduction guide](evidence/README.md). The original R19 deployment and bench hashes remain in [bench/RELEASE_HASHES.json](bench/RELEASE_HASHES.json).
