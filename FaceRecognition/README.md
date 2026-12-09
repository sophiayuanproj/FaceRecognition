# Nicla camera dashboard and runtime

For installation and launch commands, use the [project quick start](../README.md#quick-start). The [operator guide](control_center/README.md) covers the dashboard, offline capture, and Windows meter. Use the [five-person camera guide](../registered_setup/README.md) to provision the final camera and the [R19 guide](../DEPLOYMENT.md) to reproduce the earlier power study.

## Setup options

Run setup from the repository root. On macOS, set `NICLA_PYTHON` to select a Python 3.12 executable or run `sh SETUP_MAC.command --check` to check an existing installation. On Windows, set `NICLA_PYTHON_312` to the full path to 64-bit Python 3.12 if the Python Launcher is unavailable.

For an archived Windows transfer ZIP, verify the packet, extract it into a fresh directory, and check the extracted files against the manifest. Run these commands from the repository root with the actual paths to the ZIP and destination.

```powershell
py -3.12 FaceRecognition/tools/portable_transfer.py verify packet.zip
py -3.12 FaceRecognition/tools/portable_transfer.py extract packet.zip extracted
py -3.12 FaceRecognition/tools/portable_transfer.py verify-extracted packet.zip extracted
```

From the extracted packet, run `FaceRecognition/tools/windows_v5/Setup-NiclaControlCenter.cmd`, then `Start-NiclaControlCenter.cmd` from the same folder. Setup uses bundled wheels when available and otherwise downloads the pinned packages. The doctor checks local files before you connect a board. If multiple boards are attached, identify the correct serial number in Device Manager before opening the port.

Use the [repository checks](../README.md#verify-the-checkout) to verify the installation. The [firmware guide](firmware/README.md) covers the runtime and its probes, and the [host guide](host/README.md) covers the OpenMV recorder.
