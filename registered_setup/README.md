# Nicla Vision registered camera

Open the local dashboard and choose **Registered ID**, select an identity mode, and click **Start camera**. Choose **Mirrored ID** for the single-pass mirrored crop, or **Registered ID** for its original orientation. Both use the larger five-person recognizer on every usable crop. Choose **Adaptive ID** to use the compact recognizer first and review borderline scores with the registered model. The result panel identifies the path actually taken. The camera captures a 240 × 240 grayscale image. Haar detection, the 96 × 96 face crop, the 18-part INT8 encoder and the gallery decision all run on the Nicla. The laptop displays the verified sensor frame, crop, predicted name and timing. No raw photos or video are included in this package.

Use the main **Body camera** view for the faster compact model, battery operation, sightings, and the ordinary policy controls. The Registered ID tab uses a separate USB session. **Stop camera** or leave the tab to return the board to its regular startup program. A 30-second operator lease also closes abandoned sessions. Plugging into a power bank runs the installed compact application. The registered USB viewer keeps its last three frames in host memory. It writes no encounter images to board flash.

## Already provisioned team board

1. Clone the repository, open a terminal at its root, and close OpenMV IDE or other serial sessions.
2. Create a Python 3.12 environment the first time. On macOS or Linux run the following.

   ```sh
   python3.12 -m venv FaceRecognition/.venv-nicla
   FaceRecognition/.venv-nicla/bin/python -m pip install -r registered_setup/requirements.txt
   FaceRecognition/bin/nicla-control-center --port 8780
   ```

   On Windows PowerShell run the following.

   ```powershell
   py -3.12 -m venv FaceRecognition/.venv-nicla
   & .\FaceRecognition\.venv-nicla\Scripts\python.exe -m pip install -r .\registered_setup\requirements.txt
   $env:PYTHONPATH = (Resolve-Path .\FaceRecognition).Path
   & .\FaceRecognition\.venv-nicla\Scripts\python.exe -m control_center.server --port 8780
   ```

3. Connect the Nicla directly by USB. Open the link the launcher prints. Choose **Registered ID** in the header. Click **Start camera**. From the identity-mode selector choose **Mirrored ID** for the tested lower false-name rate. To switch identity modes, stop the current stream and choose the other mode. Each accepted name belongs to one of the five enrolled gallery IDs. “Not enrolled” is an unknown rejection. When no usable face is detected, the identity stage is skipped.
4. To inspect the identity result, compare the outlined region in the large camera image with the crop displayed next to the decision. Expand **Frame verification** to see its frame ID, input hash, and output hash. The on-board identity time excludes display and USB overhead.
5. For machine-readable output, stop the dashboard capture first. With the environment active, run `python registered_setup/capture.py --frames 5`. Add `--profile mirrored` for mirrored input or `--profile adaptive` for the on-chip switch. An optional `--save-images NEW_PRIVATE_DIRECTORY` explicitly retains the audited PNGs. This CLI runs the same physical capture and decoder as the web view.

## A different or factory Nicla

Use this route only for commissioning another board or recovering an installation. The ordinary team unit already has these assets. The staging tool preserves each original ROM entry and verifies the merged image before writing. It also retains the original full 4 MiB partition under the private backup directory you choose. Keep that directory on the computer until the project ends.

1. Bring the board up with compatible OpenMV firmware and confirm USB serial access. The development system identified itself as MicroPython 1.28 on an Arduino Nicla Vision STM32H747, native MPY format 6. It provides `ml`, `image`, `csi`, and `vfs.rom_ioctl`. The package checks the architecture, storage and native hash fixture. For factory bring-up, use the setup material for this specific board. [Arduino Nicla Vision documentation](https://docs.arduino.cc/hardware/nicla-vision/)
2. Activate the environment created above. Use `source FaceRecognition/.venv-nicla/bin/activate` on Mac/Linux, or `.\FaceRecognition\.venv-nicla\Scripts\Activate.ps1` in PowerShell. List the physically connected Niclas with `python registered_setup/provision.py list`. When more than one is attached, select the serial printed for the intended unit.
3. Close both camera views and OpenMV IDE. Eject the mounted OpenMV storage volume through the operating system while leaving USB plugged in. Substitute the listed serial and a fresh private directory in the commands below. The serial is checked against each physical backup. `plan` operates entirely on saved local data.

   ```sh
   python registered_setup/provision.py backup --serial YOUR_SERIAL --work PRIVATE_BACKUP
   python registered_setup/provision.py plan --work PRIVATE_BACKUP
   python registered_setup/provision.py enable-vcp --serial YOUR_SERIAL --work PRIVATE_BACKUP
   python registered_setup/provision.py install --serial YOUR_SERIAL --work PRIVATE_BACKUP
   python registered_setup/compact.py install --serial YOUR_SERIAL
   python registered_setup/compact.py verify --serial YOUR_SERIAL
   python registered_setup/provision.py verify --serial YOUR_SERIAL
   ```

4. Open the dashboard and test your roster and an unfamiliar face in each mode. The install logs bind each model and native intermediate output to SHA-256. A successful golden fixture verifies the model arithmetic. A real face in frame verifies the camera path.
5. If an exact compact release is already installed, `compact.py verify` checks its complete immutable file set. `compact.py activate` switches the active application pointer to that **verified** release. The installer refuses to overwrite an existing different release of the same name. Use the documented backup to inspect the difference.

## Recovery

- Interrupted during ROM programming: leave the same board connected, retain the same private directory, and rerun `provision.py install` with the same arguments. OpenMV may reboot to its short maintenance program. Resume checks the observed pages against the original, erased and expected page contents. A different device, unrecognized data or conflicting helper fails closed.
- To restore the original ROM, run `python registered_setup/provision.py restore-rom --serial YOUR_SERIAL --work PRIVATE_BACKUP`. A successful restore reads back the complete original partition and restores the captured startup loader. The hashed helper files can remain in `/flash/staged112`. They have no effect on the restored ordinary application.
- If the compact installer activated a newer application after the initial ROM backup, reverse that separate compact installation using the deployment backup printed by its installer before restoring the original ROM. Run `python registered_setup/restore_compact_install.py --serial YOUR_SERIAL --backup-dir COMPACT_DEPLOYMENT_BACKUP`. This checks the target serial, saved checksums and previous startup files before restoring them.
- To finish an interrupted startup restore after the ROM has already been verified, run `python registered_setup/provision.py restore-startup --serial YOUR_SERIAL --work PRIVATE_BACKUP`. To return to the original USB startup hook, run `python registered_setup/provision.py restore-vcp --serial YOUR_SERIAL --work PRIVATE_BACKUP` last. Preserve the backup until the original application boots.
- If a board has a custom executable USB startup hook or a different existing registered model package, the tool reports the conflict before it replaces those files. Preserve the existing setup and use its own release-specific restore plan.


The release includes the [model provenance](NOTICE.md), [final physical study](../evidence/final-camera/RESULTS.md) and [hash-based reproducibility command](../tools/check_final_camera.py). The older default deployment in `FaceRecognition/` remains available for reproducing the original power and host profiles. The `compact.py install` command in this guide builds the final application from `registered_setup/compact_profile/`.

## Run the full graph on a laptop

The whole-graph INT8 file in `registered_setup/reference/` is the same fitted network prior to splitting for the MCU. With a compatible TensorFlow Lite Python interpreter, NumPy and Pillow installed, run `python registered_setup/reference/score_crop.py --synthetic`. For a real, already aligned grayscale 96 × 96 crop, run `python registered_setup/reference/score_crop.py --crop face.png --mirror`. It prints the winning K ID or rejection and output checksum. This is a host-only input check. The on-board camera additionally detects and crops the face. [`tools/check_final_camera.py`](../tools/check_final_camera.py) uses only the Python standard library to verify the deployed configurations and published outcomes.
