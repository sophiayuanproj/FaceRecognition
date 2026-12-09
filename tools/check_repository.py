#!/usr/bin/env python3
"""Verify checked-in Nicla assets and run portable tests without opening hardware."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "FaceRecognition"


def check_file(path: Path, expected: dict) -> None:
    if not path.is_file():
        raise ValueError(f"Missing versioned asset: {path.relative_to(ROOT)}")
    data = path.read_bytes()
    if "bytes" in expected and len(data) != expected["bytes"]:
        raise ValueError(f"Incorrect size: {path.relative_to(ROOT)}")
    if hashlib.sha256(data).hexdigest() != expected["sha256"]:
        raise ValueError(f"Incorrect SHA-256: {path.relative_to(ROOT)}")


def check_assets() -> None:
    fingerprints = json.loads((ROOT / "bench/RELEASE_HASHES.json").read_text())
    model_root = APP / "models/deployment-v1"
    # Keep the immutable R19 physical-meter release independently checkable.
    bench_root = ROOT / "bench/release"
    for name, digest in fingerprints["release_files"].items():
        check_file(bench_root / name, {"sha256": digest})

    # The live gallery and cutoff can be updated by set_identity_threshold.py.
    # Validate both against the deployment manifest, then verify that their
    # cutoff, calibration source hash and model bytes agree across the app.
    live = json.loads((model_root / "integration_manifest.json").read_text())
    calibration_name = "embedding_gallery_calibration.json"
    gallery_name = "fixed_roster_gallery.json"
    known_files = {calibration_name: live["D_gallery_calibration"], gallery_name: live["gallery"]}
    for name, digest in fingerprints["model_asset_files"].items():
        check_file(model_root / name, known_files.get(name, {"sha256": digest}))
    for name, expected in live["files"].items():
        if Path(name).name != name:
            raise ValueError(f"Invalid model filename: {name}")
        check_file(model_root / name, expected)
    config_path = APP / "firmware/runtime_config.json"
    check_file(config_path, live["runtime_config"])
    config = json.loads(config_path.read_text())["identity"]["small"]
    gallery = json.loads((model_root / gallery_name).read_text())
    calibration = json.loads((model_root / calibration_name).read_text())
    threshold = live["D_gallery_calibration"]["threshold"]
    if not -1 <= threshold < 1 or any(t != threshold for t in (
            calibration["threshold"], gallery["calibration"]["threshold"], config["threshold"])):
        raise ValueError("Active identity cutoff differs between configuration, gallery and calibration")
    expected_source = live["D_gallery_calibration"]["sha256"]
    if config["threshold_source_sha256"] != expected_source or gallery["calibration"]["threshold_source_sha256"] != expected_source:
        raise ValueError("Active gallery calibration source differs from the versioned threshold")
    manifest_path = APP / "firmware/mpy/build_manifest.json"
    check_file(manifest_path, {"sha256": fingerprints["release_files"]["mpy/build_manifest.json"]})
    manifest = json.loads(manifest_path.read_text())
    for name, record in manifest["sources"].items():
        source_name = "main.py" if name == "wearable_app.py" else name
        check_file(APP / "firmware" / source_name, record)
    for name, record in manifest["modules"].items():
        check_file(manifest_path.parent / name, record)
    for name, expected_size in {
        "detector_gray_fomo_int8.tflite": 10160,
        "identity_embedding_a010_int8.tflite": 101576,
        "identity_classifier_a025_int8.tflite": 327072,
    }.items():
        if (model_root / name).stat().st_size != expected_size:
            raise ValueError(f"Truncated model: {name}")
    print("Full model files, firmware source and compiled modules verified.", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets-only", action="store_true", help="Check assets without importing optional test dependencies.")
    args = parser.parse_args()
    try:
        check_assets()
    except (OSError, KeyError, ValueError) as error:
        print(f"Asset verification failed: {error}", file=sys.stderr)
        return 1
    subprocess.run([sys.executable, str(ROOT / "tools/check_final_camera.py")], check=True)
    if args.assets_only:
        return 0
    dashboard_tests = ["control_center.tests.test_control_center", "control_center.tests.test_power_routes",
                       "control_center.tests.test_registered_camera", "control_center.tests.test_registered_routes"]
    if os.name == "posix":
        dashboard_tests.append("control_center.tests.test_launcher_acceptance")
    commands = [
        [sys.executable, "-B", "-m", "unittest", "discover", "-s", "host/tests"],
        [sys.executable, "-B", "-m", "unittest", *dashboard_tests],
        [sys.executable, "-B", "-m", "control_center.server", "--doctor", "--port", "0"],
    ]
    for command in commands:
        result = subprocess.run(command, cwd=APP, check=False)
        if result.returncode:
            return result.returncode
    node = shutil.which("node")
    if node is None:
        print("Node.js is required for dashboard JavaScript tests. Install it and rerun.", file=sys.stderr)
        return 2
    return subprocess.run([node, "--test", "control_center/tests/test_device_timeline.cjs"], cwd=APP, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
