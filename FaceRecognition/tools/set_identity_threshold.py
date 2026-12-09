#!/usr/bin/env python3
"""Change the small-model (embedding gallery) identity threshold.

The runtime refuses to start if the threshold in runtime_config.json, the
gallery calibration file, the gallery itself and the integration manifest do
not agree (by value and by SHA-256). This tool updates all of them together.

Usage:
    python tools/set_identity_threshold.py 0.97
    python tools/set_identity_threshold.py --show

Then redeploy with the usual deploy tool. Lower = more faces get a name
(but unknown people are more likely to be labelled as someone on the roster).
"""

import argparse
import hashlib
import json
import re
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "firmware/runtime_config.json"
MODELS = ROOT / "models/deployment-v1"
CALIBRATION = MODELS / "embedding_gallery_calibration.json"
GALLERY = MODELS / "fixed_roster_gallery.json"
MANIFEST = MODELS / "integration_manifest.json"
HOST_MANIFEST = MODELS / "integration_manifest_host_reconstruction_v4.json"
HOST_DIAGNOSTIC = ROOT / "control_center/host_diagnostic.py"


def f32(value):
    """Round to IEEE-754 binary32, matching what the board compares with."""
    return struct.unpack("<f", struct.pack("<f", float(value)))[0]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


def show():
    config = read(CONFIG)["identity"]
    small = config["small"]
    band = config["uncertainty_band"]
    calibrated = small.get("acceptance_uses_calibrated_cutoff", False)
    cutoff = small["threshold"] if calibrated else small["threshold"] + band
    print("small threshold:          %.6f" % small["threshold"])
    print("uncertainty band:         %.6f" % band)
    print("accept as known if  >=    %.6f" % cutoff)
    print("reject as OTHER if  <=    %.6f" % (small["threshold"] - band))
    print("large classifier thresh:  %.6f" % config["large"]["threshold"])


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("threshold", nargs="?", type=float,
                        help="new cosine threshold, between -1 and 1")
    parser.add_argument("--show", action="store_true", help="print current settings")
    args = parser.parse_args()
    if args.show or args.threshold is None:
        show()
        return
    if not -1.0 <= args.threshold < 1.0:
        parser.error("threshold must be in [-1, 1)")
    apply(args.threshold)
    show()


def current_threshold():
    return read(CONFIG)["identity"]["small"]["threshold"]


def apply(threshold):
    """Write the threshold everywhere and re-sync every dependent SHA-256."""
    threshold = f32(threshold)

    # 1. Calibration file (read by main.py and recognize_embedding.py).
    calibration = read(CALIBRATION)
    calibration["threshold"] = threshold
    write(CALIBRATION, calibration)
    calibration_sha = sha256(CALIBRATION)

    # 2. Gallery's embedded calibration block.
    gallery = read(GALLERY)
    gallery["calibration"]["threshold"] = threshold
    gallery["calibration"]["threshold_source_sha256"] = calibration_sha
    write(GALLERY, gallery)

    # 3. Runtime config. Accept at the threshold itself, not threshold + band,
    #    so the cutoff can never end up above the maximum cosine of 1.0.
    config = read(CONFIG)
    small = config["identity"]["small"]
    small["threshold"] = threshold
    small["threshold_source_sha256"] = calibration_sha
    small["acceptance_uses_calibrated_cutoff"] = True
    write(CONFIG, config)

    # 4. Integration manifest hashes (board) and the host-diagnostic copy.
    for path in (MANIFEST, HOST_MANIFEST):
        if path.is_file():
            update_manifest(path, threshold, calibration_sha)

    # 5. The control-center host diagnostic pins both hashes in source.
    if HOST_DIAGNOSTIC.is_file() and HOST_MANIFEST.is_file():
        source = re.sub(r'RUNTIME_CONFIG_SHA256 = "[0-9a-f]{64}"',
                        'RUNTIME_CONFIG_SHA256 = "%s"' % sha256(CONFIG),
                        HOST_DIAGNOSTIC.read_text())
        source = re.sub(r'MANIFEST_SHA256 = "[0-9a-f]{64}"',
                        'MANIFEST_SHA256 = "%s"' % sha256(HOST_MANIFEST), source)
        HOST_DIAGNOSTIC.write_text(source)


def update_manifest(path, threshold, calibration_sha):
    manifest = read(path)
    manifest["D_gallery_calibration"]["threshold"] = threshold
    manifest["D_gallery_calibration"]["sha256"] = calibration_sha
    row = manifest["files"].get(CALIBRATION.name)
    if row is not None:
        row["sha256"] = calibration_sha
        row["bytes"] = CALIBRATION.stat().st_size
    manifest["gallery"]["sha256"] = sha256(GALLERY)
    manifest["runtime_config"]["sha256"] = sha256(CONFIG)
    write(path, manifest)


if __name__ == "__main__":
    main()
