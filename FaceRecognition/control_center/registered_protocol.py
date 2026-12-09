"""Verified on-device registered capture and decoding for the Nicla operator view."""

import base64
import hashlib
import io
import json
import math
import re
from pathlib import Path

MODEL_ID = "roster-lfw-mfn-6112-77c227e713"
COMPACT_ID = "print-balanced09-4fc0be4f44e2"
REGISTERED_PROGRAM_SHA = "fee5ce3ad67091a93398721cbd9064e1527b257c85697baa5fb3210c73237fb8"
ADAPTIVE_PROGRAM_SHA = "f029d3cd63b498d2cbd8089ee18934c76b86de9fdf74ebb76dea54763ef3515a"
MIRRORED_PROGRAM_SHA = "cc88869d6601ecda483352593dcc16b45f4a1ded0ff87770b44d4bf13ab5301b"
NAMES = {
    "K01": "George W. Bush",
    "K02": "Colin Powell",
    "K03": "Tony Blair",
    "K04": "Donald Rumsfeld",
    "K05": "Gerhard Schroeder",
}
PINS = {
    "assets.sha256": "79010406a6c8612c60c951e83187d198bfb84403e447590cb400a3f7df673954",
    "schedule.jsonl": "d2877ee9660fa0cde05925f49eca2f9038d15a988204819735bb3c1991275c1c",
    "decision-config.json": "1fc59b99fe14b919b17ee338ebe1750bd48869784d04b590dbb53d2dde953396",
    "source-gallery.json": "f44243c6a4b32d1d572bffaf4271a1f04ceaa9a8896bf0ecdff6d200d799e505",
    "haar_methods.mpy": "b1dd74aef9d04de5cb146f8bc4ec8f78f3e4b0e4dde43d0fe8b5921e2308589f",
    "identity_contracts.mpy": "5074a85b3e1325d46758ce65f550e1de2fb5d44cabbe1e7c31c5ca5a5bd6b3aa",
    "live_route.mpy": "1fab0f19a19f469e2b9f056446853e9f93a0823077b3d5283872998f2ca0c63a",
    "nicla_stages.mpy": "9a44ac3c002dcd0861d8ae1e16046b7316275d5385f7ff3cf99b9fd3d1d64fa5",
    "camera_trial_recorded.mpy": "3aa163b8772979480f8a182a8952c1526338a39af57931b60ad894dd48fa814e",
}

# This short program runs on the Nicla. It holds no persistent board state.
INITIALIZE = (
    """
import sys, os, gc, time, binascii, hashlib, json, machine
wd = machine.WDT(timeout=30000)
wd.feed()
root = '/flash/staged112'
def file_hash(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        while True:
            b = stream.read(2048)
            if not b: break
            h.update(b)
    return binascii.hexlify(h.digest()).decode()
for name, expected in %r.items():
    if file_hash(root + '/' + name) != expected:
        raise ValueError('registered_asset_hash:' + name)
del file_hash, name, expected
gc.collect()
"""
    % PINS
)


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _png(raw, size):
    from PIL import Image

    out = io.BytesIO()
    Image.frombytes("L", (size, size), raw).save(out, format="PNG")
    return out.getvalue()


def initialize_mode(transport, profile):
    pins = {"registered": REGISTERED_PROGRAM_SHA, "adaptive": ADAPTIVE_PROGRAM_SHA, "mirrored": MIRRORED_PROGRAM_SHA}
    if profile not in pins:
        raise ValueError("Unknown identity mode")
    source = (Path(__file__).with_name("registered_device") / (profile + ".py")).read_bytes()
    if _digest(source) != pins[profile]:
        raise ValueError("Device program differs from the physical trial")
    transport.exec(INITIALIZE)
    # Start with the measured trial's heap layout after hashing the deployment files.
    transport.enter_raw_repl(soft_reset=True)
    transport.use_raw_paste = True
    _, error = transport.exec_raw(source, timeout=45)
    if error:
        raise RuntimeError(error.decode(errors="replace")[-350:])


def decode_capture(output, key, profile="registered"):
    """Bind the board's frame, crop, ID input and decision to the requested capture."""
    if not re.fullmatch(r"[0-9a-f]{32}", key) or len(output) > 150_000:
        raise ValueError("unexpected capture size or request key")
    streams = {"P04_FRAME": bytearray(), "P04_CROP": bytearray()}
    caps = {"P04_FRAME": 240 * 240, "P04_CROP": 96 * 96}
    device = None
    for line in output.decode("ascii").splitlines():
        if line.startswith("P04_ROW "):
            if device is not None:
                raise ValueError("duplicate board decision")
            device = json.loads(line[8:])
        elif line.startswith(("P04_FRAME ", "P04_CROP ")):
            tag, offset, block = line.split()
            data = streams[tag]
            if len(data) != int(offset):
                raise ValueError("discontinuous camera stream")
            data.extend(base64.b64decode(block, validate=True))
            if len(data) > caps[tag]:
                raise ValueError("camera stream exceeds declared dimensions")
    if not device or device.get("frame_id") != key or device.get("frame_shape") != [240, 240]:
        raise ValueError("capture key or camera geometry did not match")
    if device.get("sample_kind") != "one_physical_camera_capture" or device.get("policy_id") != "F":
        raise ValueError("unrecognized camera acquisition path")
    raw, crop = map(bytes, (streams["P04_FRAME"], streams["P04_CROP"]))
    if len(raw) != caps["P04_FRAME"] or _digest(raw) != device.get("frame_sha256"):
        raise ValueError("sensor frame did not match its board checksum")
    if crop or device.get("crop_u8_sha256"):
        if len(crop) != caps["P04_CROP"] or _digest(crop) != device.get("crop_u8_sha256"):
            raise ValueError("face crop did not match its board checksum")
        rect = device.get("crop_xywh")
        if not isinstance(rect, list) or len(rect) != 4 or not all(type(v) is int for v in rect):
            raise ValueError("missing bounded camera crop")
        x, y, w, h = rect
        if min(x, y) < 0 or w != h or w <= 0 or x + w > 240 or y + h > 240:
            raise ValueError("crop extends beyond the camera frame")
    ran = device.get("identity_inference_performed") is True
    status, assigned = device.get("status"), device.get("identity_id")
    if status not in {"KNOWN_IDENTITY", "OTHER", "UNCERTAIN", "NO_FACE", "MULTIPLE_FACES"}:
        raise ValueError("unsupported onboard decision")
    if (status == "KNOWN_IDENTITY" and assigned not in NAMES) or (
        status != "KNOWN_IDENTITY" and assigned is not None
    ):
        raise ValueError("invalid roster assignment")
    route = device.get("route")
    if ran:
        expected_model = MODEL_ID
        if profile == "mirrored":
            original = b"".join(crop[offset:offset+96][::-1] for offset in range(0,len(crop),96))
            if (device.get("crop_orientation") != "horizontal_mirror" or
                    _digest(original) != device.get("unmirrored_crop_sha256") or
                    len(device.get("stage_records_model_arena_heap_elapsed_us", [])) != 18):
                raise ValueError("Mirrored crop or on-board stages could not be verified")
            route = "mirrored_registered"
        if profile == "adaptive":
            if route not in {"compact_only", "compact_then_registered"}:
                raise ValueError("Invalid adaptive route")
            expected_model = MODEL_ID if route == "compact_then_registered" else COMPACT_ID
            if device.get("small_input_sha256") != device.get("input_sha256") or not re.fullmatch(
                "[0-9a-f]{64}", device.get("small_output_sha256") or ""
            ):
                raise ValueError("Compact and reviewed input or output unverified")
            if route == "compact_only" and device["small_output_sha256"] != device.get("output_sha256"):
                raise ValueError("Compact result changed between stages")
        if not crop or device.get("model_id") != expected_model:
            raise ValueError("identity graph or crop did not match the registered profile")
        if _digest(crop.translate(bytes(i ^ 128 for i in range(256)))) != device.get("input_sha256"):
            raise ValueError("signed model input does not match the native crop")
        if not re.fullmatch("[0-9a-f]{64}", device.get("output_sha256") or ""):
            raise ValueError("missing on-device output checksum")
    elif status in {"KNOWN_IDENTITY", "OTHER"}:
        raise ValueError("assignment produced without device inference")
    timings = {}
    for field, label in (
        ("capture_us", "capture"),
        ("detect_latency_us", "detect"),
        ("cascade_elapsed_us" if profile == "adaptive" else "identity_elapsed_us", "identity"),
        ("small_predict_us", "compact_predict"),
    ):
        microseconds = device.get(field)
        if isinstance(microseconds, (float, int)) and math.isfinite(microseconds) and microseconds >= 0:
            timings[label] = round(microseconds / 1000, 2)
    result = {
        "frame_id": key,
        "status": status,
        "assigned": assigned,
        "name": NAMES.get(assigned),
        "face_count": device.get("face_count", 0),
        "identity_ran": ran,
        "timings_ms": timings,
        "reason": device.get("reason"),
        "score": device.get("candidate_score") if ran else None,
        "crop_xywh": device.get("crop_xywh"),
        "frame_sha256": device["frame_sha256"],
        "crop_sha256": device.get("crop_u8_sha256"),
        "input_sha256": device.get("input_sha256"),
        "output_sha256": device.get("output_sha256"),
        "model_id": device.get("model_id"),
        "profile": profile,
        "route": route if ran else None,
    }
    return result, _png(raw, 240), _png(crop, 96) if crop else None
