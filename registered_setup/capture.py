"""Run the same on-board registered stream without the browser and emit one JSON result per frame."""

import argparse
import json
import os
import sys
import time
from pathlib import Path

APP = Path(__file__).resolve().parents[1] / "FaceRecognition"
sys.path.insert(0, str(APP))
from host.nicla_broker import NiclaBroker
from control_center.registered_engine import RegisteredCamera


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--serial", help="Nicla USB serial, required when several boards are connected")
    p.add_argument("--frames", type=int, default=1)
    p.add_argument("--profile", choices=("registered", "adaptive", "mirrored"), default="registered")
    p.add_argument(
        "--save-images",
        type=Path,
        help="Optional new private development directory for verified frame and crop PNGs",
    )
    args = p.parse_args()
    if not 1 <= args.frames <= 10000:
        p.error("--frames must be between 1 and 10,000")
    if args.save_images:
        args.save_images.mkdir(mode=0o700, parents=True, exist_ok=False)
    broker = NiclaBroker(serial_number=args.serial)
    engine = RegisteredCamera(lambda: broker)
    viewer = "registered-command-line"
    engine.start(viewer, args.profile)
    seen = set()
    try:
        while len(seen) < args.frames:
            state = engine.state(viewer)
            if state["phase"] == "error":
                raise SystemExit(state["error"])
            if state["owns_session"]:
                engine.heartbeat(viewer)
            result = state.get("latest")
            if result and result["frame_id"] not in seen:
                key = result["frame_id"]
                seen.add(key)
                if args.save_images:
                    for name in ("frame", "crop"):
                        if name == "crop" and not result["crop_sha256"]:
                            continue
                        (args.save_images / (key + "-" + name + ".png")).write_bytes(
                            engine.image(key, name)
                        )
                print(json.dumps(result), flush=True)
            if not state["owns_session"] and not result:
                raise SystemExit("Camera stopped before delivering a frame")
            time.sleep(0.1)
    finally:
        engine.stop(viewer)
        engine.close()


if __name__ == "__main__":
    main()
