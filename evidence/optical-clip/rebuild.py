"""Render the archived lab stimulus from five source JPEGs and verify decoded frames."""
import argparse
import hashlib
import io
import json
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent
BENCH = HERE.parents[1] / "work/project-research-v5/bench/live-pipeline-20261110/conditions/power"
SIZE = 800


def jpeg_bytes(image):
    data = io.BytesIO()
    image.save(data, format="JPEG", quality=94)
    return data.getvalue()


def square_face_photo(image, box, fraction):
    x, y, width, height = box
    side = round(width / fraction)
    left = round(x + width / 2 - side * .5)
    top = round(y + height / 2 - side * .32)
    left = min(max(0, left), image.width - side) if side <= image.width else (image.width - side) // 2
    top = min(max(0, top), image.height - side) if side <= image.height else (image.height - side) // 2
    square = Image.new("RGB", (side, side), (71, 71, 71))
    visible = (max(0, left), max(0, top), min(image.width, left + side), min(image.height, top + side))
    square.paste(image.crop(visible), (visible[0] - left, visible[1] - top))
    return square.resize((SIZE, SIZE), Image.Resampling.LANCZOS)


def wet_lens(jpeg):
    rgb = np.array(Image.open(io.BytesIO(jpeg)).convert("RGB"), dtype=np.float32)
    mask = np.zeros((SIZE, SIZE), dtype=np.uint8)
    for x, y, radius in ((.17, .30, 39), (.46, .33, 47), (.70, .45, 34), (.57, .68, 50), (.84, .24, 31)):
        cv2.circle(mask, (round(x * SIZE), round(y * SIZE)), radius, 230, -1, cv2.LINE_AA)
    alpha = cv2.GaussianBlur(mask, (0, 0), 8).astype(np.float32)[:, :, None] / 255
    rgb = rgb * (1 - alpha) + (cv2.GaussianBlur(rgb, (0, 0), 10) * .70 + 45) * alpha
    return jpeg_bytes(Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)))


def prepare_sources(wider, backgrounds, episodes):
    specs = json.loads((HERE / "sources.json").read_text())
    images = {}
    for ep in episodes:
        key = ep["source_token"]
        if key in images:
            continue
        spec = specs[key]
        folder = wider if "box_xywh" in spec else backgrounds
        path = folder / spec["filename"]
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != spec["source_sha256"]:
            raise ValueError(f"Source checksum mismatch: {path}")
        image = Image.open(io.BytesIO(data)).convert("RGB")
        if "box_xywh" in spec:
            jpeg = jpeg_bytes(square_face_photo(image, spec["box_xywh"], spec["width_fraction"]))
        else:
            jpeg = jpeg_bytes(ImageOps.pad(image, (SIZE, SIZE), Image.Resampling.LANCZOS, color="#444"))
        if ep["id"] == "far-wet-lens":
            jpeg = wet_lens(jpeg)
        if hashlib.sha256(jpeg).hexdigest() != ep["source_target_sha256"]:
            raise ValueError(f"Prepared target checksum mismatch: {key}. Check the JPEG library and pinned dependencies.")
        images[key] = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    return images


def encode(output, clip, images):
    writer = cv2.VideoWriter(str(output), cv2.CAP_FFMPEG, cv2.VideoWriter_fourcc(*"VP80"),
                             clip["fps"], (SIZE, SIZE))
    if not writer.isOpened():
        raise RuntimeError("OpenCV needs an FFmpeg backend with a VP8 encoder")
    try:
        centers = {}
        for ep in clip["episodes"]:
            image = images[ep["source_token"]]
            count = ep["frame_end_exclusive"] - ep["frame_start_inclusive"]
            zoom = ep.get("zoom_first_to_last")
            if zoom:
                # Both hallway intervals use the center of the initial unzoomed box.
                if zoom[0] == 1:
                    x, y, width, height = ep["face_box_track"][0]["face_box_xywh_video_px"]
                    centers[ep["source_token"]] = (x + width / 2, y + height / 2)
                center = centers[ep["source_token"]]
            for index in range(count):
                frame = image
                if zoom:
                    scale = zoom[0] + (zoom[1] - zoom[0]) * index / count
                    transform = cv2.getRotationMatrix2D(center, 0, scale)
                    frame = cv2.warpAffine(image, transform, (SIZE, SIZE), flags=cv2.INTER_LINEAR,
                                           borderMode=cv2.BORDER_CONSTANT, borderValue=(68, 68, 68))
                writer.write(frame)
    finally:
        writer.release()


def compare_frames(reference, rebuilt, clip):
    readers = [cv2.VideoCapture(str(p), cv2.CAP_FFMPEG) for p in (reference, rebuilt)]
    try:
        if any(not cap.isOpened() or abs(cap.get(cv2.CAP_PROP_FPS) - clip["fps"]) > 1e-6 for cap in readers):
            raise ValueError("Unable to decode both clips at their recorded frame rate")
        for i in range(clip["frame_count"]):
            (ok_a, a), (ok_b, b) = (cap.read() for cap in readers)
            if not (ok_a and ok_b and np.array_equal(a, b)):
                raise ValueError(f"Decoded image mismatch at frame {i} (zero-based)")
        if any(cap.read()[0] for cap in readers):
            raise ValueError("Unexpected additional frames")
    finally:
        for cap in readers:
            cap.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wider", type=Path, required=True, help="Extracted WIDER_val/images directory")
    parser.add_argument("--pass-dir", type=Path, required=True, help="Directory containing the two PASS JPEGs")
    parser.add_argument("--output", type=Path, required=True, help="New .webm file to write")
    args = parser.parse_args()
    if args.output.exists() or args.output.suffix.lower() != ".webm":
        parser.error("Choose a new .webm output path")
    clip = json.loads((BENCH / "VIDEO_MANIFEST.json").read_text())["items"][0]
    reference = BENCH / "power-bodycam-v1.webm"
    if hashlib.sha256(reference.read_bytes()).hexdigest() != clip["sha256"]:
        raise ValueError("The checked-in measuring stimulus has the wrong digest")
    cv2.setNumThreads(1)
    images = prepare_sources(args.wider, args.pass_dir, clip["episodes"])
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        rebuilt = Path(tmp) / "rebuilt.webm"
        encode(rebuilt, clip, images)
        compare_frames(reference, rebuilt, clip)
        rebuilt.replace(args.output)
    print(f'{len(images)} prepared target checksums match; all {clip["frame_count"]} decoded frames match.')
    print(f'Output: {args.output} ({clip["fps"]} fps; {clip["duration_ms"] / 1000:g} s)')


if __name__ == "__main__":
    main()
