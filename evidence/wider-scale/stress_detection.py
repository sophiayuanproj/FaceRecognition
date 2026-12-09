"""Paired, CPU-only Haar proxy stress replay on the project's WIDER final scenes."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import random
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


WIDTH = 240
SEEDS = tuple(range(20261203, 20261213))
CONDITIONS = (
    ("clean", "identity", 1.0),
    ("dim", "gamma", 1.65),
    ("bright", "gamma", 0.65),
    ("scale_075", "size", 0.75),
    ("scale_050", "size", 0.50),
    ("motion_05", "motion", 5),
    ("motion_11", "motion", 11),
)
SIZE_ORIGINAL_MIN = 20
VISIBLE_FRACTION_MIN = 0.80
MATCH_IOU = 0.50


def load_common(repo: Path):
    location = repo / "detector/scripts/common.py"
    spec = importlib.util.spec_from_file_location("frozen_detector_common", location)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path: Path, records: list[dict]) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def annotation_boxes(common, width, height, row):
    targets, ignored = [], []
    for box in row["boxes"]:
        x1, y1, x2, y2 = common.sensor_box_to_camera_window(
            common.box_to_frame(box["xywh"], width, height)
        )
        clipped = tuple(float(np.clip(coord, 0, WIDTH)) for coord in (x1, y1, x2, y2))
        w, h = clipped[2] - clipped[0], clipped[3] - clipped[1]
        if w <= 0 or h <= 0:
            continue
        fraction_visible = (w * h) / ((x2 - x1) * (y2 - y1))
        if box["invalid"] or min(w, h) < SIZE_ORIGINAL_MIN or fraction_visible < VISIBLE_FRACTION_MIN:
            ignored.append(clipped)
        else:
            targets.append(clipped)
    return targets, ignored


def choose_scenes(root, common, split_path, per_seed):
    split = json.loads(split_path.read_text())
    final_groups = split["final_event_groups"]
    assert not set(final_groups).intersection(split["train_event_groups"] + split["development_event_groups"])
    annotation_file = root / "wider_face_split/wider_face_val_bbx_gt.txt"
    annotations, _ = common.parse_wider(annotation_file)
    by_event = defaultdict(list)
    for annotation in annotations:
        event = annotation["event_group"]
        if event not in final_groups:
            continue
        image_path = root / "WIDER_val/images" / annotation["relative_path"]
        with Image.open(image_path) as source:
            if source.getexif().get(274, 1) != 1:
                continue
            targets, ignored = annotation_boxes(common, *source.size, annotation)
        if targets:
            by_event[event].append((image_path, targets, ignored))
    pool_stats = {event: len(by_event[event]) for event in final_groups}
    picked = []
    seen_hashes = set()
    for seed in SEEDS:
        rng = random.Random(seed)
        event_order = rng.sample(final_groups, len(final_groups))
        for event in event_order:
            rng.shuffle(by_event[event])
        count = 0
        while count < per_seed:
            before_circle = count
            for event in event_order:
                if count == per_seed:
                    break
                options = by_event[event]
                while options:
                    path, targets, ignored = options.pop()
                    source_hash = sha256_file(path)
                    if source_hash in seen_hashes:
                        continue
                    seen_hashes.add(source_hash)
                    picked.append((seed, event, path, targets, ignored, source_hash))
                    count += 1
                    break
            if count == before_circle:
                raise ValueError(f"Not enough unique qualifying images across events: {pool_stats}")
    assert len(seen_hashes) == len(picked)
    return picked, pool_stats


def motion_blur(image, length, angle):
    center = length // 2
    radians = math.radians(angle)
    dx = math.cos(radians) * center
    dy = math.sin(radians) * center
    kernel = np.zeros((length, length), dtype=np.float32)
    cv2.line(
        kernel,
        (round(center - dx), round(center - dy)),
        (round(center + dx), round(center + dy)),
        1.0,
        1,
    )
    kernel /= kernel.sum()
    return cv2.filter2D(image, -1, kernel, borderType=cv2.BORDER_REFLECT_101)


def transform(image, targets, ignored, method, value, angle):
    if method == "gamma":
        lut = np.rint(255 * (np.arange(256) / 255.0) ** value).astype(np.uint8)
        return lut[image], targets, ignored
    if method == "size":
        size = round(WIDTH * value)
        offset = (WIDTH - size) // 2
        canvas = np.full_like(image, int(np.median(image)))
        canvas[offset:offset + size, offset:offset + size] = cv2.resize(
            image, (size, size), interpolation=cv2.INTER_AREA
        )
        targets, ignored = (
            [tuple(offset + x * size / WIDTH for x in box) for box in source]
            for source in (targets, ignored)
        )
        return canvas, targets, ignored
    if method == "motion":
        return motion_blur(image, value, angle), targets, ignored
    return image, targets, ignored


def iou(box, target):
    left, top = max(box[0], target[0]), max(box[1], target[1])
    right, bottom = min(box[2], target[2]), min(box[3], target[3])
    intersection = max(0, right - left) * max(0, bottom - top)
    union = (box[2] - box[0]) * (box[3] - box[1]) + (target[2] - target[0]) * (target[3] - target[1]) - intersection
    return intersection / union if union > 0 else 0.0


def score(predictions, targets, ignored):
    pairs = sorted(
        (
            (iou(prediction, target), pi, ti)
            for pi, prediction in enumerate(predictions)
            for ti, target in enumerate(targets)
        ), reverse=True
    )
    used_predictions, used_targets = set(), set()
    for overlap, pi, ti in pairs:
        if overlap < MATCH_IOU:
            break
        if pi not in used_predictions and ti not in used_targets:
            used_predictions.add(pi)
            used_targets.add(ti)
    ignored_predictions = sum(
        any(iou(prediction, box) >= MATCH_IOU for box in ignored)
        for pi, prediction in enumerate(predictions)
        if pi not in used_predictions
    )
    true_positive = len(used_targets)
    return {
        "targets": len(targets),
        "true_positive": true_positive,
        "false_negative": len(targets) - true_positive,
        "false_positive": len(predictions) - true_positive - ignored_predictions,
        "ignored_predictions": ignored_predictions,
        "detections": len(predictions),
    }


def aggregate(rows, seed=None):
    groups = []
    for name, _, _ in CONDITIONS:
        selected = [r for r in rows if r["condition"] == name and (seed is None or r["seed"] == seed)]
        item = {"condition": name, "scenes": len(selected)}
        if seed is not None:
            item["seed"] = seed
        for key in ("targets", "true_positive", "false_negative", "false_positive", "ignored_predictions", "detections"):
            item[key] = sum(row[key] for row in selected)
        size_key = "median_target_width_px"
        item[size_key] = float(np.median([row[size_key] for row in selected]))
        item["face_recall_pct"] = 100 * item["true_positive"] / item["targets"]
        visible_predictions = item["true_positive"] + item["false_positive"]
        item["precision_visible_pct"] = 100 * item["true_positive"] / visible_predictions if visible_predictions else None
        item["recall_delta_vs_clean_pp"] = item["face_recall_pct"] - (groups[0]["face_recall_pct"] if groups else item["face_recall_pct"])
        groups.append(item)
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--wider-root", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--scenes-per-seed", type=int, default=9)
    args = parser.parse_args()
    assert args.scenes_per_seed > 0
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    common = load_common(args.repo)
    split_path = args.repo / "detector/manifests/wider/wider_event_split.json"
    selected, pool_stats = choose_scenes(args.wider_root, common, split_path, args.scenes_per_seed)
    cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    cascade = cv2.CascadeClassifier(str(cascade_path))
    if cascade.empty():
        raise RuntimeError(f"Could not load cascade {cascade_path}")

    rows = []
    for seed, event, path, targets, ignored, file_hash in selected:
        with Image.open(path) as image:
            base = common.camera_window_from_sensor_frame(common.source_to_frame(image))
        assert base.shape == (WIDTH, WIDTH)
        angle = random.Random(f"{seed}:{file_hash}").uniform(0, 180)
        source_image = str(path.relative_to(args.wider_root))
        for name, method, level in CONDITIONS:
            image, transformed_targets, transformed_ignored = transform(base, targets, ignored, method, level, angle)
            boxes = cascade.detectMultiScale(image, scaleFactor=1.25, minNeighbors=3, minSize=(20, 20))
            predictions = [(int(x), int(y), int(x + w), int(y + h)) for x, y, w, h in boxes]
            counts = score(predictions, transformed_targets, transformed_ignored)
            rows.append({
                "seed": seed,
                "event_group": event,
                "wider_relative_path": source_image,
                "source_sha256": file_hash,
                "condition": name,
                "transform": method,
                "level": level,
                "motion_angle_deg": angle if method == "motion" else "",
                "median_target_width_px": float(np.median([x2 - x1 for x1, _, x2, _ in transformed_targets])),
                **counts,
            })

    aggregates = aggregate(rows)
    seeds = [row for seed in SEEDS for row in aggregate(rows, seed)]
    expected_targets = aggregates[0]["targets"]
    assert all(row["targets"] == expected_targets for row in aggregates)
    assert len({(row["source_sha256"], row["condition"]) for row in rows}) == len(rows)
    assert all(row["true_positive"] + row["false_negative"] == row["targets"] for row in rows)
    assert all(row["true_positive"] + row["false_positive"] + row["ignored_predictions"] == row["detections"] for row in rows)

    result = {
        "scope": "CPU-only OpenCV Haar proxy. Native OpenMV detector, recognition, and power were not exercised.",
        "source": "Local WIDER FACE official validation images, restricted to the project's six frozen final event groups.",
        "split_sha256": sha256_file(split_path),
        "validation_annotations_sha256": sha256_file(args.wider_root / "wider_face_split/wider_face_val_bbx_gt.txt"),
        "eligible_scene_counts": pool_stats,
        "seed_ids": SEEDS,
        "scene_draws_per_seed": args.scenes_per_seed,
        "selection": "Each seed shuffles event order and the remaining scene list per event, draws round-robin without image hash reuse, and skips exhausted events.",
        "opencv_version": cv2.__version__,
        "cascade_sha256": sha256_file(cascade_path),
        "cascade": {"name": cascade_path.name, "scale_factor": 1.25, "min_neighbors": 3, "minimum_size_px": 20},
        "target_policy": "Valid 20px minimum-side boxes with >=80% visible at clean baseline; the same target IDs in every condition. Non-target annotated boxes can mask unmatched overlapping detections.",
        "matching": "Greedy descending IoU, one-to-one at IoU >=0.50; unmatched boxes overlapping an ignored annotation at >=0.50 are not precision errors.",
        "limitations": [
            "A host Haar cascade is a proxy for shape sensitivity; its model, search and grouping differ from native OpenMV.",
            "Size rescaling affects the whole scene and adds neutral padding; brightness and blur are digital perturbations.",
            "The split is held out from the project's detector training groups; this experiment reuses a historical held-out partition.",
            "The scenes always contain at least one eligible face; unmatched detection counts are not a negative-scene false-alarm rate.",
            "The transformations are paired repeated measures, not new independent observations.",
        ],
        "aggregates": aggregates,
    }
    args.outdir.mkdir(parents=True, exist_ok=True)
    write_csv(args.outdir / "scene_results.csv", rows)
    write_csv(args.outdir / "condition_results.csv", aggregates)
    write_csv(args.outdir / "seed_results.csv", seeds)
    (args.outdir / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    for row in aggregates:
        print(f'{row["condition"]:>10s}  {row["true_positive"]:>3}/{row["targets"]}  '
              f'{row["face_recall_pct"]:5.1f}%  Δ {row["recall_delta_vs_clean_pp"]:+5.1f} pp')


if __name__ == "__main__":
    main()
