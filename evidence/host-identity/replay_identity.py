"""Replay the saved clean-crop decisions or verify them with local source images."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import struct
import sys
import zipfile


HERE = Path(__file__).resolve().parent
LEDGER = HERE / "clean-crop-scores.csv"
MODEL_SHA = "0bf2bc5fb05b0c02d5d09217fe01834182578ebd92f9c001cd088c8ce5a9b0cd"
ENTRIES_SHA = "50304f763879237ee65812a7465f937a31fe08934f4d4bfe665491770f932d5e"
ARCHIVE_SHA = "f61b38dd7364e2dd912ec573c5e9180a5de3d68b95b910b4b5dddda42b265fe6"
CUTOFFS = (0.65, 0.95, 0.98, 0.9913240075111389)
RUNTIMES = {"2.16.2": "tf216", "2.10.1": "tf210"}
ROSTER = {"K01", "K02", "K03", "K04", "K05"}


def float32(value):
    return struct.unpack("!f", struct.pack("!f", value))[0]


def file_digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def load_ledger():
    with LEDGER.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 400 or len({r["case_id"] for r in rows}) != 400:
        raise ValueError("Expected 400 unique cases")
    if len({r["member_sha256"] for r in rows}) != 400:
        raise ValueError("Expected 400 distinct archive members")
    labels = [row["reference"] for row in rows]
    if labels.count("OTHER") != 300 or any(labels.count(k) != 20 for k in ROSTER):
        raise ValueError("Unexpected reference-class counts")
    return rows


def summarize(rows, prefix):
    known_n = sum(row["reference"] in ROSTER for row in rows)
    unknown_n = len(rows) - known_n
    print("effective cutoff | correct enrolled / enrolled | false accepts / unknown")
    for cutoff in CUTOFFS:
        correct = false_accept = 0
        for row in rows:
            candidate = row[prefix + "_candidate"]
            score = row[prefix + "_score"]
            if candidate == "" and score == "":
                continue  # Rejected by crop quality check. Case stays in denominator.
            if candidate not in ROSTER or not -1.00001 <= float(score) <= 1.00001:
                raise ValueError("Unexpected saved score or candidate for " + row["case_id"])
            if float(score) >= float32(cutoff):
                correct += int(row["reference"] == candidate)
                false_accept += int(row["reference"] == "OTHER")
        print(f"{cutoff:.6f} | {correct}/{known_n} ({100*correct/known_n:.1f}%) | "
              f"{false_accept}/{unknown_n} ({100*false_accept/unknown_n:.1f}%)")


def infer_from_archive(repo, archive, rows):
    import numpy as np
    from PIL import Image
    import tensorflow as tf

    application = repo.resolve() / "FaceRecognition"
    sys.path.insert(0, str(application / "firmware"))
    from identity_contracts import gallery_decision

    directory = application / "models/deployment-v1"
    model_path = directory / "identity_embedding_a010_int8.tflite"
    gallery = json.loads((directory / "fixed_roster_gallery.json").read_text())
    entries_json = json.dumps(gallery["entries"], sort_keys=True, separators=(",", ":"))
    if file_digest(model_path) != MODEL_SHA or hashlib.sha256(entries_json.encode()).hexdigest() != ENTRIES_SHA:
        raise ValueError("Model or five gallery vectors differ from the study snapshot")
    if file_digest(archive) != ARCHIVE_SHA:
        raise ValueError("Archive differs from the exact transformed SurvFace study ZIP (see DATA.md)")
    prefix = RUNTIMES.get(tf.__version__)
    if prefix is None:
        raise ValueError("Recorded runtimes: TensorFlow 2.10.1 and 2.16.2")
    model = tf.lite.Interpreter(model_path=str(model_path), num_threads=1)
    model.allocate_tensors()
    in_info, out_info = model.get_input_details()[0], model.get_output_details()[0]
    in_scale, in_zero = in_info["quantization"]
    out_scale, out_zero = out_info["quantization"]
    outputs = []
    selected = {r["member_sha256"] for r in rows}
    with zipfile.ZipFile(archive) as source:
        members = {}
        for info in source.infolist():
            key = hashlib.sha256(info.filename.encode("utf-8")).hexdigest()
            if key in selected:
                members[key] = info
        if set(members) != selected:
            raise ValueError("Archive member index differs from expected inputs")
        for row in rows:
            raw = source.read(members[row["member_sha256"]])
            if hashlib.sha256(raw).hexdigest() != row["image_sha256"]:
                raise ValueError("Image hash mismatch for " + row["case_id"])
            with Image.open(io.BytesIO(raw)) as im:
                if im.mode != "L" or im.size != (96, 96):
                    raise ValueError("Expected a grayscale 96 x 96 source crop")
                gray = np.asarray(im, dtype=np.uint8)
            if not 12 <= gray.mean() <= 243 or gray.std() < 5:
                outputs.append(("", ""))
                continue
            normalized = gray.astype(np.float32) / np.float32(255)
            quantized = np.clip(np.rint(normalized / in_scale + in_zero), -128, 127).astype(np.int8)
            model.set_tensor(in_info["index"], quantized[None, ..., None])
            model.invoke()
            raw_vector = model.get_tensor(out_info["index"])[0]
            vector = ((raw_vector.astype(np.float32) - np.float32(out_zero)) * np.float32(out_scale)).tolist()
            decision = gallery_decision(vector, gallery["entries"], 0.65, 0.025, gallery["model_id"], True)
            outputs.append((decision["candidate_identity_id"], repr(decision["candidate_score"])))
    return prefix, outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Optional locally authorized transformed survface_96.zip")
    parser.add_argument("--repo", type=Path, default=Path.cwd(), help="Cloned repository root (default: current directory)")
    args = parser.parse_args()
    rows = load_ledger()
    for version, prefix in RUNTIMES.items():
        print("TensorFlow", version)
        summarize(rows, prefix)
    if args.archive:
        prefix, measurements = infer_from_archive(args.repo, args.archive, rows)
        mismatches = []
        for row, (candidate, score) in zip(rows, measurements):
            if row[prefix + "_candidate"] != candidate:
                mismatches.append(row["case_id"])
            elif score:
                observed, recorded = float(score), float(row[prefix + "_score"])
                decisions_match = all((observed >= float32(c)) == (recorded >= float32(c)) for c in CUTOFFS)
                if abs(recorded - observed) > 1e-6 or not decisions_match:
                    mismatches.append(row["case_id"])
        if mismatches:
            raise SystemExit(f"Runtime differed from the stored measurements for {len(mismatches)} case(s)."
                             f" First cases: {mismatches[:5]}")
        print("Recomputed all 400 inputs from the exact archive. Candidate IDs and scores agree"
              " with the recorded runtime within 0.000001.")


if __name__ == "__main__":
    main()
