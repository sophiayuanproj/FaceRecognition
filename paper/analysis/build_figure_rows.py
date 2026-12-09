"""Rebuild the project site's figure 03–05 source table. Uses only Python's standard library."""

import csv
from fractions import Fraction
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "paper" / "data"
OUTPUT = ROOT / "docs" / "assets" / "data" / "figure-rows.csv"
ARMS = ("fixed-small", "scene-gated-small")
SEGMENTS = ("far-outdoor", "hallway-approach-medium", "hallway-approach-near", "far-wet-lens")
ROUTES = ("compact_int8", "large_int8", "large_float")
FIELDS = ("figure", "series", "condition", "metric", "value", "unit", "exact_value", "calculation",
          "minimum", "maximum", "block_or_seed_order", "input_values_in_order",
          "source_file", "source_lines_in_order", "source_fields")


def read_rows(filename):
    with (DATA / filename).open(newline="") as stream:
        return [(line, row) for line, row in enumerate(csv.DictReader(stream), start=2)]


def column(rows, key):
    return [row[key] for _, row in rows]


def joined(items):
    return " ".join(map(str, items))


def display(value):
    if value is None:
        return ""
    return f"{float(value):.9f}".rstrip("0").rstrip(".")


def record(figure, series, condition, metric, value, unit, calculation, raw, file, rows,
           fields, order="planned_block", low=None, high=None):
    return (figure, series, condition, metric, display(value), unit,
            "" if value is None else str(Fraction(value)), calculation, display(low), display(high),
            joined(column(rows, order)), joined(raw), f"paper/data/{file}",
            joined(line for line, _ in rows), fields)


def episode_rows():
    file = "qualified-episodes.csv"
    source = read_rows(file)
    for segment in SEGMENTS:
        for arm in ARMS:
            rows = [(line, r) for line, r in source if r["arm"] == arm and r["id"] == segment]
            assert column(rows, "planned_block") == [f"B{i:02}" for i in range(1, 11)]
            matched = [int(value) for value in column(rows, "matched_faces")]
            delay_ms = column(rows, "first_matched_face_ms")
            assert all((count > 0) == bool(ms) for count, ms in zip(matched, delay_ms))
            hits = sum(value > 0 for value in matched)
            yield record("03", segment, arm, "matched episodes", hits, "episodes",
                         f"{hits}/{len(rows)} scheduled episodes had one or more matched faces",
                         matched, file, rows, "id arm planned_block matched_faces")
            delay_s = [Fraction(value) / 1000 for value in delay_ms if value]
            yield record("03", segment, arm, "median time to first match", median(delay_s) if hits else None,
                         "s", f"Median of {hits}/{len(rows)} matched episodes. Inputs in ms. NA = missed episode.",
                         [value or "NA" for value in delay_ms], file, rows,
                         "id arm planned_block matched_faces first_matched_face_ms",
                         low=min(delay_s, default=None), high=max(delay_s, default=None))


def workload_rows():
    file = "qualified-arms.csv"
    source = read_rows(file)
    for field in ("detector_calls", "identity_runs"):
        reference_rows = [(line, r) for line, r in source if r["arm"] == ARMS[0]]
        baseline = sum(map(int, column(reference_rows, field)))
        for arm in ARMS:
            rows = [(line, r) for line, r in source if r["arm"] == arm]
            assert column(rows, "planned_block") == [f"B{i:02}" for i in range(1, 11)]
            values = list(map(int, column(rows, field)))
            count = sum(values)
            reduction = Fraction(100 * (baseline - count), baseline)
            formula = (f"{count}/{baseline} = {display(100 * Fraction(count, baseline))}% of fixed; "
                       f"{baseline} - {count} = {baseline - count} calls saved ({display(reduction)}% reduction). "
                       f"Fixed baseline source lines: {joined(line for line, _ in reference_rows)}.")
            yield record("04", field, arm, "total calls", count, "calls", formula, values,
                         file, rows, f"arm planned_block {field}")


def recognition_rows():
    file = "host-recognition-roots.csv"
    source = read_rows(file)
    for route in ROUTES:
        rows = [(line, r) for line, r in source if r["route"] == route]
        assert len(rows) == len(set(column(rows, "seed"))) == 10
        for field, denominator in (("correct_known_acceptance", "known_crops"), ("unknown_fpir", "unknown_crops")):
            denominators = list(map(int, column(rows, denominator)))
            assert len(set(denominators)) == 1
            rates = list(map(Fraction, column(rows, field)))
            events = [round(rate * size) for rate, size in zip(rates, denominators)]
            assert all(abs(rate * size - count) < Fraction(1, 10**9)
                       for rate, size, count in zip(rates, denominators, events))
            pcts = [Fraction(100 * count, size) for count, size in zip(events, denominators)]
            mean = sum(pcts) / len(pcts)
            formula = (f"Mean across {len(rows)} seeds using the same {denominators[0]} crops per seed. "
                       f"Equivalent to 100 × {sum(events)}/{sum(denominators)} crop decisions. "
                       "Inputs are event counts reconstructed from the source rates and crop counts.")
            yield record("05", route, "historical SurvFace crops", field, mean, "%", formula,
                         events, file, rows, f"route seed {denominator} {field}", order="seed",
                         low=min(pcts), high=max(pcts))


if __name__ == "__main__":
    with OUTPUT.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(FIELDS)
        writer.writerows(episode_rows())
        writer.writerows(workload_rows())
        writer.writerows(recognition_rows())
