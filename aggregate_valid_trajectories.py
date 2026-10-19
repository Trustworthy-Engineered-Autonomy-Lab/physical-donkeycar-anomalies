#!/usr/bin/env python3
"""Extract trajectory suffixes whose logged frames meet optional conditions.

The default input layout is produced by scripts/run_control_anomaly_trial.py:
    updated_trials/<anomaly>/<session>/runs/<trial>/log.csv

Examples:
  # Command-latency trials passing within two Unity units of (0, 1), moving
  # between 4 and 6 units/s, with a heading from 18 to 36 degrees.
  python3.11 aggregate_valid_trajectories.py \
      --anomaly cmd_latency_probability --x 0 --z 1 --radius 2 \
      --speed-min 4 --speed-max 6 --yaw-min 18 --yaw-max 36 \
      --frames-after 100 --output-dir valid_latency_trajectories

  # Restrict by one of the 304 predefined random start positions.
  python3.11 aggregate_valid_trajectories.py --start-pos 28 --start-pos 34
"""

import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path


REQUIRED_FRAME_FIELDS = {"frame_id", "pos_x", "pos_z", "speed", "yaw"}
MANIFEST_FIELDS = [
    "match_id", "anomaly_type", "severity", "outcome", "start_pos",
    "source_trial_dir", "source_log", "entry_frame_id", "entry_row_index",
    "entry_pos_x", "entry_pos_z", "entry_speed", "entry_yaw",
    "retained_frames", "trajectory_path",
]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=Path("updated_trials"))
    parser.add_argument("--output-dir", type=Path, default=Path("valid_trajectories"))
    parser.add_argument("--anomaly", action="append", help="Keep this anomaly type; repeatable.")
    parser.add_argument("--severity-min", type=float)
    parser.add_argument("--severity-max", type=float)
    parser.add_argument("--outcome", choices=("SAFE", "CRASH"))
    parser.add_argument("--start-pos", type=int, action="append",
                        help="Keep a predefined random start ID (0 through 303); repeatable.")

    parser.add_argument("--x", type=float, help="Unity X coordinate of the region centre.")
    parser.add_argument("--z", type=float, help="Unity Z coordinate of the region centre.")
    parser.add_argument("--radius", type=float,
                        help="Euclidean radius around --x/--z, in Unity position units.")
    parser.add_argument("--speed-min", type=float, help="Inclusive minimum displayed speed.")
    parser.add_argument("--speed-max", type=float, help="Inclusive maximum displayed speed.")
    parser.add_argument("--yaw-min", type=float,
                        help="Inclusive minimum yaw in degrees (supports wraparound ranges).")
    parser.add_argument("--yaw-max", type=float,
                        help="Inclusive maximum yaw in degrees (supports wraparound ranges).")
    parser.add_argument("--min-consecutive", type=int, default=1,
                        help="Matching frames required before an entry is accepted (default: 1).")
    parser.add_argument("--all-entries", action="store_true",
                        help="Extract every later re-entry; default extracts the first per trial.")
    duration = parser.add_mutually_exclusive_group()
    duration.add_argument("--frames-after", type=int,
                          help="Frames to retain from the entry frame; default retains to log end.")
    duration.add_argument("--seconds-after", type=float,
                          help="Seconds to retain from entry, converted using --frame-rate.")
    parser.add_argument("--frame-rate", type=float, default=20.0,
                        help="Logged control-loop frequency for --seconds-after (default: 20).")
    parser.add_argument("--dry-run", action="store_true", help="Report matches without writing files.")
    return parser.parse_args()


def fail(message):
    raise SystemExit(f"error: {message}")


def validate_args(args):
    position_values = (args.x, args.z, args.radius)
    if any(value is not None for value in position_values) and any(value is None for value in position_values):
        fail("--x, --z, and --radius must be supplied together")
    if args.radius is not None and args.radius < 0:
        fail("--radius must be non-negative")
    if args.speed_min is not None and args.speed_max is not None and args.speed_min > args.speed_max:
        fail("--speed-min cannot exceed --speed-max")
    if (args.yaw_min is None) != (args.yaw_max is None):
        fail("--yaw-min and --yaw-max must be supplied together")
    if args.min_consecutive < 1:
        fail("--min-consecutive must be at least 1")
    if args.frames_after is not None and args.frames_after < 1:
        fail("--frames-after must be at least 1")
    if args.seconds_after is not None and args.seconds_after <= 0:
        fail("--seconds-after must be positive")
    if args.frame_rate <= 0:
        fail("--frame-rate must be positive")


def to_float(row, field):
    try:
        return float(row[field])
    except (KeyError, TypeError, ValueError):
        return None


def read_result(trial_dir):
    path = trial_dir / "trial_result.csv"
    if not path.exists():
        return {}
    with path.open(newline="") as source:
        return next(csv.DictReader(source), {})


def trial_matches(result, anomaly_from_path, args):
    anomaly = result.get("anomaly_type", anomaly_from_path)
    if args.anomaly and anomaly not in args.anomaly:
        return False
    if args.outcome and result.get("outcome") != args.outcome:
        return False
    if args.start_pos:
        try:
            if int(result["start_pos"]) not in args.start_pos:
                return False
        except (KeyError, ValueError):
            return False
    if args.severity_min is not None or args.severity_max is not None:
        try:
            severity = float(result["severity"])
        except (KeyError, ValueError):
            return False
        if args.severity_min is not None and severity < args.severity_min:
            return False
        if args.severity_max is not None and severity > args.severity_max:
            return False
    return True


def yaw_matches(yaw, minimum, maximum):
    """Test an inclusive angular interval, including ranges crossing north."""
    if minimum is None:
        return True
    yaw = yaw % 360.0
    minimum %= 360.0
    maximum %= 360.0
    return minimum <= yaw <= maximum if minimum <= maximum else yaw >= minimum or yaw <= maximum


def frame_matches(row, args):
    x, z, speed, yaw = (to_float(row, field) for field in ("pos_x", "pos_z", "speed", "yaw"))
    if None in (x, z, speed, yaw):
        return False
    if args.radius is not None and math.hypot(x - args.x, z - args.z) > args.radius:
        return False
    if args.speed_min is not None and speed < args.speed_min:
        return False
    if args.speed_max is not None and speed > args.speed_max:
        return False
    return yaw_matches(yaw, args.yaw_min, args.yaw_max)


def entry_indices(rows, args):
    """Return starts of matching regions that meet the dwell-frame requirement."""
    entries = []
    index = 0
    while index < len(rows):
        if not frame_matches(rows[index], args):
            index += 1
            continue
        end = index + 1
        while end < len(rows) and frame_matches(rows[end], args):
            end += 1
        if end - index >= args.min_consecutive:
            entries.append(index)
            if not args.all_entries:
                return entries
        index = end
    return entries


def safe_name(value):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value)


def coordinate_name(value):
    """Make a readable, filesystem-safe coordinate component."""
    if value in (None, ""):
        return "NA"
    try:
        return f"{float(value):.4f}".replace("-", "neg").replace(".", "p")
    except (TypeError, ValueError):
        return safe_name(str(value))


def write_slice(path, fields, rows):
    with path.open("w", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    args = parse_args()
    validate_args(args)
    if not args.input_root.is_dir():
        fail(f"input root does not exist: {args.input_root}")

    if args.seconds_after is not None:
        args.frames_after = math.ceil(args.seconds_after * args.frame_rate)
    if not args.dry_run:
        if args.output_dir.exists() and any(args.output_dir.iterdir()):
            fail(f"output directory is not empty: {args.output_dir}; choose a new directory")
        args.output_dir.mkdir(parents=True, exist_ok=True)

    manifest = []
    trial_logs = sorted(args.input_root.glob("**/runs/**/*.csv"))
    for log_path in trial_logs:
        trial_dir = log_path.parent
        anomaly_from_path = log_path.relative_to(args.input_root).parts[0]
        result = read_result(trial_dir)
        if not trial_matches(result, anomaly_from_path, args):
            continue
        with log_path.open(newline="") as source:
            reader = csv.DictReader(source)
            fields = reader.fieldnames or []
            if not REQUIRED_FRAME_FIELDS.issubset(fields):
                print(f"skipping {log_path}: missing required frame fields", file=sys.stderr)
                continue
            rows = list(reader)

        for entry_index in entry_indices(rows, args):
            retained = rows[entry_index:] if args.frames_after is None else rows[entry_index:entry_index + args.frames_after]
            entry = rows[entry_index]
            match_id = len(manifest) + 1
            folder_name = (
                f"aggregated_trajectories_{safe_name(anomaly_from_path)}_"
                f"{coordinate_name(entry['pos_x'])}_"
                f"{coordinate_name(entry['pos_z'])}_{match_id:04d}"
            )
            match_dir = args.output_dir / folder_name
            output_path = match_dir / "trajectory.csv"
            record = {
                "match_id": match_id,
                "anomaly_type": result.get("anomaly_type", anomaly_from_path),
                "severity": result.get("severity", ""),
                "outcome": result.get("outcome", ""),
                "start_pos": result.get("start_pos", ""),
                "source_trial_dir": str(trial_dir),
                "source_log": str(log_path),
                "entry_frame_id": entry["frame_id"],
                "entry_row_index": entry_index,
                "entry_pos_x": entry["pos_x"],
                "entry_pos_z": entry["pos_z"],
                "entry_speed": entry["speed"],
                "entry_yaw": entry["yaw"],
                "retained_frames": len(retained),
                "trajectory_path": str(output_path),
            }
            manifest.append(record)
            if not args.dry_run:
                match_dir.mkdir()
                write_slice(output_path, fields, retained)
                with (match_dir / "metadata.json").open("w") as destination:
                    json.dump(record, destination, indent=2, sort_keys=True)

    if not args.dry_run:
        with (args.output_dir / "trajectory_manifest.csv").open("w", newline="") as destination:
            writer = csv.DictWriter(destination, fieldnames=MANIFEST_FIELDS)
            writer.writeheader()
            writer.writerows(manifest)
        criteria = vars(args).copy()
        criteria["input_root"] = str(args.input_root)
        criteria["output_dir"] = str(args.output_dir)
        with (args.output_dir / "extraction_criteria.json").open("w") as destination:
            json.dump(criteria, destination, indent=2, sort_keys=True)

    action = "would extract" if args.dry_run else "extracted"
    print(f"{action} {len(manifest)} trajectory slice(s) from {len(trial_logs)} logged trial(s)")


if __name__ == "__main__":
    main()
