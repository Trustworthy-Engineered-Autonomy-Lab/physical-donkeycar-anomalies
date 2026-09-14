"""Run the bicycle/PID loop on Mini Monaco and write logs and plots."""

import csv
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path

try:
    from .bike_model import BicycleModel, BicycleState
    from .pid_controller import SimulatorCTEPID
    from .plotting import write_signal_svg, write_trajectory_svg
    from .track import MiniMonacoTrack
except ImportError:  # Also support python3 run_bike_pid.py from this folder.
    from bike_model import BicycleModel, BicycleState
    from pid_controller import SimulatorCTEPID
    from plotting import write_signal_svg, write_trajectory_svg
    from track import MiniMonacoTrack


@dataclass(frozen=True)
class SimulationConfig:
    steps: int = 1500
    hz: float = 20.0
    start_index: int = 98
    pid_p: float = -8.0
    pid_i: float = 0.0
    pid_d: float = -2.0
    pid_throttle: float = 0.1

    @property
    def dt(self):
        return 1.0 / self.hz


def _load_reference(path):
    """Read current Unity logs; omit spawn rows and use elapsed simulation time."""
    rows = []
    with Path(path).open(newline="") as handle:
        for raw in csv.DictReader(handle):
            if not raw.get("sim_time"):
                continue
            row = {key: float(raw[key]) for key in ("sim_time", "pos_x", "pos_z", "cte", "speed")}
            if not all(math.isfinite(value) for value in row.values()):
                raise ValueError("Reference log contains non-finite telemetry")
            if not rows and row["pos_x"] == row["pos_z"] == 0:
                continue
            if rows and row["sim_time"] < rows[-1]["sim_time"]:
                raise ValueError("Reference simulation time moves backwards")
            row["cte_scaled"] = row["cte"] / 8.0
            rows.append(row)
    if not rows:
        raise ValueError("Reference log has no valid simulation samples")
    start_time = rows[0]["sim_time"]
    for row in rows:
        row["sim_time"] -= start_time
    return rows


def simulate(config, output_dir, reference_log=None, bicycle_params=None, track=None):
    if config.steps <= 0 or not math.isfinite(config.hz) or config.hz <= 0:
        raise ValueError("steps and hz must be positive and finite")
    reference = _load_reference(reference_log) if reference_log else []
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    track = track or MiniMonacoTrack()
    index = config.start_index % len(track.nodes)
    state = BicycleState(*track.nodes[index], track.heading(index), 0.0)
    bicycle = BicycleModel(bicycle_params)
    pilot = SimulatorCTEPID(config.pid_p, config.pid_i, config.pid_d, config.pid_throttle)
    rows = []
    progress_nodes = 0
    for frame in range(config.steps):
        observation = track.observe(state.x, state.z)
        steering, throttle = pilot.run(observation.cte_unity, config.dt)
        command = max(-1.0, min(1.0, steering))
        count = len(track.nodes)
        progress_nodes += (observation.nearest_index - index + count // 2) % count - count // 2
        index = observation.nearest_index
        rows.append({
            "frame_id": frame,
            "sim_time": frame * config.dt,
            "pos_x": state.x,
            "pos_z": state.z,
            "yaw": math.degrees(state.yaw) % 360.0,
            "speed": state.speed,
            "cte": observation.cte_unity,
            "cte_scaled": observation.cte_scaled,
            "steering_cmd": steering,
            "steering_act": command,
            "throttle_act": throttle,
            "nearest_track_index": index,
            "progress_laps": progress_nodes / count,
        })
        if frame < config.steps - 1:
            state = bicycle.step(state, command, throttle, config.dt)

    points = [(row["pos_x"], row["pos_z"]) for row in rows]
    summary = {
        "frames": len(rows),
        "duration_seconds": rows[-1]["sim_time"],
        "total_distance": sum(math.dist(a, b) for a, b in zip(points, points[1:])),
        "progress_laps": rows[-1]["progress_laps"],
        "average_abs_cte_scaled": sum(abs(row["cte_scaled"]) for row in rows) / len(rows),
        "maximum_abs_cte_scaled": max(abs(row["cte_scaled"]) for row in rows),
        "steering_saturation_fraction": sum(abs(row["steering_act"]) >= 1.0 - 1e-12 for row in rows) / len(rows),
        "final_state": asdict(state),
        "config": asdict(config),
        "bicycle_params": asdict(bicycle.params),
        "track": {"name": track.metadata["name"], "nodes": len(track.nodes), "length_scaled": track.length},
    }
    if reference_log:
        summary["reference_log"] = str(Path(reference_log).resolve())
    with (output_dir / "run.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    write_trajectory_svg(output_dir / "trajectory.svg", track.nodes, points,
                         [(row["pos_x"], row["pos_z"]) for row in reference])
    write_signal_svg(output_dir / "cte.svg", rows, reference, "cte_scaled", "Cross-track error (scaled Unity units)")
    write_signal_svg(output_dir / "speed.svg", rows, reference, "speed", "Logged / modeled speed")
    return summary
