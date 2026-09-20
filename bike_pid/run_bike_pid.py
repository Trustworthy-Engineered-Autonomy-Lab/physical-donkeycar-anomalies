#!/usr/bin/env python3
"""Run the Mini Monaco bicycle/PID simulation."""

import argparse
from pathlib import Path

try:
    from .simulator import SimulationConfig, simulate
except ImportError:
    from simulator import SimulationConfig, simulate


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    defaults = SimulationConfig()
    parser.add_argument("--output-dir", default="outputs/latest")
    parser.add_argument("--steps", type=int, default=defaults.steps)
    parser.add_argument("--hz", type=float, default=defaults.hz)
    parser.add_argument("--start-index", type=int, default=defaults.start_index)
    parser.add_argument("--pid-p", type=float, default=defaults.pid_p)
    parser.add_argument("--pid-i", type=float, default=defaults.pid_i)
    parser.add_argument("--pid-d", type=float, default=defaults.pid_d)
    parser.add_argument("--pid-throttle", type=float, default=defaults.pid_throttle)
    parser.add_argument("--reference-log", help="Unity log CSV to overlay using elapsed simulation time.")
    return parser


def main():
    args = vars(build_parser().parse_args())
    output_dir = Path(args.pop("output_dir"))
    reference_log = args.pop("reference_log")
    summary = simulate(SimulationConfig(**args), output_dir, reference_log)
    print(f"Frames: {summary['frames']} | Duration: {summary['duration_seconds']:.2f} s")
    print(f"Distance: {summary['total_distance']:.3f} | Laps: {summary['progress_laps']:.3f}")
    print(f"Mean scaled |CTE|: {summary['average_abs_cte_scaled']:.5f}")
    print(f"Results: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
