# Mini Monaco bicycle + PID

A standalone, standard-library simulation: observe track CTE, run PID, clamp
steering to [-1, 1], and advance the bicycle model. Steering is immediate.
The Mini Monaco centerline and signed CTE reconstruction match the Unity track.

## Run

From this folder:

```bash
python3 run_bike_pid.py
python3 run_bike_pid.py --steps 1583 --reference-log /path/to/Unity/log_0.csv
```

Defaults: start node 98, 20 Hz, 1,500 samples, P=-8, I=0, D=-2, throttle=0.1.
Use `--help` for PID, rate, start-node, duration (`--steps`), and output options.
From the parent directory, `python3 -m bike_pid.run_bike_pid` also works.

## Outputs

Under `--output-dir` (default `outputs/latest`):

- `run.csv`: time, position, yaw, speed, CTE, controls, and track progress.
- `summary.json`: metrics, final state, and all model/run settings.
- `trajectory.svg`, `cte.svg`, `speed.svg`: path and signal plots, with Unity
  overlays when `--reference-log` is supplied.

Unity references need `sim_time`, `pos_x`, `pos_z`, `cte`, and `speed` columns.
Plots use elapsed simulation time from each run's first valid sample. Spawn
rows are skipped; no frame-index matching or time warping is performed.
CTE and positions use Unity world units divided by eight; `cte` retains raw
Unity CTE and `cte_scaled` is divided by eight. Bicycle position advances at
0.9 times its modeled speed. PID uses a fixed timestep, unlike Unity's wall time.

## Scope

Runs finish after the requested samples. There is no collision/contact model,
CTE-based crash label, delay, anomaly emulation, or steering smoothing.
The speed equation is unchanged. The model uses the clamped steering command
directly; the nonlinear steering saturation calculation is currently bypassed.
`BicycleParams` can be passed to `simulate` for calibration, but its retained
`steering_saturation` field currently has no effect. Unused heading modes,
zero-bias parameters, start/steering offset options, and PID debug state were removed.

Settings now live only in `summary.json`; duplicate `model_params.json`,
`summary.csv`, frame-index comparison exports, and placeholder telemetry
columns are no longer generated. Historical results in `outputs/` are preserved.
Distance and final state cover the logged time window; progress is signed laps
from the chosen start, rather than crossings of node zero.

## Tests

```bash
python3 -m unittest discover -s tests -v
```
