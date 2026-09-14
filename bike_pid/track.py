"""Self-contained reconstruction of the Mini Monaco centerline and Unity CTE."""

from bisect import bisect_left
import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path


DATA_DIR = Path(__file__).resolve().parent / "data"


@dataclass(frozen=True)
class TrackObservation:
    cte_scaled: float
    cte_unity: float
    nearest_index: int


def _cubic_bezier(p0, p1, p2, p3, t):
    u = 1.0 - t
    return (
        u**3 * p0[0]
        + 3.0 * u * u * t * p1[0]
        + 3.0 * u * t * t * p2[0]
        + t**3 * p3[0],
        u**3 * p0[1]
        + 3.0 * u * u * t * p1[1]
        + 3.0 * u * t * t * p2[1]
        + t**3 * p3[1],
    )


class MiniMonacoTrack:
    """Mini Monaco track nodes in DonkeyCar telemetry coordinates.

    The reconstruction mirrors PathCreator -> PathManager -> TcpCarHandler:
    sample the closed scene Bezier at roughly three nodes per local unit,
    apply the scene transform, invert/rebase the nodes, then divide positions
    by eight for telemetry coordinates.
    """

    def __init__(self, metadata_path=None, control_points_path=None):
        metadata_path = Path(metadata_path or DATA_DIR / "mini_monaco_track.json")
        with metadata_path.open() as handle:
            self.metadata = json.load(handle)

        control_points_path = Path(
            control_points_path or DATA_DIR / self.metadata["control_points_file"]
        )
        with control_points_path.open(newline="") as handle:
            reader = csv.DictReader(handle)
            self.control_points = [
                (float(row["x"]), float(row["z"])) for row in reader
            ]

        if len(self.control_points) < 6 or len(self.control_points) % 3:
            raise ValueError("Closed Bezier control-point count must be a multiple of 3")

        self.nodes = self._build_nodes()
        expected = self.metadata.get("expected_final_nodes")
        if expected is not None and len(self.nodes) != int(expected):
            raise ValueError(
                f"Expected {expected} Mini Monaco nodes, generated {len(self.nodes)}"
            )
        self.length = sum(
            math.dist(self.nodes[index], self.nodes[(index + 1) % len(self.nodes)])
            for index in range(len(self.nodes))
        )

    def _dense_local_curve(self):
        subdivisions = int(self.metadata.get("bezier_subdivisions_per_segment", 2000))
        dense = []
        point_count = len(self.control_points)
        for segment_index in range(point_count // 3):
            segment = (
                self.control_points[segment_index * 3],
                self.control_points[segment_index * 3 + 1],
                self.control_points[segment_index * 3 + 2],
                self.control_points[(segment_index * 3 + 3) % point_count],
            )
            dense.extend(
                _cubic_bezier(*segment, step / subdivisions)
                for step in range(subdivisions)
            )
        dense.append(self.control_points[0])
        return dense

    def _build_nodes(self):
        dense = self._dense_local_curve()
        cumulative = [0.0]
        for first, second in zip(dense, dense[1:]):
            cumulative.append(cumulative[-1] + math.dist(first, second))
        local_length = cumulative[-1]

        def point_at_fraction(fraction):
            target = fraction * local_length
            index = bisect_left(cumulative, target)
            if index <= 0:
                return dense[0]
            if index >= len(dense):
                return dense[-1]
            start_distance = cumulative[index - 1]
            span = cumulative[index] - start_distance
            ratio = 0.0 if span == 0.0 else (target - start_distance) / span
            first, second = dense[index - 1], dense[index]
            return (
                first[0] + ratio * (second[0] - first[0]),
                first[1] + ratio * (second[1] - first[1]),
            )

        scene_scale = float(self.metadata["scene_scale"])
        local_scale = self.metadata["path_creator_local_scale"]
        telemetry_divisor = float(self.metadata["telemetry_position_divisor"])
        # PathCreator intentionally averages lossy x/y/z scale to one uniform scale.
        uniform_scale = (
            scene_scale * sum(float(value) for value in local_scale) / 3.0
        ) / telemetry_divisor
        local_position = self.metadata["path_creator_local_position_xz"]
        translation = (
            scene_scale * float(local_position[0]) / telemetry_divisor,
            scene_scale * float(local_position[1]) / telemetry_divisor,
        )

        precision = float(self.metadata["path_manager_precision"])
        fraction_step = 1.0 / (local_length * precision)
        sampled = []
        fraction = 0.0
        while fraction < 1.0:
            local_x, local_z = point_at_fraction(fraction)
            sampled.append(
                (
                    translation[0] + uniform_scale * local_x,
                    translation[1] + uniform_scale * local_z,
                )
            )
            fraction += fraction_step

        if self.metadata.get("invert_nodes", False):
            # PathManager's inversion loop deliberately excludes original node zero.
            sampled = list(reversed(sampled[1:]))

        marker = self.metadata["start_marker_local_xz"]
        marker_scaled = (
            scene_scale * float(marker[0]) / telemetry_divisor,
            scene_scale * float(marker[1]) / telemetry_divisor,
        )
        start_index = min(
            range(len(sampled)),
            key=lambda index: math.dist(sampled[index], marker_scaled),
        )
        if start_index:
            count = len(sampled)
            # Mirror PathManager's rebase loop, including its duplicate-node skip.
            sampled = [
                sampled[index % count]
                for index in range(start_index, count + start_index)
                if index % count != 0
            ]
        return sampled

    def observe(self, x, z):
        """Reproduce Unity CarPath.GetCrossTrackErr in the x/z plane."""
        nearest_index = min(
            range(len(self.nodes)),
            key=lambda index: (
                (self.nodes[index][0] - x) ** 2
                + (self.nodes[index][1] - z) ** 2
            ),
        )
        start = self.nodes[nearest_index]
        end = self.nodes[(nearest_index + 1) % len(self.nodes)]
        dx = end[0] - start[0]
        dz = end[1] - start[1]
        length_squared = dx * dx + dz * dz
        if length_squared == 0.0:
            return TrackObservation(0.0, 0.0, nearest_index)

        projection = ((x - start[0]) * dx + (z - start[1]) * dz) / length_squared
        projected_x = start[0] + projection * dx
        projected_z = start[1] + projection * dz
        error_x = x - projected_x
        error_z = z - projected_z
        cross_y = dx * error_z - dz * error_x
        sign = -1.0 if cross_y > 0.0 else 1.0
        cte_scaled = math.hypot(error_x, error_z) * sign
        divisor = float(self.metadata["telemetry_position_divisor"])
        return TrackObservation(
            cte_scaled=cte_scaled,
            cte_unity=cte_scaled * divisor,
            nearest_index=nearest_index,
        )

    def heading(self, index):
        """Return track yaw in radians using Unity's yaw/forward convention."""
        previous = self.nodes[(index - 1) % len(self.nodes)]
        following = self.nodes[(index + 1) % len(self.nodes)]
        dx = following[0] - previous[0]
        dz = following[1] - previous[1]
        return math.atan2(dx, dz)

    def offset_position(self, index, lateral_offset=0.0):
        x, z = self.nodes[index % len(self.nodes)]
        yaw = self.heading(index)
        # Right-hand normal for a forward vector (sin(yaw), cos(yaw)).
        return (
            x + lateral_offset * math.cos(yaw),
            z - lateral_offset * math.sin(yaw),
        )
