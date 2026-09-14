"""Dependency-free SVG plots for bike/PID outputs."""

from html import escape
import math


def _finite_points(points):
    return [point for point in points if all(math.isfinite(value) for value in point)]


def write_trajectory_svg(path, track_points, bike_points, actual_points=None):
    track_points = _finite_points(track_points)
    bike_points = _finite_points(bike_points)
    actual_points = _finite_points(actual_points or [])
    all_points = track_points + bike_points + actual_points
    if not all_points:
        return

    width, height, margin = 900, 700, 55
    xs = [point[0] for point in all_points]
    zs = [point[1] for point in all_points]
    min_x, max_x = min(xs), max(xs)
    min_z, max_z = min(zs), max(zs)
    span_x = max(max_x - min_x, 1e-9)
    span_z = max(max_z - min_z, 1e-9)
    scale = min((width - 2 * margin) / span_x, (height - 2 * margin) / span_z)

    def screen(point):
        x = margin + (point[0] - min_x) * scale
        y = height - margin - (point[1] - min_z) * scale
        return x, y

    def polyline(points):
        return " ".join(f"{x:.2f},{y:.2f}" for x, y in map(screen, points))

    content = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="55" y="30" font-family="sans-serif" font-size="20">Mini Monaco bicycle/PID trajectory</text>',
        f'<polyline points="{polyline(track_points + [track_points[0]])}" fill="none" stroke="#8a8a8a" stroke-width="2"/>',
    ]
    if actual_points:
        content.append(
            f'<polyline points="{polyline(actual_points)}" fill="none" stroke="#f28e2b" stroke-width="2.2"/>'
        )
    if bike_points:
        content.append(
            f'<polyline points="{polyline(bike_points)}" fill="none" stroke="#2166d1" stroke-width="2.4"/>'
        )
        start_x, start_y = screen(bike_points[0])
        end_x, end_y = screen(bike_points[-1])
        content.extend(
            [
                f'<circle cx="{start_x:.2f}" cy="{start_y:.2f}" r="5" fill="#2ca02c"/>',
                f'<circle cx="{end_x:.2f}" cy="{end_y:.2f}" r="5" fill="#d62728"/>',
            ]
        )
    content.extend(
        [
            '<line x1="60" y1="665" x2="90" y2="665" stroke="#8a8a8a" stroke-width="2"/><text x="98" y="670" font-family="sans-serif" font-size="14">track centerline</text>',
            '<line x1="245" y1="665" x2="275" y2="665" stroke="#2166d1" stroke-width="2.4"/><text x="283" y="670" font-family="sans-serif" font-size="14">bike + PID</text>',
        ]
    )
    if actual_points:
        content.append(
            '<line x1="390" y1="665" x2="420" y2="665" stroke="#f28e2b" stroke-width="2.2"/><text x="428" y="670" font-family="sans-serif" font-size="14">actual simulator</text>'
        )
    content.append('</svg>')
    path.write_text("\n".join(content))


def write_signal_svg(path, rows, reference, key, title):
    series = [(rows, "#2166d1", "Bicycle + PID"), (reference, "#f28e2b", "Unity + PID")]
    values = [row[key] for data, _, _ in series for row in data]
    end = max(data[-1]["sim_time"] for data, _, _ in series if data)
    low, high = min(0.0, min(values)), max(0.0, max(values))
    padding = max((high - low) * .1, .01)
    low, high = low - padding, high + padding

    def screen(t, value):
        return 65 + t / max(end, 1e-9) * 805, 350 - (value - low) / (high - low) * 280

    content = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="900" height="420" viewBox="0 0 900 420">',
        f'<title>{escape(title)}</title>',
        '<rect width="100%" height="100%" fill="white"/>',
        '<g font-family="sans-serif" fill="#333333">',
        f'<text x="65" y="28" font-size="20">{escape(title)}</text>',
    ]
    for i in range(5):
        t, value = end * i / 4, low + (high - low) * i / 4
        x, y = screen(t, value)
        content.extend([
            f'<line x1="65" y1="{y:.2f}" x2="870" y2="{y:.2f}" stroke="#dddddd"/>',
            f'<text x="57" y="{y+4:.2f}" text-anchor="end" font-size="12">{value:.2f}</text>',
            f'<text x="{x:.2f}" y="375" text-anchor="middle" font-size="12">{t:.1f}</text>',
        ])
    for i, (data, color, label) in enumerate(series):
        if not data:
            continue
        points = " ".join(f"{x:.2f},{y:.2f}" for x, y in (screen(row["sim_time"], row[key]) for row in data))
        dash = ' stroke-dasharray="6,3"' if i else ''
        content.extend([
            f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2"{dash}/>',
            f'<line x1="{65+i*180}" y1="50" x2="{95+i*180}" y2="50" stroke="{color}" stroke-width="2"{dash}/>',
            f'<text x="{102+i*180}" y="54" font-size="13">{label}</text>',
        ])
    content.append('<text x="465" y="406" text-anchor="middle" font-size="14">Elapsed simulation time (s)</text></g></svg>')
    path.write_text("\n".join(content))
