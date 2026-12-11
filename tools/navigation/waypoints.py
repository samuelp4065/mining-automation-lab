"""Named map poses and goal parsing for nav_goal.py. No ROS, so it tests anywhere.

A waypoint is a pose in the map frame of ONE map: x and y in metres, yaw in
degrees counter-clockwise from map +x (degrees because people edit this file;
radians everywhere past parse_target). Rebuild the map and every waypoint is
in a frame that no longer exists -- re-save them by driving to each one.

    waypoints:
      dump: {x: 1.20, y: -0.40, yaw_deg: 90.0}
      face: {x: 3.00, y: 0.50, yaw_deg: 0.0}
"""

import math
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path

import yaml

DEFAULT_FILE = Path.home() / "maps" / "waypoints.yaml"

#: A name must never parse as a number, or "nav_goal.py 3" would be ambiguous.
_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_-]*$")

#: RViz's "2D Pose Estimate" defaults: 0.5 m in x/y, ~15 deg in yaw. Loose
#: enough that AMCL's particles span a hand-placed guess.
INITIAL_SIGMA_XY_M = 0.5
INITIAL_SIGMA_YAW_DEG = 15.0


@dataclass(frozen=True)
class Waypoint:
    x: float
    y: float
    yaw_deg: float


@dataclass(frozen=True)
class Target:
    """Where to go. yaw_deg None means: face the direction of travel."""
    x: float
    y: float
    yaw_deg: float | None
    name: str | None = None


def validate_name(name):
    if not _NAME.match(name or ""):
        raise ValueError(
            f"waypoint name {name!r} must start with a letter or _ and contain only "
            "letters, digits, _ and - (so it can never be mistaken for a coordinate)")
    return name


def _finite(value, what):
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{what} {value!r} is not a number") from None
    if not math.isfinite(number):
        raise ValueError(f"{what} {value!r} is not finite")
    return number


def load_waypoints(path=DEFAULT_FILE):
    """{name: Waypoint}. A missing file is an empty set; a malformed one raises.

    Falling back to nothing on a parse error would make every saved name
    "unknown" with no hint why, so it is reported instead.
    """
    path = Path(path).expanduser()
    try:
        record = yaml.safe_load(path.read_text())
    except FileNotFoundError:
        return {}
    if record is None:
        return {}
    if not isinstance(record, dict) or not isinstance(record.get("waypoints", {}), dict):
        raise ValueError(f"{path}: expected a top-level 'waypoints:' mapping")
    out = {}
    for name, pose in (record.get("waypoints") or {}).items():
        name = validate_name(str(name))
        if not isinstance(pose, dict):
            raise ValueError(f"{path}: waypoint {name!r} must be a mapping with x, y, yaw_deg")
        try:
            out[name] = Waypoint(
                x=_finite(pose["x"], f"{name}.x"),
                y=_finite(pose["y"], f"{name}.y"),
                yaw_deg=_finite(pose["yaw_deg"], f"{name}.yaw_deg"),
            )
        except KeyError as exc:
            raise ValueError(f"{path}: waypoint {name!r} has no {exc.args[0]}") from None
    return out


def save_waypoint(path, name, waypoint):
    """Add or replace one waypoint, keeping the rest. Returns the old one or None.

    Written to a temporary file and renamed into place, so a crash mid-write
    cannot leave a half-written file that then refuses to load.
    """
    name = validate_name(name)
    path = Path(path).expanduser()
    existing = load_waypoints(path)
    previous = existing.get(name)
    existing[name] = waypoint
    body = {"waypoints": {
        n: {"x": round(w.x, 3), "y": round(w.y, 3), "yaw_deg": round(w.yaw_deg, 1)}
        for n, w in sorted(existing.items())
    }}
    path.parent.mkdir(parents=True, exist_ok=True)
    header = ("# Map-frame poses for tools/navigation/nav_goal.py: metres, degrees CCW from +x.\n"
              "# Valid only for the map they were saved against.\n")
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(header)
            yaml.safe_dump(body, f, default_flow_style=None, sort_keys=False)
        os.replace(tmp, path)
    except BaseException:
        os.unlink(tmp)
        raise
    return previous


def parse_target(tokens, waypoints):
    """Command-line words -> Target.

        ["dump"]            a saved waypoint, with its saved heading
        ["1.5", "0.8"]      x, y in metres; heading = direction of travel
        ["1.5", "0.8", "90"] x, y, and final heading in degrees
    """
    if len(tokens) == 1:
        name = tokens[0]
        if name not in waypoints:
            known = ", ".join(sorted(waypoints)) or "none saved yet"
            raise ValueError(f"no waypoint {name!r} (known: {known})")
        w = waypoints[name]
        return Target(w.x, w.y, w.yaw_deg, name)
    if len(tokens) in (2, 3):
        x = _finite(tokens[0], "x")
        y = _finite(tokens[1], "y")
        yaw = _finite(tokens[2], "yaw") if len(tokens) == 3 else None
        return Target(x, y, yaw)
    raise ValueError("give a waypoint name, or X Y, or X Y YAW_DEG")


def marker_target(marker_x, marker_y, marker_yaw_deg, standoff, angle_deg=0.0, name=None):
    """Stand `standoff` metres out from a wall marker, facing it.

    marker_yaw_deg is the way the printed face points, as in the marker map, so
    the goal lies out along that direction. angle_deg swings the goal round the
    marker, counter-clockwise seen from above: 0 parks straight in front.
    Straight in front is where the localizer trusts a lone marker least (it
    wants >= 25 deg), so use ~35 to arrive where that marker can still fix the pose.

    The distance is from base_footprint (the chassis centre), not the camera.
    """
    if not standoff > 0:
        raise ValueError(f"standoff must be positive, got {standoff}")
    a = math.radians(marker_yaw_deg + angle_deg)
    x = marker_x + standoff * math.cos(a)
    y = marker_y + standoff * math.sin(a)
    return Target(x, y, math.degrees(math.atan2(marker_y - y, marker_x - x)), name)


def heading_deg(x0, y0, x1, y1, min_distance=0.05):
    """Bearing from (x0, y0) to (x1, y1), degrees CCW from +x; None if too close.

    Too close to have a meaningful direction: the caller keeps the current
    heading rather than spinning to face a point it is already standing on.
    """
    dx, dy = x1 - x0, y1 - y0
    if math.hypot(dx, dy) < min_distance:
        return None
    return math.degrees(math.atan2(dy, dx))


def resolve_yaw_deg(target, current_x, current_y, current_yaw_deg):
    """Final heading for a Target, filling in 'direction of travel' when unset."""
    if target.yaw_deg is not None:
        return target.yaw_deg
    bearing = heading_deg(current_x, current_y, target.x, target.y)
    return current_yaw_deg if bearing is None else bearing


def yaw_to_quaternion(yaw_rad):
    """Planar yaw -> (x, y, z, w)."""
    return 0.0, 0.0, math.sin(yaw_rad / 2.0), math.cos(yaw_rad / 2.0)


def quaternion_to_yaw(x, y, z, w):
    """(x, y, z, w) -> yaw in radians, for a frame that only rotates about z."""
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def angle_diff_deg(a, b):
    """Signed smallest difference a - b, in (-180, 180]."""
    d = (a - b) % 360.0
    return d - 360.0 if d > 180.0 else d


def initial_pose_covariance(sigma_xy=INITIAL_SIGMA_XY_M, sigma_yaw_deg=INITIAL_SIGMA_YAW_DEG):
    """Row-major 6x6 covariance for /initialpose: x, y and yaw only."""
    cov = [0.0] * 36
    cov[0] = cov[7] = sigma_xy ** 2
    cov[35] = math.radians(sigma_yaw_deg) ** 2
    return cov
