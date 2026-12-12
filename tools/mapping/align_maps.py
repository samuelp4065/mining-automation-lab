#!/usr/bin/env python3
"""Place a sweep map in the slam_toolbox map, using the ArUco markers both have surveyed.

    python3 tools/mapping/align_maps.py ~/maps/sweep/aruco_map.yaml ~/maps/aruco_map.yaml
    python3 tools/mapping/align_maps.py ~/maps/sweep/aruco_map.yaml ~/maps/aruco_map.yaml \\
        --overlay ~/maps/sweep/align.png       # the sweep's walls drawn on the big map
        --out ~/maps/aruco_map.yaml            # add the markers only the sweep saw
        --waypoints ~/maps/sweep/waypoints.yaml --waypoints-out ~/maps/waypoints.yaml

No ROS: it reads and writes files.

A sweep map (tools/mapping/sweep_map.py) has its origin where the machine was
parked; the big map has its origin wherever slam_toolbox started. A marker
surveyed in both is a point known in both frames, so two or more give the rigid
transform between them: x, y and yaw, no scale, since both are in metres. It is
fitted to the marker positions. The marker yaws and heights are checks.

Nothing is written unless the fit passes:
  * at least 2 shared markers, spread far enough apart (about 1 m) to fix the rotation
  * every shared marker within 15 cm, 6 deg and 8 cm of height of where the fit puts it
A shared marker that fails has moved, was surveyed badly in one of the maps, or
shares its id with a second printed marker.

A marker only the sweep saw is carried over only if its estimated error in the
big map is under 15 cm: half the 0.30 m at which aruco_localizer re-seeds AMCL.
A wrong carried marker would re-seed AMCL to the wrong place again and again,
so markers far from the shared ones, where rotation error grows, are refused
with their estimate. Survey those on the big map directly instead
(tools/navigation/aruco_survey.py --ids N).

Waypoints are goals, not references: all are carried, each with its estimate.
A name that already exists in --waypoints-out is left alone.
"""

import argparse
import math
import shutil
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src" / "excavator_perception"))
sys.path.insert(0, str(REPO / "tools" / "navigation"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

from excavator_perception.aruco_map import MarkerMap  # noqa: E402
from excavator_perception.aruco_survey import (  # noqa: E402
    AMCL_FRAME_NOTE, MapEntry, marker_map_text, write_atomic,
)
import waypoints as wp  # noqa: E402


@dataclass
class AlignConfig:
    min_shared: int = 2
    max_residual_m: float = 0.15
    max_yaw_residual_rad: float = math.radians(6.0)
    max_dz_m: float = 0.08
    # Never trust a marker's position better than this. Each survey passes
    # only stops agreeing within 10 cm, and with two shared markers the fit
    # absorbs most of their disagreement (3 unknowns from 4 numbers).
    marker_sigma_m: float = 0.05
    max_yaw_sigma_rad: float = math.radians(3.0)
    # Half of aruco_localizer's 0.30 m re-seed threshold.
    max_carried_error_m: float = 0.15
    max_size_difference_m: float = 0.002


@dataclass
class SharedMarker:
    id: int
    residual_m: float
    yaw_residual_rad: float
    dz_m: float


@dataclass
class Alignment:
    x: float
    y: float
    yaw: float
    shared: list = field(default_factory=list)
    sigma_m: float = math.nan           # one marker's 2-D position error
    yaw_sigma_rad: float = math.nan
    centroid: tuple = (0.0, 0.0)        # of the shared markers, in the sweep frame
    problems: list = field(default_factory=list)

    @property
    def ok(self):
        return not self.problems

    def apply(self, x, y):
        """Sweep-frame point(s) -> big-map frame."""
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
        return c * x - s * y + self.x, s * x + c * y + self.y

    def error_at(self, x, y):
        """Estimated 2-D error, metres, of a sweep-frame point once carried into the big map.

        Its own survey error, the transform's translation error, and the
        rotation error times its distance from the shared markers.
        """
        d = math.hypot(x - self.centroid[0], y - self.centroid[1])
        n = max(len(self.shared), 1)
        return math.sqrt(self.sigma_m ** 2 * (1.0 + 1.0 / n) + (self.yaw_sigma_rad * d) ** 2)


def fit_rigid_2d(src, dst):
    """(x, y, yaw) of the rotation + translation taking src points onto dst, least squares."""
    src, dst = np.asarray(src, dtype=np.float64), np.asarray(dst, dtype=np.float64)
    sc, dc = src.mean(axis=0), dst.mean(axis=0)
    h = (src - sc).T @ (dst - dc)
    yaw = math.atan2(h[0, 1] - h[1, 0], h[0, 0] + h[1, 1])
    c, s = math.cos(yaw), math.sin(yaw)
    t = dc - np.array([[c, -s], [s, c]]) @ sc
    return float(t[0]), float(t[1]), yaw


def align(src, dst, cfg=None):
    """Alignment taking the sweep's MarkerMap (src) into the big map's (dst). Check .ok."""
    cfg = cfg or AlignConfig()
    problems = []
    if src.placeholder or dst.placeholder:
        problems.append("a placeholder marker map: its positions are made up")
    if src.dictionary != dst.dictionary:
        problems.append(f"dictionaries differ ({src.dictionary} vs {dst.dictionary}): "
                        "the same id is a different marker")
    ids = sorted(set(src.markers) & set(dst.markers))
    for i in ids:
        a, b = src.markers[i].size, dst.markers[i].size
        if abs(a - b) > cfg.max_size_difference_m:
            problems.append(f"marker {i} is {a * 1000:.0f} mm in one map and {b * 1000:.0f} mm "
                            "in the other: two prints with one id?")
    if len(ids) < cfg.min_shared:
        problems.append(
            f"{len(ids)} shared marker{'s' if len(ids) != 1 else ''} {ids}, need "
            f"{cfg.min_shared}. Survey more of the sweep's markers on the big map "
            f"(sweep: {sorted(src.markers)}, big map: {sorted(dst.markers)})")
        return Alignment(math.nan, math.nan, math.nan, problems=problems)

    S = np.array([src.markers[i].xyz[:2] for i in ids])
    D = np.array([dst.markers[i].xyz[:2] for i in ids])
    x, y, yaw = fit_rigid_2d(S, D)
    al = Alignment(x, y, yaw, centroid=tuple(S.mean(axis=0)))
    moved = np.column_stack(al.apply(S[:, 0], S[:, 1]))

    sum_sq = 0.0
    for k, i in enumerate(ids):
        r = float(np.linalg.norm(moved[k] - D[k]))
        sum_sq += r * r
        dyaw = math.remainder(dst.markers[i].yaw - (src.markers[i].yaw + yaw), math.tau)
        dz = dst.markers[i].xyz[2] - src.markers[i].xyz[2]
        al.shared.append(SharedMarker(i, r, dyaw, dz))

    dof = 2 * len(ids) - 3
    al.sigma_m = max(math.sqrt(sum_sq / dof) * math.sqrt(2.0), cfg.marker_sigma_m)
    spread = float(np.sum((S - S.mean(axis=0)) ** 2))
    al.yaw_sigma_rad = (al.sigma_m / math.sqrt(2.0)) / math.sqrt(spread) if spread > 0 else math.inf

    for m in al.shared:
        if m.residual_m > cfg.max_residual_m:
            problems.append(f"marker {m.id} is {m.residual_m * 100:.0f} cm from where the others "
                            "put it: moved since one survey, or surveyed badly in one map")
        if abs(m.yaw_residual_rad) > cfg.max_yaw_residual_rad:
            problems.append(f"marker {m.id} faces {math.degrees(m.yaw_residual_rad):+.0f} deg off "
                            "the fit: turned since one survey, or surveyed badly")
        if abs(m.dz_m) > cfg.max_dz_m:
            problems.append(f"marker {m.id} is {m.dz_m * 100:+.0f} cm higher in the big map: "
                            "moved, or the camera mount (URDF) changed between surveys")
    if al.yaw_sigma_rad > cfg.max_yaw_sigma_rad:
        problems.append(
            f"the shared markers are too close together ({math.sqrt(spread / len(ids)) * 2:.2f} m "
            f"across): rotation good only to +/-{math.degrees(al.yaw_sigma_rad):.1f} deg. "
            "Share markers further apart")
    al.problems = problems
    return al


def carry_markers(src, dst, al, cfg=None, source=""):
    """(entries for the big map, carried [(id, err)], refused [(id, err)])."""
    cfg = cfg or AlignConfig()
    entries = {m.id: MapEntry(m.id, tuple(m.xyz), math.degrees(m.yaw), m.size, "kept")
               for m in dst.markers.values()}
    carried, refused = [], []
    for m in sorted(src.markers.values(), key=lambda m: m.id):
        if m.id in dst.markers:
            continue
        err = al.error_at(m.xyz[0], m.xyz[1])
        if err > cfg.max_carried_error_m:
            refused.append((m.id, err))
            continue
        x, y = al.apply(m.xyz[0], m.xyz[1])
        entries[m.id] = MapEntry(m.id, (float(x), float(y), m.xyz[2]),
                                 math.degrees(m.yaw + al.yaw), m.size,
                                 f"carried from {source}, est. +/-{err * 100:.0f} cm")
        carried.append((m.id, err))
    return [entries[i] for i in sorted(entries)], carried, refused


def carry_waypoints(src_waypoints, al):
    """{name: (Waypoint in the big map, est. error m)}."""
    out = {}
    for name, w in src_waypoints.items():
        x, y = al.apply(w.x, w.y)
        yaw = math.degrees(math.remainder(math.radians(w.yaw_deg) + al.yaw, math.tau))
        out[name] = (wp.Waypoint(float(x), float(y), yaw), al.error_at(w.x, w.y))
    return out


# --------------------------------------------------------------------------
# Picture
# --------------------------------------------------------------------------

@dataclass
class Grid:
    occupied: np.ndarray        # bool, image rows (row 0 = top)
    free: np.ndarray
    resolution: float
    origin: tuple               # (x, y) of the bottom-left corner

    @property
    def height(self):
        return self.occupied.shape[0]

    def pixel(self, x, y):
        """Map points -> (row, col) floats in this image."""
        col = (np.asarray(x) - self.origin[0]) / self.resolution
        row = self.height - (np.asarray(y) - self.origin[1]) / self.resolution
        return row, col


def load_grid(yaml_path):
    """A map_server .yaml + image, as occupied/free masks."""
    yaml_path = Path(yaml_path).expanduser()
    meta = yaml.safe_load(yaml_path.read_text())
    image = yaml_path.parent / meta["image"]
    img = cv2.imread(str(image), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"{image} does not load as an image")
    ox, oy, oyaw = (float(v) for v in meta["origin"])
    if abs(oyaw) > 1e-6:
        raise ValueError(f"{yaml_path}: a rotated origin ({oyaw} rad) is not supported")
    p = img / 255.0 if int(meta.get("negate", 0)) else (255.0 - img) / 255.0
    return Grid(p > float(meta.get("occupied_thresh", 0.65)),
                p < float(meta.get("free_thresh", 0.25)),
                float(meta["resolution"]), (ox, oy))


def overlay_image(src_grid, dst_grid, al, src_markers=None, dst_markers=None, carried=()):
    """BGR picture: the big map in grey, the sweep's coverage tinted and its walls red.

    Walls that line up are the check that matters: markers can agree with each
    other and still sit in the wrong place if both surveys shared a mistake.
    """
    h, w = dst_grid.occupied.shape
    img = np.full((h, w, 3), 190, dtype=np.uint8)
    img[dst_grid.free] = 255
    img[dst_grid.occupied] = 0

    def paint(mask, colour, blend):
        rows, cols = np.nonzero(mask)
        sx = src_grid.origin[0] + (cols + 0.5) * src_grid.resolution
        sy = src_grid.origin[1] + (src_grid.height - rows - 0.5) * src_grid.resolution
        r, c = dst_grid.pixel(*al.apply(sx, sy))
        r, c = np.floor(r).astype(int), np.floor(c).astype(int)
        keep = (r >= 0) & (r < h) & (c >= 0) & (c < w)
        r, c = r[keep], c[keep]
        img[r, c] = (img[r, c] * (1 - blend) + np.array(colour) * blend).astype(np.uint8)

    paint(src_grid.free, (255, 200, 120), 0.35)        # light blue: what the sweep saw
    paint(src_grid.occupied, (0, 0, 255), 1.0)          # red: its walls

    scale = max(1, int(math.ceil(700 / max(1, min(h, w)))))
    img = cv2.resize(img, (w * scale, h * scale), interpolation=cv2.INTER_NEAREST)

    def at(x, y):
        r, c = dst_grid.pixel(x, y)
        return int(round(float(c) * scale)), int(round(float(r) * scale))

    shared = set(src_markers.markers) & set(dst_markers.markers) if src_markers and dst_markers else set()
    for m in (dst_markers.markers.values() if dst_markers else []):
        colour = (0, 160, 0) if m.id in shared else (120, 120, 120)
        cv2.circle(img, at(*m.xyz[:2]), 3 * scale + 2, colour, 2)
        cv2.putText(img, str(m.id), at(m.xyz[0], m.xyz[1]), cv2.FONT_HERSHEY_SIMPLEX,
                    0.4 + 0.1 * scale, colour, 1)
    for mid in carried:
        m = src_markers.markers[mid]
        p = at(*al.apply(m.xyz[0], m.xyz[1]))
        cv2.circle(img, p, 3 * scale + 2, (200, 80, 0), 2)
        cv2.putText(img, str(mid), p, cv2.FONT_HERSHEY_SIMPLEX, 0.4 + 0.1 * scale, (200, 80, 0), 1)
    # The parked spot and the way the chassis faced.
    o = at(*al.apply(0.0, 0.0))
    f = at(*al.apply(0.5, 0.0))
    cv2.arrowedLine(img, o, f, (0, 140, 255), 2, tipLength=0.3)
    return img


# --------------------------------------------------------------------------

def report(al, src_path, dst_path):
    print(f"sweep markers: {src_path}\nbig map markers: {dst_path}\n")
    for m in al.shared:
        print(f"  shared #{m.id:<3d} off by {m.residual_m * 100:4.1f} cm, "
              f"{math.degrees(m.yaw_residual_rad):+5.1f} deg, height {m.dz_m * 100:+4.1f} cm")
    if al.shared and math.isfinite(al.x):
        print(f"\nthe parked spot is at x {al.x:+.3f}  y {al.y:+.3f} in the big map, chassis facing "
              f"{math.degrees(al.yaw):+.1f} deg")
        print(f"rotation good to +/-{math.degrees(al.yaw_sigma_rad):.1f} deg, each marker to "
              f"+/-{al.sigma_m * 100:.0f} cm")
    if al.problems:
        print("\nNOT ALIGNED:\n  " + "\n  ".join(al.problems))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sweep_markers", type=Path, help="the sweep's aruco_map.yaml")
    ap.add_argument("map_markers", type=Path, help="the big map's aruco_map.yaml (surveyed with AMCL)")
    ap.add_argument("--out", type=Path, help="write the big map's markers plus the carried ones here "
                                             "(the old file is kept as .bak)")
    ap.add_argument("--overlay", type=Path, help="write a PNG of the sweep map drawn onto the big map")
    ap.add_argument("--sweep-map", type=Path,
                    help="the sweep's map.yaml (default: next to the sweep markers)")
    ap.add_argument("--map", type=Path, default=Path.home() / "maps" / "pit_map.yaml",
                    help="the big map's .yaml (default ~/maps/pit_map.yaml)")
    ap.add_argument("--waypoints", type=Path, help="waypoints saved on the sweep map")
    ap.add_argument("--waypoints-out", type=Path, help="big-map waypoint file to add them to")
    args = ap.parse_args(argv)
    if bool(args.waypoints) != bool(args.waypoints_out):
        ap.error("--waypoints and --waypoints-out go together")

    src_path, dst_path = args.sweep_markers.expanduser(), args.map_markers.expanduser()
    src, dst = MarkerMap.load(src_path), MarkerMap.load(dst_path)
    al = align(src, dst)
    report(al, src_path, dst_path)
    if not al.ok:
        print("\nnothing written")
        return 1

    entries, carried, refused = carry_markers(src, dst, al, source=str(src_path))
    print()
    for mid, err in carried:
        print(f"  carry   #{mid:<3d} est. +/-{err * 100:.0f} cm")
    for mid, err in refused:
        print(f"  REFUSED #{mid:<3d} est. +/-{err * 100:.0f} cm: too far from the shared markers. "
              f"Survey it on the big map: aruco_survey.py --ids {mid}")
    if not carried and not refused:
        print("  the sweep has no markers the big map lacks")

    if args.overlay:
        sweep_map = (args.sweep_map or src_path.parent / "map.yaml").expanduser()
        img = overlay_image(load_grid(sweep_map), load_grid(args.map.expanduser()), al,
                            src, dst, [mid for mid, _ in carried])
        out = args.overlay.expanduser()
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), img)
        print(f"\nwrote {out}: grey/black the big map, red the sweep's walls, blue what the sweep "
              "saw, orange arrow the parked spot. Check that the walls line up.")

    if args.out and carried:
        out = args.out.expanduser()
        if out.exists():
            shutil.copy2(out, out.with_name(out.name + ".bak"))
        note = AMCL_FRAME_NOTE + (
            "Markers noted 'carried' were surveyed by a sweep and moved into this map by",
            f"{len(al.shared)} shared markers (tools/mapping/align_maps.py).",
        )
        write_atomic(out, marker_map_text(
            entries, dst.dictionary, dst.marker_size or src.marker_size or entries[0].size,
            frame_id=dst.frame_id, written=f"{datetime.now():%Y-%m-%d %H:%M}",
            source="tools/mapping/align_maps.py", frame_note=note))
        print(f"\nwrote {out} ({len(carried)} carried, {len(entries) - len(carried)} kept)")
    elif args.out:
        print("\nno markers to carry: --out not written")

    if args.waypoints:
        existing = wp.load_waypoints(args.waypoints_out)
        print()
        for name, (w, err) in carry_waypoints(wp.load_waypoints(args.waypoints), al).items():
            if name in existing:
                print(f"  waypoint {name}: already in {args.waypoints_out}, left alone")
                continue
            wp.save_waypoint(args.waypoints_out, name, w)
            print(f"  waypoint {name}: x {w.x:+.2f} y {w.y:+.2f} yaw {w.yaw_deg:+.0f}, "
                  f"est. +/-{err * 100:.0f} cm")
    return 0


if __name__ == "__main__":
    sys.exit(main())
