#!/usr/bin/env python3
"""Detect ArUco markers on the live RealSense, in the terminal.

    python3 tools/perception/aruco_detect.py                   # find the dictionary, then watch
    python3 tools/perception/aruco_detect.py --dict DICT_4X4_100 --size 0.02
    python3 tools/perception/aruco_detect.py --once --save /tmp/aruco.png   # one annotated frame
    python3 tools/perception/aruco_detect.py --res 640x480     # what the ROS pipeline sees

No ROS, no display: runs over SSH like depth_cli.py, and answers "does the
camera see my marker, and which dictionary is it?" before anything else is
built on top of it.

Per marker it prints:
    id        the marker id
    px        edge length in pixels. ~20 px is the detection floor; the
              localizer only trusts a lone marker from 60 px up
    depth     distance to the marker from the depth camera (median over the
              square). Independent of the printed size, so it works before
              you have measured the print
    pnp       distance from the marker's shape (needs --size, the black
              square's edge in metres). If depth and pnp disagree, --size is
              wrong
    bearing   degrees off the optical axis, + = left (REP-103)

Without --dict it tries every predefined dictionary on the first frames and
picks the one that finds the most markers. Close dictionaries overlap
(a 4x4 marker can decode in a 4x4_1000 and a 4x4_50 alike); prefer the
smallest one that contains all your ids.
"""

import argparse
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src" / "excavator_perception"))
from excavator_perception.aruco_map import MarkerDetector  # noqa: E402

try:
    import pyrealsense2 as rs
except ImportError:
    sys.exit("pyrealsense2 not found: source ~/ros2_ws/install/setup.bash")

DICTS = [n for n in dir(cv2.aruco) if n.startswith("DICT_")]


def open_camera(width, height):
    pipe, cfg = rs.pipeline(), rs.config()
    cfg.enable_stream(rs.stream.color, width, height, rs.format.bgr8, 30)
    # Depth at its native-ish 848x480; aligned to colour below.
    cfg.enable_stream(rs.stream.depth, 848, 480, rs.format.z16, 30)
    profile = pipe.start(cfg)
    scale = profile.get_device().first_depth_sensor().get_depth_scale()
    intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
    K = np.array([[intr.fx, 0, intr.ppx], [0, intr.fy, intr.ppy], [0, 0, 1]], dtype=np.float64)
    dist = np.array(intr.coeffs[:5], dtype=np.float64)
    return pipe, rs.align(rs.stream.color), scale, K, dist


def grab(pipe, align, scale):
    frames = align.process(pipe.wait_for_frames(5000))
    color, depth = frames.get_color_frame(), frames.get_depth_frame()
    if not color or not depth:
        return None, None
    return np.asanyarray(color.get_data()), np.asanyarray(depth.get_data()) * scale


def marker_depth(depth_m, corners):
    mask = np.zeros(depth_m.shape, np.uint8)
    cv2.fillConvexPoly(mask, corners.astype(np.int32), 1)
    vals = depth_m[(mask > 0) & (depth_m > 0)]
    return float(np.median(vals)) if vals.size >= 5 else None


def pnp_distance(corners, size, K, dist):
    h = size / 2.0
    obj = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]])
    ok, _, t = cv2.solvePnP(obj, corners, K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    if not ok or not np.all(np.isfinite(t)):
        ok, _, t = cv2.solvePnP(obj, corners, K, dist, flags=cv2.SOLVEPNP_IPPE)
    return float(np.linalg.norm(t)) if ok and np.all(np.isfinite(t)) else None


def describe(detections, depth_m, K, dist, size):
    rows = []
    for mid in sorted(detections):
        c = detections[mid]
        px = float(np.mean(np.linalg.norm(c - np.roll(c, 1, axis=0), axis=1)))
        centre = c.mean(axis=0)
        bearing = -math.degrees(math.atan2(centre[0] - K[0, 2], K[0, 0]))
        d = marker_depth(depth_m, c)
        p = pnp_distance(c, size, K, dist) if size else None
        rows.append((mid, px, d, p, bearing))
    return rows


def fmt(rows):
    if not rows:
        return "no markers"
    out = []
    for mid, px, d, p, b in rows:
        s = f"#{mid} {px:4.0f}px"
        s += f" depth {d:.2f}m" if d else " depth  -- "
        if p is not None:
            s += f" pnp {p:.2f}m"
        s += f" {b:+5.1f}deg"
        out.append(s)
    return " | ".join(out)


def pick_dictionary(pipe, align, scale, frames=10):
    print(f"no --dict: trying {len(DICTS)} dictionaries on {frames} frames ...")
    detectors = {n: MarkerDetector(n) for n in DICTS}
    hits = {n: set() for n in DICTS}
    counts = {n: 0 for n in DICTS}
    for _ in range(frames):
        color, _ = grab(pipe, align, scale)
        if color is None:
            continue
        gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
        for n, det in detectors.items():
            found = det.detect(gray)
            counts[n] += len(found)
            hits[n] |= set(found)
    ranked = sorted((n for n in DICTS if counts[n]), key=lambda n: -counts[n])
    if not ranked:
        return None
    for n in ranked[:6]:
        ids = sorted(hits[n])
        shown = ", ".join(map(str, ids[:12])) + (" ..." if len(ids) > 12 else "")
        print(f"  {n:<24} {counts[n]:4d} detections, ids {shown}")
    return ranked[0]


def annotate(color, detections, rows):
    img = color.copy()
    info = {r[0]: r for r in rows}
    for mid, c in detections.items():
        cv2.polylines(img, [c.astype(np.int32)], True, (0, 220, 0), 2)
        cv2.circle(img, tuple(c[0].astype(int)), 4, (0, 0, 255), -1)   # corner 0 (top-left)
        _, px, d, _, _ = info[mid]
        label = f"{mid} {px:.0f}px" + (f" {d:.2f}m" if d else "")
        cv2.putText(img, label, tuple((c[0] + [0, -6]).astype(int)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 0), 2)
    return img


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dict", help="ArUco dictionary, e.g. DICT_5X5_50 (default: auto-detect)")
    ap.add_argument("--size", type=float, help="black-square edge in metres, for the pnp distance")
    ap.add_argument("--res", default="1280x720", help="colour resolution: 640x480, 1280x720, 1920x1080")
    ap.add_argument("--once", action="store_true", help="print one frame and exit")
    ap.add_argument("--save", help="write an annotated image of the last frame here")
    args = ap.parse_args()
    w, h = (int(v) for v in args.res.lower().split("x"))

    pipe, align, scale, K, dist = open_camera(w, h)
    last = None
    try:
        for _ in range(15):                     # let auto-exposure settle
            grab(pipe, align, scale)
        name = args.dict or pick_dictionary(pipe, align, scale)
        if name is None:
            print("no markers found in any dictionary. Is one in view, flat, and well lit?")
            if args.save:
                color, _ = grab(pipe, align, scale)
                cv2.imwrite(args.save, color)
                print(f"saved the frame to {args.save} -- look at what the camera sees")
            return
        print(f"using {name} at {w}x{h} (fx {K[0, 0]:.0f}px)" + ("" if args.dict else
              f"  -- pass --dict {name} next time"))
        det = MarkerDetector(name)
        while True:
            color, depth_m = grab(pipe, align, scale)
            if color is None:
                continue
            found = det.detect(cv2.cvtColor(color, cv2.COLOR_BGR2GRAY))
            rows = describe(found, depth_m, K, dist, args.size)
            last = (color, found, rows)
            if args.once:
                print(fmt(rows))
                break
            sys.stdout.write("\r\033[K" + fmt(rows))
            sys.stdout.flush()
            time.sleep(0.05)
    except KeyboardInterrupt:
        print()
    finally:
        pipe.stop()
        if args.save and last is not None:
            cv2.imwrite(args.save, annotate(*last))
            print(f"saved {args.save}")


if __name__ == "__main__":
    main()
