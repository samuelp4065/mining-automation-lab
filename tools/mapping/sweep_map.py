#!/usr/bin/env python3
"""Map from one parked spot by swinging the cab: no tracks, no SLAM.  THIS SWINGS THE CAB.

    ros2 launch excavator_bringup sweep_mapping.launch.py     # camera, TF, full-circle /scan
    python3 tools/mapping/sweep_map.py --plan                 # list the stops; nothing moves
    python3 tools/mapping/sweep_map.py --size 0.148           # sweep, then write ~/maps/sweep/

The camera rides on the cab, so turning the cab turns the camera. The machine
does not move, so the parked spot is the map's origin (+x = the chassis front),
and TF gets the camera's angle from the swingdrive's encoder. At each stop the
cab stands still while the scan and the ArUco markers are recorded, then moves
on. At the end it goes back to the angle it started at.

Writes, into --out (default ~/maps/sweep/):
    map.pgm, map.yaml   for map_server: navigation.launch.py map:=~/maps/sweep/map.yaml
    aruco_map.yaml      markers that passed the survey's checks, in the same frame
    sweep.yaml          what was done: stops, swing angles, rays, markers
All of them are rewritten together. A sweep from another spot is another frame,
so nothing from an earlier sweep is kept.

Markers get the same checks as tools/navigation/aruco_survey.py: >= 60 px,
>= 25 deg off head-on, and two stops that agree. Here the two stops are two
swing angles. That is why the default step (20 deg) is under a third of the
camera's ~69 deg: every marker falls in at least three stops. The default sweep
is 300 deg centred in the swing limits (drive_config.SWING_LIMITS_COUNTS),
which with that field of view closes the circle. From one spot a
marker is only ever seen from one direction, so hang markers where this spot
sees them 25-60 deg off head-on, within ~2 m (a 15 cm marker needs 60 px).

Ctrl-C, or a cab that stops short, holds the cab where it is and writes
nothing: a sweep map is always a whole sweep.

Afterwards, align it with the slam_toolbox map: tools/mapping/align_maps.py.
"""

import argparse
import collections
import math
import sys
import time
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src" / "excavator_perception"))
sys.path.insert(0, str(REPO / "src" / "excavator_control"))

import numpy as np  # noqa: E402
import rclpy  # noqa: E402
import yaml  # noqa: E402
from cv_bridge import CvBridge  # noqa: E402
from nav_msgs.msg import OccupancyGrid  # noqa: E402
from rclpy.duration import Duration  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data  # noqa: E402
from rclpy.signals import SignalHandlerOptions  # noqa: E402
from rclpy.time import Time  # noqa: E402
from sensor_msgs.msg import CameraInfo, Image, JointState, LaserScan  # noqa: E402
from std_msgs.msg import Float64  # noqa: E402
from tf2_ros import Buffer, TransformException, TransformListener  # noqa: E402

from excavator_control.drive_config import SWING_COUNTS_PER_DEG, SWING_LIMITS_COUNTS  # noqa: E402
from excavator_perception.aruco_map import MarkerDetector, MarkerMap, matrix_from_quaternion  # noqa: E402
from excavator_perception.aruco_survey import (  # noqa: E402
    MapEntry, MarkerSurvey, SurveyConfig, marker_map_text, write_atomic,
)
from excavator_perception.sweep_map import SweepConfig, SweepGrid, sweep_stops  # noqa: E402

DEFAULT_OUT = Path.home() / "maps" / "sweep"
EXAMPLE_MAP = REPO / "src" / "excavator_perception" / "config" / "aruco_map.yaml"

SWEEP_FRAME_NOTE = (
    "Positions are in the frame of ONE sweep map: base_footprint where the machine",
    "was parked for the sweep (+x = the chassis front). Move the machine and these",
    "mean nothing. tools/mapping/align_maps.py carries them into another map.",
)

#: The colour camera's horizontal field of view; the cloud, and so /scan, is cut to it.
CAMERA_FOV_DEG = 69.0
#: Swing span whose views close the circle with a little overlap.
FULL_VIEW_SPAN_DEG = 300.0

#: The cab has arrived once it is this close to the target and holding still.
ARRIVED_RAD = math.radians(2.0)
STEADY_WINDOW_S = 0.7
STEADY_RAD = math.radians(0.2)
#: Holding still this long short of the target means it is not getting there.
STALL_S = 4.0
MOVE_TIMEOUT_S = 120.0
#: The cab may creep this much during a stop before the stop is thrown out.
MAX_DRIFT_RAD = math.radians(0.5)
JOINT_STALE_S = 1.0


class SweepAbort(Exception):
    pass


class Sweep(Node):
    def __init__(self, args, survey, detector):
        super().__init__("sweep_map")
        self.args = args
        self.survey = survey
        self.detector = detector
        self.ids = set(args.ids) if args.ids else None
        self.bridge = CvBridge()
        self.K = self.dist = None

        self.swing = None                       # latest measured swing_joint, radians
        self.swing_at = 0.0                     # monotonic time of that reading
        self.history = collections.deque()      # (monotonic, radians)
        self.scan = None                        # the latest LaserScan, for its geometry

        self.collecting = False
        self.collect_after_ns = 0
        self.frames = []                        # this stop's ranges
        self.stop_swing = []                    # swing readings during this stop
        self.images = 0
        self.tf_misses = 0
        self.seen = collections.Counter()       # marker id -> frames this stop

        self.tf_buffer = Buffer()
        # TF on its own node and thread, as in aruco_survey.py: the lookup waits
        # inside an image callback, while this node's executor is busy.
        self.tf_listener = TransformListener(self.tf_buffer, None, spin_thread=True)

        self.command_pub = self.create_publisher(Float64, args.command_topic, 10)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             reliability=ReliabilityPolicy.RELIABLE)
        self.map_pub = self.create_publisher(OccupancyGrid, "sweep_map", latched)
        self.create_subscription(JointState, args.joint_topic, self._on_joint, 20)
        self.create_subscription(LaserScan, args.scan_topic, self._on_scan, qos_profile_sensor_data)
        if detector is not None:
            self.create_subscription(CameraInfo, args.info_topic, self._on_info, qos_profile_sensor_data)
            self.create_subscription(Image, args.image_topic, self._on_image, qos_profile_sensor_data)

    # ---- callbacks ---------------------------------------------------------

    def _on_joint(self, msg):
        if "swing_joint" not in msg.name:
            return
        a = float(msg.position[msg.name.index("swing_joint")])
        now = time.monotonic()
        self.swing, self.swing_at = a, now
        self.history.append((now, a))
        while self.history and now - self.history[0][0] > 2.0:
            self.history.popleft()
        if self.collecting:
            self.stop_swing.append(a)

    def _fresh(self, stamp):
        return Time.from_msg(stamp).nanoseconds >= self.collect_after_ns

    def _on_scan(self, msg):
        self.scan = msg
        if self.collecting and self._fresh(msg.header.stamp):
            if not self.frames or len(msg.ranges) == len(self.frames[0]):
                self.frames.append(np.asarray(msg.ranges, dtype=np.float64))

    def _on_info(self, msg):
        self.K = np.array(msg.k, dtype=np.float64).reshape(3, 3)
        self.dist = np.array(msg.d, dtype=np.float64)

    def _on_image(self, msg):
        if not self.collecting or self.K is None or not self._fresh(msg.header.stamp):
            return
        try:
            tf = self.tf_buffer.lookup_transform(
                self.args.frame, msg.header.frame_id, Time.from_msg(msg.header.stamp),
                Duration(seconds=0.2))
        except TransformException:
            self.tf_misses += 1
            return
        t, q = tf.transform.translation, tf.transform.rotation
        T = matrix_from_quaternion(q.x, q.y, q.z, q.w, (t.x, t.y, t.z))
        found = self.detector.detect(self.bridge.imgmsg_to_cv2(msg, desired_encoding="mono8"))
        if self.ids is not None:
            found = {i: c for i, c in found.items() if i in self.ids}
        self.survey.add(found, T, self.K, self.dist)
        self.seen.update(found.keys())
        self.images += 1

    # ---- the cab -----------------------------------------------------------

    def command(self, radians):
        self.command_pub.publish(Float64(data=float(radians)))

    def hold(self):
        """Stop the cab where it is: send it to the angle it last reported."""
        if self.swing is not None:
            self.command(self.swing)

    def steady(self):
        now = time.monotonic()
        recent = [a for t, a in self.history if now - t <= STEADY_WINDOW_S]
        if len(recent) < 5 or now - self.history[0][0] < STEADY_WINDOW_S:
            return False
        return max(recent) - min(recent) <= STEADY_RAD

    def check_joint_fresh(self):
        if time.monotonic() - self.swing_at > JOINT_STALE_S:
            raise SweepAbort(f"no swing_joint on {self.args.joint_topic} for over "
                             f"{JOINT_STALE_S:.0f} s: joint_state_bridge stopped?")

    def begin_stop(self):
        self.frames, self.stop_swing = [], []
        self.images = self.tf_misses = 0
        self.seen = collections.Counter()
        self.collect_after_ns = self.get_clock().now().nanoseconds
        self.collecting = True

    def publish_grid(self, grid):
        msg = OccupancyGrid()
        msg.header.frame_id = self.args.frame
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.info.resolution = float(grid.cfg.resolution)
        msg.info.width, msg.info.height = grid.width, grid.height
        msg.info.origin.position.x, msg.info.origin.position.y = map(float, grid.origin)
        msg.info.origin.orientation.w = 1.0
        msg.data = grid.occupancy().tolist()
        self.map_pub.publish(msg)


# --------------------------------------------------------------------------
# Steps
# --------------------------------------------------------------------------

def spin_for(node, seconds):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        rclpy.spin_once(node, timeout_sec=0.05)


def move_to(node, deg):
    """Command the cab to deg and wait until it is there and still."""
    target = math.radians(deg)
    node.command(target)
    start = time.monotonic()
    short_since = None
    while True:
        rclpy.spin_once(node, timeout_sec=0.05)
        node.check_joint_fresh()
        now = time.monotonic()
        if node.steady():
            if abs(node.swing - target) <= ARRIVED_RAD:
                return
            short_since = short_since or now
            if now - short_since > STALL_S:
                raise SweepAbort(
                    f"the cab stopped at {math.degrees(node.swing):+.1f} deg, short of "
                    f"{deg:+.1f}: blocked, or joint_state_bridge refused the target (its log "
                    "says which)")
        else:
            short_since = None
        if now - start > MOVE_TIMEOUT_S:
            raise SweepAbort(f"the cab took over {MOVE_TIMEOUT_S:.0f} s to reach {deg:+.1f} deg")


def record_stop(node, grid, args):
    """Stand still, collect scans and markers, add the stop to the grid. Returns its record."""
    spin_for(node, args.settle)
    node.begin_stop()
    try:
        spin_for(node, args.dwell)
    finally:
        node.collecting = False
    if node.stop_swing and max(node.stop_swing) - min(node.stop_swing) > MAX_DRIFT_RAD:
        raise SweepAbort("the cab moved during the stop (it should be holding still)")
    if len(node.frames) < 3:
        raise SweepAbort(f"only {len(node.frames)} scans in {args.dwell:.0f} s on "
                         f"{args.scan_topic}: is pointcloud_to_laserscan running?")
    rays = grid.add_stop(node.frames, node.scan.angle_min, node.scan.angle_increment)
    node.publish_grid(grid)
    measured = math.degrees(float(np.mean(node.stop_swing))) if node.stop_swing else math.nan
    return {"swing_deg": round(measured, 2), "scans": len(node.frames), "rays": rays,
            "images": node.images, "markers": sorted(int(i) for i in node.seen)}


def preflight(node, args, want_markers):
    """Wait for everything the sweep needs; exit with what is missing."""
    end = time.monotonic() + args.wait
    while time.monotonic() < end:
        rclpy.spin_once(node, timeout_sec=0.1)
        ready = (node.swing is not None and node.scan is not None
                 and node.count_subscribers(args.command_topic) > 0
                 and (node.K is not None or not want_markers))
        if ready:
            break
    missing = []
    if node.swing is None:
        missing.append(f"no swing_joint on {args.joint_topic} (joint_state_bridge)")
    if node.count_subscribers(args.command_topic) == 0:
        missing.append(f"nothing listens on {args.command_topic} (joint_state_bridge)")
    if node.scan is None:
        missing.append(f"no {args.scan_topic} (camera or pointcloud_to_laserscan)")
    if want_markers and node.K is None:
        missing.append(f"no {args.info_topic} (camera)")
    if missing:
        sys.exit("not ready after {:.0f} s:\n  {}\nStart: ros2 launch excavator_bringup "
                 "sweep_mapping.launch.py".format(args.wait, "\n  ".join(missing)))

    scan = node.scan
    if scan.header.frame_id != args.frame:
        sys.exit(f"{args.scan_topic} is in {scan.header.frame_id}, not {args.frame}: the rays "
                 "would start in the wrong place")
    if scan.angle_min > -math.pi + 0.05 or scan.angle_max < math.pi - 0.05:
        sys.exit(f"{args.scan_topic} covers only {math.degrees(scan.angle_min):.0f}.."
                 f"{math.degrees(scan.angle_max):.0f} deg. Start sweep_mapping.launch.py, "
                 "which cuts it to the full circle: the forward half loses the camera once "
                 "the cab swings past ~50 deg.")


def swing_limits_deg():
    low, high = SWING_LIMITS_COUNTS
    return low / SWING_COUNTS_PER_DEG, high / SWING_COUNTS_PER_DEG


def check_in_limits(degrees, what):
    """Refuse angles outside the swing limits rather than clamp them, as joint_state_bridge does."""
    low, high = swing_limits_deg()
    bad = [d for d in degrees if not low <= d <= high]
    if bad:
        raise SystemExit(f"{what} {', '.join(f'{d:+.0f}' for d in bad)} deg is outside the swing "
                         f"limits {low:+.0f}..{high:+.0f} deg (drive_config.SWING_LIMITS_COUNTS)")


def default_sweep(low, high):
    """(from, to): FULL_VIEW_SPAN_DEG centred in the swing limits, or all of them if narrower."""
    if high - low >= FULL_VIEW_SPAN_DEG:
        mid = (low + high) / 2.0
        return mid + FULL_VIEW_SPAN_DEG / 2.0, mid - FULL_VIEW_SPAN_DEG / 2.0
    return high, low


def camera_heading_deg(T_map_cam):
    """Which way the optical axis points in the map, degrees CCW from +x."""
    z = T_map_cam[:3, 2]
    return math.degrees(math.atan2(z[1], z[0]))


# --------------------------------------------------------------------------
# Writing
# --------------------------------------------------------------------------

def solve_markers(survey, args):
    if survey is None:
        return [], []
    results = [survey.solve(mid, args.size) for mid in survey.marker_ids()]
    print()
    if not results:
        print("no markers seen")
    for r in results:
        if r.ok:
            x, y, z = r.xyz
            print(f"marker {r.id}: x {x:+.3f}  y {y:+.3f}  z {z:.3f}  yaw "
                  f"{math.degrees(r.yaw):+.1f} deg   ({r.note()})")
        else:
            print(f"marker {r.id}: NOT WRITTEN: {'; '.join(r.problems)}")
        for s in r.stops:
            heading = camera_heading_deg(survey.stops[s.stop])
            print(f"    camera at {heading:+6.1f} deg: {s.frames} frames, {s.range_m:.1f} m, "
                  f"{math.degrees(s.view_angle_rad):.0f} deg off head-on, {s.marker_px:.0f} px, "
                  f"reprojection {s.reprojection_px:.2f} px -> {s.rejected or 'used'}")
    return results, [r for r in results if r.ok]


def write_outputs(args, grid, stops, start_deg, dictionary, good):
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    when = f"{datetime.now():%Y-%m-%d %H:%M}"
    pgm, map_yaml = grid.write(out / "map")

    markers = out / "aruco_map.yaml"
    if good:
        entries = [MapEntry(r.id, tuple(r.xyz), math.degrees(r.yaw), r.size, r.note()) for r in good]
        write_atomic(markers, marker_map_text(
            entries, dictionary, args.size, frame_id="map", written=when,
            source="tools/mapping/sweep_map.py", frame_note=SWEEP_FRAME_NOTE))
    elif markers.exists():
        markers.unlink()            # from an earlier sweep: another spot, another frame

    free, occ, unknown = grid.counts()
    record = {
        "written": when,
        "frame": "map = base_footprint at the parked spot, +x the chassis front",
        "start_swing_deg": round(start_deg, 2),
        "resolution": grid.cfg.resolution,
        "cells": {"free": free, "occupied": occ, "unknown": unknown},
        "markers_written": [r.id for r in good],
        "marker_size": args.size,
        "dictionary": dictionary,
        "stops": stops,
    }
    write_atomic(out / "sweep.yaml", "# Written by tools/mapping/sweep_map.py\n"
                 + yaml.safe_dump(record, sort_keys=False, default_flow_style=None))
    print(f"\nwrote {map_yaml} ({free} free, {occ} occupied cells)"
          + (f" and {len(good)} marker(s) to {markers}" if good else ", no markers"))
    print(f"use it:   ros2 launch excavator_bringup navigation.launch.py map:={map_yaml}"
          + (f" aruco_map:={markers}" if good else ""))
    print("align it: python3 tools/mapping/align_maps.py "
          f"{markers if good else '<sweep markers>'} ~/maps/aruco_map.yaml")


# --------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--size", type=float,
                    help="edge of the printed BLACK square in metres, measured with a ruler")
    ap.add_argument("--no-markers", action="store_true", help="map only, no ArUco survey")
    ap.add_argument("--dict", help="ArUco dictionary (default: the example map's, which "
                                   "make_aruco_markers.py printed)")
    ap.add_argument("--ids", type=int, nargs="+", help="survey only these marker ids")
    ap.add_argument("--from-deg", type=float,
                    help="one end of the sweep, degrees, + = left (default: 300 deg centred in "
                         "the swing limits, which with the camera's ~69 deg sees the whole circle)")
    ap.add_argument("--to-deg", type=float, help="the other end of the sweep")
    ap.add_argument("--step-deg", type=float, default=20.0, help="largest swing step (default 20)")
    ap.add_argument("--settle", type=float, default=1.0,
                    help="seconds to wait at a stop before recording (default 1)")
    ap.add_argument("--dwell", type=float, default=3.0, help="seconds recorded per stop (default 3)")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help=f"output directory (default {DEFAULT_OUT})")
    ap.add_argument("--resolution", type=float, default=SweepConfig.resolution)
    ap.add_argument("--no-return", action="store_true", help="leave the cab at the last stop")
    ap.add_argument("--plan", action="store_true", help="print the stops and exit; nothing moves")
    ap.add_argument("--yes", action="store_true", help="start without asking")
    ap.add_argument("--wait", type=float, default=15.0, help="seconds to wait for topics at start")
    ap.add_argument("--frame", default="base_footprint")
    ap.add_argument("--scan-topic", default="/scan")
    ap.add_argument("--joint-topic", default="/joint_states")
    ap.add_argument("--command-topic", default="/swing/command")
    ap.add_argument("--image-topic", default="/camera/camera/color/image_raw")
    ap.add_argument("--info-topic", default="/camera/camera/color/camera_info")
    args = ap.parse_args(argv)
    args.out = args.out.expanduser()

    low, high = swing_limits_deg()
    if (args.from_deg is None) != (args.to_deg is None):
        ap.error("--from-deg and --to-deg go together")
    if args.from_deg is None:
        args.from_deg, args.to_deg = default_sweep(low, high)
    stops = sweep_stops(args.from_deg, args.to_deg, args.step_deg)
    check_in_limits(stops, "stop")
    seen = min(360.0, abs(args.to_deg - args.from_deg) + CAMERA_FOV_DEG)
    print(f"{len(stops)} stops: " + " ".join(f"{d:+.0f}" for d in stops)
          + f" deg (swing limits {low:+.0f}..{high:+.0f})")
    if seen < 360.0:
        print(f"the camera will see {seen:.0f} of 360 deg: the rest of the map stays unknown")
    if args.plan:
        return 0

    want_markers = not args.no_markers
    if want_markers:
        if args.size is None:
            ap.error("--size is required for the marker survey (the black square's edge in "
                     "metres, measured on the print), or pass --no-markers")
        if not 0.02 <= args.size <= 1.0:
            ap.error(f"--size {args.size} m is not a marker size: give metres, e.g. 0.148")
    dictionary = args.dict or MarkerMap.load(EXAMPLE_MAP).dictionary
    survey = MarkerSurvey(SurveyConfig()) if want_markers else None
    detector = MarkerDetector(dictionary) if want_markers else None

    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)     # keep KeyboardInterrupt
    node = Sweep(args, survey, detector)
    code = 1
    try:
        preflight(node, args, want_markers)
        start_deg = math.degrees(node.swing)
        check_in_limits([start_deg], "the cab is at")
        if abs(start_deg - stops[-1]) < abs(start_deg - stops[0]):
            stops.reverse()             # start at the nearer end
        cfg = SweepConfig(resolution=args.resolution,
                          half_size_m=max(SweepConfig.half_size_m, node.scan.range_max + 0.5))
        grid = SweepGrid(cfg)

        print(f"cab at {start_deg:+.1f} deg; it returns there at the end"
              + (" (not with --no-return)" if args.no_return else "") + ".")
        print("The arm swings with the cab: keep ~1.5 m around the machine clear.")
        if not args.yes:
            try:
                input("Enter to start the sweep, Ctrl-C to cancel: ")
            except EOFError:
                print("\nno terminal to confirm on: pass --yes")
                return 1

        records = []
        for i, deg in enumerate(stops):
            move_to(node, deg)
            rec = record_stop(node, grid, args)
            rec["target_deg"] = round(deg, 2)
            records.append(rec)
            print(f"stop {i + 1:2d}/{len(stops)}  {deg:+7.1f} deg (at {rec['swing_deg']:+.1f}): "
                  f"{rec['scans']} scans, {rec['rays']} rays"
                  + (f", markers {rec['markers'] or '-'}" if want_markers else ""), flush=True)

        _, good = solve_markers(survey, args)
        # Written before the cab goes back, so a Ctrl-C on the way home loses nothing.
        write_outputs(args, grid, records, start_deg, dictionary, good)
        code = 0
        if not args.no_return:
            print(f"returning the cab to {start_deg:+.1f} deg")
            move_to(node, start_deg)
    except SweepAbort as exc:
        node.hold()
        spin_for(node, 0.2)
        print(f"\nstopped: {exc}. Cab held where it is"
              + ("." if code == 0 else "; nothing written."))
    except KeyboardInterrupt:
        node.hold()
        spin_for(node, 0.2)
        print("\ninterrupted: cab held where it is" + ("." if code == 0 else "; nothing written."))
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
    return code


if __name__ == "__main__":
    sys.exit(main())
