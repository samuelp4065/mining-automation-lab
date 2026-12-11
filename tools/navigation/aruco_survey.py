#!/usr/bin/env python3
"""Survey ArUco markers into the navigation map: the machine measures where each one is.

Needs navigation.launch.py running on the saved map with AMCL localised, and
aruco:=false (the localizer must not steer AMCL from the map being remade).
This only watches the camera and TF; nothing moves unless you drive it.

    python3 tools/navigation/aruco_survey.py --size 0.148          # black square, MEASURED
    python3 tools/navigation/aruco_survey.py --size 0.148 --ids 0 1
    python3 tools/navigation/aruco_survey.py --dry-run             # report only, write nothing

For each marker:
  1. Stop 1.0-1.4 m from it, 30-45 deg to one side of straight on
     (for a 15 cm marker; scale the distance with the size).
  2. Stand still ~3 s. Frames taken while moving or turning are ignored.
  3. Stop at a second place (the other side is best) and stand still again.
The status block says, per marker, whether this stop is usable and why not.

Ctrl-C solves, prints a report, and writes every marker that passed into
~/maps/aruco_map.yaml, keeping markers surveyed earlier that were not seen
this time. Markers that fail are not written, and the report says why.

Why two stops: frames from one stop all share that stop's AMCL error, so
comparing stops is the only way to see how good the survey is. Why not
head-on: a marker seen straight on hides its own yaw, and a yaw error in the
map is range x angle of error on every fix later.

One --size per run. Markers printed at different sizes: one run per size with --ids.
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

import numpy as np  # noqa: E402
import rclpy  # noqa: E402
from cv_bridge import CvBridge  # noqa: E402
from rclpy.duration import Duration  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.qos import qos_profile_sensor_data  # noqa: E402
from rclpy.signals import SignalHandlerOptions  # noqa: E402
from rclpy.time import Time  # noqa: E402
from sensor_msgs.msg import CameraInfo, Image  # noqa: E402
from tf2_ros import Buffer, TransformException, TransformListener  # noqa: E402

from excavator_perception.aruco_map import (  # noqa: E402
    MarkerDetector, MarkerMap, matrix_from_quaternion,
)
from excavator_perception.aruco_survey import (  # noqa: E402
    MarkerSurvey, SurveyConfig, marker_map_text, merge_entries, pose_delta, write_atomic,
)

DEFAULT_OUT = Path.home() / "maps" / "aruco_map.yaml"
EXAMPLE_MAP = REPO / "src" / "excavator_perception" / "config" / "aruco_map.yaml"

#: The camera counts as still once it has moved less than this over SETTLE_S.
SETTLE_S = 0.5
SETTLE_M = 0.01
SETTLE_RAD = math.radians(0.5)


class Survey(Node):
    def __init__(self, args, dictionary, survey):
        super().__init__("aruco_survey")
        self.args = args
        self.survey = survey
        self.detector = MarkerDetector(dictionary)
        self.ids = set(args.ids) if args.ids else None
        self.bridge = CvBridge()
        self.K = self.dist = None
        self.history = collections.deque()      # (seconds, T_map_cam)
        self.state = "waiting for camera_info"
        self.here = None                        # current stop, or None at a new place
        self.ignored = collections.Counter()    # ids seen that --ids excludes

        self.tf_buffer = Buffer()
        # TF on its own node and thread: the lookup below waits inside an image
        # callback, during which this node's executor can process nothing. Not
        # `self` with spin_thread: that spins this whole node, image callbacks
        # included, in a second executor racing the first.
        self.tf_listener = TransformListener(self.tf_buffer, None, spin_thread=True)
        self.create_subscription(CameraInfo, args.info_topic, self._on_info, qos_profile_sensor_data)
        self.create_subscription(Image, args.image_topic, self._on_image, qos_profile_sensor_data)

    def _on_info(self, msg):
        self.K = np.array(msg.k, dtype=np.float64).reshape(3, 3)
        self.dist = np.array(msg.d, dtype=np.float64)

    def _camera_pose(self, msg):
        tf = self.tf_buffer.lookup_transform(
            self.args.map_frame, msg.header.frame_id, Time.from_msg(msg.header.stamp),
            Duration(seconds=0.2))
        t, q = tf.transform.translation, tf.transform.rotation
        return matrix_from_quaternion(q.x, q.y, q.z, q.w, (t.x, t.y, t.z))

    def _still(self, now, T):
        """True once the camera has held still for SETTLE_S."""
        self.history.append((now, T))
        while self.history and now - self.history[0][0] > SETTLE_S:
            self.history.popleft()
        if now - self.history[0][0] < SETTLE_S * 0.8:
            # Not enough history yet; also true right after a TF gap.
            return False
        return all(d < SETTLE_M and a < SETTLE_RAD
                   for d, a in (pose_delta(T0, T) for _, T0 in self.history))

    def _on_image(self, msg):
        if self.K is None:
            return
        try:
            T = self._camera_pose(msg)
        except TransformException:
            self.history.clear()
            self.state = (f"no TF {self.args.map_frame} -> {msg.header.frame_id}: "
                          "is navigation.launch.py up and AMCL localised?")
            return
        now = Time.from_msg(msg.header.stamp).nanoseconds * 1e-9
        if not self._still(now, T):
            self.state = "moving: frames ignored until the camera is still"
            self.here = None
            return
        self.here = self.survey.find_stop(T)
        self.state = ("standing still at stop " + str(self.here) if self.here is not None
                      else "standing still at a new place")

        gray = self.bridge.imgmsg_to_cv2(msg, desired_encoding="mono8")
        found = self.detector.detect(gray)
        if self.ids is not None:
            self.ignored.update(i for i in found if i not in self.ids)
            found = {i: c for i, c in found.items() if i in self.ids}
        stop = self.survey.add(found, T, self.K, self.dist)
        if stop is not None:
            self.here = stop
            self.state = f"standing still at stop {stop}"

    def status(self):
        lines = [f"-- {datetime.now():%H:%M:%S}  {self.state}"]
        ids = self.survey.marker_ids()
        if not ids:
            lines.append("   no markers yet" + (
                f" (ignoring ids {sorted(self.ignored)}: not in --ids)" if self.ignored else ""))
        for mid in ids:
            r = self.survey.solve(mid, self.args.size)
            here = next((s for s in r.stops if s.stop == self.here), None)
            if here is None:
                at = "here: -"
            else:
                at = (f"here: {here.frames:3d} frames, {here.range_m:.1f} m, "
                      f"{math.degrees(here.view_angle_rad):.0f} deg, {here.marker_px:.0f} px, "
                      + ("usable" if here.rejected is None else here.rejected))
            n = len(r.used)
            est = ""
            if n:
                x, y, z = r.xyz
                est = (f" | x {x:+.3f} y {y:+.3f} z {z:.3f} yaw {math.degrees(r.yaw):+6.1f}"
                       f" | spread {r.spread_m * 100:.1f} cm {math.degrees(r.spread_yaw_rad):.1f} deg")
            verdict = "READY" if r.ok else r.problems[0]
            lines.append(f"   #{mid:<3d} {at}")
            lines.append(f"        {n} usable stop{'s' if n != 1 else ''}{est} | {verdict}")
        print("\n".join(lines), flush=True)


def load_existing(path):
    if not path.exists():
        return None
    try:
        return MarkerMap.load(path)
    except (ValueError, KeyError, TypeError) as exc:
        sys.exit(f"error: {path} exists but does not load ({exc}). Fix or move it; "
                 "it will not be overwritten.")


def report_and_write(args, dictionary, survey, existing):
    results = [survey.solve(mid, args.size) for mid in survey.marker_ids()]
    if not results:
        print("\nno markers were seen while standing still: nothing to write")
        return 1
    print()
    good = []
    for r in results:
        if r.ok:
            x, y, z = r.xyz
            print(f"marker {r.id}: x {x:+.3f}  y {y:+.3f}  z {z:.3f}  yaw "
                  f"{math.degrees(r.yaw):+.1f} deg   ({r.note()})")
            good.append(r)
            if existing is not None and r.id in existing.markers:
                old = existing.markers[r.id]
                moved = math.dist(old.xyz, r.xyz)
                turned = abs(math.degrees(math.remainder(old.yaw - r.yaw, math.tau)))
                if moved > 0.10 or turned > 5.0:
                    print(f"    NOTE: {moved:.2f} m / {turned:.0f} deg from its last survey. "
                          "Moved marker, re-built map, or a bad earlier survey?")
        else:
            print(f"marker {r.id}: NOT WRITTEN: {'; '.join(r.problems)}")
        for s in r.stops:
            print(f"    stop {s.stop}: {s.frames} frames, {s.range_m:.1f} m, "
                  f"{math.degrees(s.view_angle_rad):.0f} deg off head-on, {s.marker_px:.0f} px, "
                  f"reprojection {s.reprojection_px:.2f} px -> {s.rejected or 'used'}")

    if not good:
        print("\nno marker passed: nothing written")
        return 1
    if args.dry_run:
        print(f"\n--dry-run: {len(good)} marker(s) would be written to {args.out}")
        return 0
    entries = merge_entries(existing, good, dictionary)
    size = existing.marker_size if existing is not None and existing.marker_size else args.size
    write_atomic(args.out, marker_map_text(
        entries, dictionary, size, frame_id=args.map_frame,
        written=f"{datetime.now():%Y-%m-%d %H:%M}"))
    kept = len(entries) - len(good)
    print(f"\nwrote {len(good)} surveyed marker(s) to {args.out}"
          + (f", kept {kept} from an earlier survey" if kept else ""))
    print("use it: ros2 launch excavator_bringup navigation.launch.py aruco:=true")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--size", type=float,
                    help="edge of the printed BLACK square in metres, measured with a ruler "
                         "(default: the existing output map's marker_size)")
    ap.add_argument("--dict", help="ArUco dictionary (default: the existing output map's, "
                                   "else the example map's, which make_aruco_markers.py printed)")
    ap.add_argument("--ids", type=int, nargs="+", help="survey only these marker ids")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help=f"marker map (default {DEFAULT_OUT})")
    ap.add_argument("--min-stops", type=int, default=SurveyConfig.min_stops,
                    help="usable stops a marker needs before it is written (default 2)")
    ap.add_argument("--duration", type=float, help="stop by itself after this many seconds")
    ap.add_argument("--dry-run", action="store_true", help="report, but write nothing")
    ap.add_argument("--image-topic", default="/camera/camera/color/image_raw")
    ap.add_argument("--info-topic", default="/camera/camera/color/camera_info")
    ap.add_argument("--map-frame", default="map")
    args = ap.parse_args(argv)
    args.out = args.out.expanduser()

    existing = load_existing(args.out)
    if existing is not None and existing.placeholder:
        ap.error(f"{args.out} is a placeholder map; write to another --out")
    if args.min_stops < 1:
        ap.error("--min-stops must be at least 1")
    if args.size is None:
        if existing is None or existing.marker_size is None:
            ap.error("--size is required: the black square's edge in metres, measured on the "
                     "print (printers scale by a percent or two, and that is range error)")
        args.size = existing.marker_size
    if not 0.02 <= args.size <= 1.0:
        ap.error(f"--size {args.size} m is not a marker size: give metres, e.g. 0.148")
    dictionary = args.dict or (existing.dictionary if existing else MarkerMap.load(EXAMPLE_MAP).dictionary)
    if existing is not None and existing.dictionary != dictionary:
        ap.error(f"{args.out} uses {existing.dictionary}; --dict {dictionary} cannot be merged into it")

    survey = MarkerSurvey(SurveyConfig(min_stops=args.min_stops))
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)     # keep KeyboardInterrupt
    node = Survey(args, dictionary, survey)
    print(f"surveying {dictionary} markers, black square {args.size * 1000:.0f} mm, "
          f"into {args.out}{' (dry run)' if args.dry_run else ''}. Ctrl-C to finish.")
    try:
        # Discovery takes a moment; then check nothing is steering AMCL from markers.
        end = time.monotonic() + 2.0
        while time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=0.1)
        if node.count_publishers("/aruco/pose"):
            print("WARNING: aruco_localizer is running. If it corrects AMCL (aruco:=true), this "
                  "survey measures the old marker map, not the markers. Relaunch with aruco:=false.")
        start = next_status = time.monotonic()
        while args.duration is None or time.monotonic() - start < args.duration:
            rclpy.spin_once(node, timeout_sec=0.1)
            if time.monotonic() >= next_status:
                node.status()
                next_status = time.monotonic() + 2.0
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
    return report_and_write(args, dictionary, survey, existing)


if __name__ == "__main__":
    sys.exit(main())
