#!/usr/bin/env python3
"""Send nav2 goals, save named waypoints, and place AMCL -- from a terminal, no RViz.

Needs navigation.launch.py running. Everything is in the map frame: metres,
degrees counter-clockwise from map +x.

    python3 tools/navigation/nav_goal.py 1.5 0.8          # go there, facing the way it drove
    python3 tools/navigation/nav_goal.py 1.5 0.8 90       # go there, end facing +y
    python3 tools/navigation/nav_goal.py dump             # go to a saved waypoint
    python3 tools/navigation/nav_goal.py --marker 3       # stand 1.2 m in front of ArUco marker 3
    python3 tools/navigation/nav_goal.py --marker 3 --standoff 1.0 --angle 35

    python3 tools/navigation/nav_goal.py --save dump      # remember where the machine is now
    python3 tools/navigation/nav_goal.py --list
    python3 tools/navigation/nav_goal.py --where          # print the current map pose
    python3 tools/navigation/nav_goal.py --set-pose 0 0 0 # tell AMCL where the machine is

Ctrl-C CANCELS THE GOAL, then exits. Killing this script any other way (closing
the terminal, kill -9) leaves nav2 driving to the goal: cancel it from RViz,
or stop navigation.launch.py, whose motor_node stops the tracks.

Exit status is 0 only when the goal was reached, so goals chain in a shell:

    nav_goal.py face && python3 tools/actuators/dig_cycle.py && nav_goal.py dump

Why not nav2_simple_commander: its waitUntilNav2Active() publishes an
initial pose at the map origin before it checks whether AMCL already has
one, which would throw away the machine's localisation on every run.
"""

import argparse
import math
import sys
import time
from pathlib import Path

import rclpy
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseWithCovarianceStamped
from nav2_msgs.action import NavigateToPose
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.signals import SignalHandlerOptions
from rclpy.time import Time
from tf2_ros import Buffer, TransformException, TransformListener

from waypoints import (
    DEFAULT_FILE, Waypoint, angle_diff_deg, initial_pose_covariance, load_waypoints,
    marker_target, parse_target, quaternion_to_yaw, resolve_yaw_deg, save_waypoint,
    yaw_to_quaternion,
)

MAP_FRAME = "map"
BASE_FRAME = "base_footprint"
#: Written by aruco_survey.py; in the same map frame as the waypoints.
DEFAULT_MARKERS = Path.home() / "maps" / "aruco_map.yaml"

_STATUS = {
    GoalStatus.STATUS_SUCCEEDED: "reached",
    GoalStatus.STATUS_CANCELED: "cancelled",
    GoalStatus.STATUS_ABORTED: "ABORTED by nav2 (no path, or stuck after recoveries)",
}


class Fail(Exception):
    """A user-facing error: printed without a traceback."""


def load_marker_target(path, marker_id, standoff, angle_deg):
    """Target in front of a surveyed marker. Raises ValueError with the fix."""
    # Imported here: only --marker needs OpenCV and the perception package.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src" / "excavator_perception"))
    from excavator_perception.aruco_map import MarkerMap

    path = Path(path).expanduser()
    try:
        markers = MarkerMap.load(path)
    except FileNotFoundError:
        raise ValueError(f"no marker map at {path}: survey the markers first "
                         "(tools/navigation/aruco_survey.py)") from None
    except Exception as exc:        # malformed YAML or entries: say which file
        raise ValueError(f"{path}: {exc}") from None
    if markers.placeholder:
        raise ValueError(f"{path} is a placeholder map: its positions are made up")
    if marker_id not in markers.markers:
        known = ", ".join(str(i) for i in sorted(markers.markers))
        raise ValueError(f"no marker {marker_id} in {path} (surveyed: {known})")
    m = markers.markers[marker_id]
    return marker_target(m.xyz[0], m.xyz[1], math.degrees(m.yaw), standoff, angle_deg,
                         name=f"marker {marker_id}")


class NavGoal(Node):
    def __init__(self):
        super().__init__("nav_goal")
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.client = ActionClient(self, NavigateToPose, "navigate_to_pose")
        self._last_print = 0.0

    def current_pose(self, timeout=5.0):
        """(x, y, yaw_deg) of base_footprint in the map frame."""
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.1)
            try:
                tf = self.tf_buffer.lookup_transform(MAP_FRAME, BASE_FRAME, Time())
            except TransformException:
                continue
            t, q = tf.transform.translation, tf.transform.rotation
            return t.x, t.y, math.degrees(quaternion_to_yaw(q.x, q.y, q.z, q.w))
        raise Fail(
            f"no {MAP_FRAME} -> {BASE_FRAME} transform after {timeout:.0f} s. Is "
            "navigation.launch.py running, and has AMCL a pose (--set-pose, or RViz's "
            "2D Pose Estimate)?")

    def set_initial_pose(self, x, y, yaw_deg, timeout=8.0):
        """Place AMCL, and return the pose AMCL reports back afterwards.

        Publishing once is not enough: DDS can report the subscription matched
        before AMCL's side has matched this publisher, and that first message
        is silently dropped (seen on this machine). So keep re-sending until
        AMCL publishes an amcl_pose stamped after the request -- which it does
        on the first scan after accepting one -- and fail loudly otherwise.
        """
        pub = self.create_publisher(PoseWithCovarianceStamped, "initialpose", 10)
        replies = []
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(PoseWithCovarianceStamped, "amcl_pose", replies.append, latched)

        end = time.monotonic() + timeout
        while pub.get_subscription_count() == 0:
            if time.monotonic() > end:
                raise Fail("nothing subscribes to /initialpose -- is AMCL running?")
            rclpy.spin_once(self, timeout_sec=0.1)

        msg = PoseWithCovarianceStamped()
        msg.header.frame_id = MAP_FRAME
        msg.pose.pose.position.x = x
        msg.pose.pose.position.y = y
        o = msg.pose.pose.orientation
        o.x, o.y, o.z, o.w = yaw_to_quaternion(math.radians(yaw_deg))
        msg.pose.covariance = initial_pose_covariance()

        sent_at = self.get_clock().now()
        next_send = 0.0
        while time.monotonic() < end:
            if time.monotonic() >= next_send:
                msg.header.stamp = self.get_clock().now().to_msg()
                pub.publish(msg)
                next_send = time.monotonic() + 1.0
            rclpy.spin_once(self, timeout_sec=0.1)
            fresh = [r for r in replies if Time.from_msg(r.header.stamp) > sent_at]
            if fresh:
                p, q = fresh[-1].pose.pose.position, fresh[-1].pose.pose.orientation
                return p.x, p.y, math.degrees(quaternion_to_yaw(q.x, q.y, q.z, q.w))
        raise Fail(f"AMCL did not acknowledge the pose within {timeout:.0f} s "
                   "(it reports back on its next laser scan -- is /scan publishing?)")

    def navigate(self, x, y, yaw_deg, timeout=None):
        """Drive to the pose. Returns the final GoalStatus; cancels on Ctrl-C or timeout."""
        if not self.client.wait_for_server(timeout_sec=10.0):
            raise Fail("no navigate_to_pose action server -- is navigation.launch.py "
                       "running and has nav2 finished activating?")
        goal = NavigateToPose.Goal()
        goal.pose.header.frame_id = MAP_FRAME
        goal.pose.header.stamp = self.get_clock().now().to_msg()
        goal.pose.pose.position.x = x
        goal.pose.pose.position.y = y
        o = goal.pose.pose.orientation
        o.x, o.y, o.z, o.w = yaw_to_quaternion(math.radians(yaw_deg))

        send = self.client.send_goal_async(goal, feedback_callback=self._on_feedback)
        while not send.done():
            rclpy.spin_once(self, timeout_sec=0.1)
        handle = send.result()
        if not handle.accepted:
            raise Fail("nav2 rejected the goal")

        result = handle.get_result_async()
        start = time.monotonic()
        try:
            while not result.done():
                rclpy.spin_once(self, timeout_sec=0.1)
                if timeout is not None and time.monotonic() - start > timeout:
                    print(f"\ntimed out after {timeout:.0f} s")
                    raise KeyboardInterrupt
        except KeyboardInterrupt:
            print("\ncancelling goal...")
            cancel = handle.cancel_goal_async()
            end = time.monotonic() + 5.0
            while not cancel.done() and time.monotonic() < end:
                rclpy.spin_once(self, timeout_sec=0.1)
            if not cancel.done() or not cancel.result().goals_canceling:
                print("WARNING: nav2 did not confirm the cancel. Stop it from RViz or "
                      "stop navigation.launch.py.", file=sys.stderr)
            # Wait for the final status so the caller reports what really happened.
            end = time.monotonic() + 5.0
            while not result.done() and time.monotonic() < end:
                rclpy.spin_once(self, timeout_sec=0.1)
            return result.result().status if result.done() else GoalStatus.STATUS_CANCELED
        return result.result().status

    def _on_feedback(self, msg):
        now = time.monotonic()
        if now - self._last_print < 1.0:
            return
        self._last_print = now
        fb = msg.feedback
        p = fb.current_pose.pose.position
        print(f"\r  at ({p.x:+.2f}, {p.y:+.2f})  {fb.distance_remaining:5.2f} m to go  "
              f"{fb.navigation_time.sec:4d} s  recoveries {fb.number_of_recoveries}   ",
              end="", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Send a nav2 goal (waypoint name, or X Y [YAW_DEG] in the map frame).",
        epilog="Ctrl-C cancels the goal before exiting.")
    ap.add_argument("target", nargs="*", help="NAME | X Y | X Y YAW_DEG")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--save", metavar="NAME", help="save the current pose as NAME")
    mode.add_argument("--list", action="store_true", help="list saved waypoints")
    mode.add_argument("--where", action="store_true", help="print the current map pose")
    mode.add_argument("--set-pose", nargs=3, type=float, metavar=("X", "Y", "YAW_DEG"),
                      help="place AMCL: where the machine is now, in the map frame")
    ap.add_argument("--marker", type=int, metavar="ID",
                    help="drive to stand in front of this surveyed ArUco marker, facing it")
    ap.add_argument("--standoff", type=float, default=1.2,
                    help="--marker: metres from the marker to the chassis centre (default 1.2)")
    ap.add_argument("--angle", type=float, default=0.0,
                    help="--marker: degrees round from straight in front, CCW from above "
                         "(default 0; ~35 arrives where that marker alone can still fix the pose)")
    ap.add_argument("--markers", default=str(DEFAULT_MARKERS),
                    help=f"marker map for --marker (default {DEFAULT_MARKERS})")
    ap.add_argument("--file", default=str(DEFAULT_FILE), help=f"waypoints (default {DEFAULT_FILE})")
    ap.add_argument("--timeout", type=float, help="cancel the goal after this many seconds")
    # Negative coordinates ("-1.5") parse as positionals: argparse only takes
    # them for options when an option itself looks like a number.
    args = ap.parse_args(argv)

    modes = args.save or args.list or args.where or args.set_pose
    if args.marker is not None and (modes or args.target):
        ap.error("--marker is a target on its own: no other target or --save/--list/--where/--set-pose")
    if modes and args.target:
        ap.error("give either a target or one of --save/--list/--where/--set-pose")
    if not modes and not args.target and args.marker is None:
        ap.error("nothing to do: give a target, --marker ID, or --list")

    try:
        waypoints = load_waypoints(args.file)
        if args.list:
            if not waypoints:
                print(f"no waypoints in {args.file}")
            for name, w in sorted(waypoints.items()):
                print(f"  {name:12s} x={w.x:+7.2f}  y={w.y:+7.2f}  yaw={w.yaw_deg:+7.1f} deg")
            return 0
        if args.marker is not None:
            target = load_marker_target(args.markers, args.marker, args.standoff, args.angle)
        else:
            target = parse_target(args.target, waypoints) if args.target else None
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    # rclpy's own SIGINT handler shuts the context down, after which the goal
    # can no longer be cancelled. Keep Python's, which raises KeyboardInterrupt.
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = NavGoal()
    try:
        if args.set_pose:
            ax, ay, ayaw = node.set_initial_pose(*args.set_pose)
            print(f"AMCL placed at ({ax:+.2f}, {ay:+.2f}), {ayaw:+.1f} deg")
            return 0

        x, y, yaw = node.current_pose()
        if args.where:
            print(f"x={x:+.3f}  y={y:+.3f}  yaw={yaw:+.1f} deg   ({MAP_FRAME} frame)")
            return 0
        if args.save:
            previous = save_waypoint(args.file, args.save, Waypoint(x, y, yaw))
            was = (f" (was {previous.x:+.2f}, {previous.y:+.2f}, {previous.yaw_deg:+.1f} deg)"
                   if previous else "")
            print(f"saved {args.save}: ({x:+.2f}, {y:+.2f}), {yaw:+.1f} deg{was} -> {args.file}")
            return 0

        goal_yaw = resolve_yaw_deg(target, x, y, yaw)
        label = f"{target.name} " if target.name else ""
        print(f"goal {label}({target.x:+.2f}, {target.y:+.2f}), {goal_yaw:+.1f} deg; "
              f"from ({x:+.2f}, {y:+.2f}), {math.hypot(target.x - x, target.y - y):.2f} m away. "
              "Ctrl-C cancels.")
        status = node.navigate(target.x, target.y, goal_yaw, args.timeout)
        print(f"\n{_STATUS.get(status, f'ended with status {status}')}")
        if status == GoalStatus.STATUS_SUCCEEDED:
            fx, fy, fyaw = node.current_pose()
            print(f"stopped at ({fx:+.2f}, {fy:+.2f}), {fyaw:+.1f} deg: "
                  f"{math.hypot(fx - target.x, fy - target.y):.2f} m and "
                  f"{abs(angle_diff_deg(fyaw, goal_yaw)):.1f} deg from the goal")
            return 0
        return 1
    except Fail as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    sys.exit(main())
