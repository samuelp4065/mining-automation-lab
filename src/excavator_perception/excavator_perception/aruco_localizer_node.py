"""Localise against ArUco markers at surveyed positions in the map.

    /camera/camera/color/image_raw  --+
    /camera/camera/color/camera_info -+-> aruco_localizer -> /aruco/pose      (map frame, with covariance)
    TF: base_footprint <- camera      -+                  -> /aruco/markers   (the marker map, for RViz)
                                                          -> /initialpose     (correct_amcl:=true)
                                                          -> TF map->odom     (publish_tf:=true)

The maths lives in excavator_perception.aruco_map; this node only moves data.

Two ways to use the fixes, pick at most one:

  correct_amcl:=true  (with navigation.launch.py)
      AMCL keeps running against the saved map; this node re-seeds it via
      /initialpose when AMCL has no pose yet or disagrees with a good marker
      fix. It doubles as automatic initial localisation: drive until a marker
      is in view and AMCL is placed.

  publish_tf:=true  (no AMCL)
      This node owns map -> odom, holding the last fix between sightings
      while the EKF carries odom -> base_footprint. Never run this alongside
      AMCL: two owners of one transform make TF flip between them.

The marker positions must be in the frame of the map you navigate in, so
they come from tools/navigation/aruco_survey.py (the machine, localised by
AMCL, measures them), not from a tape measure on an arbitrary origin. The
package's own config/aruco_map.yaml is a placeholder example: with it, this
node runs in pose-only mode, to check detection, and refuses the other two.

    ros2 launch excavator_bringup navigation.launch.py aruco:=true    # the usual way
    ros2 run excavator_perception aruco_localizer --ros-args -p map_file:=$HOME/maps/aruco_map.yaml
"""

import math
import os

import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from cv_bridge import CvBridge
from geometry_msgs.msg import PoseWithCovarianceStamped, TransformStamped
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import Buffer, TransformBroadcaster, TransformException, TransformListener
from visualization_msgs.msg import Marker, MarkerArray

from excavator_perception.aruco_map import (
    AcceptConfig, MarkerDetector, MarkerMap, bearings_to_markers, covariance_2d,
    invert, matrix_from_quaternion, quaternion_from_yaw, reject_reason, sigmas,
    solve_pose, yaw_of,
)


def _transform_to_matrix(tf):
    t, q = tf.transform.translation, tf.transform.rotation
    return matrix_from_quaternion(q.x, q.y, q.z, q.w, (t.x, t.y, t.z))


class ArucoLocalizer(Node):
    def __init__(self):
        super().__init__("aruco_localizer")

        default_map = os.path.join(
            get_package_share_directory("excavator_perception"), "config", "aruco_map.yaml")
        p = self.declare_parameter
        p("map_file", default_map)
        p("image_topic", "/camera/camera/color/image_raw")
        p("camera_info_topic", "/camera/camera/color/camera_info")
        p("base_frame", "base_footprint")
        p("odom_frame", "odom")
        p("tf_timeout", 0.1)                 # s
        p("planar", True)
        defaults = AcceptConfig()
        p("corner_sigma_px", defaults.corner_sigma_px)
        p("max_sigma_xy_m", defaults.max_sigma_xy_m)
        p("max_sigma_yaw_deg", math.degrees(defaults.max_sigma_yaw_rad))
        p("max_reprojection_px", defaults.max_reprojection_px)
        p("max_range_m", defaults.max_range_m)
        p("min_single_marker_px", defaults.min_single_marker_px)
        p("min_single_view_angle_deg", math.degrees(defaults.min_single_view_angle_rad))
        p("correct_amcl", False)
        p("amcl_correction_m", 0.30)
        p("amcl_correction_deg", 10.0)
        p("amcl_min_interval", 5.0)          # s between re-seeds
        p("publish_tf", False)
        p("debug_image", False)

        g = lambda name: self.get_parameter(name).value  # noqa: E731
        map_file = os.path.expanduser(g("map_file"))
        try:
            self.map = MarkerMap.load(map_file)
        except FileNotFoundError:
            raise RuntimeError(
                f"no marker map at {map_file}. Survey the markers into the nav map first: "
                "python3 tools/navigation/aruco_survey.py --size <measured black square, m>"
            ) from None
        self.detector = MarkerDetector(self.map.dictionary)
        self.cfg = AcceptConfig(
            corner_sigma_px=float(g("corner_sigma_px")),
            max_sigma_xy_m=float(g("max_sigma_xy_m")),
            max_sigma_yaw_rad=math.radians(float(g("max_sigma_yaw_deg"))),
            max_reprojection_px=float(g("max_reprojection_px")),
            max_range_m=float(g("max_range_m")),
            min_single_marker_px=float(g("min_single_marker_px")),
            min_single_view_angle_rad=math.radians(float(g("min_single_view_angle_deg"))),
        )
        self.base_frame = g("base_frame")
        self.odom_frame = g("odom_frame")
        self.tf_timeout = Duration(seconds=float(g("tf_timeout")))
        self.planar = bool(g("planar"))
        self.correct_amcl = bool(g("correct_amcl"))
        self.amcl_m = float(g("amcl_correction_m"))
        self.amcl_rad = math.radians(float(g("amcl_correction_deg")))
        self.amcl_interval = float(g("amcl_min_interval"))
        self.publish_tf = bool(g("publish_tf"))
        self.debug = bool(g("debug_image"))
        if self.correct_amcl and self.publish_tf:
            raise RuntimeError("correct_amcl and publish_tf both set: pick one owner of map->odom")
        if self.map.placeholder:
            # A made-up marker position gives a fix that passes every gate and
            # is still in the wrong place; acting on it moves the machine's
            # idea of where it is to somewhere it is not.
            if self.correct_amcl or self.publish_tf:
                raise RuntimeError(
                    f"{map_file} is the placeholder example (placeholder: true), so its "
                    "positions are made up. Refusing to correct AMCL or publish TF from it. "
                    "Survey the markers (tools/navigation/aruco_survey.py) and pass "
                    "map_file:=~/maps/aruco_map.yaml")
            self.get_logger().warn(
                f"{map_file} is a placeholder map: /aruco/pose shows that markers are "
                "detected and solved, not where the machine is")

        self.bridge = CvBridge()
        self.K = self.dist = None
        self.amcl_pose = None                # (x, y, yaw)
        self.last_seed = None                # seconds
        self.T_map_odom = None
        self.last_log = 0.0

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.pose_pub = self.create_publisher(PoseWithCovarianceStamped, "aruco/pose", 10)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.marker_pub = self.create_publisher(MarkerArray, "aruco/markers", latched)
        self.debug_pub = self.create_publisher(Image, "aruco/debug_image", 1) if self.debug else None

        self.create_subscription(CameraInfo, g("camera_info_topic"), self._on_info, qos_profile_sensor_data)
        self.create_subscription(Image, g("image_topic"), self._on_image, qos_profile_sensor_data)

        if self.correct_amcl:
            self.seed_pub = self.create_publisher(PoseWithCovarianceStamped, "/initialpose", 10)
            # AMCL publishes amcl_pose transient-local, so a late joiner still gets it.
            self.create_subscription(PoseWithCovarianceStamped, "/amcl_pose", self._on_amcl,
                                     QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        if self.publish_tf:
            self.tf_pub = TransformBroadcaster(self)
            self.create_timer(0.05, self._broadcast_map_odom)

        self._publish_marker_map()
        self.get_logger().info(
            f"{len(self.map.markers)} markers from {map_file} "
            f"({self.map.dictionary}, frame {self.map.frame_id}); "
            f"mode: {'correct_amcl' if self.correct_amcl else 'publish_tf' if self.publish_tf else 'pose only'}")

    # ---- inputs ----------------------------------------------------------

    def _on_info(self, msg):
        self.K = np.array(msg.k, dtype=np.float64).reshape(3, 3)
        self.dist = np.array(msg.d, dtype=np.float64)

    def _on_amcl(self, msg):
        p = msg.pose.pose
        T = matrix_from_quaternion(p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w)
        self.amcl_pose = (p.position.x, p.position.y, yaw_of(T))

    def _on_image(self, msg):
        if self.K is None:
            self.get_logger().warn("no camera_info yet", throttle_duration_sec=5.0)
            return
        gray = self.bridge.imgmsg_to_cv2(msg, desired_encoding="mono8")
        detections = self.detector.detect(gray)
        if self.debug:
            self._publish_debug(gray, detections, msg.header)
        if not detections:
            return

        stamp = Time.from_msg(msg.header.stamp)
        try:
            T_cam_base = _transform_to_matrix(self.tf_buffer.lookup_transform(
                msg.header.frame_id, self.base_frame, stamp, self.tf_timeout))
        except TransformException as e:
            self.get_logger().warn(f"no TF {self.base_frame} -> {msg.header.frame_id}: {e}",
                                   throttle_duration_sec=5.0)
            return

        est = solve_pose(detections, self.map, self.K, self.dist, T_cam_base, planar=self.planar)
        if est is None:
            unknown = sorted(set(detections) - set(self.map.markers))
            if unknown:
                self.get_logger().warn(f"markers {unknown} are not in the map",
                                       throttle_duration_sec=10.0)
            return
        reason = reject_reason(est, self.cfg)
        if reason:
            self.get_logger().info(f"markers {est.marker_ids} rejected: {reason}",
                                   throttle_duration_sec=2.0)
            return

        pose_msg = self._pose_msg(est, msg.header.stamp)
        self.pose_pub.publish(pose_msg)
        self._log_fix(est)
        if self.correct_amcl:
            self._maybe_seed_amcl(est, pose_msg)
        if self.publish_tf:
            self._update_map_odom(est, stamp)

    # ---- outputs ---------------------------------------------------------

    def _pose_msg(self, est, stamp):
        m = PoseWithCovarianceStamped()
        m.header.stamp = stamp
        m.header.frame_id = self.map.frame_id
        m.pose.pose.position.x, m.pose.pose.position.y = est.x, est.y
        q = quaternion_from_yaw(est.yaw)
        o = m.pose.pose.orientation
        o.x, o.y, o.z, o.w = q
        cov = covariance_2d(est, self.cfg)
        full = np.zeros((6, 6))
        idx = [0, 1, 5]                      # x, y, yaw in the 6x6 (x y z roll pitch yaw)
        full[np.ix_(idx, idx)] = cov
        full[2, 2] = full[3, 3] = full[4, 4] = 1e6   # unobserved: base held on the floor
        m.pose.covariance = full.ravel().tolist()
        return m

    def _log_fix(self, est):
        now = self.get_clock().now().nanoseconds * 1e-9
        if now - self.last_log < 2.0:
            return
        self.last_log = now
        sxy, syaw = sigmas(est, self.cfg)
        others = [r for r in bearings_to_markers(est.x, est.y, est.yaw, self.map)
                  if r[0] not in est.marker_ids][:3]
        where = ", ".join(f"#{i} {d:.1f}m {math.degrees(b):+.0f}deg" for i, d, b in others)
        self.get_logger().info(
            f"fix from {est.marker_ids}: x={est.x:.2f} y={est.y:.2f} "
            f"yaw={math.degrees(est.yaw):.1f}deg (+/-{sxy * 100:.0f}cm, {math.degrees(syaw):.1f}deg)"
            + (f" | nearest others: {where}" if where else ""))

    def _maybe_seed_amcl(self, est, pose_msg):
        now = self.get_clock().now().nanoseconds * 1e-9
        if self.last_seed is not None and now - self.last_seed < self.amcl_interval:
            return
        if self.amcl_pose is not None:
            ax, ay, ayaw = self.amcl_pose
            off_m = math.hypot(est.x - ax, est.y - ay)
            off_rad = abs(math.remainder(est.yaw - ayaw, math.tau))
            if off_m < self.amcl_m and off_rad < self.amcl_rad:
                return
            why = f"AMCL off by {off_m:.2f}m / {math.degrees(off_rad):.0f}deg"
        else:
            why = "AMCL has no pose yet"
        self.last_seed = now
        self.seed_pub.publish(pose_msg)
        self.get_logger().info(f"re-seeding AMCL from markers {est.marker_ids}: {why}")

    def _update_map_odom(self, est, stamp):
        try:
            T_odom_base = _transform_to_matrix(self.tf_buffer.lookup_transform(
                self.odom_frame, self.base_frame, stamp, self.tf_timeout))
        except TransformException as e:
            self.get_logger().warn(f"no TF {self.odom_frame} -> {self.base_frame}: {e}",
                                   throttle_duration_sec=5.0)
            return
        T = est.T_map_base @ invert(T_odom_base)
        # Keep map->odom planar: odom's own small roll/pitch belongs to the EKF.
        yaw = yaw_of(T)
        self.T_map_odom = (T[0, 3], T[1, 3], yaw)

    def _broadcast_map_odom(self):
        if self.T_map_odom is None:
            return
        x, y, yaw = self.T_map_odom
        t = TransformStamped()
        # Future-dated like AMCL's transform_tolerance, so lookups at "now" succeed.
        t.header.stamp = (self.get_clock().now() + Duration(seconds=0.1)).to_msg()
        t.header.frame_id = self.map.frame_id
        t.child_frame_id = self.odom_frame
        t.transform.translation.x, t.transform.translation.y = x, y
        q = quaternion_from_yaw(yaw)
        r = t.transform.rotation
        r.x, r.y, r.z, r.w = q
        self.tf_pub.sendTransform(t)

    def _publish_marker_map(self):
        arr = MarkerArray()
        for m in self.map.markers.values():
            T = m.transform()
            q = _quaternion_from_matrix(T)
            for kind in ("plate", "label"):
                v = Marker()
                v.header.frame_id = self.map.frame_id
                v.ns = f"aruco_{kind}"
                v.id = m.id
                v.pose.position.x, v.pose.position.y, v.pose.position.z = m.xyz
                if kind == "plate":
                    v.type = Marker.CUBE
                    v.pose.orientation.x, v.pose.orientation.y, v.pose.orientation.z, \
                        v.pose.orientation.w = q
                    v.scale.x = v.scale.y = m.size
                    v.scale.z = 0.01
                    v.color.r, v.color.g, v.color.b, v.color.a = 0.1, 0.8, 0.2, 0.9
                else:
                    v.type = Marker.TEXT_VIEW_FACING
                    v.pose.position.z += m.size
                    v.pose.orientation.w = 1.0
                    v.scale.z = 0.12
                    v.text = f"#{m.id}"
                    v.color.r = v.color.g = v.color.b = v.color.a = 1.0
                arr.markers.append(v)
        self.marker_pub.publish(arr)

    def _publish_debug(self, gray, detections, header):
        import cv2
        img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        for mid, c in detections.items():
            color = (0, 200, 0) if mid in self.map.markers else (0, 0, 255)
            cv2.polylines(img, [c.astype(np.int32)], True, color, 2)
            cv2.putText(img, str(mid), tuple(c[0].astype(int)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        out = self.bridge.cv2_to_imgmsg(img, encoding="bgr8")
        out.header = header
        self.debug_pub.publish(out)


def _quaternion_from_matrix(T):
    R = T[:3, :3]
    w = math.sqrt(max(0.0, 1.0 + R[0, 0] + R[1, 1] + R[2, 2])) / 2.0
    x = math.copysign(math.sqrt(max(0.0, 1.0 + R[0, 0] - R[1, 1] - R[2, 2])) / 2.0, R[2, 1] - R[1, 2])
    y = math.copysign(math.sqrt(max(0.0, 1.0 - R[0, 0] + R[1, 1] - R[2, 2])) / 2.0, R[0, 2] - R[2, 0])
    z = math.copysign(math.sqrt(max(0.0, 1.0 - R[0, 0] - R[1, 1] + R[2, 2])) / 2.0, R[1, 0] - R[0, 1])
    return x, y, z, w


def main(args=None):
    rclpy.init(args=args)
    node = ArucoLocalizer()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
