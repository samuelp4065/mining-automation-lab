"""Publish /joint_states for the arm and cab.

The TF chain base_link -> cab_link -> camera_link runs through swing_joint,
which is revolute, so robot_state_publisher emits *nothing* for the camera
until something publishes that joint's position. Navigation then fails in a
confusing way: the costmap has no camera transform and silently stays empty.

This node owns that responsibility, because excavator_control is what talks to
the servos. It replaces the stock joint_state_publisher, which would otherwise
be an extra apt dependency that only ever publishes zeros.

Modes:
    hardware (default)  read the swingdrive position over the LSS bus
    simulate            publish fixed angles; no serial port required

It also turns the cab. Publish a swing_joint angle in radians (+ = left) on
swing/command:

    ros2 topic pub --once /swing/command std_msgs/msg/Float64 "{data: 0.5}"

In hardware mode that is a move() on the swingdrive at SWING_MAX_SPEED; the
reported angle then follows the real servo. In simulate mode the published
angle jumps to the target, so the camera's TF swings in RViz with no
hardware. Targets outside SWING_LIMITS_COUNTS are refused, not clamped.

Commands live here, not in a separate node, because this node already owns
ID 2: the LSS bus has no locking, and a second process querying the same
servo can read the other's replies.

The boom, stick and bucket actuators are open-loop RC linear actuators with no
position feedback. arm_controller publishes their estimated angles; when it
runs, launch this node with publish_arm:=false, or both will publish the same
joints and RViz will flicker between them. Without arm_controller this node
publishes fixed defaults so the arm still appears in the TF tree.
"""

import math

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64

from .drive_config import (
    SWING_COUNTS_PER_DEG, SWING_ID, SWING_LIMITS_COUNTS, SWING_MAX_SPEED, declare_float, swing_counts,
)

JOINT_NAMES = ["swing_joint", "boom_joint", "stick_joint", "bucket_joint"]

# Mid-travel defaults, inside the limits in excavator_kinematics.calibration.
DEFAULT_ANGLES = {
    "swing_joint": 0.0,
    "boom_joint": math.radians(40.0),
    "stick_joint": math.radians(-80.0),
    "bucket_joint": math.radians(-100.0),
}



class JointStateBridge(Node):
    def __init__(self):
        super().__init__("joint_state_bridge")

        self.declare_parameter("mode", "hardware")       # hardware | simulate
        self.declare_parameter("port", "/dev/ttyUSB0")
        self.declare_parameter("publish_arm", True)
        # LSS reports the swingdrive in tenths of a degree.

        self.mode = self.get_parameter("mode").value
        self.counts_per_deg = declare_float(self, "swing_counts_per_degree", float(SWING_COUNTS_PER_DEG))
        rate = declare_float(self, "publish_rate", 20.0)

        self.angles = dict(DEFAULT_ANGLES)
        self.names = (list(JOINT_NAMES) if self.get_parameter("publish_arm").value
                      else ["swing_joint"])
        self.swingdrive = None

        if self.mode == "hardware":
            self._connect(self.get_parameter("port").value)

        self.pub = self.create_publisher(JointState, "joint_states", 10)
        self.create_subscription(Float64, "swing/command", self._on_swing_command, 10)
        self.create_timer(1.0 / rate, self._publish)
        self.get_logger().info(f"joint_state_bridge running in '{self.mode}' mode")

    def _connect(self, port):
        """Open the LSS bus, falling back to simulate mode if it is absent."""
        try:
            from . import lss
            from . import lss_const as lssc
            lss.initBus(port, lssc.LSS_DefaultBaud)
            self.swingdrive = lss.LSS(SWING_ID)
            self.swingdrive.setMaxSpeed(SWING_MAX_SPEED)
        except Exception as exc:
            self.get_logger().warn(
                f"LSS bus unavailable on {port} ({exc}); falling back to simulate mode. "
                "TF will publish, but the cab angle will not be real."
            )
            self.mode = "simulate"

    def _on_swing_command(self, msg):
        try:
            counts = swing_counts(msg.data, SWING_LIMITS_COUNTS, self.counts_per_deg)
        except ValueError as exc:
            self.get_logger().error(f"swing command refused: {exc}")
            return
        if self.mode == "hardware" and self.swingdrive is not None:
            self.swingdrive.move(counts)
        else:
            self.angles["swing_joint"] = math.radians(counts / self.counts_per_deg)
        self.get_logger().info(f"swing -> {counts / self.counts_per_deg:.1f} deg ({self.mode})")

    def _read_swing(self):
        if self.swingdrive is None:
            return None
        try:
            position = self.swingdrive.getPosition()
        except Exception as exc:
            self.get_logger().warn(f"swingdrive read failed: {exc}",
                                   throttle_duration_sec=5.0)
            return None
        if position is None:
            return None
        try:
            return math.radians(float(position) / self.counts_per_deg)
        except (TypeError, ValueError):
            return None

    def _publish(self):
        if self.mode == "hardware":
            swing = self._read_swing()
            if swing is not None:
                self.angles["swing_joint"] = swing

        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = list(self.names)
        msg.position = [self.angles[n] for n in self.names]
        self.pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = JointStateBridge()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
