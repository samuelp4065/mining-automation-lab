"""Keep base_footprint level while the machine tilts under it.

    /camera/camera/imu  ->  tilt_publisher  ->  TF base_footprint -> base_tilt

Everything decided by height is measured in base_footprint: /scan, the
costmaps' obstacle bands, check_floor.py. With this transform fixed, a machine
standing nose-down on a rock reports the floor ahead as a wall. With it live,
the floor stays at z = 0 and none of those nodes need to know.

    ros2 launch excavator_bringup mapping.launch.py               # starts it (level:=true)
    ros2 launch excavator_bringup mapping.launch.py level:=false  # fixed, as the URDF says

Needs description.launch.py level:=true, which leaves this one joint out of
the URDF. If the URDF still has it, this node refuses to start rather than
have two publishers fight over the transform.

Fail-safe: if the IMU stops, so does the transform. The scan and the costmaps
then stop updating and nav2 stops driving, instead of carrying on with a tilt
that is no longer true.

The IMU rides on the cab, so its reading is turned into the chassis frame
through TF, swing included. How the tilt is estimated: tilt.py.
"""

import math

import numpy as np
import rclpy
from geometry_msgs.msg import TransformStamped
from rclpy.callback_groups import CallbackGroup
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import Imu
from tf2_ros import Buffer, TransformBroadcaster, TransformException, TransformListener

from excavator_perception.tilt import TiltEstimator, roll_pitch

LEVEL_FRAME, TILT_FRAME = "base_footprint", "base_tilt"


def rotate(q, v):
    """Vector v rotated by the geometry_msgs quaternion q."""
    u = np.array([q.x, q.y, q.z])
    return v + 2.0 * np.cross(u, np.cross(u, v) + q.w * v)


class _Polled(CallbackGroup):
    """Keeps a subscription out of the executor; its owner takes the messages."""

    def can_execute(self, entity):
        return False

    def beginning_execution(self, entity):
        return False

    def ending_execution(self, entity):
        pass


class TiltPublisher(Node):
    def __init__(self):
        super().__init__("tilt_publisher")
        rate = float(self.declare_parameter("rate", 50.0).value)
        topic = self.declare_parameter("imu_topic", "/camera/camera/imu").value

        self.estimator = TiltEstimator()
        self.sent = False
        self.heard = False

        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, self)
        self.broadcaster = TransformBroadcaster(self)
        # Collected by the timer, not delivered by callback: waking rclpy for each
        # of the 200 samples a second cost half a core, and the maths next to nothing.
        self.imu = self.create_subscription(
            Imu, topic, lambda msg: None, QoSProfile(
                depth=50, reliability=ReliabilityPolicy.BEST_EFFORT),
            callback_group=_Polled())
        self.create_timer(1.0 / rate, self._tick)
        self.create_timer(2.0, self._watch)
        self.get_logger().info(f"tilt_publisher on {topic}: keeps {LEVEL_FRAME} level")

    def _take(self):
        """Every IMU message that arrived since the last call."""
        messages = []
        with self.imu.handle:
            while (taken := self.imu.handle.take_message(Imu, False)) is not None:
                messages.append(taken[0])
        return messages

    def _tick(self):
        messages = self._take()
        if not messages:
            return
        self.heard = True
        # One averaged sample per tick is plenty: the machine turns well under a
        # degree in 20 ms.
        mean = np.mean([(m.linear_acceleration.x, m.linear_acceleration.y, m.linear_acceleration.z,
                         m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z)
                        for m in messages], axis=0)
        msg = messages[-1]
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        up = self.estimator.add(stamp, mean[:3], mean[3:])
        if up is None:
            return

        try:
            tf = self.buffer.lookup_transform(TILT_FRAME, msg.header.frame_id, Time())
        except TransformException as exc:
            self.get_logger().warn(
                f"waiting for the camera mount (needs the swing angle, so the servo bus): {exc}",
                throttle_duration_sec=5.0)
            return
        if not self.sent and self.buffer.can_transform(LEVEL_FRAME, TILT_FRAME, Time()):
            raise RuntimeError(
                f"{LEVEL_FRAME} -> {TILT_FRAME} is already published. Start the URDF with "
                "description.launch.py level:=true, and only one tilt_publisher.")

        roll, pitch = roll_pitch(rotate(tf.transform.rotation, up))
        if not self.sent:
            self.get_logger().info(f"leveling: {self._words(roll, pitch)}")
        out = TransformStamped()
        out.header.stamp = msg.header.stamp
        out.header.frame_id, out.child_frame_id = LEVEL_FRAME, TILT_FRAME
        cr, sr = math.cos(roll / 2), math.sin(roll / 2)
        cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
        q = out.transform.rotation
        q.w, q.x, q.y, q.z = cp * cr, cp * sr, sp * cr, -sp * sr
        self.broadcaster.sendTransform(out)
        self.sent = True
        if max(abs(roll), abs(pitch)) > math.radians(20):
            self.get_logger().warn(f"steep: {self._words(roll, pitch)}", throttle_duration_sec=5.0)

    @staticmethod
    def _words(roll, pitch):
        return (f"nose {abs(math.degrees(pitch)):.1f} deg {'down' if pitch > 0 else 'up'}, "
                f"{'left' if roll > 0 else 'right'} side {abs(math.degrees(roll)):.1f} deg up")

    def _watch(self):
        if not self.heard:
            self.get_logger().error(
                "no IMU data from the camera: the tilt is unknown, so nothing can use "
                f"{LEVEL_FRAME}", throttle_duration_sec=10.0)
        self.heard = False


def main(args=None):
    rclpy.init(args=args)
    node = TiltPublisher()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
