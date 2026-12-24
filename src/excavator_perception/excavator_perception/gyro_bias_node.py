"""Remove the D435i gyro bias before imu_filter_madgwick sees it.

    /camera/camera/imu  ->  gyro_bias_node  ->  /imu/data_raw  ->  imu_filter  ->  /imu/data  ->  EKF
                               ^
                             /odom  (track odometry: when the tracks are still)

Nothing is published until the machine has stood still for about two
seconds, because until then the bias is unknown and a biased gyro is what
this node exists to keep out of the EKF. Start the machine still.

See excavator_perception.gyro_bias for how the bias is estimated and why the
swingdrive cannot fool it.

    ros2 run excavator_perception gyro_bias_node
"""

import math

import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu

from excavator_perception.gyro_bias import GyroBiasConfig, GyroBiasEstimator


class GyroBiasNode(Node):
    def __init__(self):
        super().__init__("gyro_bias")

        self.declare_parameter("still_linear", 0.005)     # m/s
        self.declare_parameter("still_angular", 0.01)     # rad/s
        self.declare_parameter("odom_timeout", 0.5)       # s
        self.declare_parameter("time_constant", 20.0)     # s
        self.still_linear = float(self.get_parameter("still_linear").value)
        self.still_angular = float(self.get_parameter("still_angular").value)
        self.odom_timeout = float(self.get_parameter("odom_timeout").value)

        self.estimator = GyroBiasEstimator(GyroBiasConfig(
            time_constant_s=float(self.get_parameter("time_constant").value)))
        self.last_odom = None

        self.pub = self.create_publisher(Imu, "imu/data_raw", qos_profile_sensor_data)
        self.create_subscription(Imu, "/camera/camera/imu", self._on_imu, qos_profile_sensor_data)
        self.create_subscription(Odometry, "odom", self._on_odom, 10)
        self.get_logger().info("waiting for the machine to stand still to measure the gyro bias")

    def _now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def _on_odom(self, msg):
        twist = msg.twist.twist
        still = abs(twist.linear.x) < self.still_linear and abs(twist.angular.z) < self.still_angular
        self.last_odom = self._now()
        self.estimator.set_still(still, self.last_odom)

    def _on_imu(self, msg):
        now = self._now()
        # No odometry means no evidence the machine is still, so stop learning rather than guess.
        if self.last_odom is None or now - self.last_odom > self.odom_timeout:
            self.estimator.set_still(False, now)
            self.get_logger().warn("no /odom: cannot tell when the machine is still, bias not updated",
                                   throttle_duration_sec=5.0)

        gyro = (msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z)
        first = self.estimator.bias is None
        if self.estimator.add(gyro, now) and first:
            bx, by, bz = self.estimator.bias
            magnitude = math.degrees(math.sqrt(bx * bx + by * by + bz * bz))
            self.get_logger().info(f"gyro bias {magnitude:.2f} deg/s measured; publishing corrected IMU")

        corrected = self.estimator.correct(gyro)
        if corrected is None:
            return
        msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z = corrected
        self.pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = GyroBiasNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
