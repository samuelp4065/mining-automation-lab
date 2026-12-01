"""ROS 2 driver for the boom, arm and bucket linear actuators (PCA9685).

    /arm/command   sensor_msgs/JointState  in    target servo angles (0..180) by name:
                                                  boom, arm, bucket -- any subset
    /arm/state     sensor_msgs/JointState  out   estimated rod positions (servo angles),
                                                  velocity in deg/s, effort = target
    /joint_states  sensor_msgs/JointState  out   boom_joint / stick_joint / bucket_joint in
                                                  radians, for robot_state_publisher / RViz
    /arm/release   std_srvs/Trigger              stop driving all three (rods hold where they stop)

    ros2 run excavator_control arm_controller                       # hardware
    ros2 run excavator_control arm_controller --ros-args -p mode:=simulate
    ros2 topic pub --once /arm/command sensor_msgs/msg/JointState "{name: [bucket], position: [60.0]}"
    ros2 service call /arm/release std_srvs/srv/Trigger

Units are servo angles, the same numbers actuator_teleop prints and dig_cycle
uses -- see excavator_control.arm_config. A target outside a joint's travel is
refused with an error, never clamped, and a command naming an unknown joint is
refused whole, so a typo cannot half-move the arm.

The actuators have no position feedback. /arm/state is an estimate (the rod
moving toward its target at rod_speed mm/s); "arrived" means the estimate
reached the target, not that anything measured it.

Positions are shared with the teleop tools through actuator_state.json:
this node starts from the saved positions and saves every new target, so
you can jog with actuator_teleop, run this node, and go back. Only one
program may drive the PCA9685 at a time -- stop the teleops first.

Like the teleops, starting this node moves nothing: no pulse is sent until
the first command. On shutdown every channel is released.
"""

import math

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_srvs.srv import Trigger

from . import arm_config as cfg
from .drive_config import declare_float


class ArmController(Node):
    def __init__(self):
        super().__init__("arm_controller")
        self.declare_parameter("mode", "hardware")          # hardware | simulate
        self.declare_parameter("state_file", str(cfg.STATE_FILE))
        self.declare_parameter("bus", cfg.PCA_BUS)
        self.declare_parameter("address", cfg.PCA_ADDRESS)
        rod_speed = declare_float(self, "rod_speed", cfg.DEFAULT_ROD_SPEED_MM_S)
        rate = declare_float(self, "publish_rate", 20.0)
        self.declare_parameter("publish_joint_states", True)

        self.mode = self.get_parameter("mode").value
        self.state_file = self.get_parameter("state_file").value
        self.publish_js = bool(self.get_parameter("publish_joint_states").value)
        # Simulate reads the saved positions but never writes them: a pretend
        # move saved to the shared file would make the next real teleop run
        # drive from a position the arm was never at.
        self.persist = self.mode == "hardware"

        try:
            saved = cfg.load_state(self.state_file)
        except cfg.StateFileError as exc:
            # Refuse to guess: starting from a wrong position means the first
            # command drives from a place the arm isn't.
            raise SystemExit(f"{exc}\nFix or delete it (actuator_teleop.py --reset) and restart.")
        if saved is None:
            saved = {n: (cfg.JOINTS[n].low + cfg.JOINTS[n].high) / 2 for n in cfg.JOINT_ORDER}
            self.get_logger().warn(
                f"no {self.state_file}; ASSUMING mid travel {saved}. If the arm is elsewhere, "
                "jog it with actuator_teleop.py --reset --start <angle> first.")
        self.est = {n: cfg.RodEstimator(saved[n], rod_speed) for n in cfg.JOINT_ORDER}

        self.pca = None
        self.servos = {}
        if self.mode == "hardware":
            from .pca9685 import PCA9685, PCAServo
            self.pca = PCA9685(bus=int(self.get_parameter("bus").value),
                               address=int(self.get_parameter("address").value),
                               frequency=cfg.PCA_FREQUENCY_HZ)
            self.servos = {
                n: PCAServo(self.pca, cfg.JOINTS[n].channel,
                            min_angle=cfg.SERVO_RANGE[0], max_angle=cfg.SERVO_RANGE[1])
                for n in cfg.JOINT_ORDER
            }
            self._resets = self.pca.resets
        elif self.mode != "simulate":
            raise SystemExit(f"mode must be hardware or simulate, not {self.mode!r}")

        self.state_pub = self.create_publisher(JointState, "arm/state", 10)
        self.js_pub = self.create_publisher(JointState, "joint_states", 10) if self.publish_js else None
        self.create_subscription(JointState, "arm/command", self._on_command, 10)
        self.create_service(Trigger, "arm/release", self._on_release)
        self.last = self._now()
        self.create_timer(1.0 / rate, self._tick)

        where = ", ".join(f"{n} {saved[n]:g}" for n in cfg.JOINT_ORDER)
        self.get_logger().info(f"arm_controller ({self.mode}) starting from {where}; nothing moves "
                               "until the first /arm/command")

    def _now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    # ---- commands --------------------------------------------------------

    def _on_command(self, msg):
        if len(msg.name) != len(msg.position):
            self.get_logger().error("arm/command refused: name and position lengths differ")
            return
        try:
            targets = {n: cfg.check_target(n, a) for n, a in zip(msg.name, msg.position)}
        except ValueError as exc:
            self.get_logger().error(f"arm/command refused: {exc}")
            return
        if not targets:
            return
        for name, angle in targets.items():
            if self.servos:
                self.servos[name].angle = angle
            self.est[name].command(angle)
        self._check_pca_reset()
        self._save({n: self.est[n].target for n in cfg.JOINT_ORDER})
        moves = ", ".join(f"{n} -> {a:g} ({cfg.travel_s(self.est[n].angle, a, self._speed()):.1f}s)"
                          for n, a in targets.items())
        self.get_logger().info(moves)

    def _speed(self):
        return next(iter(self.est.values())).rate / cfg.DEG_PER_MM

    def _on_release(self, _request, response):
        self.release()
        response.success = True
        response.message = "released: " + ", ".join(f"{n} ~{self.est[n].angle:.1f}" for n in cfg.JOINT_ORDER)
        self.get_logger().info(response.message)
        return response

    def release(self):
        for servo in self.servos.values():
            servo.detach()
        for est in self.est.values():
            est.freeze()
        self._save({n: self.est[n].angle for n in cfg.JOINT_ORDER})

    def _save(self, positions):
        if not self.persist:
            return
        try:
            cfg.save_state(positions, self.state_file)
        except OSError as exc:
            self.get_logger().warn(f"could not save {self.state_file}: {exc}", throttle_duration_sec=10.0)

    def _check_pca_reset(self):
        if self.pca is not None and self.pca.resets != self._resets:
            self._resets = self.pca.resets
            # A reset cut every channel's pulse; a joint caught mid-move stopped short.
            self.get_logger().warn(f"PCA9685 had reset (power dip on VCC?) and was set up again "
                                   f"({self._resets} so far); positions may be off")

    # ---- state -----------------------------------------------------------

    def _tick(self):
        now = self._now()
        dt, self.last = now - self.last, now
        for est in self.est.values():
            est.update(dt)
        stamp = self.get_clock().now().to_msg()

        state = JointState()
        state.header.stamp = stamp
        state.name = list(cfg.JOINT_ORDER)
        state.position = [self.est[n].angle for n in cfg.JOINT_ORDER]
        state.velocity = [self.est[n].velocity for n in cfg.JOINT_ORDER]
        state.effort = [self.est[n].target for n in cfg.JOINT_ORDER]    # target, see docstring
        self.state_pub.publish(state)

        if self.js_pub is not None:
            js = JointState()
            js.header.stamp = stamp
            js.name = [cfg.JOINTS[n].urdf_joint for n in cfg.JOINT_ORDER]
            js.position = [cfg.servo_to_joint_rad(n, self.est[n].angle) for n in cfg.JOINT_ORDER]
            if all(math.isfinite(p) for p in js.position):
                self.js_pub.publish(js)

    def destroy_node(self):
        # Each step on its own: an actuator left driven stalls against its stop.
        try:
            self.release()
        finally:
            if self.pca is not None:
                self.pca.close()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = ArmController()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except Exception:
        node.get_logger().error("arm_controller crashed; releasing actuators")
        raise
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
