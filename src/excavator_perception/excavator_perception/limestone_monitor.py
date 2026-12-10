"""Limestone interlock: stop forward motion when the ground ahead is not limestone.

Runs the limestone segmentation model on the colour image, looks only at the
ground 0.7-1.5 m ahead, and publishes whether the machine may drive forward.
motor_node subscribes and gates cmd_vel, exactly as it does for proximity.

    ros2 run excavator_perception limestone_monitor          # moves nothing
    ros2 topic echo /limestone_share                         # 0..1
    ros2 run rqt_image_view rqt_image_view /limestone_debug  # what it sees

    /limestone_ok     Bool     may the machine drive forward?
    /limestone_share  Float32  limestone share of that ground, NaN if unknown
    /limestone_debug  Image    limestone green, the rest of the ground red

Why it is not fooled by bumps is explained in limestone.py. In short: the
ground is found by depth, so it does not matter where a tilting camera puts it
in the picture, and the gyro says when a frame is too blurred to believe.

Fail-safe
---------
As with proximity_monitor, every message is also a heartbeat. If this node
dies (no model file, no GPU, a crash), motor_node hears nothing and blocks
forward motion. A camera that stops sending blocks it after blind_s.

Drive with the arm raised out of the camera's view. In view, it hides part of
the ground and makes the model unsure of the rest, which stops the machine on
good limestone.

What it does not do: judge the shape of the ground. Limestone at the bottom
of a trench is still limestone. And like proximity_monitor it looks where the
cab looks, so "ahead" is only ahead while the cab faces forward.
"""

import math
import os
import time
from array import array
from collections import deque
from pathlib import Path

# Before numpy loads: one small matrix product per frame, and OpenBLAS keeps a
# thread per core spinning between them. That cost 1.3 cores for nothing.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image, Imu
from std_msgs.msg import Bool, Float32

from excavator_perception.limestone import (
    LimestoneConfig, LimestoneGate, ground_patch, ground_view,
)
from excavator_perception.proximity_monitor import depth_to_metres
from excavator_perception.trt_seg import YoloSegTRT

#: Gyro samples this close to the frame's timestamp describe its motion.
IMU_WINDOW_S = 0.05
#: Colour and depth further apart than this do not show the same moment.
MAX_PAIR_GAP_S = 0.10


def seconds(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


def colour_to_bgr(msg):
    """sensor_msgs/Image (rgb8 or bgr8) -> HxWx3 BGR uint8."""
    if msg.encoding not in ("rgb8", "bgr8"):
        raise ValueError(f"unsupported colour encoding {msg.encoding!r}; expected rgb8 or bgr8")
    image = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)
    image = image[:, :msg.width * 3].reshape(msg.height, msg.width, 3)
    return np.ascontiguousarray(image[:, :, ::-1] if msg.encoding == "rgb8" else image)


class LimestoneMonitor(Node):
    def __init__(self):
        super().__init__("limestone_monitor")

        camera = "/camera/camera"
        engine = Path(self.declare_parameter(
            "engine", "~/models/limestone-seg-fp16.engine").value).expanduser()
        # Far below the usual 0.5 because of the arm: hanging in view it cuts the
        # gravel in two, and the smaller half scores 0.07-0.14 where open gravel
        # scores 0.8 or more. On 184 labelled images 0.05 marks nothing that 0.5
        # does not. It is a thin margin, so drive with the arm out of view.
        conf = float(self.declare_parameter("conf", 0.05).value)
        rate = float(self.declare_parameter("rate", 5.0).value)
        self.depth_scale = float(self.declare_parameter("depth_scale", 0.001).value)

        defaults = LimestoneConfig()
        self.config = LimestoneConfig(**{
            name: type(value)(self.declare_parameter(name, value).value)
            for name, value in vars(defaults).items()})
        self.gate = LimestoneGate(self.config)

        if not engine.is_file():
            raise FileNotFoundError(
                f"no limestone model at {engine}. Set engine:=/path/to/it, or drive "
                "without this interlock: limestone:=false")
        self.seg = YoloSegTRT(str(engine), conf=conf)

        self.colour = self.depth = self.info = None
        self.done_stamp = None                 # the last colour frame judged
        self.gyro = deque(maxlen=400)          # (stamp, rad/s), ~2 s at 200 Hz
        self.was_clear = False

        self.ok_pub = self.create_publisher(Bool, "limestone_ok", 10)
        self.share_pub = self.create_publisher(Float32, "limestone_share", 10)
        self.debug_pub = self.create_publisher(Image, "limestone_debug", 1)

        def latest(kind, topic, attribute):
            self.create_subscription(
                kind, topic, lambda msg: setattr(self, attribute, msg), qos_profile_sensor_data)

        latest(Image, f"{camera}/color/image_raw", "colour")
        latest(Image, f"{camera}/aligned_depth_to_color/image_raw", "depth")
        latest(CameraInfo, f"{camera}/color/camera_info", "info")
        self.create_subscription(Imu, f"{camera}/imu", self._on_imu, qos_profile_sensor_data)
        self.create_timer(1.0 / rate, self._tick)

        c = self.config
        self.get_logger().info(
            f"limestone_monitor at {rate:g} Hz: ground {c.near_m:g}-{c.far_m:g} m ahead, stop "
            f"below {c.stop_below:.0%}, resume above {c.release_above:.0%}, at most "
            f"{c.blind_s:g} s without seeing it")

    def _on_imu(self, msg):
        w = msg.angular_velocity
        self.gyro.append((seconds(msg.header.stamp), math.sqrt(w.x**2 + w.y**2 + w.z**2)))

    def _tilt_rate(self, stamp):
        """Fastest camera rotation while the frame was taken, rad/s."""
        rates = [rate for t, rate in self.gyro if abs(t - stamp) <= IMU_WINDOW_S]
        if not rates:
            # Assuming "still" trusts every frame: more stops, never fewer.
            self.get_logger().warn(
                "no gyro data from the camera, so a blurred frame counts as no limestone: "
                "bumps may stop the machine", throttle_duration_sec=30.0)
            return 0.0
        return max(rates)

    def _look(self):
        """Judge the newest frame -> (GroundView or None, tilt rate)."""
        colour, depth, info = self.colour, self.depth, self.info
        if colour is None or depth is None or info is None:
            return None, 0.0
        stamp = seconds(colour.header.stamp)
        if stamp == self.done_stamp or abs(stamp - seconds(depth.header.stamp)) > MAX_PAIR_GAP_S:
            return None, 0.0
        self.done_stamp = stamp

        bgr = colour_to_bgr(colour)
        metres = depth_to_metres(depth, self.depth_scale)
        if metres.shape != bgr.shape[:2]:
            raise ValueError(f"depth {metres.shape} is not aligned to colour {bgr.shape[:2]}; "
                             "start the camera with align_depth.enable:=true")
        # The model works at 640 wide whatever it is given, so judge the frame at
        # that size: at the camera's default 1280x720, resizing every mask up
        # again took longer than the 200 ms between ticks.
        scale = min(1.0, self.seg.size / max(bgr.shape[:2]))
        if scale < 1.0:
            size = (round(bgr.shape[1] * scale), round(bgr.shape[0] * scale))
            bgr = cv2.resize(bgr, size, interpolation=cv2.INTER_LINEAR)
            # Nearest, because averaging depth across an edge invents a surface.
            metres = cv2.resize(metres, size, interpolation=cv2.INTER_NEAREST)
        patch = ground_patch(metres, info.k[0] * scale, info.k[2] * scale, self.config)
        limestone = self.seg.union_mask(self.seg(bgr), metres.shape)
        if self.debug_pub.get_subscription_count():
            self._publish_debug(colour.header, bgr, limestone, patch)
        return ground_view(limestone, patch), self._tilt_rate(stamp)

    def _tick(self):
        state = self.gate.update(time.monotonic(), *self._look())
        if state.clear != self.was_clear:
            # Two call sites: rclpy fixes the severity per call site.
            if state.clear:
                self.get_logger().info(f"forward motion permitted: {state.reason}")
            else:
                self.get_logger().warn(f"forward motion BLOCKED: {state.reason}")
        elif not state.clear:
            self.get_logger().warn(f"still blocked: {state.reason}", throttle_duration_sec=5.0)
        self.was_clear = state.clear
        self.ok_pub.publish(Bool(data=state.clear))
        self.share_pub.publish(Float32(data=state.share))

    def _publish_debug(self, header, bgr, limestone, patch):
        out = bgr.copy()
        out[limestone] = out[limestone] // 2 + np.array([0, 110, 0], np.uint8)
        out[patch & ~limestone] = (0, 0, 255)
        out[patch & limestone] = (0, 255, 0)
        msg = Image(header=header, height=out.shape[0], width=out.shape[1],
                    encoding="bgr8", step=out.shape[1] * 3)
        # array, not bytes: rclpy checks bytes one element at a time, ~0.1 s here.
        msg.data = array("B", out.tobytes())
        self.debug_pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = LimestoneMonitor()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
