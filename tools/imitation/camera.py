"""Latest aligned colour + depth from the RealSense, on a background thread.

The teleop loop must never wait on the camera: a blocked loop is a loop
whose track deadman is not running. So frames are grabbed continuously on
a thread, and the loop only ever takes whatever arrived last.

Frames are downscaled before they are handed out. ACT-style policies train
at a few hundred pixels across; recording full resolution only makes the
dataset bigger and the upload to the training machine slower.
"""

import threading
import time

import cv2
import numpy as np


class LatestFrames:
    def __init__(self, width=640, height=480, fps=30, out_width=320):
        import pyrealsense2 as rs

        self._rs = rs
        self.pipe = rs.pipeline()
        cfg = rs.config()
        cfg.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
        cfg.enable_stream(rs.stream.depth, 848, 480, rs.format.z16, fps)
        profile = self.pipe.start(cfg)
        self.align = rs.align(rs.stream.color)
        self.depth_scale = profile.get_device().first_depth_sensor().get_depth_scale()

        self.scale = out_width / width
        self.size = (out_width, int(round(height * self.scale)))
        intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        # Intrinsics at the SAVED size, so anything reading the dataset can
        # deproject depth without knowing the capture resolution.
        self.intrinsics = {"fx": intr.fx * self.scale, "fy": intr.fy * self.scale,
                           "cx": intr.ppx * self.scale, "cy": intr.ppy * self.scale}

        self._lock = threading.Lock()
        self._latest = None             # (stamp, color, depth_mm)
        self._running = True
        self._error = None
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        while self._running:
            try:
                frames = self.pipe.wait_for_frames(2000)
            except RuntimeError as exc:         # timeout or unplugged
                self._error = exc
                continue
            frames = self.align.process(frames)
            c, d = frames.get_color_frame(), frames.get_depth_frame()
            if not c or not d:
                continue
            color = cv2.resize(np.asanyarray(c.get_data()), self.size, interpolation=cv2.INTER_AREA)
            # Nearest, never interpolate depth: averaging across an edge
            # invents surfaces halfway between the bucket and the wall.
            depth_m = np.asanyarray(d.get_data()) * self.depth_scale
            depth_mm = cv2.resize(np.clip(depth_m * 1000.0, 0, 65535).astype(np.uint16),
                                  self.size, interpolation=cv2.INTER_NEAREST)
            with self._lock:
                self._latest = (time.monotonic(), color, depth_mm)
            self._error = None

    def latest(self, max_age=0.5):
        """(color, depth_mm), or (None, None) if nothing fresh has arrived."""
        with self._lock:
            item = self._latest
        if item is None or time.monotonic() - item[0] > max_age:
            return None, None
        return item[1], item[2]

    @property
    def error(self):
        return self._error

    def close(self):
        self._running = False
        self._thread.join(timeout=3)
        try:
            self.pipe.stop()
        except RuntimeError:
            pass
