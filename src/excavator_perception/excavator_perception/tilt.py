"""How far the machine is tilted, from the D435i accelerometer and gyro. No ROS.

The URDF bolts the camera on at a fixed angle to level ground. On a bump that
is wrong, and everything decided by height goes wrong with it: 5 degrees of
nose-down lifts the floor 8 m ahead by 0.7 m, so /scan and the costmaps see a
wall of gravel. Knowing which way is up, live, puts the floor back.

Neither sensor can do it alone. The accelerometer knows which way is up but
also feels every bump and shake; the gyro follows a bump exactly but drifts.
So the gyro carries the estimate and the accelerometer pulls it back slowly,
over about 2 s (a Mahony filter, on the up direction only: heading cannot be
seen this way, and belongs to the EKF).
"""

import math

import numpy as np

__all__ = ["TiltEstimator", "roll_pitch", "level_rotation"]

GRAVITY = 9.81


def _unit(v):
    return v / np.linalg.norm(v)


def roll_pitch(up):
    """Roll and pitch (radians, + = left side up, nose down) of a body frame
    (x forward, y left, z up) in which the world's up direction is ``up``."""
    x, y, z = up
    return math.atan2(y, z), math.atan2(-x, math.hypot(y, z))


def level_rotation(up):
    """3x3 rotation taking body coordinates (x forward, y left, z up) to level
    ones with the same heading. ``up`` is the world's up direction in the body."""
    roll, pitch = roll_pitch(up)
    cr, sr, cp, sp = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch)
    return np.array([[cp, sp * sr, sp * cr], [0.0, cr, -sr], [-sp, cp * sr, cp * cr]])


class TiltEstimator:
    """Feed it every IMU sample; read ``up``, a unit vector in the IMU's frame."""

    def __init__(self, kp=0.5, ki=0.02, settle_s=0.5, max_gap_s=0.5,
                 accel_tolerance=2.0, max_bias=0.03):
        self.kp = kp                          # 1/s: the accelerometer's pull, 1/kp = 2 s
        self.ki = ki                          # 1/s^2: how fast the gyro bias is learned
        self.settle_s = settle_s              # accelerometer alone decides for this long
        self.max_gap_s = max_gap_s            # a longer silence starts over
        self.accel_tolerance = accel_tolerance  # m/s^2 off gravity = a knock, ignored
        self.max_bias = max_bias              # rad/s, as in gyro_bias.py
        self._restart()

    def _restart(self):
        self.up = None
        self.bias = np.zeros(3)
        self._t = self._first = None
        self._samples = []

    def add(self, t, accel, gyro):
        """One sample: seconds, m/s^2, rad/s. Returns ``up``, or None while settling.

        At rest an accelerometer reads +1 g straight up, not down.
        """
        if self._t is not None and not 0.0 <= t - self._t <= self.max_gap_s:
            self._restart()
        dt = 0.0 if self._t is None else t - self._t
        self._t = t
        accel, gyro = np.asarray(accel, float), np.asarray(gyro, float)

        if self.up is None:
            self._first = t if self._first is None else self._first
            self._samples.append((accel, gyro))
            if t - self._first < self.settle_s:
                return None
            a, w = (np.mean(s, axis=0) for s in zip(*self._samples))
            if np.linalg.norm(a) < 1e-3:      # no accelerometer data at all
                return None
            self.up = _unit(a)
            # Standing still at the start is the usual case, and then the gyro
            # reads nothing but its bias. Too fast to be bias: leave it at zero.
            if np.linalg.norm(w) < self.max_bias:
                self.bias = w
            self._samples = []
            return self.up

        # A direction fixed in the world turns against the body's own rotation.
        up = self.up + np.cross(self.up, gyro - self.bias) * dt
        size = np.linalg.norm(accel)
        if abs(size - GRAVITY) < self.accel_tolerance:
            error = accel / size - up
            # The rotation rate that would remove this error, seen as gyro bias.
            self.bias = self.bias - self.ki * dt * np.cross(error, up)
            size = np.linalg.norm(self.bias)
            if size > self.max_bias:
                self.bias = self.bias * self.max_bias / size
            up = up + self.kp * dt * error
        self.up = _unit(up)
        return self.up
