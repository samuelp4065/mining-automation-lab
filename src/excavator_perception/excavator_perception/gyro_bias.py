"""Gyro bias estimation, with no ROS and no camera.

The D435i gyro reads a small constant rotation when nothing is turning -- on
this unit about 0.37 deg/s, 22 deg a minute. With no magnetometer nothing
observes yaw, so imu_filter_madgwick integrates that bias straight into the
heading and the EKF follows it. A map built on that heading bends.

The fix is to measure the bias whenever the machine is known to be still and
subtract it. Track odometry says when the tracks are still. The bias is
re-estimated at every stop rather than once at start, because it wanders as
the camera warms up.

Two things can make the tracks still while the camera really turns, and the
estimator must not learn either as bias:

- the swingdrive turns the cab, and the camera rides on the cab;
- a slow drift of the whole machine on a slope, which the tracks do not see.

Both read as a rotation far larger than any bias, so a window whose mean
rate exceeds ``max_bias`` is thrown away instead of averaged in. So is a
window holding any single sample above ``max_sample``: a swing that starts
in the last moments of a window barely moves its mean, but its first fast
samples would still leak into the estimate.
"""

from dataclasses import dataclass

__all__ = ["GyroBiasConfig", "GyroBiasEstimator"]


@dataclass(frozen=True)
class GyroBiasConfig:
    """When to trust that the machine is still, and how fast to follow the bias.

    ``settle_s`` waits out the rock of the chassis after the tracks stop.
    ``window_s`` of samples are averaged into one bias measurement.
    ``time_constant_s`` is how quickly a new measurement replaces the old
    estimate: long enough to average out noise across stops, short enough to
    follow the warm-up drift.
    """

    settle_s: float = 1.0
    window_s: float = 1.0
    time_constant_s: float = 20.0
    max_bias: float = 0.03          # rad/s, ~1.7 deg/s: anything faster is real rotation
    max_sample: float = 0.1         # rad/s, ~5.7 deg/s: far above the still noise, below a swing

    def __post_init__(self):
        if min(self.settle_s, self.window_s, self.time_constant_s, self.max_bias, self.max_sample) <= 0:
            raise ValueError("every GyroBiasConfig value must be positive")


class GyroBiasEstimator:
    """Feed it every gyro sample and every stillness report; read ``bias``."""

    def __init__(self, config=GyroBiasConfig()):
        self.config = config
        #: (x, y, z) rad/s, or None until the first still window completes.
        self.bias = None
        self.rejected = 0
        self._still_since = None
        self._reset_window()

    def _reset_window(self):
        self._sum = [0.0, 0.0, 0.0]
        self._count = 0
        self._window_start = None
        self._spiked = False

    def set_still(self, still, t):
        """Report whether the tracks are still at time ``t`` (seconds)."""
        if not still:
            self._still_since = None
            self._reset_window()
        elif self._still_since is None:
            self._still_since = t

    def add(self, gyro, t):
        """One gyro sample (x, y, z) rad/s at time ``t``. Returns True when the bias was updated."""
        cfg = self.config
        if self._still_since is None or t - self._still_since < cfg.settle_s:
            return False

        if self._window_start is None:
            self._window_start = t
        for i in range(3):
            self._sum[i] += gyro[i]
        self._count += 1
        if sum(g * g for g in gyro) ** 0.5 > cfg.max_sample:
            self._spiked = True
        if t - self._window_start < cfg.window_s:
            return False

        mean = [s / self._count for s in self._sum]
        spiked = self._spiked
        self._reset_window()
        if spiked or sum(m * m for m in mean) ** 0.5 > cfg.max_bias:
            self.rejected += 1
            return False

        if self.bias is None:
            self.bias = tuple(mean)
        else:
            k = min(1.0, cfg.window_s / cfg.time_constant_s)
            self.bias = tuple(b + k * (m - b) for b, m in zip(self.bias, mean))
        return True

    def correct(self, gyro):
        """The sample with the bias removed, or None while the bias is unknown."""
        if self.bias is None:
            return None
        return tuple(g - b for g, b in zip(gyro, self.bias))
