"""Tests for the gyro bias estimator.

No ROS, no camera. The cases that matter are the ones that would silently
bend a map: learning while driving, learning a swing as bias, and losing
track of a bias that wanders.
"""

import pytest

from excavator_perception.gyro_bias import GyroBiasConfig, GyroBiasEstimator

RATE = 200.0                    # Hz, the D435i IMU
BIAS = (0.001, -0.002, 0.0064)  # rad/s; z is the 0.37 deg/s measured on the machine


def feed(est, seconds, gyro=BIAS, start=0.0, still=True):
    """Feed `seconds` of constant gyro samples, reporting stillness at 20 Hz like /odom."""
    n = int(seconds * RATE)
    for i in range(n):
        t = start + i / RATE
        if i % 10 == 0:
            est.set_still(still, t)
        est.add(gyro, t)
    return start + n / RATE


def test_nothing_published_until_still_long_enough():
    est = GyroBiasEstimator()
    feed(est, 1.5)                                  # settle 1 s + half a window
    assert est.bias is None
    assert est.correct(BIAS) is None


def test_bias_measured_after_settle_and_one_window():
    est = GyroBiasEstimator()
    feed(est, 2.2)
    assert est.bias == pytest.approx(BIAS, abs=1e-9)
    assert est.correct(BIAS) == pytest.approx((0.0, 0.0, 0.0), abs=1e-9)


def test_nothing_learned_while_driving():
    est = GyroBiasEstimator()
    feed(est, 10.0, gyro=(0.0, 0.0, 0.5), still=False)
    assert est.bias is None


def test_swing_while_tracks_still_is_not_learned():
    """The cab turning reads as rotation with the tracks still; it must be rejected, not averaged in."""
    est = GyroBiasEstimator()
    t = feed(est, 3.0)
    feed(est, 5.0, gyro=(0.0, 0.0, 0.2), start=t)   # ~11 deg/s swing
    assert est.bias == pytest.approx(BIAS, abs=1e-9)
    assert est.rejected >= 3


def test_motion_discards_the_partial_window():
    """A window cut short by driving must not be averaged with the next still period."""
    est = GyroBiasEstimator()
    t = feed(est, 1.5)                              # half a window of the true bias
    t = feed(est, 1.0, gyro=(0.0, 0.0, 0.02), start=t, still=False)
    feed(est, 2.2, start=t)
    assert est.bias == pytest.approx(BIAS, abs=1e-9)


def test_follows_a_wandering_bias():
    est = GyroBiasEstimator(GyroBiasConfig(time_constant_s=20.0))
    t = feed(est, 3.0)
    drifted = (BIAS[0], BIAS[1], BIAS[2] + 0.002)
    feed(est, 120.0, gyro=drifted, start=t)         # several time constants
    assert est.bias[2] == pytest.approx(drifted[2], abs=1e-5)


def test_config_rejects_nonsense():
    with pytest.raises(ValueError):
        GyroBiasConfig(window_s=0.0)
