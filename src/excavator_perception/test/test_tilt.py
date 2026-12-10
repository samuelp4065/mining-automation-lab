"""Tests for the tilt estimate. No ROS, no camera."""

import math

import numpy as np
import pytest

from excavator_perception.tilt import TiltEstimator, level_rotation, roll_pitch

HZ = 200
G = 9.81


def rot(roll, pitch):
    cr, sr, cp, sp = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch)
    return np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]]) @ \
        np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])


def drive(pitch_of_t, seconds, bias=(0, 0, 0), push=lambda t: (0, 0, 0), noise=0.0, est=None):
    """Simulated IMU on a body pitching as pitch_of_t says; returns (truth, estimate) in degrees."""
    est, rng = est or TiltEstimator(), np.random.default_rng(0)
    truth, got = [], []
    for k in range(int(seconds * HZ)):
        t = k / HZ
        pitch = pitch_of_t(t)
        rate = (pitch_of_t(t + 1e-4) - pitch_of_t(t - 1e-4)) / 2e-4
        accel = rot(0, pitch).T @ (np.array([0, 0, G]) + push(t)) + rng.normal(0, noise, 3)
        up = est.add(t, accel, np.array([0, rate, 0]) + bias)
        if up is not None:
            truth.append(math.degrees(pitch))
            got.append(math.degrees(roll_pitch(up)[1]))
    return np.array(truth), np.array(got)


def worst(result):
    return np.abs(result[0] - result[1]).max()


@pytest.mark.parametrize("roll, pitch", [(0, 0), (5, 0), (0, 8), (-12, 20), (30, -25)])
def test_roll_and_pitch_come_back_out(roll, pitch):
    r, p = math.radians(roll), math.radians(pitch)
    up = rot(r, p).T @ [0, 0, 1]
    assert roll_pitch(up) == pytest.approx((r, p))
    assert level_rotation(up) == pytest.approx(rot(r, p))
    assert level_rotation(up) @ up == pytest.approx([0, 0, 1])


def test_nose_down_is_positive_pitch_and_puts_the_floor_back():
    # Nose down, a floor point ahead looks too high in body coordinates.
    pitch = math.radians(6)
    body_point = rot(0, pitch).T @ [8.0, 0.0, 0.0]
    assert body_point[2] > 0.8
    assert (level_rotation(rot(0, pitch).T @ [0, 0, 1]) @ body_point)[2] == pytest.approx(0.0)


def test_silent_until_settled():
    est = TiltEstimator(settle_s=0.5)
    assert est.add(0.0, (0, 0, G), (0, 0, 0)) is None
    assert est.add(0.2, (0, 0, G), (0, 0, 0)) is None
    assert est.add(0.5, (0, 0, G), (0, 0, 0)) == pytest.approx([0, 0, 1])


def test_follows_a_bump():
    # 8 degrees nose-down and back within a second, once settled.
    def bump(t):
        return math.radians(8) * math.sin(math.pi * (t - 2)) ** 2 if 2 < t < 3 else 0.0
    assert worst(drive(bump, 5, noise=0.3)) < 0.5


def test_shaking_does_not_tilt_it():
    # 3 m/s^2 fore and aft at 5 Hz: the accelerometer alone would swing 17 degrees.
    result = drive(lambda t: 0.0, 10, push=lambda t: (3 * math.sin(10 * math.pi * t), 0, 0) if t > 1 else (0, 0, 0))
    assert worst(result) < 1.0


def test_a_knock_is_ignored():
    result = drive(lambda t: 0.0, 5, push=lambda t: (30, 0, 0) if 2 < t < 2.1 else (0, 0, 0))
    assert worst(result) < 0.2


def test_holds_a_slope_rather_than_drifting_back_to_level():
    def ramp(t):
        return math.radians(10) * min(max(t - 1, 0) / 2, 1)
    truth, got = drive(ramp, 60)
    assert np.abs(truth - got).max() < 0.5
    assert got[-1] == pytest.approx(10, abs=0.1)


def test_gyro_bias_is_removed():
    # 0.37 deg/s, as measured on this unit: alone it would drift 22 deg a minute.
    bias = (0, math.radians(0.37), 0)
    assert worst(drive(lambda t: 0.0, 60, bias=bias)) < 0.1
    # Started while already rocking, the bias cannot be read off; it is learned.
    result = drive(lambda t: math.radians(3) * math.sin(4 * t), 120, bias=bias)
    assert np.abs(result[0] - result[1])[-2000:].max() < 0.5


def test_starts_over_after_a_gap_and_after_time_jumps_back():
    est = TiltEstimator()
    drive(lambda t: 0.0, 2, est=est)
    assert est.up is not None
    assert est.add(9.0, (0, 0, G), (0, 0, 0)) is None
    assert est.add(1.0, (0, 0, G), (0, 0, 0)) is None


def test_no_accelerometer_never_claims_to_know():
    est = TiltEstimator()
    assert all(est.add(k / HZ, (0, 0, 0), (0, 0, 0)) is None for k in range(400))
