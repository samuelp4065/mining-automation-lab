"""Swing target conversion: the one gate between a ROS message and the cab."""

import math

import pytest

from excavator_control.drive_config import SWING_LIMITS_COUNTS, swing_counts


def test_left_is_positive_tenths_of_a_degree():
    assert swing_counts(math.radians(90)) == 900
    assert swing_counts(math.radians(-90)) == -900
    assert swing_counts(0.0) == 0


def test_limits_are_inclusive():
    low, high = SWING_LIMITS_COUNTS
    assert swing_counts(math.radians(high / 10)) == high
    assert swing_counts(math.radians(low / 10)) == low


# One degree past each limit, and a whole turn.
@pytest.mark.parametrize("deg", [SWING_LIMITS_COUNTS[1] / 10 + 1, SWING_LIMITS_COUNTS[0] / 10 - 1, 360])
def test_out_of_range_refused_not_clamped(deg):
    with pytest.raises(ValueError, match="outside"):
        swing_counts(math.radians(deg))


@pytest.mark.parametrize("bad", [math.nan, math.inf])
def test_non_finite_refused(bad):
    with pytest.raises(ValueError):
        swing_counts(bad)
