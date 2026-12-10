"""Tests for the height map, on ground and piles of known shape. No ROS, no camera."""

import math

import numpy as np
import pytest

from excavator_perception.height_map import build, find_piles


def ground(height, spacing=0.008, noise=0.002, keep=lambda x, y: True, seed=0):
    """Points of a surface z = height(x, y), seen from straight above."""
    x, y = np.meshgrid(np.arange(0.3, 2.6, spacing), np.arange(-1.3, 1.3, spacing), indexing="ij")
    z = height(x, y) + np.random.default_rng(seed).normal(0, noise, x.shape)
    mask = np.broadcast_to(keep(x, y), x.shape)
    return np.c_[x[mask], y[mask], z[mask]]


def cone(h, r, cx=1.4, cy=0.2):
    return lambda x, y: np.clip(h * (1 - np.hypot(x - cx, y - cy) / r), 0, None)


def tilted(shape, z0=-0.19, sx=math.tan(math.radians(3)), sy=-math.tan(math.radians(2))):
    """The same shape standing on a bed that is neither level nor at z = 0."""
    return lambda x, y: shape(x, y) + z0 + sx * x + sy * y


def rock(points):
    return np.ones(len(points), bool)


@pytest.mark.parametrize("h, r", [(0.20, 0.30), (0.12, 0.25), (0.30, 0.45)])
def test_cone_volume_height_and_place(h, r):
    pts = ground(tilted(cone(h, r)))
    hm = build(pts, rock(pts))
    piles = find_piles(hm)
    assert len(piles) == 1
    assert piles[0].volume == pytest.approx(math.pi * r * r * h / 3, rel=0.10)
    assert piles[0].peak == pytest.approx(h, abs=0.02)
    assert (piles[0].x, piles[0].y) == pytest.approx((1.4, 0.2), abs=0.02)


def test_flat_and_lumpy_beds_hold_no_pile():
    for shape in (lambda x, y: 0 * x, lambda x, y: 0.015 * np.sin(12 * x) * np.cos(9 * y)):
        pts = ground(tilted(shape))
        hm = build(pts, rock(pts))
        assert np.nanmax(np.abs(hm.height)) < 0.04
        assert find_piles(hm) == []


def test_two_piles_come_out_biggest_first():
    small, big = cone(0.10, 0.2, 1.0, -0.7), cone(0.2, 0.35, 1.7, 0.5)
    pts = ground(tilted(lambda x, y: small(x, y) + big(x, y)))
    piles = find_piles(build(pts, rock(pts)))
    assert [round(p.y, 1) for p in piles] == [0.5, -0.7]
    assert not (piles[0].cells & piles[1].cells).any()


def test_hole_is_below_the_bed_and_not_a_pile():
    pts = ground(tilted(lambda x, y: -cone(0.1, 0.3)(x, y)))
    hm = build(pts, rock(pts))
    assert np.nanmin(hm.height) == pytest.approx(-0.1, abs=0.02)
    assert find_piles(hm) == []


def test_the_shadow_behind_a_pile_stays_unknown():
    # Seen from the machine: nothing behind the crest, for half a metre.
    def keep(x, y):
        return ~((x > 1.4) & (x < 1.9) & (abs(y - 0.2) < 0.3))
    pts = ground(tilted(cone(0.2, 0.3)), keep=keep)
    hm = build(pts, rock(pts))
    i = int((1.6 - hm.x0) / hm.resolution)
    j = int((0.2 - hm.y0) / hm.resolution)
    assert np.isnan(hm.height[i, j]) and not hm.limestone[i, j]
    full = math.pi * 0.3 ** 2 * 0.2 / 3
    assert find_piles(hm)[0].volume == pytest.approx(full / 2, rel=0.15)


def test_striped_far_ground_is_bridged():
    pts = ground(tilted(lambda x, y: 0 * x), keep=lambda x, y: (x < 1.3) | (np.floor(x / 0.01) % 9 == 0))
    hm = build(pts, rock(pts))
    assert np.isfinite(hm.height).mean() > 0.95


def test_the_arm_is_seen_but_never_limestone_or_a_pile():
    def shape(x, y):
        arm = (abs(y) < 0.1) & (x < 1.0)
        return np.where(arm, 0.25, 0.0)
    pts = ground(tilted(shape))
    is_rock = ~((abs(pts[:, 1]) < 0.1) & (pts[:, 0] < 1.0))
    hm = build(pts, is_rock)
    i, j = int((0.7 - hm.x0) / hm.resolution), int((0.0 - hm.y0) / hm.resolution)
    assert hm.height[i, j] == pytest.approx(0.25, abs=0.01)
    assert not hm.limestone[i, j]
    assert find_piles(hm) == []


def test_bad_points_are_ignored_and_no_limestone_is_an_error():
    pts = ground(tilted(cone(0.2, 0.3)))
    bad = np.r_[pts, np.full((500, 3), np.nan), np.tile([np.inf, 0, 0], (5, 1))]
    assert find_piles(build(bad, rock(bad)))[0].peak == pytest.approx(0.2, abs=0.02)
    with pytest.raises(ValueError, match="limestone"):
        build(pts, np.zeros(len(pts), bool))
