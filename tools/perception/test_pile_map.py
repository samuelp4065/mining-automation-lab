"""pile_map end to end on rendered piles: everything but the camera and the model."""

import math

import numpy as np
import pytest

from excavator_perception.height_map import build, find_piles
from pile_map import level_points, report

W, H, F = 640, 360, 455.0
INTRINSICS = (F, F, W / 2, H / 2)
CAMERA_HEIGHT = 0.19


def render(surface, pitch_deg=6.0, roll_deg=0.0, seed=0):
    """Depth image of z = surface(x, y) from the camera, with D435i-like noise -> (depth, up)."""
    p, r = math.radians(pitch_deg), math.radians(roll_deg)
    to_level = np.array([[math.cos(p), 0, math.sin(p)], [0, 1, 0], [-math.sin(p), 0, math.cos(p)]]) @ \
        np.array([[1, 0, 0], [0, math.cos(r), -math.sin(r)], [0, math.sin(r), math.cos(r)]])
    v, u = np.mgrid[:H, :W]
    rays = (np.stack([np.ones((H, W)), -(u - W / 2) / F, -(v - H / 2) / F], -1) @ to_level.T).reshape(-1, 3)
    depth = np.full(H * W, np.nan)
    # A pile may stand taller than the camera, so keep rays that climb, up to 0.2 m per metre.
    todo = np.flatnonzero(rays[:, 2] < 0.2)
    for d in np.geomspace(0.3, 3.0, 400):             # march until the ray is under the ground
        q = rays[todo] * d
        hit = q[:, 2] + CAMERA_HEIGHT <= surface(q[:, 0], q[:, 1])
        depth[todo[hit]] = d
        todo = todo[~hit]
    depth = depth.reshape(H, W)
    depth += np.random.default_rng(seed).normal(0, 1, depth.shape) * 0.001 * depth ** 2
    up = to_level.T @ [0, 0, 1]                      # level up, seen by the tilted camera
    return depth, np.array([-up[1], -up[2], up[0]])  # in the colour camera's axes


def cone(h, r, x0=1.3, y0=0.1):
    return lambda x, y: np.clip(h * (1 - np.hypot(x - x0, y - y0) / r), 0, None)


def measure(surface, **tilt):
    depth, up = render(surface, **tilt)
    points = level_points(depth, up, INTRINSICS).reshape(-1, 3)
    return build(points, np.isfinite(depth).ravel())


@pytest.mark.parametrize("pitch, roll", [(2, 0), (10, 0), (6, 5)])
def test_a_tilted_camera_measures_the_same_pile(pitch, roll):
    pile = find_piles(measure(cone(0.15, 0.22), pitch_deg=pitch, roll_deg=roll))[0]
    true = math.pi * 0.22 ** 2 * 0.15 / 3
    assert pile.volume == pytest.approx(0.5 * true, rel=0.1)     # the half that faces the camera
    assert pile.peak == pytest.approx(0.15, abs=0.015)
    assert pile.y == pytest.approx(0.1, abs=0.03)


def test_a_small_pile_is_not_missed():
    # 12 cm, 3.7 L. Only half of it shows, which an area limit has to allow for.
    piles = find_piles(measure(cone(0.12, 0.17)))
    assert len(piles) == 1
    assert piles[0].peak == pytest.approx(0.12, abs=0.015)


def test_a_pile_taller_than_the_camera():
    pile = find_piles(measure(cone(0.30, 0.43, x0=1.5)))[0]
    assert pile.peak == pytest.approx(0.30, abs=0.02)


def test_report_flags_a_bed_at_the_wrong_height():
    hm = measure(cone(0.15, 0.22))
    lines, ok = report(hm, find_piles(hm), density=1.5)
    assert ok and any("pile 1: at least" in line for line in lines)
    high = measure(lambda x, y: 0 * x + 0.10)        # a plateau where the bed should be
    lines, ok = report(high, find_piles(high), density=1.5)
    assert not ok and any("WARNING" in line for line in lines)


def test_flat_gravel_reports_no_pile():
    hm = measure(lambda x, y: 0.015 * np.sin(9 * x) * np.cos(7 * y))
    assert "no pile" in report(hm, find_piles(hm), 1.5)[0][-1]
