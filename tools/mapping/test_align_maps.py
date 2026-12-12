"""Tests for aligning a sweep map to the slam_toolbox map by shared ArUco markers.

No ROS. Marker maps are made in a "big map" frame, then expressed in a sweep
frame by a known transform; align() must get that transform back, and refuse
the cases that would write markers in the wrong place.

    python3 -m pytest tools/mapping/ -q
"""

import math

import numpy as np
import pytest
import yaml

import align_maps as am
from excavator_perception.aruco_map import MapMarker, MarkerMap
from excavator_perception.map_files import write_map

DICT = "DICT_4X4_50"
SIZE = 0.148
# The parked spot in the big map: where the sweep's origin lands, and its heading.
TRUE = (2.40, -1.10, math.radians(37.0))

# Big-map markers: (id, x, y, z, yaw_deg).
BIG = [(1, 3.5, 0.2, 0.30, -120.0), (2, 1.2, -2.6, 0.31, 60.0), (3, 4.1, -2.4, 0.29, 150.0)]
SWEEP_ONLY_NEAR = (7, 3.0, -0.2, 0.30, 200.0)      # big-map position, near the shared ones
# Three shared markers ~3 m apart fix the rotation to ~0.7 deg, so a carried marker
# stays under 15 cm out to ~12 m from them. This one is ~19 m out.
SWEEP_ONLY_FAR = (8, 18.0, 10.0, 0.30, 0.0)


def to_sweep(x, y, yaw_deg, true=TRUE):
    """Big-map pose -> the sweep frame (the inverse of the transform align() finds)."""
    tx, ty, th = true
    c, s = math.cos(-th), math.sin(-th)
    dx, dy = x - tx, y - ty
    return c * dx - s * dy, s * dx + c * dy, yaw_deg - math.degrees(th)


def marker_map(rows, placeholder=False, dictionary=DICT):
    markers = {i: MapMarker(i, (x, y, z), math.radians(yaw), SIZE) for i, x, y, z, yaw in rows}
    return MarkerMap(dictionary, "map", markers, placeholder, SIZE)


def sweep_rows(rows, noise=0.0, seed=0, true=TRUE):
    rng = np.random.default_rng(seed)
    out = []
    for i, x, y, z, yaw in rows:
        sx, sy, syaw = to_sweep(x, y, yaw, true)
        if noise:
            sx, sy = sx + rng.normal(0, noise), sy + rng.normal(0, noise)
        out.append((i, sx, sy, z, syaw))
    return out


# --------------------------------------------------------------------------

def test_fit_rigid_2d_is_exact_without_noise():
    rng = np.random.default_rng(1)
    src = rng.uniform(-3, 3, (5, 2))
    th = 1.1
    R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    dst = src @ R.T + [0.7, -2.0]
    x, y, yaw = am.fit_rigid_2d(src, dst)
    assert (x, y, yaw) == pytest.approx((0.7, -2.0, th))


def test_align_recovers_the_parked_spot():
    al = am.align(marker_map(sweep_rows(BIG, noise=0.02)), marker_map(BIG))
    assert al.ok, al.problems
    assert al.x == pytest.approx(TRUE[0], abs=0.05)
    assert al.y == pytest.approx(TRUE[1], abs=0.05)
    assert math.degrees(al.yaw) == pytest.approx(math.degrees(TRUE[2]), abs=1.5)
    assert [m.id for m in al.shared] == [1, 2, 3]


def test_one_shared_marker_is_not_enough():
    al = am.align(marker_map(sweep_rows(BIG[:1])), marker_map(BIG))
    assert not al.ok
    assert "need 2" in al.problems[0]


def test_a_moved_marker_refuses_the_alignment():
    moved = [list(r) for r in BIG]
    moved[2][1] += 0.40                                   # marker 3 moved 40 cm after the sweep
    al = am.align(marker_map(sweep_rows(BIG)), marker_map([tuple(r) for r in moved]))
    assert not al.ok
    assert any("cm from where the others put it" in p for p in al.problems)


def test_a_turned_marker_refuses_the_alignment():
    turned = [list(r) for r in BIG]
    turned[0][4] += 20.0
    al = am.align(marker_map(sweep_rows(BIG)), marker_map([tuple(r) for r in turned]))
    assert not al.ok
    assert any("faces" in p for p in al.problems)


def test_markers_close_together_cannot_fix_the_rotation():
    close = [(1, 3.0, 0.0, 0.3, 180.0), (2, 3.0, 0.4, 0.3, 180.0)]
    al = am.align(marker_map(sweep_rows(close)), marker_map(close))
    assert not al.ok
    assert any("too close together" in p for p in al.problems)


def test_placeholder_and_dictionary_mismatch_are_refused():
    assert not am.align(marker_map(sweep_rows(BIG)), marker_map(BIG, placeholder=True)).ok
    assert not am.align(marker_map(sweep_rows(BIG), dictionary="DICT_5X5_50"), marker_map(BIG)).ok


def test_near_markers_are_carried_and_far_ones_refused():
    src = marker_map(sweep_rows(BIG + [SWEEP_ONLY_NEAR, SWEEP_ONLY_FAR]))
    dst = marker_map(BIG)
    al = am.align(src, dst)
    assert al.ok
    entries, carried, refused = am.carry_markers(src, dst, al, source="sweep")
    assert [i for i, _ in carried] == [7]
    assert [i for i, _ in refused] == [8]
    e7 = next(e for e in entries if e.id == 7)
    assert e7.xyz[:2] == pytest.approx(SWEEP_ONLY_NEAR[1:3], abs=1e-6)
    assert math.remainder(math.radians(e7.yaw_deg - SWEEP_ONLY_NEAR[4]), math.tau) == pytest.approx(0, abs=1e-6)
    assert {e.id for e in entries} == {1, 2, 3, 7}


def test_waypoints_turn_with_the_map():
    al = am.align(marker_map(sweep_rows(BIG)), marker_map(BIG))
    sx, sy, syaw = to_sweep(2.0, 0.5, 90.0)
    out = am.carry_waypoints({"dump": am.wp.Waypoint(sx, sy, syaw)}, al)
    w, err = out["dump"]
    assert (w.x, w.y) == pytest.approx((2.0, 0.5), abs=1e-6)
    assert w.yaw_deg == pytest.approx(90.0, abs=1e-6)
    assert err < 0.15


def _write_markers(path, rows):
    data = {"dictionary": DICT, "frame_id": "map", "marker_size": SIZE,
            "markers": [{"id": i, "xyz": [x, y, z], "yaw_deg": yaw} for i, x, y, z, yaw in rows]}
    path.write_text(yaml.safe_dump(data))


def _box_map(base, box, res=0.05, half=6.0):
    """A map_server map of an axis-aligned box's walls, centred on the origin."""
    n = int(2 * half / res)
    data = np.full((n, n), -1, dtype=int)
    xs = -half + (np.arange(n) + 0.5) * res
    X, Y = np.meshgrid(xs, xs)                     # row 0 = bottom
    xmin, xmax, ymin, ymax = box
    inside = (X > xmin) & (X < xmax) & (Y > ymin) & (Y < ymax)
    data[inside] = 0
    near = np.minimum.reduce([abs(X - xmin), abs(X - xmax), abs(Y - ymin), abs(Y - ymax)]) < res
    data[near & (X > xmin - res) & (X < xmax + res) & (Y > ymin - res) & (Y < ymax + res)] = 100
    write_map(base, n, n, res, (-half, -half, 0.0, 1.0), data.ravel().tolist())


def test_cli_writes_carried_markers_and_an_overlay_that_lines_up(tmp_path):
    sweep_dir = tmp_path / "sweep"
    sweep_dir.mkdir()
    big = tmp_path / "aruco_map.yaml"
    _write_markers(big, BIG)

    # The same room in both frames: a big-map box, and its walls seen from the sweep.
    # Only an unrotated box is easy to draw, so this transform is a translation.
    shift = (1.0, -0.5, 0.0)
    _write_markers(sweep_dir / "aruco_map.yaml", sweep_rows(BIG + [SWEEP_ONLY_NEAR], true=shift))
    _box_map(tmp_path / "pit_map", (-1.0, 5.0, -3.5, 1.5))
    _box_map(sweep_dir / "map", (-2.0, 4.0, -3.0, 2.0))             # the same box, shifted
    code = am.main([str(sweep_dir / "aruco_map.yaml"), str(big), "--out", str(big),
                    "--overlay", str(tmp_path / "align.png"), "--map", str(tmp_path / "pit_map.yaml")])
    assert code == 0

    merged = MarkerMap.load(big)
    assert set(merged.markers) == {1, 2, 3, 7}
    assert (tmp_path / "aruco_map.yaml.bak").exists()
    assert "carried from" in big.read_text()

    import cv2
    img = cv2.imread(str(tmp_path / "align.png"))
    red = (img[..., 2] == 255) & (img[..., 0] == 0) & (img[..., 1] == 0)
    black = (img.sum(axis=2) == 0)
    assert red.sum() > 100
    assert black.sum() < red.sum() * 0.2, "the sweep's walls do not cover the big map's"


def test_cli_writes_nothing_when_not_aligned(tmp_path):
    sweep = tmp_path / "sweep.yaml"
    big = tmp_path / "big.yaml"
    _write_markers(sweep, sweep_rows(BIG[:1] + [SWEEP_ONLY_NEAR]))
    _write_markers(big, BIG)
    before = big.read_text()
    assert am.main([str(sweep), str(big), "--out", str(big)]) == 1
    assert big.read_text() == before
    assert not (tmp_path / "big.yaml.bak").exists()
