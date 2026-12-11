"""Tests for surveying ArUco markers into the map from the machine's own pose.

Each test stands the machine at known poses, projects a marker through a
camera mounted like the real one, and checks the survey gets the marker back
-- or refuses, for the views and mistakes that would otherwise end up as a
confidently wrong marker map.
"""

import math
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from excavator_perception.aruco_map import MarkerDetector, MarkerMap, invert, solve_pose
from excavator_perception.aruco_survey import (
    MapEntry, MarkerSurvey, SurveyConfig, marker_map_text, merge_entries, pose_delta,
    write_atomic,
)
from test_aruco_map import DIST, K, PIT, T_base_cam, T_map_base, facing, project, render

MARKER = PIT.markers[4]         # on the -y wall at (3, -2, 0.5), facing +y
SIZE = MARKER.size


def corners_px(marker, T_map_cam, k=K, dist=DIST, noise_px=0.0, rng=None):
    T_cam_map = invert(T_map_cam)
    r, _ = cv2.Rodrigues(T_cam_map[:3, :3])
    px, _ = cv2.projectPoints(marker.corners_map(), r, T_cam_map[:3, 3], k, dist)
    px = px.reshape(4, 2)
    if noise_px:
        px = px + rng.normal(0, noise_px, px.shape)
    return px


def stand(survey, angle_deg, frames=15, dist_m=1.1, noise_px=0.0, rng=None, amcl_error=None,
          marker=MARKER, size_marker=None):
    """Stop the machine dist_m from the marker, angle_deg off its normal, and
    feed `frames` frames. amcl_error=(dx, dy, dyaw_deg) is where TF thinks the
    machine is, relative to where it really is."""
    cam = T_base_cam()
    true_pose = facing(marker, dist_m, angle_deg)
    T_true = T_map_base(*true_pose) @ cam
    believed = true_pose
    if amcl_error is not None:
        dx, dy, dyaw = amcl_error
        believed = (true_pose[0] + dx, true_pose[1] + dy, true_pose[2] + math.radians(dyaw))
    T_believed = T_map_base(*believed) @ cam
    seen = size_marker or marker
    for _ in range(frames):
        survey.add({marker.id: corners_px(seen, T_true, noise_px=noise_px, rng=rng)},
                   T_believed, K, DIST)
    return T_believed


def check(result, marker=MARKER, tol_m=1e-3, tol_deg=0.05):
    assert math.dist(result.xyz, marker.xyz) < tol_m, (result.xyz, marker.xyz)
    assert abs(math.degrees(math.remainder(result.yaw - marker.yaw, math.tau))) < tol_deg


# ---- solving --------------------------------------------------------------------

def test_two_stops_exact():
    s = MarkerSurvey()
    stand(s, 35)
    stand(s, -35)
    assert len(s.stops) == 2
    r = s.solve(MARKER.id, SIZE)
    assert r.ok, r.problems
    check(r, tol_m=1e-4, tol_deg=0.01)
    assert r.spread_m < 1e-4


def test_noisy_corners_average_out():
    rng = np.random.default_rng(1)
    s = MarkerSurvey()
    stand(s, 35, frames=30, noise_px=0.5, rng=rng)
    stand(s, -40, frames=30, noise_px=0.5, rng=rng)
    r = s.solve(MARKER.id, SIZE)
    assert r.ok, r.problems
    check(r, tol_m=0.01, tol_deg=1.0)


def test_lens_distortion_is_undone():
    """The RealSense colour camera reports a distortion model; corners must be
    undistorted before the pinhole fit or every survey is bent."""
    dist = np.array([0.12, -0.25, 0.001, -0.002, 0.1])
    s = MarkerSurvey()
    cam = T_base_cam()
    for angle in (35, -35):
        T = T_map_base(*facing(MARKER, 1.1, angle)) @ cam
        for _ in range(12):
            s.add({MARKER.id: corners_px(MARKER, T, dist=dist)}, T, K, dist)
    r = s.solve(MARKER.id, SIZE)
    assert r.ok, r.problems
    check(r, tol_m=1e-3, tol_deg=0.05)


def test_rendered_images_end_to_end():
    """Real detector on drawn markers: pins the corner order and axis convention."""
    cam = T_base_cam()
    s = MarkerSurvey(SurveyConfig(min_frames_per_stop=1))
    detector = MarkerDetector("DICT_5X5_50")
    for angle in (35, -35):
        T = T_map_base(*facing(MARKER, 1.1, angle)) @ cam
        truth = project(PIT, T)
        assert MARKER.id in truth
        det = detector.detect(render({MARKER.id: truth[MARKER.id]}))
        assert set(det) == {MARKER.id}
        s.add(det, T, K, DIST)
    r = s.solve(MARKER.id, SIZE)
    assert r.ok, r.problems
    check(r, tol_m=0.03, tol_deg=1.5)


def test_surveyed_map_localises_like_the_true_one():
    """The point of the survey: fixes from the surveyed map match fixes from the truth."""
    rng = np.random.default_rng(4)
    s = MarkerSurvey()
    stand(s, 35, frames=30, noise_px=0.5, rng=rng)
    stand(s, -40, frames=30, noise_px=0.5, rng=rng)
    r = s.solve(MARKER.id, SIZE)
    surveyed = MarkerMap.from_dict(yaml.safe_load(marker_map_text(
        merge_entries(None, [r], "DICT_5X5_50"), "DICT_5X5_50", SIZE)))
    cam = T_base_cam()
    pose = facing(MARKER, 1.0, 45)
    det = project(PIT, T_map_base(*pose) @ cam)
    est = solve_pose(det, surveyed, K, DIST, invert(cam))
    assert math.hypot(est.x - pose[0], est.y - pose[1]) < 0.03
    assert abs(math.degrees(math.remainder(est.yaw - pose[2], math.tau))) < 1.5


# ---- refusing --------------------------------------------------------------------

def test_one_stop_is_not_a_survey():
    s = MarkerSurvey()
    stand(s, 35)
    r = s.solve(MARKER.id, SIZE)
    assert not r.ok
    assert any("need 2" in p for p in r.problems)
    check(r, tol_m=1e-3)        # the estimate is still shown


@pytest.mark.parametrize("angle_deg, dist_m, reason", [
    (5, 1.1, "head-on"),        # yaw unobservable
    (35, 2.5, "px across"),     # too small: mirror flips
])
def test_stops_the_localizer_would_not_trust_are_rejected(angle_deg, dist_m, reason):
    s = MarkerSurvey()
    stand(s, angle_deg, dist_m=dist_m)
    r = s.solve(MARKER.id, SIZE)
    assert r.stops[0].rejected and reason in r.stops[0].rejected
    assert not r.ok


def test_too_few_frames_rejected():
    s = MarkerSurvey()
    stand(s, 35, frames=3)
    stand(s, -35, frames=3)
    r = s.solve(MARKER.id, SIZE)
    assert all("frames" in st.rejected for st in r.stops)
    assert not r.ok


def test_amcl_disagreeing_between_stops_is_caught():
    """Only comparing stops can see AMCL error: each stop alone fits perfectly."""
    s = MarkerSurvey()
    stand(s, 35)
    stand(s, -35, amcl_error=(0.15, 0.0, 0.0))
    r = s.solve(MARKER.id, SIZE)
    assert all(st.reprojection_px < 0.01 for st in r.stops)
    assert not r.ok
    assert any("disagree" in p for p in r.problems)


def test_wrong_size_is_caught():
    """A mis-measured print scales range along each line of sight; two lines of
    sight then meet in different places."""
    s = MarkerSurvey()
    stand(s, 35)
    stand(s, -35)
    r = s.solve(MARKER.id, SIZE * 1.10)
    assert any("disagree" in p for p in r.problems)


@pytest.mark.parametrize("quarter_turns", [-1, 1, 2])     # sideways both ways, upside down
def test_marker_hung_rotated_is_named(quarter_turns):
    s = MarkerSurvey()
    cam = T_base_cam()
    for angle in (35, -35):
        T = T_map_base(*facing(MARKER, 1.1, angle)) @ cam
        for _ in range(12):
            # Rotated on the wall: the detector's top-left corner is physically
            # another corner of the square.
            s.add({MARKER.id: np.roll(corners_px(MARKER, T), quarter_turns, axis=0)}, T, K, DIST)
    r = s.solve(MARKER.id, SIZE)
    assert not r.ok
    assert all("rotated" in st.rejected for st in r.stops)


def test_each_stop_counts_once():
    """A long stop must not outvote a short one: AMCL error is per stop."""
    cfg = SurveyConfig(max_frames_per_stop=100)
    s = MarkerSurvey(cfg)
    stand(s, 35, frames=100, amcl_error=(0.0, 0.04, 0.0))
    stand(s, -35, frames=10, amcl_error=(0.0, -0.04, 0.0))
    r = s.solve(MARKER.id, SIZE)
    assert abs(r.xyz[1] - MARKER.xyz[1]) < 0.01      # frame-weighted would be ~0.033


# ---- stops ------------------------------------------------------------------------

def test_pose_delta():
    a = T_map_base(1.0, 2.0, 0.3)
    b = T_map_base(1.3, 2.4, 0.3 + math.radians(10))
    d, ang = pose_delta(a, b)
    assert d == pytest.approx(0.5)
    assert math.degrees(ang) == pytest.approx(10.0)
    assert pose_delta(a, a) == pytest.approx((0.0, 0.0), abs=1e-6)


def test_stops_group_by_where_the_camera_stood():
    s = MarkerSurvey()
    T = T_map_base(1.0, 0.0, 0.0) @ T_base_cam()
    nudge = T_map_base(0.03, 0.0, math.radians(1)) @ T
    moved = T_map_base(0.30, 0.0, 0.0) @ T
    turned = T_map_base(1.0, 0.0, math.radians(20)) @ T_base_cam()
    assert [s.stop_of(t) for t in (T, nudge, moved, T, turned)] == [0, 0, 1, 0, 2]


def test_frames_beyond_the_cap_are_counted_not_kept():
    s = MarkerSurvey(SurveyConfig(max_frames_per_stop=5))
    stand(s, 35, frames=12)
    assert s.frames_at(MARKER.id, 0) == 12
    assert len(s.frames[(MARKER.id, 0)]) == 5


# ---- the file -------------------------------------------------------------------

def test_map_text_round_trips():
    entries = [MapEntry(3, (1.2345, -2.0, 0.5), 450.0, 0.148, "2 stops"),
               MapEntry(7, (0.0, 1.0, 0.31), -90.0, 0.30)]
    text = marker_map_text(entries, "DICT_4X4_50", 0.148, written="2026-12-11 10:00")
    m = MarkerMap.from_dict(yaml.safe_load(text))
    assert not m.placeholder
    assert m.dictionary == "DICT_4X4_50" and m.marker_size == pytest.approx(0.148)
    assert m.markers[3].xyz == pytest.approx((1.234, -2.0, 0.5), abs=1e-3)
    assert math.degrees(m.markers[3].yaw) == pytest.approx(90.0)     # wrapped
    assert m.markers[7].size == pytest.approx(0.30)
    assert "size" not in text.splitlines()[-2]                        # default size not repeated
    assert "# 2 stops" in text


def test_merge_keeps_unsurveyed_markers_and_replaces_resurveyed_ones():
    s = MarkerSurvey()
    stand(s, 35)
    stand(s, -35)
    new = s.solve(MARKER.id, SIZE)
    old = MarkerMap.from_dict({"dictionary": "DICT_5X5_50", "marker_size": SIZE, "markers": [
        {"id": MARKER.id, "xyz": [9, 9, 9], "yaw_deg": 0},
        {"id": 1, "xyz": [6, 1.5, 0.5], "yaw_deg": 180}]})
    entries = {e.id: e for e in merge_entries(old, [new], "DICT_5X5_50")}
    assert entries[1].xyz == (6, 1.5, 0.5)
    assert math.dist(entries[MARKER.id].xyz, MARKER.xyz) < 1e-3


def test_merge_refuses_placeholder_and_mixed_dictionaries():
    placeholder = MarkerMap.from_dict({"placeholder": True, "marker_size": 0.15,
                                       "markers": [{"id": 0, "xyz": [0, 0, 0]}]})
    with pytest.raises(ValueError, match="placeholder"):
        merge_entries(placeholder, [], "DICT_5X5_50")
    other = MarkerMap.from_dict({"dictionary": "DICT_4X4_50", "marker_size": 0.15,
                                 "markers": [{"id": 0, "xyz": [0, 0, 0]}]})
    with pytest.raises(ValueError, match="dictionar"):
        merge_entries(other, [], "DICT_5X5_50")


def test_write_atomic(tmp_path):
    path = tmp_path / "maps" / "aruco_map.yaml"
    write_atomic(path, "a: 1\n")
    write_atomic(path, "a: 2\n")
    assert path.read_text() == "a: 2\n"
    assert [p.name for p in path.parent.iterdir()] == ["aruco_map.yaml"]


def test_shipped_example_map_is_marked_placeholder():
    """Its positions are made up. Unmarked, correct_amcl would yank AMCL to them."""
    path = Path(__file__).resolve().parents[1] / "config" / "aruco_map.yaml"
    assert MarkerMap.load(path).placeholder
