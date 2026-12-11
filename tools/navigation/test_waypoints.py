import math

import pytest

from waypoints import (
    Target, Waypoint, angle_diff_deg, heading_deg, initial_pose_covariance, load_waypoints,
    marker_target, parse_target, quaternion_to_yaw, resolve_yaw_deg, save_waypoint,
    validate_name, yaw_to_quaternion,
)


# ---- names -------------------------------------------------------------------

@pytest.mark.parametrize("name", ["dump", "face_2", "Pile-A", "_park"])
def test_valid_names(name):
    assert validate_name(name) == name


@pytest.mark.parametrize("name", ["3", "-1.5", "1e3", ".5", "", "has space", "face/2"])
def test_names_that_could_be_misread_are_refused(name):
    # A numeric-looking name would make "nav_goal.py 3" ambiguous.
    with pytest.raises(ValueError):
        validate_name(name)


# ---- file round trip -----------------------------------------------------------

def test_missing_file_is_empty(tmp_path):
    assert load_waypoints(tmp_path / "none.yaml") == {}


def test_save_then_load_round_trip(tmp_path):
    path = tmp_path / "w.yaml"
    assert save_waypoint(path, "dump", Waypoint(1.2, -0.4, 90.0)) is None
    save_waypoint(path, "face", Waypoint(3.0, 0.5, -45.0))
    assert load_waypoints(path) == {
        "dump": Waypoint(1.2, -0.4, 90.0),
        "face": Waypoint(3.0, 0.5, -45.0),
    }


def test_resave_replaces_one_and_keeps_the_rest(tmp_path):
    path = tmp_path / "w.yaml"
    save_waypoint(path, "dump", Waypoint(1.0, 1.0, 0.0))
    save_waypoint(path, "face", Waypoint(2.0, 2.0, 0.0))
    previous = save_waypoint(path, "dump", Waypoint(5.0, 5.0, 10.0))
    assert previous == Waypoint(1.0, 1.0, 0.0)
    assert load_waypoints(path) == {
        "dump": Waypoint(5.0, 5.0, 10.0),
        "face": Waypoint(2.0, 2.0, 0.0),
    }


def test_save_creates_the_directory(tmp_path):
    path = tmp_path / "maps" / "w.yaml"
    save_waypoint(path, "dump", Waypoint(0.0, 0.0, 0.0))
    assert "dump" in load_waypoints(path)


def test_save_leaves_no_temporary_files(tmp_path):
    save_waypoint(tmp_path / "w.yaml", "dump", Waypoint(0.0, 0.0, 0.0))
    assert [p.name for p in tmp_path.iterdir()] == ["w.yaml"]


@pytest.mark.parametrize("body", [
    "- just\n- a list\n",
    "waypoints: [1, 2]\n",
    "waypoints:\n  dump: {x: 1.0, y: 2.0}\n",            # no yaw_deg
    "waypoints:\n  dump: {x: one, y: 2.0, yaw_deg: 0}\n",
    "waypoints:\n  dump: {x: .nan, y: 2.0, yaw_deg: 0}\n",
    "waypoints:\n  3: {x: 1.0, y: 2.0, yaw_deg: 0}\n",   # numeric name
])
def test_malformed_file_raises_rather_than_loading_nothing(tmp_path, body):
    path = tmp_path / "w.yaml"
    path.write_text(body)
    with pytest.raises(ValueError):
        load_waypoints(path)


def test_hand_edited_integers_load_as_floats(tmp_path):
    path = tmp_path / "w.yaml"
    path.write_text("waypoints:\n  dump: {x: 1, y: -2, yaw_deg: 90}\n")
    assert load_waypoints(path)["dump"] == Waypoint(1.0, -2.0, 90.0)


# ---- parsing targets --------------------------------------------------------------

WAYPOINTS = {"dump": Waypoint(1.2, -0.4, 90.0)}


def test_parse_waypoint_name():
    assert parse_target(["dump"], WAYPOINTS) == Target(1.2, -0.4, 90.0, "dump")


def test_parse_xy_leaves_heading_open():
    assert parse_target(["1.5", "-0.8"], WAYPOINTS) == Target(1.5, -0.8, None)


def test_parse_xy_yaw():
    assert parse_target(["1.5", "-0.8", "-90"], WAYPOINTS) == Target(1.5, -0.8, -90.0)


def test_unknown_name_lists_the_known_ones():
    with pytest.raises(ValueError, match="dump"):
        parse_target(["face"], WAYPOINTS)


@pytest.mark.parametrize("tokens", [[], ["1", "2", "3", "4"], ["x", "2"], ["1", "inf"], ["nan", "0"]])
def test_bad_targets_are_refused(tokens):
    with pytest.raises(ValueError):
        parse_target(tokens, WAYPOINTS)


# ---- headings -------------------------------------------------------------------

def test_heading_points_from_start_to_goal():
    assert heading_deg(0, 0, 1, 0) == pytest.approx(0.0)
    assert heading_deg(0, 0, 0, 1) == pytest.approx(90.0)
    assert heading_deg(1, 1, 0, 1) == pytest.approx(180.0)
    assert heading_deg(0, 0, 0, -2) == pytest.approx(-90.0)


def test_heading_is_none_when_already_there():
    assert heading_deg(1.0, 1.0, 1.01, 1.0) is None


def test_resolve_keeps_an_explicit_heading():
    assert resolve_yaw_deg(Target(1, 0, -30.0), 0, 0, 120.0) == -30.0


def test_resolve_faces_the_direction_of_travel():
    assert resolve_yaw_deg(Target(0, 2, None), 0, 0, 0.0) == pytest.approx(90.0)


def test_resolve_keeps_current_heading_for_a_goal_underfoot():
    # Without this, a goal 1 cm away would have an arbitrary bearing and the
    # machine would spin in place to face it.
    assert resolve_yaw_deg(Target(0.01, 0, None), 0, 0, 37.0) == 37.0


# ---- quaternions and angles --------------------------------------------------------

@pytest.mark.parametrize("yaw_deg", [0.0, 45.0, 90.0, 179.0, -179.0, -90.0])
def test_yaw_quaternion_round_trip(yaw_deg):
    q = yaw_to_quaternion(math.radians(yaw_deg))
    assert math.degrees(quaternion_to_yaw(*q)) == pytest.approx(yaw_deg)
    assert sum(c * c for c in q) == pytest.approx(1.0)


@pytest.mark.parametrize("a, b, expected", [
    (10, 0, 10), (0, 10, -10), (179, -179, -2), (-179, 179, 2), (180, 0, 180), (0, 0, 0),
])
def test_angle_diff_takes_the_short_way_round(a, b, expected):
    assert angle_diff_deg(a, b) == pytest.approx(expected)


def test_initial_pose_covariance_matches_rviz_defaults():
    cov = initial_pose_covariance()
    assert len(cov) == 36
    assert cov[0] == pytest.approx(0.25) and cov[7] == pytest.approx(0.25)
    assert cov[35] == pytest.approx(0.0685, abs=1e-3)    # RViz: 0.06853891945200942
    assert sum(1 for c in cov if c) == 3


# ---- marker goals ------------------------------------------------------------------

def test_marker_goal_stands_in_front_facing_it():
    # A marker on the far wall at x=6, its face pointing back along -x.
    t = marker_target(6.0, 1.0, 180.0, 1.2, name="marker_3")
    assert (t.x, t.y) == pytest.approx((4.8, 1.0))
    assert angle_diff_deg(t.yaw_deg, 0.0) == pytest.approx(0.0, abs=1e-9)    # facing +x, at it
    assert t.name == "marker_3"


def test_marker_goal_swings_round_counter_clockwise():
    # Face pointing +y; +90 deg swings the goal round to the -x side.
    t = marker_target(0.0, 0.0, 90.0, 1.0, angle_deg=90.0)
    assert (t.x, t.y) == pytest.approx((-1.0, 0.0), abs=1e-9)
    assert angle_diff_deg(t.yaw_deg, 0.0) == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize("angle", [-35.0, 0.0, 35.0])
def test_marker_goal_is_standoff_away_and_looking_at_it(angle):
    t = marker_target(2.0, -1.0, -90.0, 1.3, angle_deg=angle)
    assert math.hypot(t.x - 2.0, t.y + 1.0) == pytest.approx(1.3)
    bearing = math.degrees(math.atan2(-1.0 - t.y, 2.0 - t.x))
    assert angle_diff_deg(t.yaw_deg, bearing) == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize("standoff", [0.0, -1.0, float("nan")])
def test_marker_goal_needs_a_positive_standoff(standoff):
    with pytest.raises(ValueError):
        marker_target(0.0, 0.0, 0.0, standoff)
