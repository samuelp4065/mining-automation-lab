"""The arm's limits, position estimate, state file and joint-angle mapping."""

import json
import math
import re
from pathlib import Path

import pytest

from excavator_control import arm_config as cfg


def test_limits_refused_not_clamped():
    assert cfg.check_target("bucket", 60) == 60.0
    assert cfg.check_target("boom", 125) == 125.0          # inclusive
    for name, bad in [("boom", 124.9), ("arm", 181), ("bucket", 150.1), ("arm", math.nan)]:
        with pytest.raises(ValueError):
            cfg.check_target(name, bad)
    with pytest.raises(ValueError, match="unknown joint"):
        cfg.check_target("stick", 90)                       # URDF name, not the actuator name


def test_home_is_inside_travel():
    for name, angle in cfg.HOME.items():
        cfg.check_target(name, angle)


def test_rod_follows_at_rated_speed_and_freezes_on_release():
    rod = cfg.RodEstimator(100, speed_mm_s=5)              # 9 deg/s
    rod.command(130)
    rod.update(1.0)
    assert rod.angle == pytest.approx(109) and rod.velocity == pytest.approx(9)
    assert rod.moving
    rod.freeze()
    rod.update(1.0)
    assert rod.angle == pytest.approx(109) and not rod.moving
    rod.command(105)
    for _ in range(5):
        rod.update(1.0)
    assert rod.angle == pytest.approx(105)                 # arrives, no overshoot


def test_travel_time():
    # 180 deg = 100 mm, so 90 deg = 50 mm = 10 s at 5 mm/s
    assert cfg.travel_s(10, 100, 5) == pytest.approx(10)


def test_state_file_round_trip_and_rejects_bad_values(tmp_path):
    f = tmp_path / "state.json"
    assert cfg.load_state(f) is None
    cfg.save_state({"boom": 150, "arm": 90, "bucket": 40}, f)
    assert cfg.load_state(f) == {"boom": 150, "arm": 90, "bucket": 40}
    f.write_text(json.dumps({"boom": 100, "arm": 90, "bucket": 40}))
    with pytest.raises(cfg.StateFileError, match="boom"):
        cfg.load_state(f)
    f.write_text("{not json")
    with pytest.raises(cfg.StateFileError):
        cfg.load_state(f)


def test_joint_angles_match_calibration_and_stay_inside_urdf_limits():
    from excavator_kinematics.calibration import JOINT_LIMITS_DEG, angle_to_boom_cmd
    # servo = calibration command + 90, both spanning the same 1-2 ms pulse
    boom_rad = cfg.servo_to_joint_rad("boom", 150)
    assert angle_to_boom_cmd(math.degrees(boom_rad)) + 90 == pytest.approx(150)
    limits = {"boom": "boom", "arm": "stick", "bucket": "bucket"}
    for name, joint in cfg.JOINTS.items():
        lo, hi = JOINT_LIMITS_DEG[limits[name]]
        for servo in (joint.low, joint.high):
            deg = math.degrees(cfg.servo_to_joint_rad(name, servo))
            assert lo - 1e-6 <= deg <= hi + 1e-6, (name, servo, deg)


def test_urdf_joint_names_exist():
    urdf = (Path(__file__).resolve().parents[2] / "excavator_description" / "urdf"
            / "excavator.urdf.xacro").read_text()
    names = set(re.findall(r'<joint name="([^"]+)"', urdf))
    for joint in cfg.JOINTS.values():
        assert joint.urdf_joint in names
