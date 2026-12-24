"""Boom, arm and bucket: channels, travel limits, position estimate, saved state.

Single source of truth for the three linear actuators, shared by the
arm_controller node and the tools in tools/actuators (actuator_teleop,
excavator_teleop, dig_cycle). If they disagreed about a limit or about where
the arm is, one would drive the arm from a place it isn't.

No ROS and no hardware imports, so all of it is unit-tested.

Units
-----
Commands are **servo angles, 0..180**: what PCAServo is given on a
PCA9685 channel, 0 = 1.0 ms pulse = rod fully in, 180 = 2.0 ms = rod fully
out. These are the numbers the teleop prints, dig_cycle's poses use and the
imitation-learning recorder stores.

excavator_kinematics.calibration speaks the OLD range: the Raspberry Pi's
gpiozero.AngularServo, -90..90 over the same 1.0..2.0 ms pulse. So

    servo angle = calibration command + 90

which is how joint angles (radians, for /joint_states and the URDF) are
derived here. Note calibration's open item: the bucket constant does not agree
with the IK convention, so the published bucket joint angle is suspect until
it is measured; the servo angle itself is not affected.
"""

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path

#: The full rod stroke. PCAServo maps 0 to a 1.0 ms pulse (rod fully in) and 180 to 2.0 ms (rod
#: fully out), so this fixes what every angle means. Do not narrow it to set limits: that would
#: rescale the pulses and move every saved position.
SERVO_RANGE = (0.0, 180.0)
STROKE_MM = 100.0
DEG_PER_MM = (SERVO_RANGE[1] - SERVO_RANGE[0]) / STROKE_MM

PCA_BUS = 7
PCA_ADDRESS = 0x40
PCA_FREQUENCY_HZ = 50


@dataclass(frozen=True)
class Joint:
    name: str
    channel: int        # PCA9685 channel
    low: float          # travel limit, servo angle
    high: float
    urdf_joint: str     # name in the URDF / /joint_states


#: Travel limits measured on the arm on 2026-10-19 by jogging to full retraction (boom 125, arm 180,
#: bucket 150) and full extension (boom 180, arm 10, bucket 10). The linkage stops each rod before the
#: end of its stroke.
#: Channel 0's output pin is dead (2026-12-01): the chip generates the pulse, verified by
#: reading its registers, but it never reaches the actuator, and the boom works on another
#: channel. All three actuators moved up one channel. Do not put an actuator back on channel 0.
JOINTS = {
    "boom": Joint("boom", 1, 7.5, 180.0, "boom_joint"),
    "arm": Joint("arm", 2, 10.0, 180.0, "stick_joint"),
    "bucket": Joint("bucket", 3, 10.0, 146.0, "bucket_joint"),
}
JOINT_ORDER = ("boom", "arm", "bucket")

#: dig_cycle.py's HOME pose.
HOME = {"boom": 180.0, "arm": 10.0, "bucket": 10.0}

#: Rod speed the position estimate assumes, mm/s. The L16 does 8 unloaded and about 4 under load;
#: 5 matches dig_cycle.py --speed.
DEFAULT_ROD_SPEED_MM_S = 5.0

#: Shared with actuator_teleop / excavator_teleop / dig_cycle, so every program starts from where the
#: last one left the arm. Next to those scripts, and listed in .gitignore.
STATE_FILE = Path(__file__).resolve().parents[3] / "tools" / "actuators" / "actuator_state.json"


def check_target(name, angle):
    """Return the target as a float, or raise ValueError.

    Raises instead of clamping, like PCAServo and JetsonServo: a clamped
    command looks like a reached position, so a bad target would silently
    park the joint somewhere else (or hold it against a linkage stop).
    """
    if name not in JOINTS:
        raise ValueError(f"unknown joint {name!r}; expected one of {', '.join(JOINT_ORDER)}")
    angle = float(angle)
    j = JOINTS[name]
    if not math.isfinite(angle) or not j.low <= angle <= j.high:
        raise ValueError(f"{name} target {angle} is outside its travel {j.low:g}..{j.high:g}")
    return angle


def angle_to_mm(angle):
    """Rod extension for a servo angle, over the whole stroke."""
    return (angle - SERVO_RANGE[0]) / DEG_PER_MM


def travel_s(start, target, speed_mm_s=DEFAULT_ROD_SPEED_MM_S):
    return abs(angle_to_mm(target) - angle_to_mm(start)) / speed_mm_s


def servo_to_joint_rad(name, servo_angle):
    """Servo angle -> joint angle in radians, via excavator_kinematics.calibration."""
    from excavator_kinematics import calibration as cal

    command = float(servo_angle) - 90.0
    inverse = {"boom": cal.boom_cmd_to_angle, "arm": cal.stick_cmd_to_angle,
               "bucket": cal.bucket_cmd_to_angle}[name]
    return math.radians(inverse(command))


class RodEstimator:
    """Where an open-loop actuator probably is, given what it was told.

    The PCA9685 cannot report rod position. A command moves the target
    instantly; the rod then follows at roughly the rated speed. This models
    that, so "where the arm is" is not reported as "where it was told to be".
    """

    def __init__(self, start_angle, speed_mm_s=DEFAULT_ROD_SPEED_MM_S):
        self.angle = float(start_angle)
        self.target = float(start_angle)
        self.rate = speed_mm_s * DEG_PER_MM      # deg/s
        self.velocity = 0.0

    def command(self, target):
        self.target = float(target)

    def freeze(self):
        """The drive was released: the rod stops wherever it got to."""
        self.target = self.angle
        self.velocity = 0.0

    def update(self, dt):
        step = self.rate * max(dt, 0.0)
        delta = self.target - self.angle
        moved = max(-step, min(step, delta))
        self.angle += moved
        self.velocity = moved / dt if dt > 0 else 0.0
        return self.angle

    @property
    def moving(self):
        return abs(self.target - self.angle) > 1e-6


class StateFileError(ValueError):
    pass


def load_state(path=STATE_FILE):
    """{joint: angle} from the shared file, or None if there is no file.

    A value outside a joint's travel raises rather than being clamped: it
    means the file no longer describes the arm.
    """
    path = Path(path)
    if not path.exists():
        return None
    try:
        saved = json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        raise StateFileError(f"{path} is not valid JSON: {exc}") from exc
    positions = {}
    for name in JOINT_ORDER:
        if name not in saved:
            raise StateFileError(f"{path} has no {name} position")
        try:
            positions[name] = check_target(name, saved[name])
        except ValueError as exc:
            raise StateFileError(f"{path}: {exc}") from exc
    return positions


def save_state(positions, path=STATE_FILE):
    """Atomic write: a crash leaves the old file or the new one, never half of one."""
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w") as f:
        json.dump({n: positions[n] for n in JOINT_ORDER}, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
