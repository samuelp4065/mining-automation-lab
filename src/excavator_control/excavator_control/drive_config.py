"""Single source of truth for the track drive's IDs, signs and geometry.

motor_node commands the tracks and track_odometry integrates them. If those
two disagree about which track is mirrored, the machine drives correctly while
reporting that it went backwards -- and nav2 believes the odometry, not the
machine. Both import from here so that cannot happen.

The sign convention is inherited from scripts/keyboard_track.py, which is the
teleop that has actually driven this machine:

    forward  =>  left.wheelRPM(-r),  right.wheelRPM(+r)

i.e. the LEFT servo is mounted mirrored, so positive forward motion needs a
negative RPM command on it.
"""

import json
from pathlib import Path

#: LSS bus IDs. The swingdrive is ID 2, handled by joint_state_bridge.
LEFT_ID = 0
RIGHT_ID = 1
SWING_ID = 2

#: Swingdrive positions are tenths of a degree; higher is further LEFT, which
#: matches swing_joint (+z, counter-clockwise) in the URDF.
SWING_COUNTS_PER_DEG = 10

#: Set 2026-12-12: 185 deg right, 190 deg left, the furthest the cab can turn
#: before the wiring and the equipment mounted on the plate run out of room.
#: These are physical limits: do not widen them. Like every swing position they
#: count from the cab's heading at power-up (tools/teleop/README.md), so they
#: hold only if the machine is powered up with the cab facing forward.
SWING_LIMITS_COUNTS = (-1850, 1900)

#: dig_V2's setMaxSpeed value, "more realistic for motion".
SWING_MAX_SPEED = 70

#: Which way each servo turns for forward motion. Left is mirrored.
LEFT_SIGN = -1
RIGHT_SIGN = +1

#: Serial port shared by every LSS device.
DEFAULT_PORT = "/dev/ttyUSB0"

#: Placeholder centre-to-centre track spacing, metres, used until a spin
#: calibration exists (see track_separation()). Sets how fast a commanded
#: angular velocity actually turns the machine.
DEFAULT_TRACK_SEPARATION = 0.36

#: Placeholder RPM commanded per metre/second of track speed, used only until
#: the straight-line calibration exists (see rpm_per_mps()).
DEFAULT_RPM_PER_MPS = 100.0

#: Hard ceiling on commanded wheel RPM, whatever the twist asks for.
DEFAULT_MAX_RPM = 60.0

#: Placeholder encoder counts per metre of track travel, used until the machine
#: has been calibrated. LSS positions are tenths of a degree.
DEFAULT_COUNTS_PER_METRE = 1000.0

#: Written by tools/mapping/calibrate_track_counts.py. Kept outside the repo
#: because it describes this machine's sprockets and tracks, and a checkout must
#: never overwrite a measured value with someone else's.
TRACK_CALIBRATION_FILE = Path.home() / ".ros" / "excavator_track_calibration.json"


def load_calibration(key, path=TRACK_CALIBRATION_FILE):
    """One calibrated value, or None if that value was never measured.

    A missing file or key is normal before calibration. A file that exists but
    will not parse is not: it raises rather than falling back, because a silent
    return to the placeholder would scale every distance wrong again.
    """
    try:
        record = json.loads(Path(path).read_text())
    except FileNotFoundError:
        return None
    return float(record[key]) if key in record else None


def load_counts_per_metre(path=TRACK_CALIBRATION_FILE):
    return load_calibration("counts_per_metre", path)


def rpm_per_mps(path=TRACK_CALIBRATION_FILE):
    """Wheel RPM that drives a track at 1 m/s, from the straight-line calibration.

    wheelRPM and getPosition are the same output shaft, and a position count is
    a tenth of a degree, so one revolution is 3600 counts and

        rpm per m/s = counts_per_metre / 3600 * 60 = counts_per_metre / 60

    Deriving it rather than measuring it again keeps motor_node and
    track_odometry on the same scale: a commanded 0.2 m/s is reported back as
    0.2 m/s. The calibration runs check it independently -- 10 rpm drove the
    machine at 0.038 m/s, i.e. 260 rpm per m/s against 258 derived.
    """
    counts_per_metre = load_counts_per_metre(path)
    return DEFAULT_RPM_PER_MPS if counts_per_metre is None else counts_per_metre / 60.0


def track_separation(path=TRACK_CALIBRATION_FILE):
    """The track spacing to use for turning: the spin-calibrated one if measured.

    This is the *effective* spacing, not the tape-measured one. Skid-steer
    tracks slip sideways to turn, so the machine turns less than the track
    arc difference implies, exactly as if the tracks were further apart.
    motor_node, track_odometry and teleop_keyboard all use it, so a commanded
    turn and an integrated turn agree. The URDF keeps the physical spacing.
    """
    calibrated = load_calibration("track_separation", path)
    return DEFAULT_TRACK_SEPARATION if calibrated is None else calibrated


def scale_to_max_rpm(rpm_left, rpm_right, max_rpm):
    """Hold both tracks under max_rpm without changing their ratio.

    Clamping each track independently would silently straighten a turn: the
    outer track pins at the ceiling while the inner keeps its value, so the
    ratio between them drifts toward 1 as commanded speed rises, and the arc
    flattens out. At high enough speed both tracks pin and the machine drives
    dead straight while still being commanded to turn.

    Scaling both by the same factor keeps the commanded shape and only reduces
    how fast it is executed.
    """
    peak = max(abs(rpm_left), abs(rpm_right))
    if peak > max_rpm and peak > 0.0:
        scale = max_rpm / peak
        return rpm_left * scale, rpm_right * scale
    return rpm_left, rpm_right


def declare_float(node, name, default):
    """Declare a float parameter that also accepts an integer on the CLI.

    ROS 2 infers a parameter's type from its declared default, so a DOUBLE
    parameter rejects ``-p max_rpm:=20`` and demands ``:=20.0``. Every tunable
    in this package is a physical quantity where 20 and 20.0 mean the same
    thing, and the exception names the mismatch without naming the fix -- so
    accept either and coerce.
    """
    from rcl_interfaces.msg import ParameterDescriptor

    node.declare_parameter(name, default,
                           ParameterDescriptor(dynamic_typing=True))
    return float(node.get_parameter(name).value)


def twist_to_track_speeds(linear_x, angular_z, track_separation):
    """Skid-steer mixing: body twist -> (left, right) track speed in m/s.

    This is exactly the relation track_odometry inverts when integrating
    encoder counts, so the two stay consistent by construction.
    """
    half = track_separation / 2.0
    return linear_x - angular_z * half, linear_x + angular_z * half


def swing_counts(angle_rad, limits=SWING_LIMITS_COUNTS, counts_per_deg=SWING_COUNTS_PER_DEG):
    """swing_joint angle (radians, + = left) -> LSS position for move().

    Raises ValueError outside the limits instead of clamping, for the same
    reason JetsonServo does: a clamped command looks like a reached position,
    so a bad target would silently park the cab somewhere else.
    """
    import math

    if not math.isfinite(angle_rad):
        raise ValueError(f"swing target {angle_rad} is not a number")
    counts = int(round(math.degrees(angle_rad) * counts_per_deg))
    low, high = limits
    if not low <= counts <= high:
        raise ValueError(
            f"swing target {math.degrees(angle_rad):.1f} deg ({counts} counts) is outside "
            f"{low / counts_per_deg:.0f}..{high / counts_per_deg:.0f} deg")
    return counts
