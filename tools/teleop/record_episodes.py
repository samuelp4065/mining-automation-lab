"""Leader-follower teleop: drive the excavator from the Feetech leader, and record episodes.

Four hand-moved Feetech servos form the leader. Three drive the boom, arm and
bucket linear actuators (PCA9685), and the fourth drives the swingdrive (LSS
servo, cab rotation). Episodes of (observation, action) pairs are saved for
imitation learning.

    e          engage / release (the machine follows only while engaged)
    space      release everything (same as the release half of e)
    r          start recording an episode / stop and save it
    x          discard the episode being recorded
    q          quit (saves an episode in progress)

    python3 tools/teleop/record_episodes.py                         # real leader + machine
    python3 tools/teleop/record_episodes.py --camera                # + D435i color frames
    python3 tools/teleop/record_episodes.py --task "dig limestone"  # label stored with each episode
    python3 tools/teleop/record_episodes.py --dry-run --fake-leader # no hardware at all
    python3 tools/teleop/record_episodes.py --listen                # leader on another machine,
                                                                    # sent by stream_leader.py

With --listen the leader is plugged into the operator station (swPark), which runs
stream_leader.py; this end receives its readings over UDP. If the stream goes quiet
for --link-timeout seconds, every joint is released exactly as if space were pressed,
and the operator has to press e again once the link is back.

What gets recorded, per step (every 1/--hz seconds), into data/episode_NNN/data.npz.
Columns are boom, arm, bucket, swing:

    t                  seconds since the episode started
    leader_raw         (N, 4) raw leader servo ticks
    action             (N, 4) command sent -- what the policy should output
    observation_state  (N, 4) joint position before this step's command
    frame              (N,)   index of frames/NNNNNN.jpg, or -1 with no camera

Units: boom/arm/bucket are PCA angles (0..180 = 0..100 mm of rod); swing is
LSS position in tenths of a degree.

The linear actuators are open loop: nothing reports where the rods really are.
They move at about 8 mm/s, so their observation_state is an ESTIMATE that
models the rod chasing the command at that speed; a policy trained on commands
as state would learn that the arm teleports. The swingdrive does report its
position, so its observation_state is MEASURED.

The first command after engaging is ABSOLUTE for every joint: each one drives
from wherever it is to wherever the leader says. Line the leader up with the
machine (the status line shows the largest gap, as % of travel) before pressing e.

Positions are shared with tools/actuators/actuator_teleop.py through its state
file: the rod estimate starts from there and the last commanded angles are
written back on exit, so the keyboard teleop resumes from the right place.
"""

import argparse
import json
import os
import select
import shutil
import sys
import termios
import time
import tty
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "actuators"))

# actuator_teleop owns the actuator -> channel/limit table and the shared state file,
# and puts excavator_control on sys.path as a side effect of being imported.
from actuator_teleop import JOINTS as ACTUATORS  # noqa: E402
from actuator_teleop import SERVO_RANGE, STATE_FILE, STROKE_MM, save_positions  # noqa: E402
from excavator_control.pca9685 import PCAServo  # noqa: E402  (on sys.path via actuator_teleop)
from excavator_control import arm_config, drive_config  # noqa: E402
from leader import (CALIBRATION_FILE, DEFAULT_BAUD, DEFAULT_IDS, DEFAULT_PORT,  # noqa: E402
                    DEFAULT_UDP_PORT, LINK_TIMEOUT_S, FakeLeader, FeetechLeader,
                    JointCalibration, LeaderLost, UdpLeader, load_calibration,
                    wait_for_leader)

JOINT_NAMES = ("boom", "arm", "bucket", "swing")
DATA_DIR = HERE / "data"
# Hardware constants come from excavator_control, shared with actuator_teleop,
# excavator_teleop, dig_cycle and the arm_controller / joint_state_bridge nodes, so
# the leader teleop cannot drift from them (it once had its own swing range of +/-4000).
ROD_SPEED_MM_S = arm_config.DEFAULT_ROD_SPEED_MM_S   # position estimate; see arm_config

# Swingdrive: LSS bus shared with the tracks (see README "Hardware topology").
SWING_ID = drive_config.SWING_ID
SWING_PORT = drive_config.DEFAULT_PORT
# The furthest the cab can turn before the wiring and mounted equipment run out of room.
# LSS positions count from where the servo was at power-up, so this is relative to
# that, not to a fixed cab heading. --swing-range may narrow it, never widen it.
SWING_RANGE = drive_config.SWING_LIMITS_COUNTS       # tenths of a degree; higher = left
SWING_MAX_SPEED = drive_config.SWING_MAX_SPEED


# ---------------------------------------------------------------------------- followers

class FakePCA:
    """Stands in for the PCA9685 with --dry-run: accepts pulses, drives nothing."""

    def __init__(self):
        self.pulses = {}

    def set_pulse_us(self, channel, microseconds):
        self.pulses[channel] = microseconds

    def off(self, channel):
        self.pulses.pop(channel, None)

    def close(self):
        self.pulses.clear()


def make_actuator_follower(pca, channel, limits, start, deadband):
    """The one way to build an actuator follower, used by main() and the tests.

    The PCAServo spans the FULL servo range. Its min/max angle set the pulse
    scale (0 -> 1.0 ms, rod in; 180 -> 2.0 ms, rod out), and the travel limits
    were measured in that scale. Passing the limits as min/max instead stretched
    each joint's travel over the whole stroke: the boom (125..180) was driven
    0..100 mm and sat jammed on its linkage stop for most of the leader's travel.
    Limits are enforced by ActuatorFollower.command instead.
    """
    servo = PCAServo(pca, channel, min_angle=SERVO_RANGE[0], max_angle=SERVO_RANGE[1])
    return ActuatorFollower(servo, limits, start, deadband)


class ActuatorFollower:
    """One open-loop linear actuator. Its position is estimated, never measured."""

    measured = False
    units = "deg (0..180 = 0..100 mm)"

    def __init__(self, servo, limits, start, deadband):
        self.servo = servo
        self.limits = tuple(limits)
        self.deadband = deadband
        self.digits = 1
        self.cmd = None
        self.last_cmd = None    # survives release, for actuator_teleop's state file
        self.estimate = float(start)
        # Servo angle is rod position over the WHOLE stroke (0..180 = 0..100 mm), not
        # over this joint's travel limits, so the rate does not depend on the limits.
        self.speed = ROD_SPEED_MM_S * (SERVO_RANGE[1] - SERVO_RANGE[0]) / STROKE_MM  # deg/s

    def command(self, value):
        low, high = self.limits
        if not low <= value <= high:
            # Refuse, never clamp: a clamped command reads as a reached position.
            raise ValueError(f"command {value} outside travel {low}..{high}")
        self.servo.angle = value
        self.cmd = self.last_cmd = value

    def release(self):
        self.servo.detach()     # the L16 holds where it is
        self.cmd = None

    def advance(self, dt):
        """The rod moved toward the current command for dt seconds."""
        if self.cmd is not None:
            step = self.speed * dt
            self.estimate += max(-step, min(step, self.cmd - self.estimate))

    def state(self):
        return self.estimate


class SwingFollower:
    """The LSS swingdrive. Closed loop: it reports its own position."""

    measured = True
    units = "LSS tenths of a degree"

    def __init__(self, servo, limits, deadband, max_speed):
        self.servo = servo
        self.limits = tuple(limits)
        self.deadband = deadband
        self.digits = 0
        self.cmd = None
        self.servo.setMaxSpeed(max_speed)
        self.last = None
        self.last = self.state()
        if self.last is None:
            raise SystemExit(f"swingdrive (LSS id {SWING_ID}) did not report a position")

    def command(self, value):
        self.servo.move(int(value))
        self.cmd = value

    def release(self):
        self.servo.hold()       # stop where it is and keep the cab from drifting
        self.cmd = None

    def advance(self, dt):
        pass

    def state(self):
        try:
            pos = self.servo.getPosition()
            if pos is not None:
                self.last = float(pos)
        except (ValueError, TypeError, OSError):
            pass                # a dropped reply keeps the last good reading
        return self.last


class FakeLSS:
    """Stands in for the swingdrive with --dry-run: chases moves at max speed."""

    def __init__(self, position=0.0, clock=time.monotonic):
        self.position = position
        self.target = None
        self.speed = 300.0
        self._clock = clock
        self._t = clock()

    def _update(self):
        now = self._clock()
        if self.target is not None:
            step = self.speed * (now - self._t)
            self.position += max(-step, min(step, self.target - self.position))
        self._t = now

    def setMaxSpeed(self, speed):
        pass

    def move(self, pos):
        self._update()
        self.target = pos

    def hold(self):
        self._update()
        self.target = None

    def getPosition(self):
        self._update()
        return int(self.position)


# ---------------------------------------------------------------------------- recording

class NoRecording:
    """Stands in for EpisodeWriter with --no-record (teleop.py): r and x do nothing."""

    enabled = False
    recording = False


class EpisodeWriter:
    enabled = True

    def __init__(self, root, meta):
        self.root = Path(root)
        self.meta = meta
        self.dir = None
        self.rows = None

    @property
    def recording(self):
        return self.dir is not None

    def next_index(self):
        existing = [int(p.name.split("_")[1]) for p in self.root.glob("episode_*")
                    if p.name.split("_")[1].isdigit()]
        return max(existing, default=-1) + 1

    def start(self):
        self.dir = self.root / f"episode_{self.next_index():03d}"
        (self.dir / "frames").mkdir(parents=True)
        self.rows = []
        self.t0 = None
        return self.dir

    def add(self, now, leader_raw, action, state, image=None):
        if self.t0 is None:
            self.t0 = now
        frame = -1
        if image is not None:
            import cv2
            frame = len(self.rows)
            cv2.imwrite(str(self.dir / "frames" / f"{frame:06d}.jpg"), image,
                        [cv2.IMWRITE_JPEG_QUALITY, 90])
        self.rows.append((now - self.t0, leader_raw, action, state, frame))

    def finish(self):
        """Save and close the episode. Returns (path, steps); an empty one is dropped."""
        path, rows = self.dir, self.rows
        self.dir = self.rows = None
        if not rows:
            shutil.rmtree(path)
            return None, 0
        t, raw, action, state, frame = zip(*rows)
        np.savez(path / "data.npz",
                 t=np.array(t, dtype=np.float64),
                 leader_raw=np.array(raw, dtype=np.int32),
                 action=np.array(action, dtype=np.float32),
                 observation_state=np.array(state, dtype=np.float32),
                 frame=np.array(frame, dtype=np.int32))
        meta = dict(self.meta, steps=len(rows), duration_s=round(t[-1], 3),
                    saved=datetime.now().isoformat(timespec="seconds"))
        (path / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
        if frame[0] < 0:
            (path / "frames").rmdir()
        return path, len(rows)

    def discard(self):
        path = self.dir
        self.dir = self.rows = None
        shutil.rmtree(path)
        return path


class RealSenseColor:
    """Latest D435i color frame, polled so the control loop never waits on the camera."""

    def __init__(self, width, height, fps):
        import pyrealsense2 as rs
        self.pipeline = rs.pipeline()
        config = rs.config()
        config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
        self.pipeline.start(config)
        self.image = None

    def latest(self):
        frames = self.pipeline.poll_for_frames()
        if frames:
            color = frames.get_color_frame()
            if color:
                self.image = np.asanyarray(color.get_data()).copy()
        return self.image

    def close(self):
        self.pipeline.stop()


# ---------------------------------------------------------------------------- session

class TeleopSession:
    """Everything but the terminal and the clock, so tests can drive it directly.

    `followers` maps each name in JOINT_NAMES to an ActuatorFollower or SwingFollower.
    """

    def __init__(self, leader, calibration, followers, writer, camera=None, smoothing=0.3):
        self.leader = leader
        self.cal = calibration
        self.followers = followers
        self.writer = writer
        self.camera = camera
        self.alpha = smoothing
        self.engaged = False
        self.filtered = {}            # smoothed leader target per joint
        self.last_t = None
        self.last_raw = None          # newest good leader reading
        self.link_ok = True           # False while a network leader is silent
        self.note = "released -- line up the leader, then press e"

    @property
    def commands(self):
        return {name: self.followers[name].cmd for name in JOINT_NAMES}

    def targets(self, raw):
        out = {}
        for k, name in enumerate(JOINT_NAMES):
            low, high = self.followers[name].limits
            out[name] = low + self.cal[name].fraction(raw[k]) * (high - low)
        return out

    def handle_key(self, key):
        """Returns False to quit."""
        if key in ("q", "\x03"):
            return False
        if key == "e":
            self.release() if self.engaged else self.engage()
        elif key == " ":
            self.release()
        elif key == "r":
            if not self.writer.enabled:
                self.note = "teleop only -- recording is off"
            elif self.writer.recording:
                self.stop_recording()
            elif not self.engaged:
                self.note = "engage (e) before recording"
            else:
                self.note = f"REC {self.writer.start().name}"
        elif key == "x" and self.writer.recording:
            self.note = f"discarded {self.writer.discard().name}"
        return True

    def engage(self):
        if not self.link_ok:
            self.note = "no leader link -- cannot engage"
            return
        self.engaged = True
        self.filtered = {}
        self.note = "engaged"

    def release(self):
        if self.writer.recording:
            self.stop_recording()
        for follower in self.followers.values():
            follower.release()
        self.engaged = False
        self.note = "released"

    def stop_recording(self):
        path, steps = self.writer.finish()
        self.note = f"saved {path.name} ({steps} steps)" if path else "empty episode dropped"

    def read_leader(self):
        """Newest leader reading. A lost network leader releases everything (watchdog)."""
        try:
            raw = self.leader.read()
        except LeaderLost as e:
            if self.last_raw is None:
                raise
            if self.engaged:
                self.release()
            if self.link_ok or self.note.startswith("LINK LOST"):
                self.note = f"LINK LOST, released: {e}"
            self.link_ok = False
            return self.last_raw
        if not self.link_ok:
            self.link_ok = True
            self.note = "link back -- line up, then press e"
        self.last_raw = raw
        return raw

    def step(self, now):
        raw = self.read_leader()
        target = self.targets(raw)
        dt = 0.0 if self.last_t is None else now - self.last_t
        self.last_t = now

        for follower in self.followers.values():
            follower.advance(dt)
        state = [self.followers[name].state() for name in JOINT_NAMES]

        if self.engaged:
            for name in JOINT_NAMES:
                f = self.followers[name]
                prev = self.filtered.get(name, target[name])
                self.filtered[name] = prev + self.alpha * (target[name] - prev)
                cmd = round(self.filtered[name], f.digits)
                # Deadband: leader-tick jitter must not become a stream of tiny commands.
                if f.cmd is None or abs(cmd - f.cmd) >= f.deadband:
                    f.command(cmd)

            if self.writer.recording:
                image = self.camera.latest() if self.camera else None
                action = [self.followers[name].cmd for name in JOINT_NAMES]
                self.writer.add(now, raw, action, state, image)
        elif self.camera:
            self.camera.latest()          # keep the frame queue drained

        return raw, target, state

    def gap_percent(self, target, state):
        """Largest leader-vs-joint disagreement, as % of that joint's travel."""
        gaps = []
        for k, name in enumerate(JOINT_NAMES):
            low, high = self.followers[name].limits
            gaps.append(abs(target[name] - state[k]) / (high - low) * 100)
        return max(gaps)


def status_line(session, target, state, overruns):
    cells = []
    for k, name in enumerate(JOINT_NAMES):
        f = session.followers[name]
        width = 5 if f.digits else 6
        cmd = f"->{f.cmd:{width}.{f.digits}f}" if f.cmd is not None else " " * (width + 2)
        mark = "=" if f.measured else "~"
        cells.append(f"{name} {target[name]:{width}.{f.digits}f}{cmd} {mark}{state[k]:{width}.{f.digits}f}")
    flag = "ENGAGED" if session.engaged else f"gap {session.gap_percent(target, state):3.0f}%"
    rec = " REC" if session.writer.recording else ""
    late = f" late {overruns}" if overruns else ""
    link = ""
    if isinstance(session.leader, UdpLeader):
        age = session.leader.age()
        link = f" link {age * 1000:4.0f}ms" if age is not None else " link --"
        if session.leader.dropped:
            link += f" lost {session.leader.dropped}"
        other = session.leader.second_streamer()
        if other:
            link += f" IGNORING 2nd streamer {other[0]}"
    return f"\r {'  '.join(cells)}  [{flag}{rec}{late}{link}] {session.note:<34}"


# ---------------------------------------------------------------------------- main

def fake_calibration(ids):
    """Matches FakeLeader's sweep, so --fake-leader works before any calibration."""
    return {name: JointCalibration(i, 2048, 1448.0, 2648.0, False)
            for name, i in zip(JOINT_NAMES, ids)}


def load_start_angles(args):
    names = list(ACTUATORS)
    if not args.reset and STATE_FILE.exists():
        saved = json.loads(STATE_FILE.read_text())
        angles = {}
        for name in names:
            low, high = ACTUATORS[name][3]
            angles[name] = min(high, max(low, float(saved.get(name, args.start))))
        return angles, f"rod estimate from {STATE_FILE.name}"
    return {name: args.start for name in names}, f"rod estimate starts at {args.start}"


def check_swing_range(swing_range, limits=SWING_RANGE):
    """Refuse a --swing-range outside the known-safe swing limits, rather than clamp it."""
    lo, hi = swing_range
    if not (limits[0] <= lo < hi <= limits[1]):
        raise SystemExit(f"--swing-range {lo:.0f},{hi:.0f} is outside the known-safe swing "
                         f"range {limits[0]},{limits[1]} (drive_config.SWING_LIMITS_COUNTS)")


def parse_range(text):
    low, high = (float(v) for v in text.split(","))
    if not low < high:
        raise argparse.ArgumentTypeError("need LOW,HIGH with LOW < HIGH")
    return low, high


def same_device(a, b):
    return os.path.realpath(a) == os.path.realpath(b)


def read_key():
    return sys.stdin.read(1) if select.select([sys.stdin], [], [], 0)[0] else None


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--port", default=None, help=f"leader serial port (default: calibration's, "
                                                f"else {DEFAULT_PORT})")
    p.add_argument("--baud", type=int, default=None)
    p.add_argument("--hz", type=float, default=20.0, help="control + record rate (default 20)")
    p.add_argument("--task", default="", help="free-text label saved with every episode")
    p.add_argument("--data-dir", type=Path, default=DATA_DIR)
    p.add_argument("--calibration", type=Path, default=CALIBRATION_FILE)
    p.add_argument("--camera", action="store_true", help="record D435i color frames")
    p.add_argument("--cam-size", default="640x480")
    p.add_argument("--smoothing", type=float, default=0.3,
                   help="0..1, weight of each new leader reading (1 = no smoothing)")
    p.add_argument("--deadband", type=float, default=0.5,
                   help="actuator degrees; smaller moves are ignored (default 0.5)")
    p.add_argument("--start", type=float, default=90.0,
                   help="assumed rod angle when there is no state file, or with --reset")
    p.add_argument("--reset", action="store_true", help="ignore the shared state file")
    p.add_argument("--swing-port", default=SWING_PORT, help=f"LSS bus (default {SWING_PORT})")
    p.add_argument("--swing-range", type=parse_range, default=SWING_RANGE,
                   help=f"LSS positions LOW,HIGH the swing leader maps onto, inside "
                        f"{SWING_RANGE[0]},{SWING_RANGE[1]} (the default; higher = left). "
                        f"Narrow it for first runs; widen the limit in drive_config.py only "
                        f"after checking the cab, hoses and wiring clear further out.")
    p.add_argument("--swing-deadband", type=float, default=10,
                   help="LSS units (tenths of a degree, default 10)")
    p.add_argument("--swing-max-speed", type=int, default=SWING_MAX_SPEED)
    p.add_argument("--no-record", action="store_true",
                   help="teleop only: r does nothing and no episodes are written (teleop.py)")
    p.add_argument("--dry-run", action="store_true", help="no PCA9685, no LSS; nothing moves")
    p.add_argument("--fake-leader", action="store_true", help="simulated leader servos")
    p.add_argument("--listen", type=int, nargs="?", const=DEFAULT_UDP_PORT, default=None,
                   metavar="UDP_PORT",
                   help=f"take the leader from stream_leader.py over UDP "
                        f"(default port {DEFAULT_UDP_PORT}) instead of a local serial port")
    p.add_argument("--link-timeout", type=float, default=LINK_TIMEOUT_S,
                   help=f"with --listen: release after this many seconds without a leader "
                        f"packet (default {LINK_TIMEOUT_S})")
    p.add_argument("--i2c-bus", type=int, default=7)
    p.add_argument("--i2c-address", type=lambda s: int(s, 0), default=0x40)
    args = p.parse_args(argv)

    if args.fake_leader and not args.calibration.exists():
        calibration, cal_meta = fake_calibration(DEFAULT_IDS), {"port": "fake", "baud": None}
    else:
        calibration, cal_meta = load_calibration(args.calibration)
    missing = [n for n in JOINT_NAMES if n not in calibration]
    if missing:
        raise SystemExit(f"calibration has no {missing}; re-run calibrate_leader.py")
    port = args.port or cal_meta.get("port") or DEFAULT_PORT
    baud = args.baud or cal_meta.get("baud") or DEFAULT_BAUD
    ids = [calibration[name].servo_id for name in JOINT_NAMES]

    if args.fake_leader and args.listen is not None:
        raise SystemExit("--fake-leader and --listen are two different leaders; pick one")
    if args.listen is not None:
        port = f"udp:{args.listen}"
        # Before any hardware is touched: no stream, nothing to do.
        leader = UdpLeader(args.listen, ids, args.link_timeout)
        print(f"\n  listening for stream_leader.py on udp {leader.port} (ids {ids})")
        wait_for_leader(leader)
        print(f"\r  leader stream from {leader.sender[0]}" + " " * 40)
    elif not (args.fake_leader or args.dry_run) and same_device(port, args.swing_port):
        raise SystemExit(f"leader and LSS swingdrive both on {port}; they are different buses. "
                         f"Use /dev/serial/by-id/... paths so they cannot swap.")

    from excavator_control.pca9685 import PCA9685
    if args.dry_run:
        pca, swing_servo = FakePCA(), FakeLSS()
    else:
        pca = PCA9685(bus=args.i2c_bus, address=args.i2c_address, frequency=50)
        from excavator_control import lss
        from excavator_control import lss_const as lssc
        lss.initBus(args.swing_port, lssc.LSS_DefaultBaud)
        swing_servo = lss.LSS(SWING_ID)

    start, start_note = load_start_angles(args)
    # No initial_angle and no move: nothing moves until the operator engages.
    followers = {
        name: make_actuator_follower(pca, ch, (low, high), start[name], args.deadband)
        for name, (_, _, ch, (low, high)) in ACTUATORS.items()
    }
    check_swing_range(args.swing_range)
    followers["swing"] = SwingFollower(swing_servo, args.swing_range,
                                       args.swing_deadband, args.swing_max_speed)
    lo, hi = args.swing_range
    if not lo <= followers["swing"].last <= hi:
        print(f"\n  WARNING: swingdrive reads {followers['swing'].last:.0f}, outside "
              f"--swing-range {lo:.0f},{hi:.0f}. Engaging will swing it back inside.")

    if args.listen is None:
        leader = FakeLeader(ids) if args.fake_leader else FeetechLeader(port, ids, baud)
    camera = None
    if args.camera:
        w, h = (int(v) for v in args.cam_size.lower().split("x"))
        camera = RealSenseColor(w, h, 30)

    meta = {
        "task": args.task,
        "hz": args.hz,
        "joints": list(JOINT_NAMES),
        "limits": {n: list(followers[n].limits) for n in JOINT_NAMES},
        "units": {n: followers[n].units for n in JOINT_NAMES},
        "state_measured": {n: followers[n].measured for n in JOINT_NAMES},
        "stroke_mm": STROKE_MM,
        "rod_speed_mm_s": ROD_SPEED_MM_S,
        "pca_channels": {n: ACTUATORS[n][2] for n in ACTUATORS},
        "swing": {"lss_id": SWING_ID, "port": args.swing_port,
                  "max_speed": args.swing_max_speed},
        "leader": {"port": port,
                   "link_timeout_s": args.link_timeout if args.listen is not None else None,
                   "calibration": {n: vars(c) for n, c in calibration.items()}},
        "camera": {"size": args.cam_size} if camera else None,
        "smoothing": args.smoothing,
        "deadband": {n: followers[n].deadband for n in JOINT_NAMES},
        "dry_run": args.dry_run,
        "fake_leader": args.fake_leader,
    }
    if args.no_record:
        writer = NoRecording()
    else:
        args.data_dir.mkdir(parents=True, exist_ok=True)
        writer = EpisodeWriter(args.data_dir, meta)
    session = TeleopSession(leader, calibration, followers, writer, camera, args.smoothing)

    print(f"\n  leader {port}  ids {ids}  swing LSS {args.swing_port}  "
          f"{'DRY RUN  ' if args.dry_run else ''}{start_note}")
    if args.no_record:
        print("  teleop only -- nothing is recorded")
        print("  e engage/release   space release   q quit")
    else:
        print(f"  episodes -> {args.data_dir}")
        print("  e engage/release   space release   r record/save   x discard   q quit")
    print("  columns: leader target -> command  ~estimated / =measured position\n")

    settings = termios.tcgetattr(sys.stdin) if sys.stdin.isatty() else None
    period = 1.0 / args.hz
    overruns = 0
    try:
        if settings:
            tty.setcbreak(sys.stdin.fileno())
        next_tick = time.monotonic()
        while True:
            key = read_key()
            if key and not session.handle_key(key):
                break
            now = time.monotonic()
            _, target, state = session.step(now)
            sys.stdout.write(status_line(session, target, state, overruns))
            sys.stdout.flush()

            next_tick += period
            delay = next_tick - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            else:
                overruns += 1
                next_tick = time.monotonic()
    except KeyboardInterrupt:
        pass
    finally:
        if settings:
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, settings)
        if writer.recording:
            session.stop_recording()
            print(f"\n  {session.note}")
        last_cmds = {n: followers[n].last_cmd for n in ACTUATORS}
        for follower in followers.values():
            follower.release()
        pca.close()
        leader.close()
        if camera:
            camera.close()
        if not args.dry_run and any(v is not None for v in last_cmds.values()):
            # Commands (not estimates) are what actuator_teleop stores and resumes from.
            save_positions({n: last_cmds[n] if last_cmds[n] is not None else start[n]
                            for n in ACTUATORS})
            print(f"\n  last commands written to {STATE_FILE}")
        print("\n  actuators released, swingdrive holding\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
