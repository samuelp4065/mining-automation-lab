"""
Drive the whole excavator from the keyboard: both tracks, the swing base, and the three linear actuators.

Two buses, one program:

    LSS servos on /dev/ttyUSB0    ID 0 left track, ID 1 right track, ID 2 the swingdrive that turns
                                  the base the arm is mounted on
    PCA9685 on I2C bus 7, 0x40    boom, arm and bucket actuators, exactly as in actuator_teleop.py

Keys:

    w / s     tracks forward / backward     hold the key; let go and they stop
    a / d     spin left / right in place    hold the key
    q / e     wide turn left / right        hold the key; drives forward in an arc
    z / c     wide turn back left / right   hold the key; reverses in an arc, the rear going left / right
    , / .     swing base left / right       one step per press (the < and > keys)
    u / i     boom    extend / retract      one step per press
    j / k     arm     extend / retract
    n / m     bucket  extend / retract

    - / =     track speed down / up
    [ / ]     smaller / larger actuator step
    space     stop everything: tracks to 0, swing holds where it is, actuators released
    Esc       quit (Ctrl-C works too)

The tracks are hold-to-drive. A held key does not repeat until the terminal's key-repeat delay (about
half a second) has passed, so the tracks keep running for --hold seconds after the last press they saw,
then stop on their own. That is the deadman: if the terminal or the SSH session freezes, the machine
stops within --hold seconds instead of driving on. Keep it short.

The swingdrive is closed loop: its position is read at start, and each press moves it --swing-step
degrees from there, inside SWING_LIMITS. The actuators are open loop and share actuator_state.json with
actuator_teleop.py and dig_cycle.py, with the same caveat: if anything moved them while no program was
running, start with --reset.

Only one process may own /dev/ttyUSB0. Stop motor_node, joint_state_bridge and the other teleops first.

    python3 tools/actuators/excavator_teleop.py                 # resume actuators from the saved positions
    python3 tools/actuators/excavator_teleop.py --no-arm        # tracks and swing only, no PCA9685 needed
    python3 tools/actuators/excavator_teleop.py --rpm 10        # slower tracks
    python3 tools/actuators/excavator_teleop.py --wide-ratio 0.7   # wider wide turns
    python3 tools/actuators/excavator_teleop.py --reset         # forget the file, assume mid travel
    python3 tools/actuators/excavator_teleop.py --record ~/episodes   # record demonstrations (see below)

Recording demonstrations for imitation learning (--record DIR):

    r         start an episode / save it
    x         discard the episode being recorded (a botched demo)

Each episode samples the camera, the commanded targets (action) and the estimated joint positions
(state) at --fps. See tools/imitation/episode.py for the format and why state is estimated.
"""

import argparse
import os
import re
import select
import sys
import termios
import time
import tty
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src" / "excavator_control"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "imitation"))

from excavator_control import lss  # noqa: E402
from excavator_control import lss_const as lssc  # noqa: E402
from excavator_control.drive_config import (  # noqa: E402
    DEFAULT_MAX_RPM, DEFAULT_PORT, LEFT_ID, LEFT_SIGN, RIGHT_ID, RIGHT_SIGN,
    SWING_COUNTS_PER_DEG, SWING_ID, SWING_LIMITS_COUNTS, SWING_MAX_SPEED, track_separation,
)
from excavator_control.pca9685 import PCA9685, PCAServo  # noqa: E402
from actuator_teleop import (  # noqa: E402
    JOINTS, SERVO_RANGE, STATE_FILE, angle_to_mm, load_positions, save_positions, starting_positions,
)

# Swing ID, limits, scale and speed: see drive_config, shared with joint_state_bridge.
SWING_LIMITS = SWING_LIMITS_COUNTS

# track key -> (left, right) direction, before LEFT_SIGN / RIGHT_SIGN
TRACK_KEYS = {
    "w": (+1, +1),      # forward
    "s": (-1, -1),      # backward
    "a": (-1, +1),      # spin left
    "d": (+1, -1),      # spin right
}
TRACK_NAMES = {(+1, +1): "forward", (-1, -1): "backward", (-1, +1): "spin left", (+1, -1): "spin right",
               (0, 0): "stopped"}


def wide_turn_keys(ratio):
    """Arcs: the outer track at full speed, the inner one at `ratio` of it.

    Left and right name the side the machine curves toward, so in reverse the rear goes that way, like a car
    backing up.
    """
    return {
        "q": (ratio, 1),        # wide left
        "e": (1, ratio),        # wide right
        "z": (-ratio, -1),      # back left
        "c": (-1, -ratio),      # back right
    }


def wide_turn_radius(ratio, separation):
    """Metres from the centre of the turn to the machine's centre."""
    return separation / 2 * (1 + ratio) / (1 - ratio)


def track_name(tracks):
    left, right = tracks
    if tracks in TRACK_NAMES:
        return TRACK_NAMES[tracks]
    # An arc: the slower track is on the inside of the turn.
    return f"{'back' if left + right < 0 else 'wide'} {'left' if abs(left) < abs(right) else 'right'}"


SWING_KEYS = {",": +1, ".": -1}     # left / right

ESC = "\x1b"
# Arrow, Delete and similar keys send Esc plus a few characters, which must not read as Esc (quit) or "[" (step).
ESCAPE_SEQUENCE = re.compile(r"\x1b(?:\[[0-9;]*[A-Za-z~]|O[A-Za-z])")

BANNER = """
  Excavator teleop
  ----------------
  tracks (hold):   q wide left    w forward    e wide right
                   a spin left    s back       d spin right     -/=  track speed
                   z back left                 c back right
  ,/.  swing left/right       u/i  boom    j/k  arm    n/m  bucket    [ ]  actuator step
  space  STOP everything      Esc  quit
"""

NO_ARM_BANNER = """
  Excavator teleop: tracks and swing only (--no-arm)
  --------------------------------------------------
  tracks (hold):   q wide left    w forward    e wide right
                   a spin left    s back       d spin right     -/=  track speed
                   z back left                 c back right
  ,/.  swing left/right       space  STOP everything         Esc  quit
"""

RECORD_BANNER = """  r  start / save episode    x  discard episode
"""


def status(rpm, tracks, swing_pos, positions, step, note="", rec=""):
    """`positions` is None with --no-arm."""
    drive = track_name(tracks)
    arm = ""
    if positions is not None:
        arm = "  ".join(f"{name} {positions[name]:5.1f} ({angle_to_mm(positions[name]):3.0f}mm)"
                        for name in JOINTS) + f" | step {step:4.1f}  "
    sys.stdout.write(f"\r  {drive:<10} {rpm:3.0f}rpm | swing {swing_pos / SWING_COUNTS_PER_DEG:6.1f}deg | "
                     f"{arm}{rec}{note:<22}")
    sys.stdout.flush()


def read_keys(fd, timeout):
    """Every key pressed in the next `timeout` seconds, or "" if none."""
    if not select.select([fd], [], [], timeout)[0]:
        return ""
    # os.read, not sys.stdin.read: a buffered read can swallow keys that select then never reports.
    return ESCAPE_SEQUENCE.sub("", os.read(fd, 64).decode(errors="ignore"))


class Recorder:
    """Episode recording on top of the teleop loop: camera, estimates, keys."""

    def __init__(self, args, positions):
        from camera import LatestFrames
        from episode import EpisodeMeta, EpisodeWriter, FixedRateSampler, RodEstimator

        print(f"  opening the camera for recording into {args.record} ...")
        self.camera = LatestFrames()
        self.meta = EpisodeMeta(fps=args.fps, task=args.task, rod_speed_mm_s=args.rod_speed,
                                image_size=self.camera.size, intrinsics=self.camera.intrinsics)
        self.writer = EpisodeWriter(args.record, self.meta)
        self.sampler = FixedRateSampler(args.fps)
        # The estimate starts where the saved positions say the rods are, and
        # runs all the time -- between episodes too -- so it is right when the
        # next episode starts.
        self.est = {name: RodEstimator(positions[name], args.rod_speed) for name in JOINTS}
        self.target = dict(positions)
        self.last = time.monotonic()
        self.saved = 0
        self.missing_frames = 0

    def label(self):
        if self.writer.recording:
            return f"REC {len(self.writer):4d} | "
        return f"[{self.saved} saved] "

    def handle_keys(self, keys):
        note = None
        if "r" in keys:
            if self.writer.recording:
                n = len(self.writer)
                try:
                    path = self.writer.save()
                    self.saved += 1
                    note = f"saved {path.name} ({n})"
                except ValueError:
                    note = "empty episode, not saved"
            else:
                self.writer.start()
                self.sampler.reset()
                self.missing_frames = 0
                note = "recording"
        if "x" in keys and self.writer.recording:
            self.writer.discard()
            note = "episode discarded"
        return note

    def released(self):
        """space released the actuators: each rod stops wherever it got to."""
        for name, est in self.est.items():
            self.target[name] = est.angle

    def tick(self, positions, swing_target, swing, tracks):
        now = time.monotonic()
        dt, self.last = now - self.last, now
        for name, est in self.est.items():
            if positions[name] != self.target.get(name):
                self.target[name] = positions[name]       # a new command since the last tick
            est.update(self.target[name], dt)
        if not (self.writer.recording and self.sampler.due(now)):
            return
        reading = swing.getPosition()         # the swing is closed loop: record where it really is
        swing_now = int(reading) if reading is not None else swing_target
        color, depth = self.camera.latest()
        if color is None:
            self.missing_frames += 1
        state = [self.est[n].angle for n in JOINTS] + [swing_now / SWING_COUNTS_PER_DEG]
        action = [positions[n] for n in JOINTS] + [swing_target / SWING_COUNTS_PER_DEG]
        self.writer.add(now, state, action, tracks, color, depth)

    def close(self):
        try:
            if self.writer.recording:
                if len(self.writer):
                    print(f"\n  saved {self.writer.save(notes='ended by quit').name}")
                else:
                    self.writer.discard()
        finally:
            self.camera.close()


def main(argv=None):
    p = argparse.ArgumentParser(description="Drive the tracks, swing and actuators from the keyboard.")
    p.add_argument("--rpm", type=float, default=20.0, help="starting track speed (default 20)")
    p.add_argument("--max-rpm", type=float, default=DEFAULT_MAX_RPM,
                   help=f"ceiling for the track speed keys (default {DEFAULT_MAX_RPM:.0f})")
    p.add_argument("--hold", type=float, default=0.6,
                   help="seconds the tracks keep running after the last key press (default 0.6)")
    p.add_argument("--wide-ratio", type=float, default=0.25,
                   help="wide turns, forward and back: inner track speed as a fraction of the outer, 0 up to but not "
                        "including 1. Higher is wider (default %(default)s)")
    p.add_argument("--swing-step", type=float, default=5.0, help="degrees per swing key press (default 5)")
    p.add_argument("--step", type=float, default=0.5, help="actuator angle per key press (default 5)")
    p.add_argument("--start", type=float, default=None,
                   help="actuator angle to assume when there is no saved file, or with --reset "
                        "(default: the middle of each joint's travel)")
    p.add_argument("--reset", action="store_true", help="ignore the saved actuator file and use --start")
    p.add_argument("--no-arm", action="store_true",
                   help="tracks and swing only: never open the PCA9685 or touch the saved arm positions")
    p.add_argument("--port", default=DEFAULT_PORT)
    p.add_argument("--bus", type=int, default=7)
    p.add_argument("--address", type=lambda s: int(s, 0), default=0x40)
    p.add_argument("--record", metavar="DIR", help="record demonstrations into DIR (r / x keys)")
    p.add_argument("--fps", type=float, default=10.0, help="recording sample rate (default 10)")
    p.add_argument("--task", default="dig", help="task label stored with each episode (default dig)")
    p.add_argument("--rod-speed", type=float, default=5.0,
                   help="mm/s the recorded joint-position estimate assumes, as dig_cycle --speed (default 5)")
    args = p.parse_args(argv)
    if not 0.0 <= args.wide_ratio < 1.0:
        p.error("--wide-ratio must be at least 0 and less than 1")
    track_keys = {**TRACK_KEYS, **wide_turn_keys(args.wide_ratio)}
    if args.no_arm and args.record:
        p.error("--record needs the arm: episodes store its commands and positions")

    if args.no_arm:
        positions, restored = None, False
    elif args.reset:
        positions, restored = starting_positions(args.start), False
    else:
        positions, restored = load_positions(args.start)

    lss.initBus(args.port, lssc.LSS_DefaultBaud)
    left, right, swing = lss.LSS(LEFT_ID), lss.LSS(RIGHT_ID), lss.LSS(SWING_ID)

    def drive(tracks, rpm):
        l, r = tracks
        left.wheelRPM(int(round(LEFT_SIGN * l * rpm)))
        right.wheelRPM(int(round(RIGHT_SIGN * r * rpm)))

    drive((0, 0), 0)
    swing.setMaxSpeed(SWING_MAX_SPEED)
    reading = swing.getPosition()
    if reading is None:
        lss.closeBus()
        sys.exit(f"  no reply from the swingdrive (LSS ID {SWING_ID}) on {args.port}: check its power and the bus")
    swing_pos = int(reading)

    pca, servos = None, {}
    if not args.no_arm:
        try:
            pca = PCA9685(bus=args.bus, address=args.address, frequency=50)
        except OSError as exc:
            lss.closeBus()
            sys.exit(f"  no reply from the PCA9685 at 0x{args.address:02x} on I2C bus {args.bus} ({exc}): check its "
                     f"VCC, GND, SDA and SCL wires,\n  or run with --no-arm to drive only the tracks and swing")
        # No initial_angle: nothing is sent until the first key press, so starting the program never moves an
        # actuator.
        servos = {
            name: PCAServo(pca, channel, min_angle=SERVO_RANGE[0], max_angle=SERVO_RANGE[1])
            for name, (_, _, channel, _) in JOINTS.items()
        }
    keymap = {}
    for name, (extend, retract, _, _) in JOINTS.items():
        keymap[extend] = (name, +1)
        keymap[retract] = (name, -1)

    recorder = None
    if args.record:
        recorder = Recorder(args, positions)
    if args.no_arm:
        print(NO_ARM_BANNER)
    else:
        print(BANNER + (RECORD_BANNER if recorder else ""))
        print(f"  actuators {'restored from ' + STATE_FILE.name if restored else 'assumed at ' + str(positions)}")
    print(f"  wide turn radius about {wide_turn_radius(args.wide_ratio, track_separation()):.1f} m (--wide-ratio)")
    low, high = SWING_LIMITS
    if not low <= swing_pos <= high:
        print(f"  swing is at {swing_pos}, outside {low}..{high}: it will only move back toward that range")
    print()

    fd = sys.stdin.fileno()
    settings = termios.tcgetattr(fd)
    # cbreak, not raw: keys arrive one at a time, but Ctrl-C still raises KeyboardInterrupt and "\n" still
    # returns the carriage.
    tty.setcbreak(fd)

    rpm, step = args.rpm, args.step
    tracks, last_track_key = (0, 0), 0.0

    def rec_label():
        return recorder.label() if recorder else ""

    try:
        status(rpm, tracks, swing_pos, positions, step, "ready", rec_label())
        while True:
            note = None
            keys = read_keys(fd, 0.05)

            if ESC in keys:
                break

            if recorder:
                note = recorder.handle_keys(keys) or note
                recorder.tick(positions, swing_pos, swing, tracks)

            if " " in keys:
                drive((0, 0), 0)
                tracks = (0, 0)
                swing.hold()
                reading = swing.getPosition()
                if reading is not None:
                    swing_pos = int(reading)
                for servo in servos.values():
                    servo.detach()
                if recorder:
                    recorder.released()
                status(rpm, tracks, swing_pos, positions, step, "STOPPED, released", rec_label())
                continue

            for key in keys:
                if key in track_keys:
                    last_track_key = time.monotonic()
                    if track_keys[key] != tracks:
                        tracks = track_keys[key]
                        drive(tracks, rpm)
                        note = track_name(tracks)

                elif key in ("-", "="):
                    rpm = max(5.0, min(args.max_rpm, rpm + (5.0 if key == "=" else -5.0)))
                    if tracks != (0, 0):
                        drive(tracks, rpm)
                    note = "track speed"

                elif key in SWING_KEYS:
                    # A start outside the limits may move back toward them, never further out.
                    lo, hi = min(low, swing_pos), max(high, swing_pos)
                    target = int(round(swing_pos + SWING_KEYS[key] * args.swing_step * SWING_COUNTS_PER_DEG))
                    target = max(lo, min(hi, target))
                    if target == swing_pos:
                        note = f"swing at {'left' if SWING_KEYS[key] > 0 else 'right'} limit"
                    else:
                        swing.move(target)
                        swing_pos = target
                        note = f"swing {'left' if SWING_KEYS[key] > 0 else 'right'}"

                elif key in ("[", "]"):
                    step = max(0.5, min(45.0, step * (0.5 if key == "[" else 2.0)))
                    note = "step changed"

                elif key in keymap:
                    if pca is None:
                        note = "arm is off (--no-arm)"
                        continue
                    name, direction = keymap[key]
                    jlow, jhigh = JOINTS[name][3]
                    target = max(jlow, min(jhigh, positions[name] + direction * step))
                    if target == positions[name]:
                        note = f"{name} at {'max' if direction > 0 else 'min'}"
                        continue
                    resets = pca.resets
                    servos[name].angle = target
                    positions[name] = target
                    save_positions(positions)        # every move, not just on exit, in case of a crash
                    note = f"{name} {'extend' if direction > 0 else 'retract'}"
                    if pca.resets != resets:
                        # The reset also cut the pulse to every other channel. The L16 holds where it
                        # stopped, but a joint caught mid-move is now short of its saved position.
                        sys.stdout.write(f"\n  PCA9685 had reset (power dip on its VCC?), set up again; "
                                         f"{pca.resets} so far\n")

            # Deadman: no track key for --hold seconds means the key was let go, or the terminal died.
            if tracks != (0, 0) and time.monotonic() - last_track_key > args.hold:
                drive((0, 0), 0)
                tracks = (0, 0)
                note = "tracks stopped"

            if note is not None or recorder:
                status(rpm, tracks, swing_pos, positions, step, note or "", rec_label())
    except KeyboardInterrupt:
        pass
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, settings)
        # Each step on its own, so one failing write cannot leave the others undone. A track left turning is
        # how a machine runs away, and an actuator left driven stalls against its end stop. The swing is
        # left holding, not limp, so the cab cannot drift round under the arm's weight.
        # The recorder closes last: it waits for images to finish writing, and the tracks must not keep
        # turning meanwhile. It saves an episode left recording when Esc was pressed.
        arm_steps = [] if pca is None else [*(servo.detach for servo in servos.values()), pca.close,
                                            lambda: save_positions(positions)]
        failed = False
        for release in (lambda: drive((0, 0), 0), swing.hold, *arm_steps, lss.closeBus,
                        *([recorder.close] if recorder else [])):
            try:
                release()
            except Exception as exc:
                failed = True
                print(f"\n  cleanup step failed: {exc}")
        if failed:
            print("\n\n  exited, but a cleanup step failed (above): check that nothing is still moving\n")
        else:
            print("\n\n  tracks stopped, swing holding"
                  + ("" if pca is None else ", actuators released, positions saved") + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
