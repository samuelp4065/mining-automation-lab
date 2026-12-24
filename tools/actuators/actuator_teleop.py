"""
This file uses Teleoperation to control the linear actuators on the excavator. The actuators are
controlled by a PCA9685 PWM driver, which is connected to the Jetson Nano via I2C. The actuators are
controlled by sending PWM signals to the PCA9685, which then drives the actuators.

u / i   boom    extend / retract
j / k   arm     extend / retract
n / m   bucket  extend / retract

[ / ]      smaller / larger step
space bar  stop all actuators
q          quit

When program runs, the user can press the keys to extend or retract the actuators. The actuators will
move a small step in the direction of the key pressed. The user can also press the space bar to stop all
the actuators. The user can also press 'q' to quit the program. The program will also print the current
position of the actuators in mm.

Also,at the start of the program will only add the step size to the current position of the actuator meaning,
there will not be movement to a certain position, but rather a movement of a certain step size.

Every move is saved to STATE_FILE, and the next run starts from those saved angles. That is only true
if nothing moved the joints while the program was off. If something did, start with --reset and --start
set to where the joints really are.

    python3 tools/actuators/actuator_teleop.py                    # resume from the saved positions
    python3 tools/actuators/actuator_teleop.py --step 2           # finer steps
    python3 tools/actuators/actuator_teleop.py --reset            # forget the file, assume mid travel
"""


import argparse
import json
import os
import sys
import termios
import tty
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src" / "excavator_control"))

from excavator_control import arm_config  # noqa: E402
from excavator_control.pca9685 import PCA9685, PCAServo  # noqa: E402

# Stroke, travel limits, channels and the shared state file live in excavator_control.arm_config,
# shared with the arm_controller ROS node, so the node and these tools cannot disagree about a limit
# or about where the arm is.
SERVO_RANGE = arm_config.SERVO_RANGE
STROKE_MM = arm_config.STROKE_MM
BOOM_MAXMIN = (arm_config.JOINTS["boom"].low, arm_config.JOINTS["boom"].high)
ARM_MAXMIN = (arm_config.JOINTS["arm"].low, arm_config.JOINTS["arm"].high)
BUCKET_MAXMIN = (arm_config.JOINTS["bucket"].low, arm_config.JOINTS["bucket"].high)

# joint -> (extend key, retract key, PCA9685 channel, (min, max) travel limit)
JOINTS = {
    "boom": ("u", "i", arm_config.JOINTS["boom"].channel, BOOM_MAXMIN),
    "arm": ("j", "k", arm_config.JOINTS["arm"].channel, ARM_MAXMIN),
    "bucket": ("n", "m", arm_config.JOINTS["bucket"].channel, BUCKET_MAXMIN),
}

STATE_FILE = arm_config.STATE_FILE


def angle_to_mm(angle):
    """Rod extension for an angle. Measured over the whole stroke, not the joint's travel limits."""
    low, high = SERVO_RANGE
    return (angle - low) / (high - low) * STROKE_MM


def midpoint(name):
    low, high = JOINTS[name][3]
    return (low + high) / 2


def starting_positions(start):
    """{joint: angle} for when the real positions are unknown: `start`, or mid travel if None."""
    positions = {}
    for name, (_, _, _, (low, high)) in JOINTS.items():
        angle = midpoint(name) if start is None else start
        if not low <= angle <= high:
            sys.exit(f"--start {angle} is outside {name}'s travel {low}..{high}")
        positions[name] = angle
    return positions


def load_positions(start):
    """Return ({joint: angle}, restored). Joints missing from the file get `start`, or mid travel."""
    if not STATE_FILE.exists():
        return starting_positions(start), False

    saved = json.loads(STATE_FILE.read_text())
    defaults = starting_positions(start)
    positions = {}
    for name, (_, _, _, (low, high)) in JOINTS.items():
        angle = float(saved.get(name, defaults[name]))
        if not low <= angle <= high:
            # Don't quietly clamp it: a bad saved value means the file no longer describes the arm.
            sys.exit(f"saved {name} angle {angle} is outside {low}..{high}; "
                     f"rerun with --reset --start <angle>")
        positions[name] = angle
    return positions, True


def save_positions(positions):
    """Write to a temp file, then rename it over the real one.

    The rename is atomic, so a crash or power cut leaves either the old file or the new one,
    never a half-written file that fails to load next time.
    """
    tmp = STATE_FILE.with_suffix(".tmp")
    with open(tmp, "w") as f:
        json.dump(positions, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, STATE_FILE)


def read_key(settings):
    """One keypress, without waiting for Enter."""
    tty.setraw(sys.stdin.fileno())
    key = sys.stdin.read(1)
    termios.tcsetattr(sys.stdin, termios.TCSADRAIN, settings)
    return key


def status(positions, step, note=""):
    cells = "   ".join(
        f"{name} {positions[name]:5.1f} ({angle_to_mm(positions[name]):5.1f}mm)"
        for name in JOINTS
    )
    sys.stdout.write(f"\r  {cells}   step {step:4.1f}   {note:<24}")
    sys.stdout.flush()


def main(argv=None):
    p = argparse.ArgumentParser(description="Step the linear actuators from the keyboard.")
    p.add_argument("--step", type=float, default=5.0, help="degrees per key press (default 5)")
    p.add_argument("--start", type=float, default=None,
                   help="angle to assume when there is no saved file, or with --reset "
                        "(default: the middle of each joint's travel)")
    p.add_argument("--reset", action="store_true", help="ignore the saved file and use --start")
    p.add_argument("--bus", type=int, default=7)
    p.add_argument("--address", type=lambda s: int(s, 0), default=0x40)
    args = p.parse_args(argv)

    if args.reset:
        positions, restored = starting_positions(args.start), False
    else:
        positions, restored = load_positions(args.start)

    keymap = {}
    for name, (extend, retract, _, _) in JOINTS.items():
        keymap[extend] = (name, +1)
        keymap[retract] = (name, -1)

    print(f"\n  {'restored from' if restored else 'no saved positions, assuming'} "
          f"{STATE_FILE if restored else positions}")
    print("  u/i boom   j/k arm   n/m bucket   [ ] step   space release   q quit\n")

    pca = PCA9685(bus=args.bus, address=args.address, frequency=50)
    # No initial_angle: nothing is sent until the first key press, so starting the program never
    # moves anything.
    servos = {
        name: PCAServo(pca, channel, min_angle=SERVO_RANGE[0], max_angle=SERVO_RANGE[1])
        for name, (_, _, channel, _) in JOINTS.items()
    }
    settings = termios.tcgetattr(sys.stdin)
    step = args.step

    try:
        status(positions, step, "ready")
        while True:
            key = read_key(settings)

            if key in ("q", "\x03"):            # q or Ctrl-C (raw mode delivers Ctrl-C as a key)
                break

            if key == " ":
                for servo in servos.values():
                    servo.detach()
                status(positions, step, "released")
                continue

            if key in ("[", "]"):
                step = max(0.5, min(45.0, step * (0.5 if key == "[" else 2.0)))
                status(positions, step, "step changed")
                continue

            if key not in keymap:
                continue

            name, direction = keymap[key]
            low, high = JOINTS[name][3]
            target = max(low, min(high, positions[name] + direction * step))
            if target == positions[name]:
                status(positions, step, f"{name} at {'max' if direction > 0 else 'min'}")
                continue

            servos[name].angle = target
            positions[name] = target
            save_positions(positions)            # every move, not just on exit, in case of a crash
            status(positions, step, f"{name} {'extend' if direction > 0 else 'retract'}")
    finally:
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, settings)
        # Open loop: anything left driven keeps pushing. The L16 holds position once released.
        for servo in servos.values():
            servo.detach()
        pca.close()
        save_positions(positions)
        print("\n\n  all channels released, positions saved\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
