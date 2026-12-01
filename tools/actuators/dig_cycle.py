"""
Run the dig cycle on the linear actuators: lower, reach, curl, lift, dump, return home.

This is dig_V3's sequence ported to the PCA9685. dig_V3 commanded the whole stroke on every joint, but
the linkage stops each rod short of that (see the travel limits in actuator_teleop.py), so each of its
poses is scaled into the joint's travel instead: dig_V3's "boom fully down" is boom 125 here, not 0.
They are a starting point, not tuned values. Edit DIG and DUMP to tune them.

The actuators are open loop, so nothing reports when a move has finished. dig_V3 guessed with fixed
sleep() calls. Here every wait is worked out from how far the rod has to travel and --speed, and each
step starts only after the slowest move of the step before it has had time to finish.

Positions are shared with actuator_teleop.py through actuator_state.json, so you can jog with the
teleop, then dig, then jog again, and each program starts from where the other left off. The same
caveat applies: if anything moved the joints while neither program was running, start with --reset.

The L16 is rated for a 20% duty cycle. With --cycles above 1, the program releases every channel
and rests between cycles for as long as that rating needs.

With --check-fill, the depth camera looks at the bucket after the lift. If it is empty (the scoop missed),
the cycle opens the bucket and digs again, up to --retries times, instead of dumping nothing. If it is still
empty after that, the run goes home and stops. That needs an empty-bucket reference taught once at the pose
the camera looks from (see tools/perception/bucket_fill.py); the cycle moves to that pose to look.

    python3 tools/actuators/dig_cycle.py --dry-run      # print the plan and timings, move nothing
    python3 tools/actuators/dig_cycle.py                # one cycle, asks before moving
    python3 tools/actuators/dig_cycle.py --cycles 3     # three cycles with duty-cycle rests
    python3 tools/actuators/dig_cycle.py --reset        # positions unknown: allow full-travel first moves
    python3 tools/actuators/dig_cycle.py --check-fill   # re-dig when the camera sees an empty bucket
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src" / "excavator_control"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "perception"))

from excavator_control.pca9685 import PCA9685, PCAServo  # noqa: E402
from actuator_teleop import (  # noqa: E402
    JOINTS, SERVO_RANGE, STATE_FILE, angle_to_mm, load_positions, save_positions, starting_positions,
)
import bucket_fill  # noqa: E402

HOME = {"boom": 180.0, "arm": 10.0, "bucket": 10.0}

# The moves in one step are sent together. The next step starts once the slowest of them is done.
DIG = [
    ("home",          HOME),
    ("lower boom",    {"boom": 125.0}),
    ("reach arm",     {"arm": 130.0}),
    ("curl bucket",   {"bucket": 120.0}),
    ("lift",          {"boom": 180.0, "arm": 55.0}),
]
# A retry starts from the lift with an empty bucket, so it only has to open the bucket before digging again.
REDIG = [("open bucket", {"bucket": HOME["bucket"]})] + DIG[1:]
DUMP = [
    ("lower to dump", {"boom": 150.0}),
    ("dump",          {"bucket": 10.0}),
    ("raise boom",    {"boom": 180.0}),
    ("return",        HOME),
]
CYCLE = DIG + DUMP

DUTY_CYCLE = 0.20     # L16 datasheet: the most of any period an actuator may spend moving
SETTLE_S = 0.5        # added to every step, for the actuator's own deadband and stop


def travel_s(start, target, speed):
    return abs(angle_to_mm(target) - angle_to_mm(start)) / speed


def plan(positions, speed, known, sequence=CYCLE):
    """Turn a sequence such as CYCLE into [(label, {joint: (start, target)}, wait_s)], dropping moves that go nowhere.

    A joint whose position is not `known` waits for its full travel on its first move, because an RC
    actuator drives to the commanded position from wherever the rod really is.
    """
    at = dict(positions)
    unknown = set() if known else set(JOINTS)
    steps = []
    for label, targets in sequence:
        moves, wait = {}, 0.0
        for name, target in targets.items():
            low, high = JOINTS[name][3]
            if not low <= target <= high:
                # Same rule as PCAServo: a target outside the range is a mistake in the sequence, and
                # clamping it would leave the actuator pushing against its end stop.
                sys.exit(f"step '{label}': {name} target {target} is outside {low}..{high}")
            if target == at[name] and name not in unknown:
                continue
            start = low if name in unknown else at[name]
            end = high if name in unknown else target
            wait = max(wait, travel_s(start, end, speed))
            moves[name] = (at[name], target)
            at[name] = target
            unknown.discard(name)
        if moves:
            steps.append((label, moves, wait + SETTLE_S))
    return steps


def rest_needed(steps, speed):
    """How long to rest after a cycle so that no actuator moves more than DUTY_CYCLE of the time."""
    cycle_s = sum(wait for _, _, wait in steps)
    moving = {name: 0.0 for name in JOINTS}
    for _, moves, _ in steps:
        for name, (start, target) in moves.items():
            moving[name] += travel_s(start, target, speed)
    return max(0.0, max(moving.values()) / DUTY_CYCLE - cycle_s), cycle_s


def describe(steps, rest, cycle_s, cycles):
    for i, (label, moves, wait) in enumerate(steps, 1):
        what = ", ".join(f"{name} {a:.0f}->{b:.0f}" for name, (a, b) in moves.items())
        print(f"  {i:2d}. {label:<14} {what:<36} {wait:5.1f} s")
    print(f"\n  cycle {cycle_s:.0f} s", end="")
    if cycles > 1:
        print(f", then {rest:.0f} s rest for the {DUTY_CYCLE:.0%} duty cycle, x{cycles}", end="")
    print("\n")


def run_step(servos, positions, moves, wait, speed):
    """Send every move in a step, then wait it out.

    If interrupted, record how far each rod probably got: the time it has been moving times
    --speed. That is an estimate. Check the arm before trusting it.
    """
    started = time.monotonic()
    try:
        for name, (_, target) in moves.items():
            servos[name].angle = target
        time.sleep(wait)
    except BaseException:
        elapsed = time.monotonic() - started
        for name, (start, target) in moves.items():
            full = travel_s(start, target, speed)
            fraction = 1.0 if full == 0 else min(1.0, elapsed / full)
            positions[name] = round(start + (target - start) * fraction, 1)
        raise
    for name, (_, target) in moves.items():
        positions[name] = target
    save_positions(positions)


def main(argv=None):
    p = argparse.ArgumentParser(description="Run the dig cycle on the linear actuators.")
    p.add_argument("--cycles", type=int, default=1, help="how many cycles to run (default 1)")
    p.add_argument("--speed", type=float, default=5.0,
                   help="rod speed in mm/s used for every wait (default 5; the L16 does 8 unloaded "
                        "and about 4 under load, so lower this if steps start before moves finish)")
    p.add_argument("--reset", action="store_true",
                   help="ignore the saved positions; every joint's first move waits its full travel")
    p.add_argument("--start", type=float, default=None,
                   help="angle to record for joints with no saved position "
                        "(default: the middle of each joint's travel)")
    p.add_argument("--check-fill", action="store_true",
                   help="look at the bucket with the depth camera after the lift, and dig again if it is empty")
    p.add_argument("--retries", type=int, default=2,
                   help="with --check-fill, how many times to dig again before giving up (default 2)")
    p.add_argument("--dry-run", action="store_true", help="print the plan and timings, move nothing")
    p.add_argument("--yes", action="store_true", help="start without asking")
    p.add_argument("--bus", type=int, default=7)
    p.add_argument("--address", type=lambda s: int(s, 0), default=0x40)
    args = p.parse_args(argv)

    if args.reset:
        positions, known = starting_positions(args.start), False
    else:
        positions, known = load_positions(args.start)

    reference, inspect = None, []
    if args.check_fill:
        try:
            reference = bucket_fill.load_reference()
        except FileNotFoundError as exc:
            sys.exit(f"  --check-fill: {exc}")
        inspect = [("inspect", {k: float(v) for k, v in reference[2].items() if k in JOINTS})]
    first_cycle = DIG + inspect + DUMP

    steps = plan(positions, args.speed, known, first_cycle)
    later = plan({**positions, **HOME}, args.speed, True, first_cycle)  # cycles after the first start from home
    rest, cycle_s = rest_needed(later, args.speed)

    print(f"\n  starting from {'saved positions in ' + STATE_FILE.name if known else 'unknown positions'}: "
          + "  ".join(f"{name} {positions[name]:.0f}" for name in JOINTS) + "\n")
    describe(steps, rest, sum(w for _, _, w in steps), args.cycles)
    if args.check_fill:
        print(f"  the camera checks the bucket at 'inspect'; if it is empty the cycle digs again (up to "
              f"{args.retries} times) before dumping\n")
    if args.dry_run:
        return 0
    if not args.yes:
        try:
            input("  clear the arm's swing area, then press Enter to start (Ctrl-C aborts) ")
        except (KeyboardInterrupt, EOFError):
            print("\n  aborted, nothing moved\n")
            return 1

    # Open the camera before anything moves, so a missing camera fails with the arm still at rest.
    camera = bucket_fill.Camera() if args.check_fill else None
    pca = PCA9685(bus=args.bus, address=args.address, frequency=50)
    servos = {
        name: PCAServo(pca, channel, min_angle=SERVO_RANGE[0], max_angle=SERVO_RANGE[1])
        for name, (_, _, channel, _) in JOINTS.items()
    }

    def release():
        for servo in servos.values():
            servo.detach()

    done = []   # every step run this cycle, for working out the duty-cycle rest

    def execute(cycle, sequence, first_known):
        """Plan a sequence from where the joints are now, and run it."""
        for label, moves, wait in plan(positions, args.speed, first_known, sequence):
            print(f"  cycle {cycle}/{args.cycles}  {label:<14} {wait:5.1f} s")
            run_step(servos, positions, moves, wait, args.speed)
            done.append((label, moves, wait))

    try:
        for cycle in range(1, args.cycles + 1):
            if cycle > 1:
                rest, _ = rest_needed(done, args.speed)
                done.clear()
                release()   # the L16 holds position unpowered, so resting releases the signal
                print(f"  resting {rest:.0f} s for the duty cycle")
                time.sleep(rest)
            if not args.check_fill:
                execute(cycle, CYCLE, known or cycle > 1)
                continue

            execute(cycle, DIG + inspect, known or cycle > 1)
            for attempt in range(args.retries + 1):
                fill, _ = bucket_fill.check(camera, reference)
                print(f"  bucket {fill}")
                if fill.verdict != bucket_fill.EMPTY:
                    break   # UNKNOWN dumps too: dumping nothing does no harm, skipping a real load would
                if attempt < args.retries:
                    print(f"  scoop missed, digging again ({attempt + 1}/{args.retries})")
                    execute(cycle, REDIG + inspect, True)
            if fill.verdict == bucket_fill.EMPTY:
                print(f"\n  still empty after {args.retries} retries: going home and stopping. Check the "
                      "arm reaches the face, or that the reference was taught with the bucket empty.")
                execute(cycle, [("return", HOME)], True)
                break
            execute(cycle, DUMP, True)
        print("\n  done")
    except KeyboardInterrupt:
        print("\n\n  interrupted mid-move: saved positions are estimates, check the arm before "
              "trusting them (rerun with --reset if they look wrong)")
    finally:
        # Open loop: anything left driven keeps pushing.
        release()
        pca.close()
        if camera:
            camera.close()
        save_positions(positions)
        print("  all channels released, positions saved\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
