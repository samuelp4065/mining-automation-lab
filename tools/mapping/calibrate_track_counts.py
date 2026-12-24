"""
Calibrate track_odometry: counts_per_metre from a straight drive, then track_separation from a spin.

Straight (the default) measures how many encoder counts one metre of travel is:

    1. Pick a reference point on the chassis: the front edge of one track, or a sprocket hub. Not the
       camera or the arm, which sit on the swing base and can move while the tracks do not. Mark the
       ground under that point (tape, chalk, a stick).
    2. Run this. It reads both track encoders, drives straight forward at --rpm for --seconds (any key
       stops early), stops, and reads the encoders again.
    3. Measure from the mark to the same point on the same track, and type the distance in when asked.

--spin measures the effective track separation, which sets how far track_odometry thinks a turn went.
It is larger than the tape-measured spacing, because skid-steer tracks slip sideways to turn. Run it
after the straight calibration, since it converts counts to metres with counts_per_metre:

    1. Line the machine up with a mark on the ground (an edge of a track against a line).
    2. Run with --spin. It spins left in place; press any key when the machine is back on the mark.
    3. Type in how many degrees it turned: 360 for one full turn, 720 for two.

Each run is appended to TRACK_CALIBRATION_FILE (~/.ros/excavator_track_calibration.json), and the saved
value is the mean of every trial of that kind. motor_node, track_odometry and teleop_keyboard load it at
start, so there is no parameter to pass. Do three or more runs of each: the spread across runs shows how
much to trust the mean. --fresh discards the earlier trials of the kind being run.

Calibrate on the ground the machine will work on, with the tracks down: the slip on that ground is part
of what this measures.

Only one process may own /dev/ttyUSB0. Stop motor_node, track_odometry and the teleops first.

    python3 tools/mapping/calibrate_track_counts.py                  # straight, 10 rpm for 8 s
    python3 tools/mapping/calibrate_track_counts.py --seconds 30     # a longer run is a better measurement
    python3 tools/mapping/calibrate_track_counts.py --spin           # spin until a key is pressed
    python3 tools/mapping/calibrate_track_counts.py --show           # print what is recorded, move nothing
"""

import argparse
import json
import math
import os
import select
import statistics
import sys
import termios
import time
import tty
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src" / "excavator_control"))

from excavator_control import lss  # noqa: E402
from excavator_control import lss_const as lssc  # noqa: E402
from excavator_control.drive_config import (  # noqa: E402
    DEFAULT_PORT, LEFT_ID, LEFT_SIGN, RIGHT_ID, RIGHT_SIGN, TRACK_CALIBRATION_FILE,
)

# Left and right counts further apart than this mean the machine curved, or spun off its centre.
MISMATCH_WARN = 0.05

# A spin stops on a key press; this only ends it if nobody presses one.
SPIN_TIMEOUT_S = 180.0


def read_counts(servo, name, tries=7):
    """Median of several position reads. One bad reply on the bus must not become the measurement."""
    values = []
    for _ in range(tries):
        reading = servo.getPosition()
        try:
            values.append(int(reading))
        except (TypeError, ValueError):
            pass
    if len(values) < 3:
        raise RuntimeError(f"{name} track: only {len(values)} of {tries} position reads answered")
    if max(values) - min(values) > 20:
        print(f"  warning: {name} reads disagree while standing still: {values}")
    return statistics.median(values)


def load_record():
    record = json.loads(TRACK_CALIBRATION_FILE.read_text()) if TRACK_CALIBRATION_FILE.exists() else {}
    record.setdefault("trials", [])
    record.setdefault("spin_trials", [])
    return record


def save_record(record):
    """Temp file then rename, so a crash leaves the old record intact rather than a half-written one."""
    TRACK_CALIBRATION_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = TRACK_CALIBRATION_FILE.with_suffix(".tmp")
    with open(tmp, "w") as f:
        json.dump(record, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, TRACK_CALIBRATION_FILE)


def summary(values):
    spread = f", spread {(max(values) - min(values)) / statistics.mean(values):.1%}" if len(values) > 1 else ""
    return f"(mean of {len(values)}{spread})"


def show(record):
    print(f"\n  {TRACK_CALIBRATION_FILE}")
    trials, spins = record["trials"], record["spin_trials"]
    if trials:
        print("\n  straight")
        for i, t in enumerate(trials, 1):
            print(f"  {i:2d}. {t['date']}  {t['distance_m']:.3f} m  left {t['left_counts']:.0f}  "
                  f"right {t['right_counts']:.0f}  ->  {t['counts_per_metre']:.1f} counts/m")
        print(f"  counts_per_metre = {record['counts_per_metre']:.1f}  "
              f"{summary([t['counts_per_metre'] for t in trials])}")
    if spins:
        print("\n  spin")
        for i, t in enumerate(spins, 1):
            note = f"  [{t['note']}]" if "note" in t else ""
            print(f"  {i:2d}. {t['date']}  {t['degrees']:.0f} deg  track arc {t['arc_m']:.3f} m  ->  "
                  f"{t['track_separation']:.3f} m{note}")
        print(f"  track_separation = {record['track_separation']:.3f} m  "
              f"{summary([t['track_separation'] for t in spins])}")
    if not trials and not spins:
        print("  no trials recorded")
    print()


def drive(left, right, directions, rpm, seconds, label):
    """Drive the tracks until `seconds` pass or a key is pressed. Always stops.

    `directions` is (left, right): +1 forward, -1 backward, before LEFT_SIGN / RIGHT_SIGN.
    """
    fd = sys.stdin.fileno()
    settings = termios.tcgetattr(fd)
    tty.setcbreak(fd)
    try:
        left.wheelRPM(int(round(LEFT_SIGN * directions[0] * rpm)))
        right.wheelRPM(int(round(RIGHT_SIGN * directions[1] * rpm)))
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            sys.stdout.write(f"\r  {label}, {end - time.monotonic():5.1f} s left (any key stops)  ")
            sys.stdout.flush()
            if select.select([fd], [], [], 0.1)[0]:
                os.read(fd, 64)
                break
    finally:
        # LSS wheel mode keeps turning until told otherwise, so this must run however the loop ends.
        left.wheelRPM(0)
        right.wheelRPM(0)
        termios.tcsetattr(fd, termios.TCSADRAIN, settings)
        print("\n  stopped")


def measure_run(port, directions, rpm, seconds, label, prompt):
    """Read the encoders, drive, read them again. Returns forward-positive (left, right) counts and seconds."""
    lss.initBus(port, lssc.LSS_DefaultBaud)
    left, right = lss.LSS(LEFT_ID), lss.LSS(RIGHT_ID)
    try:
        left.wheelRPM(0)
        right.wheelRPM(0)
        start_left = read_counts(left, "left")
        start_right = read_counts(right, "right")
        print(f"\n  encoders at start: left {start_left:.0f}  right {start_right:.0f}")

        try:
            input(f"  {prompt}, then press Enter (Ctrl-C aborts) ")
        except (KeyboardInterrupt, EOFError):
            print("\n  aborted, nothing moved\n")
            return None

        started = time.monotonic()
        drive(left, right, directions, rpm, seconds, label)
        drove_s = time.monotonic() - started
        time.sleep(1.0)                                 # let the machine come to rest before reading

        end_left = read_counts(left, "left")
        end_right = read_counts(right, "right")
    finally:
        try:
            left.wheelRPM(0)
            right.wheelRPM(0)
        finally:
            lss.closeBus()

    # The same mirroring track_odometry applies, so forward travel comes out positive on each track.
    d_left = LEFT_SIGN * (end_left - start_left)
    d_right = RIGHT_SIGN * (end_right - start_right)
    print(f"  encoders moved: left {d_left:+.0f}  right {d_right:+.0f} counts in {drove_s:.1f} s\n")
    return d_left, d_right, drove_s


def ask_number(prompt):
    """A positive number typed in, or None for a blank line."""
    while True:
        text = input(f"  {prompt}, or blank to discard this run: ").strip()
        if not text:
            return None
        try:
            value = float(text)
        except ValueError:
            print("  not a number")
            continue
        if value <= 0:
            print("  must be more than 0")
            continue
        return value


def straight(args, record):
    if args.fresh:
        record["trials"] = []
    run = measure_run(args.port, (+1, +1), args.rpm, args.seconds, "driving",
                      f"mark the ground at a track, clear {args.seconds:.0f} s of straight path ahead")
    if run is None:
        return 1
    d_left, d_right, drove_s = run

    if d_left <= 0 or d_right <= 0:
        sys.exit("  a track counted backwards or not at all while driving forward. Check LEFT_SIGN / "
                 "RIGHT_SIGN in drive_config.py; nothing was recorded.")
    mean_counts = (d_left + d_right) / 2
    mismatch = abs(d_left - d_right) / mean_counts
    if mismatch > MISMATCH_WARN:
        print(f"  warning: left and right differ by {mismatch:.0%}, so the machine curved. Measure along "
              f"the path it took, or discard this run and try again.\n")

    metres = ask_number("distance driven, in metres (e.g. 1.163)")
    if metres is None:
        print("  discarded, nothing recorded\n")
        return 0

    record["trials"].append({
        "date": datetime.now().isoformat(timespec="seconds"),
        "distance_m": metres,
        "left_counts": d_left,
        "right_counts": d_right,
        "rpm": args.rpm,
        "seconds": round(drove_s, 2),
        "counts_per_metre": mean_counts / metres,
    })
    record["counts_per_metre"] = statistics.mean(t["counts_per_metre"] for t in record["trials"])
    return None


def spin(args, record):
    if "counts_per_metre" not in record:
        sys.exit("  run the straight calibration first: a spin converts counts to metres with counts_per_metre")
    if args.fresh:
        record["spin_trials"] = []
    counts_per_metre = record["counts_per_metre"]

    # Spin left: left track backward, right track forward.
    run = measure_run(args.port, (-1, +1), args.rpm, SPIN_TIMEOUT_S, "spinning left, press a key on the mark",
                      "line the machine up with a mark, clear room to spin")
    if run is None:
        return 1
    d_left, d_right, _ = run

    if d_left >= 0 or d_right <= 0:
        sys.exit("  spinning left should run the left track backward and the right forward. It did not, so "
                 "check LEFT_SIGN / RIGHT_SIGN in drive_config.py; nothing was recorded.")
    mismatch = abs(abs(d_left) - d_right) / ((abs(d_left) + d_right) / 2)
    if mismatch > MISMATCH_WARN:
        print(f"  warning: the tracks moved {mismatch:.0%} apart, so the machine spun off its centre.\n")

    degrees = ask_number("degrees turned (360 = one full turn back to the mark)")
    if degrees is None:
        print("  discarded, nothing recorded\n")
        return 0

    # A spin of angle a with effective separation s moves the tracks a total of s * a apart.
    arc_m = (d_right - d_left) / counts_per_metre
    record["spin_trials"].append({
        "date": datetime.now().isoformat(timespec="seconds"),
        "degrees": degrees,
        "left_counts": d_left,
        "right_counts": d_right,
        "arc_m": arc_m,
        "rpm": args.rpm,
        "track_separation": arc_m / math.radians(degrees),
    })
    record["track_separation"] = statistics.mean(t["track_separation"] for t in record["spin_trials"])
    return None


def main(argv=None):
    p = argparse.ArgumentParser(description="Calibrate counts_per_metre and track_separation for track_odometry.")
    p.add_argument("--spin", action="store_true",
                   help="measure track_separation by spinning in place, instead of a straight drive")
    p.add_argument("--rpm", type=float, default=10.0, help="track speed while driving (default 10)")
    p.add_argument("--seconds", type=float, default=8.0, help="how long a straight drive lasts (default 8)")
    p.add_argument("--fresh", action="store_true", help="discard the recorded trials of this kind first")
    p.add_argument("--show", action="store_true", help="print the recorded trials and exit")
    p.add_argument("--port", default=DEFAULT_PORT)
    args = p.parse_args(argv)

    record = load_record()
    if args.show:
        show(record)
        return 0

    result = (spin if args.spin else straight)(args, record)
    if result is not None:
        return result
    save_record(record)
    show(record)
    print("  motor_node, track_odometry and teleop_keyboard use this the next time they start.\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
