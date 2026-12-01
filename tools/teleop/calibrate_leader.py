"""Calibrate the Feetech leader: learn each joint's travel and which end means "extend".

Run once after assembling the leader, and again if a servo horn is re-seated.

    python3 tools/teleop/calibrate_leader.py                      # boom 2, arm 3, bucket 6, swing 1
    python3 tools/teleop/calibrate_leader.py --port /dev/ttyUSB1 --ids 2,3,6,1
    python3 tools/teleop/calibrate_leader.py --listen             # leader on swPark, sent by
                                                                  # stream_leader.py
    python3 tools/teleop/calibrate_leader.py --fake-leader        # no hardware, just try it

Steps:
  1. Move every leader joint slowly through its whole travel, end stop to end stop,
     then press Enter.
  2. For each joint, hold it at the end that should extend its actuator (or, for
     the swing, turn the cab left), press Enter.

The result goes to tools/teleop/leader_calibration.json (git-ignored: it belongs to
this leader, not to the code). Nothing is sent to the machine.
"""

import argparse
import select
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from leader import (CALIBRATION_FILE, DEFAULT_BAUD, DEFAULT_IDS, DEFAULT_PORT,  # noqa: E402
                    DEFAULT_UDP_PORT, FakeLeader, FeetechLeader, LeaderLost, UdpLeader,
                    Unwrapper, calibration_from_sweep, save_calibration, wait_for_leader)

JOINT_NAMES = ("boom", "arm", "bucket", "swing")

# Which end of each leader joint maps to the HIGH end of its follower's range.
HIGH_END = {
    "boom": "EXTENDS the boom actuator",
    "arm": "EXTENDS the arm actuator",
    "bucket": "EXTENDS the bucket actuator",
    "swing": "turns the cab LEFT",
}


def parse_ids(text):
    ids = [int(x) for x in text.split(",")]
    if len(ids) != len(JOINT_NAMES):
        raise argparse.ArgumentTypeError(f"need {len(JOINT_NAMES)} ids (boom,arm,bucket,swing)")
    return ids


def enter_pressed():
    """Non-blocking: True once a line (Enter) is waiting on stdin, consuming it."""
    if select.select([sys.stdin], [], [], 0)[0]:
        sys.stdin.readline()
        return True
    return False


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--port", default=DEFAULT_PORT)
    p.add_argument("--baud", type=int, default=DEFAULT_BAUD)
    p.add_argument("--ids", type=parse_ids, default=list(DEFAULT_IDS),
                   help="servo ids for boom,arm,bucket,swing (default %s)"
                        % ",".join(map(str, DEFAULT_IDS)))
    p.add_argument("--fake-leader", action="store_true", help="simulate the servos")
    p.add_argument("--listen", type=int, nargs="?", const=DEFAULT_UDP_PORT, default=None,
                   metavar="UDP_PORT",
                   help=f"take the leader from stream_leader.py over UDP "
                        f"(default port {DEFAULT_UDP_PORT})")
    p.add_argument("--out", type=Path, default=CALIBRATION_FILE)
    args = p.parse_args(argv)

    if args.listen is not None:
        leader = UdpLeader(args.listen, args.ids, timeout_s=1.0)
        print(f"\n  listening for stream_leader.py on udp {leader.port} (ids {args.ids})")
        wait_for_leader(leader)
        port_label = f"udp:{args.listen}"
    else:
        leader = (FakeLeader(args.ids, period_s=3.0) if args.fake_leader
                  else FeetechLeader(args.port, args.ids, args.baud))
        port_label = args.port
    trackers = [Unwrapper() for _ in args.ids]
    samples = [[] for _ in args.ids]

    try:
        print("\n  Step 1: move EVERY leader joint through its full travel, then press Enter.\n")
        while not enter_pressed():
            try:
                reading = leader.read()
            except LeaderLost as e:
                sys.stdout.write(f"\r  {e} ...   ")
                sys.stdout.flush()
                time.sleep(0.1)
                continue
            for k, raw in enumerate(reading):
                samples[k].append(trackers[k].update(raw))
            cells = "   ".join(f"{name} {min(s):6.0f}..{max(s):6.0f}"
                               for name, s in zip(JOINT_NAMES, samples))
            sys.stdout.write(f"\r  {cells}   ")
            sys.stdout.flush()
            time.sleep(0.02)

        joints = {}
        for k, name in enumerate(JOINT_NAMES):
            input(f"\n  Step 2: hold {name.upper()} at the end that {HIGH_END[name]}, "
                  f"then press Enter. ")
            if isinstance(leader, UdpLeader):
                leader.flush()
                extended = wait_for_leader(leader, timeout_s=3.0)[k]
            else:
                extended = leader.read()[k]
            joints[name] = calibration_from_sweep(args.ids[k], samples[k], extended)
    finally:
        leader.close()

    save_calibration(joints, port_label, args.baud, args.out)
    print()
    for name, cal in joints.items():
        print(f"  {name:6s} id {cal.servo_id}  travel {cal.high - cal.low:5.0f} ticks "
              f"({(cal.high - cal.low) * 360 / 4096:5.1f} deg)  invert {cal.invert}")
    print(f"\n  saved {args.out}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
