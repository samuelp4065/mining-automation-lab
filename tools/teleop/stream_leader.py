"""Stream the Feetech leader over the network: run this on the machine the leader is plugged into.

The leader (hand-moved, torque-off STS servos) is on the operator station (swPark,
/dev/ttyACM0); the excavator is the Jetson. This reads every servo at --hz and sends
the raw ticks to the Jetson over UDP. It never drives anything, and it never calibrates:
the Jetson owns the calibration and the control loop.

    # on swPark (needs only: pip install feetech-servo-sdk)
    python3 tools/teleop/stream_leader.py --to ae-jetson                 # ids 1,2,3,6
    python3 tools/teleop/stream_leader.py --to 100.110.37.61 --hz 50
    python3 tools/teleop/stream_leader.py --to 127.0.0.1 --fake-leader   # no hardware

    # then on the Jetson
    python3 tools/teleop/calibrate_leader.py --listen        # once
    python3 tools/teleop/record_episodes.py  --listen        # teleop + record

UDP, not TCP: a late reading is worthless, so nothing is retransmitted. If this stops
(Ctrl-C, crash, unplugged adapter, lost link) the Jetson's watchdog sees the stream go
quiet and releases every joint within LINK_TIMEOUT_S.
"""

import argparse
import socket
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from leader import (DEFAULT_BAUD, DEFAULT_IDS, DEFAULT_PORT, DEFAULT_UDP_PORT,  # noqa: E402
                    FakeLeader, FeetechLeader, encode_packet)


def parse_ids(text):
    return [int(x) for x in text.split(",")]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--to", required=True, help="excavator host (Tailscale name or IP)")
    p.add_argument("--udp-port", type=int, default=DEFAULT_UDP_PORT)
    p.add_argument("--port", default=DEFAULT_PORT, help=f"leader serial port ({DEFAULT_PORT})")
    p.add_argument("--baud", type=int, default=DEFAULT_BAUD)
    p.add_argument("--ids", type=parse_ids, default=list(DEFAULT_IDS),
                   help="servo ids to stream (default %s)" % ",".join(map(str, DEFAULT_IDS)))
    p.add_argument("--hz", type=float, default=50.0, help="send rate (default 50)")
    p.add_argument("--fake-leader", action="store_true", help="simulated servos")
    args = p.parse_args(argv)

    dest = (socket.gethostbyname(args.to), args.udp_port)
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    leader = (FakeLeader(args.ids) if args.fake_leader
              else FeetechLeader(args.port, args.ids, args.baud))

    print(f"\n  leader {'fake' if args.fake_leader else args.port}  ids {args.ids}"
          f"  ->  udp {dest[0]}:{dest[1]} at {args.hz:g} Hz   (Ctrl-C to stop)\n")
    period = 1.0 / args.hz
    seq = sent = errors = 0
    window_start, window_sent = time.monotonic(), 0
    rate = 0.0
    next_tick = time.monotonic()
    try:
        while True:
            try:
                raw = leader.read()
            except IOError as e:
                # Send nothing: silence is what tells the Jetson to release.
                errors += 1
                sys.stdout.write(f"\r  read error ({errors}): {e}          ")
                sys.stdout.flush()
            else:
                try:
                    sock.sendto(encode_packet(seq, time.monotonic(), args.ids, raw), dest)
                    sent += 1
                    window_sent += 1
                except OSError as e:
                    errors += 1
                    sys.stdout.write(f"\r  send error ({errors}): {e}          ")
                seq += 1
                now = time.monotonic()
                if now - window_start >= 1.0:
                    rate = window_sent / (now - window_start)
                    window_start, window_sent = now, 0
                cells = "  ".join(f"id{i} {v:4d}" for i, v in zip(args.ids, raw))
                sys.stdout.write(f"\r  {cells}   {rate:4.1f} Hz  sent {sent}  errors {errors}   ")
            sys.stdout.flush()

            next_tick += period
            delay = next_tick - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            else:
                next_tick = time.monotonic()
    except KeyboardInterrupt:
        pass
    finally:
        leader.close()
        sock.close()
        print(f"\n\n  stopped after {sent} packets; the Jetson releases on its own\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
