"""Feetech leader: read hand-moved STS servos and turn them into 0..1 joint fractions.

The leader servos run with torque OFF, so they turn freely by hand and act as
absolute encoders (12 bits, 0..4095 per turn). Nothing is ever written to them
except the torque-off command.

Only `feetech-servo-sdk` is needed (`pip install feetech-servo-sdk`), not the
whole of lerobot; it is imported lazily so the fake leader and the calibration
math work on a machine without it.

Wrap-around
-----------
A raw reading jumps 4095 -> 0 when a servo turns through its zero. Calibration
stores a `center` in the middle of the travel, and every reading is unwrapped to
lie within half a turn of it, so a leader whose range straddles zero still reads
as one continuous span. The only requirement is that each leader joint's travel
is under half a turn (180 degrees) either side of center, which a hand-moved
lever always is.
"""

import json
import math
import socket
import struct
import time
from dataclasses import asdict, dataclass
from pathlib import Path

TICKS = 4096                     # one full turn of an STS servo
HALF = TICKS // 2

# STS3215 control table (Feetech protocol 0, little-endian)
ADDR_TORQUE_ENABLE = 40
ADDR_PRESENT_POSITION = 56

DEFAULT_PORT = "/dev/ttyACM0"
DEFAULT_BAUD = 1_000_000
DEFAULT_IDS = (2, 3, 6, 1)       # boom, arm, bucket, swing -- the leader bus's ids 1,2,3,6

# Network leader: the servos sit on one machine (the operator station, swPark) and the
# excavator runs on another (the Jetson). stream_leader.py sends raw ticks over UDP.
DEFAULT_UDP_PORT = 5005
LINK_TIMEOUT_S = 0.5             # no fresh packet for this long = leader lost, release

CALIBRATION_FILE = Path(__file__).with_name("leader_calibration.json")


def unwrap(raw, center):
    """Map a raw 0..4095 reading to the value within half a turn of `center`."""
    d = (int(raw) - int(center)) % TICKS
    if d >= HALF:
        d -= TICKS
    return center + d


@dataclass
class JointCalibration:
    servo_id: int
    center: int          # raw ticks, middle of the travel
    low: float           # unwrapped ticks at one end of the travel
    high: float          # unwrapped ticks at the other end
    invert: bool         # True: `low` end means actuator extended

    def fraction(self, raw):
        """0.0 = actuator retracted, 1.0 = extended, clamped to the calibrated travel."""
        span = self.high - self.low
        f = (unwrap(raw, self.center) - self.low) / span
        f = min(1.0, max(0.0, f))
        return 1.0 - f if self.invert else f


def calibration_from_sweep(servo_id, unwrapped_samples, extended_reading, min_span=200):
    """Build a calibration from readings taken while sweeping one leader joint.

    `unwrapped_samples` must already be continuous (see `Unwrapper`).
    `extended_reading` is a raw reading with the joint held at the end that
    should mean "actuator extended".
    """
    low, high = min(unwrapped_samples), max(unwrapped_samples)
    if high - low < min_span:
        raise ValueError(
            f"servo {servo_id} only moved {high - low:.0f} ticks "
            f"(need {min_span}); sweep it through its whole travel"
        )
    if high - low >= TICKS - 64:
        raise ValueError(f"servo {servo_id} travelled a full turn; a leader joint must not")

    mid = int(round((low + high) / 2.0))
    center = mid % TICKS
    # The samples may sit a whole turn away from 0..4095 (they were unwrapped from
    # wherever the sweep began); shift the ends by that many turns so they are in
    # the same frame unwrap(raw, center) produces.
    shift = center - mid
    low, high = low + shift, high + shift

    ext = unwrap(extended_reading, center)
    invert = abs(ext - low) < abs(ext - high)
    return JointCalibration(servo_id, center, round(low, 1), round(high, 1), invert)


class Unwrapper:
    """Track one servo continuously across the 4095 -> 0 seam."""

    def __init__(self):
        self.value = None

    def update(self, raw):
        self.value = raw if self.value is None else unwrap(raw, self.value)
        return self.value


def save_calibration(joints, port, baud, path=CALIBRATION_FILE):
    data = {"port": port, "baud": baud,
            "joints": {name: asdict(cal) for name, cal in joints.items()}}
    Path(path).write_text(json.dumps(data, indent=2) + "\n")


def load_calibration(path=CALIBRATION_FILE):
    """Return (joints, meta). Raises with a usable message when there is no file."""
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"no leader calibration at {path}\n"
                         f"run: python3 tools/teleop/calibrate_leader.py")
    data = json.loads(path.read_text())
    joints = {name: JointCalibration(**cal) for name, cal in data["joints"].items()}
    return joints, {"port": data.get("port"), "baud": data.get("baud")}


class FeetechLeader:
    """Torque-off Feetech STS servos on one bus, read with a single sync read."""

    def __init__(self, port, ids, baud=DEFAULT_BAUD):
        try:
            import scservo_sdk as scs
        except ImportError:
            raise SystemExit("feetech SDK missing: pip install feetech-servo-sdk") from None

        self._scs = scs
        self.ids = list(ids)
        self.port = scs.PortHandler(port)
        if not self.port.openPort():
            raise SystemExit(f"cannot open {port} (is it plugged in? are you in 'dialout'?)")
        if not self.port.setBaudRate(baud):
            raise SystemExit(f"cannot set {port} to {baud} baud")
        self.ph = scs.PacketHandler(0)

        missing = [i for i in self.ids if self.ph.ping(self.port, i)[1] != scs.COMM_SUCCESS]
        if missing:
            self.port.closePort()
            raise SystemExit(f"no answer from servo id(s) {missing} on {port} at {baud} baud")

        # Torque off: the leader is moved by hand and must never fight the operator.
        for i in self.ids:
            self.ph.write1ByteTxRx(self.port, i, ADDR_TORQUE_ENABLE, 0)

        self.sync = scs.GroupSyncRead(self.port, self.ph, ADDR_PRESENT_POSITION, 2)
        for i in self.ids:
            self.sync.addParam(i)

    def read(self):
        """Raw positions, one per id, in the order the ids were given."""
        scs = self._scs
        if self.sync.txRxPacket() == scs.COMM_SUCCESS and all(
                self.sync.isAvailable(i, ADDR_PRESENT_POSITION, 2) for i in self.ids):
            return [self.sync.getData(i, ADDR_PRESENT_POSITION, 2) % TICKS for i in self.ids]

        # A sync read occasionally drops a reply; one-by-one reads recover the step.
        values = []
        for i in self.ids:
            value, result, _ = self.ph.read2ByteTxRx(self.port, i, ADDR_PRESENT_POSITION)
            if result != scs.COMM_SUCCESS:
                raise IOError(f"servo {i}: {self.ph.getTxRxResult(result)}")
            values.append(value % TICKS)
        return values

    def close(self):
        self.port.closePort()


class FakeLeader:
    """Slow sine sweeps instead of hardware, for --fake-leader and tests."""

    def __init__(self, ids, period_s=12.0, clock=None):
        import time
        self.ids = list(ids)
        self.period_s = period_s
        self._clock = clock or time.monotonic
        self._t0 = self._clock()

    def read(self):
        t = self._clock() - self._t0
        return [int(2048 + 600 * math.sin(2 * math.pi * t / self.period_s + k)) % TICKS
                for k, _ in enumerate(self.ids)]

    def close(self):
        pass


# ---------------------------------------------------------------------------- network

# One datagram = one reading of every servo:
#   magic "FTL1" | seq u32 | sender monotonic time f64 | n u8 | n x (id u8, ticks u16)
# Raw ticks, not calibrated fractions: calibration belongs with the follower, so the
# operator station stays a dumb streamer that needs nothing but the Feetech SDK.
PACKET_MAGIC = b"FTL1"
_HEADER = struct.Struct("<4sIdB")
_ENTRY = struct.Struct("<BH")


def encode_packet(seq, t, ids, raw):
    body = b"".join(_ENTRY.pack(i, int(v) % TICKS) for i, v in zip(ids, raw))
    return _HEADER.pack(PACKET_MAGIC, seq & 0xFFFFFFFF, t, len(ids)) + body


def decode_packet(data):
    """Returns (seq, t, {id: ticks}), or None for anything that is not a leader packet."""
    if len(data) < _HEADER.size:
        return None
    magic, seq, t, n = _HEADER.unpack_from(data)
    if magic != PACKET_MAGIC or len(data) != _HEADER.size + n * _ENTRY.size:
        return None
    ticks = dict(_ENTRY.unpack_from(data, _HEADER.size + k * _ENTRY.size) for k in range(n))
    return seq, t, ticks


class LeaderLost(IOError):
    """The network leader went quiet (or never started). The follower must release."""


class UdpLeader:
    """The leader as seen from the excavator: the newest packet from stream_leader.py.

    `read()` has the same contract as FeetechLeader.read() -- raw ticks in the order of
    `ids` -- but raises LeaderLost when the newest packet is older than `timeout_s`, so
    a dropped Wi-Fi link, a crashed streamer or an unplugged adapter all end in a release
    rather than the machine chasing a frozen target.
    """

    def __init__(self, port=DEFAULT_UDP_PORT, ids=DEFAULT_IDS, timeout_s=LINK_TIMEOUT_S,
                 bind="0.0.0.0", clock=time.monotonic):
        self.ids = list(ids)
        self.timeout_s = timeout_s
        self._clock = clock
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        # No SO_REUSEADDR: with it a second listener binds the same port and silently
        # takes packets from the first, so a forgotten teleop in another terminal would
        # starve this one. Fail loudly instead.
        try:
            self.sock.bind((bind, port))
        except OSError as e:
            self.sock.close()
            raise SystemExit(f"cannot listen on udp {port}: {e.strerror}. Is another "
                             f"teleop / record_episodes / calibrate_leader already running "
                             f"on this machine?") from None
        self.sock.setblocking(False)
        self.port = self.sock.getsockname()[1]
        self.sender = None
        self.last_seq = None
        self.last_rx = None
        self.last_raw = None
        self.received = 0
        self.dropped = 0              # sequence gaps: packets lost or reordered in transit
        self.problem = None           # why the newest packet was unusable, for the status line
        self.ignored = 0              # packets from a second streamer while the first is live
        self.other_sender = None
        self.other_rx = None
        self._switched_from = None    # set when a new streamer takes over; read() releases once

    def fresh(self):
        return self.last_rx is not None and self._clock() - self.last_rx <= self.timeout_s

    def _accept(self, data, addr):
        pkt = decode_packet(data)
        if pkt is None:
            return
        seq, _, ticks = pkt
        switched = self.sender is not None and addr != self.sender
        if switched and self.fresh():
            # One leader at a time. Two streamers interleaved would have the machine
            # alternate between two leaders' positions.
            self.ignored += 1
            self.other_sender, self.other_rx = addr, self._clock()
            return
        missing = [i for i in self.ids if i not in ticks]
        if missing:
            self.problem = f"streamer {addr[0]} sends no id {missing}"
            return
        if not switched and self.last_seq is not None:
            ahead = (seq - self.last_seq) & 0xFFFFFFFF
            if ahead == 0 or ahead > 0x7FFFFFFF:
                if self.fresh():
                    return            # stale or duplicate: a newer reading already won
                # Heard from again after the link went quiet: a restarted streamer
                # reusing its port, whose sequence starts over.
            elif ahead > 1:
                self.dropped += ahead - 1
        if switched:
            self._switched_from = self.sender
        self.sender, self.last_seq = addr, seq
        self.last_raw = [ticks[i] for i in self.ids]
        self.last_rx = self._clock()
        self.received += 1
        self.problem = None

    def poll(self):
        """Drain the socket; only the newest reading matters for control."""
        while True:
            try:
                data, addr = self.sock.recvfrom(512)
            except (BlockingIOError, InterruptedError):
                return
            self._accept(data, addr)

    def second_streamer(self):
        """Address of another streamer heard in the last second, else None."""
        if self.other_rx is not None and self._clock() - self.other_rx < 1.0:
            return self.other_sender
        return None

    def flush(self):
        """Forget everything queued, e.g. after blocking on input(): if the socket buffer
        overflowed meanwhile, the kernel kept the OLDEST packets, so draining would hand
        back a stale position. The next read waits for a reading sent after this call."""
        while True:
            try:
                self.sock.recvfrom(512)
            except (BlockingIOError, InterruptedError):
                break
        self.last_raw = self.last_rx = None

    def age(self):
        return None if self.last_rx is None else self._clock() - self.last_rx

    def read(self):
        self.poll()
        if self._switched_from is not None:
            # A different streamer took over (the old one went quiet). Its leader may
            # sit somewhere else entirely, so this counts as a lost link: release, and
            # the operator re-engages after lining up.
            old, self._switched_from = self._switched_from, None
            raise LeaderLost(f"leader stream switched from {old[0]}:{old[1]} "
                             f"to {self.sender[0]}:{self.sender[1]}")
        if self.last_raw is None:
            raise LeaderLost(self.problem or f"waiting for stream_leader.py on udp {self.port}")
        if self.age() > self.timeout_s:
            raise LeaderLost(f"no leader packet for {self.age():.1f}s")
        return list(self.last_raw)

    def close(self):
        self.sock.close()


def wait_for_leader(leader, timeout_s=30.0, clock=time.monotonic):
    """Block until a UdpLeader has a fresh reading, printing why it has not yet."""
    import sys
    deadline = clock() + timeout_s
    while True:
        try:
            return leader.read()
        except LeaderLost as e:
            if clock() > deadline:
                raise SystemExit(f"\n  no leader: {e}") from None
            sys.stdout.write(f"\r  {e} ...   ")
            sys.stdout.flush()
            time.sleep(0.1)
