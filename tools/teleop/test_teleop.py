"""Tests for the Feetech leader -> linear actuator teleop. No hardware needed.

    python3 -m pytest tools/teleop/ -q
"""

import json

import numpy as np
import pytest

from leader import (JointCalibration, Unwrapper, calibration_from_sweep,
                    load_calibration, save_calibration, unwrap)
from record_episodes import (JOINT_NAMES, EpisodeWriter, FakeLSS,
                             FakePCA, SwingFollower, TeleopSession, fake_calibration,
                             make_actuator_follower, ROD_SPEED_MM_S)


# ---------------------------------------------------------------- calibration math

def test_unwrap_crosses_the_seam():
    assert unwrap(10, 4090) == 4106
    assert unwrap(4090, 10) == -6
    assert unwrap(2000, 2048) == 2000


def test_unwrapper_is_continuous_across_zero():
    u = Unwrapper()
    values = [u.update(r) for r in (4000, 4090, 20, 100)]
    assert values == [4000, 4090, 4116, 4196]


def test_fraction_ends_and_clamp():
    cal = JointCalibration(1, 2048, 1548.0, 2548.0, False)
    assert cal.fraction(1548) == 0.0
    assert cal.fraction(2548) == 1.0
    assert cal.fraction(2048) == pytest.approx(0.5)
    assert cal.fraction(3000) == 1.0          # past the end stop: clamp, never overshoot
    assert cal.fraction(1000) == 0.0


def test_invert_flips_direction():
    cal = JointCalibration(1, 2048, 1548.0, 2548.0, True)
    assert cal.fraction(1548) == 1.0
    assert cal.fraction(2548) == 0.0


def test_sweep_across_zero_calibrates_continuously():
    """A travel straddling the 4095/0 seam must not read as a near-full turn."""
    u = Unwrapper()
    raw_sweep = [3800, 3950, 4095, 100, 300]
    samples = [u.update(r) for r in raw_sweep]
    cal = calibration_from_sweep(1, samples, extended_reading=300)
    assert cal.high - cal.low == pytest.approx(596)
    assert cal.invert is False
    assert cal.fraction(300) == pytest.approx(1.0)
    assert cal.fraction(3800) == pytest.approx(0.0)
    assert cal.fraction(4050) == pytest.approx((4050 - 3800) / 596, abs=0.01)


def test_sweep_from_far_unwrapped_frame():
    """Samples unwrapped a whole turn away from 0..4095 still give a valid center."""
    samples = [5000, 5300, 5600]               # raw 904..1504, one turn up
    cal = calibration_from_sweep(2, samples, extended_reading=904)
    assert 0 <= cal.center < 4096
    assert cal.invert is True
    assert cal.fraction(904) == pytest.approx(1.0)
    assert cal.fraction(1504) == pytest.approx(0.0)


def test_sweep_too_small_is_rejected():
    with pytest.raises(ValueError, match="sweep it"):
        calibration_from_sweep(1, [2000, 2050], extended_reading=2050)


def test_calibration_round_trip(tmp_path):
    joints = {"boom": JointCalibration(1, 100, 50.0, 700.0, True)}
    path = tmp_path / "cal.json"
    save_calibration(joints, "/dev/ttyACM0", 1_000_000, path)
    loaded, meta = load_calibration(path)
    assert loaded == joints
    assert meta == {"port": "/dev/ttyACM0", "baud": 1_000_000}


# ---------------------------------------------------------------- session

class ScriptedLeader:
    def __init__(self, readings):
        self.readings = list(readings)

    def read(self):
        return self.readings.pop(0) if len(self.readings) > 1 else self.readings[0]

    def close(self):
        pass


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


MID = 2048                                     # leader at mid travel (fake calibration)
DEG_PER_S = ROD_SPEED_MM_S * 180 / 100         # servo deg/s: 0..180 spans the 100 mm stroke
LOW, HIGH = 1448, 2648                         # leader at its calibrated ends


def make_session(tmp_path, readings, start=90.0, smoothing=1.0, deadband=0.5,
                 swing_start=0.0):
    pca = FakePCA()
    clock = Clock()
    lss = FakeLSS(position=swing_start, clock=clock)
    followers = {n: make_actuator_follower(pca, ch, (0, 180), start, deadband)
                 for ch, n in enumerate(JOINT_NAMES[:3])}
    followers["swing"] = SwingFollower(lss, (-4000, 1500), deadband=10, max_speed=70)
    writer = EpisodeWriter(tmp_path, {"task": "test"})
    session = TeleopSession(ScriptedLeader(readings), fake_calibration([1, 2, 3, 4]),
                            followers, writer, smoothing=smoothing)
    return session, pca, lss, clock


def test_nothing_moves_until_engaged(tmp_path):
    session, pca, lss, _ = make_session(tmp_path, [[HIGH] * 4])
    for t in range(5):
        session.step(t * 0.05)
    assert pca.pulses == {}
    assert lss.target is None


def test_engaged_leader_drives_every_joint(tmp_path):
    session, pca, lss, _ = make_session(tmp_path, [[LOW, MID, HIGH, HIGH]])
    session.handle_key("e")
    session.step(0.0)
    assert session.commands == {"boom": 0.0, "arm": 90.0, "bucket": 180.0, "swing": 1500}
    assert pca.pulses == {0: 1000.0, 1: 1500.0, 2: 2000.0}
    assert lss.target == 1500


def test_swing_maps_leader_onto_lss_range(tmp_path):
    session, _, lss, _ = make_session(tmp_path, [[MID, MID, MID, LOW]])
    session.handle_key("e")
    session.step(0.0)
    assert lss.target == -4000
    assert isinstance(lss.target, int)          # LSS takes integer positions


def test_release_stops_actuators_and_holds_swing(tmp_path):
    session, pca, lss, clock = make_session(tmp_path, [[MID] * 4])
    session.handle_key("e")
    session.step(0.0)
    clock.t = 0.5
    session.handle_key(" ")
    assert pca.pulses == {}
    assert lss.target is None                   # hold: stop where it is
    assert session.engaged is False


def test_deadband_suppresses_jitter(tmp_path):
    session, _, _, _ = make_session(tmp_path, [[MID] * 4, [MID + 1] * 4, [MID + 2] * 4])
    session.handle_key("e")
    session.step(0.0)
    first = dict(session.commands)
    session.step(0.05)        # 1 tick = 0.15 deg actuator, 4.6 swing units: inside both deadbands
    assert session.commands == first


def test_actuator_estimate_lags_command_at_rated_speed(tmp_path):
    session, _, _, _ = make_session(tmp_path, [[HIGH, MID, MID, MID]], start=90.0)
    session.handle_key("e")
    session.step(0.0)                          # command boom to 180
    session.step(1.0)                          # one second of travel at the rated speed
    assert session.followers["boom"].state() == pytest.approx(90.0 + DEG_PER_S)
    assert session.followers["arm"].state() == pytest.approx(90.0)


def test_swing_state_is_measured(tmp_path):
    session, _, lss, clock = make_session(tmp_path, [[MID, MID, MID, HIGH]], swing_start=0.0)
    session.handle_key("e")
    session.step(0.0)                          # command swing to 1500
    clock.t = 1.0                              # FakeLSS moves 300 units/s
    _, _, state = session.step(1.0)
    assert state[3] == pytest.approx(300)


def test_swing_read_failure_keeps_last_position(tmp_path):
    session, _, lss, _ = make_session(tmp_path, [[MID] * 4], swing_start=250.0)
    lss.getPosition = lambda: None
    _, _, state = session.step(0.0)
    assert state[3] == 250.0


def test_gap_percent_compares_joints_on_one_scale(tmp_path):
    session, _, _, _ = make_session(tmp_path, [[MID] * 4], start=90.0, swing_start=-1250.0)
    _, target, state = session.step(0.0)
    # swing target -1250 is the middle of -4000..1500; everything lined up
    assert session.gap_percent(target, state) == pytest.approx(0.0)


def test_record_and_save_episode(tmp_path):
    session, _, _, clock = make_session(tmp_path, [[HIGH, MID, LOW, MID]])
    session.handle_key("r")
    assert not session.writer.recording       # must engage first
    session.handle_key("e")
    session.handle_key("r")
    for k in range(4):
        clock.t = k * 0.05
        session.step(k * 0.05)
    session.handle_key("r")

    ep = tmp_path / "episode_000"
    data = np.load(ep / "data.npz")
    assert data["action"].shape == (4, 4)
    assert data["observation_state"].shape == (4, 4)
    assert data["leader_raw"].shape == (4, 4)
    np.testing.assert_allclose(data["action"][0], [180.0, 90.0, 0.0, -1250])
    np.testing.assert_allclose(data["observation_state"][0], [90.0, 90.0, 90.0, 0.0])
    np.testing.assert_allclose(data["t"], [0.0, 0.05, 0.1, 0.15])
    assert (data["frame"] == -1).all()
    meta = json.loads((ep / "meta.json").read_text())
    assert meta["steps"] == 4 and meta["task"] == "test"


def test_release_while_recording_saves(tmp_path):
    session, _, _, _ = make_session(tmp_path, [[MID] * 4])
    session.handle_key("e")
    session.handle_key("r")
    session.step(0.0)
    session.handle_key(" ")
    assert (tmp_path / "episode_000" / "data.npz").exists()


def test_last_actuator_command_survives_release(tmp_path):
    """The state file written on exit needs the last command even after a release."""
    session, _, _, _ = make_session(tmp_path, [[HIGH, MID, MID, MID]])
    session.handle_key("e")
    session.step(0.0)
    session.handle_key(" ")
    assert session.followers["boom"].cmd is None
    assert session.followers["boom"].last_cmd == 180.0


def test_discard_removes_episode_and_numbers_continue(tmp_path):
    session, _, _, _ = make_session(tmp_path, [[MID] * 4])
    session.handle_key("e")
    session.handle_key("r")
    session.step(0.0)
    session.handle_key("r")                    # saved episode_000
    session.handle_key("r")
    session.step(0.1)
    session.handle_key("x")                    # discarded episode_001
    session.handle_key("r")
    session.step(0.2)
    session.handle_key("r")                    # saved as episode_001 again
    assert sorted(p.name for p in tmp_path.iterdir()) == ["episode_000", "episode_001"]


def test_q_quits(tmp_path):
    session, _, _, _ = make_session(tmp_path, [[MID] * 4])
    assert session.handle_key("q") is False


# ---------------------------------------------------------------- network leader

import socket as _socket

from leader import LeaderLost, UdpLeader, decode_packet, encode_packet


def test_packet_round_trip():
    pkt = encode_packet(7, 12.5, [1, 2, 3, 6], [0, 4095, 2048, 4096 + 5])
    assert decode_packet(pkt) == (7, 12.5, {1: 0, 2: 4095, 3: 2048, 6: 5})


def test_garbage_is_not_a_packet():
    assert decode_packet(b"") is None
    assert decode_packet(b"hello world, not a leader packet") is None
    pkt = encode_packet(1, 0.0, [1, 2], [10, 20])
    assert decode_packet(pkt[:-1]) is None                 # truncated
    assert decode_packet(b"XXXX" + pkt[4:]) is None        # wrong magic


class Link:
    """A UdpLeader on loopback, with a sender socket and a controllable clock."""

    def __init__(self, ids=(1, 2, 3, 6), timeout_s=0.5):
        self.clock = Clock()
        self.leader = UdpLeader(0, ids, timeout_s, bind="127.0.0.1", clock=self.clock)
        self.tx = _socket.socket(_socket.AF_INET, _socket.SOCK_DGRAM)

    def send(self, seq, raw, ids=(1, 2, 3, 6), tx=None):
        (tx or self.tx).sendto(encode_packet(seq, 0.0, ids, raw),
                               ("127.0.0.1", self.leader.port))

    def read(self):
        import time
        time.sleep(0.01)                                   # let loopback deliver
        return self.leader.read()

    def close(self):
        self.tx.close()
        self.leader.close()


@pytest.fixture
def link():
    lk = Link()
    yield lk
    lk.close()


def test_udp_leader_waits_for_first_packet(link):
    with pytest.raises(LeaderLost, match="waiting"):
        link.leader.read()


def test_udp_leader_returns_newest_in_id_order(link):
    link.send(0, [10, 20, 30, 40])
    link.send(1, [11, 21, 31, 41])
    assert link.read() == [11, 21, 31, 41]


def test_udp_leader_reorders_by_id_not_position():
    lk = Link(ids=(6, 1))                                  # calibration asks in its own order
    try:
        lk.send(0, [10, 20, 30, 40])
        assert lk.read() == [40, 10]
    finally:
        lk.close()


def test_udp_leader_ignores_late_packet(link):
    link.send(5, [500] * 4)
    link.send(4, [400] * 4)                                # arrived out of order
    assert link.read() == [500] * 4


def test_udp_leader_counts_gaps(link):
    link.send(0, [1] * 4)
    link.send(3, [2] * 4)
    link.read()
    assert link.leader.dropped == 2


def test_udp_leader_goes_stale(link):
    link.send(0, [100] * 4)
    assert link.read() == [100] * 4
    link.clock.t = 0.6                                     # > timeout, nothing new
    with pytest.raises(LeaderLost, match="no leader packet"):
        link.leader.read()


def test_udp_leader_rejects_stream_missing_an_id(link):
    link.send(0, [1, 2, 3], ids=(1, 2, 3))
    with pytest.raises(LeaderLost, match=r"no id \[6\]"):
        link.read()


def test_second_streamer_is_ignored_while_first_is_live(link):
    link.send(1000, [1] * 4)
    link.read()
    tx2 = _socket.socket(_socket.AF_INET, _socket.SOCK_DGRAM)
    try:
        link.send(0, [2] * 4, tx=tx2)
        link.send(1001, [3] * 4)
        assert link.read() == [3] * 4                      # never the other leader
        assert link.leader.ignored == 1
        assert link.leader.second_streamer() is not None
        assert link.leader.dropped == 0                    # not mistaken for packet loss
    finally:
        tx2.close()


def test_streamer_switch_after_silence_releases_once(link):
    link.send(1000, [1] * 4)
    link.read()
    link.clock.t = 1.0                                     # first streamer went quiet
    tx2 = _socket.socket(_socket.AF_INET, _socket.SOCK_DGRAM)   # restarted: new source port
    try:
        link.send(0, [2] * 4, tx=tx2)
        with pytest.raises(LeaderLost, match="switched"):
            link.read()                                    # forces a release
        assert link.leader.read() == [2] * 4               # then follows the new one
    finally:
        tx2.close()


def test_second_listener_fails_loudly(link):
    with pytest.raises(SystemExit, match="already running"):
        UdpLeader(link.leader.port, bind="127.0.0.1")


def test_same_sender_sequence_reset_accepted_after_silence(link):
    link.send(1000, [1] * 4)
    link.read()
    link.clock.t = 1.0                                     # link went quiet
    link.send(0, [2] * 4)                                  # same socket, seq restarted
    assert link.read() == [2] * 4


def test_flush_forces_a_fresh_reading(link):
    link.send(0, [1] * 4)
    link.read()
    link.send(1, [2] * 4)                                  # queued while blocked on input()
    import time
    time.sleep(0.01)
    link.leader.flush()
    with pytest.raises(LeaderLost):
        link.leader.read()
    link.send(2, [3] * 4)
    assert link.read() == [3] * 4


class FlakyLeader(ScriptedLeader):
    """Scripted readings; None in the script means the link is down for that step."""

    def read(self):
        value = super().read()
        if value is None:
            raise LeaderLost("no leader packet for 0.6s")
        return value


def make_flaky_session(tmp_path, readings):
    session, pca, lss, clock = make_session(tmp_path, [[MID] * 4])
    session.leader = FlakyLeader(readings)
    return session, pca, lss, clock


def test_link_loss_releases_everything(tmp_path):
    session, pca, lss, _ = make_flaky_session(tmp_path, [[MID] * 4, None])
    session.handle_key("e")
    session.step(0.0)
    assert pca.pulses and lss.target is not None
    raw, _, _ = session.step(0.05)
    assert raw == [MID] * 4                                # last good reading, for display
    assert session.engaged is False
    assert pca.pulses == {}
    assert lss.target is None
    assert "LINK LOST" in session.note


def test_link_loss_saves_the_episode(tmp_path):
    session, _, _, _ = make_flaky_session(tmp_path, [[MID] * 4, [MID] * 4, None])
    session.handle_key("e")
    session.step(0.0)
    session.handle_key("r")
    session.step(0.05)
    session.step(0.10)
    assert not session.writer.recording
    assert (tmp_path / "episode_000" / "data.npz").exists()


def test_cannot_engage_while_link_down_and_no_auto_reengage(tmp_path):
    session, pca, _, _ = make_flaky_session(tmp_path, [[MID] * 4, None, [HIGH] * 4])
    session.step(0.0)
    session.step(0.05)                                     # link down
    session.handle_key("e")
    assert session.engaged is False
    session.step(0.10)                                     # link back
    assert session.link_ok and not session.engaged         # operator must re-engage
    assert pca.pulses == {}
    session.handle_key("e")
    session.step(0.15)
    assert session.engaged and pca.pulses


def test_lost_before_first_reading_is_an_error(tmp_path):
    session, _, _, _ = make_flaky_session(tmp_path, [None])
    with pytest.raises(LeaderLost):
        session.step(0.0)


def test_no_record_teleops_but_never_records(tmp_path):
    from record_episodes import NoRecording
    session, pca, _, _ = make_session(tmp_path, [[HIGH] * 4])
    session.writer = NoRecording()
    session.handle_key("e")
    session.handle_key("r")
    assert session.note == "teleop only -- recording is off"
    session.step(0.0)
    assert pca.pulses == {0: 2000.0, 1: 2000.0, 2: 2000.0}     # still drives the machine
    session.handle_key("x")
    session.handle_key(" ")
    assert pca.pulses == {}
    assert not list(tmp_path.iterdir())                         # nothing written


# --- Follower pulse scale: the travel limits must not rescale the pulse ----------------

def _pulse_rod_mm(us):
    return (us - 1000.0) / 1000.0 * 100.0          # 1.0 ms = rod in, 2.0 ms = rod out


@pytest.mark.parametrize("name, limits", [("boom", (125, 180)), ("arm", (10, 180)),
                                          ("bucket", (10, 150))])
def test_real_limits_keep_the_full_stroke_pulse_scale(name, limits):
    """Regression: main() once built each PCAServo with min/max = the travel limits.

    That stretched the boom's 125..180 over the rod's whole 0..100 mm, so most of the
    leader's travel drove the boom into its linkage stop and it did not move.
    """
    from record_episodes import FakePCA
    pca = FakePCA()
    low, high = limits
    f = make_actuator_follower(pca, 0, limits, start=low, deadband=0.5)
    for cmd in (low, (low + high) / 2, high):
        f.command(cmd)
        assert _pulse_rod_mm(pca.pulses[0]) == pytest.approx(cmd / 180 * 100, abs=0.1)
    f.command(low)
    assert _pulse_rod_mm(pca.pulses[0]) >= low / 180 * 100 - 0.1   # never past the linkage stop


def test_boom_follows_leader_across_its_whole_travel(tmp_path):
    """Every 10% of leader boom travel moves the follower, inside 125..180."""
    from record_episodes import FakePCA, TeleopSession
    pca = FakePCA()
    clock = Clock()
    followers = {"boom": make_actuator_follower(pca, 0, (125, 180), 152.5, 0.5),
                 "arm": make_actuator_follower(pca, 1, (10, 180), 95.0, 0.5),
                 "bucket": make_actuator_follower(pca, 2, (10, 150), 80.0, 0.5),
                 "swing": SwingFollower(FakeLSS(clock=clock), (-4000, 1500), 10, 70)}
    readings = [[LOW + k * (HIGH - LOW) / 10, MID, MID, MID] for k in range(11)]
    session = TeleopSession(ScriptedLeader(readings), fake_calibration([1, 2, 3, 4]),
                            followers, EpisodeWriter(tmp_path, {"task": "t"}), smoothing=1.0)
    session.handle_key("e")
    rods = []
    for k in range(11):
        session.step(float(k))
        rods.append(_pulse_rod_mm(pca.pulses[0]))
    assert all(b > a for a, b in zip(rods, rods[1:]))             # moves at every step
    assert min(rods) == pytest.approx(125 / 180 * 100, abs=0.2)   # 69.4 mm, the stop
    assert max(rods) == pytest.approx(100.0, abs=0.2)


def test_follower_speed_ignores_travel_limits():
    from record_episodes import FakePCA
    f = make_actuator_follower(FakePCA(), 0, (125, 180), start=125, deadband=0.5)
    f.command(180)
    f.advance(1.0)
    assert f.state() == pytest.approx(125 + DEG_PER_S)   # same deg/s on every joint


def test_command_outside_limits_refused():
    from record_episodes import FakePCA
    f = make_actuator_follower(FakePCA(), 0, (125, 180), start=150, deadband=0.5)
    with pytest.raises(ValueError):
        f.command(124)


# --- Shared hardware constants ---------------------------------------------------------

def test_hardware_constants_come_from_excavator_control():
    """The leader teleop once had its own swing range of +/-4000 (400 deg left)."""
    import record_episodes as r
    from excavator_control import arm_config, drive_config
    assert r.SWING_RANGE == drive_config.SWING_LIMITS_COUNTS == (-1850, 1900)
    assert r.SWING_MAX_SPEED == drive_config.SWING_MAX_SPEED
    assert r.SWING_ID == drive_config.SWING_ID
    assert r.ROD_SPEED_MM_S == arm_config.DEFAULT_ROD_SPEED_MM_S
    assert {n: r.ACTUATORS[n][2] for n in r.ACTUATORS} == \
        {n: arm_config.JOINTS[n].channel for n in arm_config.JOINTS}


def test_swing_range_may_narrow_never_widen():
    from record_episodes import check_swing_range
    check_swing_range((-1850, 1900))
    check_swing_range((-1000, 1000))                    # narrower: fine
    for bad in [(-4000, 4000), (-5000, 1500), (-1851, 1900), (-1850, 1901), (500, 100)]:
        with pytest.raises(SystemExit):
            check_swing_range(bad)
