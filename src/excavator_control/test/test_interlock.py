"""Tests for the fail-safe rules motor_node applies to every monitor."""

from excavator_control.interlock import Interlock


def test_blocked_until_the_monitor_has_spoken():
    assert Interlock("limestone").blocked(0.0) == "no limestone signal yet"


def test_follows_the_monitor():
    lock = Interlock("limestone")
    lock.hear(True, 1.0)
    assert lock.blocked(1.1) is None
    lock.hear(False, 1.2)
    assert lock.blocked(1.3) == "limestone says stop"
    lock.hear(True, 1.4)
    assert lock.blocked(1.5) is None


def test_silence_blocks():
    lock = Interlock("proximity", timeout=1.0)
    lock.hear(True, 10.0)
    assert lock.blocked(11.0) is None
    assert "no proximity signal for 1.1 s" in lock.blocked(11.1)


def test_not_required_never_blocks():
    lock = Interlock("limestone", required=False)
    assert lock.blocked(0.0) is None
    lock.hear(False, 1.0)
    assert lock.blocked(99.0) is None


def test_hear_reports_changes_only():
    lock = Interlock("limestone")
    assert [lock.hear(ok, t) for t, ok in enumerate([False, False, True, True, False])] == \
        [True, False, True, False, True]
