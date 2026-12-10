"""Tests for the limestone interlock's decision logic.

No ROS, no camera, no GPU. The bump cases are the point of the module: each
is one you would otherwise have to find by driving over rocks.
"""

import math

import numpy as np
import pytest

from excavator_perception.limestone import (
    GroundView, LimestoneConfig, LimestoneGate, ground_patch, ground_view,
)

CFG = LimestoneConfig()
DT = 0.2                                   # the node's 5 Hz
GRAVEL = GroundView(0.95, 0.05)
CONCRETE = GroundView(0.02, 0.05)
NO_GROUND = GroundView(float("nan"), 0.0)  # pitched up: the patch is off-screen
FAST, STILL = 1.0, 0.02                    # rad/s


class Drive:
    """Feeds a gate at 5 Hz and remembers when it was clear."""

    def __init__(self, config=CFG):
        self.gate, self.now = LimestoneGate(config), 0.0

    def run(self, seconds, view, tilt=STILL):
        states = []
        for _ in range(round(seconds / DT)):
            self.now += DT
            states.append(self.gate.update(self.now, view, tilt))
        return states


def on_gravel():
    d = Drive()
    assert d.run(2.0, GRAVEL)[-1].clear
    return d


# --- picking the ground by depth -------------------------------------------

H, W, F, CX, CY = 480, 640, 607.0, 320.0, 240.0


def render(pitch_deg, ground_until_m=99.0, camera_height=0.19):
    """Depth and limestone mask of flat ground, camera pitched + = down.

    Limestone covers the ground out to ground_until_m; past it is concrete.
    """
    v = (np.arange(H) - CY) / F
    a = math.radians(pitch_deg)
    down = np.sin(a) + v * np.cos(a)                # per unit of depth
    with np.errstate(divide="ignore"):
        z = np.where(down > 1e-6, camera_height / down, np.nan)
    forward = z * (np.cos(a) - v * np.sin(a))
    depth = np.repeat(z[:, None], W, axis=1).astype(np.float32)
    mask = np.repeat((forward < ground_until_m)[:, None], W, axis=1)
    return depth, mask


def look(pitch_deg, **kwargs):
    depth, mask = render(pitch_deg, **kwargs)
    return ground_view(mask, ground_patch(depth, F, CX, CFG))


@pytest.mark.parametrize("pitch", [-5, 0, 5, 10, 15, 20])
def test_tilting_does_not_change_the_answer(pitch):
    assert look(pitch).share == pytest.approx(1.0)
    assert look(pitch).visible > CFG.min_visible
    # Same ground, limestone ending 0.9 m out: about half the patch, at any tilt.
    assert look(pitch, ground_until_m=0.9).share == pytest.approx(0.53, abs=0.10)


def test_pitched_far_up_the_ground_is_gone_rather_than_not_limestone():
    view = look(-30)
    assert view.visible < CFG.min_visible
    assert math.isnan(view.share)


def test_patch_ignores_dropouts_and_the_machine_itself():
    depth = np.full((H, W), 0.5, np.float32)         # bucket, nearer than near_m
    depth[:100] = np.nan
    depth[100:200] = 0.0
    assert not ground_patch(depth, F, CX, CFG).any()


def test_patch_is_only_as_wide_as_the_machine():
    patch = ground_patch(np.full((H, W), 1.4, np.float32), F, CX, CFG)
    columns = np.flatnonzero(patch[0])
    assert (columns[[0, -1]] - CX) * 1.4 / F == pytest.approx([-0.35, 0.35], abs=0.01)


# --- stopping and resuming -------------------------------------------------

def test_starts_blocked_and_needs_several_views():
    states = Drive().run(1.0, GRAVEL)
    assert [s.clear for s in states] == [False, False, True, True, True]


def test_stops_within_a_second_of_leaving_the_limestone():
    d = on_gravel()
    states = d.run(1.0, CONCRETE)
    assert not states[-1].clear
    assert "NOT enough limestone" in states[-1].reason
    assert not any(s.clear for s in d.run(10.0, CONCRETE))


def test_one_bad_frame_does_not_stop_it():
    d = on_gravel()
    assert all(s.clear for s in d.run(DT, CONCRETE) + d.run(2.0, GRAVEL))


def test_resumes_on_limestone_but_not_inside_the_hysteresis_band():
    d = on_gravel()
    d.run(2.0, CONCRETE)
    between = GroundView(0.57, 0.05)
    assert not any(s.clear for s in d.run(3.0, between))
    assert d.run(2.0, GRAVEL)[-1].clear
    assert all(s.clear for s in d.run(3.0, between))


# --- bumps -----------------------------------------------------------------

def test_blurred_bump_does_not_stop_it():
    # The model finds nothing in a blurred frame, exactly like bare concrete.
    d = on_gravel()
    assert all(s.clear for s in d.run(1.5, CONCRETE, tilt=FAST) + d.run(2.0, GRAVEL))


def test_bump_that_points_the_camera_at_the_ceiling_does_not_stop_it():
    d = on_gravel()
    assert all(s.clear for s in d.run(1.5, NO_GROUND) + d.run(2.0, GRAVEL))


def test_limestone_seen_while_moving_still_counts():
    assert Drive().run(1.0, GRAVEL, tilt=FAST)[-1].clear


@pytest.mark.parametrize("view, tilt", [
    (CONCRETE, FAST), (NO_GROUND, STILL), (None, STILL)])
def test_blind_driving_is_limited(view, tilt):
    d = on_gravel()
    states = d.run(4.0, view, tilt)
    driven = sum(s.clear for s in states) * DT
    assert driven == pytest.approx(CFG.blind_s, abs=DT + 1e-6)
    assert not states[-1].clear
    assert "cannot tell" in states[-1].reason


def test_a_bump_is_no_excuse_to_start():
    # Blocked stays blocked however long it cannot see.
    assert not any(s.clear for s in Drive().run(5.0, CONCRETE, tilt=FAST))
    d = on_gravel()
    d.run(2.0, CONCRETE)
    assert not any(s.clear for s in d.run(5.0, NO_GROUND))


def test_a_trickle_of_good_views_cannot_extend_blind_driving():
    # One good view a second is below min_views, so it must not reset the clock.
    d = on_gravel()
    states = []
    for _ in range(5):
        states += d.run(DT, GRAVEL) + d.run(0.8, NO_GROUND)
    assert not states[-1].clear


def test_leaving_the_limestone_over_a_bump_still_stops():
    d = on_gravel()
    states = d.run(1.0, CONCRETE, tilt=FAST) + d.run(1.0, CONCRETE)
    assert not states[-1].clear


# --- configuration ---------------------------------------------------------

@pytest.mark.parametrize("bad", [
    dict(stop_below=0.7, release_above=0.6), dict(near_m=2.0), dict(near_m=0.0),
    dict(min_views=0), dict(blind_s=0.0), dict(window_s=3.0)])
def test_unsafe_configurations_are_refused(bad):
    with pytest.raises(ValueError):
        LimestoneConfig(**bad)
