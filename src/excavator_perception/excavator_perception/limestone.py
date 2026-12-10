"""Limestone interlock decision logic, with no ROS, no camera and no GPU.

The question is "is the ground ahead of the tracks limestone?", and the hard
part is that the camera is bolted to a machine that pitches over bumps. Two
things then go wrong with the obvious check, "how much of the picture is
limestone?":

* The view tilts. Over +/-15 degrees the same gravel bed fills anything from
  3% to 36% of a fixed image zone. So the ground is picked by DEPTH instead:
  the patch near_m..far_m ahead and half_width_m to each side. It is the same
  piece of ground wherever it lands in the picture (72-76% over that range).

* The view blurs. The segmentation model finds nothing at all once the picture
  smears by about 5 pixels, which at the D435i's usual 16 ms exposure is only
  30 deg/s of tilt. "Nothing found" in a blurred frame is not evidence, so the
  gyro decides whether a frame may say "no limestone".

That leaves three answers rather than two: limestone, not limestone, and
cannot tell. "Cannot tell" keeps the last decision, but only for blind_s:
long enough to cross a bump, short enough that the machine is still on ground
it had already checked. After that, not knowing is treated as not limestone.
"""

from collections import deque
from dataclasses import dataclass

import numpy as np

__all__ = ["LimestoneConfig", "GroundView", "LimestoneState", "LimestoneGate",
           "ground_patch", "ground_view"]


@dataclass(frozen=True)
class LimestoneConfig:
    # The patch, metres from the camera. Nearer than 0.7 m is the machine's own
    # bucket teeth. far_m - near_m also has to cover blind_s of driving.
    near_m: float = 0.70
    far_m: float = 1.50
    half_width_m: float = 0.35

    #: Stop below this share of limestone in the patch, resume above the other.
    #: The gap is hysteresis, as in proximity.py.
    stop_below: float = 0.50
    release_above: float = 0.65

    #: The patch must fill at least this share of the image to count as seen.
    min_visible: float = 0.01

    #: Camera rotation, rad/s, above which "no limestone" is not believed.
    #: 0.25 rad/s is ~2.5 px of blur at 16 ms.
    max_tilt_rate: float = 0.25

    #: The decision is the median of the views in the last window_s, and needs
    #: min_views of them, so no single frame can stop or release the machine.
    window_s: float = 1.0
    min_views: int = 3

    #: How long the last decision survives without being confirmed again. It
    #: covers the bump AND the min_views needed after it, so at 5 Hz a bump of
    #: up to ~1.9 s passes unnoticed. 2.5 s is at most 0.29 m at 30 rpm, and
    #: half a patch of limestone means it reached ~0.9 m: raise this, or the
    #: speed, only with that sum in mind.
    blind_s: float = 2.5

    def __post_init__(self):
        if not 0.0 < self.near_m < self.far_m:
            raise ValueError("need 0 < near_m < far_m")
        if not 0.0 < self.stop_below < self.release_above <= 1.0:
            raise ValueError("need 0 < stop_below < release_above <= 1, or the "
                             "interlock will chatter at the threshold")
        if self.min_views < 1 or self.window_s <= 0.0 or self.blind_s <= 0.0:
            raise ValueError("min_views, window_s and blind_s must be positive")
        if self.window_s > self.blind_s:
            # Views up to window_s old still decide, so this would let the
            # machine drive blind for longer than blind_s.
            raise ValueError("window_s must not exceed blind_s")


@dataclass(frozen=True)
class GroundView:
    share: float      # limestone share of the patch, NaN if the patch is empty
    visible: float    # share of the image the patch fills


@dataclass(frozen=True)
class LimestoneState:
    clear: bool       # may the machine drive forward?
    share: float      # the median the decision used, NaN if there was none
    reason: str


def ground_patch(depth_m, fx, cx, config):
    """Boolean image: which pixels lie in the patch ahead of the tracks.

    depth_m is aligned to the colour image, NaN (or 0) where nothing returned.
    Comparisons with NaN are False, so dropouts fall out by themselves.
    """
    u = np.arange(depth_m.shape[1], dtype=np.float32)
    with np.errstate(invalid="ignore"):
        x = (u - cx) * depth_m / fx
        return ((depth_m >= config.near_m) & (depth_m <= config.far_m)
                & (np.abs(x) <= config.half_width_m))


def ground_view(limestone, patch):
    """Limestone mask + patch, both image-sized booleans -> GroundView."""
    n = int(np.count_nonzero(patch))
    share = np.count_nonzero(limestone & patch) / n if n else float("nan")
    return GroundView(float(share), n / patch.size)


class LimestoneGate:
    """Turns a stream of views into one steady permitted / blocked decision."""

    def __init__(self, config=None):
        self.config = config or LimestoneConfig()
        # Start blocked: no evidence yet that the machine is on limestone.
        self.clear = False
        self._views = deque()          # (time, share) of the views that count
        self._confirmed_at = None      # time of the newest view behind a decision

    def _why_unusable(self, view, tilt_rate):
        """None if this view is evidence, otherwise why it is not."""
        if view is None:
            return "no new camera frame"
        if not np.isfinite(view.share) or view.visible < self.config.min_visible:
            return "the ground ahead is not in view"
        # Blur hides limestone and never invents it, so only a "no" is doubted.
        if view.share < self.config.stop_below and tilt_rate > self.config.max_tilt_rate:
            return f"the camera is moving too fast ({np.degrees(tilt_rate):.0f} deg/s)"
        return None

    def update(self, now, view=None, tilt_rate=0.0):
        """Feed one view (or None if there was no new frame); get the decision.

        now is any steadily increasing clock, in seconds. Call it on a timer,
        not per frame: a camera that stops sending has to count as blind.
        """
        cfg = self.config
        unusable = self._why_unusable(view, tilt_rate)
        if unusable is None:
            self._views.append((now, view.share))
        while self._views and now - self._views[0][0] > cfg.window_s:
            self._views.popleft()

        if len(self._views) >= cfg.min_views:
            share = float(np.median([s for _, s in self._views]))
            limit = cfg.stop_below if self.clear else cfg.release_above
            self.clear = share >= limit
            self._confirmed_at = self._views[-1][0]
            word = "limestone ahead" if self.clear else "NOT enough limestone ahead"
            reason = f"{word}: {share:.0%} of the ground (limit {limit:.0%})"
        else:
            share = float("nan")
            why = unusable or "too few good views yet"
            if self._confirmed_at is None:
                self.clear = False
                reason = f"waiting for a first good view: {why}"
            else:
                blind = now - self._confirmed_at
                if blind > cfg.blind_s:
                    self.clear = False
                reason = f"cannot tell for {blind:.1f} s: {why}"
        return LimestoneState(self.clear, share, reason)
