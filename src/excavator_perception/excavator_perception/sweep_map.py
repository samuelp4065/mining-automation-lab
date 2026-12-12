"""Occupancy grid from one parked spot, built by turning the camera instead of the machine.

No ROS imports: tools/mapping/sweep_map.py feeds it /scan, and the tests feed it
synthetic scans.

Why no SLAM
-----------
slam_toolbox works out where the machine is from the scans themselves. A parked
machine stays where it is, so the map frame *is* base_footprint at the parked
spot. Only the camera moves, and the swingdrive's encoder reports its angle to
TF. With every pose known, mapping is counting: each beam passes through free
cells and ends in an occupied one. There is no scan matching to go wrong and no
drift to accumulate.

/scan is cut in base_footprint, so every scan's beams already point the right
way, whatever the swing angle. The beams start at base_footprint's origin, not
at the camera ~0.2 m in front of it, the same simplification slam_toolbox makes.

One ray per beam per stop
-------------------------
Depth noise grows with range (~23 cm at 7-8 m). Every scan from one stop has
the same pose, so a stop's frames are reduced to one median range per beam
before any ray is traced. A beam counts only if it returned in at least half
the frames. Tracing every frame instead would give a stop a vote per frame, and
smear each wall by its range noise.

A beam with no return clears nothing. It might be open floor out to range_max,
a dark surface, or something outside the height band: unknown is the honest
answer.

Counting rule
-------------
Karto's rule, which slam_toolbox uses: a cell is decided once more than
`min_pass_through` rays have reached it (hits included), and is occupied if
more than `occupancy_threshold` of them ended in it. The threshold is
slam_toolbox's default (0.1), so a wall comes out the same here as in a map it
builds. min_pass_through is 1 instead of its 2, because each ray here is
already the median of a whole stop: two stops agreeing is enough.
"""

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class SweepConfig:
    resolution: float = 0.05            # slam_toolbox's, so the two maps look alike
    half_size_m: float = 8.5            # the grid spans +/- this around the parked spot
    min_return_fraction: float = 0.5    # of a stop's frames, for a beam to count
    min_pass_through: int = 1
    occupancy_threshold: float = 0.1


def stop_ranges(frames, min_return_fraction=0.5):
    """One range per beam for a stop: the median of the frames that returned.

    frames: sequence of equal-length range arrays (inf or nan = no return).
    Returns float64 array, nan where fewer than min_return_fraction of the
    frames returned.
    """
    a = np.asarray(frames, dtype=np.float64)
    if a.ndim != 2 or a.shape[0] == 0:
        raise ValueError("need at least one frame of ranges")
    finite = np.isfinite(a)
    count = finite.sum(axis=0)
    out = np.full(a.shape[1], np.nan)
    enough = (count >= max(1, math.ceil(min_return_fraction * a.shape[0])))
    if np.any(enough):
        masked = np.where(finite[:, enough], a[:, enough], np.nan)
        out[enough] = np.nanmedian(masked, axis=0)
    return out


class SweepGrid:
    """Hit and pass counts on a square grid centred on the parked base_footprint.

    Cells are row-major with row 0 at the bottom (smallest y), as in a ROS
    OccupancyGrid; map_files.write_map flips them into image order.
    """

    def __init__(self, cfg=None):
        self.cfg = cfg or SweepConfig()
        res = self.cfg.resolution
        self.width = self.height = int(math.ceil(2.0 * self.cfg.half_size_m / res))
        self.origin = (-self.width * res / 2.0, -self.height * res / 2.0)
        n = self.width * self.height
        self.hits = np.zeros(n, dtype=np.int32)
        self.passes = np.zeros(n, dtype=np.int32)      # rays through a cell, not ending there
        self.stops = 0

    def index(self, x, y):
        """Cell index of map points (arrays or scalars); -1 outside the grid."""
        res = self.cfg.resolution
        col = np.floor((np.asarray(x) - self.origin[0]) / res).astype(np.int64)
        row = np.floor((np.asarray(y) - self.origin[1]) / res).astype(np.int64)
        inside = (col >= 0) & (col < self.width) & (row >= 0) & (row < self.height)
        return np.where(inside, row * self.width + col, -1)

    def add_stop(self, frames, angle_min, angle_increment):
        """Trace one stop's scans (all from base_footprint). Returns the rays traced."""
        r = stop_ranges(frames, self.cfg.min_return_fraction)
        beams = np.flatnonzero(np.isfinite(r))
        self.stops += 1
        if beams.size == 0:
            return 0
        rng = r[beams]
        angle = angle_min + beams * angle_increment
        c, s = np.cos(angle), np.sin(angle)

        hit = self.index(rng * c, rng * s)
        ok = hit >= 0
        np.add.at(self.hits, hit[ok], 1)

        # Sample every ray at half a cell from the origin up to its end; a cell
        # counts once per ray, and never the ray's own hit cell.
        step = self.cfg.resolution / 2.0
        t = np.arange(int(math.ceil(rng.max() / step))) * step
        cells = self.index(t[None, :] * c[:, None], t[None, :] * s[:, None])
        valid = (t[None, :] < rng[:, None]) & (cells >= 0) & (cells != hit[:, None])
        n = self.width * self.height
        keys = np.unique((np.arange(beams.size)[:, None] * n + cells)[valid])
        np.add.at(self.passes, keys % n, 1)
        return int(beams.size)

    def occupancy(self):
        """int8 cells: -1 unknown, 0 free, 100 occupied (Karto's rule, see the module doc)."""
        total = self.hits + self.passes
        out = np.full(total.shape, -1, dtype=np.int8)
        decided = total > self.cfg.min_pass_through
        out[decided] = 0
        out[decided & (self.hits > self.cfg.occupancy_threshold * total)] = 100
        return out

    def counts(self):
        """(free, occupied, unknown) cells."""
        occ = self.occupancy()
        return int(np.sum(occ == 0)), int(np.sum(occ == 100)), int(np.sum(occ < 0))

    def write(self, base):
        """``base``.pgm and ``base``.yaml for map_server. Returns both paths."""
        from excavator_perception.map_files import write_map
        return write_map(base, self.width, self.height, self.cfg.resolution,
                         (self.origin[0], self.origin[1], 0.0, 1.0), self.occupancy().tolist())


def sweep_stops(start_deg, end_deg, max_step_deg):
    """Evenly spaced swing angles from start to end, no step larger than max_step_deg."""
    if max_step_deg <= 0:
        raise ValueError("the step must be positive")
    span = end_deg - start_deg
    n = math.ceil(abs(span) / max_step_deg - 1e-9)
    if n <= 0:
        return [float(start_deg)]
    return [start_deg + span * i / n for i in range(n + 1)]
