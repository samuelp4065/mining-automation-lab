"""Tests for the parked swing-sweep occupancy grid.

A synthetic rectangular room is "scanned" the way /scan sees it during a
sweep: fixed beam bearings in base_footprint, with only the beams inside the
swung camera's field of view returning. The grid must put the walls where they
are, the inside free and the outside unknown, and never clear on a beam that
did not return.
"""

import math

import numpy as np
import pytest

from excavator_perception.sweep_map import SweepConfig, SweepGrid, stop_ranges, sweep_stops

ANGLE_MIN = -math.pi
INC = math.radians(0.5)
N_BEAMS = int(round(2 * math.pi / INC)) + 1
FOV_DEG = 69.0                      # the D435i colour camera, which the cloud is cut to
ROOM = (-3.0, 4.0, -2.5, 3.0)       # xmin, xmax, ymin, ymax; the machine at the origin


def room_range(a, room=ROOM):
    xmin, xmax, ymin, ymax = room
    c, s = math.cos(a), math.sin(a)
    ts = []
    if c > 1e-9:
        ts.append(xmax / c)
    if c < -1e-9:
        ts.append(xmin / c)
    if s > 1e-9:
        ts.append(ymax / s)
    if s < -1e-9:
        ts.append(ymin / s)
    return min(ts)


def scan(swing_deg, noise=0.0, rng=None):
    out = np.full(N_BEAMS, np.inf)
    for i in range(N_BEAMS):
        a = ANGLE_MIN + i * INC
        if abs(math.degrees(math.remainder(a - math.radians(swing_deg), math.tau))) <= FOV_DEG / 2:
            out[i] = room_range(a) + (rng.normal(0, noise) if noise else 0.0)
    return out


def sweep(grid, stops, frames=5, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    for deg in stops:
        grid.add_stop([scan(deg, noise, rng) for _ in range(frames)], ANGLE_MIN, INC)
    return grid.occupancy()


def cell_xy(grid, idx):
    res = grid.cfg.resolution
    row, col = np.divmod(idx, grid.width)
    return grid.origin[0] + (col + 0.5) * res, grid.origin[1] + (row + 0.5) * res


def distance_to_walls(x, y, room=ROOM):
    """Distance from points to the room's boundary (inside or out)."""
    xmin, xmax, ymin, ymax = room
    dx = np.maximum(np.maximum(xmin - x, x - xmax), 0.0)
    dy = np.maximum(np.maximum(ymin - y, y - ymax), 0.0)
    outside = np.hypot(dx, dy)
    inside = np.minimum.reduce([x - xmin, xmax - x, y - ymin, ymax - y])
    return np.where((dx > 0) | (dy > 0), outside, inside)


# --------------------------------------------------------------------------

def test_stop_ranges_takes_the_median_of_the_frames_that_returned():
    frames = [[1.0, np.inf, 2.0], [1.2, np.inf, np.nan], [1.1, 5.0, 2.2], [9.0, np.inf, 2.1]]
    r = stop_ranges(frames, min_return_fraction=0.5)
    assert r[0] == pytest.approx(1.15)      # median of four, one wild
    assert np.isnan(r[1])                   # one return in four: not a beam
    assert r[2] == pytest.approx(2.1)


def test_a_beam_with_no_return_clears_nothing():
    g = SweepGrid()
    traced = g.add_stop([np.full(N_BEAMS, np.inf)] * 3, ANGLE_MIN, INC)
    assert traced == 0
    assert g.counts() == (0, 0, g.width * g.height)


def test_one_stop_alone_decides_only_where_its_rays_overlap():
    """A single ray is one stop's word: a far cell needs a second stop to agree."""
    g = SweepGrid()
    one = np.full(N_BEAMS, np.inf)
    beam = int(round((math.pi / 2 - ANGLE_MIN) / INC))
    one[beam] = 2.0
    g.add_stop([one] * 3, ANGLE_MIN, INC)
    assert g.counts()[1] == 0               # the hit is not yet a wall
    g.add_stop([one] * 3, ANGLE_MIN, INC)
    occ = g.occupancy()
    hit = int(g.index(0.0, 2.0))
    assert occ[hit] == 100
    assert occ[int(g.index(0.0, 1.0))] == 0
    assert occ[int(g.index(0.0, 2.5))] == -1   # behind the wall: never seen


def test_the_map_is_centred_on_the_parked_spot_and_not_mirrored(tmp_path):
    """A wall to the left (+y) must be in the top half of the saved image."""
    g = SweepGrid()
    one = np.full(N_BEAMS, np.inf)
    one[int(round((math.pi / 2 - ANGLE_MIN) / INC))] = 2.0
    g.add_stop([one], ANGLE_MIN, INC)
    g.add_stop([one], ANGLE_MIN, INC)
    pgm, yaml_path = g.write(tmp_path / "map")

    text = yaml_path.read_text()
    assert f"origin: [{-g.cfg.half_size_m}, {-g.cfg.half_size_m}, 0.0]" in text
    data = pgm.read_bytes()
    header_end = data.index(b"255\n") + 4
    img = np.frombuffer(data[header_end:], dtype=np.uint8).reshape(g.height, g.width)
    rows, cols = np.nonzero(img == 0)
    assert len(rows) == 1
    assert rows[0] < g.height / 2 - 1                       # above the centre: +y is up
    assert cols[0] == g.width // 2                          # straight left of the machine


def test_a_full_sweep_maps_the_room():
    g = SweepGrid()
    occ = sweep(g, sweep_stops(90, -210, 20))
    idx = np.arange(occ.size)
    x, y = cell_xy(g, idx)
    d = distance_to_walls(x, y)
    xmin, xmax, ymin, ymax = ROOM
    inside = (x > xmin) & (x < xmax) & (y > ymin) & (y < ymax)

    walls = occ == 100
    assert walls.sum() > 100
    assert np.all(d[walls] <= 0.075), "an occupied cell more than 1.5 cells off a wall"

    # Every 5 cm of wall has an occupied cell within one cell of it.
    pts = []
    for t in np.arange(0.0, 1.0, 0.005):
        pts += [(xmin + t * (xmax - xmin), ymin), (xmin + t * (xmax - xmin), ymax),
                (xmin, ymin + t * (ymax - ymin)), (xmax, ymin + t * (ymax - ymin))]
    grid = occ.reshape(g.height, g.width)
    covered = 0
    for px, py in pts:
        i = int(g.index(px, py))
        r, c = divmod(i, g.width)
        covered += bool(np.any(grid[max(r - 1, 0):r + 2, max(c - 1, 0):c + 2] == 100))
    assert covered / len(pts) > 0.95

    deep_inside = inside & (d > 0.15)
    assert np.mean(occ[deep_inside] == 0) > 0.99
    assert np.all(occ[~inside & (d > 0.15)] == -1), "the far side of a wall was cleared"


def test_noisy_frames_still_give_thin_walls():
    g = SweepGrid()
    occ = sweep(g, sweep_stops(90, -210, 20), frames=30, noise=0.08, seed=3)
    x, y = cell_xy(g, np.arange(occ.size))
    walls = occ == 100
    assert np.percentile(distance_to_walls(x, y)[walls], 95) <= 0.10


def test_a_swing_that_does_not_go_round_leaves_the_back_unknown():
    g = SweepGrid()
    occ = sweep(g, sweep_stops(30, -30, 20))
    behind = int(g.index(-2.0, 0.0))        # inside the room, behind the machine
    ahead = int(g.index(2.0, 0.0))
    assert occ[ahead] == 0
    assert occ[behind] == -1


@pytest.mark.parametrize("start,end,step,expected", [
    (90, -210, 20, 16),
    (0, 60, 25, 4),         # 3 steps of 20, never one of 25 and a stub
    (10, 10, 20, 1),
])
def test_sweep_stops(start, end, step, expected):
    stops = sweep_stops(start, end, step)
    assert len(stops) == expected
    assert stops[0] == start and stops[-1] == pytest.approx(end)
    assert all(abs(b - a) <= step + 1e-9 for a, b in zip(stops, stops[1:]))


def test_sweep_stops_rejects_a_zero_step():
    with pytest.raises(ValueError):
        sweep_stops(0, 90, 0)


def test_config_resolution_sets_the_grid():
    g = SweepGrid(SweepConfig(resolution=0.1, half_size_m=5.0))
    assert (g.width, g.height) == (100, 100)
    assert g.origin == (-5.0, -5.0)
