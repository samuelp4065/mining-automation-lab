"""A height map of the limestone in front of the machine. No ROS, no camera.

A top-down grid, like the navigation map, but every cell holds how high the
ground is above the bed around it. That is what digging needs to know: where
the pile is, how tall, and how much is in it.

Coordinates are level (tilt.py) with the camera at (0, 0): x forward, y left,
metres. The grid is indexed [x, y].

What one view cannot know: the camera sits 0.19 m up and sees only the near
side of a pile. Cells it did not see are NaN, never guessed, so a volume from
one view is what is visible. For a cone that is 40-55% of it (rendered at
this camera's height, 12-35 cm piles at 0.9-1.8 m).
"""

from dataclasses import dataclass

import cv2
import numpy as np

from excavator_perception.ground import fit_floor

__all__ = ["HeightMap", "Pile", "build", "find_piles"]


@dataclass(frozen=True)
class HeightMap:
    height: np.ndarray       # metres above the bed, NaN where nothing was seen
    limestone: np.ndarray    # bool: the cell is mostly limestone
    resolution: float        # metres per cell
    x0: float                # near edge of the grid, metres ahead
    y0: float                # right edge of the grid, metres left (so negative)
    bed: tuple               # (z0, dz/dx, dz/dy) of the bed in level coordinates
    bed_fraction: float      # share of limestone cells lying on that bed


@dataclass(frozen=True)
class Pile:
    volume: float            # cubic metres above the bed, visible part only
    area: float              # square metres
    peak: float              # metres above the bed
    x: float                 # centre, metres ahead
    y: float                 # centre, metres left
    cells: np.ndarray        # bool image of the cells it covers


def _cell_medians(index, z, n_cells, min_points):
    """Median z per cell, NaN below min_points. Median: one stray pixel is no hill."""
    order = np.lexsort((z, index))
    index, z = index[order], z[order]
    cells, start, count = np.unique(index, return_index=True, return_counts=True)
    out = np.full(n_cells, np.nan)
    keep = count >= min_points
    cells, start, count = cells[keep], start[keep], count[keep]
    out[cells] = (z[start + (count - 1) // 2] + z[start + count // 2]) / 2
    return out


def _bridge(height, max_cells, max_step):
    """Fill short gaps along the viewing direction, in place.

    Near the ground the camera's rows land further apart than one cell from
    about 1.3 m on, so flat ground comes out striped. A gap is bridged only if
    it is short and both ends are at nearly the same height: a gap behind a
    lump is a shadow, and a shadow must stay unknown.
    """
    for column in height.T:
        known = np.flatnonzero(np.isfinite(column))
        for a, b in zip(known, known[1:]):
            if 1 < b - a <= max_cells + 1 and abs(column[b] - column[a]) <= max_step:
                column[a + 1:b] = np.interp(np.arange(a + 1, b), (a, b), column[[a, b]])


def build(points, limestone, resolution=0.03, x_range=(0.35, 2.5), half_width=1.25,
          min_points=3, bridge_m=0.12, max_step_m=0.04):
    """Level points (N, 3) and which of them are limestone (N,) -> HeightMap.

    Points that are not limestone (the arm, a kerb, the floor) still mark their
    cells as seen, but never decide the bed and never count as a pile.
    Raises ValueError if there is no limestone bed to measure from.
    """
    points, limestone = np.asarray(points, float), np.asarray(limestone, bool)
    nx = int(round((x_range[1] - x_range[0]) / resolution))
    ny = int(round(2 * half_width / resolution))
    with np.errstate(invalid="ignore"):
        ix = np.floor((points[:, 0] - x_range[0]) / resolution)
        iy = np.floor((points[:, 1] + half_width) / resolution)
        ok = np.isfinite(points).all(axis=1) & (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    index = (ix[ok] * ny + iy[ok]).astype(int)
    z, rock = points[ok, 2], limestone[ok]

    n = nx * ny
    mostly = np.bincount(index, rock, n) > 0.5 * np.bincount(index, minlength=n)
    # In a limestone cell only the limestone speaks: the edge of the arm must not.
    of_rock = _cell_medians(index[rock], z[rock], n, min_points)
    of_all = _cell_medians(index, z, n, min_points)
    height = np.where(mostly, of_rock, of_all).reshape(nx, ny)
    mostly = mostly.reshape(nx, ny)

    rock_only = np.where(mostly, height, np.nan)
    _bridge(rock_only, int(round(bridge_m / resolution)), max_step_m)
    mostly = np.isfinite(rock_only)
    height = np.where(mostly, rock_only, height)

    x = x_range[0] + (np.arange(nx) + 0.5) * resolution
    y = -half_width + (np.arange(ny) + 0.5) * resolution
    gx, gy = np.meshgrid(x, y, indexing="ij")
    bed_points = np.c_[gx[mostly], gy[mostly], height[mostly]]
    if len(bed_points) < 100:
        raise ValueError("almost no limestone in view")
    # A cell is a cell whatever its distance, so near ground does not outvote
    # far ground. 10 degrees: the side of a pile must not pass for the bed.
    z0, sx, sy, fraction = fit_floor(bed_points, max_slope_deg=10.0)
    height = height - (z0 + sx * gx + sy * gy)
    return HeightMap(height, mostly, resolution, x_range[0], -half_width, (z0, sx, sy), fraction)


def find_piles(hm, min_height=0.05, skirt_height=0.02, min_area=0.008):
    """Limestone standing above the bed, biggest first -> [Pile].

    A pile is where the limestone passes min_height, plus the foot around it
    down to skirt_height; counting only the part above min_height would lose
    about a sixth of a 20 cm pile. Patches under min_area are bumps, or the
    odd pixel of the bucket the model took for limestone. It is small because
    only the near half shows: a 12 cm cone has 0.016 m^2 above 5 cm in view.
    """
    with np.errstate(invalid="ignore"):
        core = (hm.limestone & (hm.height > min_height)).astype(np.uint8)
        foot = hm.limestone & (hm.height > skirt_height)
    count, labels = cv2.connectedComponents(core, connectivity=8)
    reach = 2 * int(round(0.06 / hm.resolution)) + 1
    piles, taken = [], np.zeros(core.shape, bool)
    cell = hm.resolution ** 2
    sizes = np.bincount(labels.ravel(), minlength=count)
    for label in sorted(range(1, count), key=lambda k: -sizes[k]):
        own = labels == label
        if sizes[label] * cell < min_area:
            continue
        own |= cv2.dilate(own.astype(np.uint8), np.ones((reach, reach), np.uint8)).astype(bool) \
            & foot & ((labels == 0) | own)
        own &= ~taken
        taken |= own
        h = hm.height[own]
        i, j = np.nonzero(own)
        piles.append(Pile(
            volume=float(h.sum() * cell), area=float(own.sum() * cell), peak=float(h.max()),
            x=float(hm.x0 + (np.average(i, weights=h) + 0.5) * hm.resolution),
            y=float(hm.y0 + (np.average(j, weights=h) + 0.5) * hm.resolution), cells=own))
    return sorted(piles, key=lambda p: -p.volume)
