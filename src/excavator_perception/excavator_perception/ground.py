"""Finding the floor in a point cloud. No ROS, no camera."""

import math

import numpy as np

__all__ = ["fit_floor"]

#: A point this close to the plane belongs to it.
INLIER_M = 0.03


def fit_floor(points, iterations=400, inlier_m=INLIER_M, max_slope_deg=32.0, seed=0):
    """Dominant near-horizontal plane -> (z0, dz/dx, dz/dy, inlier fraction).

    RANSAC rather than a plain least-squares fit, so the bucket, the pile
    and the walls do not drag the plane off the ground. Raises ValueError if
    no horizontal plane is found.
    """
    pts = np.asarray(points, dtype=float)
    if len(pts) < 3:
        raise ValueError("not enough points to fit a floor")
    rng = np.random.default_rng(seed)
    min_up = math.cos(math.radians(max_slope_deg))
    best = None
    for _ in range(iterations):
        a, b, c = pts[rng.choice(len(pts), 3, replace=False)]
        normal = np.cross(b - a, c - a)
        norm = np.linalg.norm(normal)
        if norm < 1e-9:
            continue
        normal /= norm
        if abs(normal[2]) < min_up:          # walls and pile faces, not floor
            continue
        inliers = np.abs((pts - a) @ normal) < inlier_m
        if best is None or inliers.sum() > best.sum():
            best = inliers
    if best is None or best.sum() < 3:
        raise ValueError("no near-horizontal plane in view")
    floor = pts[best]
    design = np.c_[floor[:, 0], floor[:, 1], np.ones(len(floor))]
    (gx, gy, z0), *_ = np.linalg.lstsq(design, floor[:, 2], rcond=None)
    return float(z0), float(gx), float(gy), float(best.mean())
