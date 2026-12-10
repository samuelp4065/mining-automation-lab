#!/usr/bin/env python3
"""Check the camera mount against the floor: is the ground at z = 0 in base_footprint?

nav2 marks obstacles by height above base_footprint (min_obstacle_height 0.40
in nav2_params.yaml), so every number in the URDF's camera chain decides
whether the floor is floor. Get the camera height wrong by 35 cm and the
gravel ahead reads as a 35 cm-high field of obstacles: no path can be planned
and the robot looks like it is standing inside a wall. This checks that
chain end to end, with the camera's own depth data:

    python3 tools/navigation/check_floor.py      # needs the camera + description running

It fits the dominant near-horizontal plane in the point cloud, transformed
into base_footprint, and reports where it sits. Park on the floor you will
drive on, with open, level-ish ground 0.5-3.5 m in front of the camera.
"""

import math
import sys

import numpy as np

#: Points closer than this are the machine's own bucket and stick.
MIN_RANGE_M = 0.5
MAX_RANGE_M = 3.5
INLIER_M = 0.03
#: |floor height| beyond this is worth fixing: it eats into the 0.10 m band
#: nav2 treats as ground and loose material.
TOLERANCE_M = 0.05


def fit_floor(points, iterations=400, inlier_m=INLIER_M, seed=0):
    """Dominant near-horizontal plane -> (z0, dz/dx, dz/dy, inlier fraction).

    RANSAC rather than a plain least-squares fit, so the bucket, the pile
    and the walls do not drag the plane off the ground. Raises ValueError if
    no horizontal plane is found.
    """
    pts = np.asarray(points, dtype=float)
    if len(pts) < 3:
        raise ValueError("not enough points to fit a floor")
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(iterations):
        a, b, c = pts[rng.choice(len(pts), 3, replace=False)]
        normal = np.cross(b - a, c - a)
        norm = np.linalg.norm(normal)
        if norm < 1e-9:
            continue
        normal /= norm
        if abs(normal[2]) < 0.85:          # walls and pile faces, not floor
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


def verdict(z0, gx, gy, tolerance=TOLERANCE_M):
    """Human summary of a floor fit, and whether it passes."""
    lines = [
        f"floor under the robot: z = {z0:+.3f} m   (should be 0)",
        f"floor slope: {math.degrees(math.atan(gx)):+.1f} deg forward, "
        f"{math.degrees(math.atan(gy)):+.1f} deg left",
    ]
    ok = abs(z0) <= tolerance
    if not ok:
        lines.append(
            f"FAIL: the URDF puts the camera {z0:+.3f} m {'too high' if z0 > 0 else 'too low'}. "
            f"Lower cam_z by {z0:+.3f} m in excavator.urdf.xacro (or fix whichever "
            "chassis/cab height is wrong), rebuild, and re-run this.")
    if abs(math.degrees(math.atan(gx))) > 2.0:
        lines.append("WARN: floor tilts forward/back by >2 deg -- check cam_pitch "
                     "(or park on flatter ground).")
    return ok, lines


def main():
    import time

    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from rclpy.time import Time
    from sensor_msgs.msg import PointCloud2
    from sensor_msgs_py import point_cloud2
    from tf2_ros import Buffer, TransformListener

    rclpy.init()
    node = rclpy.create_node("check_floor")
    buf = Buffer()
    TransformListener(buf, node)
    clouds = []
    node.create_subscription(PointCloud2, "/camera/camera/depth/color/points",
                             clouds.append, qos_profile_sensor_data)
    try:
        end = time.monotonic() + 15.0
        while time.monotonic() < end and not (
                clouds and buf.can_transform("base_footprint", clouds[-1].header.frame_id, Time())):
            rclpy.spin_once(node, timeout_sec=0.1)
        if not clouds:
            print("error: no point cloud on /camera/camera/depth/color/points "
                  "(sensors.launch.py enables it)", file=sys.stderr)
            return 1
        cloud = clouds[-1]
        tf = buf.lookup_transform("base_footprint", cloud.header.frame_id, Time())
    except Exception as exc:                    # TF errors: say which link is missing
        print(f"error: {exc}", file=sys.stderr)
        return 1
    finally:
        node.destroy_node()
        rclpy.try_shutdown()

    pts = point_cloud2.read_points_numpy(cloud, field_names=("x", "y", "z"), skip_nans=True)
    pts = np.asarray(pts, dtype=float)
    rng = np.linalg.norm(pts, axis=1)
    pts = pts[(rng > MIN_RANGE_M) & (rng < MAX_RANGE_M)]
    q, t = tf.transform.rotation, tf.transform.translation
    x, y, z, w = q.x, q.y, q.z, q.w
    rot = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])
    base = pts @ rot.T + [t.x, t.y, t.z]

    try:
        z0, gx, gy, frac = fit_floor(base)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    ok, lines = verdict(z0, gx, gy)
    print(f"camera at z = {t.z:.3f} m in base_footprint (URDF); "
          f"{len(base)} points at {MIN_RANGE_M}-{MAX_RANGE_M} m, {frac:.0%} on the floor")
    print("\n".join(lines))
    if ok:
        print(f"OK: the camera's real height above the floor is about {t.z - z0:.2f} m.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
