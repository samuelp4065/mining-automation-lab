"""Tests for ArUco map localisation, on synthetic camera views.

Each test places the machine at a known pose, projects the mapped markers
through a camera mounted like the real one, and checks the solver gets the
pose back. The rendered-image test also runs the real detector, which is what
pins down the corner order and the marker-axis convention: get either wrong
and every pose comes out mirrored or rotated by 90 degrees.
"""

import math

import cv2
import numpy as np
import pytest

from excavator_perception.aruco_map import (
    AcceptConfig, MarkerDetector, MarkerMap, bearings_to_markers, covariance_2d,
    invert, reject_reason, render_marker, sigmas, solve_pose,
)

K = np.array([[615.0, 0.0, 320.0], [0.0, 615.0, 240.0], [0.0, 0.0, 1.0]])
DIST = np.zeros(5)
W, H = 640, 480


def T_base_cam(height=0.56, forward=0.20, pitch_down_deg=5.0):
    """Optical frame (z forward, x right, y down) on a mast, pitched down."""
    p = math.radians(pitch_down_deg)
    R_pitch = np.array([[math.cos(p), 0, math.sin(p)], [0, 1, 0], [-math.sin(p), 0, math.cos(p)]])
    R_opt = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], dtype=float)
    T = np.eye(4)
    T[:3, :3] = R_pitch @ R_opt
    T[:3, 3] = [forward, 0.0, height]
    return T


def T_map_base(x, y, yaw):
    T = np.eye(4)
    c, s = math.cos(yaw), math.sin(yaw)
    T[:2, :2] = [[c, -s], [s, c]]
    T[:2, 3] = [x, y]
    return T


# A 6 m x 4 m pit, markers on the far wall and the side walls, facing inward.
PIT = MarkerMap.from_dict({
    "dictionary": "DICT_5X5_50",
    "marker_size": 0.15,
    "markers": [
        {"id": 0, "xyz": [6.0, 0.0, 0.5], "yaw_deg": 180},
        {"id": 1, "xyz": [6.0, 1.5, 0.5], "yaw_deg": 180},
        {"id": 2, "xyz": [6.0, -1.5, 0.5], "yaw_deg": 180},
        {"id": 3, "xyz": [3.0, 2.0, 0.5], "yaw_deg": -90},
        {"id": 4, "xyz": [3.0, -2.0, 0.5], "yaw_deg": 90},
    ],
})


def facing(marker, dist_m, angle_deg, cam_forward=0.20):
    """base_footprint pose that puts the camera dist_m from the marker,
    angle_deg off its normal, looking straight at it."""
    a = marker.yaw + math.radians(angle_deg)
    cx, cy = marker.xyz[0] + dist_m * math.cos(a), marker.xyz[1] + dist_m * math.sin(a)
    yaw = math.atan2(marker.xyz[1] - cy, marker.xyz[0] - cx)
    return cx - cam_forward * math.cos(yaw), cy - cam_forward * math.sin(yaw), yaw


# Marker 4 from 1 m, 45 deg off head-on: a single-marker view the gate trusts.
GOOD_SINGLE = facing(PIT.markers[4], 1.0, 45)


def project(marker_map, T_map_cam, noise_px=0.0, rng=None):
    T_cam_map = invert(T_map_cam)
    r, _ = cv2.Rodrigues(T_cam_map[:3, :3])
    out = {}
    for m in marker_map.markers.values():
        pts_cam = m.corners_map() @ T_cam_map[:3, :3].T + T_cam_map[:3, 3]
        if np.any(pts_cam[:, 2] <= 0.1):
            continue        # behind the camera
        px, _ = cv2.projectPoints(m.corners_map(), r, T_cam_map[:3, 3], K, DIST)
        px = px.reshape(4, 2)
        if np.any(px < 0) or np.any(px[:, 0] >= W) or np.any(px[:, 1] >= H):
            continue        # out of frame
        # Facing away from the camera: printed side not visible.
        normal = m.transform()[:3, 2]
        if normal @ (T_map_cam[:3, 3] - np.array(m.xyz)) <= 0:
            continue
        if noise_px:
            px = px + rng.normal(0, noise_px, px.shape)
        out[m.id] = px
    return out


def check(est, x, y, yaw, tol_xy=0.01, tol_yaw=math.radians(0.5)):
    assert est is not None
    assert est.x == pytest.approx(x, abs=tol_xy)
    assert est.y == pytest.approx(y, abs=tol_xy)
    assert math.remainder(est.yaw - yaw, math.tau) == pytest.approx(0.0, abs=tol_yaw)


def test_map_corners_follow_facing_direction():
    m = PIT.markers[0]                  # on the +x wall, facing -x
    c = m.corners_map()
    assert np.allclose(c[:, 0], 6.0)    # flat on the wall
    # Seen from inside the pit (looking +x), TL is up and to the viewer's left (+y).
    assert c[0, 1] > 0 and c[0, 2] > 0.5
    assert c[1, 1] < 0 and c[1, 2] > 0.5


def test_multi_marker_exact():
    cam = T_base_cam()
    pose = (1.0, 0.3, math.radians(10))
    det = project(PIT, T_map_base(*pose) @ cam)
    assert len(det) >= 2
    est = solve_pose(det, PIT, K, DIST, invert(cam))
    check(est, *pose, tol_xy=1e-4, tol_yaw=1e-4)
    assert est.reprojection_px < 1e-3
    assert est.ground_error_m < 1e-4


def test_single_marker_exact():
    cam = T_base_cam()
    pose = GOOD_SINGLE
    det = project(PIT, T_map_base(*pose) @ cam)
    assert list(det) == [4]
    est = solve_pose(det, PIT, K, DIST, invert(cam))
    check(est, *pose, tol_xy=1e-4, tol_yaw=1e-4)


def test_planar_refinement_beats_6dof():
    """Holding base_footprint on the floor roughly halves the error with
    several markers. If that stops paying off, this test says so."""
    cam = T_base_cam()
    rng = np.random.default_rng(2)
    pose = (2.0, 0.0, 0.0)          # markers 0, 1, 2 at ~4 m
    err_planar, err_6dof = [], []
    for _ in range(100):
        det = project(PIT, T_map_base(*pose) @ cam, noise_px=0.5, rng=rng)
        p = solve_pose(det, PIT, K, DIST, invert(cam))
        f = solve_pose(det, PIT, K, DIST, invert(cam), planar=False)
        err_planar.append(math.hypot(p.x - pose[0], p.y - pose[1]))
        err_6dof.append(math.hypot(f.x - pose[0], f.y - pose[1]))
    assert np.mean(err_planar) < 0.7 * np.mean(err_6dof)


def test_predicted_sigma_matches_spread():
    """For a well-conditioned view the Jacobian covariance is honest."""
    cam = T_base_cam()
    cfg = AcceptConfig()
    rng = np.random.default_rng(3)
    pose = (2.0, 0.0, 0.0)
    errs, predicted = [], []
    for _ in range(300):
        det = project(PIT, T_map_base(*pose) @ cam, noise_px=cfg.corner_sigma_px, rng=rng)
        est = solve_pose(det, PIT, K, DIST, invert(cam))
        errs.append([est.x - pose[0], est.y - pose[1]])
        predicted.append(sigmas(est, cfg)[0])
    empirical = math.sqrt(max(np.linalg.eigvalsh(np.cov(np.array(errs).T))))
    assert np.median(predicted) == pytest.approx(empirical, rel=0.3)


def test_single_marker_gate_matches_simulation():
    """Head-on or small single markers are rejected; close oblique ones kept.

    Measured with 0.5 px corner noise on a 15 cm marker: head-on at 1.5 m
    the error p95 is ~0.3 m; at 2.5 m mirror flips reach metres even at 60
    deg. At 1 m and 45 deg it is ~2 cm.
    """
    cam = T_base_cam()
    cfg = AcceptConfig()
    one = MarkerMap.from_dict({"marker_size": 0.15,
                               "markers": [{"id": 0, "xyz": [6.0, 0.0, 0.5], "yaw_deg": 180}]})

    def view(dist_m, angle_deg):
        pose = facing(one.markers[0], dist_m, angle_deg)
        est = solve_pose(project(one, T_map_base(*pose) @ cam), one, K, DIST, invert(cam))
        return reject_reason(est, cfg)

    assert "head-on" in view(1.0, 5)
    assert "px across" in view(2.5, 45)
    assert view(1.0, 45) is None


def test_accepted_fixes_have_no_outliers():
    """Random poses all over the pit, noisy corners: whatever passes the gate
    must be good. This is the property a downstream filter relies on."""
    cam = T_base_cam()
    cfg = AcceptConfig()
    rng = np.random.default_rng(7)
    errors = []
    for _ in range(600):
        pose = (rng.uniform(0.5, 5.5), rng.uniform(-1.6, 1.6), rng.uniform(-math.pi, math.pi))
        det = project(PIT, T_map_base(*pose) @ cam, noise_px=0.5, rng=rng)
        est = solve_pose(det, PIT, K, DIST, invert(cam)) if det else None
        if est is not None and reject_reason(est, cfg) is None:
            errors.append((math.hypot(est.x - pose[0], est.y - pose[1]),
                           abs(math.remainder(est.yaw - pose[2], math.tau))))
    errors = np.array(errors)
    assert len(errors) > 30
    assert errors[:, 0].max() < 0.15
    assert errors[:, 1].max() < math.radians(3)


def test_head_on_marker_does_not_return_nan():
    """OpenCV 4.5.4's IPPE_SQUARE returns NaN for an exactly frontal marker."""
    cam = T_base_cam(pitch_down_deg=0.0, height=0.5)
    det = project(PIT, T_map_base(4.0, 0.0, 0.0) @ cam)
    est = solve_pose({0: det[0]}, PIT, K, DIST, invert(cam))
    check(est, 4.0, 0.0, 0.0, tol_xy=1e-3, tol_yaw=1e-3)


def test_unmapped_ids_ignored():
    cam = T_base_cam()
    det = project(PIT, T_map_base(1.0, 0.0, 0.0) @ cam)
    det[42] = np.array([[1, 1], [2, 1], [2, 2], [1, 2]], dtype=float)
    est = solve_pose(det, PIT, K, DIST, invert(cam))
    assert 42 not in est.marker_ids
    assert solve_pose({42: det[42]}, PIT, K, DIST, invert(cam)) is None


def test_wrong_marker_height_rejected():
    """A marker surveyed 0.5 m too high: no floor-constrained pose fits."""
    cam = T_base_cam()
    pose = GOOD_SINGLE
    det = project(PIT, T_map_base(*pose) @ cam)
    wrong = MarkerMap.from_dict({"marker_size": 0.15,
                                 "markers": [{"id": 4, "xyz": [3.0, -2.0, 1.0], "yaw_deg": 90}]})
    est = solve_pose(det, wrong, K, DIST, invert(cam))
    assert est is None or reject_reason(est, AcceptConfig()) is not None
    good = solve_pose(det, PIT, K, DIST, invert(cam))
    assert reject_reason(good, AcceptConfig()) is None


def test_covariance_shrinks_with_more_markers_and_less_range():
    cam = T_base_cam()
    cfg = AcceptConfig()

    def sigma(pose, only=None):
        det = project(PIT, T_map_base(*pose) @ cam)
        if only is not None:
            det = {only: det[only]}
        est = solve_pose(det, PIT, K, DIST, invert(cam))
        return sigmas(est, cfg)[0], covariance_2d(est, cfg)

    three, cov = sigma((2.0, 0.0, 0.0))
    one_of_three, _ = sigma((2.0, 0.0, 0.0), only=0)
    near, _ = sigma(facing(PIT.markers[4], 1.0, 45))
    far, _ = sigma(facing(PIT.markers[4], 1.8, 45))
    assert three < one_of_three
    assert near < far
    assert cov.shape == (3, 3) and np.allclose(cov, cov.T)


def test_bearings_to_markers():
    rows = bearings_to_markers(3.0, 0.0, 0.0, PIT)
    by_id = {i: (d, b) for i, d, b in rows}
    assert by_id[0] == pytest.approx((3.0, 0.0))
    assert by_id[3] == pytest.approx((2.0, math.pi / 2))     # left
    assert by_id[4] == pytest.approx((2.0, -math.pi / 2))    # right
    assert rows[0][1] <= rows[-1][1]                         # nearest first


def test_map_validation():
    with pytest.raises(ValueError, match="twice"):
        MarkerMap.from_dict({"marker_size": 0.1, "markers": [
            {"id": 1, "xyz": [0, 0, 0]}, {"id": 1, "xyz": [1, 0, 0]}]})
    with pytest.raises(ValueError, match="size"):
        MarkerMap.from_dict({"markers": [{"id": 1, "xyz": [0, 0, 0]}]})
    with pytest.raises(ValueError, match="no markers"):
        MarkerMap.from_dict({"marker_size": 0.1, "markers": []})


def render(det_true):
    """Draw the markers at the given pixel corners into a grey image."""
    image = np.full((H, W), 255, np.uint8)
    side, margin = 200, 40
    for mid, px in det_true.items():
        tile = np.full((side + 2 * margin,) * 2, 255, np.uint8)
        tile[margin:margin + side, margin:margin + side] = render_marker("DICT_5X5_50", mid, side)
        # Pixel-centre convention: the square's edge lies half a pixel before
        # the first black pixel. Without the -0.5 every corner is biased.
        src = np.float32([[margin, margin], [margin + side, margin],
                          [margin + side, margin + side], [margin, margin + side]]) - 0.5
        Hm = cv2.getPerspectiveTransform(src, np.float32(px) - 0.5)
        warped = cv2.warpPerspective(tile, Hm, (W, H), flags=cv2.INTER_AREA, borderValue=255)
        mask = cv2.warpPerspective(np.full_like(tile, 255), Hm, (W, H)) > 0
        image[mask] = warped[mask]
    return cv2.GaussianBlur(image, (0, 0), 0.8)     # real lenses are never this sharp


@pytest.mark.parametrize("pose, ids, tol_xy, tol_yaw_deg", [
    # One marker, close and oblique: the kind of single-marker view the gate keeps.
    (GOOD_SINGLE, {4}, 0.05, 2.0),
    # Three markers spread across the image: much tighter despite 4 m range.
    ((2.0, 0.0, 0.0), {0, 1, 2}, 0.04, 1.0),
])
def test_rendered_image_end_to_end(pose, ids, tol_xy, tol_yaw_deg):
    """Draw real markers into an image, detect them, localise from them."""
    cam = T_base_cam()
    det_true = project(PIT, T_map_base(*pose) @ cam)
    assert set(det_true) == ids

    det = MarkerDetector("DICT_5X5_50").detect(render(det_true))
    assert set(det) == ids
    est = solve_pose(det, PIT, K, DIST, invert(cam))
    check(est, *pose, tol_xy=tol_xy, tol_yaw=math.radians(tol_yaw_deg))
    assert reject_reason(est, AcceptConfig()) is None
