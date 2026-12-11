"""Localise the machine from ArUco markers at surveyed positions in the map.

No ROS imports, so it can be tested on synthetic images and reused from tools.

How it works
------------
Every marker in the map file has a known centre and facing direction, so the
map-frame position of each of its four corners is known. When the camera sees
markers, the detected pixel corners are matched to those map-frame corners and
one PnP solve gives the camera pose in the map. Composing that with the
camera's mounting transform (from TF, because the camera rides on the cab and
swings) gives the pose of base_footprint in the map.

All visible markers go into one solve rather than solving each marker and
averaging. Corners spread across the image constrain the pose far better than
four corners of one small square, and averaging rotations is not well defined.

Using the fact that the machine sits on the floor
-------------------------------------------------
A general PnP solve finds six numbers (x, y, z, roll, pitch, yaw). For one
small, distant marker, tilt and yaw trade off against sideways position:
with 0.3 px of corner noise, a 15 cm marker at 3 m gives two mirror-image
solutions that are both ~0.4 m wrong, on opposite sides of the truth.

But this machine is a tracked vehicle on a pit floor, and TF already knows
how high the camera is and how far it is pitched. Only x, y and yaw are
actually unknown. So the solve runs in two stages:

  1. Full 6-DOF PnP (both IPPE solutions for one marker), keeping the one
     closest to the floor. This is only an initial guess -- and a
     consistency check: if even the best 6-DOF solution floats off the
     floor, a marker height or size in the map, or the camera mount in the
     URDF, is wrong.
  2. A 3-DOF refinement of (x, y, yaw) minimising corner reprojection
     error, with base_footprint pinned to z = 0, roll = pitch = 0.

Stage 2 is what removes the ambiguity and cuts the error several-fold. The
price is that it trusts the URDF camera height and pitch; a pitch error of
1 degree biases range by roughly 1.7% of the camera-to-marker height
difference over distance -- small, but measure the mount.

Conventions
-----------
Metres and radians. Markers are assumed vertical (on walls, posts, corners of
the pit) and are described by the yaw of the direction they FACE: yaw 0 means
the printed side faces +x of the map. Marker-local axes follow OpenCV: x to
the right as you look at the marker, y up, z out of the printed face.

Transforms are 4x4 homogeneous matrices named T_a_b: the pose of frame b in
frame a, so that p_a = T_a_b @ p_b.
"""

import math
from dataclasses import dataclass, field

import cv2
import numpy as np
import yaml


# --------------------------------------------------------------------------
# Marker map
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class MapMarker:
    id: int
    xyz: tuple          # centre of the printed square, map frame, metres
    yaw: float          # direction the printed face points, radians from +x
    size: float         # edge of the black square (not the white margin), metres

    def transform(self):
        """T_map_marker: marker-local (OpenCV convention) to map."""
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        x_axis = (-s, c, 0.0)       # right, as seen by someone facing the marker
        y_axis = (0.0, 0.0, 1.0)    # up
        z_axis = (c, s, 0.0)        # out of the printed face
        T = np.eye(4)
        T[:3, 0], T[:3, 1], T[:3, 2] = x_axis, y_axis, z_axis
        T[:3, 3] = self.xyz
        return T

    def corners_local(self):
        """Corner order returned by cv2.aruco: TL, TR, BR, BL."""
        h = self.size / 2.0
        return np.array([[-h, h, 0.0], [h, h, 0.0], [h, -h, 0.0], [-h, -h, 0.0]])

    def corners_map(self):
        T = self.transform()
        return self.corners_local() @ T[:3, :3].T + T[:3, 3]


@dataclass
class MarkerMap:
    dictionary: str
    frame_id: str
    markers: dict = field(default_factory=dict)     # id -> MapMarker
    # True for a file whose positions are made up (the package's example).
    # A fix from it is a confident pose in the wrong place, so the localizer
    # refuses to correct AMCL or publish TF from one.
    placeholder: bool = False
    marker_size: float | None = None                # the file's default edge, metres

    @classmethod
    def from_dict(cls, data):
        default_size = data.get("marker_size")
        markers = {}
        for entry in data.get("markers") or []:
            mid = int(entry["id"])
            if mid in markers:
                raise ValueError(f"marker {mid} is listed twice in the map")
            size = entry.get("size", default_size)
            if size is None or float(size) <= 0:
                raise ValueError(f"marker {mid} has no positive size (set marker_size)")
            xyz = entry["xyz"]
            if len(xyz) != 3:
                raise ValueError(f"marker {mid}: xyz must be [x, y, z], got {xyz}")
            markers[mid] = MapMarker(
                id=mid,
                xyz=tuple(float(v) for v in xyz),
                yaw=math.radians(float(entry.get("yaw_deg", 0.0))),
                size=float(size),
            )
        if not markers:
            raise ValueError("marker map has no markers")
        placeholder = data.get("placeholder", False)
        if not isinstance(placeholder, bool):
            raise ValueError(f"placeholder must be true or false, got {placeholder!r}")
        return cls(
            dictionary=str(data.get("dictionary", "DICT_5X5_50")),
            frame_id=str(data.get("frame_id", "map")),
            markers=markers,
            placeholder=placeholder,
            marker_size=float(default_size) if default_size is not None else None,
        )

    @classmethod
    def load(cls, path):
        with open(path) as f:
            return cls.from_dict(yaml.safe_load(f))


# --------------------------------------------------------------------------
# Detection (OpenCV 4.5 and 4.7+ APIs differ; hide that here)
# --------------------------------------------------------------------------

def get_dictionary(name):
    if not hasattr(cv2.aruco, name):
        raise ValueError(f"unknown ArUco dictionary {name!r} (e.g. DICT_5X5_50)")
    const = getattr(cv2.aruco, name)
    if hasattr(cv2.aruco, "getPredefinedDictionary"):
        return cv2.aruco.getPredefinedDictionary(const)
    return cv2.aruco.Dictionary_get(const)


class MarkerDetector:
    def __init__(self, dictionary_name):
        self.dictionary = get_dictionary(dictionary_name)
        if hasattr(cv2.aruco, "DetectorParameters_create"):
            params = cv2.aruco.DetectorParameters_create()
        else:
            params = cv2.aruco.DetectorParameters()
        # Sub-pixel corners matter more here than anywhere else in ArUco use:
        # every pixel of corner error is centimetres of position at range.
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.params = params
        self._detector = None
        if hasattr(cv2.aruco, "ArucoDetector"):
            self._detector = cv2.aruco.ArucoDetector(self.dictionary, params)

    def detect(self, gray):
        """Return {id: 4x2 float array of pixel corners}."""
        if self._detector is not None:
            corners, ids, _ = self._detector.detectMarkers(gray)
        else:
            corners, ids, _ = cv2.aruco.detectMarkers(gray, self.dictionary, parameters=self.params)
        if ids is None:
            return {}
        return {int(i): c.reshape(4, 2).astype(np.float64) for i, c in zip(ids.flatten(), corners)}


def render_marker(dictionary_name, marker_id, pixels):
    """Square marker image (black square only, no margin) for printing/tests."""
    d = get_dictionary(dictionary_name)
    if hasattr(cv2.aruco, "generateImageMarker"):
        return cv2.aruco.generateImageMarker(d, marker_id, pixels)
    return cv2.aruco.drawMarker(d, marker_id, pixels)


# --------------------------------------------------------------------------
# Pose solve
# --------------------------------------------------------------------------

@dataclass
class PoseEstimate:
    x: float
    y: float
    yaw: float
    T_map_base: np.ndarray
    marker_ids: list            # markers that contributed
    reprojection_px: float      # RMS corner reprojection error
    range_m: float              # distance camera -> nearest used marker
    ground_error_m: float       # |z| of base_footprint in the 6-DOF solve (diagnostic only)
    tilt_rad: float             # roll/pitch of base_footprint in the 6-DOF solve (diagnostic only)
    unit_covariance: np.ndarray  # 3x3 (x, y, yaw) covariance per px^2 of corner noise
    view_angle_rad: float = 0.0  # largest angle off head-on among used markers
    marker_px: float = 0.0      # largest apparent marker edge among used markers, pixels


def _rt_to_T(rvec, tvec):
    T = np.eye(4)
    T[:3, :3], _ = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64))
    T[:3, 3] = np.asarray(tvec, dtype=np.float64).reshape(3)
    return T


def invert(T):
    R, t = T[:3, :3], T[:3, 3]
    Ti = np.eye(4)
    Ti[:3, :3] = R.T
    Ti[:3, 3] = -R.T @ t
    return Ti


def yaw_of(T):
    return math.atan2(T[1, 0], T[0, 0])


def tilt_of(T):
    """Angle between the frame's z axis and world up."""
    return math.acos(max(-1.0, min(1.0, T[2, 2])))


def _sqpnp_or_iterative():
    return getattr(cv2, "SOLVEPNP_SQPNP", cv2.SOLVEPNP_ITERATIVE)


def _pose2d_to_T(x, y, yaw):
    T = np.eye(4)
    c, s = math.cos(yaw), math.sin(yaw)
    T[:2, :2] = [[c, -s], [s, c]]
    T[:2, 3] = [x, y]
    return T


def _reproject(T_cam_map, obj, K, dist):
    r, _ = cv2.Rodrigues(T_cam_map[:3, :3])
    px, _ = cv2.projectPoints(obj, r, T_cam_map[:3, 3], K, dist)
    return px.reshape(-1, 2)


def _refine_planar(x, y, yaw, obj, img, K, dist, T_base_cam, iterations=20):
    """Gauss-Newton on (x, y, yaw) with base_footprint held on the floor.

    Returns (params, residuals, Jacobian at the solution).
    """
    def residual(p):
        T_cam_map = invert(_pose2d_to_T(*p) @ T_base_cam)
        return (_reproject(T_cam_map, obj, K, dist) - img).ravel()

    p = np.array([x, y, yaw], dtype=np.float64)
    r = residual(p)
    eps = np.array([1e-5, 1e-5, 1e-6])
    for _ in range(iterations):
        J = np.column_stack([(residual(p + np.eye(3)[k] * eps[k]) - r) / eps[k] for k in range(3)])
        step, *_ = np.linalg.lstsq(J, -r, rcond=None)
        # Halve the step until it helps; a few pixels of noise can make the
        # full Gauss-Newton step overshoot on a nearly degenerate geometry.
        cost = r @ r
        for _ in range(10):
            r_new = residual(p + step)
            if r_new @ r_new <= cost:
                break
            step = step / 2.0
        else:
            break
        p, r = p + step, r_new
        if np.max(np.abs(step)) < 1e-7:
            break
    J = np.column_stack([(residual(p + np.eye(3)[k] * eps[k]) - r) / eps[k] for k in range(3)])
    return p, r, J


def square_pose_candidates(corners_local, img, K, dist):
    """Both IPPE poses (T_cam_marker) of one square marker from its 4 pixel corners.

    A small square has two poses that fit its corners almost equally well,
    mirror images about the line of sight; callers pick with outside knowledge
    (the floor, or the marker being vertical) rather than trusting the first.
    """
    out = []
    for flags in (cv2.SOLVEPNP_IPPE_SQUARE, cv2.SOLVEPNP_IPPE):
        n, rvecs, tvecs, _ = cv2.solvePnPGeneric(corners_local, img, K, dist, flags=flags)
        for r, t in zip(rvecs[:n], tvecs[:n]):
            # OpenCV 4.5.4 IPPE_SQUARE returns NaN for a marker seen exactly
            # head-on; fall through to plain IPPE when that happens.
            if np.all(np.isfinite(r)) and np.all(np.isfinite(t)):
                out.append(_rt_to_T(r, t))
        if out:
            return out
    return out


def _candidates(used, marker_map, obj, img, K, dist):
    """6-DOF T_cam_map candidates: both IPPE solutions for one marker, else one."""
    if len(used) == 1:
        # IPPE works in marker-local coordinates; lift each solution into the map.
        m = marker_map.markers[used[0]]
        T_marker_map = invert(m.transform())
        out = [T @ T_marker_map for T in square_pose_candidates(m.corners_local(), img, K, dist)]
        if out:
            return out
    out = []
    ok, r, t = cv2.solvePnP(obj, img, K, dist, flags=_sqpnp_or_iterative())
    if ok and np.all(np.isfinite(r)):
        ok, r, t = cv2.solvePnP(obj, img, K, dist, r, t, True, cv2.SOLVEPNP_ITERATIVE)
    if ok and np.all(np.isfinite(r)) and np.all(np.isfinite(t)):
        out.append(_rt_to_T(r, t))
    return out


def solve_pose(detections, marker_map, K, dist, T_cam_base, planar=True):
    """Pose of base_footprint in the map from one image's detections.

    detections:  {id: 4x2 pixel corners}, ids not in the map are ignored
    K, dist:     camera intrinsics of the image the corners came from
    T_cam_base:  pose of base_footprint in the camera's optical frame (from TF)
    planar:      refine (x, y, yaw) with the base held on the floor (see top)

    Returns None when no mapped marker is visible or the solve fails.
    """
    used = sorted(i for i in detections if i in marker_map.markers)
    if not used:
        return None

    obj = np.vstack([marker_map.markers[i].corners_map() for i in used])
    img = np.vstack([np.asarray(detections[i], dtype=np.float64) for i in used])
    K = np.asarray(K, dtype=np.float64)
    dist = np.asarray(dist, dtype=np.float64)
    T_base_cam = invert(T_cam_base)

    # 6-DOF candidates, each lifted to a base_footprint pose in the map.
    six = []
    for T_cam_map in _candidates(used, marker_map, obj, img, K, dist):
        T = invert(T_cam_map) @ T_cam_base
        six.append((abs(T[2, 3]) + tilt_of(T), T))
    if not six:
        return None
    # Consistency diagnostics come from the candidate nearest the floor
    # (metres and radians on one scale: 0.1 rad of tilt ~ 0.1 m of height).
    six.sort(key=lambda c: c[0])
    T_floor = six[0][1]
    ground, tilt = abs(T_floor[2, 3]), tilt_of(T_floor)

    if planar:
        # The planar cost keeps the mirror-image local minimum, so refine
        # from every candidate and keep the best fit rather than trusting
        # the floor heuristic to have picked the right basin.
        best = None
        for _, T in six:
            p, res, J = _refine_planar(T[0, 3], T[1, 3], yaw_of(T), obj, img, K, dist, T_base_cam)
            cost = float(res @ res)
            if np.all(np.isfinite(p)) and (best is None or cost < best[0]):
                best = (cost, p, res, J)
        if best is None:
            return None
        _, p, res, J = best
        T_map_base = _pose2d_to_T(*p)
    else:
        T_map_base = T_floor
        p = np.array([T_map_base[0, 3], T_map_base[1, 3], yaw_of(T_map_base)])
        p_, res, J = _refine_planar(*p, obj, img, K, dist, T_base_cam, iterations=0)
    rms = float(np.sqrt(np.mean(np.sum(res.reshape(-1, 2) ** 2, axis=1))))

    # (J^T J)^-1 is the (x, y, yaw) covariance per 1 px^2 of corner noise.
    # It is what tells a well-conditioned view from an ill-conditioned one:
    # a single marker seen head-on at a few metres can orbit sideways while
    # turning to keep it centred with almost no change in the image, and
    # this matrix says so with a large x/y/yaw correlation.
    JtJ = J.T @ J
    if np.linalg.cond(JtJ) > 1e12:
        return None
    unit_cov = np.linalg.inv(JtJ)

    cam_in_map = (T_map_base @ T_base_cam)[:3, 3]
    rng, view = math.inf, 0.0
    for i in used:
        m = marker_map.markers[i]
        to_cam = cam_in_map - np.array(m.xyz)
        d = float(np.linalg.norm(to_cam))
        rng = min(rng, d)
        cos_v = float(m.transform()[:3, 2] @ to_cam) / max(d, 1e-9)
        view = max(view, math.acos(max(-1.0, min(1.0, cos_v))))
    edges = img.reshape(-1, 4, 2)
    marker_px = float(max(np.mean(np.linalg.norm(e - np.roll(e, 1, axis=0), axis=1)) for e in edges))

    return PoseEstimate(
        x=float(T_map_base[0, 3]), y=float(T_map_base[1, 3]), yaw=yaw_of(T_map_base),
        T_map_base=T_map_base, marker_ids=used, reprojection_px=rms,
        range_m=rng, ground_error_m=float(ground), tilt_rad=float(tilt),
        unit_covariance=unit_cov, view_angle_rad=view, marker_px=marker_px,
    )


# --------------------------------------------------------------------------
# Quality gate and uncertainty
# --------------------------------------------------------------------------

@dataclass
class AcceptConfig:
    # 1-sigma corner detection noise. Measured on rendered markers with
    # sub-pixel refinement: ~0.5 px. Raise it if real images are blurrier.
    corner_sigma_px: float = 0.5
    # Reject fixes whose own predicted uncertainty exceeds these. This is the
    # gate that throws out a single marker seen head-on from a distance.
    max_sigma_xy_m: float = 0.05
    max_sigma_yaw_rad: float = math.radians(3.0)
    # Floor-constrained reprojection error. A marker surveyed at the wrong
    # height, size or yaw leaves corners the pose cannot fit, so this is
    # also the map/URDF consistency check.
    max_reprojection_px: float = 2.0
    max_range_m: float = 6.0
    # A lone marker is only trusted when it is big in the image and seen at
    # an angle. Head-on, yaw shows up only as second-order foreshortening, so
    # the fix can orbit around the marker and the Jacobian underestimates it.
    # Small, it suffers mirror flips metres from the truth. Both measured by
    # simulation; see test_single_marker_gate_matches_simulation.
    min_single_marker_px: float = 60.0
    min_single_view_angle_rad: float = math.radians(25.0)


def covariance_2d(est, cfg):
    """3x3 (x, y, yaw) covariance of the estimate, from the solve's Jacobian."""
    return est.unit_covariance * cfg.corner_sigma_px ** 2


def sigmas(est, cfg):
    """(sigma along the worst horizontal direction in m, sigma yaw in rad)."""
    cov = covariance_2d(est, cfg)
    sxy = math.sqrt(max(np.linalg.eigvalsh(cov[:2, :2])))
    return sxy, math.sqrt(cov[2, 2])


def reject_reason(est, cfg):
    """None if the estimate is usable, otherwise a short reason string.

    The 6-DOF floor height and tilt are deliberately not gated on: with
    0.5 px of corner noise even three markers at 4 m put the 6-DOF base
    0.4 m "off the floor" while the planar fix is 1 cm from the truth.
    """
    if est.reprojection_px > cfg.max_reprojection_px:
        return (f"reprojection {est.reprojection_px:.1f}px > {cfg.max_reprojection_px}px "
                "(marker height/size/yaw wrong in the map, or camera mount wrong in the URDF?)")
    if est.range_m > cfg.max_range_m:
        return f"range {est.range_m:.1f}m > {cfg.max_range_m}m"
    if len(est.marker_ids) == 1:
        if est.marker_px < cfg.min_single_marker_px:
            return (f"single marker only {est.marker_px:.0f}px across "
                    f"(< {cfg.min_single_marker_px:.0f}px; move closer or see a second marker)")
        if est.view_angle_rad < cfg.min_single_view_angle_rad:
            return (f"single marker seen {math.degrees(est.view_angle_rad):.0f}deg off head-on "
                    f"(< {math.degrees(cfg.min_single_view_angle_rad):.0f}deg; yaw unobservable)")
    sxy, syaw = sigmas(est, cfg)
    if sxy > cfg.max_sigma_xy_m:
        return f"ill-conditioned: sigma {sxy:.2f}m > {cfg.max_sigma_xy_m}m"
    if syaw > cfg.max_sigma_yaw_rad:
        return (f"ill-conditioned: sigma yaw {math.degrees(syaw):.1f}deg > "
                f"{math.degrees(cfg.max_sigma_yaw_rad):.1f}deg")
    return None


def bearings_to_markers(x, y, yaw, marker_map):
    """[(id, distance_m, bearing_rad)] from the robot to every mapped marker.

    Bearing is relative to the robot's heading, positive to the left (REP-103).
    """
    out = []
    for m in marker_map.markers.values():
        dx, dy = m.xyz[0] - x, m.xyz[1] - y
        bearing = math.atan2(dy, dx) - yaw
        bearing = math.atan2(math.sin(bearing), math.cos(bearing))
        out.append((m.id, math.hypot(dx, dy), bearing))
    return sorted(out, key=lambda r: r[1])


def quaternion_from_yaw(yaw):
    return 0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0)


def matrix_from_quaternion(x, y, z, w, t=(0.0, 0.0, 0.0)):
    T = np.eye(4)
    T[:3, :3] = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]
    T[:3, 3] = t
    return T
