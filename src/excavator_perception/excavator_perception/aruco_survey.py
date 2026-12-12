"""Survey ArUco markers into the navigation map, using the machine as the tape measure.

No ROS imports: tools/navigation/aruco_survey.py feeds it camera frames and TF,
and the tests feed it synthetic ones.

Why survey from the machine
---------------------------
aruco_localizer turns a marker sighting into a map pose, so every marker's
position must be in the frame of the map nav2 drives on: the saved
slam_toolbox map, whose origin and heading are wherever mapping happened to
start. A tape measure cannot reach that frame. The machine can: localised by
AMCL, TF knows where its camera is in the map, so a marker in the image is a
marker in the map.

What is solved
--------------
Markers are vertical (walls, posts) and upright, so each has four unknowns:
its centre (x, y, z) and the yaw its printed face points. Every frame gives
eight numbers (four pixel corners) and the camera's pose from TF. Frames go
into one least-squares fit of corner reprojection error -- aruco_map.solve_pose
turned around, with the camera known and the marker free.

Stops, and why one is not enough
--------------------------------
Frames taken while the machine stands still share one AMCL pose, so they share
its error: averaging a hundred of them beats pixel noise but not AMCL. Frames
are therefore grouped by where the camera stood (a "stop"), each stop is solved
on its own, and the stops are compared. Their disagreement is the only honest
measure of the survey; the pixel-noise covariance cannot see AMCL error at all.
The final fit weights every stop once, however many frames it holds, so one
long stop cannot outvote the others.

A stop counts only from where the localizer would trust that marker alone:
>= 60 px across and >= 25 deg off head-on (aruco_map.AcceptConfig). Head-on,
the marker's yaw shows up only as second-order foreshortening, and a yaw error
in the map becomes range x angle of error on every later fix: 3 deg is 16 cm
at 3 m.

Conventions are aruco_map's: metres, radians, T_a_b is the pose of b in a.
"""

import math
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from excavator_perception.aruco_map import MapMarker, invert, square_pose_candidates


@dataclass
class SurveyConfig:
    corner_sigma_px: float = 0.5
    # Per stop: the localizer's own single-marker gate (aruco_map.AcceptConfig).
    min_marker_px: float = 60.0
    min_view_angle_rad: float = math.radians(25.0)
    max_stop_sigma_xy_m: float = 0.05           # one frame's pixel-noise sigma
    max_stop_sigma_yaw_rad: float = math.radians(3.0)
    # A vertical, upright, flat marker of the right size fits to ~0.5 px.
    max_reprojection_px: float = 2.0
    min_frames_per_stop: int = 10
    max_frames_per_stop: int = 30               # more only costs time: AMCL error dominates
    # The camera has moved to a new stop once it is this far from every old one.
    stop_separation_m: float = 0.10
    stop_separation_rad: float = math.radians(5.0)
    min_stops: int = 2
    # Stops disagreeing by more than this point at AMCL, not at the marker.
    # The localizer re-seeds AMCL only past 0.30 m / 10 deg, so 10 cm / 4 deg
    # of survey error is well inside what it can absorb.
    max_spread_m: float = 0.10
    max_spread_yaw_rad: float = math.radians(4.0)


@dataclass
class Observation:
    corners: np.ndarray         # 4x2 pixel corners as detected (TL, TR, BR, BL)
    pinhole: np.ndarray         # the same corners undistorted, in pixels of K
    T_map_cam: np.ndarray       # optical frame in the map, from TF at the image stamp
    K: np.ndarray
    dist: np.ndarray


@dataclass
class StopResult:
    stop: int
    xyz: tuple
    yaw: float
    frames: int
    range_m: float
    view_angle_rad: float
    marker_px: float
    reprojection_px: float
    sigma_xy_m: float           # one frame's pixel-noise sigma; blind to AMCL error
    sigma_yaw_rad: float
    roll_rad: float             # rotation about the marker's normal (0 = upright)
    rejected: str | None = None


@dataclass
class SurveyedMarker:
    id: int
    size: float
    xyz: tuple
    yaw: float
    stops: list                 # [StopResult], rejected ones included
    reprojection_px: float = math.nan
    spread_m: float = 0.0       # largest disagreement between two used stops
    spread_yaw_rad: float = 0.0
    problems: list = field(default_factory=list)

    @property
    def used(self):
        return [s for s in self.stops if s.rejected is None]

    @property
    def ok(self):
        return not self.problems

    def note(self):
        n = len(self.used)
        return (f"{n} stop{'s' if n != 1 else ''}, spread {self.spread_m * 100:.1f} cm / "
                f"{math.degrees(self.spread_yaw_rad):.1f} deg")


# --------------------------------------------------------------------------
# Geometry
# --------------------------------------------------------------------------

def pose_delta(T_a, T_b):
    """(metres, radians) between two poses: is the camera where it was?"""
    d = float(np.linalg.norm(T_a[:3, 3] - T_b[:3, 3]))
    c = (np.trace(T_a[:3, :3].T @ T_b[:3, :3]) - 1.0) / 2.0
    return d, math.acos(max(-1.0, min(1.0, c)))


def _params_of(T_map_marker):
    """(x, y, z, yaw) of a marker pose, yaw from its normal's horizontal part."""
    n = T_map_marker[:3, 2]
    return np.array([*T_map_marker[:3, 3], math.atan2(n[1], n[0])])


def _roll_of(T_map_marker):
    """Rotation of a marker about its own normal, 0 when its top edge is up."""
    y, n = T_map_marker[:3, 1], T_map_marker[:3, 2]
    up = np.array([0.0, 0.0, 1.0])
    up_in_plane = up - (up @ n) * n
    if np.linalg.norm(up_in_plane) < 1e-6:
        return 0.0              # lying flat: no up within its plane
    return math.atan2(np.cross(y, up_in_plane) @ n, y @ up_in_plane)


class _Frames:
    """All observations of one marker, stacked for a vectorised residual."""

    def __init__(self, observations, weights=None):
        T = [invert(o.T_map_cam) for o in observations]
        self.R = np.stack([t[:3, :3] for t in T])
        self.t = np.stack([t[:3, 3] for t in T])
        self.K = np.stack([o.K for o in observations])
        self.px = np.stack([o.pinhole for o in observations])
        n = len(observations)
        self.w = np.ones(n) if weights is None else np.asarray(weights, dtype=np.float64)

    def residual(self, p, size, weighted=True):
        X = MapMarker(0, tuple(p[:3]), float(p[3]), size).corners_map()         # 4x3
        P = np.einsum("nij,kj->nki", self.R, X) + self.t[:, None, :]         # N x 4 x 3
        z = np.maximum(P[..., 2], 1e-6)                                         # behind = absurd
        xn, yn = P[..., 0] / z, P[..., 1] / z
        K = self.K
        u = K[:, 0, 0, None] * xn + K[:, 0, 1, None] * yn + K[:, 0, 2, None]
        v = K[:, 1, 1, None] * yn + K[:, 1, 2, None]
        r = np.stack([u, v], axis=-1) - self.px
        if weighted:
            r = r * self.w[:, None, None]
        return r.ravel()


def _fit(frames, p0, size, iterations=30):
    """Gauss-Newton on (x, y, z, yaw). Returns (params, weighted residual, Jacobian)."""
    eps = np.array([1e-5, 1e-5, 1e-5, 1e-6])

    def jac(p, r):
        return np.column_stack([(frames.residual(p + np.eye(4)[k] * eps[k], size) - r) / eps[k]
                                for k in range(4)])

    p = np.asarray(p0, dtype=np.float64)
    r = frames.residual(p, size)
    for _ in range(iterations):
        step, *_ = np.linalg.lstsq(jac(p, r), -r, rcond=None)
        cost = r @ r
        for _ in range(10):                     # halve until it helps
            r_new = frames.residual(p + step, size)
            if r_new @ r_new <= cost:
                break
            step = step / 2.0
        else:
            break
        p, r = p + step, r_new
        if np.max(np.abs(step)) < 1e-8:
            break
    return p, r, jac(p, r)


def _best_fit(frames, starts, size):
    best = None
    for p0 in starts:
        p, r, J = _fit(frames, p0, size)
        cost = float(r @ r)
        if np.all(np.isfinite(p)) and (best is None or cost < best[0]):
            best = (cost, p, r, J)
    return best


def _rms(frames, p, size):
    r = frames.residual(p, size, weighted=False).reshape(-1, 2)
    return float(np.sqrt(np.mean(np.sum(r ** 2, axis=1))))


def _marker_px(corners):
    return float(np.mean(np.linalg.norm(corners - np.roll(corners, 1, axis=0), axis=1)))


# --------------------------------------------------------------------------
# Accumulating frames
# --------------------------------------------------------------------------

class MarkerSurvey:
    """Collects stationary frames, grouped into stops, and solves each marker."""

    def __init__(self, cfg=None):
        self.cfg = cfg or SurveyConfig()
        self.stops = []         # T_map_cam where each stop was first seen
        self.frames = {}        # (marker id, stop) -> [Observation]
        self.seen = {}          # (marker id, stop) -> frames seen, including unkept

    def find_stop(self, T_map_cam):
        """Index of the stop this camera pose belongs to, or None if it is a new place."""
        for i, T in enumerate(self.stops):
            d, a = pose_delta(T, T_map_cam)
            if d < self.cfg.stop_separation_m and a < self.cfg.stop_separation_rad:
                return i
        return None

    def stop_of(self, T_map_cam):
        """Index of the stop this camera pose belongs to, adding one if new."""
        i = self.find_stop(T_map_cam)
        if i is not None:
            return i
        self.stops.append(np.array(T_map_cam, dtype=np.float64))
        return len(self.stops) - 1

    def add(self, detections, T_map_cam, K, dist):
        """One frame taken while standing still: {id: 4x2 corners}. Returns its stop."""
        if not detections:
            return None
        K = np.asarray(K, dtype=np.float64)
        dist = np.asarray(dist, dtype=np.float64)
        stop = self.stop_of(T_map_cam)
        for mid, c in detections.items():
            c = np.asarray(c, dtype=np.float64).reshape(4, 2)
            key = (int(mid), stop)
            self.seen[key] = self.seen.get(key, 0) + 1
            kept = self.frames.setdefault(key, [])
            if len(kept) < self.cfg.max_frames_per_stop:
                pin = cv2.undistortPoints(c.reshape(-1, 1, 2), K, dist, P=K).reshape(4, 2)
                kept.append(Observation(c, pin, np.array(T_map_cam, dtype=np.float64), K, dist))
        return stop

    def marker_ids(self):
        return sorted({mid for mid, _ in self.frames})

    def frames_at(self, marker_id, stop):
        return self.seen.get((marker_id, stop), 0)

    # ---- solving ----------------------------------------------------------

    def _solve_stop(self, marker_id, stop, size):
        cfg = self.cfg
        obs = self.frames[(marker_id, stop)]
        frames = _Frames(obs)
        # Start from both IPPE poses of the frame where the marker looks
        # biggest; the fit over every frame decides between them.
        best_obs = max(obs, key=lambda o: _marker_px(o.corners))
        h = size / 2.0
        local = np.array([[-h, h, 0.0], [h, h, 0.0], [h, -h, 0.0], [-h, -h, 0.0]])
        cands = [best_obs.T_map_cam @ T for T in
                 square_pose_candidates(local, best_obs.corners, best_obs.K, best_obs.dist)]
        if not cands:
            return None
        fit = _best_fit(frames, [_params_of(T) for T in cands], size)
        if fit is None:
            return None
        _, p, _, J = fit

        cam = np.mean([o.T_map_cam[:3, 3] for o in obs], axis=0)
        to_cam = cam - p[:3]
        rng = float(np.linalg.norm(to_cam))
        normal = np.array([math.cos(p[3]), math.sin(p[3]), 0.0])
        view = math.acos(max(-1.0, min(1.0, float(normal @ to_cam) / max(rng, 1e-9))))
        px = float(np.mean([_marker_px(o.corners) for o in obs]))
        rms = _rms(frames, p, size)

        # One frame's covariance: the stop's geometry, not its frame count.
        JtJ = J.T @ J / len(obs)
        if np.linalg.cond(JtJ) > 1e12:
            sxy = syaw = math.inf
        else:
            cov = np.linalg.inv(JtJ) * cfg.corner_sigma_px ** 2
            sxy = math.sqrt(max(np.linalg.eigvalsh(cov[:2, :2])))
            syaw = math.sqrt(cov[3, 3])

        # The 6-DOF pose nearest the fit says how the marker is really hung.
        T_fit = MapMarker(0, tuple(p[:3]), float(p[3]), size).transform()
        nearest = min(cands, key=lambda T: np.linalg.norm(T[:3, :3] - T_fit[:3, :3]))
        roll = _roll_of(nearest)

        s = StopResult(stop=stop, xyz=tuple(float(v) for v in p[:3]), yaw=float(p[3]),
                       frames=self.seen[(marker_id, stop)], range_m=rng, view_angle_rad=view,
                       marker_px=px, reprojection_px=rms, sigma_xy_m=sxy, sigma_yaw_rad=syaw,
                       roll_rad=roll)
        s.rejected = self._stop_problem(s, len(obs))
        return s

    def _stop_problem(self, s, kept):
        cfg = self.cfg
        if kept < cfg.min_frames_per_stop:
            return f"only {kept} frames (stand still a few seconds)"
        if s.reprojection_px > cfg.max_reprojection_px:
            if abs(s.roll_rad) > math.radians(45):
                return (f"marker hung rotated ~{math.degrees(s.roll_rad):.0f} deg: mount it "
                        "with the printed label at the bottom")
            return (f"reprojection {s.reprojection_px:.1f}px (marker not vertical, curled, "
                    "or the camera mount in the URDF is wrong)")
        if s.marker_px < cfg.min_marker_px:
            return f"only {s.marker_px:.0f}px across (move closer)"
        if s.view_angle_rad < cfg.min_view_angle_rad:
            return (f"seen {math.degrees(s.view_angle_rad):.0f} deg off head-on "
                    f"(stand >= {math.degrees(cfg.min_view_angle_rad):.0f} deg to one side)")
        if s.sigma_xy_m > cfg.max_stop_sigma_xy_m or s.sigma_yaw_rad > cfg.max_stop_sigma_yaw_rad:
            return (f"poorly conditioned (+/-{s.sigma_xy_m * 100:.0f} cm, "
                    f"{math.degrees(s.sigma_yaw_rad):.1f} deg): closer, and more to one side")
        return None

    def solve(self, marker_id, size):
        """SurveyedMarker for one id; check .ok before writing it to a map."""
        cfg = self.cfg
        stops = [s for s in (self._solve_stop(marker_id, st, size)
                             for mid, st in sorted(self.frames) if mid == marker_id) if s]
        out = SurveyedMarker(id=marker_id, size=size, xyz=(math.nan,) * 3, yaw=math.nan,
                             stops=stops)
        used = out.used
        if not used:
            if stops:       # show something, but it is not a survey
                best = min(stops, key=lambda s: s.reprojection_px)
                out.xyz, out.yaw = best.xyz, best.yaw
            out.problems.append("no usable stop" + (
                ": " + "; ".join(sorted({s.rejected for s in stops})) if stops else ""))
            return out

        # Every used stop counts once: weight each frame by 1/sqrt(its stop's frames).
        obs, weights = [], []
        for s in used:
            kept = self.frames[(marker_id, s.stop)]
            obs += kept
            weights += [1.0 / math.sqrt(len(kept))] * len(kept)
        frames = _Frames(obs, weights)
        starts = [np.array([*s.xyz, s.yaw]) for s in used]
        _, p, _, _ = _best_fit(frames, starts, size)
        out.xyz, out.yaw = tuple(float(v) for v in p[:3]), float(p[3])
        out.reprojection_px = _rms(frames, p, size)

        for i, a in enumerate(used):
            for b in used[i + 1:]:
                out.spread_m = max(out.spread_m, math.dist(a.xyz, b.xyz))
                out.spread_yaw_rad = max(out.spread_yaw_rad,
                                         abs(math.remainder(a.yaw - b.yaw, math.tau)))

        if len(used) < cfg.min_stops:
            out.problems.append(f"{len(used)} usable stop{'s' if len(used) != 1 else ''}, "
                                f"need {cfg.min_stops}: look at it from another place")
        if out.spread_m > cfg.max_spread_m or out.spread_yaw_rad > cfg.max_spread_yaw_rad:
            out.problems.append(
                f"stops disagree by {out.spread_m * 100:.0f} cm / "
                f"{math.degrees(out.spread_yaw_rad):.1f} deg (AMCL off at one stop, "
                "wrong --size, or the marker moved)")
        if out.reprojection_px > cfg.max_reprojection_px:
            out.problems.append(f"stops fit together only to {out.reprojection_px:.1f}px")
        return out


# --------------------------------------------------------------------------
# Writing the marker map
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class MapEntry:
    id: int
    xyz: tuple
    yaw_deg: float
    size: float
    note: str = ""


def merge_entries(existing, surveyed, dictionary):
    """Map entries: the existing map's markers, replaced by the newly surveyed ones.

    existing:  MarkerMap already at the output path, or None
    surveyed:  [SurveyedMarker], only the ones to write (callers drop not-.ok)
    """
    entries = {}
    if existing is not None:
        if existing.placeholder:
            raise ValueError("the existing file is a placeholder map; write the survey to a "
                             "new file instead of merging made-up positions into it")
        if existing.dictionary != dictionary:
            raise ValueError(f"the existing file uses {existing.dictionary}, this survey "
                             f"{dictionary}: one map cannot mix dictionaries")
        for m in existing.markers.values():
            entries[m.id] = MapEntry(m.id, tuple(m.xyz), math.degrees(m.yaw), m.size,
                                     "kept from an earlier survey")
    for s in surveyed:
        entries[s.id] = MapEntry(s.id, tuple(s.xyz), math.degrees(s.yaw), s.size, s.note())
    return [entries[i] for i in sorted(entries)]


AMCL_FRAME_NOTE = (
    "Positions are in the frame of ONE navigation map: the one AMCL was localised",
    "against while surveying. Re-map and these mean nothing: survey again.",
)


def marker_map_text(entries, dictionary, marker_size, frame_id="map", written="",
                    source="tools/navigation/aruco_survey.py", frame_note=AMCL_FRAME_NOTE):
    """The YAML aruco_map.MarkerMap.load reads, with a comment per marker."""
    lines = [
        f"# ArUco marker map for aruco_localizer, written by {source}"
        + (f" on {written}" if written else "") + ".",
        "#",
        *(f"# {line}" for line in frame_note),
        "#   xyz      centre of the black square, metres (z = height above the floor)",
        "#   yaw_deg  the way the printed face points, degrees CCW from map +x",
        "",
        f"dictionary: {dictionary}",
        f"frame_id: {frame_id}",
        f"marker_size: {marker_size:.4f}",
        "",
        "markers:",
    ]
    for e in entries:
        x, y, z = e.xyz
        yaw = math.degrees(math.remainder(math.radians(e.yaw_deg), math.tau))
        size = f", size: {e.size:.4f}" if abs(e.size - marker_size) > 5e-4 else ""
        note = f"   # {e.note}" if e.note else ""
        lines.append(f"  - {{id: {e.id}, xyz: [{x:.3f}, {y:.3f}, {z:.3f}], "
                     f"yaw_deg: {yaw:.1f}{size}}}{note}")
    return "\n".join(lines) + "\n"


def write_atomic(path, text):
    """Write by rename, so a crash cannot leave a half-written map behind."""
    path = Path(path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        os.unlink(tmp)
        raise
