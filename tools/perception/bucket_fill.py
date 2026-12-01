"""
Tell whether the bucket is empty or loaded, from the D435i.

The camera is bolted to the cab and the actuators are open loop but repeatable: command the same pose and
the bucket lands in the same place in the depth image. So instead of working out where the bucket tip is
(which would need the camera mount measured and the bucket calibration settled, neither of which is), this
teaches by example:

  1. teach  -- jog the arm to a pose where the camera can see the bucket, with the bucket EMPTY, and save
               that depth image as the reference, along with the pose.
  2. check  -- at the same pose, compare a fresh depth image with the reference. Material in the bucket can
               only bring a surface nearer to the camera, so the share of pixels that came nearer is the
               measure of fill. It works whether the camera looks into the bucket (the floor rises) or at
               its side (a heap blocks the background behind the rim).

Only surfaces nearer than --near (1 m by default) are compared: the bucket and anything in it. The room
behind is ignored, because at several metres the D435i's depth noise is far bigger than the 2 cm that
counts as material, and it often gives no return at all.

The check never reports EMPTY from missing data. If too much of the bucket gives no depth return, or a lot
of it moved FARTHER away (which material cannot do, so the arm is not where it was taught), the answer is
UNKNOWN.

    python3 tools/perception/bucket_fill.py teach                      # arm at the inspection pose, bucket empty
    python3 tools/perception/bucket_fill.py teach --roi 0.3,0.2,0.7,0.6   # pick the region yourself
    python3 tools/perception/bucket_fill.py check                      # exit 0 loaded, 1 empty, 2 unknown
    python3 tools/perception/bucket_fill.py check --verbose            # also draw what changed

dig_cycle.py --check-fill uses the same reference to re-dig instead of dumping an empty bucket.
"""

import argparse
import json
import sys
import types
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REFERENCE_FILE = Path(__file__).with_name("bucket_reference.npz")
STATE_FILE = Path(__file__).resolve().parents[1] / "actuators" / "actuator_state.json"

# Surfaces nearer than this are the bucket and its contents; farther ones are background and are ignored.
# With no --roi, the region is also the box around everything nearer than this.
NEAR_M = 1.0
AUTO_ROI_PAD = 0.15        # grow the bucket's bounding box by this share of its size on every side

MIN_RISE_M = 0.02          # a pixel counts as "material" once it is this much nearer than the reference
LOADED_FRACTION = 0.10     # LOADED once this share of the region has material
MIN_COVERAGE = 0.60        # UNKNOWN if less than this share of the bucket's pixels still gives depth
MIN_NEAR_SHARE = 0.005     # teach refuses if less than this share of the frame is near: no bucket in view
BLIND_M = 0.30             # teach warns when part of the bucket is nearer than this
MAX_RECEDED = 0.25         # UNKNOWN if more than this share moved farther away: the pose does not match

TEACH_FRAMES = 30
CHECK_FRAMES = 15
SETTLE_FRAMES = 15         # dropped before measuring, so auto exposure and the filters forget the last pose

EMPTY, LOADED, UNKNOWN = "EMPTY", "LOADED", "UNKNOWN"


@dataclass
class Fill:
    verdict: str
    fraction: float        # share of compared pixels that came nearer by at least MIN_RISE_M
    rise_cm: float         # median rise over those pixels, 0 if none
    coverage: float        # share of the reference's near pixels that still gave depth
    receded: float         # share of compared pixels that moved farther by at least MIN_RISE_M
    reason: str

    def __str__(self):
        return (f"{self.verdict}: {self.fraction:.0%} of the bucket region is nearer than empty"
                f" (median rise {self.rise_cm:.1f} cm), coverage {self.coverage:.0%} -- {self.reason}")


# --------------------------------------------------------------------------
# Pure maths: no camera needed
# --------------------------------------------------------------------------

def median_depth(frames):
    """Per-pixel median of several metre images, NaN where no frame had a return."""
    stack = np.stack(frames)
    out = np.full(stack.shape[1:], np.nan, dtype=np.float32)
    seen = np.isfinite(stack).any(axis=0)
    out[seen] = np.nanmedian(stack[:, seen], axis=0)
    return out


def auto_roi(empty, near_m=NEAR_M, pad=AUTO_ROI_PAD):
    """Pixel box (x0, y0, x1, y1) around everything nearer than near_m, or None if nothing is."""
    with np.errstate(invalid="ignore"):
        ys, xs = np.nonzero(empty < near_m)
    if xs.size == 0:
        return None
    h, w = empty.shape
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    px, py = int((x1 - x0) * pad), int((y1 - y0) * pad)
    return max(0, x0 - px), max(0, y0 - py), min(w, x1 + px), min(h, y1 + py)


def roi_from_fractions(fracs, shape):
    h, w = shape
    x0, y0, x1, y1 = fracs
    if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
        raise ValueError(f"--roi {fracs} must be x0,y0,x1,y1 fractions with x0<x1 and y0<y1")
    return int(x0 * w), int(y0 * h), int(round(x1 * w)), int(round(y1 * h))


def _near(m, near_m):
    with np.errstate(invalid="ignore"):
        return np.isfinite(m) & (m < near_m)


def assess(depth, empty, roi, near_m=NEAR_M, min_rise_m=MIN_RISE_M, loaded_fraction=LOADED_FRACTION,
           min_coverage=MIN_COVERAGE, max_receded=MAX_RECEDED):
    """Compare a depth image of the bucket with the empty reference, inside roi, on near surfaces only."""
    x0, y0, x1, y1 = roi
    now, ref = depth[y0:y1, x0:x1], empty[y0:y1, x0:x1]
    ref_near = _near(ref, near_m)
    if not ref_near.any():
        return Fill(UNKNOWN, 0.0, 0.0, 0.0, 0.0, f"the reference has nothing nearer than {near_m} m; teach again")

    both = ref_near & np.isfinite(now)
    # Near now where the reference saw only background or nothing: a heap rising above the rim, seen
    # against the room behind. Nearer by definition.
    appeared = ~ref_near & _near(now, near_m)
    coverage = both.sum() / ref_near.sum()
    rise = np.where(both, ref - now, 0.0)
    risen = both & (rise >= min_rise_m)
    compared = both.sum() + appeared.sum()
    fraction = (risen.sum() + appeared.sum()) / compared if compared else 0.0
    receded = (both & (rise <= -min_rise_m)).sum() / max(both.sum(), 1)
    rise_cm = float(np.median(rise[risen])) * 100 if risen.any() else 0.0

    def fill(verdict, reason):
        return Fill(verdict, float(fraction), rise_cm, float(coverage), float(receded), reason)

    if receded > max_receded:
        return fill(UNKNOWN, f"{receded:.0%} of the bucket moved farther away, so the arm is not at the "
                             "taught pose (re-home, or teach again)")
    if coverage < min_coverage:
        # Material close to the lens can fall under the D435i's minimum range and read as no return, so a
        # blind spot is not evidence of an empty bucket.
        return fill(UNKNOWN, f"only {coverage:.0%} of the bucket gave depth; dust, glare, or material inside "
                             "the camera's minimum range")
    if fraction >= loaded_fraction:
        return fill(LOADED, f"at least {loaded_fraction:.0%} needed")
    return fill(EMPTY, f"under the {loaded_fraction:.0%} needed for loaded")


def change_map(depth, empty, roi, near_m=NEAR_M, min_rise_m=MIN_RISE_M, cols=60):
    """ASCII picture of the region: # nearer (material), - farther, . unchanged, blank ignored or no data."""
    x0, y0, x1, y1 = roi
    now, ref = depth[y0:y1, x0:x1], empty[y0:y1, x0:x1]
    ref_near, now_near = _near(ref, near_m), _near(now, near_m)
    h, w = now.shape
    cols = min(cols, w)
    rows = max(1, int(cols * h / w / 2))
    lines = []
    for y in np.linspace(0, h - 1, rows).astype(int):
        line = []
        for x in np.linspace(0, w - 1, cols).astype(int):
            n, r = now[y, x], ref[y, x]
            if not ref_near[y, x]:
                line.append("#" if now_near[y, x] else " ")
            elif np.isnan(n):
                line.append(" ")
            elif r - n >= min_rise_m:
                line.append("#")
            elif n - r >= min_rise_m:
                line.append("-")
            else:
                line.append(".")
        lines.append("".join(line))
    return "\n".join(lines)


def save_reference(path, empty, roi, pose, serial, near_m=NEAR_M):
    meta = json.dumps({"pose": pose, "serial": serial, "near_m": near_m})
    np.savez_compressed(path, empty=empty, roi=np.array(roi), meta=meta)


def load_reference(path=REFERENCE_FILE):
    """Return (empty, roi, pose, serial, near_m). Raises FileNotFoundError with the fix if nothing was taught."""
    if not Path(path).exists():
        raise FileNotFoundError(
            f"no bucket reference at {path}. Jog the arm to a pose where the camera sees the bucket, "
            "empty it, then run: python3 tools/perception/bucket_fill.py teach")
    with np.load(path) as data:
        meta = json.loads(str(data["meta"]))
        roi = tuple(int(v) for v in data["roi"])
        return data["empty"], roi, meta["pose"], meta["serial"], meta.get("near_m", NEAR_M)


# --------------------------------------------------------------------------
# Camera
# --------------------------------------------------------------------------

class Camera:
    """Keeps the D435i streaming between checks, so dig_cycle does not pay the start-up time each cycle."""

    def __init__(self, serial=None, width=640, height=480, fps=30):
        import depth_cli  # here, not at the top: it exits without pyrealsense2, and the maths above must not
        self._d = depth_cli
        args = types.SimpleNamespace(replay=None, serial=serial, width=width, height=height, fps=fps)
        self.pipeline, self.scale = depth_cli.open_pipeline(args)
        dev = self.pipeline.get_active_profile().get_device()
        self.serial = dev.get_info(depth_cli.rs.camera_info.serial_number)

    def capture(self, frames):
        """Median depth over `frames` frames, after dropping SETTLE_FRAMES.

        A fresh filter chain each time: the temporal filter blends with previous frames, and those were
        taken with the arm somewhere else.
        """
        chain = self._d.build_filters(1, min_range=0.1, max_range=self._d.RANGE_MAX_M)
        images = []
        for i in range(SETTLE_FRAMES + frames):
            frame = self._d.grab(self.pipeline, chain)
            if frame is None:
                raise RuntimeError("the camera stopped sending frames")
            if i >= SETTLE_FRAMES:
                images.append(self._d.as_metres(frame, self.scale))
        return median_depth(images)

    def close(self):
        self.pipeline.stop()


def check(camera, reference, **thresholds):
    """One measurement against a loaded reference: returns (Fill, depth)."""
    empty, roi, _, serial, near_m = reference
    if serial and camera.serial != serial:
        raise RuntimeError(f"reference was taught on camera {serial}, this is {camera.serial}; teach again")
    depth = camera.capture(CHECK_FRAMES)
    if depth.shape != empty.shape:
        raise RuntimeError(f"reference is {empty.shape}, camera gives {depth.shape}; teach again")
    return assess(depth, empty, roi, near_m, **thresholds), depth


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def _fracs(text):
    try:
        values = tuple(float(v) for v in text.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError("expected x0,y0,x1,y1")
    if len(values) != 4:
        raise argparse.ArgumentTypeError("expected x0,y0,x1,y1")
    return values


def current_pose():
    """The arm pose from actuator_state.json, which actuator_teleop and dig_cycle keep up to date."""
    try:
        return json.loads(STATE_FILE.read_text())
    except (OSError, ValueError):
        return None


def cmd_teach(args):
    pose = current_pose()
    if pose is None:
        print(f"no arm pose in {STATE_FILE}: jog to the inspection pose with actuator_teleop.py first")
        return 1
    print("  teaching at " + "  ".join(f"{k} {v:.0f}" for k, v in pose.items()))
    camera = Camera(args.serial)
    try:
        empty = camera.capture(TEACH_FRAMES)
    finally:
        camera.close()

    if args.roi:
        roi = roi_from_fractions(args.roi, empty.shape)
    else:
        roi = auto_roi(empty, args.near)
        if roi is None:
            with np.errstate(invalid="ignore"):
                nearest = np.nanmin(empty) if np.isfinite(empty).any() else float("nan")
            print(f"  nothing is nearer than {args.near:.2f} m (nearest is {nearest:.2f} m), so the camera "
                  "cannot see the bucket at this pose. Jog it into view, or pass --near or --roi.")
            return 1

    x0, y0, x1, y1 = roi
    region = empty[y0:y1, x0:x1]
    near = _near(region, args.near)
    if near.sum() < MIN_NEAR_SHARE * empty.size:
        print(f"  almost nothing in the region is nearer than {args.near:.2f} m, so there is no bucket to "
              "compare. Jog it into view, or pass --near or --roi.")
        return 1

    save_reference(args.reference, empty, roi, pose, camera.serial, args.near)
    h, w = empty.shape
    depths = region[near]
    print(f"  saved {args.reference.name}: region x {x0}-{x1}, y {y0}-{y1} of {w}x{h}; "
          f"{near.mean():.0%} of it is bucket/arm at {np.percentile(depths, 1):.2f}-"
          f"{np.percentile(depths, 99):.2f} m, the rest is background and ignored")
    if np.percentile(depths, 1) < BLIND_M:
        print(f"  note: part of the bucket is nearer than {BLIND_M:.2f} m. A heaped load comes nearer still, "
              "and if it passes the camera's minimum range the check says UNKNOWN rather than LOADED. "
              "If that happens, teach with the bucket a little farther from the lens.")
    print("  checks must be made at this same pose. Run `check` now: it should say EMPTY with a fraction "
          "near 0%. Then put a handful of material in and check again.")
    return 0


def cmd_check(args):
    try:
        reference = load_reference(args.reference)
    except FileNotFoundError as exc:
        print(exc)
        return 2
    pose, taught = current_pose(), reference[2]
    if pose and taught and any(abs(pose.get(k, 0) - v) > 0.5 for k, v in taught.items()):
        print("  warning: saved arm pose " + "  ".join(f"{k} {pose.get(k, 0):.0f}" for k in taught)
              + " differs from the taught pose " + "  ".join(f"{k} {v:.0f}" for k, v in taught.items()))
    camera = Camera(args.serial)
    try:
        result, depth = check(camera, reference, min_rise_m=args.min_rise / 100,
                              loaded_fraction=args.loaded_fraction)
    finally:
        camera.close()
    if args.verbose:
        print(change_map(depth, reference[0], reference[1], reference[4], args.min_rise / 100))
        print("  # nearer than empty   - farther   . unchanged   blank background or no data\n")
    print(f"  {result}")
    return {LOADED: 0, EMPTY: 1}.get(result.verdict, 2)


def cmd_status(args):
    """No command given: say whether a reference exists and what to run next."""
    try:
        _, roi, pose, serial, _ = load_reference(args.reference)
    except FileNotFoundError:
        print("  no bucket reference yet. Next:\n"
              "    1. python3 tools/actuators/actuator_teleop.py      jog until the camera sees the bucket, "
              "at least 0.3 m away; empty it\n"
              "    2. python3 tools/perception/bucket_fill.py teach\n"
              "    3. python3 tools/perception/bucket_fill.py check --verbose")
        return 0
    print(f"  reference {args.reference.name}: taught at "
          + "  ".join(f"{k} {v:.0f}" for k, v in pose.items())
          + f", region x {roi[0]}-{roi[2]}, y {roi[1]}-{roi[3]}, camera {serial}\n"
          "  move the arm to that pose, then: python3 tools/perception/bucket_fill.py check --verbose\n"
          "  (or `teach` again to replace it)")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description="Tell whether the bucket is empty, from the depth camera.")
    p.add_argument("--reference", type=Path, default=REFERENCE_FILE)
    p.add_argument("--serial", help="camera serial, if more than one is attached")
    sub = p.add_subparsers(dest="cmd")

    t = sub.add_parser("teach", help="save the empty-bucket reference at the current arm pose")
    t.add_argument("--roi", type=_fracs, metavar="X0,Y0,X1,Y1",
                   help="bucket region as fractions of the frame (default: everything nearer than --near)")
    t.add_argument("--near", type=float, default=NEAR_M,
                   help="surfaces nearer than this many metres are the bucket; farther ones are ignored "
                        "background (default %(default)s)")

    c = sub.add_parser("check", help="compare the bucket with the reference: exit 0 loaded, 1 empty, 2 unknown")
    c.add_argument("--min-rise", type=float, default=MIN_RISE_M * 100,
                   help="cm nearer than empty for a pixel to count as material (default %(default)s)")
    c.add_argument("--loaded-fraction", type=float, default=LOADED_FRACTION,
                   help="share of the region that must have material for LOADED (default %(default)s)")
    c.add_argument("--verbose", action="store_true", help="draw which pixels changed")

    args = p.parse_args(argv)
    if args.cmd is None:
        return cmd_status(args)
    try:
        return {"teach": cmd_teach, "check": cmd_check}[args.cmd](args)
    except RuntimeError as exc:
        print(f"  camera error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
