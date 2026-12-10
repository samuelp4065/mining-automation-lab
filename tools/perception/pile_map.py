#!/usr/bin/env python3
"""Height map and volume of the limestone in front of the machine, from one standing view.

Stand still, with the arm out of the camera's view, and run:

    python3 tools/perception/pile_map.py                  # saves ~/maps/piles/<time>.png and .npz
    python3 tools/perception/pile_map.py --out /tmp/a     # somewhere else: /tmp/a.png, /tmp/a.npz
    python3 tools/perception/pile_map.py --density 1.5    # t/m^3, for the weight

Needs only the camera: no ROS, no servos, nothing moves. It does need the
camera to itself, so stop any launch file that has it open.

What happens: about a second of depth is averaged, leveled with the
accelerometer, masked with the limestone segmentation model, and turned into a
3 cm grid of heights above the gravel bed. excavator_perception/height_map.py
is the part that does the maths.

Read the volume as "at least this much": one view from 0.19 m up sees the near
side of a pile and nothing behind it, about half of a cone. Piles under ~10 cm
are lost among the bed's own ripples.
"""

import argparse
import math
import sys
import time
import warnings
from pathlib import Path

import numpy as np

from excavator_perception.height_map import build, find_piles
from excavator_perception.tilt import level_rotation, roll_pitch

MODEL = "~/models/limestone-seg-fp16.engine"
FRAMES = 30
#: Standing still reads ~0.01 m/s^2 and ~0.14 deg/s of noise on this camera.
MAX_ACCEL_STD, MAX_GYRO_STD = 0.15, math.radians(1.5)
#: The camera's height above the ground (check_floor.py). A bed found far from
#: there is not the bed: usually the pile fills the view.
CAMERA_HEIGHT_M, BED_TOLERANCE_M = 0.19, 0.08


def capture(frames=FRAMES):
    """Colour image, averaged depth, up direction and intrinsics from a still camera."""
    try:
        import pyrealsense2 as rs
    except ImportError:
        sys.exit("pyrealsense2 not found; run: source ~/ros2_ws/install/setup.bash")

    pipeline, config = rs.pipeline(), rs.config()
    config.enable_stream(rs.stream.depth, 848, 480, rs.format.z16, 30)
    config.enable_stream(rs.stream.color, 1280, 720, rs.format.bgr8, 30)
    config.enable_stream(rs.stream.accel)
    config.enable_stream(rs.stream.gyro)
    try:
        profile = pipeline.start(config)
    except RuntimeError as exc:
        sys.exit(f"cannot open the camera ({exc}). Is a launch file or viewer using it?")
    try:
        align = rs.align(rs.stream.color)
        scale = profile.get_device().first_depth_sensor().get_depth_scale()
        depth, accel, gyro, colour = [], [], [], None
        for i in range(30 + frames):                 # the first second settles the exposure
            frame = pipeline.wait_for_frames()
            if i < 30:
                continue
            for stream, samples in ((rs.stream.accel, accel), (rs.stream.gyro, gyro)):
                m = frame.first(stream).as_motion_frame().get_motion_data()
                samples.append((m.x, m.y, m.z))
            frame = align.process(frame)
            depth.append(np.asanyarray(frame.get_depth_frame().get_data()).copy())
            colour = np.asanyarray(frame.get_color_frame().get_data()).copy()
        stream = profile.get_stream(rs.stream.color)
        k = stream.as_video_stream_profile().get_intrinsics()
        turn = profile.get_stream(rs.stream.accel).get_extrinsics_to(stream).rotation
    finally:
        pipeline.stop()

    accel, gyro = np.array(accel), np.array(gyro)
    if accel.std(axis=0).max() > MAX_ACCEL_STD or gyro.std(axis=0).max() > MAX_GYRO_STD:
        sys.exit("the camera moved during the measurement; stand still and run it again")
    depth = np.array(depth, np.float32) * scale
    depth[depth == 0] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)          # all-NaN pixels
        median = np.nanmedian(depth, axis=0)
    median[np.isfinite(depth).mean(axis=0) < 0.5] = np.nan       # flickering returns are edges
    up = np.array(turn).reshape(3, 3).T @ accel.mean(axis=0)     # at rest it reads +g, upward
    return colour, median, up / np.linalg.norm(up), (k.fx, k.fy, k.ppx, k.ppy)


def level_points(depth, up, intrinsics):
    """Depth image -> HxWx3 level points: x forward, y left, z up, camera at the origin."""
    fx, fy, cx, cy = intrinsics
    v, u = np.mgrid[:depth.shape[0], :depth.shape[1]]
    body = np.stack([depth, -(u - cx) * depth / fx, -(v - cy) * depth / fy], axis=-1)
    return body @ level_rotation((up[2], -up[0], -up[1])).T


def find_limestone(colour, model):
    import cv2

    from excavator_perception.trt_seg import YoloSegTRT

    path = Path(model).expanduser()
    if not path.is_file():
        sys.exit(f"no limestone model at {path} (--model)")
    # 0.05 for the same reason as limestone_monitor: the arm in view splits the gravel.
    seg = YoloSegTRT(str(path), conf=0.05)
    mask = seg.union_mask(seg(colour), colour.shape[:2])
    # The outline of the arm mixes arm and gravel; keep clear of it.
    return cv2.erode(mask.astype(np.uint8), np.ones((11, 11), np.uint8)).astype(bool)


def draw(path, colour, limestone, hm, piles, title, subtitle):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, ListedColormap
    from matplotlib.patches import Patch

    ink, faint, grid = "#191919", "#666666", "#e7e7e7"
    # Two hues about a neutral bed: red stands above it, blue lies below.
    heat = LinearSegmentedColormap.from_list("bed", ["#257de0", "#efefef", "#ec4647"])
    plt.rcParams.update({"font.size": 10, "text.color": ink, "axes.labelcolor": faint,
                         "xtick.color": faint, "ytick.color": faint, "axes.edgecolor": grid})
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(13, 6.4), gridspec_kw={"width_ratios": [1.25, 1]})
    fig.subplots_adjust(left=0.02, right=0.93, top=0.84, bottom=0.14, wspace=0.12)
    fig.text(0.02, 0.945, title, fontsize=15, weight="bold")
    fig.text(0.02, 0.9, subtitle, color=faint)

    left.imshow(colour[:, :, ::-1])
    left.contour(limestone, [0.5], colors="#ffffff", linewidths=1.2)
    left.set_axis_off()
    left.set_title("Camera view, limestone outlined", loc="left", fontsize=10, color=faint)

    # Forward is up and left is left, as seen from the seat.
    nx, ny = hm.height.shape
    extent = [hm.y0, hm.y0 + ny * hm.resolution, hm.x0, hm.x0 + nx * hm.resolution]
    other = np.isfinite(hm.height) & ~hm.limestone
    right.imshow(np.where(other, 1.0, np.nan), origin="lower", extent=extent,
                 cmap=ListedColormap(["#9c9c9c"]), interpolation="nearest")
    rock = np.where(hm.limestone, hm.height, np.nan) * 100
    limit = max(10.0, math.ceil(np.nanpercentile(np.abs(rock), 99.5)))
    image = right.imshow(rock, origin="lower", extent=extent, cmap=heat, vmin=-limit, vmax=limit,
                         interpolation="nearest")
    ys = hm.y0 + (np.arange(ny) + 0.5) * hm.resolution
    xs = hm.x0 + (np.arange(nx) + 0.5) * hm.resolution
    for i, pile in enumerate(piles, 1):
        right.contour(ys, xs, pile.cells, [0.5], colors=ink, linewidths=1)
        right.annotate(f"{i}", (pile.y, pile.x), ha="center", va="center", weight="bold",
                       bbox={"boxstyle": "circle,pad=0.25", "fc": "#ffffff", "ec": ink, "lw": 0.8})
    right.plot(0, 0, marker="^", color=ink, markersize=9, clip_on=False)
    right.annotate("camera", (0, 0), xytext=(10, -3), textcoords="offset points", color=faint)
    right.set_xlim(-hm.y0, hm.y0)
    right.set_ylim(-0.08, extent[3])
    right.set_aspect("equal")
    right.set_xlabel("left   <   metres   >   right")
    right.xaxis.set_major_formatter(lambda value, _: f"{abs(value):g}")
    right.set_ylabel("metres ahead")
    right.grid(color=grid, linewidth=0.6)
    right.set_axisbelow(True)
    for side in ("top", "right"):
        right.spines[side].set_visible(False)
    right.set_title("From above", loc="left", fontsize=10, color=faint)
    right.legend(handles=[Patch(fc="#9c9c9c", label="not limestone"),
                          Patch(fc="#ffffff", ec="#9c9c9c", label="not seen")],
                 loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=2, frameon=False, fontsize=9)
    bar = fig.colorbar(image, ax=right, fraction=0.045, pad=0.03)
    bar.set_label("cm above (+) or below (-) the bed")
    bar.outline.set_visible(False)
    fig.savefig(path, dpi=110, facecolor="#ffffff")
    plt.close(fig)


def report(hm, piles, density):
    """The lines to print, and whether the bed looks like the bed."""
    z0, sx, sy = hm.bed
    seen = hm.limestone.mean()
    lines = [f"bed: {-z0:.2f} m below the camera, sloping {math.degrees(math.atan(sx)):+.1f} deg "
             f"forward and {math.degrees(math.atan(sy)):+.1f} deg to the left; "
             f"limestone seen in {seen:.0%} of the grid"]
    ok = abs(-z0 - CAMERA_HEIGHT_M) <= BED_TOLERANCE_M
    if not ok:
        lines.append(f"WARNING: the bed should be about {CAMERA_HEIGHT_M:.2f} m below the camera. "
                     "The pile may fill the view, so heights and volume are not to be trusted; "
                     "back up until there is flat gravel around it.")
    for i, p in enumerate(piles, 1):
        side = "left" if p.y >= 0 else "right"
        lines.append(f"pile {i}: at least {p.volume * 1000:.1f} L (~{p.volume * density * 1000:.0f} kg), "
                     f"{p.peak * 100:.0f} cm high, {p.area:.2f} m^2, "
                     f"{p.x:.2f} m ahead and {abs(p.y):.2f} m {side}")
    if piles:
        lines.append("only the near side is visible: a pile shaped alike on both sides holds about twice that")
    else:
        lines.append("no pile: nothing stands more than 5 cm above the bed")
    return lines, ok


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, help="path without extension (default ~/maps/piles/<time>)")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--reach", type=float, default=2.5, help="furthest metres ahead (default 2.5)")
    parser.add_argument("--resolution", type=float, default=0.03, help="metres per cell (default 0.03)")
    parser.add_argument("--density", type=float, default=1.5,
                        help="t/m^3 of loose limestone (default 1.5, as in measure_load.py)")
    args = parser.parse_args(argv)

    print("measuring: hold still")
    colour, depth, up, intrinsics = capture()
    limestone = find_limestone(colour, args.model)
    points = level_points(depth, up, intrinsics)
    try:
        hm = build(points.reshape(-1, 3), limestone.ravel(), args.resolution, (0.35, args.reach))
    except ValueError as exc:
        sys.exit(f"no height map: {exc}")
    piles = find_piles(hm)
    roll, pitch = roll_pitch((up[2], -up[0], -up[1]))
    lines, ok = report(hm, piles, args.density)
    print("\n".join(lines))

    stamp = time.strftime("%Y-%m-%d_%H%M%S")
    out = (args.out or Path.home() / "maps" / "piles" / stamp).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    image, data = Path(f"{out}.png"), Path(f"{out}.npz")
    title = (f"Biggest pile: at least {piles[0].volume * 1000:.1f} L, {piles[0].peak * 100:.0f} cm high"
             if piles else "No pile above 5 cm")
    draw(image, colour, limestone, hm, piles, title if ok else title + "  (bed uncertain)",
         f"{time.strftime('%Y-%m-%d %H:%M')}, one view, visible side only; camera pitched "
         f"{math.degrees(pitch):.1f} deg down")
    np.savez_compressed(data, height=hm.height.astype(np.float32), limestone=hm.limestone,
                        resolution=hm.resolution, x0=hm.x0, y0=hm.y0, bed=hm.bed,
                        camera_tilt=(roll, pitch),
                        piles=np.array([(p.volume, p.area, p.peak, p.x, p.y) for p in piles]))
    print(f"saved {image} and {data.name} ({data.stat().st_size / 1000:.0f} KB)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
