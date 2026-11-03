"""Measure the limestone volume in the bucket by comparing depth against the empty reference.

Needs bucket_mask.png and empty_reference.npy from draw_mask.py, recorded at the same
carry pose and resolution. Put the bucket in the carry pose, then:
  m          measure: average N_MEASURE frames and print volume / weight
  r          re-record the empty reference (bucket must be empty)
  q / esc    quit
The window shows a live estimate (rolling average) with material thickness as a heatmap.
"""
from collections import deque

import cv2
import numpy as np
import pyrealsense2 as rs

WIDTH, HEIGHT, FPS = 640, 480, 30   # must match draw_mask.py
MASK_FILE = "bucket_mask.png"
REF_FILE = "empty_reference.npy"
N_MEASURE = 10        # frames averaged for one measurement
N_LIVE = 5            # frames in the rolling average for the live view
MIN_THICK = 0.005     # m; thinner than this is treated as depth noise, not material
MAX_THICK_VIEW = 0.10 # m; thickness that maps to the top of the heatmap
DENSITY = 1.5         # g/cm^3, loose crushed limestone; calibrate by weighing scoops


def measure_volume(cur, ref, mask, fx, fy):
    """Volume (m^3) between the empty surface and the current surface, inside the mask.

    cur, ref: depth in meters (0 = no data). Each pixel is a thin pyramid along its
    line of sight, so the volume between depths Z1 < Z2 is (Z2^3 - Z1^3) / (3 fx fy).
    That makes the result independent of the camera's tilt.
    Returns (volume_m3, thickness_map_m, material_mask).
    """
    valid = mask & (cur > 0) & (ref > 0)
    thick = np.where(valid, ref - cur, 0.0)
    material = thick > MIN_THICK
    volume = np.sum(np.where(material, (ref ** 3 - cur ** 3) / (3 * fx * fy), 0.0))
    return float(volume), thick, material


def average_depth(frames_list):
    """Per-pixel mean of valid depth (meters); pixels valid in under half the frames -> 0."""
    stack = np.stack(frames_list).astype(np.float64)
    valid = stack > 0
    count = valid.sum(axis=0)
    mean = np.where(count > 0, stack.sum(axis=0) / np.maximum(count, 1), 0)
    return np.where(count > len(frames_list) // 2, mean, 0) * depth_scale


mask = cv2.imread(MASK_FILE, cv2.IMREAD_GRAYSCALE)
if mask is None:
    raise SystemExit(f"{MASK_FILE} not found; run draw_mask.py first")
mask = mask > 0
ref = np.load(REF_FILE)
if mask.shape != (HEIGHT, WIDTH) or ref.shape != (HEIGHT, WIDTH):
    raise SystemExit("Mask/reference resolution doesn't match WIDTH x HEIGHT")

pipeline = rs.pipeline()
config = rs.config()
config.enable_stream(rs.stream.color, WIDTH, HEIGHT, rs.format.bgr8, FPS)
config.enable_stream(rs.stream.depth, WIDTH, HEIGHT, rs.format.z16, FPS)
profile = pipeline.start(config)
depth_scale = profile.get_device().first_depth_sensor().get_depth_scale()
align = rs.align(rs.stream.color)

# Depth is aligned to color, so the color intrinsics describe the depth pixels
intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
fx, fy = intr.fx, intr.fy

mask_outline, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
coverage_valid = np.count_nonzero(mask & (ref > 0)) / max(np.count_nonzero(mask), 1)
print(f"Mask {np.count_nonzero(mask)} px, reference valid on {coverage_valid:.0%} of it")

recent = deque(maxlen=N_LIVE)


def grab():
    frames = align.process(pipeline.wait_for_frames())
    color = np.asanyarray(frames.get_color_frame().get_data())
    depth = np.asanyarray(frames.get_depth_frame().get_data()).copy()
    return color, depth


try:
    while True:
        color, depth = grab()
        recent.append(depth)
        cur = average_depth(list(recent))
        vol, thick, material = measure_volume(cur, ref, mask, fx, fy)

        # Heatmap of material thickness inside the mask, blended over the color image
        view = color.copy()
        norm = np.clip(thick / MAX_THICK_VIEW * 255, 0, 255).astype(np.uint8)
        heat = cv2.applyColorMap(norm, cv2.COLORMAP_TURBO)
        view[material] = (0.4 * view[material] + 0.6 * heat[material]).astype(np.uint8)
        cv2.drawContours(view, mask_outline, -1, (255, 255, 255), 1)

        fill_pct = np.count_nonzero(material) / max(np.count_nonzero(mask), 1) * 100
        cv2.putText(view, f"{vol * 1e6:7.0f} cm3   {vol * 1e6 * DENSITY:7.0f} g   covered {fill_pct:3.0f}%",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.putText(view, "[m] measure  [r] new empty ref  [q] quit", (10, HEIGHT - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.imshow("Bucket load", view)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("m"):
            cur = average_depth([grab()[1] for _ in range(N_MEASURE)])
            vol, thick, material = measure_volume(cur, ref, mask, fx, fy)
            t = thick[material]
            print(f"Volume {vol * 1e6:.0f} cm3 | est. {vol * 1e6 * DENSITY:.0f} g | "
                  f"max thickness {t.max() * 100 if t.size else 0:.1f} cm | "
                  f"covered {np.count_nonzero(material) / np.count_nonzero(mask):.0%}")
        elif key == ord("r"):
            print("Recording empty reference, keep the bucket empty and still...")
            ref = average_depth([grab()[1] for _ in range(30)]).astype(np.float32)
            np.save(REF_FILE, ref)
            recent.clear()
            print(f"Saved {REF_FILE}")
        elif key in (ord("q"), 27):
            break
finally:
    pipeline.stop()
    cv2.destroyAllWindows()
