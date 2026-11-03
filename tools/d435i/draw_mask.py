"""Draw the bucket mask by hand and record the empty-bucket depth reference.

Put the bucket in the carry pose, then:
  space      freeze / unfreeze the frame
  left click add a corner of the bucket outline (on a frozen frame)
  z          undo last corner
  c          clear all corners
  enter      save bucket_mask.png (white = bucket)
  r          record empty reference: average N_REF depth frames -> empty_reference.npy (meters)
  q / esc    quit
"""
import cv2
import numpy as np
import pyrealsense2 as rs

WIDTH, HEIGHT, FPS = 640, 480, 30   # must match the resolution used when measuring
N_REF = 30
MASK_FILE = "bucket_mask.png"
REF_FILE = "empty_reference.npy"

pipeline = rs.pipeline()
config = rs.config()
config.enable_stream(rs.stream.color, WIDTH, HEIGHT, rs.format.bgr8, FPS)
config.enable_stream(rs.stream.depth, WIDTH, HEIGHT, rs.format.z16, FPS)
profile = pipeline.start(config)
depth_scale = profile.get_device().first_depth_sensor().get_depth_scale()
align = rs.align(rs.stream.color)

points = []
frozen = None


def on_mouse(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN and frozen is not None:
        points.append((x, y))


def record_reference():
    """Per-pixel mean of valid depth over N_REF frames (pixels with no depth stay 0)."""
    total = np.zeros((HEIGHT, WIDTH), np.float64)
    count = np.zeros((HEIGHT, WIDTH), np.int32)
    for _ in range(N_REF):
        depth = np.asanyarray(align.process(pipeline.wait_for_frames()).get_depth_frame().get_data())
        valid = depth > 0
        total[valid] += depth[valid]
        count[valid] += 1
    ref = np.where(count > N_REF // 2, total / np.maximum(count, 1), 0) * depth_scale
    np.save(REF_FILE, ref.astype(np.float32))
    print(f"Saved {REF_FILE} (median {np.median(ref[ref > 0]):.3f} m)")


cv2.namedWindow("Draw mask")
cv2.setMouseCallback("Draw mask", on_mouse)

try:
    while True:
        if frozen is None:
            frames = align.process(pipeline.wait_for_frames())
            color = np.asanyarray(frames.get_color_frame().get_data())
        else:
            color = frozen
        view = color.copy()

        if len(points) >= 3:
            overlay = view.copy()
            cv2.fillPoly(overlay, [np.array(points)], (0, 200, 0))
            view = cv2.addWeighted(overlay, 0.35, view, 0.65, 0)
        if points:
            cv2.polylines(view, [np.array(points)], len(points) >= 3, (0, 255, 0), 2)
            for p in points:
                cv2.circle(view, p, 4, (0, 0, 255), -1)

        status = "FROZEN - click bucket corners" if frozen is not None else "LIVE - space to freeze"
        cv2.putText(view, f"{status}  points: {len(points)}", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.imshow("Draw mask", view)

        key = cv2.waitKey(1) & 0xFF
        if key == ord(" "):
            frozen = None if frozen is not None else color.copy()
        elif key == ord("z") and points:
            points.pop()
        elif key == ord("c"):
            points.clear()
        elif key == 13:  # enter
            if len(points) < 3:
                print("Need at least 3 points")
                continue
            mask = np.zeros((HEIGHT, WIDTH), np.uint8)
            cv2.fillPoly(mask, [np.array(points)], 255)
            cv2.imwrite(MASK_FILE, mask)
            cv2.imwrite("bucket_mask_preview.png", view)
            print(f"Saved {MASK_FILE} ({np.count_nonzero(mask)} pixels)")
        elif key == ord("r"):
            print("Recording empty reference, keep the bucket still...")
            record_reference()
        elif key in (ord("q"), 27):
            break
finally:
    pipeline.stop()
    cv2.destroyAllWindows()
