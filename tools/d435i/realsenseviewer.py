import time

import cv2
import numpy as np
import pyrealsense2 as rs
from ultralytics import YOLO

WIDTH, HEIGHT, FPS = 640, 480, 30
MODEL_PATH = "runs/segment/runs/limestone-seg-v6-ft-2/weights/best.pt"
CONF = 0.6  # minimum detection confidence

model = YOLO(MODEL_PATH)

# Configure color + depth streams
pipeline = rs.pipeline()
config = rs.config()
config.enable_stream(rs.stream.color, WIDTH, HEIGHT, rs.format.bgr8, FPS)
config.enable_stream(rs.stream.depth, WIDTH, HEIGHT, rs.format.z16, FPS)
profile = pipeline.start(config)

device = profile.get_device()
print("Connected:", device.get_info(rs.camera_info.name),
      "| Serial:", device.get_info(rs.camera_info.serial_number),
      "| USB:", device.get_info(rs.camera_info.usb_type_descriptor))

depth_scale = device.first_depth_sensor().get_depth_scale()  # raw units -> meters

# Align depth to the color image so pixels match between the two views
align = rs.align(rs.stream.color)

# Filters that clean up depth noise and holes
spatial = rs.spatial_filter()
temporal = rs.temporal_filter()
hole_filling = rs.hole_filling_filter()
colorizer = rs.colorizer()  # turns depth into a color map

mouse = [WIDTH // 2, HEIGHT // 2]

def on_mouse(event, x, y, flags, param):
    mouse[0], mouse[1] = x % WIDTH, y  # works on both halves of the window

def box_distance(depth_raw, x1, y1, x2, y2):
    """Median depth (m) of the box's central half; edges often hit the background."""
    w, h = x2 - x1, y2 - y1
    roi = depth_raw[y1 + h // 4:y2 - h // 4, x1 + w // 4:x2 - w // 4]
    valid = roi[roi > 0]
    return float(np.median(valid)) * depth_scale if valid.size else 0.0

def mask_distance(depth_raw, mask):
    """Median depth (m) over the segmented pixels only."""
    valid = depth_raw[(mask > 0) & (depth_raw > 0)]
    return float(np.median(valid)) * depth_scale if valid.size else 0.0

def bucket_depth_view(depth_raw, mask):
    """Colorize depth only inside the mask, stretched to the bucket's own depth range."""
    view = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
    inside = (mask > 0) & (depth_raw > 0)
    if inside.any():
        lo, hi = np.percentile(depth_raw[inside], (2, 98))
        norm = np.clip((depth_raw.astype(np.float32) - lo) / max(hi - lo, 1) * 255, 0, 255)
        heat = cv2.applyColorMap(norm.astype(np.uint8), cv2.COLORMAP_TURBO)
        view[inside] = heat[inside]
    return view

cv2.namedWindow("RealSense", cv2.WINDOW_AUTOSIZE)
cv2.setMouseCallback("RealSense", on_mouse)

use_filters = True
use_detection = True
bucket_only = True   # right panel: depth only on the segmented bucket
prev = time.time()

try:
    while True:
        frames = align.process(pipeline.wait_for_frames())
        color_frame = frames.get_color_frame()
        depth_frame = frames.get_depth_frame()
        if not color_frame or not depth_frame:
            continue

        if use_filters:
            depth_frame = spatial.process(depth_frame)
            depth_frame = temporal.process(depth_frame)
            depth_frame = hole_filling.process(depth_frame).as_depth_frame()

        color = np.asanyarray(color_frame.get_data())
        depth_raw = np.asanyarray(depth_frame.get_data())
        depth_color = np.asanyarray(colorizer.colorize(depth_frame).get_data())

        # Detect + segment buckets on the clean color image (before anything is drawn on it)
        detections = []   # (outline or None, box, label)
        bucket_mask = np.zeros((HEIGHT, WIDTH), np.uint8)
        if use_detection:
            result = model.predict(color, conf=CONF, device=0, verbose=False)[0]
            outlines = result.masks.xy if result.masks is not None else [None] * len(result.boxes)
            for box, outline in zip(result.boxes, outlines):
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                name = model.names[int(box.cls[0])]
                if outline is not None and len(outline) >= 3:
                    outline = outline.astype(np.int32)
                    obj = np.zeros_like(bucket_mask)
                    cv2.fillPoly(obj, [outline], 1)
                    bucket_mask |= obj
                    d = mask_distance(depth_raw, obj)
                else:
                    outline = None
                    d = box_distance(depth_raw, x1, y1, x2, y2)
                text = f"{name} {conf:.2f}  {d:.2f} m" if d > 0 else f"{name} {conf:.2f}  no depth"
                detections.append((outline, (x1, y1, x2, y2), text))

            if bucket_only:
                depth_color = bucket_depth_view(depth_raw, bucket_mask)

            # Tint the segmented pixels on the color image
            tint = color.copy()
            tint[bucket_mask > 0] = (0, 165, 255)
            color = cv2.addWeighted(tint, 0.35, color, 0.65, 0)

        for outline, (x1, y1, x2, y2), text in detections:
            for img in (color, depth_color):
                if outline is not None:
                    cv2.polylines(img, [outline], True, (0, 165, 255), 2)
                else:
                    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 165, 255), 2)
                cv2.putText(img, text, (x1, max(y1 - 8, 15)), cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, (0, 165, 255), 2)

        # Distance at the mouse position
        x, y = mouse
        dist = depth_raw[y, x] * depth_scale
        label = f"{dist:.3f} m" if dist > 0 else "no depth"
        for img in (color, depth_color):
            cv2.drawMarker(img, (x, y), (255, 255, 255), cv2.MARKER_CROSS, 20, 2)
            cv2.putText(img, label, (x + 10, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        now = time.time()
        fps = 1.0 / (now - prev)
        prev = now
        cv2.putText(color, f"FPS: {fps:.1f}  filters: {'on' if use_filters else 'off'}"
                           f"  detect: {'on' if use_detection else 'off'}"
                           f"  depth: {'bucket' if bucket_only else 'full'}",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        view = np.hstack((color, depth_color))
        cv2.imshow("RealSense", view)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):          # q or Esc: quit
            break
        elif key == ord("f"):              # f: toggle depth filters
            use_filters = not use_filters
        elif key == ord("d"):              # d: toggle detection
            use_detection = not use_detection
        elif key == ord("b"):              # b: bucket-only depth vs full depth
            bucket_only = not bucket_only
        elif key == ord("s"):              # s: save snapshot
            stamp = time.strftime("%Y%m%d_%H%M%S")
            cv2.imwrite(f"color_{stamp}.png", np.asanyarray(color_frame.get_data()))
            np.save(f"depth_{stamp}.npy", depth_raw)  # raw depth, multiply by depth_scale for meters
            print("Saved", stamp)
finally:
    pipeline.stop()
    cv2.destroyAllWindows()
