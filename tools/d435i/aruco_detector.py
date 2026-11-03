"""ArUco marker detector on the RealSense D435i: ID, 3D pose and distance for each marker.

  python aruco_detector.py              live detection
  python aruco_detector.py --make 0 1   save printable markers to markers/ (print at MARKER_SIZE)

Keys: q/esc quit, s save snapshot, p print poses to the terminal.
"""
import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import pyrealsense2 as rs

WIDTH, HEIGHT, FPS = 1280, 720, 30   # higher resolution = more accurate pose at a distance
DICT = cv2.aruco.DICT_4X4_50
MARKER_SIZE = 0.05                   # m, black square edge length as PRINTED; measure it with a ruler

dictionary = cv2.aruco.getPredefinedDictionary(DICT)


def make_markers(ids, px=600):
    """Save printable markers with a white border (needed for detection)."""
    out = Path(__file__).parent / "markers"
    out.mkdir(exist_ok=True)
    for i in ids:
        img = cv2.aruco.generateImageMarker(dictionary, i, px)
        img = cv2.copyMakeBorder(img, px // 6, px // 6, px // 6, px // 6, cv2.BORDER_CONSTANT, value=255)
        cv2.putText(img, f"ID {i}  4x4_50  black square = {MARKER_SIZE * 100:.0f} cm", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, 0, 2)
        cv2.imwrite(str(out / f"aruco_{i}.png"), img)
        print("Saved", out / f"aruco_{i}.png")


def marker_pose(corners, K, dist):
    """Pose of one marker (marker frame -> camera frame). Returns rvec, tvec (m)."""
    s = MARKER_SIZE / 2
    obj = np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]], np.float32)
    ok, rvec, tvec = cv2.solvePnP(obj, corners.reshape(4, 2), K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    return (rvec, tvec) if ok else (None, None)


def euler_deg(rvec):
    """Roll, pitch, yaw (deg) of the marker relative to the camera."""
    R, _ = cv2.Rodrigues(rvec)
    pitch = np.degrees(np.arcsin(-R[2, 0]))
    roll = np.degrees(np.arctan2(R[2, 1], R[2, 2]))
    yaw = np.degrees(np.arctan2(R[1, 0], R[0, 0]))
    return roll, pitch, yaw


def run():
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, WIDTH, HEIGHT, rs.format.bgr8, FPS)
    config.enable_stream(rs.stream.depth, WIDTH, HEIGHT, rs.format.z16, FPS)
    profile = pipeline.start(config)
    depth_scale = profile.get_device().first_depth_sensor().get_depth_scale()
    align = rs.align(rs.stream.color)

    intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
    K = np.array([[intr.fx, 0, intr.ppx], [0, intr.fy, intr.ppy], [0, 0, 1]], np.float64)
    dist = np.array(intr.coeffs, np.float64)

    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX   # sharper corners -> steadier pose
    detector = cv2.aruco.ArucoDetector(dictionary, params)

    prev = time.time()
    try:
        while True:
            frames = align.process(pipeline.wait_for_frames())
            color_frame, depth_frame = frames.get_color_frame(), frames.get_depth_frame()
            if not color_frame or not depth_frame:
                continue
            color = np.asanyarray(color_frame.get_data())
            depth = np.asanyarray(depth_frame.get_data())
            view = color.copy()

            corners, ids, _ = detector.detectMarkers(color)
            poses = []
            if ids is not None:
                cv2.aruco.drawDetectedMarkers(view, corners, ids)
                for c, i in zip(corners, ids.ravel()):
                    rvec, tvec = marker_pose(c, K, dist)
                    if rvec is None:
                        continue
                    cv2.drawFrameAxes(view, K, dist, rvec, tvec, MARKER_SIZE * 0.75, 2)

                    # Distance two ways: from the marker's size (pose) and from the depth camera
                    cx, cy = c.reshape(4, 2).mean(axis=0).astype(int)
                    patch = depth[max(cy - 3, 0):cy + 4, max(cx - 3, 0):cx + 4]
                    patch = patch[patch > 0]
                    d_depth = float(np.median(patch)) * depth_scale if patch.size else 0.0
                    t = tvec.ravel()
                    roll, pitch, yaw = euler_deg(rvec)
                    poses.append((i, t, (roll, pitch, yaw), d_depth))

                    lines = [f"ID {i}  pose z {t[2]:.3f} m  depth {d_depth:.3f} m",
                             f"x {t[0]:+.3f} y {t[1]:+.3f}  r/p/y {roll:+.0f} {pitch:+.0f} {yaw:+.0f}"]
                    for k, text in enumerate(lines):
                        cv2.putText(view, text, (cx + 15, cy - 10 + 22 * k), cv2.FONT_HERSHEY_SIMPLEX,
                                    0.6, (0, 255, 255), 2)

            now = time.time()
            fps, prev = 1.0 / (now - prev), now
            cv2.putText(view, f"FPS {fps:.1f}  markers {0 if ids is None else len(ids)}  "
                              f"size {MARKER_SIZE * 100:.1f} cm", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.imshow("ArUco", view)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord("p"):
                for i, t, (r, p, y), d in poses:
                    print(f"ID {i}: xyz {t.round(4)} m | roll {r:.1f} pitch {p:.1f} yaw {y:.1f} deg | depth {d:.3f} m")
            elif key == ord("s"):
                stamp = time.strftime("%Y%m%d_%H%M%S")
                cv2.imwrite(f"aruco_{stamp}.png", view)
                print("Saved", f"aruco_{stamp}.png")
    finally:
        pipeline.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--make", type=int, nargs="+", metavar="ID", help="save printable markers and exit")
    args = ap.parse_args()
    if args.make:
        make_markers(args.make)
    else:
        run()
