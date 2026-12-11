# Depth pipeline (terminal)

`depth_cli.py` reads the RealSense D435i and reports distances as text. No ROS,
no OpenCV, no X server — it runs over SSH on the Orin, and answers "is the
camera actually seeing the face?" For "is SLAM converging?", use
`ros2 launch excavator_bringup mapping.launch.py` instead.

```bash
source ~/ros2_ws/install/setup.bash     # for pyrealsense2

python3 tools/perception/depth_cli.py list            # enumerate cameras
python3 tools/perception/depth_cli.py view            # live ASCII heatmap
python3 tools/perception/depth_cli.py stats           # coverage + percentiles
python3 tools/perception/depth_cli.py probe           # 3x3 grid of distances
python3 tools/perception/depth_cli.py center          # live distance dead ahead
python3 tools/perception/depth_cli.py slice --units cm  # face profile
python3 tools/perception/depth_cli.py record out.bag --seconds 10
python3 tools/perception/depth_cli.py view --replay out.bag
```

| Command | Use it for |
| ------- | ---------- |
| `list` | First thing to run when something is off. Confirms USB3 and firmware. |
| `view` | Is the camera pointed at the right thing? Warm = close, cool = far, blank = no return. |
| `stats` | Numbers to paste into a bug report. Low coverage means a dark or glossy surface. |
| `probe` | Point at a wall, tape-measure it, compare. Catches a units or depth-scale error before it reaches the IK solver. |
| `slice` | The dig-relevant one: nearest surface per column across a horizontal band, deprojected to metric points. `--units cm` matches the kinematics solver. |
| `center` | Live distance straight ahead. Hold something in front of the lens and read the number. |
| `record` | Capture a `.bag` so a field problem can be replayed at a desk. |

## Where is "straight ahead"?

The depth stream's optical centre on this camera is pixel **(319.2, 242.3)** of
640x480 — within a pixel of the geometric middle, so the middle of the frame
*is* the optical axis. Deprojecting the image centre at 1 m lands within 6 mm
of zero.

| command | where the centre is |
| ------- | ------------------- |
| `center` | the whole output — a patch at the optical centre |
| `probe` | the **middle cell** of the 3x3 grid |
| `view` | the middle of the ASCII grid |
| `slice` | the column where the printed `x` is nearest zero |

Coordinates are the **optical frame**: `x` right, `y` down, `z` forward, all
from the lens. So `z` is the distance you care about, and `x`/`y` near zero
confirm you are reading the centre rather than straddling an edge.

To sanity-check the camera, hold a flat object in front of the lens and run:

```bash
python3 tools/perception/depth_cli.py center
```

Then tape-measure it. Remember the D435i sees nothing closer than ~0.3 m, so
measure at 0.5 m or more — a hand pressed against the lens reads as no return,
not as zero.

One physical note: depth originates at the **left infrared imager**, not the
colour lens in the middle of the camera. At arm's length that ~2 cm offset does
not matter; for calibrating the arm it does.

## Low coverage is usually a distant scene, not a broken camera

`stats` reporting 10-20% coverage looks alarming and generally is not. The
threshold filter drops everything outside 0.3-8 m, and in a large space most
of the scene is beyond that. Measured on one indoor scene:

| range | share of raw returns |
| ----- | -------------------- |
| below 0.3 m | 13% (noise -- the D435i cannot see this close) |
| 0.3-8 m | 41% (kept) |
| beyond 8 m | 43% (dropped) |

Raw coverage was 70%. Widen the window to see what is really out there:

```bash
python3 tools/perception/depth_cli.py stats --once --max-range 16
```

librealsense caps the filter at 16 m; asking for more prints a note and uses
16. Keep the *default* at 8 m — it matches `sensors.launch.py`, and the two
disagreeing would mean the costmap and this tool see different worlds.

## Notes

**Zero is not a distance.** A zero in a z16 frame means *no measurement*.
`as_metres` turns those into NaN — letting them through as `0.0` makes naive
nearest-distance code report a surface pressed against the lens.

**Hole filling is deliberately off.** It invents surfaces, and a dig target
invented out of a hole in a limestone face is worse than no target at all.

**Filter order matters.** Spatial and temporal filters operate on disparity,
not depth, so they sit inside the disparity transform pair. Getting that
backwards is the usual reason filtering makes depth worse.

**`slice` output is in the optical frame** (+x right, +y down, +z forward).
Transforming into `arm_base_frame` is the caller's job — the TF tree in
`excavator_description` is what does it.

`RANGE_MIN_M` / `RANGE_MAX_M` must stay in step with `sensors.launch.py`, or
this tool and the nav2 costmap will disagree about what the camera can see.

## Tests

```bash
python3 -m pytest tools/perception/ -q
```

Nine tests, no camera required — they run on synthetic z16 frames. The parts
most likely to be wrong (unit conversion, invalid pixels, nearest-surface
selection) are exactly the parts that need no hardware.

## Is the bucket empty?

`bucket_fill.py` answers that from depth alone. It does not compute where the
bucket tip is (that needs the camera mount measured and the bucket calibration
settled). It teaches by example instead: the actuators land in the same place
for the same command, so the bucket shows up at the same pixels each time.

```bash
python3 tools/actuators/actuator_teleop.py          # jog until the camera sees the bucket; empty it
python3 tools/perception/bucket_fill.py teach       # saves bucket_reference.npz with the pose
python3 tools/perception/bucket_fill.py check --verbose  # EMPTY near 0%; add material, expect LOADED
python3 tools/actuators/dig_cycle.py --check-fill   # re-digs instead of dumping an empty bucket
```

Material can only bring a surface *nearer*. A pixel counts once it is 2 cm
nearer than the empty reference, and 10% of the region makes the bucket LOADED.
Missing depth (material inside the ~0.3 m minimum range, dust, glare) and
surfaces that moved *farther* (the arm is not at the taught pose) give UNKNOWN,
never EMPTY. Teach again whenever the camera mount, swing angle or bucket changes.

## ArUco marker localisation

Markers at surveyed positions give the machine an absolute fix whenever one is
in view: `excavator_perception/aruco_localizer` turns a camera frame into the
pose of `base_footprint` in the map, and logs where the other markers are
relative to the robot.

```bash
python3 tools/perception/make_aruco_markers.py --out ~/markers    # print at 100%, measure
python3 tools/navigation/aruco_survey.py --size 0.148             # the machine measures where they are
ros2 launch excavator_bringup navigation.launch.py aruco:=true    # AMCL re-seeded from them
```

The whole pipeline -- hanging height, how to survey, what the errors mean -- is
in [tools/navigation/README.md](../navigation/README.md#aruco-markers).
Positions must be in the **navigation map's frame** (the saved slam_toolbox
map), not a tape-measure origin of your choosing, which is why the survey
measures them from the AMCL-localised machine. The package's
`config/aruco_map.yaml` is a made-up example (`placeholder: true`).

What decides accuracy, measured in simulation with 0.5 px corner noise:

| view | position error |
| ---- | -------------- |
| 3 markers at ~4 m | ~1-2 cm, 0.2 deg |
| 1 marker, 1 m, 45 deg off head-on | ~2 cm |
| 1 marker, head-on, 1.5 m | ~30 cm p95 -- rejected |
| 1 marker, 15 cm, 2.5 m | mirror flips of metres -- rejected |

A lone marker head-on is the worst case: the robot can orbit around it while
turning to keep it centred, and the image barely changes. So the localizer
only trusts a single marker that is >= 60 px across and seen >= 25 deg off
head-on, and every fix must pass a sigma gate from its own Jacobian. In a
random-pose simulation over a 6 x 4 m pit, no accepted fix was off by more than
10 cm. Practical consequences: **put markers in corners, angled in** (two walls
in one view), make them big (15 cm -> 30 cm doubled usable fixes), and expect
to see two at once.

Logged rejections say why (`single marker only 45px across`, `seen 8deg off
head-on`, `reprojection 34px` -- that last one means the map's height/size/yaw
for that marker is wrong, or the URDF camera mount is).

# Height map of the pile

```bash
python3 tools/perception/pile_map.py                    # ~/maps/piles/<time>.png and .npz
python3 tools/perception/pile_map.py --out /tmp/before  # choose the name
python3 tools/perception/pile_map.py --reach 2.0 --resolution 0.02 --density 1.6
```

One standing view, no ROS, nothing moves. Depth is averaged over a second, leveled with the
accelerometer, masked with the limestone model and gridded. It exits with 1 and a warning if
the bed it found is not about 0.19 m below the camera, which usually means the pile fills
the view: back up until there is flat gravel around it.

The `.npz` holds `height` (metres above the bed, NaN = not seen), `limestone`, `resolution`,
`x0`, `y0` and `piles` (volume, area, peak, x, y). Grid index `[i, j]` is
`x = x0 + (i + 0.5) * resolution` ahead and `y = y0 + (j + 0.5) * resolution` left of the camera.

The maths is in `excavator_perception/height_map.py`.
