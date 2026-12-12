# Occupancy map builder

`occupancy_map.py` builds a nav2-compatible 2D occupancy grid **by hand**, in
metres — no SLAM, no ROS, no camera. For a site whose boundaries you already
know, this is faster and more accurate than driving `slam_toolbox` around it:
SLAM adds scan noise to walls that are actually perfectly straight.

```bash
# quick start: a bordered rectangle at your known site dimensions
python3 tools/mapping/occupancy_map.py 20 15 ~/maps/pit_map --resolution 0.1

# then drive it
ros2 launch excavator_bringup navigation.launch.py map:=~/maps/pit_map.yaml
```

## Drawing something more than a rectangle

```python
from occupancy_map import OccupancyMap

m = OccupancyMap(width_m=20.0, height_m=15.0, resolution=0.1)
m.mark_free_rect(0, 0, 20, 15)          # interior is drivable
m.add_border_wall(0.3)                  # the site's known perimeter
m.add_rect_obstacle(x=8, y=6, w=2, h=1.5)   # a fixed pile or structure
m.add_circle_obstacle(cx=15, cy=3, radius_m=1.0)   # a support column
m.add_line_obstacle(0, 10, 12, 14, thickness_m=0.3)  # an angled boundary

print(m.preview())          # ASCII check before saving -- do this every time
m.save("~/maps/pit_map")    # writes pit_map.yaml + pit_map.pgm
```

Everything is in **metres**, in the same `+x forward, +y left` frame as the
rest of this repo. Never pass pixel indices — that is the whole point of not
hand-editing a `.pgm` with a paint program and hoping the scale lines up.

## Editing the image directly

`--format png` writes a PNG instead of PGM, which opens in any normal image
editor for detail a few `add_rect_obstacle` calls can't express — black
(0,0,0) is occupied, white (255,255,255) is free, mid-grey (205,205,205) is
unknown. Re-load and check with `preview()` before trusting it; a stray
anti-aliased edge from a paint tool can leave pixels at ambiguous grey values
that fall on the wrong side of `occupied_thresh`/`free_thresh` in the YAML.

## Getting the map from your laptop instead

If the site is irregular enough that hand-drawing is more trouble than it's
worth, run `slam_toolbox` on a laptop (far more spare compute than the
Jetson) instead of on the machine itself:

```bash
# on the laptop, with a depth/lidar source and odometry available
ros2 launch slam_toolbox online_async_launch.py
ros2 run nav2_map_server map_saver_cli -f ~/pit_map
# copy pit_map.yaml + pit_map.pgm to the Jetson's ~/maps/
```

Either path produces the same `.yaml` + `.pgm` pair `navigation.launch.py`
expects. The point of both is the same: pay the SLAM cost once, somewhere
compute is cheap, and never run it on the Jetson during normal operation.

## Why this saves compute on the Jetson

`mapping.launch.py` runs `slam_toolbox` continuously: scan matching every
frame, pose-graph optimisation, loop closure. Supplying the map yourself
skips all of it — `navigation.launch.py` only ever needs **AMCL**, a particle
filter comparing the current scan against a map that never changes. No graph
optimisation, no loop closure, no continuous scan matching.

The depth sensor's job doesn't change: `proximity_monitor` and the nav2
height-banded costmap still watch for whatever the static map can't know
about — something that moved into the site since the map was drawn. The
static map handles known, fixed geometry; the live sensor handles what's
different right now. That split is what "2.5D" means here in practice.

## Sweep map: one parked spot, the cab turning the camera

`sweep_map.py` maps from where the machine stands, without driving. The camera
rides on the cab, so the swingdrive turns it. The machine does not move, so
there is nothing for SLAM to estimate: the parked spot is the map's origin,
`+x` is the chassis front, and TF gets the camera's angle from the swing encoder.

```bash
# Stop excavator_teleop and any other launch first: one owner of /dev/ttyUSB0.
ros2 launch excavator_bringup sweep_mapping.launch.py     # camera, TF, full-circle /scan; drives nothing
python3 tools/mapping/sweep_map.py --plan                 # list the stops; nothing moves
python3 tools/mapping/sweep_map.py --size 0.148           # SWINGS THE CAB, then writes ~/maps/sweep/
```

- **The sweep.** By default it covers 300 deg of swing, centred in
  `drive_config.SWING_LIMITS_COUNTS`, in 20 deg steps, with 1 s to settle and 3 s
  recorded at each stop. With the camera's ~69 deg that closes the circle. If the
  limits are narrower, it uses all of them and says how much stays unknown. It
  starts at the nearer end and returns the cab to where it started.
- **Stopping.** Ctrl-C, or a cab that stops short, holds the cab where it is and
  writes nothing. The files are written before the cab heads back, so a Ctrl-C on
  the way back loses nothing.
- **Output** in `~/maps/sweep/`: `map.pgm`/`map.yaml` (for `navigation.launch.py
  map:=`), `aruco_map.yaml`, and `sweep.yaml` (stops, measured angles, rays, markers).
  All are rewritten together, because a sweep from another spot is another frame.
- **Watching it.** `/sweep_map` (OccupancyGrid in `base_footprint`) shows the map
  building in RViz.
- **Dry run.** `sweep_mapping.launch.py joint_mode:=simulate` moves nothing, and TF
  pretends the cab turned. It tests the pipeline, but the map is the same view
  pasted at every angle.

**What it sees.** Only what slam_toolbox sees: the `/scan` band, 0.60-2.0 m above
the floor, out to 8 m. Every ray starts from this one spot, so anything behind
something stays unknown, and a beam that returned nothing clears nothing. The
grid uses slam_toolbox's counting rule, so walls come out alike in both maps.
`/scan` covers the full circle only in this launch file
(`scan_angle_min`/`scan_angle_max`). The usual forward half loses the camera once
the cab swings past ~50 deg.

**Markers from one spot.** The sweep surveys markers with the same code and gates
as `tools/navigation/aruco_survey.py`. The two stops a marker needs are two swing
angles. They check the camera mount and the swing encoder, but they see the marker
from the same place. So a marker is surveyed only if, from the parked spot, it is:
- 25-60 deg off head-on
- within ~2 m (a 15 cm marker must be 60 px across)

On 2026-12-12 a dry run from where the machine was then parked saw markers 0 and 1
at 4.4-4.7 m, 29-35 px across: too far to survey from there.

## Aligning a sweep map with the slam_toolbox map

AMCL does not make maps: slam_toolbox does, and AMCL then localises on the saved
map. The marker survey uses that localisation. Markers surveyed in both maps tie
the sweep map into the big one:

```bash
# 1. Build the big map (driving), then survey markers on it with AMCL. Include at
#    least two of the sweep's markers, ideally 3+ spread a few metres apart.
ros2 launch excavator_bringup nav2_mapping.launch.py        # see tools/navigation/README.md
ros2 launch excavator_bringup navigation.launch.py
python3 tools/navigation/aruco_survey.py --size 0.148

# 2. Fit the sweep into it. This reports only and writes nothing...
python3 tools/mapping/align_maps.py ~/maps/sweep/aruco_map.yaml ~/maps/aruco_map.yaml \
    --overlay ~/maps/sweep/align.png
# 3. ...until you ask: add the markers only the sweep saw (old file kept as .bak),
#    and waypoints saved on the sweep map.
python3 tools/mapping/align_maps.py ~/maps/sweep/aruco_map.yaml ~/maps/aruco_map.yaml \
    --out ~/maps/aruco_map.yaml \
    --waypoints ~/maps/sweep/waypoints.yaml --waypoints-out ~/maps/waypoints.yaml
```

The transform (x, y, yaw) is fitted to the shared markers' positions; their yaws
and heights are checks. The two grids stay separate files. The overlay draws the
sweep's walls in red over the big map, and the walls lining up is the check that
both surveys could not share a mistake. Nothing is written if:

- fewer than 2 markers are shared, or they are too close together to fix the
  rotation to 3 deg (about 1 m apart for two markers)
- a shared marker is more than 15 cm, 6 deg or 8 cm of height from where the fit
  puts it: it moved, one survey was bad, or two prints share an id

A marker only the sweep saw is carried into the big map only if its estimated
error there is under 15 cm, half the 0.30 m at which `aruco_localizer` re-seeds
AMCL. A wrong marker would re-seed AMCL to the wrong place again and again. Error
grows with distance from the shared markers, so far ones are refused. Survey
those on the big map instead (`aruco_survey.py --ids N`). Waypoints are goals, not
references: all of them are carried, with their estimated error, and an existing
name is never overwritten.

## Nav2 map format, in case you're debugging by hand

```
image: pit_map.pgm
resolution: 0.1          # metres per pixel
origin: [0.0, 0.0, 0.0]  # world (x, y, yaw) of the image's BOTTOM-LEFT pixel
negate: 0
occupied_thresh: 0.65
free_thresh: 0.196
```

Image row 0 is the **top** of the map (largest y) — `OccupancyMap` handles
that flip internally so every method here takes plain metre coordinates with
+y up. Getting this backwards by hand is the classic way a map opens fine in
an image viewer but drives mirrored in nav2.

## Tests

```bash
python3 -m pytest tools/mapping/ -q
```

No ROS required. `test_align_maps.py` covers the alignment and every refusal
above; `test_sweep_map.py` (in excavator_perception) the sweep grid.

For `occupancy_map.py`, worth knowing: an earlier version of this file had
a real fencepost bug — a 0.5 m border wall came out 2 pixels wide on one side
and 1 pixel wide on the other, because the two edges of a rectangle were
located by converting independent corner points through a rounding
conversion rather than treating each axis as one continuous span. The tests
for exact pixel counts and border symmetry are pinned to that failure mode.
The fix, plus a live load through nav2's actual `map_server` node (lifecycle
`configure`/`activate`, both succeeded, `Read map ... 20 X 12 map @ 0.5
m/cell`), is what the current geometry is checked against.
