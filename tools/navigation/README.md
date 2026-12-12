# Navigation tools

Terminal tools for the nav2 launches in `excavator_bringup` (`navigation`, `nav2_mapping`):
send goals, save named waypoints, place AMCL, and check the camera mount the
costmaps depend on. No RViz needed.

| Script | What it does |
|---|---|
| `nav_goal.py` | Drive to `X Y [YAW_DEG]` or a saved waypoint; save/list waypoints; place AMCL |
| `check_floor.py` | Fits the floor in the point cloud and checks it sits at z = 0 in `base_footprint` |
| `aruco_survey.py` | Measures where each ArUco marker is in the map, from the localised machine |
| `waypoints.py` | ROS-free waypoint file and goal parsing, used by `nav_goal.py` |

## Bring-up order on the machine

```bash
# 1. Camera chain. If this fails, nav2 marks the floor as obstacles and plans nothing.
ros2 launch excavator_description description.launch.py &   # TF: the camera mount
ros2 launch excavator_bringup sensors.launch.py &             # the camera: check_floor needs its cloud
python3 tools/navigation/check_floor.py

# 2. Dry run: the full stack, nothing moves (drive defaults to false).
ros2 launch excavator_bringup navigation.launch.py
python3 tools/navigation/nav_goal.py --where
python3 tools/navigation/nav_goal.py 1.0 0 --timeout 20   # watch /plan in RViz, /cmd_vel signs

# 3. For real: motor_node + proximity and limestone interlocks, capped at nav2's speed limits.
#    Arm up, out of the camera's view. Off the gravel, add limestone:=false.
ros2 launch excavator_bringup navigation.launch.py drive:=true
python3 tools/navigation/nav_goal.py 1.0 0
```

To build the map the same way, swap in `nav2_mapping.launch.py`: SLAM runs in place of
the saved map, and each goal extends it. `--set-pose` is for AMCL and does nothing there.

## nav_goal.py

Everything is in the **map frame**: metres, degrees counter-clockwise from map +x.

```bash
nav_goal.py 1.5 0.8            # go there, ending facing the way it drove
nav_goal.py 1.5 -0.8 -90       # go there, ending facing -y
nav_goal.py dump               # a saved waypoint
nav_goal.py --save dump        # remember where the machine is now
nav_goal.py --list
nav_goal.py --where
nav_goal.py --set-pose 0 0 0   # tell AMCL where the machine is (RViz's 2D Pose Estimate)
nav_goal.py --marker 3         # stand 1.2 m in front of ArUco marker 3, facing it
nav_goal.py --marker 3 --standoff 1.0 --angle 35   # 35 deg round to one side
```

- **Ctrl-C cancels the goal**, then exits. Closing the terminal or `kill -9`
  does not; nav2 keeps driving. Stop it from RViz or stop the launch.
- Exit status is 0 only when the goal was reached, so goals chain in a shell:
  `nav_goal.py face && <dig> && nav_goal.py dump`.
- `--set-pose` re-sends until AMCL reports the new pose back. A single publish
  right after discovery was silently dropped on this machine (one of the first
  two tries).
- It does not use `nav2_simple_commander`: its `waitUntilNav2Active()` publishes
  an initial pose at the map origin before checking AMCL, which would discard
  the machine's localisation every run.

Waypoints live in `~/maps/waypoints.yaml` (`--file` to change). They are poses
in the frame of **one** map. Rebuild the map and they mean nothing; re-save them.

## check_floor.py

nav2 marks obstacles by height above `base_footprint` (anything over 0.40 m).
Every number in the URDF's camera chain decides whether the gravel ahead is
floor or wall. This fits the dominant horizontal plane 0.5–3.5 m ahead and
reports where it sits. On 2026-12-10 it found the floor at +0.36 m (the
placeholder URDF had the camera at 0.55 m; it is really ~0.19 m), and 96% of
the points nav2 marked as obstacles were the floor. Re-run it whenever the
camera mount or a URDF height changes.

With `mapping.launch.py` or `navigation.launch.py` running, the frame is leveled by the
camera's IMU, so the slope it prints is the ground's slope against gravity (plus up to
~2° of IMU error). With `description.launch.py` alone it is the slope against the machine.

## ArUco markers

Markers hung at surveyed positions give AMCL an absolute fix: at start-up (no
`--set-pose` while a marker is in view) and whenever AMCL drifts or gets lost.
They are also goals (`nav_goal.py --marker 3`). Once per map:

```bash
# 1. Print at true size (100%, never "fit to page"), then MEASURE the black square.
python3 tools/perception/make_aruco_markers.py --out ~/markers

# 2. Hang them: vertical, upright (label below the square), centres ~0.30 m above
#    the floor, in corners and angled in so the camera often sees two at once.
#    Check the camera reads them (before any launch: it needs the camera to itself).
python3 tools/perception/aruco_detect.py --dict DICT_4X4_50 --size 0.148

# 3. Survey: the machine, localised by AMCL on the saved map, measures each marker.
ros2 launch excavator_bringup navigation.launch.py          # aruco:=false, the default
python3 tools/navigation/nav_goal.py --set-pose X Y YAW     # if AMCL is not placed yet
python3 tools/navigation/aruco_survey.py --size 0.148       # Ctrl-C writes ~/maps/aruco_map.yaml

# 4. Use it.
ros2 launch excavator_bringup navigation.launch.py aruco:=true     # add drive:=true to move
python3 tools/navigation/nav_goal.py --marker 3
```

**Why 0.30 m.** The camera is ~0.19 m up and pitched 5 deg down, so it sees up to
roughly `0.19 + 0.29 x distance` metres: 0.48 m at 1 m. A marker at 0.5 m is out of
the top of the image just where it is close enough to be trusted on its own.

### Surveying

A parked machine can survey nearby markers too, by swinging the cab: see
`tools/mapping/README.md` (sweep map). Its markers are in the sweep map's frame
until `align_maps.py` carries them into this one.

For each marker, make **two stops**, each 1.0-1.4 m from it and 30-45 deg to one
side of straight on (for a 15 cm marker; scale the distance with the size).
Stand still ~3 s at each. Frames taken while the camera moves are ignored, and
the status block says per marker whether the current stop is usable and, if
not, why (`seen 8 deg off head-on`, `only 45px across`).

- **Why two stops.** Every frame from one stop shares that stop's AMCL error,
  so averaging them beats pixel noise but not AMCL. Comparing stops is the
  only measure of the survey that can see AMCL. A marker is written only when
  two usable stops agree within 10 cm and 4 deg.
- **Why not head-on.** Straight on, a marker hides its own yaw, and a yaw error
  in the map becomes range x angle of error on every later fix (3 deg is 16 cm
  at 3 m). These are the same views the localizer refuses for a lone marker.
- Ctrl-C prints a report and writes the markers that passed, keeping markers
  from earlier surveys that were not seen this time. Re-survey one with `--ids 3`.
  `--dry-run` writes nothing.
- **`aruco:=false` while surveying.** Otherwise the localizer steers AMCL with
  the old marker map and the survey measures that, not the markers.
- **Survey on the saved map, with AMCL** -- not during `nav2_mapping`. slam_toolbox's
  loop closures move the machine's past poses after the fact, and a marker
  surveyed before one is off by the correction.
- The markers are only as good as AMCL was while surveying. That is enough to
  re-seed AMCL, which the localizer does only past 0.30 m / 10 deg of disagreement.
- Like waypoints, `~/maps/aruco_map.yaml` is valid for one map. Re-map, re-survey.

### Using the markers

`aruco:=true` starts `aruco_localizer` in `correct_amcl` mode: when a marker gives
a fix that passes its quality gate, and AMCL has no pose or is off by more than
0.30 m / 10 deg, AMCL is re-seeded from the marker (at most every 5 s). Every fix
and every rejection is logged with its reason. `aruco_debug:=true` publishes
`/aruco/debug_image`; `/aruco/markers` shows the surveyed markers in RViz.

The package's `config/aruco_map.yaml` is a made-up example marked
`placeholder: true`. The localizer refuses to correct AMCL from it, and so does
`nav_goal.py --marker`.

| Symptom | Likely cause |
|---|---|
| Survey: `stops disagree` | AMCL was not settled at one stop (compare `--where` with reality), wrong `--size`, or the marker moved |
| Survey: `hung rotated` | Mounted sideways or upside down: the printed label goes below the square |
| Survey: a marker never shows up close | It is above the image: lower it (centre <= ~0.35 m) |
| Localizer: `reprojection Npx` for one marker | It moved, bent, or was knocked off vertical since the survey: re-survey it |
| AMCL re-seeded over and over to the same wrong place | A marker moved since the survey. Re-survey it with `--ids` |

## Tests

```bash
python3 -m pytest tools/navigation -q     # no ROS, no hardware
```
