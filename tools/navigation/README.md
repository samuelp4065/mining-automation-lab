# Navigation tools

Terminal tools for the nav2 launches in `excavator_bringup` (`navigation`, `nav2_mapping`):
send goals, save named waypoints, place AMCL, and check the camera mount the
costmaps depend on. No RViz needed.

| Script | What it does |
|---|---|
| `nav_goal.py` | Drive to `X Y [YAW_DEG]` or a saved waypoint; save/list waypoints; place AMCL |
| `check_floor.py` | Fits the floor in the point cloud and checks it sits at z = 0 in `base_footprint` |
| `waypoints.py` | ROS-free waypoint file and goal parsing, used by `nav_goal.py` |

## Bring-up order on the machine

```bash
# 1. Camera chain. If this fails, nav2 marks the floor as obstacles and plans nothing.
ros2 launch excavator_description description.launch.py &   # or any launch that includes it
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

## Tests

```bash
python3 -m pytest tools/navigation -q     # no ROS, no hardware
```
