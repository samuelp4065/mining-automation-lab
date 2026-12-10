---
title: Perception
layout: default
nav_order: 5
---

# Perception and navigation

---

## The SLAM pipeline

The bringup launch runs:

```mermaid
flowchart LR
    A["RealSense D435i"] --> B["rgbd_sync"]
    B --> C["rgbd_odometry"]
    C --> D["rtabmap"]
    D --> E["2D occupancy grid"]
    E --> F["nav2"]
```

Configured with `Reg/Force3DoF=true` and `Grid/3D=false`, which yields a 2D occupancy
grid. That is the correct representation for a tracked vehicle, and it is what nav2 can
plan on.

```bash
ros2 launch excavator_bringup full_launch.py
```

---

## Drive from the map, dig from the live frame

This is the one architectural rule worth repeating.

The RTAB-Map occupancy grid is **downsampled and drift-accumulating**. That is acceptable
for planning a route across a work site. It is not acceptable for placing a bucket.

Dig targets are extracted by transforming the **live aligned depth frame** into the arm
base frame and slicing the working plane. The map is never consulted for a dig point.

---

## Proximity interlock

A proximity monitor sits between teleop and the drive, stopping the machine when the depth
camera sees an obstacle inside a threshold.

```bash
ros2 launch excavator_bringup proximity_drive.launch.py
```

It ships with a synthetic depth source (`fake_depth`), so the interlock logic can be
exercised without a camera or a machine.

---

## Mapping a known site

For sites whose shape is already known, an occupancy map can be authored directly rather
than driven and built:

```bash
python3 tools/mapping/occupancy_map.py
```
## Limestone interlock

`limestone_monitor` stops forward motion when the ground ahead is not limestone. It runs
the limestone segmentation model on the Jetson's GPU, five times a second, and starts with
the proximity interlock. Reversing and turning stay available.

```bash
ros2 launch excavator_bringup proximity_drive.launch.py                    # both interlocks
ros2 launch excavator_bringup proximity_drive.launch.py limestone:=false   # bare floor, e.g. driving to the pit
ros2 run rqt_image_view rqt_image_view /limestone_debug                    # what it sees
```

The camera pitches as the machine crosses bumps, so the share of limestone in the picture
means little. Two things make the check hold up:

- **The ground is picked by depth**, 0.7–1.5 m ahead, not by position in the image. Tilting
  a recorded frame by ±10° moves limestone from 6% to 33% of a fixed image zone, but only
  from 72% to 76% of that ground.
- **The gyro flags blurred frames.** About 5 pixels of blur, or 30°/s of tilt, makes the
  model find nothing. A blurred frame, or one pointing away from the ground, counts as
  "cannot tell" rather than "no limestone".

| Situation | Result |
|---|---|
| Ground ahead less than half limestone | Stops in under a second |
| Cannot tell | Drives on for at most 2.5 s (about 0.3 m), then stops |
| Camera, model or node fails | Stops |
| Limestone back in view, above 65% | Resumes |

**Drive with the arm raised out of view.** In view it hides part of the ground and makes the
model unsure of the rest, which causes stops on good limestone.

It judges what the ground is made of, not its shape: limestone at the bottom of a trench
still counts as limestone. It has been tested on the live camera standing still and on
replayed frames, not yet while driving.

---


It supports polygon boundaries for irregular, L-shaped sites, and emits a nav2-compatible
map.

---

## Known gap: odometry

{: .warning }
> `rgbd_odometry` is the **only** odometry source, and the D435i's IMU is not enabled.
> Pure visual odometry is fragile exactly where this machine operates: a vibrating tracked
> chassis, skid-steer rotation, and a low-texture rock face. `imu_filter_madgwick` is
> installed and declared in the bringup package's manifest but is not yet wired into the
> launch.

Wiring the IMU into the odometry chain is the highest-value perception work outstanding.

---

## Track odometry

Wheel odometry is integrated from the LSS servo encoders, inverting the same skid-steer
mixing that the drive node applies. Both import their geometry and sign conventions from
`drive_config.py` so they cannot disagree.

{: .note }
> The RPM-per-metre-per-second scale factor is **not yet calibrated**. It depends on drive
> sprocket diameter and gearing, so it cannot be derived — the machine has to drive a known
> distance at a known command. Until then every velocity in m/s is proportionally correct
> but not absolutely correct.
