# Leader teleop for imitation learning

Move four hand-turned Feetech STS servos (the **leader**), and the excavator
follows: three of them drive the boom, arm and bucket linear actuators, and the
fourth drives the swingdrive (cab rotation). Each demonstration is saved as an
episode for imitation learning.

```
swPark (operator station)                    Jetson (excavator)
Feetech leader --USB--> stream_leader.py ==UDP 5005==> record_episodes.py --listen
 (torque off,  /dev/ttyACM0   50 Hz raw ticks  Tailscale     |--I2C--> PCA9685 --> L16 actuators
  ids 1,2,3,6)                                               |--/dev/ttyUSB0--> LSS id 2 (swing)
                                                             \--> tools/teleop/data/episode_NNN/
```

The leader can also be plugged straight into the Jetson (leave out `--listen`), as
the scripts originally assumed. On this machine it lives on **swPark**, so the
network path below is the normal one.

| Leader servo id | Follows | Driven by | Range |
|---|---|---|---|
| 2 | boom | PCA9685 channel 1 (channel 0's pin is dead) | 0..180 (0..100 mm) |
| 3 | arm | PCA9685 channel 2 | 0..180 |
| 6 | bucket | PCA9685 channel 3 | 0..180 |
| 1 | swing | LSS servo id 2 | -1850..1900 (tenths of a degree, higher = left) |

The leader bus answers on ids 1, 2, 3 and 6 (STS3215, 1 Mbaud): boom 2, arm 3,
bucket 6, swing 1. Those are the defaults. To change which lever drives which
joint, pass `--ids` in boom,arm,bucket,swing order when you calibrate.

## Network teleop (leader on swPark)

```bash
# 1. swPark: stream the leader (only needs feetech-servo-sdk; the lerobot env has it)
conda activate lerobot
cd ~/mining-automation-lab
python3 tools/teleop/stream_leader.py --to ae-jetson

# 2. Jetson (ssh in from swPark so the keys and the leader are in one place)
cd ~/mining-automation-lab
python3 tools/teleop/calibrate_leader.py --listen       # once per leader
python3 tools/teleop/teleop.py --listen                 # drive only, nothing recorded
python3 tools/teleop/record_episodes.py --listen --task "scoop limestone"   # drive + record
```

`teleop.py` is `record_episodes.py --no-record`. It uses the same control loop, limits and
watchdog, with `r` disabled and nothing written to disk.

**One streamer, one listener.** The Jetson follows the first streamer it hears and
ignores any other while that one is alive. The status line then shows `IGNORING 2nd
streamer <ip>`. If the first goes quiet and another takes over, that counts as a lost
link: everything is released and you engage again. A second `--listen` on the same
Jetson refuses to start, rather than quietly taking packets from the first.

The streamer sends **raw ticks** and never calibrates or drives anything. The
calibration and control loop stay on the Jetson. Each packet carries the servo
ids, so the Jetson refuses a stream that is missing a calibrated id.

**Link watchdog.** If no packet arrives for `--link-timeout` seconds (default
0.5), every joint is released exactly as if space were pressed, and any episode
in progress is saved. The status line shows `LINK LOST`. When the stream comes
back nothing moves: line the leader up again and press `e`. A lost link, a
crashed or stopped streamer, an unplugged adapter and a serial read error all
end the same way, because the streamer sends nothing it could not read.

The status line's `link` field is the time since the last packet. `lost N`
counts sequence gaps, which are packets dropped in transit. A few are harmless,
because only the newest reading is ever used.

Measured over Tailscale on 2026-11-30: 50 Hz with 0 packets lost or late over
700 packets. Ping RTT is 5–105 ms, well inside the 0.5 s watchdog.

Try it without hardware on either end:

```bash
python3 tools/teleop/stream_leader.py --to 127.0.0.1 --fake-leader &
python3 tools/teleop/record_episodes.py --listen --dry-run
```

The actuator channels and limits come from `JOINTS` in `tools/actuators/actuator_teleop.py`.
The swing range is `drive_config.SWING_LIMITS_COUNTS`: as far as the wiring and the
equipment on the plate allow each way.
Pass different servo ids with `--ids` when you calibrate.

**Swing range caution:** LSS positions count from wherever the swingdrive was when it
powered up, so `-1850..1900` is relative to the cab's heading at power-up, not to a
fixed heading. Power up with the cab facing forward, or narrow the range with
`--swing-range=-1000,1000` for your first runs. The swing moves at `--swing-max-speed`
(default 70, the same as `dig_V2.py`).

## One-time setup (leader plugged into the Jetson)

```bash
pip install feetech-servo-sdk           # only the SDK; lerobot itself is not needed
ls -l /dev/serial/by-id/                 # the leader adapter AND the LSS adapter
groups | grep dialout                   # else: sudo usermod -aG dialout $USER, log in again
```

The LSS bus already uses `/dev/ttyUSB0`. If the Feetech adapter also shows up as a
`ttyUSB` device, the two numbers can swap between reboots. Pass the stable
`/dev/serial/by-id/...` paths with `--port` (leader) and `--swing-port` (LSS) to rule
that out. The script refuses to start if both point at the same device.

Stop any ROS launch that opens the LSS bus (`joint_state_bridge`, `motor_node`) before
recording, because only one program can use the bus at a time.

If the adapter appears and then disappears right away, Ubuntu's `brltty` service has
claimed it: `sudo apt remove brltty`.

## Calibrate (once per leader)

```bash
python3 tools/teleop/calibrate_leader.py                 # boom 2, arm 3, bucket 6, swing 1
python3 tools/teleop/calibrate_leader.py --port /dev/serial/by-id/usb-... --ids 2,3,6,1
```

1. Move each leader joint slowly through its full travel, from one end stop to the other, then press Enter.
2. For each joint, hold it at the end that should **extend** its actuator, then press Enter.
   For the swing, hold it at the end that should turn the cab **left**.

The calibration is saved to `leader_calibration.json`, which git ignores, so a
checkout never overwrites it. Re-run the calibration if you re-seat a servo horn.

## Record

```bash
python3 tools/teleop/record_episodes.py --task "scoop limestone"
python3 tools/teleop/record_episodes.py --camera --task "scoop limestone"   # + D435i frames
```

| Key | Action |
|---|---|
| `e` | engage / release |
| `space` | release |
| `r` | start an episode / stop and save it |
| `x` | discard the episode being recorded |
| `q` | quit |

**Before you press `e`:** the first command is absolute, so every joint moves straight
to wherever the leader points. The status line shows `gap`, the largest difference
between the leader and the machine, as a percentage of that joint's travel. Line the
leader up with the machine until the gap is small.

Releasing (`space` or `e`) stops driving the actuators, which then hold where they
are, and tells the swingdrive to hold its current position.

## Episode format

`data/episode_NNN/data.npz`, with N steps recorded at `--hz` (default 20). The
columns are boom, arm, bucket, swing.

| Array | Shape | Meaning |
|---|---|---|
| `t` | (N,) | seconds since the episode started |
| `leader_raw` | (N, 4) | raw leader servo ticks |
| `action` | (N, 4) | command sent (what a policy should output) |
| `observation_state` | (N, 4) | joint position before this step's command |
| `frame` | (N,) | index into `frames/NNNNNN.jpg`, or -1 when recorded without the camera |

The units differ by column: boom, arm and bucket are PCA angles (0..180), and swing is
the LSS position in tenths of a degree. `meta.json` records the units, along with the
task label, rate, limits, calibration and filter settings.

The linear actuators have no position feedback, and they move at only about 8 mm/s.
Their `observation_state` is therefore an **estimate**: it models the rod chasing the
command at that speed, rather than assuming the rod is already where it was told to go.
The swingdrive reports its own position, so its column is **measured**
(`meta.json` → `state_measured`).

## Without hardware

```bash
python3 tools/teleop/record_episodes.py --dry-run --fake-leader
python3 -m pytest tools/teleop/ -q
```
