# Imitation learning: teaching the dig from demonstrations

Pipeline, and where each stage runs:

| stage | where | status |
| ----- | ----- | ------ |
| 1. Record demonstrations with the keyboard teleop | Orin | **built** |
| 2. Check episodes, upload | Orin -> cloud | **built** (`check_episodes.py`) |
| 3. Convert to a LeRobot dataset, train ACT | Colab (GPU) | next |
| 4. Run the policy, send targets through the same limits | Orin | after that |

The Orin never needs PyTorch to record. Episodes are plain files (JPEG, 16-bit
PNG depth, one `.npz`), described in `episode.py`.

## Recording

```bash
python3 tools/actuators/excavator_teleop.py --record ~/episodes
#   r  start an episode     r  again to save it     x  discard a botched one
python3 tools/imitation/check_episodes.py ~/episodes --sheet /tmp/sheet.jpg
```

Each sample (10 Hz) stores the camera frame, the commanded targets (**action**)
and the estimated joint positions (**state**). The actuators have no position
feedback, so state is the rod modelled moving toward its command at
`--rod-speed` mm/s (default 5, as `dig_cycle.py --speed`). The swing state is
read from the servo.

## How to demonstrate (this decides whether training works)

- **Same start, same end.** Begin every episode from the same home pose
  (`dig_cycle.py` HOME: boom 180, arm 10, bucket 10) and finish back there.
  Press `r` *before* the first move and *after* the arm settles.
- **One strategy.** Dig the same way each time. Two styles of scoop in the
  dataset average out into a scoop that does neither.
- **Vary the scene, not the method.** Move the pile, change its height, dig
  from different spots. That variation is what the camera has to learn from.
- **Discard mistakes with `x`.** A demo that recovers from a fumble teaches
  the fumble too.
- **Park.** The dig policy runs with the tracks stopped. `check_episodes.py`
  flags any episode where they moved.
- **Respect the 20% duty cycle.** The L16 needs rest between demos, as
  `dig_cycle.py --cycles` does. Plan on ~50 good episodes over several
  sessions, not one afternoon.
- **Check the camera view first.** With the arm raised, the lower half of the
  frame was the arm/bucket at close range. The policy can only use what the
  camera sees of the pile.

## Keyboard limitations

Key presses move a joint in steps (`--step`, default 5 deg), so demos are
jerky. ACT predicts chunks of future targets, which smooths this somewhat, and
recording state as the estimated rod position (not the stepped command) helps.
A smaller `--step` (e.g. 2) with held keys gives smoother demos. A gamepad
would be the next upgrade if the policy imitates the stepping.
