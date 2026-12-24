"""Record teleoperated demonstrations as episodes for imitation learning.

No hardware and no ML imports: this is what runs on the Orin while you dig
with the keyboard, and what the converter on the training machine reads.

On-disk format, one directory per episode:

    episodes/
      episode_0007/
        meta.json           fps, joint names, camera intrinsics, task, timing
        data.npz            t (N,), state (N, J), action (N, J), tracks (N, 2)
        color/000000.jpg    camera frames, one per sample
        depth/000000.png    16-bit depth in millimetres, aligned to colour

Plain files on purpose: an episode can be opened and checked with nothing
but numpy and an image viewer, and converting to whichever training format
(LeRobot, HDF5, ...) happens on the training machine, not here.

State vs. action
----------------
action is what the operator commanded: the target angle of each actuator
and the swing target. state is where the joint actually is. For the swing
those agree closely (the LSS is closed loop and reports its position). For
the three linear actuators they do not: a key press moves the commanded
angle instantly, and the rod then takes seconds to get there, with no
feedback. Recording the command as the state would teach the policy that
the arm is always already where it was told to go. RodEstimator models the
rod moving toward its command at the rated speed instead -- the same
estimate dig_cycle.py bases its waits on.
"""

import json
import shutil
import threading
import queue
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

#: Joints in state/action order. Tracks are recorded separately: the dig
#: policy is meant to run parked, and tracks are a different kind of command.
JOINT_NAMES = ["boom", "arm", "bucket", "swing"]

#: Servo angle (0..180) per millimetre of rod, from actuator_teleop's
#: SERVO_RANGE and STROKE_MM: 180 deg over 100 mm.
DEG_PER_MM = 180.0 / 100.0


class RodEstimator:
    """Where an open-loop actuator probably is, given what it was told.

    Moves at most speed_mm_s * DEG_PER_MM degrees per second toward the
    last command. Starts wherever the saved positions say the rod is.
    """

    def __init__(self, start_angle, speed_mm_s=5.0):
        self.angle = float(start_angle)
        self.rate = speed_mm_s * DEG_PER_MM      # deg/s

    def update(self, command, dt):
        step = self.rate * max(dt, 0.0)
        delta = float(command) - self.angle
        self.angle += max(-step, min(step, delta))
        return self.angle


class FixedRateSampler:
    """True once per period, on the teleop loop's schedule.

    The teleop loop ticks irregularly (it wakes on key presses), so samples
    are taken when at least one period has passed. The schedule advances by
    whole periods so the average rate stays exact; after a stall it resyncs
    rather than firing a burst of catch-up samples with identical frames.
    """

    def __init__(self, fps):
        self.period = 1.0 / fps
        self.next = None

    def due(self, now):
        if self.next is None:
            self.next = now + self.period
            return True
        if now < self.next:
            return False
        self.next += self.period
        if self.next <= now:            # stalled by more than a period
            self.next = now + self.period
        return True

    def reset(self):
        self.next = None


@dataclass
class EpisodeMeta:
    fps: float
    task: str
    joint_names: list = field(default_factory=lambda: list(JOINT_NAMES))
    rod_speed_mm_s: float = 5.0
    image_size: tuple = (0, 0)          # (width, height) as saved
    intrinsics: dict = None             # fx, fy, cx, cy at the saved size
    depth_units: str = "mm"
    notes: str = ""


class EpisodeWriter:
    """Buffers one episode; images are encoded on a background thread.

    JPEG/PNG encoding takes a few milliseconds a frame, which would make the
    teleop loop -- and the deadman -- stutter if done inline.
    """

    def __init__(self, root, meta, image_encoder=None):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.meta = meta
        self.encode = image_encoder or _encode_images
        self.dir = None
        self._rows = []
        self._queue = None
        self._thread = None
        self._error = None

    @property
    def recording(self):
        return self.dir is not None

    def __len__(self):
        return len(self._rows)

    def start(self):
        if self.recording:
            raise RuntimeError("already recording")
        index = next_episode_index(self.root)
        self.dir = self.root / f"episode_{index:04d}"
        (self.dir / "color").mkdir(parents=True)
        (self.dir / "depth").mkdir()
        self._rows = []
        self._error = None
        self._queue = queue.Queue(maxsize=256)
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()
        return self.dir

    def add(self, t, state, action, tracks=(0, 0), color=None, depth=None):
        if not self.recording:
            raise RuntimeError("not recording")
        if self._error:
            raise RuntimeError(f"image writer failed: {self._error}")
        i = len(self._rows)
        self._rows.append((float(t), list(map(float, state)), list(map(float, action)),
                           list(map(float, tracks)), color is not None))
        if color is not None or depth is not None:
            # put() blocks if the writer falls 256 frames behind: better a
            # slow loop than silently dropped frames.
            self._queue.put((i, color, depth))

    def _worker(self):
        while True:
            item = self._queue.get()
            if item is None:
                return
            i, color, depth = item
            try:
                self.encode(self.dir, i, color, depth)
            except Exception as exc:        # surfaced on the next add()/save()
                self._error = exc

    def _stop_worker(self):
        self._queue.put(None)
        self._thread.join()

    def save(self, notes=""):
        """Finish the episode. Returns its directory."""
        if not self.recording:
            raise RuntimeError("not recording")
        self._stop_worker()
        if self._error:
            raise RuntimeError(f"image writer failed: {self._error}")
        if not self._rows:
            shutil.rmtree(self.dir)
            self.dir = None
            raise ValueError("episode has no samples; nothing saved")
        t, state, action, tracks, has_img = zip(*self._rows)
        t = np.asarray(t)
        np.savez(self.dir / "data.npz",
                 t=t - t[0],
                 state=np.asarray(state, dtype=np.float32),
                 action=np.asarray(action, dtype=np.float32),
                 tracks=np.asarray(tracks, dtype=np.float32),
                 has_image=np.asarray(has_img))
        meta = dict(self.meta.__dict__)
        meta["notes"] = notes or meta.get("notes", "")
        meta["num_frames"] = len(t)
        meta["duration_s"] = float(t[-1] - t[0])
        (self.dir / "meta.json").write_text(json.dumps(meta, indent=2))
        out, self.dir = self.dir, None
        return out

    def discard(self):
        if not self.recording:
            return
        self._stop_worker()
        shutil.rmtree(self.dir, ignore_errors=True)
        self.dir = None
        self._rows = []


def next_episode_index(root):
    nums = [int(p.name.split("_")[1]) for p in Path(root).glob("episode_*")
            if p.name.split("_")[1].isdigit()]
    return max(nums) + 1 if nums else 0


def _encode_images(episode_dir, i, color, depth):
    import cv2
    if color is not None:
        cv2.imwrite(str(episode_dir / "color" / f"{i:06d}.jpg"), color,
                    [cv2.IMWRITE_JPEG_QUALITY, 90])
    if depth is not None:
        cv2.imwrite(str(episode_dir / "depth" / f"{i:06d}.png"), depth.astype(np.uint16))


def load_episode(episode_dir, images=False):
    """Read an episode back. images=True also loads every frame (memory!)."""
    episode_dir = Path(episode_dir)
    meta = json.loads((episode_dir / "meta.json").read_text())
    with np.load(episode_dir / "data.npz") as z:
        data = {k: z[k] for k in z.files}
    if images:
        import cv2
        n = len(data["t"])
        data["color"] = [cv2.imread(str(episode_dir / "color" / f"{i:06d}.jpg")) for i in range(n)]
        data["depth"] = [cv2.imread(str(episode_dir / "depth" / f"{i:06d}.png"), cv2.IMREAD_UNCHANGED)
                         for i in range(n)]
    return meta, data
