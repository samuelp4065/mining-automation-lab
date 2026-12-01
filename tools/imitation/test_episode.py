"""Tests for demonstration recording. No camera, no servos."""

import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
from episode import (  # noqa: E402
    DEG_PER_MM, EpisodeMeta, EpisodeWriter, FixedRateSampler, RodEstimator,
    load_episode, next_episode_index,
)


def test_rod_lags_the_command_at_rated_speed():
    rod = RodEstimator(100.0, speed_mm_s=5.0)        # 9 deg/s
    assert rod.update(150.0, 1.0) == pytest.approx(100.0 + 5.0 * DEG_PER_MM)
    for _ in range(10):
        rod.update(150.0, 1.0)
    assert rod.angle == pytest.approx(150.0)          # arrives, never overshoots
    rod.update(140.0, 0.5)
    assert rod.angle == pytest.approx(145.5)          # and reverses at the same rate


def test_sampler_keeps_average_rate_and_resyncs_after_stall():
    s = FixedRateSampler(10)
    t, fired = 0.0, 0
    while t < 10.0:                                  # irregular 0.03-0.07 s loop ticks
        fired += s.due(t)
        t += 0.03 + 0.04 * ((fired * 7) % 3) / 2
    assert fired == pytest.approx(100, abs=2)
    assert s.due(100.0)                               # long stall: one sample, not a burst
    assert not s.due(100.01)


def _write(root, n=5, images=True):
    w = EpisodeWriter(root, EpisodeMeta(fps=10, task="dig", image_size=(4, 3)))
    w.start()
    for i in range(n):
        color = np.full((3, 4, 3), i * 10, np.uint8) if images else None
        depth = np.full((3, 4), 1000 + i, np.uint16) if images else None
        w.add(5.0 + i * 0.1, [i, i, i, 0.5 * i], [i + 1, i + 1, i + 1, 0.5 * i], (0, 0), color, depth)
    return w


def test_round_trip(tmp_path):
    path = _write(tmp_path).save(notes="good scoop")
    meta, data = load_episode(path, images=True)
    assert meta["num_frames"] == 5 and meta["task"] == "dig" and meta["notes"] == "good scoop"
    assert meta["joint_names"] == ["boom", "arm", "bucket", "swing"]
    assert data["t"][0] == 0.0 and data["t"][-1] == pytest.approx(0.4)
    assert data["state"].shape == (5, 4) and data["action"].shape == (5, 4)
    assert np.allclose(data["action"][:, 0] - data["state"][:, 0], 1.0)
    assert data["depth"][3].dtype == np.uint16 and data["depth"][3][0, 0] == 1003   # PNG keeps 16 bit
    assert abs(int(data["color"][2][0, 0, 0]) - 20) <= 2                             # JPEG ~lossless on flat


def test_episodes_number_up_and_discard_leaves_nothing(tmp_path):
    a = _write(tmp_path).save()
    w = _write(tmp_path)
    w.discard()
    b = _write(tmp_path).save()
    assert (a.name, b.name) == ("episode_0000", "episode_0001")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["episode_0000", "episode_0001"]
    assert next_episode_index(tmp_path) == 2


def test_empty_episode_not_saved(tmp_path):
    w = EpisodeWriter(tmp_path, EpisodeMeta(fps=10, task="dig"))
    w.start()
    with pytest.raises(ValueError):
        w.save()
    assert list(tmp_path.iterdir()) == []
    assert not w.recording


def test_image_writer_failure_is_reported_not_swallowed(tmp_path):
    def broken(*_):
        raise OSError("disk full")
    w = EpisodeWriter(tmp_path, EpisodeMeta(fps=10, task="dig"), image_encoder=broken)
    w.start()
    w.add(0.0, [0] * 4, [0] * 4, color=np.zeros((2, 2, 3), np.uint8))
    with pytest.raises(RuntimeError, match="disk full"):
        w.save()


def test_frames_without_camera_are_flagged(tmp_path):
    path = _write(tmp_path, images=False).save()
    _, data = load_episode(path)
    assert not data["has_image"].any()
    assert json.loads((path / "meta.json").read_text())["num_frames"] == 5
