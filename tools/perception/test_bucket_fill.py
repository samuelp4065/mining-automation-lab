"""Tests for the bucket fill check, on synthetic depth images. No camera needed.

    python3 -m pytest tools/perception/ -q
"""

import numpy as np
import pytest

import bucket_fill as b


def empty_bucket():
    """Background wall at 2 m, bucket at 0.6 m in the middle, its floor at 0.65 m."""
    m = np.full((48, 64), 2.0, dtype=np.float32)
    m[16:36, 20:44] = 0.60     # rim and walls
    m[20:34, 24:40] = 0.65     # floor, seen from above
    return m


ROI = (18, 14, 46, 38)


def test_the_empty_reference_reads_empty():
    ref = empty_bucket()
    noisy = ref + np.random.default_rng(0).normal(0, 0.003, ref.shape).astype(np.float32)
    fill = b.assess(noisy, ref, ROI)
    assert fill.verdict == b.EMPTY
    assert fill.fraction < 0.02


def test_material_on_the_floor_reads_loaded():
    ref = empty_bucket()
    now = ref.copy()
    now[22:32, 26:38] = 0.58   # heap stands 7 cm proud of the floor
    fill = b.assess(now, ref, ROI)
    assert fill.verdict == b.LOADED
    assert fill.rise_cm == pytest.approx(7.0, abs=0.1)


def test_a_few_pebbles_stay_under_the_loaded_threshold():
    ref = empty_bucket()
    now = ref.copy()
    now[25:27, 30:32] = 0.60
    assert b.assess(now, ref, ROI).verdict == b.EMPTY


def test_a_heap_that_appears_where_the_reference_was_blank_counts():
    """Background out of range in the reference (NaN) and a heap above the rim now has depth."""
    ref = empty_bucket()
    ref[14:16, :] = np.nan
    ref[16:36, 20:44] = 0.60
    now = ref.copy()
    now[14:20, 18:46] = 0.55
    assert b.assess(now, ref, ROI).verdict == b.LOADED


def test_noisy_or_missing_far_background_is_ignored():
    """At 2-8 m the D435i is noisy by many cm and drops out in patches. None of that is the bucket.

    This is the scene from the machine on 2026-10-20: the box around the bucket also held background that
    was 45% no-return, and what did return wandered by more than the 2 cm material threshold.
    """
    rng = np.random.default_rng(1)
    ref = empty_bucket()
    background = ref >= 1.0
    ref[background & (rng.random(ref.shape) < 0.45)] = np.nan
    now = empty_bucket()
    now[background] += rng.normal(0, 0.15, background.sum()).astype(np.float32)
    now[background & (rng.random(ref.shape) < 0.45)] = np.nan
    fill = b.assess(now, ref, ROI)
    assert fill.verdict == b.EMPTY
    assert fill.fraction < 0.02


def test_missing_depth_is_unknown_not_empty():
    """Material inside the minimum range reads as no return. That must not become EMPTY."""
    ref = empty_bucket()
    now = ref.copy()
    now[14:38, 18:46] = np.nan
    now[14:16, 18:46] = ref[14:16, 18:46]
    fill = b.assess(now, ref, ROI)
    assert fill.verdict == b.UNKNOWN
    assert "gave depth" in fill.reason


def test_a_bucket_that_moved_away_is_unknown():
    """Open loop: if the arm is not at the taught pose, the bucket is farther or gone. Material can't do that."""
    ref = empty_bucket()
    now = np.full_like(ref, 2.0)
    fill = b.assess(now, ref, ROI)
    assert fill.verdict == b.UNKNOWN
    assert "taught pose" in fill.reason


def test_auto_roi_boxes_the_near_object_with_padding():
    ref = empty_bucket()
    x0, y0, x1, y1 = b.auto_roi(ref, near_m=1.0, pad=0.25)
    assert (x0, y0, x1, y1) == (14, 11, 50, 41)


def test_auto_roi_is_none_when_nothing_is_near():
    """The arm at home: nearest surface 1.6 m, the bucket is not in view."""
    assert b.auto_roi(np.full((48, 64), 1.6, dtype=np.float32), near_m=1.0) is None


def test_roi_fractions_are_validated():
    assert b.roi_from_fractions((0.25, 0.5, 0.75, 1.0), (48, 64)) == (16, 24, 48, 48)
    with pytest.raises(ValueError):
        b.roi_from_fractions((0.7, 0.2, 0.3, 0.6), (48, 64))


def test_median_depth_ignores_dropouts_but_keeps_all_nan_pixels_nan():
    a = np.array([[1.0, np.nan]], dtype=np.float32)
    c = np.array([[np.nan, np.nan]], dtype=np.float32)
    d = np.array([[1.2, np.nan]], dtype=np.float32)
    out = b.median_depth([a, c, d])
    assert out[0, 0] == pytest.approx(1.1)
    assert np.isnan(out[0, 1])


def test_reference_round_trips(tmp_path):
    path = tmp_path / "ref.npz"
    ref = empty_bucket()
    b.save_reference(path, ref, ROI, {"boom": 160.0, "arm": 55.0, "bucket": 120.0}, "327122073245")
    empty, roi, pose, serial, near_m = b.load_reference(path)
    np.testing.assert_array_equal(empty, ref)
    assert roi == ROI and pose["arm"] == 55.0 and serial == "327122073245" and near_m == b.NEAR_M


def test_missing_reference_says_how_to_teach(tmp_path):
    with pytest.raises(FileNotFoundError, match="teach"):
        b.load_reference(tmp_path / "nope.npz")
