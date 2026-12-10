import numpy as np
import pytest

from check_floor import fit_floor, verdict


def _floor(z0, gx=0.0, gy=0.0, n=3000, noise=0.01, seed=1):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.5, 3.5, n)
    y = rng.uniform(-1.5, 1.5, n)
    z = z0 + gx * x + gy * y + rng.normal(0, noise, n)
    return np.c_[x, y, z]


def test_recovers_a_raised_floor():
    # The case found on the machine: URDF camera 0.35 m too high.
    z0, gx, gy, frac = fit_floor(_floor(0.355, gx=-0.009, gy=0.058))
    assert z0 == pytest.approx(0.355, abs=0.01)
    assert gx == pytest.approx(-0.009, abs=0.01)
    assert gy == pytest.approx(0.058, abs=0.01)
    assert frac > 0.9


def test_ignores_the_bucket_and_a_wall():
    floor = _floor(0.0)
    rng = np.random.default_rng(2)
    wall = np.c_[np.full(1500, 3.0), rng.uniform(-1.5, 1.5, 1500), rng.uniform(0, 1.5, 1500)]
    bucket = np.c_[rng.uniform(0.5, 0.7, 800), rng.uniform(-0.1, 0.1, 800), rng.uniform(0.0, 0.4, 800)]
    z0, gx, gy, _ = fit_floor(np.vstack([floor, wall, bucket]))
    assert z0 == pytest.approx(0.0, abs=0.01)
    assert abs(gx) < 0.01 and abs(gy) < 0.01


def test_no_horizontal_plane_raises():
    rng = np.random.default_rng(3)
    wall = np.c_[np.full(500, 2.0), rng.uniform(-1, 1, 500), rng.uniform(0, 1, 500)]
    with pytest.raises(ValueError):
        fit_floor(wall)


def test_verdict_passes_a_floor_at_zero():
    ok, lines = verdict(0.02, 0.0, 0.0)
    assert ok
    assert not any("FAIL" in line for line in lines)


@pytest.mark.parametrize("z0, word", [(0.355, "too high"), (-0.2, "too low")])
def test_verdict_names_the_direction_and_size_of_the_fix(z0, word):
    ok, lines = verdict(z0, 0.0, 0.0)
    assert not ok
    fail = next(line for line in lines if line.startswith("FAIL"))
    assert word in fail and f"{z0:+.3f}" in fail
