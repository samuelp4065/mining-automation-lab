"""Tests for the occupancy grid -> nav2 map file conversion.

The row flip is the one to watch: get it wrong and the saved map is a mirror
image that AMCL localises against with complete confidence.
"""

import math

import pytest

from excavator_perception.map_files import (
    FREE, OCCUPIED, UNKNOWN, grid_to_pgm, send_command, write_map,
)


def pixels(pgm, width):
    header_end = pgm.index(b"255\n") + 4
    body = pgm[header_end:]
    return [list(body[i:i + width]) for i in range(0, len(body), width)]


def test_thresholds_match_map_saver():
    pgm = grid_to_pgm(5, 1, [-1, 0, 24, 50, 100])
    assert pixels(pgm, 5) == [[UNKNOWN, FREE, FREE, UNKNOWN, OCCUPIED]]


def test_bottom_grid_row_becomes_bottom_image_row():
    # Grid row 0 (smallest y) is occupied, row 1 is free.
    pgm = grid_to_pgm(2, 2, [100, 100, 0, 0])
    assert pixels(pgm, 2) == [[FREE, FREE], [OCCUPIED, OCCUPIED]]


def test_wrong_cell_count_raises():
    with pytest.raises(ValueError):
        grid_to_pgm(3, 3, [0] * 8)


def test_write_map_files_load_back(tmp_path):
    pgm, yaml = write_map(tmp_path / "maps" / "site", 2, 1, 0.05,
                          (-3.79, -4.94, math.sin(0.25), math.cos(0.25)), [0, 100])
    assert pgm.read_bytes().startswith(b"P5\n2 1\n255\n")
    text = yaml.read_text()
    assert "image: site.pgm" in text
    assert "origin: [-3.79, -4.94, 0.5]" in text
    assert not list(tmp_path.glob("maps/*.tmp"))


def test_send_command_never_prompts_and_quotes_paths():
    cmd = send_command(["/home/ae/maps/my map.yaml"], "sw@100.85.64.75", "mining-automation-lab/maps")
    assert cmd.count("BatchMode=yes") == 2
    assert "'/home/ae/maps/my map.yaml'" in cmd
    assert cmd.endswith("sw@100.85.64.75:mining-automation-lab/maps/")
