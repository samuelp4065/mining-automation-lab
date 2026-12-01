"""Occupancy grid -> the .pgm + .yaml pair nav2's map_server loads, with no ROS.

The same "trinary" files map_saver_cli writes, so a map saved here and one
saved by hand are interchangeable:

    254 (white) = free     0 (black) = occupied     205 (grey) = unknown

Kept apart from the node so the conversion -- in particular the row flip --
can be tested at the desk. Row 0 of an OccupancyGrid is the *bottom* of the
map (smallest y) while row 0 of an image is the top; skip the flip and the
saved map is mirrored, which AMCL then localises against with total
confidence.
"""

import math
import os
import shlex
from pathlib import Path

__all__ = ["FREE", "OCCUPIED", "UNKNOWN", "grid_to_pgm", "map_yaml", "send_command", "write_map"]

FREE, OCCUPIED, UNKNOWN = 254, 0, 205

#: map_saver's defaults, so files saved here behave the same in map_server.
OCCUPIED_THRESH = 0.65
FREE_THRESH = 0.25


def _pixel(value):
    """One OccupancyGrid cell (-1 unknown, else 0..100 percent) -> a trinary pixel."""
    if value < 0:
        return UNKNOWN
    if value > OCCUPIED_THRESH * 100:
        return OCCUPIED
    if value < FREE_THRESH * 100:
        return FREE
    return UNKNOWN


def grid_to_pgm(width, height, data):
    """Binary PGM bytes for a row-major grid whose row 0 is the bottom of the map."""
    if len(data) != width * height:
        raise ValueError(f"grid has {len(data)} cells, expected {width} x {height}")
    rows = []
    for row in range(height - 1, -1, -1):                # top of the map first
        cells = data[row * width:(row + 1) * width]
        rows.append(bytes(_pixel(v) for v in cells))
    return f"P5\n{width} {height}\n255\n".encode() + b"".join(rows)


def map_yaml(image_name, resolution, origin_x, origin_y, origin_yaw):
    return (
        f"image: {image_name}\n"
        f"mode: trinary\n"
        f"resolution: {resolution}\n"
        f"origin: [{origin_x}, {origin_y}, {origin_yaw}]\n"
        f"negate: 0\n"
        f"occupied_thresh: {OCCUPIED_THRESH}\n"
        f"free_thresh: {FREE_THRESH}\n"
    )


def _write_atomic(path, payload):
    """Temp file then rename: a save interrupted by Ctrl-C leaves the previous map, not half a file."""
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def write_map(base, width, height, resolution, origin_xyq, data):
    """Write ``base``.pgm and ``base``.yaml. ``origin_xyq`` is (x, y, qz, qw). Returns both paths."""
    base = Path(base).expanduser()
    base.parent.mkdir(parents=True, exist_ok=True)
    x, y, qz, qw = origin_xyq
    yaw = 2.0 * math.atan2(qz, qw)
    pgm, yaml = base.with_suffix(".pgm"), base.with_suffix(".yaml")
    # Image first: a yaml must never point at a pgm that is not there yet.
    _write_atomic(pgm, grid_to_pgm(width, height, data))
    _write_atomic(yaml, map_yaml(pgm.name, resolution, x, y, yaw).encode())
    return pgm, yaml


def send_command(files, send_to, remote_dir):
    """The shell command that copies ``files`` into ``remote_dir`` on ``send_to``.

    BatchMode makes ssh fail instead of asking for a password: the copy runs
    detached from any terminal, so a prompt would hang it forever unseen.
    """
    ssh_opts = "-o BatchMode=yes -o ConnectTimeout=10"
    quoted = " ".join(shlex.quote(str(f)) for f in files)
    return (f"ssh {ssh_opts} {shlex.quote(send_to)} mkdir -p {shlex.quote(remote_dir)} && "
            f"scp -q {ssh_opts} {quoted} {shlex.quote(send_to + ':' + remote_dir + '/')}")
