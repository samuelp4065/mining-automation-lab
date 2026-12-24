"""Teleoperate the excavator from the Feetech leader, without recording anything.

Same control loop, limits, calibration and link watchdog as record_episodes.py;
this only turns recording off (record_episodes.py --no-record).

    e          engage / release (the machine follows only while engaged)
    space      release everything
    q          quit

    python3 tools/teleop/teleop.py --listen                            # leader on swPark
    python3 tools/teleop/teleop.py --listen --swing-range=-1000,1000   # small swing at first
    python3 tools/teleop/teleop.py --listen --dry-run                  # nothing moves

Every record_episodes.py option except the recording ones works here; see
python3 tools/teleop/record_episodes.py --help.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from record_episodes import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main(["--no-record", *sys.argv[1:]]))
