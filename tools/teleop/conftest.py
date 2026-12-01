"""Lets pytest import the scripts in this folder, actuator_teleop, and excavator_control."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE.parent / "actuators", HERE.parents[1] / "src" / "excavator_control"):
    sys.path.insert(0, str(p))
