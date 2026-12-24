"""Save the SLAM map while mapping, and send it to the laptop when mapping ends.

Started by mapping.launch.py. It keeps the latest /map in memory and writes it
to ``map_path`` (.pgm + .yaml) every ``autosave_period`` seconds and once more
on shutdown, so ending a mapping run is just Ctrl-C -- no map_saver_cli step,
and a crash loses at most one period of driving.

Why it holds the map itself rather than calling map_saver on shutdown:
Ctrl-C stops slam_toolbox at the same moment, so by the time a saver asked for
/map there would be nobody left to answer.

After the final save it copies the files to ``send_to`` (user@host) under
``remote_dir``. The copy runs detached, because ros2 launch kills its children
a few seconds after Ctrl-C and a copy over Tailscale can take longer. SSH runs
with BatchMode, so it never waits on a password prompt nobody can see: set up
a key once with ``ssh-copy-id user@host``. The result goes to
``<map dir>/send.log``. ``send_to:=none`` saves without sending.

    ros2 launch excavator_bringup mapping.launch.py send_to:=sw@100.85.64.75
"""

import subprocess
from pathlib import Path

import rclpy
from nav_msgs.msg import OccupancyGrid
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy

from excavator_perception.map_files import send_command, write_map


class MapAutosaver(Node):
    def __init__(self):
        super().__init__("map_autosaver")
        self.declare_parameter("map_path", "~/maps/pit_map")
        self.declare_parameter("send_to", "")
        self.declare_parameter("remote_dir", "mining-automation-lab/maps")
        self.declare_parameter("autosave_period", 30.0)
        self.map_path = Path(self.get_parameter("map_path").value).expanduser()
        # "none" as well as "": ROS cannot parse an empty value given as -p send_to:=
        send_to = self.get_parameter("send_to").value.strip()
        self.send_to = "" if send_to.lower() in ("", "none") else send_to
        self.remote_dir = self.get_parameter("remote_dir").value

        self.latest = None
        self.saved_stamp = None
        # slam_toolbox publishes /map latched (transient local); match it or the first map is missed.
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                         durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(OccupancyGrid, "map", self._on_map, qos)
        self.create_timer(float(self.get_parameter("autosave_period").value), self.save)
        self.get_logger().info(
            f"saving /map to {self.map_path}.yaml; "
            + (f"sends to {self.send_to}:~/{self.remote_dir} when mapping ends" if self.send_to
               else "not sending (send_to:=none)"))

    def _on_map(self, msg):
        self.latest = msg

    def save(self, log=True):
        """Write the latest map if it changed since the last write. Returns the files, or None."""
        msg = self.latest
        if msg is None:
            return None
        stamp = (msg.header.stamp.sec, msg.header.stamp.nanosec)
        if stamp == self.saved_stamp:
            return self.files
        info, origin = msg.info, msg.info.origin
        self.files = write_map(
            self.map_path, info.width, info.height, info.resolution,
            (origin.position.x, origin.position.y, origin.orientation.z, origin.orientation.w),
            msg.data)
        self.saved_stamp = stamp
        if log:                         # not on shutdown: the logger's ROS context is already gone
            self.get_logger().info(f"map saved: {info.width} x {info.height} @ {info.resolution} m",
                                   throttle_duration_sec=60.0)
        return self.files

    def finish(self):
        """Final save, then start the copy to the laptop and return without waiting for it."""
        files = self.save(log=False)
        if files is None:
            print("  map_autosaver: no map was ever received, nothing saved", flush=True)
            return
        print(f"  map_autosaver: final map saved to {files[1]}", flush=True)
        if not self.send_to:
            return
        files = list(files) + self._preview(files[0])
        log = self.map_path.parent / "send.log"
        command = send_command(files, self.send_to, self.remote_dir)
        with open(log, "w") as out:
            out.write(f"$ {command}\n")
            out.flush()
            # Its own session, so the process-group kill ros2 launch sends after Ctrl-C misses it.
            subprocess.Popen(["bash", "-c", f"{command} && echo sent || echo FAILED"],
                             stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
        print(f"  map_autosaver: sending to {self.send_to}:~/{self.remote_dir} "
              f"(result in {log})", flush=True)

    def _preview(self, pgm):
        """A 4x PNG next to the map for opening on the laptop. Optional, so never fatal."""
        try:
            from PIL import Image
            png = pgm.with_suffix(".png")
            with Image.open(pgm) as im:
                im.resize((im.width * 4, im.height * 4), Image.NEAREST).save(png)
            return [png]
        except Exception:
            return []


def main(args=None):
    rclpy.init(args=args)
    node = MapAutosaver()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        # Ctrl-C is how a mapping run ends, so this is the save that matters most.
        try:
            node.finish()
        except Exception as exc:
            print(f"  map_autosaver: final save failed: {exc}", flush=True)
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
