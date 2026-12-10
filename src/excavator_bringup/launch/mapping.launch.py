"""One-time mapping run. Drive the pit once, save the map, never run this again.

    ros2 launch excavator_bringup mapping.launch.py
    # drive the machine over the whole working area, then Ctrl-C

This is SLAM only: it starts no motor driver. To drive by sending nav2 goals
while the map builds, use nav2_mapping.launch.py, which includes this file.

The map saves itself: map_autosaver writes ~/maps/pit_map.{pgm,yaml} every 30 s
and once more on Ctrl-C, then copies it to the laptop (send_to). That copy
needs an SSH key on the laptop, set up once with ssh-copy-id; the result is in
~/maps/send.log. send_to:=none saves without sending.

Afterwards use navigation.launch.py, which localises against the saved map with
AMCL instead of building a new one. Mapping once and localising thereafter
avoids accumulating SLAM drift during every shift.
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, NotSubstitution, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    bringup = get_package_share_directory("excavator_bringup")
    default_ekf = os.path.join(bringup, "config", "ekf.yaml")
    use_ekf = LaunchConfiguration("use_ekf")
    ekf_file = LaunchConfiguration("ekf_file")

    description = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(PathJoinSubstitution([
            FindPackageShare("excavator_description"), "launch", "description.launch.py",
        ]))
    )

    sensors = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(PathJoinSubstitution([
            FindPackageShare("excavator_bringup"), "launch", "sensors.launch.py",
        ]))
    )

    odometry = Node(
        package="excavator_control",
        executable="track_odometry",
        name="track_odometry",
        output="screen",
        parameters=[{"publish_tf": NotSubstitution(use_ekf)}],
    )

    # Map quality is bounded by odometry quality: every yaw error during the
    # mapping run is baked permanently into the map you then localise against.
    ekf = Node(
        package="robot_localization",
        executable="ekf_node",
        name="ekf_filter_node",
        output="screen",
        condition=IfCondition(use_ekf),
        parameters=[ekf_file],
    )

    slam = Node(
        package="slam_toolbox",
        executable="async_slam_toolbox_node",
        name="slam_toolbox",
        output="screen",
        parameters=[{
            "use_sim_time": False,
            "odom_frame": "odom",
            "map_frame": "map",
            "base_frame": "base_footprint",
            "scan_topic": "/scan",
            "mode": "mapping",
            "resolution": 0.05,
            # Declared by sensors.launch.py, so the scan and the map agree.
            "max_laser_range": ParameterValue(
                LaunchConfiguration("scan_range_max"), value_type=float),
            "minimum_travel_distance": 0.2,
            "minimum_travel_heading": 0.2,
        }],
    )

    autosaver = Node(
        package="excavator_perception",
        executable="map_autosaver",
        name="map_autosaver",
        output="screen",
        parameters=[{
            "map_path": LaunchConfiguration("map_path"),
            "send_to": LaunchConfiguration("send_to"),
        }],
    )

    return LaunchDescription([
        # Before the includes: they default it to false, and the first one wins.
        DeclareLaunchArgument(
            "level", default_value="true",
            description="Level the scan and costmaps with the camera's IMU, so a "
                        "bump does not turn the floor ahead into a wall."),
        DeclareLaunchArgument("use_ekf", default_value="true"),
        DeclareLaunchArgument("ekf_file", default_value=default_ekf),
        DeclareLaunchArgument("map_path", default_value=os.path.expanduser("~/maps/pit_map"),
                              description="Where the map is saved, without extension."),
        DeclareLaunchArgument("send_to", default_value="sw@100.85.64.75",
                              description="user@host the map is copied to when mapping ends "
                                          "(the laptop, over Tailscale); none to not send."),
        description, sensors, odometry, ekf, slam, autosaver,
    ])
