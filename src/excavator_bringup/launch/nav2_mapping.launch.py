"""Build the map by sending nav2 goals: SLAM and nav2 running together.

    ros2 launch excavator_bringup nav2_mapping.launch.py               # dry run, nothing moves
    ros2 launch excavator_bringup nav2_mapping.launch.py drive:=true   # MOVES THE TRACKS

    # second terminal: step outwards into unmapped ground, a metre or so at a time
    python3 tools/navigation/nav_goal.py 1.0 0

Ctrl-C ends the run. The map saves itself to ~/maps/pit_map every 30 s and on
exit, OVERWRITING the last one: pass map_path:=/some/where/else to keep it.
Then localise against it with navigation.launch.py.

How it differs from the other two launch files:

    mapping.launch.py        SLAM only. You drive, with teleop.
    nav2_mapping.launch.py   SLAM + nav2. nav2 drives, to goals you send.
    navigation.launch.py     nav2 against a finished map, with AMCL.

slam_toolbox does both jobs that map_server and AMCL do in navigation.launch.py:
it publishes /map and owns map -> odom. Never run either of those alongside it.

(0, 0) is wherever the machine stands at launch, facing +x. Park it where it
will normally start: navigation.launch.py assumes that same pose. Goals must
fall inside the map built so far, which grows about scan_range_max ahead of
the camera, so reach a far corner in several steps. nav2 may plan through
unmapped ground; the live costmap and the proximity interlock are what stop
it there, so watch the machine.

Every argument of mapping.launch.py works here too (map_path, send_to, use_ekf,
scan_range_max, ...).
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def _include(package, filename, **kwargs):
    return IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution([FindPackageShare(package), "launch", filename])),
        **kwargs)


def generate_launch_description():
    bringup = get_package_share_directory("excavator_bringup")
    params_file = LaunchConfiguration("params_file")

    # URDF, camera, scan, odometry, EKF, slam_toolbox and the map autosaver.
    mapping = _include("excavator_bringup", "mapping.launch.py")

    # nav2_bringup's own bringup_launch.py would add map_server + AMCL, or a
    # second slam_toolbox with slam:=True. Its navigation_launch.py is only
    # the planner, controller and behaviours, which is what is wanted here.
    # It expects this container to exist, and the costmaps read their
    # parameters from the container, so it takes the params file too.
    container = Node(
        package="rclcpp_components",
        executable="component_container_isolated",
        name="nav2_container",
        output="screen",
        parameters=[params_file, {"autostart": True}],
        remappings=[("/tf", "tf"), ("/tf_static", "tf_static")],
    )
    nav2 = _include(
        "nav2_bringup", "navigation_launch.py",
        launch_arguments={
            "params_file": params_file,
            "use_sim_time": "false",
            "autostart": "true",
            "use_composition": "True",
            "container_name": "nav2_container",
        }.items())

    track_drive = _include(
        "excavator_bringup", "proximity_drive.launch.py",
        condition=IfCondition(LaunchConfiguration("drive")),
        # max_rpm goes with nav2's speed limits: see navigation.launch.py.
        launch_arguments={"camera": "false", "max_rpm": "30.0"}.items())

    return LaunchDescription([
        DeclareLaunchArgument(
            "drive", default_value="false",
            description="true connects /cmd_vel to the tracks (motor_node + "
                        "proximity and limestone interlocks). false is a dry run: nav2 "
                        "plans and commands, nothing moves."),
        DeclareLaunchArgument(
            "params_file", default_value=os.path.join(bringup, "config", "nav2_params.yaml"),
            description="nav2 parameters, shared with navigation.launch.py."),
        mapping,
        container,
        nav2,
        track_drive,
    ])
