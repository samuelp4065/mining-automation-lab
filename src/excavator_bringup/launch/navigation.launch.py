"""Runtime navigation: localise against the saved map and avoid obstacles.

No SLAM and no RTAB-Map. The map is built once by mapping.launch.py; from then
on AMCL localises against it, which is both lighter and drift-free compared to
running SLAM continuously.

    ros2 launch excavator_bringup navigation.launch.py map:=/home/ae/maps/pit_map.yaml

Obstacle avoidance is height-aware: see the voxel_layer comments in
config/nav2_params.yaml for the bands that separate a diggable limestone pile
from a genuine obstacle.

Odometry comes from an EKF fusing track encoders (translation) with the D435i
gyro (heading) -- see config/ekf.yaml for why that split matters on a
skid-steer machine. Pass use_ekf:=false to fall back to raw track odometry,
which will drift in yaw on every turn.

Driving is opt-in
-----------------
By default nothing subscribes to the /cmd_vel nav2 publishes: the full stack
plans, localises and builds costmaps, but the tracks never turn. That is the
dry run -- send a goal and check the path in RViz and the sign of /cmd_vel
before trusting it with the machine. drive:=true adds motor_node, gated by
proximity_monitor and limestone_monitor exactly as in proximity_drive.launch.py
(limestone:=false switches the second one off):

    ros2 launch excavator_bringup navigation.launch.py drive:=true

Goals: RViz's "Nav2 Goal" tool, or tools/navigation/nav_goal.py.

ArUco markers
-------------
aruco:=true adds aruco_localizer with correct_amcl: whenever a marker in
~/maps/aruco_map.yaml is in good view and AMCL has no pose or disagrees with
it, AMCL is re-seeded from the marker. That also places AMCL at start-up, so
--set-pose is only needed when no marker is in view. The marker map comes from
tools/navigation/aruco_survey.py, run with this launch file and aruco:=false
(see tools/navigation/README.md):

    ros2 launch excavator_bringup navigation.launch.py aruco:=true
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import (
    LaunchConfiguration, NotSubstitution, PathJoinSubstitution,
)
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    bringup = get_package_share_directory("excavator_bringup")
    default_params = os.path.join(bringup, "config", "nav2_params.yaml")
    default_ekf = os.path.join(bringup, "config", "ekf.yaml")

    map_yaml = LaunchConfiguration("map")
    params_file = LaunchConfiguration("params_file")
    ekf_file = LaunchConfiguration("ekf_file")
    use_ekf = LaunchConfiguration("use_ekf")
    drive = LaunchConfiguration("drive")
    aruco = LaunchConfiguration("aruco")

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

    # Exactly one node may own odom -> base_footprint. When the EKF runs it
    # takes that job, so the raw odometry must stop broadcasting or TF will
    # flip between two disagreeing transforms for the same frame pair.
    odometry = Node(
        package="excavator_control",
        executable="track_odometry",
        name="track_odometry",
        output="screen",
        parameters=[{"publish_tf": NotSubstitution(use_ekf)}],
    )

    ekf = Node(
        package="robot_localization",
        executable="ekf_node",
        name="ekf_filter_node",
        output="screen",
        condition=IfCondition(use_ekf),
        parameters=[ekf_file],
    )

    nav2 = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(PathJoinSubstitution([
            FindPackageShare("nav2_bringup"), "launch", "bringup_launch.py",
        ])),
        launch_arguments={
            "map": map_yaml,
            "params_file": params_file,
            "use_sim_time": "false",
            "autostart": "true",
        }.items(),
    )

    # motor_node behind the interlocks. They sit underneath nav2, not instead
    # of it: the costmaps steer around what they can see, and these stop
    # forward travel if something is close ahead anyway, or if the ground ahead
    # is not limestone, which no costmap knows.
    track_drive = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(PathJoinSubstitution([
            FindPackageShare("excavator_bringup"), "launch", "proximity_drive.launch.py",
        ])),
        condition=IfCondition(drive),
        launch_arguments={
            "camera": "false",
            # A ceiling, not a target: nav2's limits in nav2_params.yaml
            # (0.11 m/s, 0.4 rad/s) come to ~28 rpm. Raising one without the
            # other either clips nav2's turns or lets it plan arcs the tracks
            # cannot follow.
            "max_rpm": "30.0",
        }.items(),
    )

    # Fixes from surveyed markers re-seed AMCL. correct_amcl, never publish_tf:
    # AMCL already owns map -> odom here, and two owners make TF flip.
    aruco_localizer = Node(
        package="excavator_perception",
        executable="aruco_localizer",
        name="aruco_localizer",
        output="screen",
        condition=IfCondition(aruco),
        parameters=[{
            "map_file": LaunchConfiguration("aruco_map"),
            "correct_amcl": True,
            "debug_image": LaunchConfiguration("aruco_debug"),
        }],
    )

    return LaunchDescription([
        # Before the includes: they default it to false, and the first one wins.
        DeclareLaunchArgument(
            "level", default_value="true",
            description="Level the scan and costmaps with the camera's IMU, so a "
                        "bump does not turn the floor ahead into a wall."),
        DeclareLaunchArgument(
            "map", default_value=os.path.expanduser("~/maps/pit_map.yaml"),
            description="Saved map from the one-time mapping.launch.py run."),
        DeclareLaunchArgument(
            "params_file", default_value=default_params,
            description="nav2 parameters, including the height-banded costmaps."),
        DeclareLaunchArgument(
            "ekf_file", default_value=default_ekf,
            description="robot_localization EKF configuration."),
        DeclareLaunchArgument(
            "use_ekf", default_value="true",
            description="Fuse track odometry with the IMU. False uses raw track "
                        "odometry, which drifts in yaw on every skid-steer turn."),
        DeclareLaunchArgument(
            "drive", default_value="false",
            description="true connects /cmd_vel to the tracks (motor_node + "
                        "proximity and limestone interlocks). false is a dry run: nav2 "
                        "plans and commands, nothing moves."),
        DeclareLaunchArgument(
            "aruco", default_value="false",
            description="Re-seed AMCL from surveyed ArUco markers (aruco_localizer, "
                        "correct_amcl). Needs aruco_map from tools/navigation/aruco_survey.py; "
                        "keep false while surveying."),
        DeclareLaunchArgument(
            "aruco_map", default_value=os.path.expanduser("~/maps/aruco_map.yaml"),
            description="Surveyed marker map, in the frame of the map above."),
        DeclareLaunchArgument(
            "aruco_debug", default_value="false",
            description="Publish /aruco/debug_image with detections drawn on."),
        description,
        sensors,
        odometry,
        ekf,
        nav2,
        track_drive,
        aruco_localizer,
    ])
