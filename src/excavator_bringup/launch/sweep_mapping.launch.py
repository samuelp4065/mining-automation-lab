"""Map from one parked spot by swinging the cab, for tools/mapping/sweep_map.py.

    ros2 launch excavator_bringup sweep_mapping.launch.py
    python3 tools/mapping/sweep_map.py --size 0.148        # SWINGS THE CAB

Camera, TF and /scan only: no odometry, SLAM, nav2 or motor driver, so the
tracks are not needed and nothing here can drive them. joint_state_bridge
(description.launch.py) owns the swingdrive. It reports the cab's angle into
TF and turns the cab when sweep_map.py asks on /swing/command.

/scan covers the whole circle here. It is cut in base_footprint while the
camera turns with the cab, and with the usual forward half a view swung past
~50 deg would fall outside it.

joint_mode:=simulate moves nothing, and TF pretends the cab turned. That is a
dry run of the pipeline: the map it makes is the same view pasted at every
angle, which is nonsense.

Only one process may own /dev/ttyUSB0: stop excavator_teleop, motor_node and
any other launch first.

Expected noise: with no track odometry, gyro_bias warns "no /odom" every 5 s
and imu_filter waits for imu/data_raw. Nothing here uses either.
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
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
    return LaunchDescription([
        # Before the includes: they declare these with other defaults, and the first one wins.
        DeclareLaunchArgument(
            "level", default_value="true",
            description="Level base_footprint with the camera's IMU, so a machine parked "
                        "on a slope does not see the floor as a wall."),
        DeclareLaunchArgument(
            "joint_mode", default_value="hardware",
            description="'simulate' moves nothing: TF pretends the cab turned."),
        DeclareLaunchArgument("scan_angle_min", default_value="-3.14159"),
        DeclareLaunchArgument("scan_angle_max", default_value="3.14159"),
        description, sensors,
    ])
