"""Background nodes for manual drive, behind the two forward interlocks.

Brings up the RealSense, the motor driver, and the two monitors that can stop
it driving forward -- the nodes that have no interactive terminal requirement
and can run under ros2 launch's log capture:

    proximity_monitor   something is close ahead
    limestone_monitor   the ground ahead is not limestone

On bare floor limestone_monitor blocks forward motion, as it should. To drive
the machine to the pit, switch it off for that run with limestone:=false.

teleop_keyboard is deliberately NOT included here. It reads raw keystrokes
via termios, which needs a real attached terminal; ros2 launch redirects
stdin for its child processes, so termios.tcgetattr() fails with
"Inappropriate ioctl for device" the instant the node starts. Run teleop in
its own terminal instead:

    ros2 launch excavator_bringup proximity_drive.launch.py
    # in a second terminal:
    ros2 run excavator_control teleop_keyboard

The servos genuinely turn -- there is no max_rpm:=0 safety net baked in here.
Keep the machine clear to move.

    ros2 launch excavator_bringup proximity_drive.launch.py max_rpm:=15.0

navigation.launch.py and nav2_mapping.launch.py include this file for their
drive:=true, with camera:=false because sensors.launch.py already owns it.
limestone:=false works on their command lines too.
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    max_rpm = LaunchConfiguration("max_rpm")
    stop_below = LaunchConfiguration("stop_below")
    release_above = LaunchConfiguration("release_above")
    patch = LaunchConfiguration("patch")
    limestone = LaunchConfiguration("limestone")

    # No laserscan and no point cloud: those are nav2/SLAM inputs. The gyro is
    # for limestone_monitor, which uses it to tell a frame blurred by a bump
    # from one with no limestone in it. Same IMU topic as sensors.launch.py.
    realsense = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution([
                FindPackageShare("realsense2_camera"), "launch", "rs_launch.py",
            ])
        ),
        launch_arguments={
            "align_depth.enable": "true",
            "enable_gyro": "true",
            "enable_accel": "true",
            "unite_imu_method": "2",
        }.items(),
        condition=IfCondition(LaunchConfiguration("camera")),
    )

    proximity_monitor = Node(
        package="excavator_perception",
        executable="proximity_monitor",
        name="proximity_monitor",
        output="screen",
        parameters=[{
            "stop_below": stop_below,
            "release_above": release_above,
            "patch": patch,
        }],
    )

    limestone_monitor = Node(
        package="excavator_perception",
        executable="limestone_monitor",
        name="limestone_monitor",
        output="screen",
        condition=IfCondition(limestone),
        parameters=[{"engine": LaunchConfiguration("limestone_engine")}],
    )

    motor_node = Node(
        package="excavator_control",
        executable="motor_node",
        name="motor_node",
        output="screen",
        parameters=[{
            "max_rpm": max_rpm,
            "require_proximity_ok": True,
            # The same switch as the monitor, so it can never be waiting for a
            # monitor that was not started, or ignoring one that was.
            "require_limestone_ok": ParameterValue(limestone, value_type=bool),
        }],
    )

    return LaunchDescription([
        DeclareLaunchArgument(
            "max_rpm", default_value="20.0",
            description="Hard ceiling on commanded wheel RPM."),
        DeclareLaunchArgument(
            "stop_below", default_value="1.00",
            description="Forward motion blocks below this distance, metres."),
        DeclareLaunchArgument(
            "release_above", default_value="1.20",
            description="Forward motion resumes above this distance, metres."),
        DeclareLaunchArgument(
            "patch", default_value="9",
            description="Depth sample patch size, pixels square."),
        DeclareLaunchArgument(
            "camera", default_value="true",
            description="Start the RealSense here. false when another launch "
                        "file already did: only one process can own it."),
        DeclareLaunchArgument(
            "limestone", default_value="true",
            description="Block forward motion when the ground ahead is not "
                        "limestone. false to drive on bare floor."),
        DeclareLaunchArgument(
            "limestone_engine", default_value="~/models/limestone-seg-fp16.engine",
            description="TensorRT engine of the limestone segmentation model."),
        realsense,
        proximity_monitor,
        limestone_monitor,
        motor_node,
    ])
