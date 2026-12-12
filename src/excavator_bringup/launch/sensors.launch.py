"""RealSense + cloud-to-scan conversion, shared by mapping and navigation.

The point cloud feeds two consumers with different needs:

  * point cloud -> pointcloud_to_laserscan -> /scan
        AMCL and slam_toolbox are 2D and require a LaserScan. Only points at
        obstacle height enter it, so the floor cannot.

  * point cloud -> nav2 voxel layers
        Height is exactly what distinguishes a limestone pile from a wall, so
        obstacle marking uses the cloud, never the scan. Enabling the cloud
        costs CPU; the decimation filter below keeps it affordable on an Orin.
"""

from ament_index_python.packages import PackageNotFoundError, get_package_prefix
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def _require_scan_package():
    """Name the fix, instead of launch's bare "package not found"."""
    try:
        get_package_prefix("pointcloud_to_laserscan")
    except PackageNotFoundError:
        raise RuntimeError(
            "pointcloud_to_laserscan is not installed, so there is no /scan. Run: "
            "sudo apt install ros-humble-pointcloud-to-laserscan") from None


def generate_launch_description():
    _require_scan_package()
    scan_min_height = LaunchConfiguration("scan_min_height")
    scan_range_max = LaunchConfiguration("scan_range_max")

    realsense = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution([
                FindPackageShare("realsense2_camera"), "launch", "rs_launch.py",
            ])
        ),
        launch_arguments={
            "align_depth.enable": "true",
            "pointcloud.enable": "true",
            "decimation_filter.enable": "true",   # keeps the cloud affordable
            "enable_gyro": "true",
            "enable_accel": "true",
            "unite_imu_method": "2",              # linear_interpolation
        }.items(),
    )

    # Madgwick turns the raw gyro/accel into an orientation estimate. Feed this
    # to robot_localization alongside track odometry: wheels carry translation,
    # the gyro carries heading. Skid-steer yaw from tracks alone is unreliable
    # by construction.
    # The D435i gyro has a bias of a few tenths of a degree per second. With no
    # magnetometer, Madgwick integrates it straight into the heading (22 deg a
    # minute on this unit). This node measures it whenever track odometry says
    # the machine is still and subtracts it, so it needs track_odometry
    # running -- both launch files that include this one start it.
    gyro_bias = Node(
        package="excavator_perception",
        executable="gyro_bias_node",
        name="gyro_bias",
        output="screen",
    )

    imu_filter = Node(
        package="imu_filter_madgwick",
        executable="imu_filter_madgwick_node",
        name="imu_filter",
        output="screen",
        parameters=[{
            "use_mag": False,
            "publish_tf": False,
            "world_frame": "enu",
        }],
        remappings=[
            ("imu/data_raw", "/imu/data_raw"),      # bias-corrected, from gyro_bias
            ("imu/data", "/imu/data"),
        ],
    )

    # Keeps base_footprint level on a bump, so the heights below stay heights
    # above ground. Uses the raw IMU, not /imu/data: that one waits for track
    # odometry, and this must not.
    tilt = Node(
        package="excavator_perception",
        executable="tilt_publisher",
        name="tilt_publisher",
        output="screen",
        condition=IfCondition(LaunchConfiguration("level")),
    )

    # The scan is cut from the cloud by HEIGHT above base_footprint, not by
    # image row. depthimage_to_laserscan takes the middle rows of the depth
    # image, and with the camera ~0.19 m up and pitched 5 deg down those rows
    # land on the gravel 1.2-3.3 m out: every beam was floor, and SLAM matched
    # a ring of it that moved with the machine.
    cloud_to_scan = Node(
        package="pointcloud_to_laserscan",
        executable="pointcloud_to_laserscan_node",
        name="pointcloud_to_laserscan",
        output="screen",
        parameters=[{
            # Level and on the floor, so min_height means height above ground.
            # This trusts the URDF camera mount: tools/navigation/check_floor.py.
            "target_frame": "base_footprint",
            "transform_tolerance": 0.05,
            "min_height": ParameterValue(scan_min_height, value_type=float),
            "max_height": 2.0,
            # Forward half by default. The camera sees ~70 deg of it, and the cab
            # may be swung up to ~50 deg before its view leaves this window.
            # sweep_mapping.launch.py widens it to the full circle.
            "angle_min": ParameterValue(LaunchConfiguration("scan_angle_min"), value_type=float),
            "angle_max": ParameterValue(LaunchConfiguration("scan_angle_max"), value_type=float),
            "angle_increment": 0.0087,      # 0.5 deg
            "scan_time": 0.033,
            "range_min": 0.50,              # nearer is the machine's own bucket and stick
            "range_max": ParameterValue(scan_range_max, value_type=float),
            "use_inf": True,                # nothing seen = no return, never a wall at max range
        }],
        remappings=[
            ("cloud_in", "/camera/camera/depth/color/points"),
            ("scan", "/scan"),
        ],
    )

    return LaunchDescription([
        DeclareLaunchArgument(
            "level", default_value="false",
            description="Level base_footprint with the camera's IMU. Must match "
                        "description.launch.py's level; mapping and navigation set both."),
        # 2026-12-10, from recorded depth: the far walls of the pit room are 6-10 m
        # away, so the old 5 m limit left SLAM ~6 beams to match. 8 m gives ~100.
        # The floor enters the scan where tilt error * range reaches min_height;
        # 0.60 m allows 4 deg at 8 m, against 2-3 deg of IMU error and bed slope.
        DeclareLaunchArgument(
            "scan_min_height", default_value="0.60",
            description="Lowest point, metres above the floor, that enters /scan. "
                        "Things between this and min_obstacle_height in "
                        "nav2_params.yaml (0.40) are missing from the map, but "
                        "the costmaps still see them live."),
        DeclareLaunchArgument(
            "scan_range_max", default_value="8.0",
            description="Furthest /scan return, metres. D435i depth noise grows "
                        "with range squared: measured ~23 cm at 7-8 m."),
        DeclareLaunchArgument(
            "scan_angle_min", default_value="-1.5708",
            description="First /scan bearing in base_footprint, radians. The cab "
                        "turns the camera, so a view swung past ~50 deg leaves the "
                        "default forward half."),
        DeclareLaunchArgument("scan_angle_max", default_value="1.5708",
                              description="Last /scan bearing in base_footprint, radians."),
        realsense,
        gyro_bias,
        imu_filter,
        tilt,
        cloud_to_scan,
    ])
