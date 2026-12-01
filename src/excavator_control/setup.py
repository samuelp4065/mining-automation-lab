from setuptools import find_packages, setup

package_name = 'excavator_control'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Samuel P',
    maintainer_email='samuelp4065@gmail.com',
    description='LSS servo bus, tracks, swingdrive and linear-actuator control.',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'motor_node = excavator_control.motor_node:main',
            'track_odometry = excavator_control.track_odometry:main',
            'joint_state_bridge = excavator_control.joint_state_bridge:main',
            'arm_controller = excavator_control.arm_controller:main',
            'teleop_keyboard = excavator_control.teleop_keyboard:main',
        ],
    },
)
