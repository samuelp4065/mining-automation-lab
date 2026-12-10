from setuptools import find_packages, setup

package_name = 'excavator_perception'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/config', ['config/aruco_map.yaml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Samuel P',
    maintainer_email='samuelp4065@gmail.com',
    description='ArUco detection and depth-based dig-target extraction.',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'aruco_localizer = excavator_perception.aruco_localizer_node:main',
            'proximity_monitor = excavator_perception.proximity_monitor:main',
            'limestone_monitor = excavator_perception.limestone_monitor:main',
            'fake_depth = excavator_perception.fake_depth:main',
            'gyro_bias_node = excavator_perception.gyro_bias_node:main',
            'tilt_publisher = excavator_perception.tilt_publisher:main',
            'map_autosaver = excavator_perception.map_autosaver:main',
        ],
    },
)
