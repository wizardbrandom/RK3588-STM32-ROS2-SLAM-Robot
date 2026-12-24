"""Start robot and sensors concurrently. Camera failures only block vision."""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


def generate_launch_description():
    launch_dir = os.path.join(get_package_share_directory('robot_bringup'), 'launch')

    def include(filename, **arguments):
        return IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(launch_dir, filename)),
            launch_arguments=arguments.items(),
        )

    return LaunchDescription([
        DeclareLaunchArgument('enable_ai', default_value='true'),
        include('base.launch.py'),
        include('sensors.launch.py', enable_ai=LaunchConfiguration('enable_ai')),
        include('navigation.launch.py', require_chassis='true'),
    ])
