"""Check sensor data, then activate localization and navigation in two stages."""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, GroupAction, IncludeLaunchDescription, LogInfo
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from nav2_common.launch import RewrittenYaml
from robot_readiness import when_ready


def generate_launch_description():
    share = get_package_share_directory('robot_bringup')
    nav_launch = os.path.join(get_package_share_directory('nav2_bringup'), 'launch')
    sim_time = LaunchConfiguration('use_sim_time')
    checks = {'use_sim_time': sim_time, 'require_chassis': LaunchConfiguration('require_chassis')}
    tree = os.path.join(share, 'config', 'behavior_tree', 'navigate_simple.xml')
    params = RewrittenYaml(
        source_file=os.path.join(share, 'config', 'nav2_params.yaml'),
        param_rewrites={
            'default_nav_to_pose_bt_xml': tree,
            'default_nav_through_poses_bt_xml': tree,
        },
    )

    def nav2_stage(filename, **arguments):
        # Each upstream launch owns its Lifecycle Manager. Scope its arguments
        # so the localization defaults cannot leak into the navigation launch.
        return GroupAction(actions=[IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(nav_launch, filename)),
            launch_arguments={
                'params_file': params,
                'use_sim_time': sim_time,
                'use_composition': 'False',
                'autostart': 'true',
                **arguments,
            }.items(),
        )])

    report_ready = when_ready('wait_navigation', [
        LogInfo(msg='Nav2 ready: localization, navigation nodes and goal service available'),
    ], **checks)
    # Only AMCL can supply map -> odom. Start it before checking this transform.
    start_navigation = when_ready('wait_localization', [
        nav2_stage('navigation_launch.py'),
        *report_ready,
    ], **checks)
    return LaunchDescription([
        DeclareLaunchArgument('use_sim_time', default_value='false'),
        DeclareLaunchArgument('require_chassis', default_value='false'),
        DeclareLaunchArgument('map', default_value=os.path.join(share, 'maps', 'map.yaml')),
        *when_ready('wait_sensors', [
            nav2_stage('localization_launch.py', map=LaunchConfiguration('map')),
            *start_navigation,
        ], **checks),
    ])
