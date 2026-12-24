"""Launch helpers shared by the real and simulated robots."""

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch.actions import LogInfo, RegisterEventHandler
from launch.event_handlers import OnProcessExit
from launch_ros.actions import Node


def after_success(process, actions, label):
    """Install the exit handler before starting even a short-lived process."""
    def on_exit(event, context):
        if context.is_shutdown:
            return []
        if event.returncode != 0:
            return [LogInfo(msg=f'[FAILED] {label} exited with {event.returncode}, skipping dependent actions')]
        return actions

    return [
        RegisterEventHandler(OnProcessExit(target_action=process, on_exit=on_exit)),
        process,
    ]


def when_ready(stage, actions, *, use_sim_time=False, require_chassis=False):
    config = Path(get_package_share_directory('robot_readiness')) / 'config' / 'readiness.yaml'
    checker = Node(
        package='robot_readiness', executable='readiness_checker', name=stage,
        parameters=[str(config), {
            'use_sim_time': use_sim_time,
            'require_chassis': require_chassis,
        }], output='screen')
    return after_success(checker, actions, stage)
