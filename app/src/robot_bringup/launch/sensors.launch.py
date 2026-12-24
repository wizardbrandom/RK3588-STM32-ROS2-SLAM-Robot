"""Sensor bringup — RPLIDAR A1 + Astra Pro Depth + RGB.

Algorithm stack:
  - robot_rplidar (自研: SLAMTEC SDK v2.1.0): Sensitivity scan + angle_compensate
  - astra_camera (开源: OpenNI2):             depth stream  (/depth/image_raw)
  - v4l2_camera  (开源: UVC):                color stream (/camera/color/image_raw, YUYV 640x480)

Usage:
    ros2 launch robot_bringup sensors.launch.py
"""

import os
from ament_index_python.packages import PackageNotFoundError, get_package_prefix, get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, GroupAction, IncludeLaunchDescription, LogInfo, OpaqueFunction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare
from robot_readiness import when_ready


def optional_driver(package, executable, actions):
	"""Keep laser navigation available on installations without vision packages."""
	def resolve(context):
		try:
			binary = os.path.join(get_package_prefix(package), 'lib', package, executable)
			if os.access(binary, os.X_OK):
				return actions
		except PackageNotFoundError:
			pass
		return [LogInfo(msg=f'[WARN] Missing {package}/{executable}, skipping this vision branch')]

	return OpaqueFunction(function=resolve)


def generate_launch_description():
	pkg_bringup = get_package_share_directory('robot_bringup')

	# RPLIDAR A1 — 360° on top plate, no body occlusion
	# SLAMTEC official SDK (robot_rplidar), Sensitivity mode, angle_compensate
	lidar = Node(
		package='robot_rplidar',
		executable='rplidar_node',
		name='rplidar_node',
		parameters=[{
			'channel_type': 'serial',
			'serial_port': '/dev/ttyUSB0',
			'serial_baudrate': 115200,
			'frame_id': 'laser',
			'angle_compensate': True,
			'scan_mode': 'Sensitivity',
			'scan_frequency': 10.0,
		}],
		output='screen',
	)

	# Astra Pro depth (OpenNI2) — YAML params (--ros-args -p incompatible)
	astra_depth = Node(
		package='astra_camera',
		executable='astra_camera_node',
		name='astra_camera',
		parameters=[os.path.join(pkg_bringup, 'config', 'astra_params.yaml')],
		output='screen',
	)

	# Astra Pro RGB (UVC) — separate device node, v4l2 driver
	# Must start AFTER depth to avoid USB interface contention (2bc5:0403 vs 2bc5:0501)
	astra_rgb = Node(
		package='v4l2_camera',
		executable='v4l2_camera_node',
		name='v4l2_camera',
		parameters=[os.path.join(pkg_bringup, 'config', 'astra_rgb.yaml')],
		output='screen',
		remappings=[
			('/image_raw', '/camera/color/image_raw'),
		],
	)

	ai = IncludeLaunchDescription(PythonLaunchDescriptionSource(
		PathJoinSubstitution([FindPackageShare('robot_ai'), 'launch', 'ai.launch.py'])))
	start_ai = GroupAction(
		condition=IfCondition(LaunchConfiguration('enable_ai')),
		actions=when_ready('wait_rgb', [optional_driver('robot_ai', 'object_detector_node', [ai])]),
	)
	start_rgb = optional_driver('v4l2_camera', 'v4l2_camera_node', [astra_rgb, start_ai])
	return LaunchDescription([
		DeclareLaunchArgument('enable_ai', default_value='false'),
		lidar,
		optional_driver('astra_camera', 'astra_camera_node', [
			astra_depth,
			*when_ready('wait_depth', [start_rgb]),
		]),
	])
