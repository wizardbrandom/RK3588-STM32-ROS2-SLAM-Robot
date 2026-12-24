"""Exercise the installed checker with synthetic ROS messages, without a robot."""
import os
import subprocess
import time
import unittest

from ament_index_python.packages import get_package_prefix, get_package_share_directory
from launch import LaunchDescription, LaunchService
from launch.actions import ExecuteProcess, OpaqueFunction
import rclpy
from lifecycle_msgs.msg import State
from lifecycle_msgs.srv import GetState
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Image, Imu, LaserScan
from geometry_msgs.msg import TransformStamped
from tf2_ros import StaticTransformBroadcaster
from robot_readiness import after_success


def test_launch_only_continues_after_success():
    for result in (0, 2):
        started = []
        process = ExecuteProcess(cmd=['python3', '-c', f'raise SystemExit({result})'])
        dependent = OpaqueFunction(function=lambda context: started.append(True))
        service = LaunchService()
        service.include_launch_description(LaunchDescription(
            after_success(process, [dependent], 'fixture')))
        service.run()
        assert started == ([True] if result == 0 else [])


class ReadinessTest(unittest.TestCase):
    def setUp(self):
        rclpy.init()
        self.addCleanup(rclpy.shutdown)
        self.node = rclpy.create_node('readiness_fixture')
        self.addCleanup(self.node.destroy_node)
        self.publisher = self.node.create_publisher(
            Image, '/test_depth', rclpy.qos.qos_profile_sensor_data)

    def start_checker(self, *args, stage='wait_depth'):
        executable = os.path.join(get_package_prefix('robot_readiness'),
                                  'lib', 'robot_readiness', 'readiness_checker')
        config = os.path.join(get_package_share_directory('robot_readiness'),
                              'config', 'readiness.yaml')
        process = subprocess.Popen([
            executable, '--ros-args', '-r', f'__node:={stage}',
            '--params-file', config, '-r', '/depth/image_raw:=/test_depth', *args])
        self.addCleanup(process.wait, timeout=5)
        self.addCleanup(process.kill)
        return process

    def publish_for(self, duration, valid=True):
        end = time.monotonic() + duration
        while time.monotonic() < end:
            msg = Image(width=1, height=1, step=2, encoding='16UC1')
            msg.header.stamp = self.node.get_clock().now().to_msg()
            if valid:
                msg.data = [1, 0]
            self.publisher.publish(msg)
            rclpy.spin_once(self.node, timeout_sec=0.02)

    def test_waits_for_valid_frames_tf_and_active_state(self):
        state = State.PRIMARY_STATE_INACTIVE

        def get_state(request, response):
            response.current_state.id = state
            return response

        self.node.create_service(GetState, '/test_driver/get_state', get_state)
        process = self.start_checker('-p', 'lifecycle_nodes:=[/test_driver]',
                                     '-p', 'transforms:=[test_base/test_laser]')
        self.publish_for(1)
        self.assertIsNone(process.poll())
        broadcaster = StaticTransformBroadcaster(self.node)
        tf = TransformStamped(child_frame_id='test_laser')
        tf.header.frame_id = 'test_base'
        tf.transform.rotation.w = 1.0
        broadcaster.sendTransform(tf)
        self.publish_for(0.5)
        self.assertIsNone(process.poll())
        self.publish_for(0.4, valid=False)
        state = State.PRIMARY_STATE_ACTIVE
        self.publish_for(0.5, valid=False)
        self.assertIsNone(process.poll())
        self.publish_for(1)
        self.assertEqual(process.wait(timeout=3), 0)

    def test_timeout_without_clock(self):
        process = self.start_checker('-p', 'use_sim_time:=true', '-p', 'wait_depth:timeout:=0.5')
        self.assertEqual(process.wait(timeout=5), 2)

    def test_hardware_requires_fresh_wheels_and_imu(self):
        process = self.start_checker(
            '-p', 'require_chassis:=true', '-r', '/scan:=/test_scan',
            '-r', '/odom:=/test_odom', '-r', '/odom_raw:=/test_wheels',
            '-r', '/imu:=/test_imu', '-r', '/tf_static:=/test_tf_static',
            stage='wait_sensors')
        qos = rclpy.qos.qos_profile_sensor_data
        scan_pub = self.node.create_publisher(LaserScan, '/test_scan', qos)
        odom_pub = self.node.create_publisher(Odometry, '/test_odom', qos)
        wheel_pub = self.node.create_publisher(Odometry, '/test_wheels', qos)
        imu_pub = self.node.create_publisher(Imu, '/test_imu', qos)
        from tf2_msgs.msg import TFMessage
        tf_pub = self.node.create_publisher(TFMessage, '/test_tf_static', rclpy.qos.QoSProfile(
            depth=1, durability=rclpy.qos.DurabilityPolicy.TRANSIENT_LOCAL))
        tree = TFMessage()
        for parent, child in [('odom', 'base_footprint'), ('base_footprint', 'laser')]:
            transform = TransformStamped(child_frame_id=child)
            transform.header.frame_id = parent
            transform.transform.rotation.w = 1.0
            tree.transforms.append(transform)
        tf_pub.publish(tree)
        scan = LaserScan(range_max=8.0, angle_increment=0.1, ranges=[1.0, 2.0])
        scan.header.frame_id = 'laser'
        odom = Odometry(child_frame_id='base_footprint')
        odom.header.frame_id = 'odom'
        imu = Imu()
        imu.header.frame_id = 'imu_link'
        for feedback in (False, True):
            end = time.monotonic() + 1.5
            while time.monotonic() < end and process.poll() is None:
                stamp = self.node.get_clock().now().to_msg()
                scan.header.stamp = odom.header.stamp = imu.header.stamp = stamp
                scan_pub.publish(scan)
                odom_pub.publish(odom)
                if feedback:
                    wheel_pub.publish(odom)
                    imu_pub.publish(imu)
                rclpy.spin_once(self.node, timeout_sec=0.02)
            if not feedback:
                self.assertIsNone(process.poll())
        self.assertEqual(process.wait(timeout=3), 0)
