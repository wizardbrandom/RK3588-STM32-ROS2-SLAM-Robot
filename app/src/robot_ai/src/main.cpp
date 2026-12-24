#include "robot_ai/object_detector.hpp"

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  rclcpp::spin(robot_ai::make_detector());
  rclcpp::shutdown();
  return 0;
}
