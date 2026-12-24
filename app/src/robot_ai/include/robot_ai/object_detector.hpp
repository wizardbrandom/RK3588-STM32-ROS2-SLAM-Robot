#pragma once

#include <rclcpp/rclcpp.hpp>

namespace robot_ai {
rclcpp::Node::SharedPtr make_detector(const rclcpp::NodeOptions& opts = rclcpp::NodeOptions());
}
