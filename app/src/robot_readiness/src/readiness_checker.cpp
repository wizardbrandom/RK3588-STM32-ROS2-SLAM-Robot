#include <chrono>
#include <cmath>
#include <deque>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <lifecycle_msgs/msg/state.hpp>
#include <lifecycle_msgs/srv/get_state.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/laser_scan.hpp>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>

using namespace std::chrono_literals;
using Clock = std::chrono::steady_clock;
using GetState = lifecycle_msgs::srv::GetState;
using Names = std::vector<std::string>;

// Single-threaded executor. Invalid, stale or repeated samples break the streak.
struct Stream
{
  std::string topic;
  double min_hz;
  std::deque<int64_t> stamps;
  Clock::time_point received;
  rclcpp::SubscriptionBase::SharedPtr subscription;
};

class ReadinessChecker : public rclcpp::Node
{
public:
  ReadinessChecker() : Node("readiness_checker")
  {
    const double timeout = positive("timeout", 30.0);
    max_age_ = positive("max_age", 0.5);
    const int frames = declare_parameter<int>("required_frames", 5);
    if (frames < 2) {
      throw std::invalid_argument("required_frames must be at least 2");
    }
    required_ = static_cast<size_t>(frames);
    auto streams = declare_parameter<Names>("streams", Names{});
    if (declare_parameter<bool>("require_chassis", false)) {
      streams.push_back("wheels");
      streams.push_back("imu");
    }
    for (const auto & name : streams) {
      add_stream(name);
    }
    for (const auto & pair : declare_parameter<Names>("transforms", Names{})) {
      const auto divider = pair.find('/');
      if (divider == std::string::npos || divider == 0 || divider + 1 == pair.size()) {
        throw std::invalid_argument("Expected parent/child transform: " + pair);
      }
      transforms_.emplace_back(pair.substr(0, divider), pair.substr(divider + 1));
    }
    if (!transforms_.empty()) {
      buffer_ = std::make_unique<tf2_ros::Buffer>(get_clock());
      listener_ = std::make_unique<tf2_ros::TransformListener>(*buffer_, this, false);
    }
    services_ = declare_parameter<Names>("services", Names{});
    for (const auto & name : declare_parameter<Names>("lifecycle_nodes", Names{})) {
      auto probe = std::make_shared<LifecycleProbe>();
      probe->client = create_client<GetState>(name + "/get_state");
      lifecycle_.push_back(probe);
    }
    if (streams_.empty() && transforms_.empty() && services_.empty() && lifecycle_.empty()) {
      throw std::invalid_argument("No readiness checks configured for this stage");
    }
    deadline_ = Clock::now() + std::chrono::duration_cast<Clock::duration>(
      std::chrono::duration<double>(timeout));
    timer_ = create_wall_timer(50ms, [this] { check(); });
    RCLCPP_INFO(get_logger(), "Waiting for dependencies (timeout %.1fs)", timeout);
  }

  int result() const { return result_; }

private:
  struct LifecycleProbe
  {
    rclcpp::Client<GetState>::SharedPtr client;
    Clock::time_point next_poll{};
    Clock::time_point active_until{};
  };

  double positive(const std::string & name, double fallback)
  {
    const double value = declare_parameter<double>(name, fallback);
    if (!std::isfinite(value) || value <= 0) {
      throw std::invalid_argument("Expected positive parameter: " + name);
    }
    return value;
  }

  template<class Message, class Validate>
  void subscribe(Stream & stream, Validate valid)
  {
    stream.subscription = create_subscription<Message>(
      stream.topic, rclcpp::SensorDataQoS(),
      [this, &stream, valid](typename Message::ConstSharedPtr message) {
        const rclcpp::Time stamp(message->header.stamp);
        const double age = (now() - stamp).seconds();
        auto & samples = stream.stamps;
        if (stamp.nanoseconds() <= 0 || age < -0.05 || age > max_age_ || !valid(*message)) {
          samples.clear();
          return;
        }
        if (!samples.empty() && (stamp.nanoseconds() <= samples.back() ||
          stamp.nanoseconds() - samples.back() > max_age_ * 1e9))
        {
          samples.clear();
        }
        samples.push_back(stamp.nanoseconds());
        if (samples.size() > required_) {
          samples.pop_front();
        }
        stream.received = Clock::now();
      });
  }

  void add_stream(const std::string & name)
  {
    streams_.emplace_back();
    auto & stream = streams_.back();
    stream.topic = declare_parameter<std::string>(name + ".topic", "");
    stream.min_hz = positive(name + ".min_hz", 5.0);
    if (name == "depth" || name == "rgb") {
      subscribe<sensor_msgs::msg::Image>(stream, [name](const auto & image) {
        const bool depth = name == "depth";
        const bool format_ok = depth ?
          (image.encoding == "16UC1" || image.encoding == "mono16") :
          (image.encoding == "rgb8" || image.encoding == "bgr8");
        return format_ok && image.width && image.height &&
               image.step >= static_cast<size_t>(image.width) * (depth ? 2 : 3) &&
               image.data.size() == static_cast<size_t>(image.step) * image.height;
      });
    } else if (name == "scan") {
      subscribe<sensor_msgs::msg::LaserScan>(stream, [](const auto & scan) {
        return !scan.header.frame_id.empty() && !scan.ranges.empty() &&
               scan.range_max > scan.range_min && std::isfinite(scan.angle_increment) &&
               scan.angle_increment != 0.0f;
      });
    } else if (name == "odom" || name == "wheels") {
      subscribe<nav_msgs::msg::Odometry>(stream, [](const auto & odom) {
        return !odom.header.frame_id.empty() && std::isfinite(odom.twist.twist.linear.x) &&
               std::isfinite(odom.twist.twist.angular.z);
      });
    } else if (name == "imu") {
      subscribe<sensor_msgs::msg::Imu>(stream, [](const auto & imu) {
        return std::isfinite(imu.angular_velocity.z) && std::isfinite(imu.linear_acceleration.x);
      });
    } else {
      throw std::invalid_argument("Unknown stream: " + name);
    }
  }

  bool active(const std::shared_ptr<LifecycleProbe> & probe, Clock::time_point current)
  {
    if (!probe->client->service_is_ready()) {
      probe->active_until = {};
      return false;
    }
    if (current >= probe->next_poll) {
      probe->next_poll = current + 500ms;
      probe->client->prune_pending_requests();
      probe->client->async_send_request(std::make_shared<GetState::Request>(),
        [probe](rclcpp::Client<GetState>::SharedFuture response) {
          const bool ready = response.get()->current_state.id ==
            lifecycle_msgs::msg::State::PRIMARY_STATE_ACTIVE;
          probe->active_until = ready ? Clock::now() + 1s : Clock::time_point{};
        });
    }
    return current < probe->active_until;
  }

  void check()
  {
    const auto current = Clock::now();
    std::string pending;
    for (const auto & stream : streams_) {
      const auto & samples = stream.stamps;
      if (samples.size() < required_ ||
        std::chrono::duration<double>(current - stream.received).count() > max_age_ ||
        now().nanoseconds() - samples.back() > max_age_ * 1e9 ||
        (required_ - 1) * 1e9 < stream.min_hz * (samples.back() - samples.front()))
      {
        pending += " " + stream.topic;
      }
    }
    for (const auto & [parent, child] : transforms_) {
      try {
        const auto tf = buffer_->lookupTransform(parent, child, tf2::TimePointZero);
        const rclcpp::Time stamp(tf.header.stamp);
        // Static transforms are timeless. AMCL can post-date map->odom by its tolerance.
        if (stamp.nanoseconds() == 0 || (now() - stamp).seconds() <= max_age_) {
          continue;
        }
      } catch (const tf2::TransformException &) {
        // Missing frames are normal while the publishers are starting.
      }
      pending += " TF:" + parent + "->" + child;
    }
    if (!services_.empty()) {
      const auto graph = get_service_names_and_types();
      for (const auto & service : services_) {
        if (!graph.count(service)) {
          pending += " service:" + service;
        }
      }
    }
    for (const auto & probe : lifecycle_) {
      if (!active(probe, current)) {
        pending += std::string(" inactive:") + probe->client->get_service_name();
      }
    }
    if (pending.empty()) {
      RCLCPP_INFO(get_logger(), "Dependencies ready");
      result_ = 0;
    } else if (current >= deadline_) {
      RCLCPP_ERROR(get_logger(), "Readiness timeout. Missing or stale:%s", pending.c_str());
      result_ = 2;
    } else {
      return;
    }
    rclcpp::shutdown();
  }

  int result_ = 1;
  size_t required_;
  double max_age_;
  Clock::time_point deadline_;
  std::deque<Stream> streams_;  // Stable references for subscription callbacks.
  std::vector<std::pair<std::string, std::string>> transforms_;
  std::unique_ptr<tf2_ros::Buffer> buffer_;
  std::unique_ptr<tf2_ros::TransformListener> listener_;
  Names services_;
  std::vector<std::shared_ptr<LifecycleProbe>> lifecycle_;
  rclcpp::TimerBase::SharedPtr timer_;
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  try {
    auto checker = std::make_shared<ReadinessChecker>();
    rclcpp::spin(checker);
    return checker->result();
  } catch (const std::exception & error) {
    RCLCPP_ERROR(rclcpp::get_logger("readiness_checker"), "%s", error.what());
    rclcpp::shutdown();
    return 1;
  }
}
