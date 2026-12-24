// Runs real ROS subscriptions, preprocessing and YOLO postprocessing on a CPU.
// Only the RKNN C entry points are substituted. No test implementation is installed.
#include <atomic>
#include <chrono>
#include <thread>
#include <gtest/gtest.h>
#include <sensor_msgs/msg/image.hpp>
#include <vision_msgs/msg/detection2_d_array.hpp>
#include "robot_ai/object_detector.hpp"
#include "robot_ai/rknn_engine.hpp"

using namespace std::chrono_literals;
using Image = sensor_msgs::msg::Image;
using Detections = vision_msgs::msg::Detection2DArray;

namespace {
std::atomic<bool> busy{false}, hold{false};
const uint8_t* input = nullptr;
int acquired = 0, released = 0;
}  // namespace

int rknn_init(rknn_context* ctx, void*, uint32_t, uint32_t, rknn_init_extend*) {
  *ctx = 1;
  return 0;
}
int rknn_set_core_mask(rknn_context, rknn_core_mask) { return 0; }
int rknn_destroy(rknn_context) { return 0; }
int rknn_query(rknn_context, rknn_query_cmd cmd, void* data, uint32_t) {
  if (cmd == RKNN_QUERY_IN_OUT_NUM) {
    auto& io = *static_cast<rknn_input_output_num*>(data);
    io.n_input = 1;
    io.n_output = 9;
  } else {
    auto& attr = *static_cast<rknn_tensor_attr*>(data);
    attr.n_dims = 4;
    attr.dims[0] = 1;
    if (cmd == RKNN_QUERY_INPUT_ATTR) {
      attr.fmt = RKNN_TENSOR_NHWC;
      attr.dims[1] = attr.dims[2] = 32;
      attr.dims[3] = 3;
    } else {
      const uint32_t channels[] = {64, 80, 1};
      attr.dims[1] = channels[attr.index % 3];
      attr.dims[2] = attr.dims[3] = 1;
    }
  }
  return 0;
}
int rknn_inputs_set(rknn_context, uint32_t, rknn_input inputs[]) {
  EXPECT_EQ(inputs[0].size, 32u * 32 * 3);
  input = static_cast<uint8_t*>(inputs[0].buf);
  return 0;
}
int rknn_run(rknn_context, rknn_run_extend*) {
  const auto first = *input;
  if (first == 255) return -1;
  busy = true;
  const auto deadline = std::chrono::steady_clock::now() + 3s;
  while (hold && std::chrono::steady_clock::now() < deadline) std::this_thread::sleep_for(1ms);
  EXPECT_EQ(first, *input);
  busy = false;
  return 0;
}
int rknn_outputs_get(rknn_context, uint32_t n, rknn_output out[], rknn_output_extend*) {
  static float empty[80]{}, score[80]{0.9f};
  // One centered detection, with the four sides inside the test image.
  static float box[64]{};
  for (int i = 0; i < 64; i += 16) {
    box[i] = 16;
    box[i + 1] = 15;
  }
  for (uint32_t i = 0; i < n; ++i) out[i].buf = (i == 1 || i == 2) ? score : empty;
  out[0].buf = box;
  ++acquired;
  return 0;
}
int rknn_outputs_release(rknn_context, uint32_t, rknn_output[]) {
  EXPECT_LT(released, acquired);
  ++released;
  return 0;
}

TEST(Engine, BorrowsPixelsAndReleasesSuccessfulOutputsExactlyOnce) {
  acquired = released = 0;
  {
    robot_ai::RknnEngine engine;
    ASSERT_TRUE(engine.init(__FILE__));
    uint8_t image[32 * 32 * 3]{};
    EXPECT_FALSE(engine.run(image, sizeof(image) - 1));
    ASSERT_TRUE(engine.run(image, sizeof(image)));
    EXPECT_EQ(input, image);
    image[0] = 255;
    EXPECT_FALSE(engine.run(image, sizeof(image)));
    EXPECT_EQ(released, 1);
    image[0] = 0;
    EXPECT_TRUE(engine.run(image, sizeof(image)));
  }
  EXPECT_EQ(acquired, 2);
  EXPECT_EQ(released, 2);
}

TEST(Detector, OverloadKeepsLatestFrameAndOriginalHeader) {
  acquired = released = 0;
  rclcpp::init(0, nullptr);
  struct Shutdown { ~Shutdown() { rclcpp::shutdown(); } } shutdown;
  rclcpp::NodeOptions options;
  options.use_intra_process_comms(true);
  options.arguments({"--ros-args",
    "-r", "/camera/color/image_raw:=/robot_ai_test/color",
    "-r", "/detections:=/robot_ai_test/detections",
    "-r", "/detection_image:=/robot_ai_test/annotated"});
  auto camera = std::make_shared<rclcpp::Node>("test_camera", options);
  options.append_parameter_override("model_path", std::string(__FILE__));
  auto detector = robot_ai::make_detector(options);
  auto pub = camera->create_publisher<Image>("/camera/color/image_raw", rclcpp::SensorDataQoS());
  std::vector<int> stamps;
  Image::ConstSharedPtr annotation, original;
  auto raw_sub = camera->create_subscription<Image>("/camera/color/image_raw",
    rclcpp::SensorDataQoS(), [&](Image::ConstSharedPtr msg) { original = msg; });
  auto det_sub = camera->create_subscription<Detections>("/detections", 10,
    [&](Detections::ConstSharedPtr msg) {
      EXPECT_EQ(msg->detections.size(), 1u);
      stamps.push_back(msg->header.stamp.sec);
    });
  auto img_sub = camera->create_subscription<Image>("/detection_image", 10,
    [&](Image::ConstSharedPtr msg) { annotation = msg; });
  rclcpp::executors::SingleThreadedExecutor executor;
  executor.add_node(detector);
  executor.add_node(camera);
  auto wait_until = [&](auto condition) {
    const auto deadline = std::chrono::steady_clock::now() + 2s;
    while (!condition() && std::chrono::steady_clock::now() < deadline) {
      executor.spin_some();
      std::this_thread::sleep_for(1ms);
    }
    return condition();
  };
  auto send = [&](int seq, bool bgr = false) {
    auto image = std::make_unique<Image>();
    image->width = image->height = 32;
    image->step = 96;
    image->encoding = bgr ? "bgr8" : "rgb8";
    image->header.stamp.sec = seq;
    image->data.assign(32 * 32 * 3, seq);
    if (bgr) image->data[2] = 99;
    pub->publish(std::move(image));
    executor.spin_some();
  };

  hold = true;
  send(1);
  ASSERT_TRUE(wait_until([] { return busy.load(); }));
  for (int seq = 2; seq <= 50; ++seq) send(seq);
  hold = false;
  ASSERT_TRUE(wait_until([&] {
    return !stamps.empty() && stamps.back() == 50 && annotation && annotation->header.stamp.sec == 50;
  }));
  EXPECT_EQ(stamps.front(), 1);
  EXPECT_LE(stamps.size(), 4u);  // active and pending at each of two stages
  EXPECT_EQ(annotation->data.front(), 50);
  EXPECT_EQ(annotation->encoding, "rgb8");
  ASSERT_TRUE(original);
  EXPECT_EQ(original->header.stamp.sec, 50);
  EXPECT_EQ(original->data, std::vector<uint8_t>(32 * 32 * 3, 50));
  EXPECT_NE(annotation->data, original->data);

  // Exercise a complete stats window, conversion fallback and repeated pool reuse.
  for (int seq = 51; seq <= 150; ++seq) {
    send(seq, true);
    ASSERT_TRUE(wait_until([&] {
      return stamps.back() == seq && annotation->header.stamp.sec == seq;
    }));
    EXPECT_EQ(annotation->encoding, "rgb8");
    EXPECT_EQ(annotation->data[0], 99);
    EXPECT_EQ(annotation->data[2], seq);
  }
  executor.remove_node(detector);
  detector.reset();
  EXPECT_EQ(acquired, released);
}
