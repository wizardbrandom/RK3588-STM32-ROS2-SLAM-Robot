// object_detector_node.cpp — /camera/color/image_raw → NPU → /detections
#include <array>
#include <atomic>
#include <chrono>
#include <memory>
#include <string>
#include <thread>

#include <cv_bridge/cv_bridge.h>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <vision_msgs/msg/detection2_d.hpp>
#include <vision_msgs/msg/detection2_d_array.hpp>
#include <vision_msgs/msg/object_hypothesis_with_pose.hpp>

#include "robot_ai/image_pipeline.hpp"
#include "robot_ai/object_detector.hpp"
#include "robot_ai/rknn_engine.hpp"
#include "robot_ai/yolo_postprocess.hpp"

namespace {

const char* kCocoNames[80] = {
  "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
  "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
  "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
  "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
  "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
  "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
  "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
  "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
  "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
  "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
  "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
  "toothbrush"
};

}  // namespace

class ObjectDetectorNode : public rclcpp::Node {
public:
  explicit ObjectDetectorNode(const rclcpp::NodeOptions& opts = rclcpp::NodeOptions())
    : rclcpp::Node("object_detector", opts)
  {
    model_path_  = declare_parameter("model_path", "model/yolov8n_fp16.rknn");
    conf_thresh_ = declare_parameter("conf_threshold", 0.5f);
    nms_thresh_  = declare_parameter("nms_threshold", 0.45f);
    pub_annot_   = declare_parameter("publish_annotated_image", true);

    RCLCPP_INFO(get_logger(), "Loading RKNN model: %s", model_path_.c_str());
    if (!engine_.init(model_path_)) {
      RCLCPP_ERROR(get_logger(), "Failed to init RKNN engine");
      return;
    }
    model_w_ = engine_.input_width();
    model_h_ = engine_.input_height();
    pool_ = std::make_unique<robot_ai::ImagePool>(kBuffers, cv::Size(model_w_, model_h_));
    RCLCPP_INFO(get_logger(), "Model: %dx%d, %d outputs, quant=%d",
                model_w_, model_h_, engine_.num_outputs(),
                engine_.is_quantized() ? 1 : 0);

    sub_img_ = create_subscription<sensor_msgs::msg::Image>(
      "/camera/color/image_raw", rclcpp::SensorDataQoS().keep_last(1),
      std::bind(&ObjectDetectorNode::on_image, this, std::placeholders::_1));

    pub_dets_ = create_publisher<vision_msgs::msg::Detection2DArray>(
      "/detections", 10);

    if (pub_annot_)
      pub_annot_img_ = create_publisher<sensor_msgs::msg::Image>("/detection_image", 10);

    try {
      preprocess_thread_ = std::thread(&ObjectDetectorNode::preprocess_loop, this);
      inference_thread_ = std::thread(&ObjectDetectorNode::inference_loop, this);
    } catch (...) {
      stop();
      throw;
    }
    RCLCPP_INFO(get_logger(), "Ready (%zu RGB buffers, latest frame only)", kBuffers);
  }

  ~ObjectDetectorNode() override { stop(); }

private:
  using Clock = std::chrono::steady_clock;
  static constexpr size_t kBuffers = 4;
  struct Received {
    sensor_msgs::msg::Image::ConstSharedPtr msg;
    Clock::time_point received;
  };
  struct Prepared {
    cv_bridge::CvImageConstPtr rgb;
    robot_ai::ImagePool::Lease input;
    Clock::time_point received;
  };

  void stop() {
    incoming_.close();
    prepared_.close();
    if (preprocess_thread_.joinable()) preprocess_thread_.join();
    if (inference_thread_.joinable()) inference_thread_.join();
  }

  void on_image(const sensor_msgs::msg::Image::ConstSharedPtr& msg) {
    ++received_;
    if (incoming_.push({msg, Clock::now()})) ++input_drops_;
  }

  void preprocess_loop() {
    while (auto raw = incoming_.take()) {
      try {
        // Retain the owner, including when cv_bridge converts non-RGB input.
        auto rgb = cv_bridge::toCvShare(raw->msg, "rgb8");
        auto input = pool_->acquire();
        if (!input) {
          ++pool_drops_;
          continue;
        }
        robot_ai::letterbox(rgb->image, *input);
        if (prepared_.push({std::move(rgb), std::move(input), raw->received})) {
          ++prepared_drops_;
        }
      } catch (const std::exception& e) {
        ++errors_;
        RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 2000, "Preprocess: %s", e.what());
      }
    }
  }

  void inference_loop() {
    // One owner for the RKNN context and its outputs, through postprocessing.
    while (auto frame = prepared_.take()) {
      try {
        process(*frame);
      } catch (const std::exception& e) {
        ++errors_;
        RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 2000, "Detection: %s", e.what());
      }
    }
  }

  void process(const Prepared& item) {
    const auto& rgb = *item.rgb;
    const auto& input = *item.input;
    auto t0 = Clock::now();
    if (!input.isContinuous() || !engine_.run(input.data, input.total() * input.elemSize())) {
      ++errors_;
      RCLCPP_ERROR(get_logger(), "Inference failed");
      return;
    }
    const auto inferred = Clock::now();

    // Build per-output buffer pointers + dims for postprocess
    int n_out = engine_.num_outputs();
    std::array<float*, 9> bufs;
    std::array<int, 36> dims;
    for (int i = 0; i < n_out; i++) {
      bufs[i] = reinterpret_cast<float*>(engine_.output_buf(i)->buf);
      const auto& attr = engine_.output_attr(i);
      dims[i * 4 + 0] = attr.dims[0];
      dims[i * 4 + 1] = attr.dims[1];
      dims[i * 4 + 2] = attr.dims[2];
      dims[i * 4 + 3] = attr.dims[3];
    }

    auto dets = robot_ai::yolo_postprocess(
        bufs.data(), dims.data(),
        engine_.is_quantized(), nullptr, nullptr,
        model_w_, model_h_, rgb.image.cols, rgb.image.rows,
        conf_thresh_, nms_thresh_);

    // Publish Detection2DArray
    vision_msgs::msg::Detection2DArray arr;
    arr.header = rgb.header;
    arr.header.frame_id = "camera_color_frame";
    for (const auto& d : dets) {
      vision_msgs::msg::Detection2D det2d;
      det2d.header = arr.header;
      det2d.bbox.center.position.x = (d.x1 + d.x2) / 2.0;
      det2d.bbox.center.position.y = (d.y1 + d.y2) / 2.0;
      det2d.bbox.size_x = d.x2 - d.x1;
      det2d.bbox.size_y = d.y2 - d.y1;

      vision_msgs::msg::ObjectHypothesisWithPose hyp;
      hyp.hypothesis.class_id = std::to_string(d.class_id);
      hyp.hypothesis.score = d.confidence;
      det2d.results.push_back(hyp);
      arr.detections.push_back(det2d);
    }
    pub_dets_->publish(arr);
    record_latency(item.received, inferred - t0, rgb.header.stamp);

    // Annotated image (only if someone subscribed)
    if (pub_annot_ && pub_annot_img_->get_subscription_count() > 0) {
      // Draw directly on the outgoing copy, never on the shared camera frame.
      auto anno = std::make_unique<sensor_msgs::msg::Image>();
      rgb.toImageMsg(*anno);
      cv::Mat frame(anno->height, anno->width, CV_8UC3, anno->data.data(), anno->step);
      for (const auto& d : dets) {
        cv::rectangle(frame, cv::Point(static_cast<int>(d.x1), static_cast<int>(d.y1)),
                      cv::Point(static_cast<int>(d.x2), static_cast<int>(d.y2)),
                      cv::Scalar(0, 255, 0), 2);
        const char* label = (d.class_id < 80) ? kCocoNames[d.class_id] : "???";
        char buf[64];
        snprintf(buf, sizeof(buf), "%s %.2f", label, d.confidence);
        cv::putText(frame, buf, cv::Point(static_cast<int>(d.x1), static_cast<int>(d.y1) - 5),
                    cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(0, 255, 0), 2);
      }
      pub_annot_img_->publish(std::move(anno));
    }
  }

  void record_latency(Clock::time_point start, Clock::duration inference,
                      const builtin_interfaces::msg::Time& stamp) {
    using Ms = std::chrono::duration<double, std::milli>;
    const double latency = Ms(Clock::now() - start).count();
    samples_[sample_count_++] = latency;
    latency_sum_ += latency;
    inference_sum_ += Ms(inference).count();
    if (sample_count_ < samples_.size()) return;
    std::sort(samples_.begin(), samples_.end());
    const auto stamp_ns = stamp.sec >= 0 ? rclcpp::Time(stamp).nanoseconds() : 0;
    const auto age_ns = now().nanoseconds() - stamp_ns;
    RCLCPP_INFO(get_logger(),
      "last 100 frames: callback->detections mean=%.2f p99=%.2f inference=%.2f "
      "last_age=%.2f ms; total received=%zu dropped(raw/ready/pool)=%zu/%zu/%zu "
      "errors=%zu pool_peak=%zu/%zu",
      latency_sum_ / sample_count_, samples_[98], inference_sum_ / sample_count_,
      stamp_ns > 0 && age_ns >= 0 ? age_ns / 1e6 : -1.0,
      received_.load(), input_drops_.load(), prepared_drops_.load(), pool_drops_.load(),
      errors_.load(), pool_->peak(), kBuffers);
    sample_count_ = 0;
    latency_sum_ = inference_sum_ = 0;
  }

  std::unique_ptr<robot_ai::ImagePool> pool_;
  robot_ai::LatestSlot<Received> incoming_;
  robot_ai::LatestSlot<Prepared> prepared_;
  std::thread preprocess_thread_, inference_thread_;
  std::atomic<size_t> received_{0}, input_drops_{0}, prepared_drops_{0}, pool_drops_{0}, errors_{0};
  std::array<double, 100> samples_{};
  size_t sample_count_ = 0;
  double latency_sum_ = 0, inference_sum_ = 0;

  robot_ai::RknnEngine engine_;
  int model_w_ = 640, model_h_ = 640;
  float conf_thresh_ = 0.5f, nms_thresh_ = 0.45f;
  std::string model_path_;
  bool pub_annot_ = true;

  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr sub_img_;
  rclcpp::Publisher<vision_msgs::msg::Detection2DArray>::SharedPtr pub_dets_;
  rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr pub_annot_img_;
};

rclcpp::Node::SharedPtr robot_ai::make_detector(const rclcpp::NodeOptions& opts) {
  return std::make_shared<ObjectDetectorNode>(opts);
}
