#pragma once

#include <algorithm>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <optional>
#include <utility>
#include <vector>
#include <opencv2/imgproc.hpp>

namespace robot_ai {

// One waiting frame per stage. Frames already taken belong to the consumer.
template<class T>
class LatestSlot {
public:
  // Returns true only when a waiting frame was superseded.
  bool push(T value) {
    bool replaced;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (closed_) return false;
      replaced = pending_.has_value();
      pending_.emplace(std::move(value));
    }
    ready_.notify_one();
    return replaced;
  }

  std::optional<T> take() {
    std::unique_lock<std::mutex> lock(mutex_);
    ready_.wait(lock, [&] { return closed_ || pending_.has_value(); });
    return std::exchange(pending_, std::nullopt);
  }

  void close() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      closed_ = true;
      pending_.reset();
    }
    ready_.notify_all();
  }

private:
  std::mutex mutex_;
  std::condition_variable ready_;
  std::optional<T> pending_;
  bool closed_ = false;
};

class ImagePool {
  struct State {
    std::mutex mutex;
    std::vector<cv::Mat> images;
    std::vector<cv::Mat*> free;
    size_t peak = 0;
  };

  // Only the lease moves between stages. No per-frame ownership allocation.
  struct Recycle {
    std::shared_ptr<State> state;
    void operator()(cv::Mat* image) const noexcept {
      std::lock_guard<std::mutex> lock(state->mutex);
      state->free.push_back(image);
    }
  };

public:
  using Lease = std::unique_ptr<cv::Mat, Recycle>;

  ImagePool(size_t capacity, cv::Size size) : state_(std::make_shared<State>()) {
    state_->images.resize(capacity);
    state_->free.reserve(capacity);
    for (auto& image : state_->images) {
      image.create(size, CV_8UC3);
      state_->free.push_back(&image);
    }
  }

  Lease acquire() {
    std::lock_guard<std::mutex> lock(state_->mutex);
    if (state_->free.empty()) return {};
    auto* image = state_->free.back();
    state_->free.pop_back();
    state_->peak = std::max(state_->peak, state_->images.size() - state_->free.size());
    return Lease(image, Recycle{state_});
  }

  size_t peak() const {
    std::lock_guard<std::mutex> lock(state_->mutex);
    return state_->peak;
  }

private:
  std::shared_ptr<State> state_;
};

// Keep the original fx/fy sampling (including rounding) and write into the
// model tensor directly. Clear padding even when reusing a different aspect.
inline void letterbox(const cv::Mat& src, cv::Mat& dst) {
  CV_Assert(!src.empty() && !dst.empty() && src.type() == CV_8UC3 && dst.type() == CV_8UC3);
  const double scale = std::min(static_cast<float>(dst.cols) / src.cols,
                                static_cast<float>(dst.rows) / src.rows);
  const int width = cvRound(src.cols * scale);
  const int height = cvRound(src.rows * scale);
  CV_Assert(width > 0 && height > 0 && width <= dst.cols && height <= dst.rows);
  const int x = (dst.cols - width) / 2, y = (dst.rows - height) / 2;
  if (x) dst.colRange(0, x).setTo(0);
  if (x + width < dst.cols) dst.colRange(x + width, dst.cols).setTo(0);
  if (y) dst.rowRange(0, y).setTo(0);
  if (y + height < dst.rows) dst.rowRange(y + height, dst.rows).setTo(0);
  cv::resize(src, dst(cv::Rect(x, y, width, height)), {}, scale, scale, cv::INTER_LINEAR);
}

}  // namespace robot_ai
