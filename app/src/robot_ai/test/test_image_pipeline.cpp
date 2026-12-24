#include <future>
#include <gtest/gtest.h>
#include "robot_ai/image_pipeline.hpp"

using namespace robot_ai;

TEST(ImagePool, FixedCapacityAndSafeLeaseLifetime) {
  ImagePool pool(2, {32, 32});
  auto first = pool.acquire();
  auto second = pool.acquire();
  ASSERT_TRUE(first && second);
  EXPECT_NE(first->data, second->data);
  EXPECT_FALSE(pool.acquire());
  auto* pixels = first->data;
  first.reset();
  auto again = pool.acquire();
  ASSERT_TRUE(again);
  EXPECT_EQ(pixels, again->data);
  EXPECT_EQ(pool.peak(), 2u);
  auto survivor = ImagePool(1, {8, 8}).acquire();
  survivor->setTo(cv::Scalar::all(42));
  EXPECT_EQ(survivor->data[0], 42);
}

TEST(LatestSlot, ReplacesOnlyPendingFramesAndReturnsBuffers) {
  ImagePool pool(3, {8, 8});
  LatestSlot<ImagePool::Lease> pending;
  EXPECT_FALSE(pending.push(pool.acquire()));
  auto running = pending.take();
  ASSERT_TRUE(running);
  (*running)->setTo(cv::Scalar::all(17));
  EXPECT_FALSE(pending.push(pool.acquire()));
  auto newest = pool.acquire();
  auto* pixels = newest->data;
  EXPECT_TRUE(pending.push(std::move(newest)));
  EXPECT_TRUE(pool.acquire());
  auto next = pending.take();
  ASSERT_TRUE(next);
  EXPECT_EQ((*next)->data, pixels);
  EXPECT_EQ((*running)->data[0], 17);
  pending.push(pool.acquire());
  pending.close();
  EXPECT_FALSE(pending.take());
  EXPECT_TRUE(pool.acquire());
}

TEST(LatestSlot, CloseWakesIdleWorkerAndRejectsNewFrames) {
  LatestSlot<int> pending;
  auto waiter = std::async(std::launch::async, [&] { return pending.take(); });
  pending.close();
  EXPECT_FALSE(waiter.get());
  pending.push(42);
  EXPECT_FALSE(pending.take());
}

TEST(Letterbox, MatchesOriginalAndReusesPixelsAcrossAspectChanges) {
  ImagePool pool(1, {640, 640});
  auto dst = pool.acquire();
  auto* pixels = dst->data;
  for (cv::Size size : {cv::Size(640,640), {640,480}, {480,640}, {35,51}, {95,43}, {639,640},
                        {1280,720}, {853,479}}) {
    cv::Mat src(size, CV_8UC3);
    cv::randu(src, 1, 255);
    cv::Mat scaled, expected;
    float scale = std::min(640.f / size.width, 640.f / size.height);
    cv::resize(src, scaled, {}, scale, scale, cv::INTER_LINEAR);
    int w = 640 - scaled.cols, h = 640 - scaled.rows;
    cv::copyMakeBorder(scaled, expected, h/2, h-h/2, w/2, w-w/2,
                       cv::BORDER_CONSTANT, cv::Scalar::all(0));
    letterbox(src, *dst);
    EXPECT_EQ(dst->data, pixels);
    EXPECT_EQ(cv::norm(expected, *dst, cv::NORM_INF), 0) << size;
  }
}
