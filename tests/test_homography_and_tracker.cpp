#include <gtest/gtest.h>

#include <chrono>
#include <cstdio>
#include <fstream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include <opencv2/core.hpp>

#include "bounded_queue.hpp"
#include "camera_config.hpp"
#include "homography_estimator.hpp"
#include "sort_tracker.hpp"
#include "types.hpp"

namespace {

using traffic::HomographySpeedEstimator;

TEST(
    HomographySpeedEstimator,
    PixelToWorldReturnsCalibrationPoints
) {
    const std::vector<cv::Point2f> image_points = {
        {100.0f, 700.0f},
        {500.0f, 700.0f},
        {700.0f, 400.0f},
        {300.0f, 400.0f},
    };

    const std::vector<cv::Point2f> world_points = {
        {0.0f, 0.0f},
        {12.0f, 0.0f},
        {12.0f, 30.0f},
        {0.0f, 30.0f},
    };

    HomographySpeedEstimator estimator(
        image_points,
        world_points,
        0.35f
    );

    ASSERT_TRUE(estimator.is_valid());

    constexpr float kToleranceM = 1e-3f;

    for (std::size_t i = 0; i < image_points.size(); ++i) {
        const cv::Point2f projected =
            estimator.pixel_to_world(image_points[i]);

        EXPECT_NEAR(
            projected.x,
            world_points[i].x,
            kToleranceM
        );

        EXPECT_NEAR(
            projected.y,
            world_points[i].y,
            kToleranceM
        );
    }
}

TEST(
    HomographySpeedEstimator,
    RejectsTooFewCalibrationPoints
) {
    const std::vector<cv::Point2f> image_points = {
        {0.0f, 0.0f},
        {10.0f, 0.0f},
        {10.0f, 10.0f},
    };

    const std::vector<cv::Point2f> world_points = {
        {0.0f, 0.0f},
        {10.0f, 0.0f},
        {10.0f, 10.0f},
    };

    EXPECT_THROW(
        HomographySpeedEstimator estimator(
            image_points,
            world_points
        ),
        std::invalid_argument
    );
}

TEST(
    HomographySpeedEstimator,
    CalculatesAccurateLinearSpeed
) {
    const std::vector<cv::Point2f> image_points = {
        {0.0f, 100.0f},
        {100.0f, 100.0f},
        {100.0f, 0.0f},
        {0.0f, 0.0f},
    };

    const std::vector<cv::Point2f> world_points = {
        {0.0f, 0.0f},
        {10.0f, 0.0f},
        {10.0f, 20.0f},
        {0.0f, 20.0f},
    };

    HomographySpeedEstimator estimator(
        image_points,
        world_points,
        /*ema_alpha=*/1.0f
    );

    const auto t0 = traffic::Clock::now();
    const auto t1 = t0 + std::chrono::seconds(1);

    const float initial_speed =
        estimator.update_and_estimate_speed(
            42,
            cv::Rect2f(40.0f, 80.0f, 20.0f, 20.0f),
            t0
        );

    const float final_speed =
        estimator.update_and_estimate_speed(
            42,
            cv::Rect2f(40.0f, -20.0f, 20.0f, 20.0f),
            t1
        );

    EXPECT_NEAR(initial_speed, 0.0f, 1e-3f);
    EXPECT_NEAR(final_speed, 72.0f, 1e-2f);
}

TEST(CameraConfig, ResolvesNormalizedPoints) {
    traffic::CameraCalibrationConfig config;
    config.calibration_image_size = cv::Size(1280, 720);
    config.image_points_norm = {
        {0.5f, 0.5f}
    };

    const auto points =
        config.resolve_image_points_px(cv::Size(1920, 1080));

    ASSERT_EQ(points.size(), 1U);

    EXPECT_NEAR(points[0].x, 960.0f, 1e-3f);
    EXPECT_NEAR(points[0].y, 540.0f, 1e-3f);
}

TEST(CameraConfig, LoadsValidYamlConfiguration) {
    const std::string temporary_yaml =
        "/tmp/test_traffic_cam_cfg.yaml";

    {
        std::ofstream output(temporary_yaml);

        output << "%YAML:1.0\n"
               << "---\n"
               << "camera_name: \"unit_test_cam\"\n"
               << "image_points_norm:\n"
               << "  - [0.1, 0.9]\n"
               << "  - [0.9, 0.9]\n"
               << "  - [0.7, 0.4]\n"
               << "  - [0.3, 0.4]\n"
               << "world_points_m:\n"
               << "  - [-3.0, 5.0]\n"
               << "  - [3.0, 5.0]\n"
               << "  - [3.0, 35.0]\n"
               << "  - [-3.0, 35.0]\n"
               << "ema_alpha: 0.4\n"
               << "tracker_max_age: 10\n"
               << "tracker_min_hits: 3\n"
               << "tracker_iou_threshold: 0.35\n";
    }

    const auto config =
        traffic::load_camera_config(temporary_yaml);

    std::remove(temporary_yaml.c_str());

    EXPECT_EQ(config.camera_name, "unit_test_cam");

    ASSERT_EQ(config.image_points_norm.size(), 4U);
    ASSERT_EQ(config.world_points_m.size(), 4U);

    EXPECT_NEAR(config.ema_alpha, 0.4f, 1e-4f);
    EXPECT_EQ(config.tracker_max_age, 10);
    EXPECT_EQ(config.tracker_min_hits, 3);
    EXPECT_NEAR(
        config.tracker_iou_threshold,
        0.35f,
        1e-4f
    );
}

TEST(BoundedQueue, PushBlockingWaitsUntilPop) {
    traffic::BoundedQueue<int> queue{1};

    queue.push_blocking(1);

    std::thread producer([&queue] {
        queue.push_blocking(2);
    });

    std::this_thread::sleep_for(
        std::chrono::milliseconds(50)
    );

    EXPECT_EQ(queue.size(), 1U);

    const auto first = queue.pop();

    ASSERT_TRUE(first.has_value());
    EXPECT_EQ(*first, 1);

    producer.join();

    const auto second = queue.pop();

    ASSERT_TRUE(second.has_value());
    EXPECT_EQ(*second, 2);
}

TEST(BoundedQueue, DropOldestTracksDroppedCount) {
    traffic::BoundedQueue<int> queue{2};

    queue.push_drop_oldest(10);
    queue.push_drop_oldest(20);
    queue.push_drop_oldest(30);

    EXPECT_EQ(queue.size(), 2U);
    EXPECT_EQ(queue.dropped_count(), 1U);

    const auto first = queue.pop();

    ASSERT_TRUE(first.has_value());
    EXPECT_EQ(*first, 20);
}

TEST(
    SortTracker,
    MaintainsIdAcrossFramesAndPrunesStale
) {
    traffic::SortTracker tracker(
        /*max_age=*/2,
        /*min_hits=*/2,
        /*iou_threshold=*/0.3f
    );

    const auto first_frame = tracker.update(
        {
            traffic::Detection{
                cv::Rect2f(100.0f, 100.0f, 60.0f, 40.0f),
                0.95f,
                2
            }
        }
    );

    EXPECT_TRUE(first_frame.empty());

    const auto second_frame = tracker.update(
        {
            traffic::Detection{
                cv::Rect2f(104.0f, 100.0f, 60.0f, 40.0f),
                0.95f,
                2
            }
        }
    );

    ASSERT_EQ(second_frame.size(), 1U);

    const int assigned_id =
        second_frame.front().track_id;

    const auto third_frame = tracker.update(
        {
            traffic::Detection{
                cv::Rect2f(108.0f, 100.0f, 60.0f, 40.0f),
                0.95f,
                2
            }
        }
    );

    ASSERT_EQ(third_frame.size(), 1U);
    EXPECT_EQ(
        third_frame.front().track_id,
        assigned_id
    );

    // Three empty frames exceed max_age = 2,
    // so the stale track must be pruned.
    EXPECT_TRUE(tracker.update({}).empty());
    EXPECT_TRUE(tracker.update({}).empty());
    EXPECT_TRUE(tracker.update({}).empty());

    const auto new_frame = tracker.update(
        {
            traffic::Detection{
                cv::Rect2f(108.0f, 100.0f, 60.0f, 40.0f),
                0.95f,
                2
            }
        }
    );

    EXPECT_TRUE(new_frame.empty());
}

} // namespace