#pragma once

#include <chrono>
#include <cstdint>
#include <opencv2/core.hpp>
#include <vector>

namespace traffic {

using Clock = std::chrono::steady_clock;
using Timestamp = Clock::time_point;

struct Detection {
    cv::Rect2f bbox;
    float confidence{0.0f};
    int class_id{0};
};

struct TrackedVehicle {
    int track_id{-1};
    int class_id{0};
    cv::Rect2f bbox;
    cv::Point2f world_pos_m{0.0f, 0.0f};
    cv::Point2f world_velocity_mps{0.0f, 0.0f};
    float speed_kmh{0.0f};
    float heading_rad{0.0f};
    int hits{0};
    int misses{0};
    bool confirmed{false};
};

struct FramePacket {
    std::uint64_t frame_id{0};
    int camera_id{0};
    Timestamp capture_ts{};
    cv::Mat image;
    std::vector<Detection> detections;
};

}  // namespace traffic