#pragma once

#include <chrono>
#include <unordered_map>
#include <vector>

#include <opencv2/core.hpp>

#include "types.hpp"

namespace traffic {

class HomographySpeedEstimator {
public:
    HomographySpeedEstimator(
        const std::vector<cv::Point2f>& image_points_px,
        const std::vector<cv::Point2f>& world_points_m,
        float ema_alpha = 0.35f
    );

    cv::Point2f pixel_to_world(const cv::Point2f& px) const;

    float update_and_estimate_speed(
        int track_id,
        const cv::Rect2f& bbox,
        Timestamp ts
    );

    void prune_stale_tracks(const std::vector<int>& active_ids);

    bool is_valid() const;

private:
    struct TrackHistory {
        cv::Point2f last_world_pos{0.0f, 0.0f};
        Timestamp last_ts{};
        cv::Point2f velocity_mps{0.0f, 0.0f};
        float smoothed_speed_kmh{0.0f};
        bool initialized{false};
    };

    static cv::Point2f bottom_center(const cv::Rect2f& bbox);

    cv::Mat homography_matrix_;
    float ema_alpha_;
    std::unordered_map<int, TrackHistory> history_;
};

} // namespace traffic