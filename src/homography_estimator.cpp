#include "homography_estimator.hpp"

#include <chrono>
#include <cmath>
#include <opencv2/calib3d.hpp>
#include <opencv2/core.hpp>
#include <stdexcept>
#include <unordered_set>
#include <vector>

namespace traffic {

HomographySpeedEstimator::HomographySpeedEstimator(
    const std::vector<cv::Point2f>& image_points_px,
    const std::vector<cv::Point2f>& world_points_m, float ema_alpha)
    : ema_alpha_(ema_alpha) {
    if (image_points_px.size() < 4 || image_points_px.size() != world_points_m.size()) {
        throw std::invalid_argument(
            "Homography requires at least 4 matching image and world points.");
    }

    if (ema_alpha <= 0.0f || ema_alpha > 1.0f) {
        throw std::invalid_argument("ema_alpha must be in the range (0, 1].");
    }

    homography_matrix_ =
        cv::findHomography(image_points_px, world_points_m, cv::RANSAC, 3.0);

    if (homography_matrix_.empty()) {
        throw std::runtime_error("Failed to compute homography matrix.");
    }
}

bool HomographySpeedEstimator::is_valid() const {
    return !homography_matrix_.empty();
}

cv::Point2f HomographySpeedEstimator::pixel_to_world(const cv::Point2f& px) const {
    const std::vector<cv::Point2f> source{px};
    std::vector<cv::Point2f> destination(1);

    cv::perspectiveTransform(source, destination, homography_matrix_);

    return destination.front();
}

float HomographySpeedEstimator::update_and_estimate_speed(int track_id,
                                                          const cv::Rect2f& bbox,
                                                          Timestamp ts) {
    const cv::Point2f contact_px(bbox.x + 0.5f * bbox.width, bbox.y + bbox.height);

    const cv::Point2f world_pos = pixel_to_world(contact_px);

    auto& state = history_[track_id];

    if (!state.initialized) {
        state.last_world_pos = world_pos;
        state.last_ts = ts;
        state.smoothed_speed_kmh = 0.0f;
        state.initialized = true;
        return 0.0f;
    }

    const double dt_sec = std::chrono::duration<double>(ts - state.last_ts).count();

    if (dt_sec <= 1e-4) {
        return state.smoothed_speed_kmh;
    }

    const float dx = world_pos.x - state.last_world_pos.x;
    const float dy = world_pos.y - state.last_world_pos.y;
    const float dist_m = std::hypot(dx, dy);

    const float inst_speed_kmh = static_cast<float>((dist_m / dt_sec) * 3.6);

    constexpr float kMinPlausibleSpeedKmh = 0.0f;
    constexpr float kMaxPlausibleSpeedKmh = 260.0f;

    if (inst_speed_kmh >= kMinPlausibleSpeedKmh &&
        inst_speed_kmh < kMaxPlausibleSpeedKmh) {
        state.velocity_mps = cv::Point2f(dx / static_cast<float>(dt_sec),
                                         dy / static_cast<float>(dt_sec));

        if (state.smoothed_speed_kmh <= 0.01f) {
            state.smoothed_speed_kmh = inst_speed_kmh;
        } else {
            state.smoothed_speed_kmh = ema_alpha_ * inst_speed_kmh +
                                       (1.0f - ema_alpha_) * state.smoothed_speed_kmh;
        }
    }

    state.last_world_pos = world_pos;
    state.last_ts = ts;

    return state.smoothed_speed_kmh;
}

void HomographySpeedEstimator::prune_stale_tracks(const std::vector<int>& active_ids) {
    const std::unordered_set<int> active_set(active_ids.begin(), active_ids.end());

    for (auto it = history_.begin(); it != history_.end();) {
        if (active_set.find(it->first) == active_set.end()) {
            it = history_.erase(it);
        } else {
            ++it;
        }
    }
}

}  // namespace traffic