#pragma once

#include <memory>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/video/tracking.hpp>

#include "types.hpp"

namespace traffic {

class KalmanBoxTracker {
public:
    KalmanBoxTracker(
        const cv::Rect2f& initial_bbox,
        int class_id
    );

    cv::Rect2f predict();

    void update(const cv::Rect2f& bbox, int class_id);

    cv::Rect2f current_bbox() const;

    int id() const {
        return id_;
    }

    int class_id() const {
        return class_id_;
    }

    int time_since_update() const {
        return time_since_update_;
    }

    int hit_streak() const {
        return hit_streak_;
    }

    int hits() const {
        return hits_;
    }

private:
    static int next_id_;

    int id_;
    int class_id_;
    cv::KalmanFilter kf_;
    cv::Rect2f current_bbox_;

    int time_since_update_{0};
    int hits_{1};
    int hit_streak_{1};
};

class SortTracker {
public:
    SortTracker(
        int max_age = 15,
        int min_hits = 2,
        float iou_threshold = 0.3f
    );

    std::vector<TrackedVehicle> update(
        const std::vector<Detection>& detections
    );

private:
    static float compute_iou(
        const cv::Rect2f& a,
        const cv::Rect2f& b
    );

    int max_age_;
    int min_hits_;
    float iou_threshold_;

    std::vector<std::unique_ptr<KalmanBoxTracker>> trackers_;
};

} // namespace traffic