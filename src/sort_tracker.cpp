#include "sort_tracker.hpp"

#include <algorithm>
#include <cmath>
#include <memory>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/video/tracking.hpp>

namespace traffic {

int KalmanBoxTracker::next_id_ = 1;

KalmanBoxTracker::KalmanBoxTracker(
    const cv::Rect2f& initial_bbox,
    int class_id
)
    : id_(next_id_++),
      class_id_(class_id),
      kf_(7, 4, 0, CV_32F) {
    // State:
    // [center_x, center_y, area, aspect_ratio, velocity_x, velocity_y, velocity_area]
    kf_.transitionMatrix = cv::Mat::zeros(7, 7, CV_32F);

    kf_.transitionMatrix.at<float>(0, 0) = 1.0f;
    kf_.transitionMatrix.at<float>(1, 1) = 1.0f;
    kf_.transitionMatrix.at<float>(2, 2) = 1.0f;
    kf_.transitionMatrix.at<float>(3, 3) = 1.0f;
    kf_.transitionMatrix.at<float>(4, 4) = 1.0f;
    kf_.transitionMatrix.at<float>(5, 5) = 1.0f;
    kf_.transitionMatrix.at<float>(6, 6) = 1.0f;

    kf_.transitionMatrix.at<float>(0, 4) = 1.0f;
    kf_.transitionMatrix.at<float>(1, 5) = 1.0f;
    kf_.transitionMatrix.at<float>(2, 6) = 1.0f;

    kf_.measurementMatrix = cv::Mat::zeros(4, 7, CV_32F);

    kf_.measurementMatrix.at<float>(0, 0) = 1.0f;
    kf_.measurementMatrix.at<float>(1, 1) = 1.0f;
    kf_.measurementMatrix.at<float>(2, 2) = 1.0f;
    kf_.measurementMatrix.at<float>(3, 3) = 1.0f;

    cv::setIdentity(kf_.processNoiseCov, cv::Scalar::all(1e-2));
    kf_.processNoiseCov.at<float>(4, 4) = 1e-1f;
    kf_.processNoiseCov.at<float>(5, 5) = 1e-1f;
    kf_.processNoiseCov.at<float>(6, 6) = 1e-3f;

    cv::setIdentity(kf_.measurementNoiseCov, cv::Scalar::all(1e-1));
    cv::setIdentity(kf_.errorCovPost, cv::Scalar::all(1.0f));

    const float center_x =
        initial_bbox.x + 0.5f * initial_bbox.width;

    const float center_y =
        initial_bbox.y + 0.5f * initial_bbox.height;

    const float area = std::max(
        1.0f,
        initial_bbox.width * initial_bbox.height
    );

    const float aspect_ratio =
        initial_bbox.width / std::max(1.0f, initial_bbox.height);

    kf_.statePost.at<float>(0) = center_x;
    kf_.statePost.at<float>(1) = center_y;
    kf_.statePost.at<float>(2) = area;
    kf_.statePost.at<float>(3) = aspect_ratio;
    kf_.statePost.at<float>(4) = 0.0f;
    kf_.statePost.at<float>(5) = 0.0f;
    kf_.statePost.at<float>(6) = 0.0f;
}

cv::Rect2f KalmanBoxTracker::predict() {
    kf_.predict();

    ++time_since_update_;

    if (time_since_update_ > 1) {
        hit_streak_ = 0;
    }

    return current_bbox();
}

void KalmanBoxTracker::update(
    const cv::Rect2f& bbox,
    int class_id
) {
    class_id_ = class_id;
    time_since_update_ = 0;
    ++hits_;
    ++hit_streak_;

    const float center_x = bbox.x + 0.5f * bbox.width;
    const float center_y = bbox.y + 0.5f * bbox.height;

    const float area = std::max(
        1.0f,
        bbox.width * bbox.height
    );

    const float aspect_ratio =
        bbox.width / std::max(1.0f, bbox.height);

    cv::Mat measurement = cv::Mat::zeros(4, 1, CV_32F);

    measurement.at<float>(0) = center_x;
    measurement.at<float>(1) = center_y;
    measurement.at<float>(2) = area;
    measurement.at<float>(3) = aspect_ratio;

    kf_.correct(measurement);
}

cv::Rect2f KalmanBoxTracker::current_bbox() const {
    // После predict() актуальное предсказание находится в statePre.
    // После update()/correct() актуальное уточнённое состояние в statePost.
    const cv::Mat& state =
        time_since_update_ == 0 ? kf_.statePost : kf_.statePre;

    const float center_x = state.at<float>(0);
    const float center_y = state.at<float>(1);

    const float area = std::max(1.0f, state.at<float>(2));
    const float aspect_ratio = std::max(0.1f, state.at<float>(3));

    const float width = std::sqrt(area * aspect_ratio);
    const float height = area / width;

    return cv::Rect2f(
        center_x - 0.5f * width,
        center_y - 0.5f * height,
        width,
        height
    );
}

SortTracker::SortTracker(
    int max_age,
    int min_hits,
    float iou_threshold
)
    : max_age_(max_age),
      min_hits_(min_hits),
      iou_threshold_(iou_threshold) {}

float SortTracker::compute_iou(
    const cv::Rect2f& a,
    const cv::Rect2f& b
) {
    const cv::Rect2f intersection = a & b;

    if (intersection.width <= 0.0f || intersection.height <= 0.0f) {
        return 0.0f;
    }

    const float intersection_area = intersection.area();
    const float union_area =
        a.area() + b.area() - intersection_area;

    return union_area > 0.0f
        ? intersection_area / union_area
        : 0.0f;
}

std::vector<TrackedVehicle> SortTracker::update(
    const std::vector<Detection>& detections
) {
    std::vector<cv::Rect2f> predicted_boxes;
    predicted_boxes.reserve(trackers_.size());

    for (auto& tracker : trackers_) {
        predicted_boxes.push_back(tracker->predict());
    }

    std::vector<bool> detection_matched(detections.size(), false);
    std::vector<bool> tracker_matched(trackers_.size(), false);

    while (true) {
        float best_iou = iou_threshold_;
        int best_tracker = -1;
        int best_detection = -1;

        for (std::size_t t = 0; t < trackers_.size(); ++t) {
            if (tracker_matched[t]) {
                continue;
            }

            for (std::size_t d = 0; d < detections.size(); ++d) {
                if (detection_matched[d]) {
                    continue;
                }

                const float iou = compute_iou(
                    predicted_boxes[t],
                    detections[d].bbox
                );

                if (iou > best_iou) {
                    best_iou = iou;
                    best_tracker = static_cast<int>(t);
                    best_detection = static_cast<int>(d);
                }
            }
        }

        if (best_tracker < 0 || best_detection < 0) {
            break;
        }

        trackers_[best_tracker]->update(
            detections[best_detection].bbox,
            detections[best_detection].class_id
        );

        tracker_matched[best_tracker] = true;
        detection_matched[best_detection] = true;
    }

    for (std::size_t d = 0; d < detections.size(); ++d) {
        if (!detection_matched[d]) {
            trackers_.push_back(
                std::make_unique<KalmanBoxTracker>(
                    detections[d].bbox,
                    detections[d].class_id
                )
            );
        }
    }

    std::vector<TrackedVehicle> active_tracks;

    for (auto it = trackers_.begin(); it != trackers_.end();) {
        if ((*it)->time_since_update() > max_age_) {
            it = trackers_.erase(it);
            continue;
        }

        if ((*it)->time_since_update() == 0 &&
            (*it)->hit_streak() >= min_hits_) {
            TrackedVehicle vehicle;
            vehicle.track_id = (*it)->id();
            vehicle.class_id = (*it)->class_id();
            vehicle.bbox = (*it)->current_bbox();
            vehicle.hits = (*it)->hits();

            active_tracks.push_back(vehicle);
        }

        ++it;
    }

    return active_tracks;
}

} // namespace traffic