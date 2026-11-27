#pragma once

#include <string>
#include <vector>

#include <opencv2/core.hpp>

namespace traffic {

struct CameraCalibrationConfig {
    std::string camera_name{"default_camera"};

    // Нормализованные координаты: x и y в диапазоне [0, 1].
    std::vector<cv::Point2f> image_points_norm;

    // Координаты на дорожной плоскости в метрах.
    std::vector<cv::Point2f> world_points_m;

    // Разрешение кадра, для которого была выполнена нормализация.
    cv::Size calibration_image_size{1280, 720};

    float ema_alpha{0.35f};
    int tracker_max_age{15};
    int tracker_min_hits{2};
    float tracker_iou_threshold{0.30f};

    std::vector<cv::Point2f> resolve_image_points_px(
        cv::Size frame_size
    ) const;
};

CameraCalibrationConfig load_camera_config(
    const std::string& yaml_path
);

} // namespace traffic