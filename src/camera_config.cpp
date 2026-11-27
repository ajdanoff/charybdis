#include "camera_config.hpp"

#include <stdexcept>
#include <vector>

#include <opencv2/core.hpp>

namespace traffic {

std::vector<cv::Point2f>
CameraCalibrationConfig::resolve_image_points_px(
    cv::Size frame_size
) const {
    if (frame_size.width <= 0 || frame_size.height <= 0) {
        throw std::invalid_argument(
            "Frame dimensions must be positive."
        );
    }

    std::vector<cv::Point2f> points_px;
    points_px.reserve(image_points_norm.size());

    const float frame_width =
        static_cast<float>(frame_size.width);

    const float frame_height =
        static_cast<float>(frame_size.height);

    for (const auto& normalized_point : image_points_norm) {
        points_px.emplace_back(
            normalized_point.x * frame_width,
            normalized_point.y * frame_height
        );
    }

    return points_px;
}

CameraCalibrationConfig load_camera_config(
    const std::string& yaml_path
) {
    cv::FileStorage storage(
        yaml_path,
        cv::FileStorage::READ
    );

    if (!storage.isOpened()) {
        throw std::runtime_error(
            "Failed to open camera config YAML: " + yaml_path
        );
    }

    CameraCalibrationConfig config;

    if (!storage["camera_name"].empty()) {
        storage["camera_name"] >> config.camera_name;
    }

    const cv::FileNode calibration_size_node =
        storage["calibration_image_size"];

    if (!calibration_size_node.empty()) {
        config.calibration_image_size = cv::Size(
            static_cast<int>(calibration_size_node["width"]),
            static_cast<int>(calibration_size_node["height"])
        );
    }

    const cv::FileNode image_node =
        storage["image_points_norm"];

    if (image_node.type() != cv::FileNode::SEQ ||
        image_node.size() < 4) {
        throw std::runtime_error(
            "Config 'image_points_norm' must contain "
            "at least 4 [x, y] points."
        );
    }

    for (const auto& item : image_node) {
        if (item.size() != 2) {
            throw std::runtime_error(
                "Each point in 'image_points_norm' "
                "must have 2 values."
            );
        }

        config.image_points_norm.emplace_back(
            static_cast<float>(item[0]),
            static_cast<float>(item[1])
        );
    }

    const cv::FileNode world_node =
        storage["world_points_m"];

    if (world_node.type() != cv::FileNode::SEQ ||
        world_node.size() != config.image_points_norm.size()) {
        throw std::runtime_error(
            "Config 'world_points_m' must match "
            "'image_points_norm' size."
        );
    }

    for (const auto& item : world_node) {
        if (item.size() != 2) {
            throw std::runtime_error(
                "Each point in 'world_points_m' "
                "must have 2 values."
            );
        }

        config.world_points_m.emplace_back(
            static_cast<float>(item[0]),
            static_cast<float>(item[1])
        );
    }

    if (!storage["ema_alpha"].empty()) {
        storage["ema_alpha"] >> config.ema_alpha;
    }

    if (!storage["tracker_max_age"].empty()) {
        storage["tracker_max_age"] >> config.tracker_max_age;
    }

    if (!storage["tracker_min_hits"].empty()) {
        storage["tracker_min_hits"] >> config.tracker_min_hits;
    }

    if (!storage["tracker_iou_threshold"].empty()) {
        storage["tracker_iou_threshold"] >>
            config.tracker_iou_threshold;
    }

    if (config.ema_alpha <= 0.0f || config.ema_alpha > 1.0f) {
        throw std::runtime_error(
            "Config 'ema_alpha' must be in (0.0, 1.0]."
        );
    }

    if (config.tracker_max_age <= 0) {
        throw std::runtime_error(
            "Config 'tracker_max_age' must be positive."
        );
    }

    if (config.tracker_min_hits <= 0) {
        throw std::runtime_error(
            "Config 'tracker_min_hits' must be positive."
        );
    }

    if (config.tracker_iou_threshold <= 0.0f ||
        config.tracker_iou_threshold >= 1.0f) {
        throw std::runtime_error(
            "Config 'tracker_iou_threshold' "
            "must be in (0.0, 1.0)."
        );
    }

    return config;
}

} // namespace traffic