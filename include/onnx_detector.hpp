#pragma once

#include <string>
#include <unordered_set>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/dnn.hpp>

#include "types.hpp"

namespace traffic {

class OnnxYoloDetector {
public:
    OnnxYoloDetector(
        const std::string& onnx_model_path,
        cv::Size input_size = cv::Size(640, 640),
        float conf_threshold = 0.35f,
        float nms_threshold = 0.45f
    );

    std::vector<Detection> detect(const cv::Mat& frame);

private:
    cv::dnn::Net net_;
    cv::Size input_size_;
    float conf_threshold_;
    float nms_threshold_;

    // COCO vehicle class IDs:
    // bicycle(1), car(2), motorcycle(3), bus(5), truck(7)
    std::unordered_set<int> vehicle_classes_{1, 2, 3, 5, 7};
};

} // namespace traffic