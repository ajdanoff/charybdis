#include "onnx_detector.hpp"

#include <algorithm>
#include <stdexcept>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/dnn.hpp>

namespace traffic {

OnnxYoloDetector::OnnxYoloDetector(
    const std::string& onnx_model_path,
    cv::Size input_size,
    float conf_threshold,
    float nms_threshold
)
    : input_size_(input_size),
      conf_threshold_(conf_threshold),
      nms_threshold_(nms_threshold) {
    if (input_size_.width <= 0 || input_size_.height <= 0) {
        throw std::invalid_argument("Input size must be positive");
    }

    if (conf_threshold_ <= 0.0f || conf_threshold_ >= 1.0f) {
        throw std::invalid_argument(
            "conf_threshold must be in the range (0, 1)"
        );
    }

    if (nms_threshold_ <= 0.0f || nms_threshold_ >= 1.0f) {
        throw std::invalid_argument(
            "nms_threshold must be in the range (0, 1)"
        );
    }

    net_ = cv::dnn::readNetFromONNX(onnx_model_path);

    if (net_.empty()) {
        throw std::runtime_error(
            "Failed to load ONNX model: " + onnx_model_path
        );
    }

    net_.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
    net_.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
}

std::vector<Detection> OnnxYoloDetector::detect(const cv::Mat& frame) {
    if (frame.empty()) {
        return {};
    }

    cv::Mat blob;

    cv::dnn::blobFromImage(
        frame,
        blob,
        1.0 / 255.0,
        input_size_,
        cv::Scalar(),
        true,
        false
    );

    net_.setInput(blob);

    std::vector<cv::Mat> outputs;
    net_.forward(outputs, net_.getUnconnectedOutLayersNames());

    if (outputs.empty()) {
        return {};
    }

    cv::Mat output = outputs.front();

    // YOLOv8/v11 output: [1, 84, 8400]
    // Transpose to [8400, 84].
    if (output.dims == 3) {
        const int channels = output.size[1];
        const int anchors = output.size[2];

        output = output.reshape(1, channels);
        cv::transpose(output, output);

        if (output.rows != anchors) {
            return {};
        }
    }

    const float scale_x =
        static_cast<float>(frame.cols) / static_cast<float>(input_size_.width);

    const float scale_y =
        static_cast<float>(frame.rows) / static_cast<float>(input_size_.height);

    std::vector<cv::Rect> raw_boxes;
    std::vector<float> confidences;
    std::vector<int> class_ids;

    const int num_classes = output.cols - 4;

    for (int row = 0; row < output.rows; ++row) {
        const float* values = output.ptr<float>(row);

        int best_class = -1;
        float best_score = 0.0f;

        for (int class_index = 0; class_index < num_classes; ++class_index) {
            const float score = values[4 + class_index];

            if (score > best_score) {
                best_score = score;
                best_class = class_index;
            }
        }

        if (best_score < conf_threshold_ ||
            vehicle_classes_.find(best_class) == vehicle_classes_.end()) {
            continue;
        }

        const float center_x = values[0] * scale_x;
        const float center_y = values[1] * scale_y;
        const float box_width = values[2] * scale_x;
        const float box_height = values[3] * scale_y;

        const int left = static_cast<int>(
            std::max(0.0f, center_x - 0.5f * box_width)
        );

        const int top = static_cast<int>(
            std::max(0.0f, center_y - 0.5f * box_height)
        );

        const int width = static_cast<int>(
            std::min(
                static_cast<float>(frame.cols - left),
                box_width
            )
        );

        const int height = static_cast<int>(
            std::min(
                static_cast<float>(frame.rows - top),
                box_height
            )
        );

        if (width <= 0 || height <= 0) {
            continue;
        }

        raw_boxes.emplace_back(left, top, width, height);
        confidences.push_back(best_score);
        class_ids.push_back(best_class);
    }

    std::vector<int> indices;

    cv::dnn::NMSBoxes(
        raw_boxes,
        confidences,
        conf_threshold_,
        nms_threshold_,
        indices
    );

    std::vector<Detection> detections;
    detections.reserve(indices.size());

    for (const int index : indices) {
        const cv::Rect& box = raw_boxes[index];

        detections.push_back(Detection{
            cv::Rect2f(
                static_cast<float>(box.x),
                static_cast<float>(box.y),
                static_cast<float>(box.width),
                static_cast<float>(box.height)
            ),
            confidences[index],
            class_ids[index]
        });
    }

    return detections;
}

} // namespace traffic