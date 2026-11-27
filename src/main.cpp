#include <atomic>
#include <chrono>
#include <csignal>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include "bounded_queue.hpp"
#include "camera_config.hpp"
#include "homography_estimator.hpp"
#include "onnx_detector.hpp"
#include "sort_tracker.hpp"
#include "types.hpp"

namespace {

std::atomic<bool> g_stop{false};

void handle_signal(int) {
    g_stop.store(true);
}

struct CliOptions {
    std::string source;
    std::string onnx_path;
    std::string output_path{"output_tracked.mp4"};
    std::string config_path{"configs/camera_calibration.yaml"};
    bool offline_mode{false};
};

CliOptions parse_cli(int argc, char** argv) {
    CliOptions options;
    std::vector<std::string> positional;

    for (int i = 1; i < argc; ++i) {
        const std::string argument = argv[i];

        if (argument == "--offline") {
            options.offline_mode = true;
        } else if (argument == "--config" && i + 1 < argc) {
            options.config_path = argv[++i];
        } else {
            positional.push_back(argument);
        }
    }

    if (!positional.empty()) {
        options.source = positional[0];
    }

    if (positional.size() > 1) {
        options.onnx_path = positional[1];
    }

    if (positional.size() > 2) {
        options.output_path = positional[2];
    }

    return options;
}

void draw_overlay(
    cv::Mat& frame,
    const std::string& camera_name,
    const std::vector<cv::Point2f>& road_roi_px,
    const std::vector<traffic::TrackedVehicle>& tracks,
    double latency_ms,
    bool offline_mode
) {
    std::vector<cv::Point> polygon;
    polygon.reserve(road_roi_px.size());

    for (const auto& point : road_roi_px) {
        polygon.emplace_back(
            static_cast<int>(point.x),
            static_cast<int>(point.y)
        );
    }

    cv::polylines(
        frame,
        polygon,
        /*isClosed=*/true,
        cv::Scalar(0, 220, 255),
        2
    );

    for (const auto& track : tracks) {
        const cv::Rect box(
            static_cast<int>(track.bbox.x),
            static_cast<int>(track.bbox.y),
            static_cast<int>(track.bbox.width),
            static_cast<int>(track.bbox.height)
        );

        cv::rectangle(
            frame,
            box,
            cv::Scalar(0, 255, 0),
            2
        );

        std::ostringstream label;
        label << "ID:" << track.track_id << " | "
              << std::fixed << std::setprecision(1)
              << track.speed_kmh << " km/h";

        const int text_y = std::max(20, box.y - 8);

        cv::putText(
            frame,
            label.str(),
            cv::Point(box.x, text_y),
            cv::FONT_HERSHEY_SIMPLEX,
            0.55,
            cv::Scalar(0, 255, 0),
            2
        );
    }

    std::ostringstream hud;
    hud << "[" << camera_name << "] "
        << (offline_mode ? "OFFLINE" : "REALTIME")
        << " | Tracks: " << tracks.size()
        << " | Latency: "
        << std::fixed << std::setprecision(1)
        << latency_ms << " ms";

    cv::putText(
        frame,
        hud.str(),
        cv::Point(20, 35),
        cv::FONT_HERSHEY_SIMPLEX,
        0.7,
        cv::Scalar(255, 255, 255),
        2
    );
}

} // namespace

int main(int argc, char** argv) {
    std::signal(SIGINT, handle_signal);

    const CliOptions options = parse_cli(argc, argv);

    const traffic::CameraCalibrationConfig camera_config =
        traffic::load_camera_config(options.config_path);

    std::cout << "Loaded camera profile '"
              << camera_config.camera_name
              << "' from " << options.config_path
              << " (mode: "
              << (options.offline_mode
                      ? "offline/lossless"
                      : "realtime")
              << ")\n";

    traffic::SortTracker tracker(
        camera_config.tracker_max_age,
        camera_config.tracker_min_hits,
        camera_config.tracker_iou_threshold
    );

    std::unique_ptr<traffic::OnnxYoloDetector> detector;

    if (!options.onnx_path.empty()) {
        detector = std::make_unique<traffic::OnnxYoloDetector>(
            options.onnx_path
        );
    }

    traffic::BoundedQueue<traffic::FramePacket> frame_queue(
        /*max_size=*/8
    );

    std::atomic<double> video_fps{30.0};

    std::thread capture_thread(
        [&frame_queue, &options, &video_fps]() {
            if (!options.source.empty()) {
                cv::VideoCapture capture(options.source);

                if (!capture.isOpened()) {
                    std::cerr
                        << "Failed to open video/RTSP source: "
                        << options.source << "\n";

                    frame_queue.close();
                    return;
                }

                double fps = 30.0;
                const double detected_fps =
                    capture.get(cv::CAP_PROP_FPS);

                if (detected_fps > 1.0 && detected_fps < 240.0) {
                    fps = detected_fps;
                }

                video_fps.store(fps);

                const auto frame_step =
                    std::chrono::duration_cast<
                        std::chrono::microseconds>(
                        std::chrono::duration<double>(
                            1.0 / fps
                        )
                    );

                const auto base_timestamp = traffic::Clock::now();

                std::uint64_t frame_id = 0;
                cv::Mat frame;

                while (!g_stop.load() && capture.read(frame)) {
                    traffic::FramePacket packet;
                    packet.frame_id = frame_id;
                    packet.capture_ts =
                        base_timestamp + frame_id * frame_step;
                    packet.image = frame.clone();

                    if (options.offline_mode) {
                        frame_queue.push_blocking(std::move(packet));
                    } else {
                        frame_queue.push_drop_oldest(
                            std::move(packet)
                        );
                    }

                    ++frame_id;
                }
            } else {
                for (std::uint64_t frame_id = 0;
                     frame_id < 90 && !g_stop.load();
                     ++frame_id) {
                    traffic::FramePacket packet;
                    packet.frame_id = frame_id;
                    packet.capture_ts = traffic::Clock::now();
                    packet.image = cv::Mat::zeros(
                        720,
                        1280,
                        CV_8UC3
                    );

                    if (options.offline_mode) {
                        frame_queue.push_blocking(std::move(packet));
                    } else {
                        frame_queue.push_drop_oldest(
                            std::move(packet)
                        );

                        std::this_thread::sleep_for(
                            std::chrono::milliseconds(33)
                        );
                    }
                }
            }

            frame_queue.close();
        }
    );

    std::unique_ptr<traffic::HomographySpeedEstimator>
        speed_estimator;

    std::vector<cv::Point2f> image_points_px;

    cv::VideoWriter writer;
    bool writer_initialized = false;

    while (auto packet_optional = frame_queue.pop()) {
        const auto start_time = traffic::Clock::now();

        traffic::FramePacket packet = std::move(*packet_optional);

        if (!speed_estimator && !packet.image.empty()) {
            image_points_px =
                camera_config.resolve_image_points_px(
                    packet.image.size()
                );

            speed_estimator =
                std::make_unique<traffic::HomographySpeedEstimator>(
                    image_points_px,
                    camera_config.world_points_m,
                    camera_config.ema_alpha
                );
        }

        if (!writer_initialized && !packet.image.empty()) {
            writer.open(
                options.output_path,
                cv::VideoWriter::fourcc('m', 'p', '4', 'v'),
                video_fps.load(),
                packet.image.size()
            );

            writer_initialized = writer.isOpened();

            if (!writer_initialized) {
                std::cerr
                    << "Failed to open output video: "
                    << options.output_path << "\n";
            }
        }

        std::vector<traffic::Detection> detections;

        if (detector) {
            detections = detector->detect(packet.image);
        } else {
            const float progress =
                static_cast<float>(packet.frame_id) / 90.0f;

            const float y_position =
                680.0f - progress * 300.0f;

            detections.push_back(traffic::Detection{
                cv::Rect2f(
                    580.0f,
                    y_position - 70.0f,
                    110.0f,
                    70.0f
                ),
                0.92f,
                2
            });
        }

        auto tracks = tracker.update(detections);

        std::vector<int> active_ids;
        active_ids.reserve(tracks.size());

        for (auto& track : tracks) {
            active_ids.push_back(track.track_id);

            const cv::Point2f foot_point(
                track.bbox.x + 0.5f * track.bbox.width,
                track.bbox.y + track.bbox.height
            );

            track.world_pos_m =
                speed_estimator->pixel_to_world(foot_point);

            track.speed_kmh =
                speed_estimator->update_and_estimate_speed(
                    track.track_id,
                    track.bbox,
                    packet.capture_ts
                );
        }

        speed_estimator->prune_stale_tracks(active_ids);

        const double latency_ms =
            std::chrono::duration<double, std::milli>(
                traffic::Clock::now() - start_time
            ).count();

        draw_overlay(
            packet.image,
            camera_config.camera_name,
            image_points_px,
            tracks,
            latency_ms,
            options.offline_mode
        );

        if (writer_initialized) {
            writer.write(packet.image);
        }

        if (!tracks.empty() && packet.frame_id % 15 == 0) {
            const traffic::TrackedVehicle& track = tracks.front();

            std::cout << std::fixed << std::setprecision(2)
                      << "[Frame " << packet.frame_id << "] "
                      << "Track #" << track.track_id
                      << " | World=("
                      << track.world_pos_m.x << "m, "
                      << track.world_pos_m.y << "m)"
                      << " | Speed="
                      << track.speed_kmh << " km/h"
                      << " | Latency="
                      << latency_ms << " ms\n";
        }
    }

    capture_thread.join();

    if (writer.isOpened()) {
        writer.release();
        std::cout << "Saved annotated video to: "
                  << options.output_path << "\n";
    }

    std::cout << "Dropped frames: "
              << frame_queue.dropped_count() << "\n";

    return 0;
}