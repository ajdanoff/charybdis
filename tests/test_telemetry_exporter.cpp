#include <gtest/gtest.h>

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <opencv2/core.hpp>
#include <sstream>
#include <string>
#include <vector>

#include "telemetry_exporter.hpp"
#include "types.hpp"

namespace {

TEST(TelemetryExporter, WritesValidJsonSchemaAtomically) {
    namespace fs = std::filesystem;

    traffic::TelemetryCollector collector;

    const auto t0 = traffic::Clock::now();

    traffic::TrackedVehicle vehicle_1;
    vehicle_1.track_id = 1;
    vehicle_1.class_id = 2;
    vehicle_1.world_pos_m = cv::Point2f(1.5F, 12.0F);
    vehicle_1.speed_kmh = 40.0F;

    traffic::TrackedVehicle vehicle_2;
    vehicle_2.track_id = 2;
    vehicle_2.class_id = 7;
    vehicle_2.world_pos_m = cv::Point2f(-2.0F, 25.0F);
    vehicle_2.speed_kmh = 60.0F;

    collector.record_frame(0, t0, 10.0, {vehicle_1});

    collector.record_frame(1, t0 + std::chrono::milliseconds(33), 20.0,
                           {vehicle_1, vehicle_2});

    const fs::path output_directory =
        fs::temp_directory_path() / "traffic_telemetry_test";

    std::error_code cleanup_error;
    fs::remove_all(output_directory, cleanup_error);

    const fs::path target_json = output_directory / "telemetry.json";

    const fs::path temporary_json = output_directory / "telemetry.json.tmp";

    std::string telemetry_error;

    const bool saved =
        collector.write_atomic_json(target_json.string(), "test_cam_01", "offline",
                                    /*dropped_frames=*/3, &telemetry_error);

    ASSERT_TRUE(saved) << "Telemetry export failed: " << telemetry_error;

    ASSERT_TRUE(fs::exists(target_json));
    EXPECT_FALSE(fs::exists(temporary_json));

    std::ifstream json_file(target_json);
    ASSERT_TRUE(json_file.is_open());

    std::stringstream json_buffer;
    json_buffer << json_file.rdbuf();

    const std::string raw_json = json_buffer.str();
    ASSERT_FALSE(raw_json.empty());

    cv::FileStorage storage(raw_json, cv::FileStorage::READ | cv::FileStorage::MEMORY |
                                          cv::FileStorage::FORMAT_JSON);

    ASSERT_TRUE(storage.isOpened());

    int schema_version = 0;
    std::string camera_name;
    std::string mode;

    storage["schema_version"] >> schema_version;
    storage["camera_name"] >> camera_name;
    storage["mode"] >> mode;

    EXPECT_EQ(schema_version, 1);
    EXPECT_EQ(camera_name, "test_cam_01");
    EXPECT_EQ(mode, "offline");

    EXPECT_EQ(static_cast<int>(storage["processed_frames"]), 2);

    EXPECT_EQ(static_cast<int>(storage["dropped_frames"]), 3);

    EXPECT_EQ(static_cast<int>(storage["unique_tracks"]), 2);

    EXPECT_NEAR(static_cast<double>(storage["avg_speed_kmh"]), 46.667, 0.01);

    EXPECT_NEAR(static_cast<double>(storage["max_speed_kmh"]), 60.0, 0.001);

    EXPECT_NEAR(static_cast<double>(storage["avg_latency_ms"]), 15.0, 0.001);

    const cv::FileNode tracks = storage["tracks"];

    ASSERT_TRUE(tracks.isSeq());
    ASSERT_EQ(tracks.size(), static_cast<std::size_t>(2));

    std::map<int, cv::FileNode> tracks_by_id;

    for (cv::FileNodeIterator iterator = tracks.begin(); iterator != tracks.end();
         ++iterator) {
        const cv::FileNode track_node = *iterator;

        const int track_id = static_cast<int>(track_node["track_id"]);

        tracks_by_id.emplace(track_id, track_node);
    }

    ASSERT_EQ(tracks_by_id.size(), static_cast<std::size_t>(2));

    ASSERT_TRUE(tracks_by_id.count(1));
    ASSERT_TRUE(tracks_by_id.count(2));

    const cv::FileNode first_track = tracks_by_id.at(1);
    const cv::FileNode second_track = tracks_by_id.at(2);

    EXPECT_EQ(static_cast<int>(first_track["track_id"]), 1);

    EXPECT_EQ(static_cast<int>(first_track["class_id"]), 2);

    const cv::FileNode first_samples = first_track["samples"];

    ASSERT_TRUE(first_samples.isSeq());
    ASSERT_EQ(first_samples.size(), static_cast<std::size_t>(2));

    const cv::FileNode first_sample = *first_samples.begin();

    EXPECT_NEAR(static_cast<double>(first_sample["world_x_m"]), 1.5, 0.001);

    EXPECT_NEAR(static_cast<double>(first_sample["world_y_m"]), 12.0, 0.001);

    EXPECT_NEAR(static_cast<double>(first_sample["speed_kmh"]), 40.0, 0.001);

    EXPECT_EQ(static_cast<int>(second_track["track_id"]), 2);

    EXPECT_EQ(static_cast<int>(second_track["class_id"]), 7);

    const cv::FileNode second_samples = second_track["samples"];

    ASSERT_TRUE(second_samples.isSeq());
    ASSERT_EQ(second_samples.size(), static_cast<std::size_t>(1));

    const cv::FileNode second_sample = *second_samples.begin();

    EXPECT_NEAR(static_cast<double>(second_sample["world_x_m"]), -2.0, 0.001);

    EXPECT_NEAR(static_cast<double>(second_sample["world_y_m"]), 25.0, 0.001);

    EXPECT_NEAR(static_cast<double>(second_sample["speed_kmh"]), 60.0, 0.001);
    
    fs::remove_all(output_directory, cleanup_error);
}

TEST(TelemetryExporter, HandlesEmptyCollector) {
    traffic::TelemetryCollector collector;

    const traffic::TelemetrySummary summary =
        collector.compute_summary(/*dropped_frames=*/0);

    EXPECT_EQ(summary.total_frames_processed, 0U);
    EXPECT_EQ(summary.dropped_frames, 0U);
    EXPECT_EQ(summary.unique_tracks, 0U);
    EXPECT_NEAR(summary.avg_speed_kmh, 0.0, 0.001);
    EXPECT_NEAR(summary.max_speed_kmh, 0.0, 0.001);
    EXPECT_NEAR(summary.avg_latency_ms, 0.0, 0.001);
    EXPECT_NEAR(summary.p95_latency_ms, 0.0, 0.001);

    const std::string json = collector.to_json("empty_camera", "offline", 0);

    EXPECT_NE(json.find("\"processed_frames\": 0"), std::string::npos);
    EXPECT_NE(json.find("\"unique_tracks\": 0"), std::string::npos);
    EXPECT_NE(json.find("\"tracks\": []"), std::string::npos);
}

}  // namespace