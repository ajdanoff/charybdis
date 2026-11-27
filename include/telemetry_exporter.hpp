#pragma once

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include <filesystem>

#include "types.hpp"

namespace traffic {

struct TrackSample {
    std::uint64_t frame_id{0};
    std::int64_t timestamp_ms{0};
    float world_x_m{0.0F};
    float world_y_m{0.0F};
    float speed_kmh{0.0F};
};

struct TrackRecord {
    int track_id{-1};
    int class_id{0};
    std::vector<TrackSample> samples;
};

struct TelemetrySummary {
    std::uint64_t total_frames_processed{0};
    std::uint64_t dropped_frames{0};
    std::size_t unique_tracks{0};
    double avg_speed_kmh{0.0};
    double max_speed_kmh{0.0};
    double avg_latency_ms{0.0};
    double p95_latency_ms{0.0};
};

class TelemetryCollector {
public:
    void record_frame(
        std::uint64_t frame_id,
        Timestamp capture_ts,
        double latency_ms,
        const std::vector<TrackedVehicle>& tracks
    );

    [[nodiscard]] TelemetrySummary compute_summary(
        std::uint64_t dropped_frames
    ) const;

    [[nodiscard]] std::string to_json(
        const std::string& camera_name,
        const std::string& mode,
        std::uint64_t dropped_frames
    ) const;

    bool write_atomic_json(
        const std::string& output_json_path,
        const std::string& camera_name,
        const std::string& mode,
        std::uint64_t dropped_frames,
        std::string* error_message = nullptr
    ) const;

private:
    std::uint64_t frames_count_{0};
    std::vector<double> frame_latencies_ms_;
    std::unordered_map<int, TrackRecord> tracks_;
};

} // namespace traffic