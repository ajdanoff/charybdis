#include "telemetry_exporter.hpp"

#include <cmath>
#include <stdexcept>

namespace traffic {

namespace {

std::string json_escape(const std::string& value) {
    std::ostringstream out;

    for (const unsigned char character : value) {
        switch (character) {
            case '"':
                out << "\\\"";
                break;
            case '\\':
                out << "\\\\";
                break;
            case '\b':
                out << "\\b";
                break;
            case '\f':
                out << "\\f";
                break;
            case '\n':
                out << "\\n";
                break;
            case '\r':
                out << "\\r";
                break;
            case '\t':
                out << "\\t";
                break;
            default:
                if (character < 0x20) {
                    out << "\\u" << std::hex << std::setw(4) << std::setfill('0')
                        << static_cast<int>(character) << std::dec;
                } else {
                    out << static_cast<char>(character);
                }
        }
    }

    return out.str();
}

std::string json_number(double value) {
    if (!std::isfinite(value)) {
        return "0.0";
    }

    std::ostringstream out;
    out << std::setprecision(std::numeric_limits<double>::max_digits10) << value;

    return out.str();
}

std::string json_number(float value) { return json_number(static_cast<double>(value)); }

double percentile(std::vector<double> values, double percentile_value) {
    if (values.empty()) {
        return 0.0;
    }

    std::sort(values.begin(), values.end());

    const double index =
        percentile_value / 100.0 * static_cast<double>(values.size() - 1);

    const std::size_t lower_index = static_cast<std::size_t>(std::floor(index));

    const std::size_t upper_index = static_cast<std::size_t>(std::ceil(index));

    if (lower_index == upper_index) {
        return values[lower_index];
    }

    const double fraction = index - static_cast<double>(lower_index);

    return values[lower_index] + fraction * (values[upper_index] - values[lower_index]);
}

}  // namespace

void TelemetryCollector::record_frame(std::uint64_t frame_id, Timestamp capture_ts,
                                      double latency_ms,
                                      const std::vector<TrackedVehicle>& tracks) {
    ++frames_count_;
    frame_latencies_ms_.push_back(latency_ms);

    for (const auto& track : tracks) {
        auto& record = tracks_[track.track_id];

        record.track_id = track.track_id;
        record.class_id = track.class_id;

        record.samples.push_back(
            TrackSample{frame_id,
                        std::chrono::duration_cast<std::chrono::milliseconds>(
                            capture_ts.time_since_epoch())
                            .count(),
                        track.world_pos_m.x, track.world_pos_m.y, track.speed_kmh});
    }
}

TelemetrySummary TelemetryCollector::compute_summary(
    std::uint64_t dropped_frames) const {
    TelemetrySummary summary;
    summary.total_frames_processed = frames_count_;
    summary.dropped_frames = dropped_frames;
    summary.unique_tracks = tracks_.size();

    double speed_sum = 0.0;
    double max_speed = 0.0;
    std::size_t speed_sample_count = 0;

    for (const auto& [track_id, record] : tracks_) {
        for (const auto& sample : record.samples) {
            const double speed = static_cast<double>(sample.speed_kmh);

            if (speed > 0.0) {
                speed_sum += speed;
                ++speed_sample_count;
            }

            max_speed = std::max(max_speed, speed);
        }
    }

    summary.avg_speed_kmh = speed_sample_count == 0
                                ? 0.0
                                : speed_sum / static_cast<double>(speed_sample_count);

    summary.max_speed_kmh = max_speed;

    if (!frame_latencies_ms_.empty()) {
        double latency_sum = 0.0;

        for (const double latency : frame_latencies_ms_) {
            latency_sum += latency;
        }

        summary.avg_latency_ms =
            latency_sum / static_cast<double>(frame_latencies_ms_.size());

        summary.p95_latency_ms = percentile(frame_latencies_ms_, 95.0);
    }

    return summary;
}

std::string TelemetryCollector::to_json(const std::string& camera_name,
                                        const std::string& mode,
                                        std::uint64_t dropped_frames) const {
    const TelemetrySummary summary = compute_summary(dropped_frames);

    std::ostringstream json;

    json << "{\n";
    json << "  \"schema_version\": 1,\n";
    json << "  \"camera_name\": \"" << json_escape(camera_name) << "\",\n";
    json << "  \"mode\": \"" << json_escape(mode) << "\",\n";
    json << "  \"processed_frames\": " << summary.total_frames_processed << ",\n";
    json << "  \"dropped_frames\": " << summary.dropped_frames << ",\n";
    json << "  \"unique_tracks\": " << summary.unique_tracks << ",\n";
    json << "  \"avg_speed_kmh\": " << json_number(summary.avg_speed_kmh) << ",\n";
    json << "  \"max_speed_kmh\": " << json_number(summary.max_speed_kmh) << ",\n";
    json << "  \"avg_latency_ms\": " << json_number(summary.avg_latency_ms) << ",\n";
    json << "  \"p95_latency_ms\": " << json_number(summary.p95_latency_ms) << ",\n";
    if (tracks_.empty()) {
        json << "  \"tracks\": []\n";
    } else {
        json << "  \"tracks\": [\n";

        bool first_track = true;

        for (const auto& [track_id, record] : tracks_) {
            if (!first_track) {
                json << ",\n";
            }

            first_track = false;

            json << "    {\n";
            json << "      \"track_id\": " << record.track_id << ",\n";
            json << "      \"class_id\": " << record.class_id << ",\n";
            json << "      \"samples\": [\n";

            bool first_sample = true;

            for (const auto& sample : record.samples) {
                if (!first_sample) {
                    json << ",\n";
                }

                first_sample = false;

                json << "        {\n";
                json << "          \"frame_id\": " << sample.frame_id << ",\n";
                json << "          \"timestamp_ms\": " << sample.timestamp_ms << ",\n";
                json << "          \"world_x_m\": " << json_number(sample.world_x_m)
                     << ",\n";
                json << "          \"world_y_m\": " << json_number(sample.world_y_m)
                     << ",\n";
                json << "          \"speed_kmh\": " << json_number(sample.speed_kmh)
                     << "\n";
                json << "        }";
            }

            json << "\n      ]\n";
            json << "    }";
        }

        json << "\n  ]\n";
    }
    json << "}\n";

    return json.str();
}

bool TelemetryCollector::write_atomic_json(const std::string& output_json_path,
                                           const std::string& camera_name,
                                           const std::string& mode,
                                           std::uint64_t dropped_frames,
                                           std::string* error_message) const {
    namespace fs = std::filesystem;

    try {
        const fs::path destination(output_json_path);

        if (destination.has_parent_path()) {
            std::error_code create_error;
            fs::create_directories(destination.parent_path(), create_error);

            if (create_error) {
                if (error_message) {
                    *error_message = "Failed to create output directory: " +
                                     destination.parent_path().string() + " (" +
                                     create_error.message() + ")";
                }

                return false;
            }
        }

        fs::path temporary_path = destination;
        temporary_path += ".tmp";

        {
            std::ofstream file(temporary_path, std::ios::out | std::ios::trunc);

            if (!file.is_open()) {
                if (error_message) {
                    *error_message = "Failed to open temporary telemetry file: " +
                                     temporary_path.string();
                }

                return false;
            }

            file << to_json(camera_name, mode, dropped_frames);

            file.flush();

            if (!file) {
                if (error_message) {
                    *error_message =
                        "Failed to write telemetry file: " + temporary_path.string();
                }

                return false;
            }
        }

        std::error_code rename_error;
        fs::rename(temporary_path, destination, rename_error);

        if (rename_error) {
            if (error_message) {
                *error_message =
                    "Failed to rename telemetry file: " + temporary_path.string() +
                    " -> " + destination.string() + " (" + rename_error.message() + ")";
            }

            std::error_code remove_error;
            fs::remove(temporary_path, remove_error);

            return false;
        }

        return true;
    } catch (const std::exception& exception) {
        if (error_message) {
            *error_message = exception.what();
        }

        return false;
    }
}

}  // namespace traffic