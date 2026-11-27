cmake_minimum_required(VERSION 3.16)

project(realtime_traffic_homography_tracker
    VERSION 0.1.0
    LANGUAGES CXX
)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

add_compile_options(
    -Wall
    -Wextra
    -Wpedantic
)

if(EXISTS "/usr/lib/x86_64-linux-gnu/cmake/opencv4")
    set(OpenCV_DIR
        "/usr/lib/x86_64-linux-gnu/cmake/opencv4"
        CACHE PATH ""
        FORCE
    )
endif()

# 1. Find dependencies
find_package(OpenCV REQUIRED
    COMPONENTS
        core
        imgproc
        imgcodecs
        videoio
        video
        dnn
        highgui
)

find_package(Threads REQUIRED)
find_package(GTest REQUIRED)

# 2. Core library
add_library(traffic_core STATIC
    src/camera_config.cpp
    src/homography_estimator.cpp
    src/onnx_detector.cpp
    src/sort_tracker.cpp
    src/telemetry_exporter.cpp
)

target_include_directories(traffic_core
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${OpenCV_INCLUDE_DIRS}
)

target_link_libraries(traffic_core
    PUBLIC
        ${OpenCV_LIBS}
        Threads::Threads
)

# 3. Main executable
add_executable(traffic_tracker
    src/main.cpp
)

target_link_libraries(traffic_tracker
    PRIVATE
        traffic_core
)

# 4. Unit tests
enable_testing()

add_executable(test_traffic_core
    tests/test_homography_and_tracker.cpp
)

target_link_libraries(test_traffic_core
    PRIVATE
        traffic_core
        GTest::gtest
        GTest::gtest_main
)

include(GoogleTest)
gtest_discover_tests(test_traffic_core)

add_executable(test_telemetry_exporter
    tests/test_telemetry_exporter.cpp
)

target_link_libraries(test_telemetry_exporter
    PRIVATE
        traffic_core
        GTest::gtest
        GTest::gtest_main
)

include(GoogleTest)
gtest_discover_tests(test_telemetry_exporter)