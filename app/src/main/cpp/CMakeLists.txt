cmake_minimum_required(VERSION 3.22.1)
project(sfmscan CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# OpenCV comes from the org.opencv:opencv AAR through Prefab.
find_package(OpenCV REQUIRED CONFIG)

add_library(sfmscan SHARED
    core/ba.cpp
    core/bundle.cpp
    core/closure.cpp
    core/dense.cpp
    core/reloc.cpp
    core/control.cpp
    core/mesh.cpp
    core/scanner.cpp
    core/imu.cpp
    core/vi_factors.cpp
    core/vi_init.cpp
    core/vi_time_offset.cpp
    core/vi_ba.cpp
    core/vio.cpp
    core/imu_log.cpp
    core/mapper.cpp
    core/revisit.cpp
    core/vi_ba_sparse.cpp
    jni.cpp)

target_include_directories(sfmscan PRIVATE core)
# Vendored Eigen 3.4 headers for the inertial code (the OpenCV AAR does not ship Eigen).
target_include_directories(sfmscan SYSTEM PRIVATE third_party/eigen)
target_compile_definitions(sfmscan PRIVATE EIGEN_MPL2_ONLY)
# Optimised in debug builds too: tracking has to keep up with the camera.
target_compile_options(sfmscan PRIVATE -O3 -Wall -Wextra -Wno-unused-parameter -fvisibility=hidden)
target_link_libraries(sfmscan OpenCV::opencv_java4 android jnigraphics log)
target_link_options(sfmscan PRIVATE "-Wl,-z,max-page-size=16384")
