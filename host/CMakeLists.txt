# Host build of the SfM core plus a synthetic end-to-end test.
#   host/setup_opencv.sh                      (once: builds a minimal OpenCV into .deps/)
#   cmake -S host -B build/host && cmake --build build/host -j
#   build/host/sfm_host --out /tmp/sfm-out
cmake_minimum_required(VERSION 3.22)
project(sfm_host CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

if(NOT OpenCV_DIR)
  set(OpenCV_DIR ${CMAKE_CURRENT_LIST_DIR}/../.deps/opencv-build)
endif()
find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs video calib3d features2d)

set(CORE ${CMAKE_CURRENT_LIST_DIR}/../app/src/main/cpp/core)
add_library(sfm_core STATIC ${CORE}/ba.cpp ${CORE}/bundle.cpp ${CORE}/closure.cpp ${CORE}/dense.cpp ${CORE}/control.cpp ${CORE}/mesh.cpp ${CORE}/reloc.cpp ${CORE}/scanner.cpp ${CORE}/vio.cpp
            ${CORE}/revisit.cpp ${CORE}/imu_log.cpp ${CORE}/mapper.cpp)
target_include_directories(sfm_core PUBLIC ${CORE})
target_link_libraries(sfm_core PUBLIC sfm_inertial ${OpenCV_LIBS})
target_compile_options(sfm_core PRIVATE -Wall -Wextra)

add_executable(sfm_host main.cpp synth.cpp trajectory.cpp imusim.cpp eval.cpp scenario.cpp selfcheck.cpp
               suite.cpp replay.cpp vicheck.cpp measure.cpp calba.cpp mapdump.cpp mapdump_scan.cpp mapstats.cpp xpass.cpp
               revisit_tool.cpp mapper_tool.cpp export.cpp)
target_link_libraries(sfm_host PRIVATE sfm_core)
target_compile_options(sfm_host PRIVATE -Wall -Wextra)

# Inertial library (IMU preintegration, VI initialisation, time offset, VI bundle adjustment)
# and its synthetic tests: build/<dir>/sfm_inertial_test. Uses the vendored Eigen headers.
set(EIGEN_DIR ${CMAKE_CURRENT_LIST_DIR}/../app/src/main/cpp/third_party/eigen)
add_library(sfm_inertial STATIC ${CORE}/imu.cpp ${CORE}/vi_factors.cpp ${CORE}/vi_init.cpp
            ${CORE}/vi_time_offset.cpp ${CORE}/vi_ba.cpp ${CORE}/vi_ba_sparse.cpp)
target_include_directories(sfm_inertial PUBLIC ${CORE})
target_include_directories(sfm_inertial SYSTEM PUBLIC ${EIGEN_DIR})
target_compile_definitions(sfm_inertial PUBLIC EIGEN_MPL2_ONLY)
target_link_libraries(sfm_inertial PUBLIC ${OpenCV_LIBS})
target_compile_options(sfm_inertial PRIVATE -Wall -Wextra)

add_executable(sfm_inertial_test test_inertial.cpp)
target_link_libraries(sfm_inertial_test PRIVATE sfm_inertial)
target_compile_options(sfm_inertial_test PRIVATE -Wall -Wextra)

# Timing tool for the visual-inertial bundle adjustments on a map dump (S0 of the streaming
# whole-scene design): build/<dir>/sfm_vitime DUMP. Links its own copy of the inertial library
# compiled with SFM_VIBA_PROFILE, which turns on the per-phase timers in vi_ba.cpp and
# vi_ba_sparse.cpp (vi_ba_profile.hpp); every other target compiles them to nothing.
add_library(sfm_inertial_prof STATIC ${CORE}/imu.cpp ${CORE}/vi_factors.cpp ${CORE}/vi_ba.cpp
            ${CORE}/vi_ba_sparse.cpp)
target_include_directories(sfm_inertial_prof PUBLIC ${CORE})
target_include_directories(sfm_inertial_prof SYSTEM PUBLIC ${EIGEN_DIR})
target_compile_definitions(sfm_inertial_prof PUBLIC EIGEN_MPL2_ONLY SFM_VIBA_PROFILE)
target_link_libraries(sfm_inertial_prof PUBLIC ${OpenCV_LIBS})
target_compile_options(sfm_inertial_prof PRIVATE -Wall -Wextra)

add_executable(sfm_vitime vitime.cpp mapdump.cpp)
target_link_libraries(sfm_vitime PRIVATE sfm_inertial_prof)
target_compile_options(sfm_vitime PRIVATE -Wall -Wextra)

add_executable(sfm_closure_test test_closure.cpp)
target_link_libraries(sfm_closure_test PRIVATE sfm_core)
target_compile_options(sfm_closure_test PRIVATE -Wall -Wextra)
