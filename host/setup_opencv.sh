#!/bin/sh
# Builds the small static OpenCV the host test links against, into .deps/ next to this folder.
# Same version as the Android AAR (gradle/libs.versions.toml). Takes a few minutes, needs cmake.
set -e
VERSION=4.14.0
DEPS="$(cd "$(dirname "$0")/.." && pwd)/.deps"
mkdir -p "$DEPS"
[ -d "$DEPS/opencv-src" ] || git clone --depth 1 --branch "$VERSION" https://github.com/opencv/opencv.git "$DEPS/opencv-src"
cmake -S "$DEPS/opencv-src" -B "$DEPS/opencv-build" -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_LIST=core,imgproc,imgcodecs,features2d,flann,calib3d,video \
  -DBUILD_SHARED_LIBS=OFF -DBUILD_TESTS=OFF -DBUILD_PERF_TESTS=OFF -DBUILD_EXAMPLES=OFF \
  -DBUILD_opencv_apps=OFF -DBUILD_JAVA=OFF -DBUILD_opencv_python3=OFF \
  -DWITH_FFMPEG=OFF -DWITH_OPENCL=OFF -DWITH_IPP=OFF -DWITH_ITT=OFF -DWITH_OPENEXR=OFF \
  -DWITH_TIFF=OFF -DWITH_WEBP=OFF -DWITH_OPENJPEG=OFF -DWITH_JASPER=OFF -DWITH_AVIF=OFF \
  -DWITH_PROTOBUF=OFF -DWITH_EIGEN=OFF -DWITH_LAPACK=OFF -DWITH_AVFOUNDATION=OFF \
  -DBUILD_ZLIB=ON -DBUILD_PNG=ON -DBUILD_JPEG=ON
cmake --build "$DEPS/opencv-build" -j
echo "OpenCV $VERSION built in $DEPS/opencv-build"
